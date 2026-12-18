"""用缓存 blob 模板跑同一 step0，保存结果给动态权重路径对拍。"""
import base64, io, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("NPUX_RSS_MB", "14000")
import numpy as np, torch
from safetensors import safe_open
from npux.diffusion.tpl_runtime import TemplateUNetRuntime
from npux.diffusion.unet import LabelEmb, TimestepEmb

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
LORA_HYPER = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\Hyper-SDXL-8steps-lora.safetensors"
LORA_TSUKI = r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\loras\tsukifox_v3_step1200.safetensors"
ROOTD = ROOT
CACHE_DIR = os.path.join(ROOTD, "artifacts/blobs/136x240_tpl_lora08_T")
TPL_DIR = os.path.join(ROOTD, "artifacts/blobs/136x240_tpl")
LAY_DIR = os.path.join(ROOTD, "artifacts/layout")

raw = open(os.path.join(ROOTD, "artifacts/layout/_sample_trace_lora.b64"), encoding="utf-8").read().strip()
z = np.load(io.BytesIO(base64.b64decode(raw)))
xs = z["xs"].astype(np.float32); ts = z["t"].astype(np.float32)
ctx_pos_np = z["ctx_pos"].astype(np.float32)
y_pos_t = torch.from_numpy(z["y_pos"].astype(np.float32))

rt = TemplateUNetRuntime(CKPT, TPL_DIR, LAY_DIR, (136, 240),
                         loras=[(LORA_HYPER, 0.8), (LORA_TSUKI, 0.8)],
                         transpose=True, cache_dir=CACHE_DIR)
t0 = time.perf_counter(); rt.load(skip_names=[], post_load=None)
print("load %.2fs" % (time.perf_counter() - t0), flush=True)
te, le = TimestepEmb(), LabelEmb()
with safe_open(CKPT, framework="pt") as f:
    g = lambda nm: f.get_tensor("model.diffusion_model." + nm).float()
    te.l0.weight.data, te.l0.bias.data = g("time_embed.0.weight"), g("time_embed.0.bias")
    te.l2.weight.data, te.l2.bias.data = g("time_embed.2.weight"), g("time_embed.2.bias")
    le.l0.weight.data, le.l0.bias.data = g("label_emb.0.0.weight"), g("label_emb.0.0.bias")
    le.l2.weight.data, le.l2.bias.data = g("label_emb.0.2.weight"), g("label_emb.0.2.bias")
xc_t = torch.from_numpy(np.ascontiguousarray(xs[0], dtype=np.float32))
with torch.no_grad():
    emb = (te(torch.tensor([float(ts[0])])) + le(y_pos_t)).float().numpy().astype(np.float32)
def pad8(x):
    _b,_c,h,w = x.shape; ph,pw=(h+7)//8*8,(w+7)//8*8
    return x if (ph,pw)==(h,w) else torch.nn.functional.pad(x,(0,pw-w,0,ph-h))
xp = pad8(xc_t.transpose(-1,-2)).contiguous().numpy()
t1 = time.perf_counter(); y = rt.run(xp, 0.0, ctx_pos_np, emb); dt = time.perf_counter()-t1
y = torch.from_numpy(y)[:, :, :240, :135].transpose(-1, -2).contiguous().numpy()
print("cached step0 %.2fs eps_absmax=%.4f" % (dt, float(np.abs(y).max())), flush=True)
np.save(os.path.join(LAY_DIR, "_cached_lora_step0.npy"), y)

d = np.load(os.path.join(LAY_DIR, "_dyn_lora_step0.npy"))
a = y.astype(np.float64).ravel(); b = d.astype(np.float64).ravel()
cos = float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
diff = np.abs(y.astype(np.float32)-d.astype(np.float32))
print("dyn vs cached: cos=%.8f max_abs=%.6g mean_abs=%.6g rms_ref=%.4f rms_dyn=%.4f" % (
    cos, float(diff.max()), float(diff.mean()),
    float(np.sqrt(np.mean(a*a))), float(np.sqrt(np.mean(b*b)))), flush=True)