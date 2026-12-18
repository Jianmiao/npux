"""一次性基线：全 24 段常驻缓存blob，按 TemplateUNetRuntime.run 跑 trace step0，验证 epsmax。"""
import base64, io, os, sys, time
from pathlib import Path
ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NPUX_RSS_MB", "16000")
import numpy as np, torch
from safetensors import safe_open
from npux.diffusion.tpl_runtime import TemplateUNetRuntime
from npux.diffusion.unet import LabelEmb, TimestepEmb
from bench.bench_roll_forward import CKPT, LORA_HYPER, LORA_TSUKI, CACHE_DIR, pad8
raw=(ROOT/"artifacts/layout/_sample_trace_lora.b64").read_text().strip()
z=np.load(io.BytesIO(base64.b64decode(raw)))
xs=z["xs"].astype(np.float32); ts=z["t"].astype(np.float32)
ctx=z["ctx_pos"].astype(np.float32); y=np.ascontiguousarray(z["y_pos"].astype(np.float32))
rt=TemplateUNetRuntime(CKPT, str(ROOT/"artifacts/blobs/136x240_tpl"), str(ROOT/"artifacts/layout"), (136,240), loras=[(LORA_HYPER,0.8),(LORA_TSUKI,0.8)], transpose=True, cache_dir=str(CACHE_DIR))
t0=time.perf_counter(); rt.load(skip_names=[]); print("loaded %.1fs"%(time.perf_counter()-t0))
te,le=TimestepEmb(),LabelEmb()
with safe_open(CKPT,framework="pt") as f:
    g=lambda nm:f.get_tensor("model.diffusion_model."+nm).float()
    te.l0.weight.data,te.l0.bias.data=g("time_embed.0.weight"),g("time_embed.0.bias")
    te.l2.weight.data,te.l2.bias.data=g("time_embed.2.weight"),g("time_embed.2.bias")
    le.l0.weight.data,le.l0.bias.data=g("label_emb.0.0.weight"),g("label_emb.0.0.bias")
    le.l2.weight.data,le.l2.bias.data=g("label_emb.0.2.weight"),g("label_emb.0.2.bias")
xc=torch.from_numpy(np.ascontiguousarray(xs[0]))
with torch.no_grad(): emb=(te(torch.tensor([float(ts[0])]))+le(torch.from_numpy(y))).detach().float().numpy().astype(np.float32)
xp=pad8(xc.transpose(-1,-2)).contiguous().numpy()
t1=time.perf_counter(); out=rt.run(xp,0.0,ctx,emb=emb); print("run %.2fs"%(time.perf_counter()-t1))
eps=torch.from_numpy(out)[:,:,:240,:135].transpose(-1,-2).contiguous().numpy()
print("eps_absmax",float(np.abs(eps).max()))
rt.close()