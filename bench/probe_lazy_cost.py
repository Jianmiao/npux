"""拆解 DynamicUNetRuntime 懒加载重图成本：open / queue / exec_list / close。"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("NPUX_RSS_MB", "14000")
import numpy as np
from npux.diffusion.dyn_runtime import DynamicUNetRuntime

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")
INDEX = os.path.join(ROOT, "artifacts", "blobs", "136x240_dyn", "index.json")
rt = DynamicUNetRuntime(CKPT, INDEX, loras=None, log=lambda *x: None)
m = rt._meta["in4_tr"]
for rep in range(2):
    t0 = time.perf_counter(); g = rt._open_graph("in4_tr"); t1 = time.perf_counter()
    g._ensure_pipeline(); t2 = time.perf_counter()
    g._exec_list(); t3 = time.perf_counter()
    seg = next(s for s in rt.index["segments"] if s["name"] == "in4_tr")
    feeds = {a.name: np.zeros(a.shape, np.float32) for a in g.inputs if a.name in seg["inames"]}
    g.run(feeds); t4 = time.perf_counter()
    g.close(); t5 = time.perf_counter()
    print(f"rep{rep}: open={t1-t0:.3f} queue={t2-t1:.3f} exec_list={t3-t2:.3f} "
          f"run={t4-t3:.3f} close={t5-t4:.3f} total_reload={t5-t0:.3f}", flush=True)
rt.close()