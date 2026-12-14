"""R9 验收：一组变长输入（8..600）用户侧不指定 shape 就能跑。

桶来自默认表；未命中桶应自动编译，超过最大桶回退 CPU，已预热桶不受影响。
输出命中率、每档落点与耗时到 bench/p5_buckets.json。
"""
import json
import os
import sys
import time

import numpy as np

ROOT = r"E:\Intel NPU推理后端自建"
sys.path.insert(0, ROOT)
import npuforge as nf  # noqa: E402
from bench.harness import compare  # noqa: E402

CFG = dict(model_type="llama", hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
           num_key_value_heads=2, intermediate_size=64, rms_norm_eps=1e-6)
P = os.path.join(ROOT, "bench", "artifacts", "p2", "llama_tiny.safetensors")
LENS = [8, 12, 17, 23, 31, 47, 63, 65, 95, 127, 129, 191, 255, 257, 383, 511, 512, 600]

m = nf.load(P, config=CFG, device="npu")
t_warm = time.perf_counter()
warmed = m.warm_buckets()
warm_ms = (time.perf_counter() - t_warm) * 1000

rows = []
for seq in LENS:
    x = np.random.RandomState(seq).randn(1, seq, 32).astype(np.float32)
    r = compare({"run": lambda: m.run({"hidden": x})}, reps=3, warmup=1)
    y = list(m.run({"hidden": x}).values())[0]
    ms = r["results"]["run"]["median_ms"]
    rows.append({"seq": seq, "bucket": m.stats["last_bucket"], "ms": round(ms, 1),
                 "out": list(np.asarray(y).shape), "shape_ok": list(np.asarray(y).shape) == [1, seq, 32]})

s = m.summary()
m.close()
rep = {"warmed": warmed, "warm_ms": round(warm_ms, 1), "rows": rows,
       "stats": s["stats"], "hit_rate": s["hit_rate"],
       "pass": all(r["shape_ok"] for r in rows)}
print(json.dumps({k: rep[k] for k in ("warmed", "warm_ms", "hit_rate", "stats", "pass")},
                 ensure_ascii=False))
print("落点:", {r["seq"]: r["bucket"] for r in rows})
json.dump(rep, open(os.path.join(ROOT, "bench", "p5_buckets.json"), "w", encoding="utf-8"),
          indent=2, ensure_ascii=False)
