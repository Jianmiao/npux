"""位编码探针：9 次编译解出任意 320 长度参数的精确落点（不依赖数值解码）。

做法：第 b 轮把下标二进制第 b 位为 1 的元素整体 +3，diff 出变化字节；
逐字节累加位模式即得元素下标。
"""
from __future__ import annotations

import copy
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from npux.diffusion import seg_compile as SC                    # noqa: E402
from npux.diffusion.constio import get_section                   # noqa: E402
from npux.diffusion.segments import compile_segment             # noqa: E402

CKPT = (r"D:\ComfyUI_windows_portable_intel\ComfyUI\models\checkpoints"
        r"\🌟 「星」旗舰系列 Flagship Series_Ⅰ.safetensors")


def main(names):
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    xs = [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)]
    ref = np.frombuffer(get_section(compile_segment(mod, inames, xs, "float16")[0],
                                    ".data.ConstIO"), np.uint8)

    for name in names:
        p0 = dict(mod.named_parameters())[name]
        n = p0.numel()
        nbit = int(np.ceil(np.log2(max(n, 2))))
        acc = np.zeros(ref.size, np.int64)
        ok = True
        for b in range(nbit):
            m2 = copy.deepcopy(mod)
            with torch.no_grad():
                flat = m2.get_parameter(name).reshape(-1)
                for i in range(n):
                    if (i >> b) & 1:
                        flat[i] = flat[i] + 3.0
            ci = np.frombuffer(get_section(compile_segment(m2, inames, xs, "float16")[0],
                                           ".data.ConstIO"), np.uint8)
            if ci.size != ref.size:
                print("%s 第 %d 位：ConstIO 长度变化，跳过" % (name, b))
                ok = False
                break
            d = ci != ref
            acc += d.astype(np.int64) << b
        if not ok:
            continue
        touched = np.flatnonzero(acc)
        print("\n%s：%d 个变化字节，跨度 %d..%d"
              % (name, touched.size, touched.min(), touched.max()))
        mapping = {}
        # 把连续字节按 8 字节内的邻接合并为一个字段
        s = touched[0]
        groups = []
        for k in range(1, touched.size):
            if touched[k] != touched[k - 1] + 1:
                groups.append((int(s), int(touched[k - 1] + 1)))
                s = touched[k]
        groups.append((int(s), int(touched[-1] + 1)))
        print("  变化字段 %d 个，前 6：%s" % (len(groups), groups[:6]))
        for st, en in groups:
            v = acc[st:en]
            if np.all(v == v[0]):
                idx = int(v[0])
                mapping[str(idx)] = [st, en]
            else:
                mapping.setdefault("mixed", []).append([st, en, v.tolist()])
        good = {k: v for k, v in mapping.items() if k != "mixed"}
        print("  解析出 %d 个元素（目标 %d），索引范围 %s..%s"
              % (len(good), n, min(int(k) for k in good) if good else "-",
                 max(int(k) for k in good) if good else "-"))
        missing = sorted(set(range(n)) - {int(k) for k in good})
        print("  缺失 %d 个：%s" % (len(missing), missing[:10]))
        if "mixed" in mapping:
            print("  混合字段 %d 个：%s" % (len(mapping["mixed"]), mapping["mixed"][:3]))
        dst = os.path.join(ROOT, "artifacts", "layout",
                           "bits_%s.json" % name.replace(".", "_"))
        json.dump(good, open(dst, "w"))
        print("  已存", dst)


if __name__ == "__main__":
    main(sys.argv[1:] or ["n1.bias"])