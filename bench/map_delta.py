"""用「互不相同的增量」一次性解出整段参数的落点映射。

原理：给参数第 i 个元素加 delta_i = 1 + k*step（f16 精确可表示），
编译后读取 ConstIO 里变化过的槽位，用 (新值-旧值) 反推 delta_i → 得到 i。
一次编译解 320 个元素，比逐个扰动（320 次编译）快两个数量级。

用法：
  python bench/map_delta.py gamma      # n1.weight / n2.weight
  python bench/map_delta.py bias       # n1.bias / n2.bias / c1.bias / emb.bias / c2.bias
  python bench/map_delta.py emb        # emb.weight 行/列结构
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
STEP = 0.125


def compile_with(mod, inames, xs):
    return compile_segment(mod, inames, xs, "float16")[0]


def changed_slots(a: bytes, b: bytes):
    """返回 [(字节位置, 宽)]，只统计 2/4 字节宽度的小改动。"""
    d = np.frombuffer(a, np.uint8) != np.frombuffer(b, np.uint8)
    idx = np.flatnonzero(d)
    if idx.size == 0:
        return []
    out, s = [], idx[0]
    for i in range(1, idx.size):
        if idx[i] != idx[i - 1] + 1:
            out.append((int(s), int(idx[i - 1] - s + 1)))
            s = idx[i]
    out.append((int(s), int(idx[-1] - s + 1)))
    return out


def decode16(old: bytes, new: bytes, pos: int):
    o = np.frombuffer(old[pos:pos + 2], "<f2")[0].astype(np.float32)
    n = np.frombuffer(new[pos:pos + 2], "<f2")[0].astype(np.float32)
    return float(o), float(n)


def decode32(old: bytes, new: bytes, pos: int):
    o = np.frombuffer(old[pos:pos + 4], "<f4")[0]
    n = np.frombuffer(new[pos:pos + 4], "<f4")[0]
    return float(o), float(n)


def ident(v, base):
    d = (v - base) / STEP
    return int(round(d))


def run_vec(name, kind, deltas_fn, base_mod, inames, xs, old, widths, total):
    m2 = copy.deepcopy(base_mod)
    p = m2.get_parameter(name)
    n = p.numel()
    with torch.no_grad():
        flat = p.reshape(-1)
        for i in range(n):
            flat[i] = flat[i] + deltas_fn(i)
    bl = compile_with(m2, inames, xs)
    new = get_section(bl, ".data.ConstIO")
    out = {}
    for pos, w in changed_slots(old, new):
        if w in widths:
            dec = decode16 if w == 2 else decode32
            o, nv = dec(old, new, pos)
            i = ident(nv - o, 1.0)
            if 0 <= i < n:
                out.setdefault(pos, (i, o, nv, w))
    print("\n%s：%d 个元素落在 %d 个槽位" % (name, n, len(out)))
    slots = sorted(out.items())
    # 打印前若干与末若干
    for pos, (i, o, nv, w) in slots[:6]:
        print("  @%-8d ← 元素 %-4d (%.6f→%.6f, %dB)" % (pos, i, o, nv, w))
    print("  ...")
    for pos, (i, o, nv, w) in slots[-4:]:
        print("  @%-8d ← 元素 %-4d (%.6f→%.6f, %dB)" % (pos, i, o, nv, w))
    got = {i for _, (i, *_r) in slots}
    print("  覆盖 %d/%d，缺失 %s" % (len(got), n,
                                 sorted(set(range(n)) - got)[:12]))
    dst = os.path.join(ROOT, "artifacts", "layout",
                       "delta_%s_%s.json" % (name.replace(".", "_"), kind))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    json.dump({"%d" % i: pos for pos, (i, *_r) in slots}, open(dst, "w"))
    print("  映射已存", dst)
    # 位置序列的相对步长，暴露结构（等距 / 有间隔 / 跳变）
    seq = sorted((i, pos) for pos, (i, *_r) in slots)
    steps = [seq[k + 1][1] - seq[k][1] for k in range(len(seq) - 1)]
    from collections import Counter as C
    print("  步长分布：%s" % C(steps).most_common(5))
    jump = [(seq[k][0], steps[k]) for k in range(len(steps))
            if steps[k] not in (steps[0],)]
    print("  异常步长处（元素号, 步长）：%s" % jump[:12])
    return slots


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "gamma"
    with safe_open(CKPT, framework="pt") as f:
        seg = next(s for s in SC.scan(f) if s[0] == "in1_res")
        mod, inames = SC.build(f, seg, None, torch.float32)
    mod.eval()
    torch.manual_seed(0)
    xs = [torch.randn(1, 320, 135, 240), torch.randn(1, 1280)]
    old = get_section(compile_with(mod, inames, xs), ".data.ConstIO")

    if mode == "gamma":
        for nm in ("n1.weight", "n2.weight"):
            run_vec(nm, "f16", lambda i: 1.0 + STEP * i, mod, inames, xs,
                    old, (2,), 320)
    elif mode == "bias":
        for nm in ("n1.bias", "n2.bias", "c1.bias", "emb.bias", "c2.bias"):
            run_vec(nm, "f32", lambda i: 1.0 + STEP * i, mod, inames, xs,
                    old, (3, 4), 320)
    elif mode == "emb":
        p = dict(mod.named_parameters())["emb.weight"]
        print("emb.weight %s" % (tuple(p.shape),))
        # 行标识：每行整体加不同常量
        m2 = copy.deepcopy(mod)
        with torch.no_grad():
            q = m2.get_parameter("emb.weight")
            for r in range(q.shape[0]):
                q[r] += 1.0 + STEP * (r % 200)
        bl = compile_with(m2, inames, xs)
        new = get_section(bl, ".data.ConstIO")
        d = np.frombuffer(old, np.uint8) != np.frombuffer(new, np.uint8)
        idx = np.flatnonzero(d)
        print("  行扰动：%d B 变化，跨度 %d..%d" % (idx.size, idx[0], idx[-1]))
        # 取每个变化区的起点，解码行号
        starts = []
        s = idx[0]
        for i in range(1, idx.size):
            if idx[i] != idx[i - 1] + 1:
                starts.append(s)
                s = idx[i]
        starts.append(s)
        rows = {}
        for pos in starts[:4000]:
            o, nv = decode16(old, new, pos)
            r = ident(nv - o, 1.0)
            if 0 <= r < 320:
                rows.setdefault(r, []).append(pos)
        print("  行首位置（前 8 行）：%s" % {r: rows[r][:2] for r in sorted(rows)[:8]})
        firsts = {r: min(v) for r, v in rows.items()}
        rs = sorted(firsts)
        print("  行 0/1/2/159/160/161/319 起点：%s"
              % {r: firsts.get(r) for r in (0, 1, 2, 159, 160, 161, 319)})
        diffs = {r: firsts[r] - firsts[r - 1] for r in rs if r - 1 in firsts}
        from collections import Counter
        print("  相邻行距分布：%s" % Counter(diffs.values()).most_common(6))
        # 列结构：同一行内每个 128 列块加不同常量
        m3 = copy.deepcopy(mod)
        with torch.no_grad():
            q = m3.get_parameter("emb.weight")
            for c in range(0, q.shape[1], 128):
                q[:, c:c + 128] += 1.0 + STEP * (c // 128)
        bl3 = compile_with(m3, inames, xs)
        new3 = get_section(bl3, ".data.ConstIO")
        colrows = changed_slots(old, new3)
        print("  列块扰动：%d 个变化区（前 6 %s）" % (len(colrows), colrows[:6]))
        cid = {}
        for pos, w in colrows[:6000]:
            if w != 2:
                continue
            o, nv = decode16(old, new3, pos)
            c = ident(nv - o, 1.0)
            if 0 <= c < 10:
                cid.setdefault(c, 0)
                cid[c] += 1
        print("  列块 → 变化点数：%s" % cid)


if __name__ == "__main__":
    main()