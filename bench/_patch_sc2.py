from pathlib import Path
p = Path("npuforge/diffusion/seg_compile.py")
s = p.read_text(encoding="utf-8")

# scan: 补 xch（第 9 位）
s = s.replace('''    segs = [("conv_in", "conv_in", f"{prefix}input_blocks.0.0.", 4, 0, 320, ["x"], True)]''',
'''    segs = [("conv_in", "conv_in", f"{prefix}input_blocks.0.0.", 4, 0, 320, ["x"], True, 4)]''')
s = s.replace('''            segs.append((f"in{i}_down", "down", pre + "0.", ch, lvl, ch, ["x"], True))''',
'''            segs.append((f"in{i}_down", "down", pre + "0.", ch, lvl, ch, ["x"], True, ch))''')
s = s.replace('''        segs.append((f"in{i}_res", "res", pre + "0.", ci, lvl, co, ["x", "emb"], not has_tr))''',
'''        segs.append((f"in{i}_res", "res", pre + "0.", ci, lvl, co, ["x", "emb"], not has_tr, ci))''')
s = s.replace('''            segs.append((f"in{i}_tr", "tr", pre + "1.", co, lvl, co, ["x", "ctx"], True))''',
'''            segs.append((f"in{i}_tr", "tr", pre + "1.", co, lvl, co, ["x", "ctx"], True, co))''')
s = s.replace('''    segs.append(("mid", "mid", f"{prefix}middle_block.", 1280, lvl, 1280, ["x", "emb", "ctx"], False))''',
'''    segs.append(("mid", "mid", f"{prefix}middle_block.", 1280, lvl, 1280, ["x", "emb", "ctx"], False, 1280))
    prev_co = 1280''')
s = s.replace('''        segs.append((f"out{i}", "up", pre, ci, lvl, co, ["x", "skip", "emb", "ctx"], False))''',
'''        segs.append((f"out{i}", "up", pre, ci, lvl, co, ["x", "skip", "emb", "ctx"], False, prev_co))
        prev_co = co''')
s = s.replace('''    segs.append(("out", "out", f"{prefix}out.", 320, 0, 4, ["x"], False))''',
'''    segs.append(("out", "out", f"{prefix}out.", 320, 0, 4, ["x"], False, 320))''')

# build / make_samples 解包补一位
s = s.replace('''    _name, kind, pre, ci, _lvl, co, inames, _emit = seg''',
'''    _name, kind, pre, ci, _lvl, co, inames, _emit, _xch = seg''')
s = s.replace('''def make_samples(inames, seg, latent):
    _n, _k, _p, ci, lvl, co, _i, _e = seg
    h, w = latent if isinstance(latent, (tuple, list)) else (latent, latent)
    sh, sw = max(1, h >> lvl), max(1, w >> lvl)
    x = torch.zeros(1, co if "skip" in inames else ci, sh, sw)''',
'''def make_samples(inames, seg, latent):
    from .segments import seg_samples
    _n, _k, _p, ci, lvl, co, _i, _e, xch = seg
    return seg_samples(inames, ci, lvl, co, xch, latent)


def _unused_make_samples(inames, seg, latent):
    _n, _k, _p, ci, lvl, co, _i, _e, xch = seg
    h, w = latent if isinstance(latent, (tuple, list)) else (latent, latent)
    sh, sw = max(1, h >> lvl), max(1, w >> lvl)
    x = torch.zeros(1, co if "skip" in inames else ci, sh, sw)''')
s = s.replace('''def _cost(seg):
    kind, ci = seg[1], seg[3]''','''def _cost(seg):
    kind, ci = seg[1], seg[3]''')
p.write_text(s, encoding="utf-8")
print("ok", s.count("xch"))
