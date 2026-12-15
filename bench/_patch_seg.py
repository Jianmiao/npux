from pathlib import Path
p = Path("npuforge/diffusion/segments.py")
s = p.read_text(encoding="utf-8")

s = s.replace('''def build_segments(m):
    """[(名字, 模块, 输入名, 所属段, 输入通道, 空间 level, 输出通道)]。"""
    segs = [("conv_in", _ConvIn(m), ["x"], "head", 4, 0, 320)]''','''def build_segments(m):
    """[(名字, 模块, 输入名, 所属段, 输入通道, 空间 level, 输出通道, 是否产出 skip)]。

    第 8 位很关键：一个 DownBlock 会被拆成 res / tr 两段，只有整块的**最后一段**
    才是真正的 skip；按段收集会把同一个张量收两遍，up 时 channels 全错位。
    """
    segs = [("conv_in", _ConvIn(m), ["x"], "head", 4, 0, 320, True)]''')

s = s.replace('''            segs.append((f"in{i}_down", _Down(blk), ["x"], "head", ch, lvl, ch))
            lvl += 1
            continue
        ci = int(blk.res.c1.in_channels)
        segs.append((f"in{i}_res", _Res(blk.res), ["x", "emb"], "head", ci, lvl, int(blk.res.c2.out_channels)))
        ch = int(blk.res.c2.out_channels)
        if blk.tr is not None:
            segs.append((f"in{i}_tr", _Tr(blk.tr), ["x", "ctx"], "head", ch, lvl, ch))
    segs.append(("mid", _Mid(m.mid), ["x", "emb", "ctx"], "mid", 1280, lvl, 1280))''','''            segs.append((f"in{i}_down", _Down(blk), ["x"], "head", ch, lvl, ch, True))
            lvl += 1
            continue
        ci = int(blk.res.c1.in_channels)
        segs.append((f"in{i}_res", _Res(blk.res), ["x", "emb"], "head", ci, lvl,
                     int(blk.res.c2.out_channels), blk.tr is None))
        ch = int(blk.res.c2.out_channels)
        if blk.tr is not None:
            segs.append((f"in{i}_tr", _Tr(blk.tr), ["x", "ctx"], "head", ch, lvl, ch, True))
    segs.append(("mid", _Mid(m.mid), ["x", "emb", "ctx"], "mid", 1280, lvl, 1280, False))''')

s = s.replace('''        segs.append((f"out{i}", _Up(blk), ["x", "skip", "emb", "ctx"], "tail", ci, lvl, co))''','''        segs.append((f"out{i}", _Up(blk), ["x", "skip", "emb", "ctx"], "tail", ci, lvl, co, False))''')
s = s.replace('''    segs.append(("out", _Out(m), ["x"], "tail", 320, 0, 4))''','''    segs.append(("out", _Out(m), ["x"], "tail", 320, 0, 4, False))''')

s = s.replace('''        for name, mod, inames, _part, ci, lvl, co in self.segs:''','''        for name, mod, inames, _part, ci, lvl, co, _emit in self.segs:''')

s = s.replace('''        hs = [h]
        for name, _mod, _in, part, *_ in self.segs:
            if part != "head" or name == "conv_in":
                continue
            if name.endswith("_res"):
                h = call(name, x=h, emb=emb)
            elif name.endswith("_tr"):
                h = call(name, x=h, ctx=ctx)
            else:
                h = call(name, x=h)
            hs.append(h)''','''        hs = [h]
        for name, _mod, _in, part, _ci, _lvl, _co, emit in self.segs:
            if part != "head" or name == "conv_in":
                continue
            if name.endswith("_res"):
                h = call(name, x=h, emb=emb)
            elif name.endswith("_tr"):
                h = call(name, x=h, ctx=ctx)
            else:
                h = call(name, x=h)
            if emit:
                hs.append(h)''')
p.write_text(s, encoding="utf-8")
print("ok", s.count("emit"))
