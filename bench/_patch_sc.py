from pathlib import Path
p = Path("npuforge/diffusion/seg_compile.py")
s = p.read_text(encoding="utf-8")

s = s.replace('''        res1 = ResBlock(1280, 1280)
        _load_res(res1, g, "2.")
        return nn.ModuleList([res0, tr, res1]), inames''','''        res1 = ResBlock(1280, 1280)
        _load_res(res1, g, "2.")
        return MidSeg(res0, tr, res1), inames''')

s = s.replace('''    if kind == "up":
        holder = nn.Module()
        holder.res = ResBlock(ci, co)
        _load_res(holder.res, g, "0.")
        holder.tr = None
        try:
            f.get_slice(pre + "1.proj_in.weight")
            holder.tr = SpatialTransformer(co, CTX_DIM, _heads(co), _depth(f, pre + "1."))
            _load_tr(holder.tr, g, "1.")
        except Exception:
            holder.tr = None
        holder.up = None
        try:
            f.get_slice(pre + "2.conv.weight")
            holder.up = Upsample(co)
            holder.up.conv.weight.data = g("2.conv.weight")
            holder.up.conv.bias.data = g("2.conv.bias")
        except Exception:
            holder.up = None
        return holder, inames''','''    if kind == "up":
        res = ResBlock(ci, co)
        _load_res(res, g, "0.")
        tr = None
        try:
            f.get_slice(pre + "1.proj_in.weight")
            tr = SpatialTransformer(co, CTX_DIM, _heads(co), _depth(f, pre + "1."))
            _load_tr(tr, g, "1.")
        except Exception:
            tr = None
        up = None
        try:
            f.get_slice(pre + "2.conv.weight")
            up = Upsample(co)
            up.conv.weight.data = g("2.conv.weight")
            up.conv.bias.data = g("2.conv.bias")
        except Exception:
            up = None
        return UpSeg(res, tr, up), inames''')

s = s.replace('''    if kind == "out":
        holder = nn.Module()
        holder.n_out = StaticGN(320, 32)
        holder.n_out.weight.data, holder.n_out.bias.data = g("0.weight"), g("0.bias")
        holder.conv_out = nn.Conv2d(320, 4, 3, padding=1)
        holder.conv_out.weight.data, holder.conv_out.bias.data = g("2.weight"), g("2.bias")
        return holder, inames''','''    if kind == "out":
        gn = StaticGN(320, 32)
        gn.weight.data, gn.bias.data = g("0.weight"), g("0.bias")
        conv = nn.Conv2d(320, 4, 3, padding=1)
        conv.weight.data, conv.bias.data = g("2.weight"), g("2.bias")
        return OutSeg(gn, conv), inames''')
p.write_text(s, encoding="utf-8")
print("patched", s.count("UpSeg"), s.count("MidSeg"), s.count("OutSeg"))
