from pathlib import Path
p = Path("bench/diag_unet_seg.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''        out = torch.from_numpy(next(iter(net.run(feeds).values())))''',
'''        out = torch.from_numpy(next(iter(net.run(feeds).values()))).float()''')
s = s.replace('''            args_in = [kw[k] for k in inames]''',
'''            args_in = [kw[k].float() for k in inames]''')
s = s.replace('''        h = out if "skip" not in inames else out''','''        h = out''')
p.write_text(s, encoding="utf-8")
print("ok")
