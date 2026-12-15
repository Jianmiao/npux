from pathlib import Path
p = Path("npuforge/diffusion/seg_compile.py")
s = p.read_text(encoding="utf-8")
i = s.index("def _unused_make_samples")
j = s.index("def _job(task)")
s = s[:i] + s[j:]
p.write_text(s, encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True)
print("ok")

# 探针解包放宽到 9 位
q = Path("bench/probe_unet_seg.py")
t = q.read_text(encoding="utf-8")
t = t.replace("for name, kind, _p, _ci, _lvl, _co, inames, emit in segs:",
              "for name, kind, _p, _ci, _lvl, _co, inames, emit, _xch in segs:")
q.write_text(t, encoding="utf-8")
print("probe ok")
