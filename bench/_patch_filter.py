from pathlib import Path

# 1) 探针：按图的真实输入名过滤
q = Path("bench/probe_unet_seg.py")
t = q.read_text(encoding="utf-8")
t = t.replace('''    def call(name, **kw):
        if args.trace:
            print(f"    {name:<10} " + " ".join(f"{k}{tuple(v.shape)}" for k, v in kw.items()))
        return next(iter(nets[name].run(dict(kw)).values()))''',
'''    def call(name, **kw):
        net = nets[name]
        names = {a.name for a in net.inputs}
        feeds = {k: v for k, v in kw.items() if k in names}
        if args.trace:
            print(f"    {name:<10} " + " ".join(f"{k}{tuple(v.shape)}" for k, v in feeds.items()))
        return next(iter(net.run(feeds).values()))''')
q.write_text(t, encoding="utf-8")

# 2) 库里同样处理：图会剪掉没被用到的输入（320 级没有 attention，ctx 就没了）
p = Path("npuforge/diffusion/segments.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''        def call(name, **kw):
            # 图只有一个输出，名字被 IR 改写过，不按名字取
            return next(iter(self.nets[name].run(dict(kw)).values()))''',
'''        def call(name, **kw):
            # 图只有一个输出，名字被 IR 改写过，不按名字取；没被用到的输入会被
            # ONNX 剪掉（320 级没有 attention 就没有 ctx），所以先按图上的名字过滤
            net = self.nets[name]
            names = {a.name for a in net.inputs}
            return next(iter(net.run({k: v for k, v in kw.items() if k in names}).values()))''')
p.write_text(s, encoding="utf-8")
import py_compile
py_compile.compile(str(p), doraise=True)
print("ok")
