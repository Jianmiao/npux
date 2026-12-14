"""NFIR 契约自检：结构完整性、pending、round-trip hash、跨目录 hash 稳定性。

    python bench/check_nfir.py [--graphs DIR] [--out 契约.json]
"""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import npuforge.nf_load as nf
from npuforge.nfir import NFGraph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default=os.environ.get("NPUFORGE_GRAPHS") or nf.DEFAULT_GRAPHS)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "artifacts", "qwen35_4b.nfir"))
    a = ap.parse_args()

    ok = True
    for int8 in (False, True):
        if int8 and not os.path.isdir(os.path.join(a.graphs, "i8")):
            print("[i8] 跳过：该图集没有 i8/（例如 GGUF 派生集只出 f16）")
            continue
        g = nf._graph_of(None, 32, int8, gdir=a.graphs)
        segs = {s.backend: 0 for s in g.segments}
        for s in g.segments:
            segs[s.backend] = segs.get(s.backend, 0) + 1
        pend = g.pending()
        print(f"[{'i8' if int8 else 'f16'}] {g.summary()}")
        print(f"  落端：{segs}  链接 {len(g.links)} 条  判决 {len(g.verdicts)} 条")

        # round-trip：save → load → hash 必须一致
        with tempfile.TemporaryDirectory() as td:
            p = g.save(os.path.join(td, "x.nfir"))
            g2 = NFGraph.load(p)
            same = g.graph_hash() == g2.graph_hash()
            print(f"  round-trip hash {'一致' if same else '不一致'} ({g.graph_hash()[:12]})")
            ok &= same
            # 结构等价：段数/边数/判决数
            ok &= (len(g.segments) == len(g2.segments) and len(g.links) == len(g2.links)
                   and len(g.verdicts) == len(g2.verdicts))

        # 跨目录稳定性：root 换掉不该改 hash
        g3 = nf._graph_of(None, 32, int8, gdir=r"D:\elsewhere\gguf_decode")
        stable = g.graph_hash() == g3.graph_hash()
        print(f"  换产物目录后 hash {'不变' if stable else '变了（不该）'}")
        ok &= stable

        if pend:
            print(f"  ⚠ pending {len(pend)} 段：{pend[:5]}")

        if not int8:
            p = g.save(a.out)
            print(f"  契约写入 {p}")

    print("\n自检" + ("通过" if ok else "失败"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())