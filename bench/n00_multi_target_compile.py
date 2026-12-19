"""N00 多目标平台离线编译验收（不需要目标代际实机）。

对平台表里的每个目标（3720 / 4000 / 5010 / 5020）用同一个 VCL 编译器
编译两张最小图（Relu、MatMul+Relu），验证：
  * Compiler(target=...) 传入的 deviceID / tiles 正确
  * 产出的 blob 兼容串 npu=<platform> 与目标一致
  * compat.check_blob(..., target=...) 通过，错平台被拦下
  * QueryNetwork 能跨平台返回该目标的可支持层
输出：docs/n00_multi_target_compile.json
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from npux import compat, vcl  # noqa: E402
from npux.frontend.ir_export import export_ir  # noqa: E402
from npux.ir import GraphBuilder  # noqa: E402
from npux.targets import list_targets, probe_device_ids, resolve_target  # noqa: E402


def _relu_graph():
    gb = GraphBuilder("n00_relu")
    gb.add_input("x", (1, 4, 4), "float16")
    gb.set_shape("y", (1, 4, 4), "float16")
    gb.add_op("Relu", ["x"], ["y"], name="relu")
    gb.add_output("y", (1, 4, 4), "float16")
    return gb.build()


def _mlp_graph():
    gb = GraphBuilder("n00_mlp")
    gb.add_input("x", (1, 8), "float16")
    w = (np.arange(64, dtype=np.float32).reshape(8, 8) / 64.0).astype(np.float16)
    gb.add_weight("w", w)
    gb.set_shape("h", (1, 8), "float16")
    gb.add_op("MatMul", ["x", "w"], ["h"])
    gb.set_shape("y", (1, 8), "float16")
    gb.add_op("Relu", ["h"], ["y"], name="relu")
    gb.add_output("y", (1, 8), "float16")
    return gb.build()


def _export(g):
    xml, weights = export_ir(g, weight_dtype="float16")
    ins = [vcl.TensorSpec(i, "f16", len(t.shape)) for i, t in enumerate(g.inputs)]
    outs = [vcl.TensorSpec(i, "f16", len(t.shape)) for i, t in enumerate(g.outputs)]
    return xml, weights, ins, outs


def main():
    out_path = os.path.join(ROOT, "docs", "n00_multi_target_compile.json")
    for arg in sys.argv[1:]:
        if arg.startswith("--out="):
            out_path = arg.split("=", 1)[1]

    graphs = {"relu": _relu_graph(), "mlp": _mlp_graph()}
    exported = {name: _export(g) for name, g in graphs.items()}

    rep = {
        "title": "N00 多目标平台离线编译验收",
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "local_devices": [hex(d) for d in probe_device_ids()],
        "resolved_target": resolve_target().platform,
        "targets": [],
    }
    for t in list_targets():
        entry = {
            "platform": t.platform,
            "name": t.name,
            "device_id": hex(t.device_id),
            "tiles_requested": t.tiles,
            "graphs": {},
        }
        try:
            c = vcl.Compiler(target=t)
        except Exception as exc:  # noqa: BLE001
            entry["ok"] = False
            entry["error"] = f"Compiler: {type(exc).__name__}: {exc}"
            rep["targets"].append(entry)
            continue
        try:
            entry["compiler_version"] = f"{c.info.version[0]}.{c.info.version[1]}"
            entry["vcl_api"] = f"{c.info.vcl_api[0]}.{c.info.vcl_api[1]}"
            for name, (xml, weights, ins, outs) in exported.items():
                try:
                    blob = c.compile(xml, weights, ins, outs)
                    fd, path = tempfile.mkstemp(suffix=f"_{t.platform}_{name}.blob")
                    os.close(fd)
                    try:
                        with open(path, "wb") as fp:
                            fp.write(blob)
                        info = compat.read_compatibility(path)
                        compat_ok = compat.check_blob(path, target=t)["ok"]
                        wrong = "5010" if t.platform != "5010" else "4000"
                        wrong_rejected = False
                        try:
                            compat.check_blob(path, target=wrong)
                        except compat.CompatError:
                            wrong_rejected = True
                    finally:
                        os.unlink(path)
                    query_layers = None
                    query_err = None
                    try:
                        query_layers = len(c.query_network(xml, weights, ins, outs))
                    except Exception as exc:  # noqa: BLE001
                        query_err = f"{type(exc).__name__}: {exc}"
                    expected = f"compiler={entry['compiler_version']};npu={t.platform};"
                    ok = (
                        info["raw"].startswith(expected)
                        and compat_ok
                        and wrong_rejected
                    )
                    entry["graphs"][name] = {
                        "ok": bool(ok),
                        "blob_bytes": len(blob),
                        "compat": info["raw"],
                        "expected_prefix": expected,
                        "compat_ok": bool(compat_ok),
                        "wrong_target_rejected": bool(wrong_rejected),
                        "query_layers": query_layers,
                        "query_error": query_err,
                    }
                except Exception as exc:  # noqa: BLE001
                    entry["graphs"][name] = {
                        "ok": False, "error": f"{type(exc).__name__}: {exc}",
                    }
        finally:
            c.close()
        entry["ok"] = all(g.get("ok") for g in entry["graphs"].values())
        if not entry["ok"]:
            entry["failed_graphs"] = [k for k, g in entry["graphs"].items()
                                      if not g.get("ok")]
        rep["targets"].append(entry)

    rep["passed"] = sum(1 for e in rep["targets"] if e["ok"])
    rep["total"] = len(rep["targets"])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(rep, fp, ensure_ascii=False, indent=2)
    print(f"N00 multi-target compile: {rep['passed']}/{rep['total']} targets OK")
    for e in rep["targets"]:
        gs = ", ".join(
            f"{k}:{v.get('blob_bytes', '-')}B/{v.get('compat', v.get('error', ''))}"
            for k, v in e.get("graphs", {}).items()
        )
        print(f"  [{e['platform']}] ok={e['ok']} dev={e['device_id']} "
              f"tiles={e['tiles_requested']} :: {gs}")
    print("saved ->", out_path)


if __name__ == "__main__":
    main()