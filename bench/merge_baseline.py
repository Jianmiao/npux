"""把分设备跑出来的基线碎片合并成一份 s0_baseline_ov.json。

拆开跑是因为 NPU 首次编译与实际推理的耗时会拖长单次会话，
分设备跑可以避免一次调用超时导致整批数据丢失。
"""

import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "bench")
FINAL = os.path.join(BENCH, "s0_baseline_ov.json")

DEVICE_ORDER = ["CPU", "GPU", "NPU", "AUTO"]


def load(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def main():
    merged = {"models": {}}
    sources = sorted(glob.glob(os.path.join(BENCH, "_tmp_*.json")))
    if os.path.exists(FINAL):
        base = load(FINAL)
        if base:
            merged = base

    for p in sources:
        d = load(p)
        if not d:
            continue
        merged.setdefault("openvino", d.get("openvino"))
        merged.setdefault("available_devices", d.get("available_devices"))
        for name, entry in d.get("models", {}).items():
            slot = merged["models"].setdefault(name, {"devices": {}})
            slot.update({k: v for k, v in entry.items() if k != "devices"})
            slot.setdefault("devices", {}).update(entry.get("devices", {}))

    # 统一设备顺序，便于阅读
    for name, entry in merged["models"].items():
        devs = entry.get("devices", {})
        entry["devices"] = {d: devs[d] for d in DEVICE_ORDER if d in devs}

    with open(FINAL, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=2)

    print(f"{'model':16s} {'dev':5s} {'compile_ms':>11s} {'median_ms':>10s} {'min_ms':>9s}")
    print("-" * 60)
    for name, entry in merged["models"].items():
        for dev, r in entry.get("devices", {}).items():
            if r.get("ok"):
                print(f"{name:16s} {dev:5s} {r.get('compile_ms', -1):11.1f} "
                      f"{r.get('median_ms', -1):10.3f} {r.get('min_ms', -1):9.3f}")
            else:
                print(f"{name:16s} {dev:5s} {'FAIL':>11s}  {str(r.get('error', ''))[:40]}")
    print(f"\n合并结果 -> {FINAL}  (来源 {len(sources)} 个碎片)")


if __name__ == "__main__":
    main()
