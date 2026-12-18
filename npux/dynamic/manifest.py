"""动态权重 manifest 的读写与公共常量。"""

from __future__ import annotations

import json
import os

MANIFEST_VERSION = 1
ALIGN = 256


def load_manifest(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        m = json.load(f)
    if int(m.get("manifest_version", 0)) != MANIFEST_VERSION:
        raise ValueError(
            f"不支持的 manifest_version={m.get('manifest_version')!r}（期望 {MANIFEST_VERSION}）：{path}"
        )
    if not m.get("segments"):
        raise ValueError(f"manifest 没有 segments：{path}")
    return m


def save_manifest(manifest: dict, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def align_up(n: int, align: int = ALIGN) -> int:
    return (int(n) + align - 1) // align * align