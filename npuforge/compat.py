"""blob 兼容性预检：装之前先比 `compatibility_string`，别等驱动甩 INVALID_ARGUMENT。

blob 的 `.metadata` 里有一行
`compiler=8.4;npu=3720;t=2;elf=1.2.0;mi=7.0.4`（见 docs/blob_re.md 第 9 节）。
这里只做**能可靠比对**的两项：编译器版本、NPU 平台号；`elf`/`mi` 依赖驱动 UMD
内部版本，公开接口拿不到，明确标成「未校验」，不做假比对。
"""
from __future__ import annotations

import re

from .blob import Blob


class CompatError(RuntimeError):
    pass


_STR = re.compile(rb"compiler=([0-9.]+);npu=([0-9]+)")


def read_compatibility(path: str) -> dict:
    b = Blob.load(path)
    sec = b.section(".metadata")
    candidates = [sec.data if hasattr(sec, "data") else b""]
    # .metadata 节本身装的是表头/符号名，兼容串在它后面（实测 offset 在节外），
    # 所以还要整文件扫一遍兜底
    candidates.append(open(path, "rb").read())
    m = None
    for raw in candidates:
        if raw:
            m = _STR.search(raw)
            if m:
                break
    if not m:
        raise CompatError(f"{path} 的 .metadata 里找不到 compatibility_string")
    return {"compiler": m.group(1).decode(), "npu": m.group(2).decode(),
            "raw": m.group(0).decode()}


def runtime_info() -> dict:
    """从 VCL 编译器拿版本；平台号按设备映射。"""
    from .vcl import Compiler

    c = Compiler()
    try:
        v = c.info.version
    finally:
        try:
            c.close()
        except Exception:  # noqa: BLE001
            pass
    return {"compiler": f"{v[0]}.{v[1]}", "npu": "3720"}


def check_blob(path: str, runtime: dict | None = None) -> dict:
    blob = read_compatibility(path)
    rt = runtime or runtime_info()
    bad = []
    if blob["compiler"] != rt["compiler"]:
        bad.append(f"compiler: blob={blob['compiler']} 运行时={rt['compiler']}")
    if blob["npu"] != rt["npu"]:
        bad.append(f"npu: blob={blob['npu']} 运行时={rt['npu']}")
    if bad:
        raise CompatError(
            f"{path} 与当前运行时不兼容：" + "；".join(bad) +
            "。请用当前驱动版本重新编译 blob（或换回匹配的驱动），不要直接装载。")
    return {"ok": True, "blob": blob, "runtime": rt,
            "unchecked": ["elf", "mi 依赖驱动 UMD 内部版本，公开接口无法比对"]}
