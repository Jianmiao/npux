"""blob 兼容性预检：装之前先比 `compatibility_string`，别等驱动甩 INVALID_ARGUMENT。

3720 的兼容串在 `.metadata` 节外（见 docs/blob_re.md 第 9 节）；4000/5010/5020
的新格式 blob 把节名改成 `MetadataSection` / `compatibility_string`，没有
`.metadata` 节。这里统一按候选节名找，找不到再整文件扫。
只做**能可靠比对**的两项：编译器版本、NPU 平台号；`t`/`elf`/`mi` 属编译器
选 tile 或驱动 UMD 内部版本，公开接口拿不到全部语义，明确标成「未校验」。
"""
from __future__ import annotations

import re

from .blob import Blob


class CompatError(RuntimeError):
    pass


_STR = re.compile(rb"compiler=([0-9.]+);npu=([0-9]+)((?:;[a-zA-Z0-9_]+=[^;\x00\s\"']+)*)")
_EXTRA = re.compile(rb"([a-zA-Z0-9_]+)=([^;]+)")


def read_compatibility(path: str) -> dict:
    b = Blob.load(path)
    candidates = []
    for sec_name in (".metadata", "compatibility_string", "MetadataSection"):
        try:
            sec = b.section(sec_name)
        except KeyError:
            continue
        data = sec.data if hasattr(sec, "data") else b""
        if data:
            candidates.append(data)
        if sec_name == ".metadata":
            break
    # 兼容串可能落在节数据之外的填充区（3720 实测 offset 在节外），整文件兜底
    with open(path, "rb") as fp:
        candidates.append(fp.read())
    m = None
    for raw in candidates:
        if raw:
            m = _STR.search(raw)
            if m:
                break
    if not m:
        raise CompatError(f"{path} 里找不到 compatibility_string")
    extras = {k.decode(): v.decode() for k, v in
              _EXTRA.findall(m.group(3) or b"")}
    out = {"compiler": m.group(1).decode(), "npu": m.group(2).decode(),
           "raw": m.group(0).decode()}
    for key in ("t", "elf", "mi"):
        if key in extras:
            out[key] = extras[key]
    return out


def runtime_info(target=None) -> dict:
    """从 VCL 编译器拿版本；平台号按目标解析（env / 本机设备 / 默认 3720）。"""
    from .targets import resolve_target
    from .vcl import Compiler

    t = resolve_target(target)
    c = Compiler(target=t)
    try:
        v = c.info.version
    finally:
        try:
            c.close()
        except Exception:  # noqa: BLE001
            pass
    return {"compiler": f"{v[0]}.{v[1]}", "npu": t.platform,
            "target": t.name, "device_id": hex(t.device_id), "tiles": t.tiles}


def check_blob(path: str, runtime: dict | None = None, target=None) -> dict:
    blob = read_compatibility(path)
    rt = runtime or runtime_info(target)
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
            "unchecked": ["t 由编译器按目标平台决定",
                          "elf", "mi 依赖驱动 UMD 内部版本，公开接口无法比对"]}
