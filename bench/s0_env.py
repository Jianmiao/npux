"""S0-1：工具链与环境快照。

一条命令复现「这台机器能编 C++、能跑 CMake/Ninja、三个后端设备都在」这个事实。
数据落 bench/s0_env.json，供后续阶段判断环境是否被改坏。
"""

import json
import os
import platform
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "bench", "s0_env.json")


def _run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return (p.stdout or p.stderr).strip().splitlines()[:3]
    except Exception as e:
        return [f"ERR {e!r}"]


def _vswhere():
    p = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    if not os.path.exists(p):
        return {}
    try:
        out = subprocess.run(
            [p, "-products", "*", "-format", "json"], capture_output=True, text=True, timeout=30
        ).stdout
        data = json.loads(out or "[]")
        return {d["installationPath"]: d.get("installationVersion") for d in data}
    except Exception as e:
        return {"err": repr(e)}


def _find_cl(install_root):
    """在 VS 安装目录里找 MSVC 的 cl.exe。"""
    best = ""
    for base, dirs, files in os.walk(install_root):
        if "cl.exe" in files and base.lower().endswith(os.path.join("bin", "hostx64", "x64").lower()):
            best = os.path.join(base, "cl.exe")
    return best


def main():
    info = {
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "python_exe": sys.executable,
        "cwd_ok": os.path.basename(ROOT) == "Intel NPU推理后端自建",
    }

    vs = _vswhere()
    info["visual_studio"] = vs
    cl = ""
    for root in vs:
        if os.path.isdir(root):
            cl = _find_cl(root) or cl
    info["cl_exe"] = cl
    info["cl_version"] = _run([cl]) if cl else ["missing"]

    info["windows_sdk"] = sorted(
        d for d in os.listdir(r"C:\Program Files (x86)\Windows Kits\10\Include")
    ) if os.path.isdir(r"C:\Program Files (x86)\Windows Kits\10\Include") else []

    info["cmake"] = shutil.which("cmake") or ""
    info["ninja"] = shutil.which("ninja") or ""
    info["cmake_version"] = _run(["cmake", "--version"]) if info["cmake"] else []
    info["ninja_version"] = _run(["ninja", "--version"]) if info["ninja"] else []

    try:
        import openvino
        info["openvino"] = openvino.__version__
        core = openvino.Core()
        info["openvino_devices"] = core.available_devices
    except Exception as e:
        info["openvino"] = f"ERR {e!r}"

    try:
        import numpy
        import torch
        info["numpy"] = numpy.__version__
        info["torch"] = torch.__version__
    except Exception:
        pass

    # Level Zero 设备
    try:
        sys.path.insert(0, ROOT)
        from npuforge.device import open_devices

        devs = open_devices()
        info["l0_devices"] = {f"0x{did:04X}": d.label for did, d in devs.items()}
    except Exception as e:
        info["l0_devices"] = f"ERR {e!r}"

    # 磁盘
    try:
        import ctypes
        info["disk_free_gb"] = {}
        for letter in ("C", "E"):
            free = ctypes.c_ulonglong(0)
            ctypes.windll.kernel32.GetDiskFreeSpaceExW(
                ctypes.c_wchar_p(f"{letter}:\\"), None, None, ctypes.byref(free)
            )
            info["disk_free_gb"][letter] = round(free.value / (1 << 30), 1)
    except Exception:
        pass

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print(json.dumps(info, ensure_ascii=False, indent=2))
    print(f"\n-> {OUT}")

    checks = {
        "MSVC cl.exe": bool(cl),
        "Windows SDK": bool(info["windows_sdk"]),
        "CMake": bool(info["cmake"]),
        "Ninja": bool(info["ninja"]),
        "OpenVINO 三设备": info.get("openvino_devices") == ["CPU", "GPU", "NPU"],
        "Level Zero 双设备": isinstance(info.get("l0_devices"), dict)
                             and len(info["l0_devices"]) == 2,
    }
    print("\n" + "-" * 40)
    bad = 0
    for k, v in checks.items():
        print(f"  {'OK  ' if v else 'FAIL'} {k}")
        bad += 0 if v else 1
    print(f"\n{len(checks) - bad}/{len(checks)} 项就绪")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
