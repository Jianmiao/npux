"""RSS 看门狗：进程内存超过阈值就主动退出，避免把整机内存打满导致掉线。

用法：在脚本顶部 `import bench.memguard`（导入即生效）。
阈值：环境变量 NPUX_RSS_MB，默认 4500；设为 0 关闭。
"""
from __future__ import annotations

import os
import threading
import time

LIMIT_MB = int(os.environ.get("NPUX_RSS_MB", "4500"))
MEMLOG = os.environ.get("NPUX_MEMLOG", "0") == "1"
_EVERY = float(os.environ.get("NPUX_MEMLOG_SEC", "3"))
_T0 = time.time()


def _watch() -> None:
    if LIMIT_MB <= 0:
        return
    try:
        import psutil
    except Exception:                                          # noqa: BLE001
        return
    p = psutil.Process(os.getpid())
    limit = LIMIT_MB * 1024 * 1024
    tick = 0
    while True:
        try:
            rss = p.memory_info().rss
        except Exception:                                      # noqa: BLE001
            return
        if rss > limit:
            print("[memguard] RSS %.0f MB 超过 %d MB，主动退出（避免整机内存打满）"
                  % (rss / 2 ** 20, LIMIT_MB), flush=True)
            os._exit(97)
        tick += 1
        if MEMLOG and tick % max(1, int(_EVERY * 2)) == 0:
            print("[mem] %5.1fs RSS %5.0f MB" % (time.time() - _T0, rss / 2 ** 20),
                  flush=True)
        time.sleep(0.5)


if LIMIT_MB > 0 and os.environ.get("NPUX_GUARD", "1") != "0":
    threading.Thread(target=_watch, daemon=True).start()