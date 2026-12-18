"""ComfyUI prestartup 脚本：必须在 torch.xpu / ComfyUI 模型初始化之前构造 NPU 共享池。

ComfyUI main.py 会在导入 torch/comfy 主流程之前执行 custom_nodes 下各插件的
prestartup_script.py；这里预建 DynamicUNetRuntime（5.12GB DRAM 池 + 合并 LoRA +
3x3 转置 + NPU 图预热）。之后的节点只复用这块池，不在运行期新建 NPU runtime。
"""
import os
import sys
import time
import traceback

_PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
if _PLUGIN_DIR not in sys.path:
    sys.path.insert(0, _PLUGIN_DIR)

try:
    import npux_plugin_runtime as npr

    t0 = time.perf_counter()
    st = npr.init_runtime_from_config()
    if st.get("ready"):
        print(
            f"[NPUX] prestartup ready in {time.perf_counter() - t0:.1f}s: "
            f"{npr.runtime_status_text()}",
            flush=True,
        )
    else:
        print(f"[NPUX] prestartup skipped/failed: {npr.runtime_status_text()}", flush=True)
except Exception:
    err = traceback.format_exc()
    try:
        with open(os.path.join(_PLUGIN_DIR, "prestartup_error.log"), "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]\n{err}\n")
    except Exception:
        pass
    print("[NPUX] prestartup script exception:\n" + err, flush=True)