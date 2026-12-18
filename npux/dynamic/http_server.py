"""独立 HTTP 服务适配器：把 WeightPack 暴露为 /info、/health、/run。

不依赖 ComfyUI / ONNX / torch，只用标准库 + numpy；输入输出使用 JSON +
base64 编码的 ndarray（dtype/shape/原始字节，或 base64 的 .npy 字节）：

POST /run
{
  "inputs": {
    "x": {"dtype": "float32", "shape": [1, 4], "data_b64": "..."}
  },
  "plan": {"default": "npu", "segments": {}}
}

响应：
{
  "outputs": {"out": {"dtype": "float32", "shape": [1, 3], "data_b64": "..."}},
  "avg_wall_s": ...,
  "record": [...]
}
"""

from __future__ import annotations

import base64
import io
import json
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from .auto_plan import resolve_route_plan
from .runtime import DynamicModelRuntime
from .segment_graph import NPUExecutor, RoutePlan, SegmentGraph
from .weightpack import WeightPack


def encode_arrays(arrays) -> dict:
    """{name: ndarray} → JSON 可序列化的 {name: {dtype, shape, data_b64}}。"""
    out = {}
    for name, arr in arrays.items():
        a = np.ascontiguousarray(np.asarray(arr))
        out[str(name)] = {
            "dtype": str(a.dtype),
            "shape": list(a.shape),
            "data_b64": base64.b64encode(a.tobytes()).decode("ascii"),
        }
    return out


def decode_arrays(payload: dict) -> dict[str, np.ndarray]:
    """逆操作；同时支持值是 base64(.npy 字节) 的简写。"""
    if not isinstance(payload, dict):
        raise ValueError("inputs 必须是 {name: {dtype, shape, data_b64}} 对象")
    out = {}
    for name, spec in payload.items():
        if isinstance(spec, str):
            arr = np.load(io.BytesIO(base64.b64decode(spec)), allow_pickle=False)
        elif isinstance(spec, dict):
            if "data_b64" not in spec or "dtype" not in spec or "shape" not in spec:
                raise ValueError(f"输入 {name!r} 缺少 dtype/shape/data_b64")
            raw = base64.b64decode(spec["data_b64"])
            arr = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(tuple(spec["shape"])).copy()
        else:
            raise ValueError(f"输入 {name!r} 格式不支持：{type(spec).__name__}")
        out[str(name)] = arr
    return out


class PackService:
    """把 WeightPack + SegmentGraph + 后端 executor 封成线程内可调用的服务对象。

    HTTP handler 之外也可直接被其他 Python 服务/测试复用。
    - 不传 executors 时按 plan 按需创建 NPU runtime 与 CPU/GPU IRSegmentExecutor；
      只有 plan 真的用到 NPU 才打开 NPU runtime；
    - 默认 ``fallback="cpu"``：NPU 段执行失败时自动回退 CPU 自研 IR 执行（需 pack 含 IR 图）；
      传 ``fallback=None`` 可关闭。
    """

    def __init__(self, pack: WeightPack | str | None = None, *,
                 executors=None, runtime=None, plan=None,
                 runtime_kwargs: dict | None = None, fallback=None, log=print):
        if pack is None:
            raise ValueError("PackService 需要 pack 或 executors")
        self.pack = pack if isinstance(pack, WeightPack) else WeightPack.load(pack)
        self.info_dict = self.pack.validate()
        self.pack_info = self.pack.info()
        self.graph = SegmentGraph.from_manifest(self.pack.to_manifest())
        self.log = log or (lambda _s: None)
        self.plan = resolve_route_plan(plan, self.graph, self.pack, log=self.log)
        self.plan.validate(self.graph.seg_by_name.keys())
        self.runtime = runtime
        self._owns_runtime = False
        self._runtime_kwargs = dict(runtime_kwargs or {})
        self._custom_executors = executors
        if executors is None and fallback is None:
            fallback = "cpu"
        self.fallback = fallback
        self._ir_execs: dict[str, object] = {}
        self.executors = executors if executors is not None else {}

    def _get_ir_exec(self, dev: str):
        from .ir_executor import IRSegmentExecutor

        dev = str(dev).lower()
        if dev not in ("cpu", "gpu"):
            raise ValueError(f"PackService fallback/plan 只支持 cpu/gpu，收到 {dev!r}")
        if dev not in self._ir_execs:
            self._ir_execs[dev] = IRSegmentExecutor(self.pack, device=dev, log=self.log)
        return self._ir_execs[dev]

    def _resolve_fallback(self, plan: RoutePlan):
        fb = self.fallback
        if not fb:
            return None
        if isinstance(fb, str):
            fdev = fb.lower()
            if fdev not in ("cpu", "gpu"):
                raise ValueError(f"fallback 只支持 cpu/gpu 或 executor，收到 {fb!r}")
            try:
                return self._get_ir_exec(fdev)
            except Exception as exc:  # noqa: BLE001
                self.log(f"[service] 警告：{fdev} 回退执行器不可用（{exc}）")
                return None
        return fb

    def _ensure_executors(self, plan: RoutePlan):
        if self._custom_executors is not None:
            return self._custom_executors, self._resolve_fallback(plan)
        needed = {plan.device_for(nm) for nm in self.graph.seg_by_name}
        ex_map: dict[str, object] = {}
        if "npu" in needed:
            if self.runtime is None:
                self.runtime = DynamicModelRuntime(
                    self.pack.pack_path or self.pack.base_dir, **self._runtime_kwargs
                )
                self._owns_runtime = True
            ex_map["npu"] = NPUExecutor(self.runtime)
        for dev in sorted(needed - {"npu"}):
            if dev not in ("cpu", "gpu"):
                raise ValueError(f"RoutePlan 使用了未知设备 {dev!r}；可用：npu / cpu / gpu")
            ex_map[dev] = self._get_ir_exec(dev)
        return ex_map, self._resolve_fallback(plan)

    def run(self, feeds: dict[str, np.ndarray], plan=None):
        use_plan = (resolve_route_plan(plan, self.graph, self.pack, log=self.log)
                    if plan is not None else self.plan)
        use_plan.validate(self.graph.seg_by_name.keys())
        rec: list[dict] = []
        ex_map, fb = self._ensure_executors(use_plan)
        t0 = time.perf_counter()
        outs = self.graph.run(ex_map, feeds, plan=use_plan, record=rec, fallback=fb)
        wall = time.perf_counter() - t0
        return outs, {"avg_wall_s": round(wall, 6), "record": rec, "plan": use_plan.to_dict()}

    def close(self):
        if self.runtime is not None and self._owns_runtime:
            self.runtime.close()
            self.runtime = None
            self._owns_runtime = False
        for ex in list(self._ir_execs.values()):
            try:
                ex.close()
            except Exception:  # noqa: BLE001
                pass
        self._ir_execs.clear()


class _Handler(BaseHTTPRequestHandler):
    server_version = "NPUX-WeightPack/1.0"

    def log_message(self, fmt, *args):  # noqa: A003
        svc = getattr(self.server, "service", None)
        if svc is not None and getattr(self.server, "verbose", False):
            svc.log(f"[http] {self.address_string()} - {fmt % args}")

    def _send_json(self, status: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        svc: PackService = self.server.service
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(200, {"status": "ok", "name": svc.pack.name})
        elif path == "/info":
            self._send_json(200, {"pack": svc.pack_info, "validate": svc.info_dict,
                                  "graph": {"inputs": svc.graph.inputs, "outputs": svc.graph.outputs,
                                            "topo_order": svc.graph.topo_order},
                                  "plan": svc.plan.to_dict()})
        else:
            self._send_json(404, {"error": f"未知路径 {path}；可用 GET /health, GET /info, POST /run"})

    def do_POST(self):  # noqa: N802
        svc: PackService = self.server.service
        path = self.path.split("?", 1)[0]
        if path != "/run":
            self._send_json(404, {"error": f"未知路径 {path}；可用 POST /run"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0") or 0)
            limit = int(getattr(self.server, "max_body_bytes", 512 * 1024 * 1024))
            if n <= 0 or n > limit:
                self._send_json(400, {"error": f"请求体大小非法/超限：{n}（上限 {limit}）"})
                return
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("请求体必须是 JSON 对象")
            feeds = decode_arrays(req.get("inputs", {}))
            outs, meta = svc.run(feeds, plan=req.get("plan"))
            self._send_json(200, {"outputs": encode_arrays(outs), **meta})
        except (ValueError, KeyError) as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            svc.log(f"[http] 500: {exc}\n{traceback.format_exc()}")
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})


class PackHTTPServer(HTTPServer):
    """单线程 HTTPServer（避免 NPU 图并发访问），绑定一个 PackService。"""

    allow_reuse_address = True

    def __init__(self, addr: tuple[str, int], service: PackService, *,
                 verbose: bool = False, max_body_bytes: int = 512 * 1024 * 1024):
        super().__init__(addr, _Handler)
        self.service = service
        self.verbose = verbose
        self.max_body_bytes = int(max_body_bytes)


def make_server(pack: WeightPack | str, host: str = "127.0.0.1", port: int = 8765, *,
                plan=None, executors=None, runtime=None, runtime_kwargs=None,
                fallback=None, log=print, verbose: bool = False) -> PackHTTPServer:
    svc = PackService(pack, executors=executors, runtime=runtime, plan=plan,
                      runtime_kwargs=runtime_kwargs, fallback=fallback, log=log)
    return PackHTTPServer((host, int(port)), svc, verbose=verbose)


def serve(pack: WeightPack | str, host: str = "127.0.0.1", port: int = 8765, **kwargs) -> None:
    srv = make_server(pack, host=host, port=port, **kwargs)
    svc = srv.service
    actual_host, actual_port = srv.server_address[:2]
    svc.log(f"[serve] {svc.pack.name} ({svc.pack.architecture}) on http://{actual_host}:{actual_port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        svc.log("[serve] 收到 Ctrl+C，关闭中…")
    finally:
        srv.server_close()
        svc.close()