"""NPUX 项目级热切换公共设施（不依赖 ComfyUI）。

把原来只在 ComfyUI-NPUX 插件里用到的热切编排下沉到核心：

* :class:`HotSwitchState`：活动 checkpoint / pool_generation / 切换次数跟踪；
* :class:`RuntimeBundleCache`：带 active 固定与 LRU 淘汰的 bundle 缓存
  （release 回调负责释放旧 bundle 占用的 NPU/DRAM 资源）；
* :func:`switch_unet_weights`：对 ``DynamicUNetRuntime`` 做同拓扑原地灌池，
  可选刷新池外小权重（如 TE/LE），失败时尝试回滚，池校验失败不改池；
* CLI：``python -m npux.hot_switch unet --from-ckpt ... --to-ckpt ...``。
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from time import perf_counter


class HotSwitchError(RuntimeError):
    """热切换失败（错误信息会标明原权重是否保持/已回滚）。"""


def checkpoint_key(path) -> str | None:
    """checkpoint 路径的统一缓存键（绝对路径 + normcase）。"""
    if not path:
        return None
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def bundle_cache_limit(default: int = 2) -> int:
    """bundle 缓存上限：环境变量 NPUX_BUNDLE_CACHE，默认 2（active + 1 个旧 bundle）。"""
    raw = os.environ.get("NPUX_BUNDLE_CACHE")
    if raw is None or raw == "":
        return max(1, int(default))
    try:
        return max(1, int(raw))
    except Exception:
        return max(1, int(default))


class HotSwitchState:
    """线程安全的运行期热切换状态。"""

    def __init__(self, active_path=None):
        self._lock = threading.RLock()
        self.startup_path = os.path.abspath(active_path) if active_path else None
        self.active_path = self.startup_path
        self.active_key = checkpoint_key(active_path)
        self.generation = 1 if active_path else 0
        self.switch_count = 0
        self.last_switch_s = None
        self.last_info = None
        self.last_error = None
        self.last_architecture = None
        self.active_bundle_key = None

    def is_active(self, path) -> bool:
        key = checkpoint_key(path)
        with self._lock:
            return key is not None and key == self.active_key

    def is_active_bundle(self, bundle_key) -> bool:
        with self._lock:
            return bundle_key is not None and bundle_key == self.active_bundle_key

    def commit(self, path=None, *, bundle_key=None, elapsed_s=None, info=None,
               architecture=None) -> dict:
        with self._lock:
            if path is not None:
                self.active_path = os.path.abspath(path)
                self.active_key = checkpoint_key(path)
            if bundle_key is not None:
                self.active_bundle_key = bundle_key
            self.generation += 1
            self.switch_count += 1
            self.last_switch_s = None if elapsed_s is None else round(float(elapsed_s), 3)
            self.last_info = dict(info or {})
            self.last_error = None
            self.last_architecture = architecture
            return self.snapshot()

    def fail(self, path, exc) -> None:
        with self._lock:
            self.last_error = {
                "path": os.path.abspath(os.fspath(path)) if path else None,
                "error": repr(exc),
                "at": time.time(),
            }

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "active_ckpt": self.active_path,
                "active_key": self.active_key,
                "startup_ckpt": self.startup_path,
                "generation": self.generation,
                "switch_count": self.switch_count,
                "last_switch_s": self.last_switch_s,
                "last_info": dict(self.last_info or {}),
                "last_error": dict(self.last_error) if self.last_error else None,
                "last_architecture": self.last_architecture,
                "active_bundle_key": self.active_bundle_key,
            }


class RuntimeBundleCache:
    """active 固定 + LRU 淘汰的 runtime/bundle 缓存。

    ``release(key, payload)`` 在淘汰/移除/清空时调用；异常会被记录到
    ``release_errors`` 而不打断后续淘汰。``max_size=None`` 时按
    ``NPUX_BUNDLE_CACHE`` 动态读取上限。
    """

    def __init__(self, max_size=None, release=None, *, default_max_size: int = 2):
        self._lock = threading.RLock()
        self._entries: "OrderedDict[object, object]" = OrderedDict()
        self._max_size = None if max_size is None else max(1, int(max_size))
        self.default_max_size = max(1, int(default_max_size))
        self._release = release
        self.active_key = None
        self.evictions = 0
        self.last_evicted = None
        self.release_errors: list[dict] = []

    def limit(self, keep=None) -> int:
        if keep is not None:
            return max(1, int(keep))
        if self._max_size is not None:
            return max(1, int(self._max_size))
        return bundle_cache_limit(self.default_max_size)

    def set_active(self, key) -> None:
        with self._lock:
            self.active_key = key

    def get(self, key, touch: bool = True):
        with self._lock:
            if key not in self._entries:
                return None
            if touch:
                self._entries.move_to_end(key)
            return self._entries[key]

    def peek(self, key):
        return self.get(key, touch=False)

    def put(self, key, payload, *, touch: bool = True, auto_evict: bool = True):
        """写入/更新条目；默认插入后立即按上限 LRU 淘汰，返回被淘汰的 key 列表。"""
        evicted: list = []
        with self._lock:
            if key in self._entries:
                self._entries[key] = payload
                if touch:
                    self._entries.move_to_end(key)
            else:
                self._entries[key] = payload
            if auto_evict:
                evicted = self._evict_locked(self.limit())
        return evicted

    def touch(self, key) -> None:
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)

    def pop(self, key, *, release: bool = True):
        with self._lock:
            if key not in self._entries:
                return None
            payload = self._entries.pop(key)
            if release:
                self._call_release(key, payload)
            return payload

    def evict(self, keep=None) -> list:
        """按上限淘汰非 active 的最旧条目，返回被淘汰的 key 列表。"""
        with self._lock:
            return self._evict_locked(self.limit(keep))

    def _evict_locked(self, limit: int) -> list:
        evicted: list = []
        while len(self._entries) > limit:
            victim = None
            for k in self._entries.keys():
                if k != self.active_key:
                    victim = k
                    break
            if victim is None:
                break
            payload = self._entries.pop(victim)
            self._call_release(victim, payload)
            self.evictions += 1
            self.last_evicted = victim
            evicted.append(victim)
        return evicted

    def _call_release(self, key, payload) -> None:
        if self._release is None:
            return
        try:
            self._release(key, payload)
        except Exception as exc:  # noqa: BLE001
            self.release_errors.append({"key": key, "error": repr(exc)})

    def clear(self, *, release: bool = True) -> None:
        with self._lock:
            if release:
                for k, v in list(self._entries.items()):
                    self._call_release(k, v)
            self._entries.clear()

    def keys(self) -> list:
        with self._lock:
            return list(self._entries.keys())

    def items(self) -> list:
        with self._lock:
            return list(self._entries.items())

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key) -> bool:
        with self._lock:
            return key in self._entries


def switch_unet_weights(
    rt,
    ckpt_path,
    loras=None,
    *,
    extra_refresh=None,
    state: HotSwitchState | None = None,
    lock=None,
    log=None,
    check_file: bool = True,
) -> dict:
    """同拓扑热切换 ``DynamicUNetRuntime`` 的权重（项目级公共 API）。

    步骤：
      1. 调用 ``rt.refill_weights(ckpt, loras)``：先全量元数据校验，再原地写共享
         host DRAM 池；校验失败时池内容保持原样；
      2. 可选调用 ``extra_refresh(ckpt_path)`` 刷新池外小权重（TE/LE 等）；
         若该步失败，尝试把池和池外权重回滚到旧 checkpoint 再抛 HotSwitchError；
      3. 更新 ``HotSwitchState``（generation / switch_count / last_switch_s）。

    返回统一统计字典（``fill_s`` / ``total_s`` / ``n_weights`` / ``lora_hits`` /
    ``generation`` / ``switch_count`` 等）。
    """
    if not ckpt_path:
        raise HotSwitchError("热切换缺少目标 checkpoint 路径")
    ckpt = os.path.abspath(os.fspath(ckpt_path))
    if check_file and not os.path.isfile(ckpt):
        raise HotSwitchError(f"热切换目标 checkpoint 不存在: {ckpt}")
    if not hasattr(rt, "refill_weights") or not callable(rt.refill_weights):
        raise HotSwitchError(
            f"runtime {type(rt).__name__} 不支持 refill_weights（需要 DynamicUNetRuntime）")

    old_ckpt = getattr(rt, "ckpt", None)
    if old_ckpt is None and state is not None:
        old_ckpt = state.active_path
    old_loras = getattr(rt, "loras", None)

    t0 = perf_counter()
    ctx = lock if lock is not None else contextlib.nullcontext()
    with ctx:
        try:
            info = rt.refill_weights(ckpt, loras=loras)
        except Exception as exc:
            if state is not None:
                state.fail(ckpt, exc)
            raise HotSwitchError(
                f"热切换 checkpoint 失败（共享池保持原权重 "
                f"{os.path.basename(old_ckpt or '')}）：{exc}") from exc

        rollback_error = None
        if extra_refresh is not None:
            try:
                extra_refresh(ckpt)
            except Exception as exc:
                # 池已经被写入新权重；尝试回滚旧 checkpoint 与池外小权重
                if old_ckpt:
                    try:
                        rt.refill_weights(old_ckpt, loras=old_loras)
                        if extra_refresh is not None:
                            extra_refresh(old_ckpt)
                    except Exception as rb_exc:  # noqa: BLE001
                        rollback_error = rb_exc
                if state is not None:
                    state.fail(ckpt, exc)
                rb_note = (
                    f"已回滚到 {os.path.basename(old_ckpt)}"
                    if old_ckpt and rollback_error is None
                    else (f"回滚也失败: {rollback_error}" if rollback_error else "无旧 checkpoint 可回滚")
                )
                raise HotSwitchError(
                    f"热切换池外权重刷新失败（{rb_note}）：{exc}") from exc

        total_s = perf_counter() - t0
        res = dict(info or {})
        res.update({
            "ckpt": ckpt,
            "ckpt_name": os.path.basename(ckpt),
            "fill_s": round(float(res.get("fill_s", total_s)), 3),
            "total_s": round(float(total_s), 3),
            "n_weights": int(res.get("n_weights", res.get("weights", 0)) or 0),
            "lora_hits": int(res.get("lora_hits", 0) or 0),
        })
        if state is not None:
            snap = state.commit(ckpt, elapsed_s=total_s, info=res)
            res["generation"] = snap["generation"]
            res["switch_count"] = snap["switch_count"]
            res["active_ckpt"] = snap["active_ckpt"]
        if log is not None:
            log(
                f"hot-switch core: {res['ckpt_name']} fill={res['fill_s']}s "
                f"total={res['total_s']}s weights={res['n_weights']} "
                f"lora_hits={res['lora_hits']} zero-compile"
            )
        return res


def _compile_misses_of(bundle) -> int | None:
    """从 bundle（runner / dict / tuple）里汇总 compile_cache_misses；无法识别返回 None。"""
    if bundle is None:
        return None
    if hasattr(bundle, "compile_cache_misses"):
        total = int(getattr(bundle, "compile_cache_misses", 0) or 0)
        for child in getattr(bundle, "_buckets", {}).values():
            runner = child.get("runner") if isinstance(child, dict) else None
            if runner is not None:
                sub = _compile_misses_of(runner)
                if sub:
                    total += sub
        return total
    if isinstance(bundle, dict):
        vals = [_compile_misses_of(v) for k, v in bundle.items()
                if k in ("runner", "unet", "clip", "vae", "model")]
        vals = [v for v in vals if v is not None]
        return sum(vals) if vals else None
    if isinstance(bundle, (tuple, list)):
        vals = [_compile_misses_of(v) for v in bundle]
        vals = [v for v in vals if v is not None]
        return sum(vals) if vals else None
    return None


class RuntimeSwitcher:
    """多架构 / 多 checkpoint runtime bundle 运行期切换管理器（核心级）。

    * 每个 bundle 以 ``(architecture, checkpoint_key)`` 作为缓存 key；
    * 目标 bundle 已缓存：直接激活并复用，耗时近 0；
    * 未缓存：调用注册的 architecture builder 构建（builder 自己用已有模板
      构造 runtime，例如 ``runner.compile(allow_compile=False)``）；构建成功后才
      替换 active 并写入 LRU 缓存；构建失败/模板缺失时原 active 保持不变；
    * ``require_zero_compile=True``（默认）会检查新 bundle 的
      ``compile_cache_misses``，非 0 则视为违反零编译约束并拒绝切换；
    * 旧 bundle 超出 ``max_size`` 时由 ``RuntimeBundleCache`` 按 LRU 淘汰并调用
      ``release(key, bundle)`` 释放 NPU 图/host 池。
    """

    def __init__(self, max_size=None, release=None, state=None,
                 require_zero_compile: bool = True, log=None):
        self.cache = RuntimeBundleCache(max_size=max_size, release=release)
        self.state = state if state is not None else HotSwitchState()
        self.require_zero_compile = bool(require_zero_compile)
        self.log = log
        self._lock = threading.RLock()
        self._builders: dict[str, object] = {}
        self._build_counts: dict[str, int] = {}

    def register_architecture(self, name: str, builder) -> None:
        """注册架构构建器：``builder(ckpt_path, **kwargs) -> bundle``。"""
        if not callable(builder):
            raise TypeError("builder 必须可调用")
        with self._lock:
            self._builders[str(name)] = builder

    def bundle_key(self, architecture: str, ckpt_path) -> tuple:
        return (str(architecture), checkpoint_key(ckpt_path))

    def active_key(self):
        with self._lock:
            return self.cache.active_key

    def activate(
        self,
        architecture: str,
        ckpt_path,
        *,
        builder=None,
        switch_in_place=None,
        require_zero_compile: bool | None = None,
        **builder_kwargs,
    ):
        """切换到目标架构 + checkpoint 的 bundle；返回 ``(bundle, info)``。

        ``switch_in_place``：可选回调 ``fn(ckpt_path)``，用于同一架构内只重灌
        共享池而不重建 runtime 的路径（不常用，跨架构路径由 builder 新建）。
        """
        arch = str(architecture)
        key = self.bundle_key(arch, ckpt_path)
        t0 = perf_counter()
        with self._lock:
            old_key = self.cache.active_key
            cached = self.cache.get(key)
            if cached is not None:
                self.cache.set_active(key)
                elapsed = perf_counter() - t0
                snap = self.state.commit(
                    bundle_key=key, elapsed_s=elapsed,
                    info={"architecture": arch, "ckpt": ckpt_path, "cached": True},
                    architecture=arch,
                )
                info = {
                    "architecture": arch, "ckpt": ckpt_path, "key": key,
                    "cached": True, "built": False, "zero_compile": True,
                    "total_s": round(elapsed, 3), "generation": snap["generation"],
                    "switch_count": snap["switch_count"],
                }
                if self.log:
                    self.log(f"switch: 复用缓存 bundle arch={arch} ckpt={os.path.basename(str(ckpt_path))}")
                return cached, info

            fn = builder if builder is not None else self._builders.get(arch)
            if fn is None:
                err = HotSwitchError(
                    f"未注册架构 {arch!r} 的 runtime builder（无法构建新 bundle）")
                self.state.fail(ckpt_path, err)
                raise err
            try:
                bundle = fn(ckpt_path, **builder_kwargs)
            except Exception as exc:
                self.state.fail(ckpt_path, exc)
                prev = os.path.basename(str(old_key)) if old_key else "无"
                raise HotSwitchError(
                    f"切换架构 {arch!r} 失败（模板缺失或构建失败；原 active bundle 保持 {prev}）：{exc}"
                ) from exc
            if switch_in_place is not None:
                try:
                    switch_in_place(ckpt_path)
                except Exception as exc:
                    self.state.fail(ckpt_path, exc)
                    raise HotSwitchError(f"架构 {arch!r} 原地换权失败：{exc}") from exc

            if require_zero_compile is None:
                require_zero_compile = self.require_zero_compile
            misses = _compile_misses_of(bundle)
            if require_zero_compile and misses:
                err = HotSwitchError(
                    f"架构 {arch!r} 构建触发了 {misses} 次模板编译（要求 0 编译，"
                    "请先生成/落盘该架构的模板 blob）")
                self.state.fail(ckpt_path, err)
                # 允许局部变量 bundle 被 GC；不写入缓存，原 active 不变
                close = getattr(bundle, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
                raise err

            self.cache.set_active(key)
            evicted = self.cache.put(key, bundle)
            elapsed = perf_counter() - t0
            self._build_counts[arch] = self._build_counts.get(arch, 0) + 1
            snap = self.state.commit(
                bundle_key=key, elapsed_s=elapsed,
                info={"architecture": arch, "ckpt": ckpt_path, "cached": False,
                      "compile_misses": int(misses or 0)},
                architecture=arch,
            )
            info = {
                "architecture": arch, "ckpt": ckpt_path, "key": key,
                "cached": False, "built": True,
                "zero_compile": not bool(misses),
                "compile_misses": int(misses or 0),
                "evicted": [str(k) for k in evicted],
                "total_s": round(elapsed, 3),
                "generation": snap["generation"],
                "switch_count": snap["switch_count"],
            }
            if self.log:
                self.log(
                    f"switch: 新架构 bundle arch={arch} ckpt={os.path.basename(str(ckpt_path))} "
                    f"zero_compile={info['zero_compile']} evicted={len(evicted)} "
                    f"took={info['total_s']}s"
                )
            return bundle, info

    def evict(self, keep=None) -> list:
        return self.cache.evict(keep)

    def clear(self, *, release: bool = True) -> None:
        self.cache.clear(release=release)


def _parse_loras(items) -> list:
    loras = []
    for item in items or []:
        if ":" in item:
            path, scale = item.rsplit(":", 1)
            try:
                scale = float(scale)
            except ValueError:
                path, scale = item, 1.0
        else:
            path, scale = item, 1.0
        loras.append((path, scale))
    return loras or None


def _cmd_unet(args) -> int:
    from npux.diffusion.dyn_runtime import DynamicUNetRuntime

    loras = _parse_loras(args.lora)
    log = (lambda m: print(m, file=sys.stderr, flush=True))
    rt = DynamicUNetRuntime(
        args.from_ckpt,
        args.index,
        loras=loras,
        log=log,
        load_graphs=bool(args.load_graphs),
        transpose=not args.no_transpose,
        keep_heavy=bool(args.keep_heavy),
    )
    state = HotSwitchState(active_path=args.from_ckpt)
    lock = threading.Lock()
    res = switch_unet_weights(
        rt,
        args.to_ckpt,
        loras=loras,
        state=state,
        lock=lock,
        log=log,
        check_file=True,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(
            f"switched {args.from_ckpt} -> {args.to_ckpt}: "
            f"fill={res['fill_s']}s total={res['total_s']}s "
            f"weights={res['n_weights']} lora_hits={res['lora_hits']} "
            f"generation={res.get('generation')}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="npux-hot-switch",
        description="NPUX 项目级热切换：零编译原地重灌共享池（同拓扑 checkpoint）",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("unet", help="DynamicUNetRuntime 同拓扑 checkpoint 热切换")
    p.add_argument("--index", required=True, help="136x240_dyn/index.json 等权重索引")
    p.add_argument("--from-ckpt", required=True, help="启动时灌池的 checkpoint")
    p.add_argument("--to-ckpt", required=True, help="热切目标 checkpoint")
    p.add_argument("--lora", action="append", default=None, help="LoRA 路径[:scale]，可重复")
    p.add_argument("--load-graphs", action="store_true", help="同时加载 NPU 图（较慢，默认只建池）")
    p.add_argument("--keep-heavy", action="store_true", help="常驻重段（配合 --load-graphs）")
    p.add_argument("--no-transpose", action="store_true", help="关闭 3x3 卷积核空间转置")
    p.add_argument("--json", action="store_true", help="以 JSON 输出切换统计")
    p.set_defaults(func=_cmd_unet)
    return ap


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())