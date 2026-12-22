"""NPU CLIP 文本编码（SDXL 的 CLIP-L + OpenCLIP bigG）。

- 不重写 ComfyUI 的分词/权重/embedding 逻辑，只把每个 SDClipModel 里的
  ``transformer``（comfy.clip_model.CLIPTextModel）换成适配器：
  * token embedding 仍在 CPU 做（很便宜），得到一个 [B,77,H] 的 embeds；
  * 适配器把 embeds 喂给 NPU 上的整图 transformer（全部层 + 因果注意力 +
    final layernorm），输出 intermediate/final hidden；
  * pooled output（EOS 位置）和 text_projection 在 CPU 上做（一行向量）。
- CLIP 图是静态 shape：固定 seq=77、batch=1；多条 token/多段 prompt 循环逐条跑。
  首次使用走零编译运行时（固定算子内核库 + host 调度），不调用任何编译器、
  不加载 VCL/NPU 编译后端；任意 checkpoint 同拓扑或新权重都直接免编译执行。
"""
from __future__ import annotations

import copy
import logging
import os
import threading
import time
import types
import weakref

import torch
import torch.nn as nn
import torch.nn.functional as F

LOGGER = logging.getLogger("NPUX.clip")


def _log(msg: str):
    """写进插件日志文件（与 NPUX 主日志同一份，ComfyUI 控制台里也能看到）。"""
    try:
        import npux_plugin_runtime as npr
        npr.plugin_log(msg)
    except Exception:
        LOGGER.info(msg)

_ACT_NONE = "none"
# 当前进程里已启用的 CLIP NPU 适配器（弱引用，不延长生命周期）；
# 采样开始后由插件释放 runner/host 权重池，避免与 UNet 采样长期争抢主机内存。
_ADAPTERS = weakref.WeakSet()


def _detect_activation(mlp) -> str:
    act = getattr(mlp, "activation", None)
    if act is None:
        return "quick_gelu"
    if act is F.gelu or getattr(act, "__name__", "") == "gelu":
        return "gelu"
    code = getattr(act, "__code__", None)
    names = getattr(code, "co_names", ()) if code is not None else ()
    consts = getattr(code, "co_consts", ()) if code is not None else ()
    if "sigmoid" in names:
        return "quick_gelu"
    if "gelu" in names:
        return "gelu_tanh" if "tanh" in consts else "gelu"
    # 最后兜底：用数值点判断
    try:
        with torch.no_grad():
            v = float(act(torch.tensor(1.0)))
        if abs(v - 0.8411919906) < 1e-3:
            return "gelu"
        if abs(v - 0.84375) < 1e-2:
            return "quick_gelu"
    except Exception:
        pass
    return "quick_gelu"


class _ClipCore(nn.Module):
    """只挂 transformer 计算真正要用到的权重（不含 token_embedding/projection）。"""

    def __init__(self, transformer):
        super().__init__()
        tm = transformer.text_model
        self.pos = tm.embeddings.position_embedding
        self.layers = tm.encoder.layers
        self.final_ln = tm.final_layer_norm

    def forward(self, *args, **kwargs):
        return self.layers(*args, **kwargs)


class ClipTextGraph(nn.Module):
    def __init__(self, transformer, seq_len: int, inter_idx: int, final_norm_inter: bool):
        super().__init__()
        self.core = _ClipCore(transformer)
        self.inter_idx = int(inter_idx)
        self.final_norm_inter = bool(final_norm_inter)
        self.seq_len = int(seq_len)
        layer0 = self.core.layers[0]
        self.heads = int(layer0.self_attn.heads)
        self.dim = int(self.core.final_ln.weight.shape[0])
        self.act_mode = _detect_activation(layer0.mlp)
        self.register_buffer(
            "causal_mask",
            torch.full((seq_len, seq_len), -65504.0, dtype=torch.float16).triu(1)[None, None],
            persistent=False,
        )

    def _act(self, x):
        if self.act_mode == "quick_gelu":
            return x * torch.sigmoid(1.702 * x)
        if self.act_mode == "gelu_tanh":
            return F.gelu(x, approximate="tanh")
        return F.gelu(x)

    def forward(self, embeds):
        d = self.dim
        heads = self.heads
        hd = d // heads
        scale = hd ** -0.5
        x = embeds + self.core.pos.weight
        inter = x
        for i, layer in enumerate(self.core.layers):
            ln1 = layer.layer_norm1
            h = F.layer_norm(x, (d,), ln1.weight, ln1.bias, 1e-5)
            sa = layer.self_attn
            q = F.linear(h, sa.q_proj.weight, sa.q_proj.bias)
            k = F.linear(h, sa.k_proj.weight, sa.k_proj.bias)
            v = F.linear(h, sa.v_proj.weight, sa.v_proj.bias)
            b, t, _ = q.shape
            q = q.reshape(b, t, heads, hd).transpose(1, 2)
            k = k.reshape(b, t, heads, hd).transpose(1, 2)
            v = v.reshape(b, t, heads, hd).transpose(1, 2)
            att = torch.matmul(q, k.transpose(-2, -1)) * scale
            att = att + self.causal_mask
            att = torch.softmax(att, dim=-1)
            o = torch.matmul(att, v).transpose(1, 2).reshape(b, t, d)
            o = F.linear(o, sa.out_proj.weight, sa.out_proj.bias)
            x = x + o
            ln2 = layer.layer_norm2
            h2 = F.layer_norm(x, (d,), ln2.weight, ln2.bias, 1e-5)
            h2 = F.linear(h2, layer.mlp.fc1.weight, layer.mlp.fc1.bias)
            h2 = self._act(h2)
            h2 = F.linear(h2, layer.mlp.fc2.weight, layer.mlp.fc2.bias)
            x = x + h2
            if i == self.inter_idx:
                inter = x
        final = F.layer_norm(
            x, (d,), self.core.final_ln.weight, self.core.final_ln.bias, 1e-5
        )
        if self.final_norm_inter:
            inter = F.layer_norm(
                inter, (d,), self.core.final_ln.weight, self.core.final_ln.bias, 1e-5
            )
        return inter, final


class ClipNpuTransformerAdapter(nn.Module):
    """替换 SDClipModel.transformer 的适配器。"""

    def __init__(self, orig, strict: bool = False):
        super().__init__()
        self._orig = orig
        self._npu_enabled = False
        self._strict = bool(strict)
        self._runners = {}
        self._graphs = {}
        self._lock = threading.RLock()

    @property
    def num_layers(self):
        return int(self._orig.num_layers)

    def release_runners(self):
        """释放 NPU 图与 host 权重池，保留 CPU 原权重以支持下次按需重建。"""
        with self._lock:
            n = len(self._runners)
            for r in self._runners.values():
                try:
                    r.close()
                except Exception:
                    pass
            self._runners.clear()
            self._graphs.clear()
            return n

    def close(self):
        """释放本适配器缓存的 NPU 图与 host 权重池（热切权重淘汰旧 CLIP 时调用）。"""
        with self._lock:
            self.release_runners()
            self._npu_enabled = False

    def get_input_embeddings(self):
        return self._orig.get_input_embeddings()

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._orig, name)

    def _ensure_cpu_f16(self):
        # 把原 transformer 权重一次性搬到 CPU f16（NPU 没有 bf16 通路）
        try:
            p = next(self._orig.parameters())
            dtype = p.dtype
            dev = p.device
            on_cpu = dev.type == "cpu"
        except StopIteration:
            dtype, on_cpu = torch.float16, True
        if (not on_cpu) or dtype != torch.float16:
            self._orig.to(device="cpu", dtype=torch.float16)
        for p in self._orig.parameters():
            p.requires_grad_(False)

    def _tag(self):
        nl = self.num_layers
        h = int(self._orig.text_projection.weight.shape[0]) if hasattr(self._orig, "text_projection") else 0
        if nl <= 12 and h <= 1024:
            return "CLIP-L"
        return "bigG"

    def _get_runner(self, seq_len: int, idx: int, final_norm_inter: bool):
        key = (int(seq_len), int(idx), bool(final_norm_inter))
        with self._lock:
            hit = self._runners.get(key)
            if hit is not None:
                return hit
            from npux.frontend.torch_export import TorchExportRunner

            graph = ClipTextGraph(self._orig, seq_len, idx, final_norm_inter).eval()
            for p in graph.parameters():
                p.requires_grad_(False)
            dim = int(self._orig.text_projection.weight.shape[0])
            example = torch.zeros(1, seq_len, dim, dtype=torch.float16)
            tag = f"{self._tag()} T={seq_len} layer={idx}"
            t0 = time.perf_counter()
            _log(f"CLIP {tag}: 导出 NPU 图...")
            runner = TorchExportRunner.from_module(
                graph, (example,), fallback_device="cpu", dtype="float16", compile_now=False,
                zero_compile=True, bucketing=False,
            )
            segs = [(s.kind, len(s.node_names)) for s in runner.plan.segments]
            _log(f"CLIP {tag}: 导出 {time.perf_counter() - t0:.1f}s segs={segs} "
                 f"fallback={len(runner.plan.fallback_nodes)}，绑定零编译内核库...")
            if runner.plan.fallback_nodes:
                raise RuntimeError(f"NPU CLIP {tag} 有 {len(runner.plan.fallback_nodes)} 个算子无法下沉 NPU")
            t1 = time.perf_counter()
            # Z 路线零编译：预编译通用算子内核库 + host 分块调度，不调用编译器、
            # 不加载 VCL/NPU 编译后端；任意权重/新拓扑都首次直接执行。
            runner.compile(allow_compile=False)
            if runner.degraded:
                raise RuntimeError(f"NPU CLIP {tag} 零编译绑定失败: {runner.compile_errors}")
            zr = runner.zero_diagnostics()
            cov = zr.get("coverage")
            _log(f"CLIP {tag}: 零编译绑定 {time.perf_counter() - t1:.2f}s "
                 f"coverage={cov} kernels={zr.get('kernel_calls', 0)} "
                 f"compile_calls={zr.get('compile_calls', 0)}")
            self._runners[key] = runner
            self._graphs[key] = graph
            return runner

    def _run_npu(self, embeds, num_tokens, intermediate_output, final_layer_norm_intermediate, dtype):
        if not torch.is_tensor(embeds):
            raise RuntimeError("embeds 不是张量")
        if embeds.ndim != 3:
            raise RuntimeError(f"不支持的 embeds shape {tuple(embeds.shape)}")
        B, T, H = embeds.shape
        if num_tokens is None or len(num_tokens) != B:
            raise RuntimeError("缺少 num_tokens")
        if isinstance(intermediate_output, (list, tuple)) or intermediate_output == "all":
            raise RuntimeError("暂不支持 layer=list/all 的 NPU CLIP")
        nl = self.num_layers
        if intermediate_output is None:
            idx = nl - 1
        else:
            idx = int(intermediate_output)
            if idx < 0:
                idx += nl
        if idx < 0 or idx >= nl:
            raise RuntimeError(f"layer_idx 越界: {intermediate_output}")
        runner = self._get_runner(T, idx, bool(final_layer_norm_intermediate))
        emb16 = embeds.detach().to(device="cpu", dtype=torch.float16).contiguous()
        inter_rows = []
        final_rows = []
        with torch.inference_mode():
            for i in range(B):
                res = runner.run(emb16[i:i + 1].contiguous())
                if isinstance(res, (tuple, list)):
                    inter_t, final_t = res[0], res[1]
                else:
                    raise RuntimeError("NPU CLIP 输出个数异常")
                inter_rows.append(inter_t.detach().to(device="cpu", dtype=torch.float32))
                final_rows.append(final_t.detach().to(device="cpu", dtype=torch.float32))
        inter = torch.cat(inter_rows, dim=0)
        final = torch.cat(final_rows, dim=0)
        idxs = torch.tensor([int(n) - 1 for n in num_tokens], dtype=torch.long)
        pooled = final[torch.arange(B), idxs]
        tp = self._orig.text_projection
        tp_w = tp.weight.detach().to(device="cpu", dtype=torch.float32)
        tp_b = getattr(tp, "bias", None)
        if tp_b is not None:
            tp_b = tp_b.detach().to(device="cpu", dtype=torch.float32)
        projected = F.linear(pooled, tp_w, tp_b)
        return final, inter, projected, pooled

    def forward(self, input_tokens=None, attention_mask=None, embeds=None, num_tokens=None,
                intermediate_output=None, final_layer_norm_intermediate=True,
                dtype=torch.float32, embeds_info=[]):
        if self._npu_enabled and embeds is not None and attention_mask is None and torch.is_tensor(embeds):
            try:
                return self._run_npu(
                    embeds, num_tokens, intermediate_output,
                    final_layer_norm_intermediate, dtype,
                )
            except Exception as e:
                if self._strict:
                    if isinstance(e, RuntimeError):
                        raise
                    raise RuntimeError(f"NPU CLIP 执行失败: {e}") from e
                LOGGER.exception("NPUX NPU CLIP 失败，回退原 transformer: %s", e)
                _log(f"CLIP: NPU 执行失败，回退原 transformer: {e!r}")
        return self._orig(
            input_tokens, attention_mask, embeds=embeds, num_tokens=num_tokens,
            intermediate_output=intermediate_output,
            final_layer_norm_intermediate=final_layer_norm_intermediate,
            dtype=dtype, embeds_info=embeds_info,
        )


def _iter_text_models(cond, seen=None):
    if seen is None:
        seen = set()
    out = []
    if cond is None or id(cond) in seen:
        return out
    seen.add(id(cond))
    tr = getattr(cond, "transformer", None)
    if tr is not None and hasattr(tr, "text_model") and hasattr(cond, "process_tokens"):
        out.append(cond)
    for attr in ("clip_l", "clip_g", "clip", "clip_name"):
        child = getattr(cond, attr, None)
        if child is not None and child is not cond:
            out.extend(_iter_text_models(child, seen))
    for child in getattr(cond, "_modules", {}).values():
        if child is not None:
            out.extend(_iter_text_models(child, seen))
    # dedup
    uniq = []
    for m in out:
        if id(m) not in [id(x) for x in uniq]:
            uniq.append(m)
    return uniq


def _patch_clip_options(model):
    if getattr(model, "_npux_options_patched", False):
        return
    orig_set = model.set_clip_options

    def patched(options):
        orig_set(options)
        tr = getattr(model, "transformer", None)
        if getattr(tr, "_npu_enabled", False):
            model.execution_device = torch.device("cpu")

    model.set_clip_options = patched
    model._npux_options_patched = True


def attach_npu_clip_adapters(clip, mode: str = "NPU+GPU") -> int:
    """给 clip 当前的文本编码器挂上（或更新）NPU adapter，返回接管模型数。

    Z19：lazy reload 重建 cond_stage_model 后需要重新调用本函数，否则新模型
    没有 adapter，下一 prompt 会静默退回 CPU。已挂 adapter 的模型只更新
    strict 并重新启用，重复调用幂等。
    """
    cond = getattr(clip, "cond_stage_model", None)
    models = _iter_text_models(cond)
    if not models:
        return 0
    strict = (mode == "NPU only")
    for m in models:
        tr = m.transformer
        if isinstance(tr, ClipNpuTransformerAdapter):
            adapter = tr
            adapter._strict = strict
        else:
            adapter = ClipNpuTransformerAdapter(tr, strict=strict)
            m.transformer = adapter
        adapter._ensure_cpu_f16()
        adapter._npu_enabled = True
        _ADAPTERS.add(adapter)
        _patch_clip_options(m)
    return len(models)


def enable_npu_clip(clip, ckpt_path: str | None = None, mode: str = "NPU+GPU"):
    """返回一个浅拷贝的 CLIP，其文本编码走 NPU；原对象及 GPU 权重保持不动。"""
    if clip is None:
        return clip
    # Z19：上一个 prompt 采样前释放过原生 CLIP，这里先按需重载，随后对新
    # cond_stage_model 重新挂 adapter；否则第二个 prompt 会静默退回 CPU。
    ensure = getattr(clip, "_npux_lazy_ensure_loaded", None)
    state = getattr(clip, "_npux_lazy_state", None)
    if callable(ensure) and (
        getattr(clip, "cond_stage_model", None) is None
        or (isinstance(state, dict) and state.get("released"))
    ):
        try:
            ensure(mode=mode, attach=False)
        except Exception as e:  # noqa: BLE001
            _log(f"CLIP: lazy reload 按需重载失败: {e!r}")
    n_models = attach_npu_clip_adapters(clip, mode)
    if not n_models:
        cond = getattr(clip, "cond_stage_model", None)
        _log(f"CLIP: 未找到可接管的文本编码器（{type(cond)}），保持原样")
        return clip

    clone = copy.copy(clip)
    clone._npux_device_mode = mode
    if isinstance(state, dict):
        state["device_mode"] = mode
    if ckpt_path:
        clone._npux_ckpt_path = ckpt_path

    def _noop_load_model(self, tokens={}):
        # 权重常驻 CPU，由 NPU adapter / CPU embedding 使用，不让 ComfyUI 再搬回 XPU
        return None

    clone.load_model = types.MethodType(_noop_load_model, clone)
    # 原生 CLIP 若装了 lazy reload 包装，浅拷贝后必须重绑到 clone：否则 wrapper
    # 闭包仍指向原 CLIP 的 bound method，会绕过 clone.load_model=noop 把 cond
    # 权重重新搬上 XPU，NPU 图导出随之失败。
    if getattr(clip, "_npux_lazy_reload_installed", False):
        rebind = getattr(clip, "_npux_lazy_rebind", None)
        if callable(rebind):
            rebind(clone)
    return clone


def release_npu_clip(clip):
    """释放该 CLIP 对象（原始/克隆共享 cond_stage_model）上 NPU 适配器的图与 host 池。

    热切 checkpoint 淘汰旧 bundle 时调用；之后该 CLIP 对象不再被使用。
    """
    if clip is None:
        return
    cond = getattr(clip, "cond_stage_model", None)
    try:
        models = _iter_text_models(cond)
    except Exception:
        models = []
    for m in models:
        tr = getattr(m, "transformer", None)
        if isinstance(tr, ClipNpuTransformerAdapter):
            tr.close()


def release_npu_clip_runners() -> int:
    """释放所有已启用适配器的 CLIP NPU runner 缓存，返回释放的 runner 数。

    文本编码完成后、采样开始前调用：CLIP runner 的图/host 池（SDXL bigG+CLIP-L
    约 6.5GB）在采样阶段不再需要；保留 CPU 原权重，下次文本编码按需重建。
    """
    n = 0
    for tr in list(_ADAPTERS):
        try:
            if tr._runners:
                n += tr.release_runners()
        except Exception:
            pass
    return n
