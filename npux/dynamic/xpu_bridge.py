"""GPU(XPU) 侧从 DynamicModelRuntime 的 DRAM 权重池分块 staging 的桥接工具。

设计背景（实测边界）：
- NPU 图的权重输入只能绑定 `zeMemAllocHost` 分配的 host 内存；普通 mmap/外部指针
  会被 `zeGraphSetArgumentValue` 拒绝（ERROR_INVALID_ARGUMENT），XPU compute kernel
  也不能直接吃该指针。
- 可行路径：同一进程里先构造 DynamicModelRuntime（NPU 池零拷贝权重），再让 GPU 侧
  通过 `runtime.weight_view()` 拿到同一块池的 numpy 视图，按层/块 staging 到 XPU
  scratch。本模块封装这一侧，不强制全量拷贝到 XPU。

重要初始化顺序：
- 必须在任何 `torch.xpu` 操作（含 `torch.xpu.is_available()` / 创建 XPU tensor）
  之前构造 `DynamicModelRuntime`。反之 torch XPU 先初始化后，zeDriverGet 可能只
  枚举到 GPU 驱动，zero.Runtime 会报“没有找到带 ZE_extension_graph 的 NPU 驱动”。

本模块导入时只依赖 numpy；torch 在实例化 stager 时才惰性导入，避免普通 venv
执行测试/导出时被 XPU 依赖卡住。
"""

from __future__ import annotations

import numpy as np


class XpuWeightStager:
    """把 DRAM 池内权重视图零拷贝取出并 staging 到 XPU scratch。

    典型用法（ComfyUI python_embeded）::

        rt = DynamicModelRuntime(manifest)          # 必须先于任何 torch.xpu 调用
        st = XpuWeightStager(rt, scratch_mb=64)
        scratch_w = st.stage_into_scratch("conv1.weight")   # 不分配全量 GPU 副本
        y = F.conv2d(x_xpu, scratch_w)                       # 用 scratch 视图计算

    或者需要常驻 XPU 的层权重::

        w_xpu = st.stage_to_tensor("conv1.weight")
    """

    def __init__(self, runtime, device: str | None = None,
                 scratch_mb: float = 64.0, chunk_mb: float = 32.0):
        # 惰性导入 torch，且不触发任何 XPU 初始化之外的 NPU 操作。
        import torch
        self._torch = torch
        self.runtime = runtime
        self.device = device or "xpu"
        self.scratch_bytes = int(scratch_mb * 1024 * 1024)
        self.chunk_bytes = max(1, int(chunk_mb * 1024 * 1024))
        self._scratch = None
        self._scratch_shape = None

    def _torch_from_view(self, view: np.ndarray):
        torch = self._torch
        return torch.from_numpy(view)

    def _resolve(self, weight, segment=None):
        if isinstance(weight, str):
            return self.runtime.weight_view(weight, segment=segment)
        return weight

    def stage_to_tensor(self, weight, segment=None):
        """把整份权重拷到一块新 XPU tensor（需要常驻 GPU 的层用）；返回 torch.Tensor。"""
        view = self._resolve(weight, segment)
        t = self._torch_from_view(np.ascontiguousarray(view))
        if t.dtype != self._torch.float16 and t.dtype != self._torch.float32:
            t = t.float()
        return t.to(self.device, non_blocking=False)

    def stage_into_scratch(self, weight, segment=None):
        """把权重拷进复用的 XPU scratch，返回首段视图（生命周期到下一次 staging）。

        超过 scratch 容量时抛 ValueError；大权重请用 iter_scratch_chunks 流式分块，
        或者把 scratch_mb 设得比最大权重更大。
        """
        view = self._resolve(weight, segment)
        nbytes = int(view.nbytes)
        if nbytes > self.scratch_bytes:
            raise ValueError(
                f"权重 {getattr(weight, '__str__', lambda: '?')()} 大小 {nbytes/1e6:.2f}MB "
                f"超过 scratch {self.scratch_bytes/1e6:.2f}MB；请调大 scratch_mb 或改用 iter_scratch_chunks"
            )
        torch = self._torch
        torch_dtype = torch.from_numpy(np.empty(0, dtype=view.dtype)).dtype
        if self._scratch is None or self._scratch_shape != tuple(view.shape) or self._scratch.dtype != torch_dtype:
            self._scratch = torch.empty(view.shape, dtype=torch_dtype, device=self.device)
            self._scratch_shape = tuple(view.shape)
        src = self._torch_from_view(view)
        self._scratch.copy_(src, non_blocking=False)
        return self._scratch

    def iter_scratch_chunks(self, weight, segment=None, chunk_bytes: int | None = None):
        """按块把权重拷入 scratch，逐块 yield XPU tensor 视图（适合一边搬一边算）。"""
        view = self._resolve(weight, segment)
        flat = np.ascontiguousarray(view).reshape(-1)
        elem_bytes = flat.dtype.itemsize
        cb = int(chunk_bytes or self.chunk_bytes)
        cb = (cb // elem_bytes) * elem_bytes
        n_elems = max(1, cb // elem_bytes)
        torch = self._torch
        torch_dtype = torch.from_numpy(np.empty(0, dtype=flat.dtype)).dtype
        if self._scratch is None or self._scratch.numel() < n_elems or self._scratch.dtype != torch_dtype:
            self._scratch = torch.empty(n_elems, dtype=torch_dtype, device=self.device)
        for off in range(0, flat.size, n_elems):
            chunk = flat[off:off + n_elems]
            dst = self._scratch[:chunk.size]
            dst.copy_(self._torch_from_view(chunk), non_blocking=False)
            yield off * elem_bytes, dst

    def synchronize(self):
        self._torch.xpu.synchronize() if hasattr(self._torch, "xpu") else None