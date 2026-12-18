"""NFIR 算子能力表（W8b 验收 3）。

口径：每个算子登记「落到哪个硬件原语 / 支持什么 dtype 与 shape / 证据等级 / 什么条件下回退 CPU」。
证据分三档，不混用：

    E2E  —— 该算子出现在我们已端到端跑通并对拍过的图里（NPU 实跑、数值可比）
    LOG  —— 编译器日志里能看到它的 lowering（如 IE.AffineReshape、builtin_RMS）
    DOC  —— 按 VPUX 架构推断，本机未单独验证

单算子拆出来做微基准在 NPU 上代价很高（每张图一次编译），所以默认不单独验证；
表里凡是 DOC 的都标出来，不当成实测结论用。
"""

from __future__ import annotations

import glob
import os

DPU = "DPU"
SHAVE = "SHAVE"
DMA = "DMA"
MIXED = "MIXED"
FOLD = "FOLD"  # 编译期求值/常量折叠，不进运行时图

# op_type -> (engine, dtype, constraint, evidence, note)
OPS = {
    # ---- 张量计算：DPU ----
    "Conv": (DPU, "f16/f32", "NCHW；group=depthwise 走 GroupConvolution", "E2E+LOG", "1×1/3×3 直接映射"),
    "MatMul": (DPU, "f16/f32/f32·i8", "rank≤3；K 维需 16 对齐才满速", "E2E", "编译为 fully-connected"),
    "Gemm": (DPU, "f16/f32", "两维矩阵乘", "DOC", "等价 MatMul"),
    "GlobalAveragePool": (DPU, "f16/f32", "H×W 全局归约", "E2E", "ResNet18 尾部"),
    "MaxPool": (DPU, "f16/f32", "kernel/stride 常量，3×3/2 最常见", "E2E", ""),
    "DequantizeLinear": (MIXED, "i8→f16", "per-channel 时 axis 必须是 rank-1 向量", "E2E",
                         "权重侧在编译期折叠进 DPU 权重；激活侧走 SHAVE"),

    # ---- 逐元素 / 归约 / 超越：SHAVE ----
    "Add": (SHAVE, "f16/f32", "广播需编译期可解析", "E2E", "也可由 DPU eltwise 接管"),
    "Sub": (SHAVE, "f16/f32", "同上", "E2E", ""),
    "Mul": (SHAVE, "f16/f32", "同上", "E2E", ""),
    "Div": (SHAVE, "f16/f32", "除零按 IEEE，分母不得为编译期常量 0", "E2E", ""),
    "Pow": (SHAVE, "f16/f32", "指数为常量时更稳", "E2E", "RoPE 里 x^2"),
    "Sqrt": (SHAVE, "f16/f32", "-", "E2E", "RMSNorm"),
    "Exp": (SHAVE, "f16/f32", "-", "E2E", ""),
    "Sigmoid": (SHAVE, "f16/f32", "-", "E2E", "门控 + SiLU 分解"),
    "Softplus": (SHAVE, "f16/f32", "-", "E2E", "linear attention 的 softplus"),
    "Softmax": (SHAVE, "f16/f32", "axis 必须是末维或可折叠维", "E2E", "attention"),
    "Relu": (SHAVE, "f16/f32", "-", "E2E", "ResNet18；也可由 DPU eltwise 接管"),
    "Mod": (SHAVE, "i32/f32", "整数取模用于算 RoPE 下标", "E2E", "BERT 相对位置"),
    "LayerNormalization": (SHAVE, "f16/f32", "拆成 ReduceMean/Sub/Pow/ReduceMean/Sqrt/Mul/Add 执行", "E2E",
                           "BERT 里是单个 LN 节点，编译后展开成一串 SHAVE 算子"),
    "ReduceMean": (SHAVE, "f16/f32", "keepdims=1 更稳", "E2E", "RMSNorm / LayerNorm"),
    "ReduceSum": (SHAVE, "f16/f32", "keepdims=1 更稳", "E2E", "RMSNorm"),
    "ReduceMax": (SHAVE, "f16/f32", "-", "DOC", ""),
    "Cast": (SHAVE, "f16↔f32", "只支持 f16/f32 互转；到 i8 会拆段", "E2E+LOG", "日志里是 builtin_Convert"),
    "Erf": (SHAVE, "f16/f32", "-", "DOC", "GELU 用"),
    "Tanh": (SHAVE, "f16/f32", "-", "DOC", ""),

    # ---- 视图 / 搬运：DMA ----
    "Reshape": (DMA, "任意", "元素数不变；0/-1 需静态可解", "E2E+LOG", "AffineReshape"),
    "Unsqueeze": (DMA, "任意", "axes 必须是属性", "E2E", ""),
    "Squeeze": (DMA, "任意", "axes 必须是属性", "E2E", ""),
    "Transpose": (DMA, "任意", "perm 是属性不是输入", "E2E", "踩过坑：perm 写成输入会被 checker 拒"),
    "Concat": (DMA, "任意", "除拼接维外其余维必须一致", "E2E+LOG", ""),
    "Slice": (DMA, "任意", "start/end/step 需静态；动态切片要拆段", "E2E", "partial rotary 切前 64 维"),
    "Tile": (DMA, "任意", "repeats 常量；GQA 4→16 头", "E2E", ""),
    "Expand": (DMA, "任意", "目标 shape 需静态可解", "E2E", ""),
    "Pad": (DMA, "任意", "padding 量为常量", "DOC", ""),
    "Split": (DMA, "任意", "split 尺寸常量", "DOC", ""),
    "Gather": (DMA, "任意", "索引在界内，编译期不可越界", "DOC", "embedding 查表也走这条"),

    # ---- 索引写回：DMA 拷贝 + SHAVE 算地址 ----
    "ScatterND": (MIXED, "f16/f32", "indices 常量或小张量；目标 buffer 需整块写", "E2E", "KV 桶按位置写回"),
    "ScatterElements": (MIXED, "f16/f32", "-", "DOC", ""),

    # ---- 编译期：折叠掉，不进运行时 ----
    "Constant": (FOLD, "任意", "-", "E2E", "构图期常量，编译期直接内联"),
    "Shape": (FOLD, "i64", "输入 shape 全静态时可求值", "E2E", "BERT 里算 reshape 目标"),
    "Identity": (FOLD, "任意", "-", "E2E", "空操作，优化期消除"),
    "Flatten": (DMA, "任意", "等价 reshape 成 2-D", "E2E", "ResNet18 分类头"),

    # ---- 控制流：显式拒绝静态整图编译，切段回退 CPU 参考执行 ----
    "If": ("REJECT", "-", "NFIR 静态图不含子图控制流", "DOC", "显式拒绝；回退 ControlFlowFallbackRuntime"),
    "Loop": ("REJECT", "-", "NFIR 静态图不含子图控制流", "DOC", "显式拒绝；回退 ControlFlowFallbackRuntime"),
    "Scan": ("REJECT", "-", "NFIR 静态图不含子图控制流", "DOC", "显式拒绝；回退 ControlFlowFallbackRuntime"),
}

CPU_ONLY_HINT = (
    "已知只能 CPU 的形状：动态轴上的 Reshape/Slice、动态 indices 的 Gather/Scatter、"
    "非末维且不可折叠的 Softmax、i8 与 f16 混合的非常量 Cast。"
)


def resolve(op_type):
    """返回 (engine, dtype, constraint, evidence, note)；未登记返回 None。"""
    return OPS.get(op_type)


def classify(path):
    """读一张 ONNX（不加载权重），返回 [(op_type, count, entry|None), ...]，按出现次数降序。"""
    import onnx

    m = onnx.load(path, load_external_data=False)
    cnt = {}
    for n in m.graph.node:
        cnt[n.op_type] = cnt.get(n.op_type, 0) + 1
    return sorted(((k, v, OPS.get(k)) for k, v in cnt.items()), key=lambda x: -x[1])


def check(paths, verbose=True):
    """对一组图做「无未知算子」判决。返回 dict(unknown, ops, graphs, files)。"""
    seen = {}
    unknown = {}
    for p in paths:
        for op, n, entry in classify(p):
            seen.setdefault(op, [0, 0])[0] += 1
            seen[op][1] += n
            if entry is None:
                unknown.setdefault(op, []).append(os.path.basename(p))
    res = {"unknown": unknown, "ops": seen, "graphs": len(paths), "files": paths}
    if verbose:
        print(report(res))
    return res


def gather_paths(graphs_dir):
    """收集一个目录（含 i8/ 子目录）下的全部 .onnx。"""
    out = sorted(glob.glob(os.path.join(graphs_dir, "*.onnx")))
    out += sorted(glob.glob(os.path.join(graphs_dir, "i8", "*.onnx")))
    return out


def report(res):
    lines = []
    lines.append(f"图 {res['graphs']} 张，算子 {len(res['ops'])} 种")
    lines.append(f"{'算子':22s} {'落端':6s} {'dtype':14s} {'图/节点':10s} 证据")
    for op, (ng, nn) in sorted(res["ops"].items(), key=lambda x: -x[1][1]):
        e = OPS.get(op)
        eng, dt = (e[0], e[1]) if e else ("??", "??")
        ev = e[3] if e else "-"
        lines.append(f"{op:22s} {eng:6s} {dt:14s} {ng:3d}/{nn:<6d} {ev}")
    if res["unknown"]:
        lines.append("")
        lines.append("未知算子：" + ", ".join(sorted(res["unknown"])))
        for op, fs in sorted(res["unknown"].items()):
            lines.append(f"  {op}: {len(fs)} 张图，如 {fs[0]}")
    else:
        lines.append("")
        lines.append("未知算子：0")
    return "\n".join(lines)


def table_text():
    """整张能力表（按落端分组），给 `nf.capabilities()` 用。"""
    buckets = {}
    for op, e in OPS.items():
        buckets.setdefault(e[0], []).append((op, e))
    order = [DPU, SHAVE, DMA, MIXED, FOLD, "REJECT"]
    lines = [f"NFIR 算子能力表：{len(OPS)} 个算子"]
    for eng in order:
        rows = buckets.get(eng, [])
        if not rows:
            continue
        lines.append("")
        lines.append(f"[{eng}] {len(rows)} 个")
        for op, (e_eng, dt, cons, ev, note) in sorted(rows):
            lines.append(f"  {op:20s} {dt:14s} {ev:7s} {cons}" + (f"  // {note}" if note else ""))
    lines.append("")
    lines.append(CPU_ONLY_HINT)
    return "\n".join(lines)


def _main():
    import argparse

    ap = argparse.ArgumentParser(description="NFIR 算子能力表 / 无未知算子判决")
    ap.add_argument("--graphs", nargs="*", default=[], help="含 .onnx 的目录（自动带 i8/）或单个 .onnx")
    ap.add_argument("--table", action="store_true", help="打印整张能力表")
    ap.add_argument("--op", default=None, help="查单个算子")
    a = ap.parse_args()

    if a.table or (not a.graphs and not a.op):
        print(table_text())
        return
    if a.op:
        e = resolve(a.op)
        print(f"{a.op}: {e}" if e else f"{a.op}: 未登记（按未知算子处理，会切 CPU 并记录）")
        return
    paths = []
    for g in a.graphs:
        paths.extend(gather_paths(g) if os.path.isdir(g) else [g])
    check(paths)


if __name__ == "__main__":
    _main()