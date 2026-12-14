"""P11-M0：兼容性准入矩阵。

一个模型一张卡，统一记录：
  format / domain / params / ops / folded / strict NPU / auto 混合 / cos /
  compile_s / run_s / peak_rss / failure_code / root_cause / next_action。

用法：
  python bench/admission.py                    # 全部 12 个
  python bench/admission.py --only resnet18,swin_t
  python bench/admission.py --no-coverage      # 跳过前端折叠统计，最快
  python bench/admission.py --no-auto          # 严格 NPU 失败后不再试 auto

输出：
  bench/model_cards/<name>.json
  bench/admission_matrix.json
  docs/p11_m0_matrix.md
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import threading
import time
import traceback
from contextlib import contextmanager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "bench"))
os.environ.setdefault("TORCH_HOME", os.path.join(ROOT, ".torch"))

import numpy as np  # noqa: E402
import onnx  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402

import npuforge as nf  # noqa: E402
from npuforge import coverage as cov  # noqa: E402

MODELS = os.path.join(ROOT, "models")
ART = os.path.join(ROOT, "bench", "artifacts", "admission")
WILD_ART = os.path.join(ROOT, "bench", "artifacts", "wild")
CARDS = os.path.join(ROOT, "bench", "model_cards")
OUT_JSON = os.path.join(ROOT, "bench", "admission_matrix.json")
OUT_MD = os.path.join(ROOT, "docs", "p11_m0_matrix.md")

BASE = json.load(open(os.path.join(ROOT, "bench", "baseline.json"), encoding="utf-8"))["models"]

# 12 个矩阵模型：5 个已适配基准 + 4 个通用视觉 + GPT-2 + 9B + Cohere。
# Qwen3.5-4B 作为“已知基线”另出一张卡，不占 12 的口径。
ONNX_BASELINES = {
    "resnet18": ("cv", os.path.join(MODELS, "resnet18.onnx")),
    "mobilenetv2": ("cv", os.path.join(MODELS, "mobilenetv2.onnx")),
    "bert-base": ("nlp", os.path.join(MODELS, "bert-base.onnx")),
    "whisper-tiny-encoder": ("audio", os.path.join(MODELS, "whisper-tiny-encoder.onnx")),
    "qwen2.5-0.5b-prefill": ("llm", os.path.join(MODELS, "qwen2.5-0.5b-prefill.onnx")),
}
WILD = {
    "vit_b_16": "cv",
    "convnext_tiny": "cv",
    "swin_t": "cv",
    "deeplabv3_resnet50": "cv",
}
GGUF_9B = r"H:\Qwen3.5-9B\Qwen3.5-9B-Q4_K_M.gguf"
COHERE = r"H:\cohere-transcribe-03-2026"
QWEN4B_SUMMARY = os.path.join(ROOT, "bench", "artifacts", "qwen35_4b", "bucket_split_summary.json")


# ---------------------------------------------------------------- 工具
def cos(a, b) -> float:
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.shape != b.shape:
        raise ValueError(f"shape 不一致：{a.shape} vs {b.shape}")
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def max_abs(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))))


def first_out(out: dict):
    return np.asarray(next(iter(out.values())), np.float32)


def classify_error(err: str) -> tuple[str, str, str]:
    """返回 (F 码, 根因, 下一步)。只按可验证的文本特征分类，不猜。"""
    s = (err or "").lower()
    if any(k in s for k in ("dynamic shape", "dynamic dimension", "affinereshape",
                            "不支持动态", "dynamic")):
        return "F4", "动态 shape 被编译器拒绝", "用 buckets 固化维度；超上限则拒绝"
    # 先判 shape 链：vpux 的 Reshape/PartialShape 报错里通常也带 opset1，
    # 如果先匹配 F2 会把「-1 未闭合」误判成「算子不支持」。
    shape_keys = ("shape_pattern", "partialshape", "not an integral",
                  "reshape_", "0×0", "0x0", "shape 链", "axis", "轴",
                  "concat", "broadcast", "dimension", "-1")
    if any(k in s for k in shape_keys):
        return "F3", "shape 链未闭合/轴语义错位", "补静态折叠、shape 传播，归一化负维度"
    if any(k in s for k in ("doesn't contain the operation", "doesn't contain operation",
                            "opset1", "unsupported op", "frontend_blocked", "算子 ",
                            "not implemented", "no exporter")):
        return "F2", "前端/IR 词汇不认该算子", "补 OV IR 层名映射或分解配方"
    if any(k in s for k in ("out of memory", "memory", "gib", "超过 npu", "preflight",
                            "invalid_argument", "zecommandqueue", "allocation")):
        return "F6", "内存/资源超预算", "逐层流式、切分、减 batch/seq、net.close()"
    if any(k in s for k in ("int4", "quant", "dequant", "scale", "zero_point",
                            "f16", "float16", "精度", "overflow", "underflow")):
        return "F5", "精度/量化路径不匹配", "功率缩放、图内反量化、CPU 回退"
    if any(k in s for k in ("compatibility", "compiler=", "npu=", "blob 与当前",
                            "driver", "固件", "firmware")):
        return "F8", "blob/驱动/固件不匹配", "用 nf doctor 预检并重编 blob"
    if any(k in s for k in ("parse", "safetensors", "gguf", "onnx", "missing key",
                            "unexpected key", "load", "读取")):
        return "F1", "格式/结构解析失败", "补格式解析或换标准格式"
    return "F7", "编译器内部/未知失败", "隔离子图、换等价写法、记录复现"


class PeakRSS:
    """采样当前进程 RSS 峰值；只用于 model card 的参考值。"""

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = None

    def _loop(self):
        p = psutil.Process()
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, p.memory_info().rss)
            except Exception:  # noqa: BLE001
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        try:
            self.peak = psutil.Process().memory_info().rss
        except Exception:  # noqa: BLE001
            self.peak = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        return False

    @property
    def mb(self):
        return round(self.peak / 2**20, 1)


def onnx_meta(path: str) -> dict:
    try:
        m = onnx.load(path, load_external_data=False)
        return {
            "onnx_mb": round(os.path.getsize(path) / 1e6, 2),
            "nodes": len(m.graph.node),
            "opset": max((o.version for o in m.opset_import), default=None),
            "inputs": [
                {"name": i.name, "shape": [d.dim_value if d.HasField("dim_value") else
                                           (d.dim_param or "?") for d in i.type.tensor_type.shape.dim],
                 "dtype": int(i.type.tensor_type.elem_type)}
                for i in m.graph.input
            ],
            "outputs": [
                {"name": o.name, "shape": [d.dim_value if d.HasField("dim_value") else
                                           (d.dim_param or "?") for d in o.type.tensor_type.shape.dim]}
                for o in m.graph.output
            ],
        }
    except Exception as e:  # noqa: BLE001
        return {"onnx_load_error": repr(e)[:300]}


def quick_coverage(path: str) -> dict:
    """不查 VCL 的前端折叠统计；避免 M0 被 coverage 的编译查询拖慢。"""
    try:
        r = cov.report(path, query=False)
        return {k: r.get(k) for k in
                ("layers_total", "layers_on_npu", "coverage", "layers_compute",
                 "compute_on_npu", "coverage_compute", "folded_ops", "ops_before_fold",
                 "frontend_blocked", "blocked_op", "error", "note")}
    except Exception as e:  # noqa: BLE001
        return {"coverage_error": repr(e)[:400]}


def base_spec_for(name: str) -> dict:
    b = BASE[name]
    feeds = {}
    rng = np.random.default_rng(20261214)
    for k, shape in b["inputs"].items():
        feeds[k] = rng.standard_normal(tuple(shape)).astype(np.float32)
    return feeds


# ---------------------------------------------------------------- 执行
def run_model(name: str, path: str, feeds: dict, domain: str,
              ref: np.ndarray | None = None, do_auto: bool = True) -> dict:
    card = {"name": name, "format": "onnx", "domain": domain, "path": path,
            "status": "fail", "strict": None, "auto": None,
            "failure_code": None, "root_cause": None, "next_action": None}
    if os.path.exists(path):
        card.update(onnx_meta(path))
    if ref is None:
        try:
            t0 = time.perf_counter()
            cpu = nf.load(path, device="cpu")
            ref = first_out(cpu.run(feeds))
            card["ref_device"] = "npuforge-cpu"
            card["ref_run_s"] = round(time.perf_counter() - t0, 3)
            cpu.close()
        except Exception as e:  # noqa: BLE001
            card["strict"] = {"ok": False, "error": repr(e)[:600]}
            card["failure_code"], card["root_cause"], card["next_action"] = classify_error(repr(e))
            return card

    # 严格 NPU
    with PeakRSS() as peak:
        t0 = time.perf_counter()
        try:
            net = nf.load(path, device="npu")
            compile_s = time.perf_counter() - t0
            run0 = time.perf_counter()
            out = first_out(net.run(feeds))
            run_s = time.perf_counter() - run0
            c = cos(out, ref)
            card["strict"] = {"ok": True, "cos": round(c, 7),
                              "max_abs": round(max_abs(out, ref), 6),
                              "compile_s": round(compile_s, 3),
                              "run_s": round(run_s, 3),
                              "out_shape": list(np.asarray(out).shape),
                              "summary": net.summary()}
            card["status"] = "full"
            net.close()
        except Exception as e:  # noqa: BLE001
            msg = repr(e)
            card["strict"] = {"ok": False, "error": msg[:900],
                              "compile_s": round(time.perf_counter() - t0, 3)}
            card["failure_code"], card["root_cause"], card["next_action"] = classify_error(msg)
    card["peak_rss_mb"] = peak.mb

    # 严格失败才试 auto，避免重复编译
    if card["status"] != "full" and do_auto:
        with PeakRSS() as peak2:
            t0 = time.perf_counter()
            try:
                net = nf.load(path, device=None)
                run0 = time.perf_counter()
                out = first_out(net.run(feeds))
                run_s = time.perf_counter() - run0
                c = cos(out, ref)
                card["auto"] = {"ok": True, "cos": round(c, 7),
                                "max_abs": round(max_abs(out, ref), 6),
                                "compile_s": round(time.perf_counter() - t0, 3),
                                "run_s": round(run_s, 3),
                                "out_shape": list(np.asarray(out).shape),
                                "summary": net.summary()}
                card["status"] = "hybrid"
                card["failure_code"] = None
                card["root_cause"] = None
                card["next_action"] = "auto 已切分；检查回退段占比"
                net.close()
            except Exception as e:  # noqa: BLE001
                msg = repr(e)
                code, root, nxt = classify_error(msg)
                card["auto"] = {"ok": False, "error": msg[:900],
                                "compile_s": round(time.perf_counter() - t0, 3),
                                "failure_code": code, "root_cause": root}
                # 严格模式的根因优先；auto 失败只作为附加记录，不能覆盖主 F 码。
                if not card.get("failure_code"):
                    card["failure_code"], card["root_cause"], card["next_action"] = code, root, nxt
                else:
                    card["auto_root_cause"] = root
        card.setdefault("peak_rss_mb", peak2.mb)
        card["peak_rss_mb"] = max(card.get("peak_rss_mb", 0), peak2.mb)
    return card


def run_onnx_baseline(name: str) -> dict:
    domain, path = ONNX_BASELINES[name]
    return run_model(name, path, base_spec_for(name), domain)


def run_wild(name: str) -> dict:
    from p9_wild import build as wild_build
    try:
        torch.backends.mha.set_fastpath_enabled(False)
    except Exception:  # noqa: BLE001
        pass
    # 必须和 ONNX 同源：每次都按固定种子重导出。否则会拿新随机权重的 torch
    # 参考去对比旧 ONNX 的输出，cos 会假跌到 0（M0 第一版就踩了这个坑）。
    torch.manual_seed(20261214)
    m, x, post = wild_build(name)
    with torch.no_grad():
        ref = post(m(x)).numpy().astype(np.float32)
    os.makedirs(WILD_ART, exist_ok=True)
    path = os.path.join(WILD_ART, f"{name}.onnx")
    torch.onnx.export(m, x, path, opset_version=17, dynamo=False,
                      input_names=["input"], output_names=["output"])
    return run_model(name, path, {"input": x.numpy().astype(np.float32)},
                     WILD.get(name, "cv"), ref=ref)


def run_gpt2() -> dict:
    from transformers import GPT2Config, GPT2LMHeadModel
    import transformers.models.gpt2.modeling_gpt2 as gpt2mod

    def _fixed_causal_mask(config, inputs_embeds=None, attention_mask=None,
                           past_key_values=None, position_ids=None, **kwargs):
        b, s = inputs_embeds.shape[0], inputs_embeds.shape[1]
        return torch.ones(b, 1, s, s, dtype=torch.bool,
                          device=inputs_embeds.device).tril()

    gpt2mod.create_causal_mask = _fixed_causal_mask
    torch.set_grad_enabled(False)
    cfg = GPT2Config(vocab_size=1000, n_positions=64, n_ctx=64, n_embd=256,
                     n_layer=4, n_head=4, resid_pdrop=0.0, embd_pdrop=0.0,
                     attn_pdrop=0.0)
    cfg._attn_implementation = "eager"
    m = GPT2LMHeadModel(cfg).eval()

    class W(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            return self.model(input_ids=input_ids,
                              attention_mask=attention_mask).logits

    w = W(m).eval()
    g = torch.Generator().manual_seed(20261214)
    ids = torch.randint(0, 1000, (1, 32), generator=g, dtype=torch.long)
    mask = torch.ones_like(ids)
    with torch.no_grad():
        ref = w(ids, mask).numpy().astype(np.float32)
    os.makedirs(WILD_ART, exist_ok=True)
    path = os.path.join(WILD_ART, "gpt2_tiny.onnx")
    # 每次都重导出，保证 ONNX 与 ref 是同一套随机权重。
    torch.onnx.export(w, (ids, mask), path, opset_version=17, dynamo=False,
                      input_names=["input_ids", "attention_mask"],
                      output_names=["logits"])
    feeds = {"input_ids": ids.numpy(), "attention_mask": mask.numpy()}
    return run_model("gpt2_tiny", path, feeds, "nlp", ref=ref)


# ---------------------------------------------------------------- 未接入卡
def gguf_card() -> dict:
    card = {"name": "qwen3.5-9b", "format": "gguf", "domain": "llm",
            "path": GGUF_9B, "status": "not_run", "failure_code": "F5",
            "root_cause": "9B Q4 需先展开/量化直通；NPU 当前只吃 f16 静态图",
            "next_action": "P11-M1：先做单层 f16 探针，再决定逐层流式或 int8 常驻"}
    try:
        import gguf
        r = gguf.GGUFReader(GGUF_9B)
        f = r.fields
        def val(k, default=None):
            return f[k].contents() if k in f else default
        n = sum(int(np.prod(t.shape)) for t in r.tensors)
        card.update({
            "params_b": round(n / 1e9, 4),
            "f16_gb": round(n * 2 / 1e9, 3),
            "int8_gb": round(n / 1e9, 3),
            "file_gb": round(sum(int(t.n_bytes) for t in r.tensors) / 1e9, 3),
            "tensors": len(r.tensors),
            "layers": val("qwen35.block_count"),
            "hidden": val("qwen35.embedding_length"),
            "ffn": val("qwen35.feed_forward_length"),
            "heads": val("qwen35.attention.head_count"),
            "kv_heads": val("qwen35.attention.head_count_kv"),
            "full_attention_interval": val("qwen35.full_attention_interval"),
            "arch": val("general.architecture"),
        })
    except Exception as e:  # noqa: BLE001
        card["error"] = repr(e)[:600]
    return card


def cohere_card() -> dict:
    card = {"name": "cohere-transcribe", "format": "safetensors", "domain": "asr",
            "path": COHERE, "status": "not_run", "failure_code": "F1",
            "root_cause": "safetensors 架构构造器未接 Cohere ASR（Conformer/CTC）",
            "next_action": "P11-W1：读 config/modeling，先让 nf.load 产出可分析图"}
    try:
        from safetensors import safe_open
        p = os.path.join(COHERE, "model.safetensors")
        f = safe_open(p, framework="pt")
        n = sum(int(np.prod(f.get_slice(k).get_shape())) for k in f.keys())
        card.update({"params_b": round(n / 1e9, 4),
                     "f16_gb": round(n * 2 / 1e9, 3),
                     "file_gb": round(os.path.getsize(p) / 1e9, 3),
                     "tensors": len(list(f.keys()))})
    except Exception as e:  # noqa: BLE001
        card["error"] = repr(e)[:600]
    return card


def qwen4b_card() -> dict:
    card = {"name": "qwen3.5-4b", "format": "safetensors", "domain": "llm",
            "path": r"H:\QQ群聊聊天内容自动总结发送\models\qwen3.5-4b-hf",
            "status": "known", "failure_code": None,
            "root_cause": None,
            "next_action": "保持三段切分；P11 不重跑，只做回归"}
    try:
        if os.path.exists(QWEN4B_SUMMARY):
            s = json.load(open(QWEN4B_SUMMARY, encoding="utf-8"))
            card["known_summary"] = s
    except Exception as e:  # noqa: BLE001
        card["error"] = repr(e)[:400]
    return card


# ---------------------------------------------------------------- 汇总
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, help="逗号分隔的模型名")
    ap.add_argument("--no-coverage", action="store_true")
    ap.add_argument("--no-auto", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="不沿用已有 matrix，全量重跑")
    args = ap.parse_args()

    os.makedirs(CARDS, exist_ok=True)
    os.makedirs(ART, exist_ok=True)
    names = None
    if args.only:
        names = {n.strip() for n in args.only.split(",") if n.strip()}

    cards = {}
    if not args.fresh and os.path.exists(OUT_JSON):
        try:
            cards = json.load(open(OUT_JSON, encoding="utf-8")).get("cards", {})
        except Exception:  # noqa: BLE001
            cards = {}
    order = (list(ONNX_BASELINES) + list(WILD) + ["gpt2_tiny", "qwen3.5-9b",
                                                "cohere-transcribe", "qwen3.5-4b"])
    for name in order:
        if names and name not in names:
            continue
        t0 = time.perf_counter()
        print(f"\n=== {name} ===", flush=True)
        try:
            if name in ONNX_BASELINES:
                card = run_onnx_baseline(name)
            elif name in WILD:
                card = run_wild(name)
            elif name == "gpt2_tiny":
                card = run_gpt2()
            elif name == "qwen3.5-9b":
                card = gguf_card()
            elif name == "cohere-transcribe":
                card = cohere_card()
            elif name == "qwen3.5-4b":
                card = qwen4b_card()
            else:
                continue
        except Exception as e:  # noqa: BLE001
            card = {"name": name, "status": "fail", "error": repr(e)[:900],
                    "trace": traceback.format_exc()[-1200:]}
            card["failure_code"], card["root_cause"], card["next_action"] = classify_error(repr(e))
        card["elapsed_s"] = round(time.perf_counter() - t0, 2)
        if not args.no_coverage and card.get("path", "").endswith(".onnx"):
            card["coverage"] = quick_coverage(card["path"])
        else:
            card.setdefault("coverage", None)
        cards[name] = card
        with open(os.path.join(CARDS, f"{name}.json"), "w", encoding="utf-8") as f:
            json.dump(card, f, ensure_ascii=False, indent=2)
        print(f"  {card.get('status')}  code={card.get('failure_code')}  "
              f"cos={((card.get('strict') or {}).get('cos') or (card.get('auto') or {}).get('cos'))}  "
              f"{card['elapsed_s']}s", flush=True)
        gc.collect()

    # 汇总
    matrix = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "cards": cards,
              "summary": {}}
    counts = {"full": 0, "hybrid": 0, "fail": 0, "not_run": 0, "known": 0}
    unexplained = []
    for n, c in cards.items():
        st = c.get("status", "fail")
        counts[st] = counts.get(st, 0) + 1
        if st == "fail" and not c.get("failure_code"):
            unexplained.append(n)
    matrix["summary"] = {**counts, "total": len(cards),
                         "unexplained_fail": unexplained}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(matrix, f, ensure_ascii=False, indent=2)

    # Markdown 表
    lines = ["# P11-M0 准入矩阵", "",
             f"> 生成时间：{matrix['generated_at']}　·　"
             f"full={counts.get('full',0)} hybrid={counts.get('hybrid',0)} "
             f"fail={counts.get('fail',0)} not_run={counts.get('not_run',0)} "
             f"known={counts.get('known',0)}", "",
             "| 模型 | 域 | 状态 | cos | 编译 s | 运行 s | 峰值 MB | F 码 | 根因 | 下一步 |",
             "|---|---|---|---:|---:|---:|---:|---|---|---|"]
    for n, c in cards.items():
        s = c.get("strict") or c.get("auto") or {}
        lines.append(
            f"| {n} | {c.get('domain','-')} | {c.get('status','fail')} | "
            f"{s.get('cos','-')} | {s.get('compile_s','-')} | {s.get('run_s','-')} | "
            f"{c.get('peak_rss_mb','-')} | {c.get('failure_code') or '-'} | "
            f"{(c.get('root_cause') or '-')[:40]} | {(c.get('next_action') or '-')[:46]} |")
    lines += ["", "## 口径", "",
              "- `full`：`device=\"npu\"` 严格编译并整图执行，cos 对 CPU/torch 参考。",
              "- `hybrid`：严格失败后 `device=None` 自动切分成功；回退段明细看 card 的 `auto.summary`。",
              "- `not_run`：M0 只登记结构与阻断原因，执行在 M1/W1 攻坚。",
              "- `known`：已有 P10 结论的基线，不重复跑。",
              "- F 码见 `docs/p11_compatibility.md` 第六节；`unexplained_fail` 必须为 0。",
              "", "## 完整卡", "", "见 `bench/model_cards/*.json` 与 `bench/admission_matrix.json`。"]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n-> {OUT_JSON}\n-> {OUT_MD}")
    print(json.dumps(matrix["summary"], ensure_ascii=False, indent=2))
    return 0 if not unexplained else 1


if __name__ == "__main__":
    sys.exit(main())
