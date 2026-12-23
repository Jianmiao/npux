"""Z22：覆盖语料与静态审计基线回归（不需 NPU runtime / 不编译）。"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def test_zero_coverage_corpus_static_manifest():
    """Tier0 锚点与少量 Tier1 模型静态全 NPU、IR 全覆盖。"""
    from bench.zero_coverage_audit import audit_model
    from bench.zero_coverage_corpus import get_cases

    ids = [
        "t0_sdxl_vae_resblock",
        "t0_sdxl_vae_attention",
        "t0_sdxl_clip_block",
        "t0_sdxl_unet_conv",
        "t1_llama_l1",
        "t1_bert_l1",
        "t1_whisper_encoder",
        "t1_donut_swin",
    ]
    cases = get_cases(ids=ids)
    assert len(cases) == len(ids)
    for case in cases:
        r = audit_model(case, run=False)
        assert r["export_ok"], f"{case.id}: {r.get('error')}"
        assert r["fallback_nodes"] == 0, f"{case.id}: {r.get('unsupported_at_en')}"
        assert r["status"] == "covered", f"{case.id}: {r.get('failure_stage')}"
        assert r["node_coverage"] == 1.0
        assert r["ir_coverage"] == 1.0
        assert r["npu_nodes"] > 0


def test_zero_coverage_corpus_known_gap_classification():
    """Z24 后 LSTM/GRU/Mixtral/Mamba 已静态全覆盖；动态 nonzero 仍归 dynamic_output。"""
    from bench.zero_coverage_audit import audit_model
    from bench.zero_coverage_corpus import get_cases

    by_id = {c.id: c for c in get_cases()}
    for cid in ("t2_lstm_small", "t2_gru_small", "t2_mixtral_moe_l1", "t2_mamba_l1"):
        r = audit_model(by_id[cid], run=False)
        assert r["export_ok"] is True, cid
        assert r["fallback_nodes"] == 0, (cid, r.get("unsupported_at_en"))
        assert r["status"] == "covered", (cid, r.get("failure_stage"))
        assert r["node_coverage"] == 1.0
        assert r["ir_coverage"] == 1.0
        assert r["npu_nodes"] > 0

    dyn = audit_model(by_id["t2_dynamic_nonzero"], run=False)
    assert dyn["export_ok"] is False
    assert dyn["failure_stage"] == "dynamic_output"


def test_zero_coverage_corpus_semantics_edges_static():
    """Z23 前置语义边界样本可导出；LeakyReLU/ELU 非默认参数当前走静态覆盖、运行期留待 Z23。"""
    from bench.zero_coverage_audit import audit_model
    from bench.zero_coverage_corpus import get_cases

    ids = [
        "t2_edge_leakyrelu_alpha",
        "t2_edge_elu_alpha",
        "t2_edge_conv_groups_dilation",
        "t2_edge_conv_transpose",
        "t2_edge_pool_ceil",
        "t2_edge_pad_reflect",
        "t2_edge_upsample_bilinear",
        "t2_edge_reduce_tuple_keepdim",
        "t2_edge_layernorm_eps",
        "t2_edge_slice_step",
    ]
    cases = get_cases(ids=ids)
    assert len(cases) == len(ids)
    for case in cases:
        r = audit_model(case, run=False)
        assert r["export_ok"], f"{case.id}: {r.get('error')}"
        assert r["fallback_nodes"] == 0, f"{case.id}: {r.get('unsupported_at_en')}"
        assert r["status"] == "covered", f"{case.id}: {r.get('failure_stage')}"


def test_zero_coverage_corpus_z28_new_architectures_static():
    """Z28：15 个现代 LLM / 多模态 / CNN / 音频新架构静态全 NPU、IR 全覆盖。"""
    from bench.zero_coverage_audit import audit_model
    from bench.zero_coverage_corpus import get_cases

    ids = [
        "t1_qwen3_l1",
        "t1_gemma2_l1",
        "t1_gemma3_text_l1",
        "t1_phi3_l1",
        "t1_deepseek_v3_l1",
        "t1_dinov2_small",
        "t1_siglip_vision",
        "t1_segformer_small",
        "t1_efficientnet_b0",
        "t1_densenet121",
        "t1_shufflenet_v2_small",
        "t1_squeezenet1_1",
        "t1_regnet_y400mf",
        "t1_whisper_decoder_l1",
        "t1_wav2vec2_small",
    ]
    cases = get_cases(ids=ids)
    assert len(cases) == len(ids)
    for case in cases:
        r = audit_model(case, run=False)
        assert r["export_ok"], f"{case.id}: {r.get('error')}"
        assert r["fallback_nodes"] == 0, f"{case.id}: {r.get('unsupported_at_en')}"
        assert r["status"] == "covered", f"{case.id}: {r.get('failure_stage')}"
        assert r["node_coverage"] == 1.0
        assert r["ir_coverage"] == 1.0
        assert r["npu_nodes"] > 0