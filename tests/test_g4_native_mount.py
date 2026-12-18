"""G4：原生权重直接挂载（不重打包、不额外复制、NPU/GPU 共用同池）。"""
from __future__ import annotations

import json
import os
import struct

import numpy as np
import torch

from npux.dynamic import DynamicModelRuntime, build_dynamic_graph, build_weightpack
from npux.dynamic.native_weights import NativeWeightSource
from npux.formats import safetensors_fmt
from npux.ir import GraphBuilder


def _tiny_graph(seed=7):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((4, 3)).astype(np.float32)
    b = rng.standard_normal((3,)).astype(np.float32)
    gb = GraphBuilder("tiny")
    gb.add_input("x", (1, 4), "float32")
    gb.add_weight("w", w)
    gb.add_weight("b", b)
    gb.set_shape("h", (1, 3), "float32")
    gb.add_op("MatMul", ["x", "w"], ["h"], name="mm")
    gb.set_shape("out", (1, 3), "float32")
    gb.add_op("Add", ["h", "b"], ["out"], name="add")
    gb.add_output("out", (1, 3), "float32")
    return gb.build(), w, b


def _tiny_gguf(path, tensors: dict):
    """写极简 gguf v3（只含 F32/F16 张量，无 metadata），用于单测。"""
    names = list(tensors)
    buf = bytearray(struct.pack("<IIQQ", 0x46554747, 3, len(names), 0))
    blobs = bytearray()
    for name in names:
        arr = tensors[name]
        if arr.dtype == np.float32:
            ttype = 0
        elif arr.dtype == np.float16:
            ttype = 1
        else:
            raise ValueError(arr.dtype)
        b = name.encode()
        buf += struct.pack("<Q", len(b)) + b
        buf += struct.pack("<I", arr.ndim)
        for d in reversed(arr.shape):
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", ttype, len(blobs))
        blobs += arr.tobytes()
    align = 32
    pad = (-len(buf)) % align
    buf += b"\x00" * pad + blobs
    with open(path, "wb") as f:
        f.write(buf)


def test_native_source_formats_views_and_direct_copy(tmp_path):
    w16 = np.arange(24, dtype=np.float16).reshape(4, 6)
    b32 = np.arange(3, dtype=np.float32)

    # safetensors：mmap 零拷贝视图 + 同 dtype 直拷
    st = str(tmp_path / "t.safetensors")
    safetensors_fmt.save(st, {"w": w16, "b": b32})
    with NativeWeightSource(st) as src:
        assert src.fmt == "safetensors" and set(src.names) == {"w", "b"}
        v = src.view("w")
        assert v.dtype == np.float16 and np.array_equal(v, w16)
        dst = np.empty_like(w16)
        stt = src.write_into("w", dst)
        assert stt["direct"] is True and np.array_equal(dst, w16)

    # pth：CPU tensor numpy 视图；bf16 可转 f32
    pt = str(tmp_path / "t.pth")
    torch.save({"w": torch.from_numpy(w16.copy()), "b": torch.from_numpy(b32.copy()),
                "bf": torch.tensor([[1.5, -2.0]], dtype=torch.bfloat16)}, pt)
    with NativeWeightSource(pt) as src:
        assert src.fmt == "pth" and src.info("bf")["dtype"] == "bfloat16"
        dst = np.empty_like(w16)
        assert src.write_into("w", dst)["direct"] is True and np.array_equal(dst, w16)
        assert np.allclose(src.view("bf", dtype="float32"), [[1.5, -2.0]])

    # gguf：F32/F16 直读 + 直接写池
    gg = str(tmp_path / "t.gguf")
    w32 = np.arange(12, dtype=np.float32).reshape(4, 3)
    _tiny_gguf(gg, {"w": w32, "b": np.arange(3, dtype=np.float16)})
    with NativeWeightSource(gg) as src:
        assert src.fmt == "gguf" and src.info("w")["shape"] == (4, 3)
        assert np.array_equal(src.view("w"), w32)
        dst = np.empty_like(w32)
        stt = src.write_into("w", dst)
        assert stt["direct"] is True and np.array_equal(dst, w32)

    # 3x3 空间转置变换：仅 4D 3x3 生效，非 3x3 保持直拷
    conv = np.arange(2 * 3 * 3 * 3, dtype=np.float32).reshape(2, 3, 3, 3)
    st2 = str(tmp_path / "conv.safetensors")
    safetensors_fmt.save(st2, {"conv": conv, "dense": w32})
    with NativeWeightSource(st2) as src:
        dst = np.empty_like(conv)
        stt = src.write_into("conv", dst, transform="spatial_transpose_3x3")
        assert stt["direct"] is False
        assert np.array_equal(dst, conv.transpose(0, 1, 3, 2))
        d2 = np.empty_like(w32)
        stt2 = src.write_into("dense", d2, transform="spatial_transpose_3x3")
        assert stt2["direct"] is True and np.array_equal(d2, w32)
        d3 = np.empty((3, 4), dtype=np.float32)
        stt3 = src.write_into("dense", d3, transform={"type": "transpose", "axes": [1, 0]})
        assert stt3["direct"] is False and np.array_equal(d3, w32.T)
        try:
            src.write_into("dense", d2, transform={"type": "transpose", "axes": [1, 0]})
            raise AssertionError("转置后 shape 不符应报错")
        except Exception as e:
            assert "目标布局" in str(e)


def test_mounted_native_no_weights_bin_and_shared_buffer(tmp_path):
    graph, w, b = _tiny_graph()
    st_path = str(tmp_path / "tiny.safetensors")
    safetensors_fmt.save(st_path, {"w": w.astype(np.float16), "b": b.astype(np.float16)})
    out_dir = str(tmp_path / "dyn_mount")
    man = build_dynamic_graph(
        graph, out_dir, weight_dtype="float16",
        native_source=st_path, native_names={"w", "b"},
        native_format="safetensors", log=lambda _s: None,
    )
    assert man["pool"] is None and man["native_source"]["format"] == "safetensors"
    assert man["metadata"]["native_mount"] is True
    assert not os.path.exists(os.path.join(out_dir, "weights.bin"))
    assert any(seg["weights"] for seg in man["segments"])

    x = np.array([[0.3, -1.2, 0.7, 0.05]], dtype=np.float32)
    ref = x @ w.astype(np.float16).astype(np.float32) + b.astype(np.float16).astype(np.float32)

    rt = DynamicModelRuntime(os.path.join(out_dir, "manifest.json"), log=lambda _s: None)
    try:
        res = rt.run(x=x)
        np.testing.assert_allclose(res, ref, atol=2e-2, rtol=2e-2)
        assert rt.native_stats["pool_source"] == "native"
        assert rt.native_stats["native_format"] == "safetensors"
        assert rt.native_stats["native_weights"] == 2
        wv = rt.weight_view("w")
        off = next(x["offset"] for x in man["segments"][0]["weights"] if x["name"] == "w")
        assert wv.ctypes.data == rt.pool_address + off
        assert rt.weight_pool_snapshot().ctypes.data == rt.pool_address
        np.testing.assert_array_equal(wv, w.astype(np.float16))
        from npux.dynamic.xpu_bridge import XpuWeightStager

        stager = XpuWeightStager(rt, device="cpu", scratch_mb=4)
        staged = stager.stage_into_scratch("w")
        np.testing.assert_array_equal(staged.numpy(), w.astype(np.float16))
    finally:
        rt.close()

    pack_dir = tmp_path / "pack_mount"
    pack = build_weightpack(os.path.join(out_dir, "manifest.json"), str(pack_dir), log=lambda _s: None)
    assert pack.native_mounted and pack.data["pool"] is None
    assert not os.path.exists(str(pack_dir / "weights.bin"))
    assert pack.validate()["tensors"] == 2
    assert pack.read_weight("w").dtype == np.float16
    np.testing.assert_array_equal(pack.read_weight("w"), w.astype(np.float16))
    from npux.dynamic.ir_executor import IRSegmentExecutor

    ex = IRSegmentExecutor(pack, device="cpu")
    try:
        out_cpu = ex.run_segment(pack.segments[0], {"x": x})["out"]
        np.testing.assert_allclose(out_cpu, ref, atol=2e-2, rtol=2e-2)
    finally:
        ex.close()
    rt2 = DynamicModelRuntime(pack.pack_path, log=lambda _s: None)
    try:
        np.testing.assert_allclose(rt2.run(x=x), ref, atol=2e-2, rtol=2e-2)
        assert rt2.native_stats["pool_source"] == "native"
    finally:
        rt2.close()


def test_mounted_f32_direct_copy_and_weightpack_native_override(tmp_path):
    """f32 原生权重 + 目标 f32：所有条目走同 dtype 直拷，零转换。"""
    graph, w, b = _tiny_graph()
    st_f32 = str(tmp_path / "tiny_f32.safetensors")
    safetensors_fmt.save(st_f32, {"w": w, "b": b})
    out_dir = str(tmp_path / "dyn_mount_f32")
    man = build_dynamic_graph(
        graph, out_dir, weight_dtype="float32",
        native_source=st_f32, native_names={"w", "b"},
        native_format="safetensors", log=lambda _s: None,
    )
    rt = DynamicModelRuntime(os.path.join(out_dir, "manifest.json"), log=lambda _s: None)
    try:
        assert rt.native_stats["native_direct_weights"] == 2
        assert rt.native_stats["native_direct_bytes"] == w.nbytes + b.nbytes
        assert rt.native_stats["native_converted_weights"] == 0
        x = np.ones((1, 4), np.float32)
        y = rt.run(x=x)
        ref = x @ w + b
        np.testing.assert_allclose(y, ref, atol=2e-3, rtol=2e-3)
    finally:
        rt.close()

    std_dir = str(tmp_path / "dyn_std_f32")
    build_dynamic_graph(graph, std_dir, weight_dtype="float32", log=lambda _s: None)
    assert os.path.exists(os.path.join(std_dir, "weights.bin"))
    st_f16_override = str(tmp_path / "override_f16.safetensors")
    safetensors_fmt.save(st_f16_override, {"w": w.astype(np.float16), "b": b.astype(np.float16)})
    st_f32_override = str(tmp_path / "override_f32.safetensors")
    safetensors_fmt.save(st_f32_override, {"w": w, "b": b})
    pack = build_weightpack(os.path.join(std_dir, "manifest.json"),
                            str(tmp_path / "pack_f32"), log=lambda _s: None)
    assert not pack.native_mounted
    pack.mount_native(st_f16_override)
    assert pack.native_mounted and pack.native_source["path"] == os.path.abspath(st_f16_override)
    assert pack.view_weight_entry(next(x for x in pack.tensors() if x["name"] == "w")).dtype == np.float32
    np.testing.assert_allclose(pack.read_weight("w"), w, atol=1e-3, rtol=1e-3)
    pack.close_native()

    rt2 = DynamicModelRuntime(
        os.path.join(std_dir, "manifest.json"), native_weights=st_f32_override, log=lambda _s: None
    )
    try:
        assert rt2.native_stats["pool_source"] == "native"
        assert rt2.native_stats["native_direct_weights"] == 2
        np.testing.assert_allclose(rt2.run(x=np.ones((1, 4), np.float32)),
                                   np.ones((1, 4), np.float32) @ w + b, atol=2e-3)
    finally:
        rt2.close()


def test_mounted_wrong_tensor_name_gives_clear_error(tmp_path):
    graph, w, b = _tiny_graph()
    st_path = str(tmp_path / "tiny.safetensors")
    safetensors_fmt.save(st_path, {"w": w.astype(np.float16), "b": b.astype(np.float16)})
    out_dir = str(tmp_path / "dyn_mount")
    man = build_dynamic_graph(
        graph, out_dir, weight_dtype="float16",
        native_source=st_path, native_names={"w", "b"},
        native_format="safetensors", log=lambda _s: None,
    )
    for seg in man["segments"]:
        for wt in seg["weights"]:
            wt["name"] = "not_exist_" + wt["name"]
    bad = os.path.join(out_dir, "bad_manifest.json")
    with open(bad, "w", encoding="utf-8") as f:
        json.dump(man, f)
    try:
        DynamicModelRuntime(bad, log=lambda _s: None)
        raise AssertionError("缺失原生张量应报错")
    except KeyError as e:
        assert "找不到张量" in str(e) and "not_exist_" in str(e)