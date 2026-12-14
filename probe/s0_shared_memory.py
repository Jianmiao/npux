"""S0-2：验证 NPU 与 Arc iGPU 能否跨驱动访问同一块内存。

这是三端架构唯一的硬未知数：
  可行 → 零拷贝流水线，中间张量不搬运
  不可行 → host 中转，多一次 memcpy，但流水线重叠仍成立

三个实验：
  A. GPU 能否读 NPU 分配的 zeMemAllocHost 内存（GPU copy engine 做 memcpy）
  B. NPU 能否把 GPU 分配的指针绑成 graph 参数（pfnSetArgumentValue 返回码）
  C. 若 B 通过，用 GPU 写入的数据跑一次真实推理，与 CPU 参考结果对拍

输出：bench/s0_shared_memory.json
"""

import ctypes
import json
import os
import sys
import time
from ctypes import (POINTER, c_char, c_char_p, c_float, c_size_t, c_uint8,
                    c_uint32, c_uint64, c_void_p, byref)

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import npuforge as nf
from npuforge.zero import (_CommandListDesc, _CommandQueueDesc, _ContextDesc,
                           _GraphArgProps3, _GraphProps2, _HostMemAllocDesc,
                           NPU_DTYPE, PRECISION, STYPE_CMD_LIST_DESC,
                           STYPE_CMD_QUEUE_DESC, STYPE_CONTEXT_DESC,
                           STYPE_HOST_MEM_ALLOC, result_name)

BLOB = os.path.join(ROOT, "probe", "mlp.blob")
OUT_DIR = os.path.join(ROOT, "bench")
os.makedirs(OUT_DIR, exist_ok=True)

NPU_DEVICE_ID = 0x7D1D
GPU_DEVICE_ID = 0x7D55


class L0Device:
    """一个 Level Zero 设备的最小封装，用于分配内存和跑 memcpy。"""

    def __init__(self, ze, want_device_id: int, label: str):
        self.ze = ze
        self.label = label
        self._bind()

        n = c_uint32(0)
        self._zeDriverGet(byref(n), None)
        drivers = (c_void_p * n.value)()
        self._zeDriverGet(byref(n), drivers)

        self.driver = None
        self.device = None
        for d in drivers:
            dn = c_uint32(0)
            self._zeDeviceGet(d, byref(dn), None)
            devs = (c_void_p * dn.value)()
            self._zeDeviceGet(d, byref(dn), devs)
            for dev in devs:
                did = self._device_id(d, dev)
                if did == want_device_id:
                    self.driver = d
                    self.device = dev
                    self.device_id = did
                    break
            if self.driver:
                break
        if not self.driver:
            raise RuntimeError(f"{label}: 找不到 device id {hex(want_device_id)}")

        ctx = c_void_p()
        cdesc = _ContextDesc(stype=STYPE_CONTEXT_DESC, pNext=None, flags=0)
        st = self._zeContextCreate(self.driver, byref(cdesc), byref(ctx))
        if st != 0:
            raise RuntimeError(f"{label}: zeContextCreate {result_name(st)}")
        self.context = ctx

    def _bind(self):
        L = self.ze

        def b(name, args):
            f = getattr(L, name)
            f.argtypes = args
            f.restype = c_uint32
            return f

        self._zeDriverGet = b("zeDriverGet", [POINTER(c_uint32), POINTER(c_void_p)])
        self._zeDeviceGet = b("zeDeviceGet", [c_void_p, POINTER(c_uint32), POINTER(c_void_p)])
        self._zeDeviceGetProperties = b("zeDeviceGetProperties", [c_void_p, c_void_p])
        self._zeContextCreate = b("zeContextCreate",
                                  [c_void_p, POINTER(_ContextDesc), POINTER(c_void_p)])
        self.zeMemAllocHost = b("zeMemAllocHost",
                                [c_void_p, POINTER(_HostMemAllocDesc), c_size_t, c_size_t,
                                 POINTER(c_void_p)])
        self.zeMemFree = b("zeMemFree", [c_void_p, c_void_p])
        self.zeCommandQueueCreate = b("zeCommandQueueCreate",
                                      [c_void_p, c_void_p, POINTER(_CommandQueueDesc),
                                       POINTER(c_void_p)])
        self.zeCommandListCreate = b("zeCommandListCreate",
                                     [c_void_p, c_void_p, POINTER(_CommandListDesc),
                                      POINTER(c_void_p)])
        self.zeCommandListClose = b("zeCommandListClose", [c_void_p])
        self.zeCommandListAppendMemoryCopy = b(
            "zeCommandListAppendMemoryCopy",
            [c_void_p, c_void_p, c_void_p, c_size_t, c_void_p, c_uint32, POINTER(c_void_p)])
        self.zeCommandQueueExecuteCommandLists = b(
            "zeCommandQueueExecuteCommandLists",
            [c_void_p, c_uint32, POINTER(c_void_p), c_void_p])
        self.zeCommandQueueSynchronize = b("zeCommandQueueSynchronize", [c_void_p, c_uint64])

    def _device_id(self, driver, device) -> int:
        class Props(ctypes.Structure):
            _fields_ = [("stype", c_uint32), ("pNext", c_void_p), ("type", c_uint32),
                        ("vendorId", c_uint32), ("deviceId", c_uint32), ("flags", c_uint32),
                        ("subdeviceId", c_uint32), ("coreClockRate", c_uint32),
                        ("maxMemAllocSize", c_uint64), ("maxHardwareContexts", c_uint32),
                        ("maxCommandQueuePriority", c_uint32), ("numThreadsPerEU", c_uint32),
                        ("physicalEUSimdWidth", c_uint32), ("numEUsPerSubslice", c_uint32),
                        ("numSubslicesPerSlice", c_uint32), ("numSlices", c_uint32),
                        ("timerResolution", c_uint64), ("timestampValidBits", c_uint32),
                        ("kernelTimestampValidBits", c_uint32), ("uuid", c_char * 16),
                        ("name", c_char * 256)]
        p = Props()
        p.stype = 0x3
        st = self._zeDeviceGetProperties(device, byref(p))
        if st != 0:
            return -1
        return int(p.deviceId)

    def alloc(self, nbytes: int) -> c_void_p:
        desc = _HostMemAllocDesc(stype=STYPE_HOST_MEM_ALLOC, pNext=None, flags=0)
        p = c_void_p()
        st = self.zeMemAllocHost(self.context, byref(desc), nbytes, 64, byref(p))
        if st != 0:
            raise RuntimeError(f"{self.label}: zeMemAllocHost {result_name(st)}")
        return p

    def to_np(self, ptr: c_void_p, nbytes: int, dtype) -> np.ndarray:
        raw = (c_uint8 * nbytes).from_address(ptr.value)
        return np.frombuffer(raw, dtype=dtype)

    def memcpy(self, dst: c_void_p, src: c_void_p, nbytes: int) -> tuple[str, float]:
        qdesc = _CommandQueueDesc(stype=STYPE_CMD_QUEUE_DESC, pNext=None, ordinal=0,
                                  index=0, flags=0, mode=0, priority=0)
        q = c_void_p()
        st = self.zeCommandQueueCreate(self.context, self.device, byref(qdesc), byref(q))
        if st != 0:
            raise RuntimeError(f"{self.label}: zeCommandQueueCreate {result_name(st)}")

        ldesc = _CommandListDesc(stype=STYPE_CMD_LIST_DESC, pNext=None,
                                 commandQueueGroupOrdinal=0, flags=0)
        cl = c_void_p()
        st = self.zeCommandListCreate(self.context, self.device, byref(ldesc), byref(cl))
        if st != 0:
            raise RuntimeError(f"{self.label}: zeCommandListCreate {result_name(st)}")

        t = time.perf_counter()
        st = self.zeCommandListAppendMemoryCopy(cl, dst, src, nbytes, None, 0, None)
        r1 = result_name(st)
        self.zeCommandListClose(cl)
        st = self.zeCommandQueueExecuteCommandLists(q, 1, byref(cl), None)
        r2 = result_name(st)
        st = self.zeCommandQueueSynchronize(q, 5_000_000_000)
        r3 = result_name(st)
        dt = (time.perf_counter() - t) * 1000
        return f"copy={r1} exec={r2} sync={r3}", dt


def pattern_fill(arr: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    arr[:] = rng.integers(0, 256, size=arr.shape, dtype=np.uint8)


def main():
    report = {}
    ze = ctypes.CDLL("ze_loader.dll")
    st = ctypes.CDLL("ze_loader.dll")
    st.zeInit.argtypes = [c_uint32]
    st.zeInit.restype = c_uint32
    st.zeInit(0)

    print("=" * 70)
    npu = L0Device(ze, NPU_DEVICE_ID, "NPU")
    gpu = L0Device(ze, GPU_DEVICE_ID, "GPU")
    print(f"NPU device 0x{npu.device_id:04X}  GPU device 0x{gpu.device_id:04X}")

    # ---------------- 实验 A：GPU 读 NPU 分配的内存 ----------------
    print("\n[A] GPU 是否可读 NPU 分配的 zeMemAllocHost 内存")
    size = 4 << 20
    a = npu.alloc(size)
    a_arr = npu.to_np(a, size, np.uint8)
    pattern_fill(a_arr, 1)
    digest_a_in = int(np.frombuffer(a_arr.tobytes(), dtype=np.uint8).astype(np.uint64).sum())

    b = gpu.alloc(size)
    b_arr = gpu.to_np(b, size, np.uint8)
    b_arr[:] = 0
    cp, cp_ms = gpu.memcpy(b, a, size)
    ok_a = bool(np.array_equal(a_arr, b_arr))
    print(f"    {size/(1<<20):.0f} MB  {cp}  {cp_ms:.2f} ms  equal={ok_a}")
    report["A_gpu_reads_npu_mem"] = {"ok": ok_a, "status": cp, "ms": round(cp_ms, 3),
                                     "size_mb": size // (1 << 20)}

    # ---------------- 实验 A2：NPU 侧能不能写完后 GPU 立刻看到（同地址） ----------------
    print("\n[A2] 反向：GPU 写入，NPU 从同一地址读到")
    gpu_src = gpu.alloc(size)
    gs = gpu.to_np(gpu_src, size, np.uint8)
    pattern_fill(gs, 2)
    cp2, cp2_ms = gpu.memcpy(a, gpu_src, size)
    ok_a2 = bool(np.array_equal(a_arr, gs))
    print(f"    {cp2}  {cp2_ms:.2f} ms  equal={ok_a2}")
    report["A2_npu_addr_written_by_gpu"] = {"ok": ok_a2, "status": cp2, "ms": round(cp2_ms, 3)}

    # ---------------- 实验 B：NPU 是否接受 GPU 分配的指针 ----------------
    print("\n[B] NPU 是否接受 GPU 分配的指针作为 graph 参数")
    rt = nf.Runtime()
    blob = open(BLOB, "rb").read()
    g = rt.load(blob)
    print(f"    graph args: " + ", ".join(
        f"[{x.index}]{x.name}{x.shape}{x.precision}" for x in g.args))

    in_arg = g.inputs[0]
    nbytes_in = in_arg.nbytes
    ext_in = gpu.alloc(nbytes_in)
    ext_arr = gpu.to_np(ext_in, nbytes_in, in_arg.dtype)
    ext_arr[:] = np.random.default_rng(7).standard_normal(ext_arr.shape).astype(in_arg.dtype)

    st = rt._setarg(g.handle, in_arg.index, ext_in)
    ok_b = (st == 0)
    print(f"    setArgumentValue(GPU ptr) -> {result_name(st)}")
    report["B_npu_accepts_gpu_ptr"] = {"ok": ok_b, "code": int(st), "status": result_name(st)}

    # ---------------- 实验 C：用 GPU 写入的数据真跑一次 ----------------
    result_c = {"ok": False, "reason": "skipped"}
    if ok_b:
        print("\n[C] 用 GPU 内存里的数据执行 NPU 推理并对拍")
        try:
            # 复现 mlp.blob 的权重：与 examples/mlp_e2e.py 相同种子
            rng = np.random.default_rng(20261212)
            W = (rng.standard_normal((512, 512)) * 0.05).astype(np.float16)
            xin = ext_arr.reshape(in_arg.shape)
            ref = np.maximum(xin.astype(np.float32) @ W.astype(np.float32), 0.0)

            # 手动执行（不走 Graph.run，因为它会把自己的 tensor 重新绑上去）
            cl = c_void_p()
            ldesc = _CommandListDesc(stype=STYPE_CMD_LIST_DESC, pNext=None,
                                     commandQueueGroupOrdinal=0, flags=0)
            rt.zeCommandListCreate(rt.context, rt.device, byref(ldesc), byref(cl))

            qdesc = _CommandQueueDesc(stype=STYPE_CMD_QUEUE_DESC, pNext=None, ordinal=0,
                                      index=0, flags=0, mode=0, priority=0)
            q = c_void_p()
            rt.zeCommandQueueCreate(rt.context, rt.device, byref(qdesc), byref(q))

            st = rt._init(g.handle)
            st_exec = rt._append_exec(cl, g.handle, None, None, 0, None)
            rt.zeCommandListClose(cl)
            rt.zeCommandQueueExecuteCommandLists(q, 1, byref(cl), None)
            rt.zeCommandQueueSynchronize(q, 10_000_000_000)

            out = g.outputs[0]
            y = g._tensors[out.index].array.astype(np.float32)
            err = np.abs(y - ref)
            cos = float((y.ravel() @ ref.ravel()) /
                        (np.linalg.norm(y) * np.linalg.norm(ref) + 1e-9))
            result_c = {"ok": bool(err.max() < 0.05), "max_abs_err": float(err.max()),
                        "cosine": cos, "init": result_name(st),
                        "append_exec": result_name(st_exec)}
            print(f"    max_err={err.max():.4f}  cosine={cos:.6f}")
        except Exception as e:
            result_c = {"ok": False, "reason": repr(e)}
            print(f"    failed: {e!r}")
    report["C_compute_from_gpu_mem"] = result_c

    # ---------------- 结论 ----------------
    verdict = ("zero-copy" if (ok_a and ok_a2 and ok_b and result_c.get("ok"))
               else "partial" if (ok_a and ok_b)
               else "host-staging")
    report["verdict"] = verdict
    print("\n" + "=" * 70)
    print(f"结论: {verdict}")
    print(f"  A  GPU 读 NPU 内存   : {'PASS' if ok_a else 'FAIL'}")
    print(f"  A2 GPU 写 NPU 地址   : {'PASS' if ok_a2 else 'FAIL'}")
    print(f"  B  NPU 收 GPU 指针   : {'PASS' if ok_b else 'FAIL'}")
    print(f"  C  跨端内存直算      : {'PASS' if result_c.get('ok') else 'FAIL'}")

    out_path = os.path.join(OUT_DIR, "s0_shared_memory.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n报告 -> {out_path}")

    g.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
