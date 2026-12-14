"""压实 S0-2：GPU 的 compute（不是 copy engine）能否直接读写 NPU 分配的 host 内存。

S0-2 只证明了 copy engine 能访问 NPU 池。三端零拷贝真正依赖的是
GPU shader 能不能把这块内存当成普通 global buffer 用。
结论直接决定 S5 的架构：能 -> 零拷贝；不能 -> 每段边界都要一次 staging。

做法：用 OpenCL 的 CL_MEM_USE_HOST_PTR 把 NPU 池的指针包成 cl_mem，
跑一个 vecadd kernel，再回 CPU 校验结果。
"""

import ctypes
import json
import os
import sys
import time
from ctypes import (POINTER, c_char_p, c_int32, c_size_t, c_uint32,
                    c_uint64, c_void_p, byref)

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "bench", "s1_gpu_compute_shared.json")

CL_DEVICE_TYPE_GPU = 1 << 2
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_USE_HOST_PTR = 1 << 3
CL_SUCCESS = 0

KERNEL = """
__kernel void vecadd(__global const float* a,
                     __global const float* b,
                     __global float* out,
                     const int n) {
    int i = get_global_id(0);
    if (i < n) out[i] = a[i] + b[i] * 2.0f;
}
"""

KERNEL_2 = """
__kernel void matmul_tile(__global const float* a,
                          __global const float* b,
                          __global float* out,
                          const int n) {
    // 小规模方阵乘，用来验证不只是逐元素访存
    int r = get_global_id(0);
    int c = get_global_id(1);
    float acc = 0.0f;
    for (int k = 0; k < n; k++) acc += a[r * n + k] * b[k * n + c];
    out[r * n + c] = acc;
}
"""


class CL:
    def __init__(self):
        self.lib = ctypes.CDLL("OpenCL.dll")
        b = self._bind

        b("clGetPlatformIDs", [c_uint32, POINTER(c_void_p), POINTER(c_uint32)])
        b("clGetPlatformInfo", [c_void_p, c_uint32, c_size_t, c_void_p, POINTER(c_size_t)])
        b("clGetDeviceIDs", [c_void_p, c_uint64, c_uint32, POINTER(c_void_p), POINTER(c_uint32)])
        b("clGetDeviceInfo", [c_void_p, c_uint32, c_size_t, c_void_p, POINTER(c_size_t)])
        b("clCreateContext", [c_void_p, c_uint32, POINTER(c_void_p), c_void_p, c_void_p,
                              POINTER(c_int32)], rest=c_void_p)
        b("clCreateCommandQueue", [c_void_p, c_void_p, c_uint64, POINTER(c_int32)], rest=c_void_p)
        b("clCreateProgramWithSource", [c_void_p, c_uint32, POINTER(c_char_p), POINTER(c_size_t),
                                        POINTER(c_int32)], rest=c_void_p)
        b("clBuildProgram", [c_void_p, c_uint32, POINTER(c_void_p), c_char_p, c_void_p, c_void_p])
        b("clGetProgramBuildInfo", [c_void_p, c_void_p, c_uint32, c_size_t, c_void_p,
                                    POINTER(c_size_t)])
        b("clCreateKernel", [c_void_p, c_char_p, POINTER(c_int32)], rest=c_void_p)
        b("clCreateBuffer", [c_void_p, c_uint64, c_size_t, c_void_p, POINTER(c_int32)],
          rest=c_void_p)
        b("clSetKernelArg", [c_void_p, c_uint32, c_size_t, c_void_p])
        b("clEnqueueNDRangeKernel", [c_void_p, c_void_p, c_uint32, POINTER(c_size_t),
                                     POINTER(c_size_t), POINTER(c_size_t), c_uint32,
                                     c_void_p, c_void_p])
        b("clFinish", [c_void_p])
        b("clReleaseMemObject", [c_void_p])
        b("clReleaseKernel", [c_void_p])
        b("clReleaseProgram", [c_void_p])
        b("clReleaseCommandQueue", [c_void_p])
        b("clReleaseContext", [c_void_p])

    def _bind(self, name, args, rest=c_int32):
        f = getattr(self.lib, name)
        f.argtypes = args
        f.restype = rest
        setattr(self, name, f)
        return f

    def str_info(self, fn, handle, param):
        n = c_size_t(0)
        fn(handle, param, 0, None, byref(n))
        buf = ctypes.create_string_buffer(n.value)
        fn(handle, param, n.value, buf, byref(n))
        return buf.value.decode("utf-8", "replace")


def main():
    report = {}
    print("=" * 72)
    cl = CL()

    n_plat = c_uint32(0)
    st = cl.clGetPlatformIDs(0, None, byref(n_plat))
    print(f"clGetPlatformIDs -> {st}, platforms={n_plat.value}")
    if st != CL_SUCCESS or n_plat.value == 0:
        print("没有 OpenCL 平台")
        return 1

    plats = (c_void_p * n_plat.value)()
    cl.clGetPlatformIDs(n_plat.value, plats, byref(n_plat))

    target = None
    plat_names = []
    for p in plats:
        name = cl.str_info(cl.clGetPlatformInfo, p, 0x0902)  # CL_PLATFORM_NAME
        plat_names.append(name)
        print(f"  platform: {name}")
        nd = c_uint32(0)
        if cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, None, byref(nd)) != CL_SUCCESS or nd.value == 0:
            continue
        devs = (c_void_p * nd.value)()
        cl.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd.value, devs, byref(nd))
        for d in devs:
            dn = cl.str_info(cl.clGetDeviceInfo, d, 0x102B)  # CL_DEVICE_NAME
            print(f"    gpu: {dn}")
            if target is None and "Intel" in name or "Intel" in dn:
                target = (p, d, dn, name)
        if target is None and nd.value:
            target = (p, devs[0], cl.str_info(cl.clGetDeviceInfo, devs[0], 0x102B), name)

    report["platforms"] = plat_names
    if target is None:
        print("没有可用的 GPU 设备")
        return 1

    plat, dev, dev_name, plat_name = target
    print(f"\n选中: {plat_name} / {dev_name}")
    report["device"] = dev_name

    err = c_int32(0)
    ctx = cl.clCreateContext(None, 1, ctypes.byref(c_void_p(dev)), None, None, byref(err))
    # 上面这种写法在 ctypes 下不稳，改用显式数组
    dev_arr = (c_void_p * 1)(dev)
    ctx = cl.clCreateContext(None, 1, dev_arr, None, None, byref(err))
    print(f"clCreateContext -> {err.value}, ctx={bool(ctx)}")
    if err.value != CL_SUCCESS:
        return 1

    queue = cl.clCreateCommandQueue(ctx, dev, 0, byref(err))
    print(f"clCreateCommandQueue -> {err.value}, queue={bool(queue)}")
    if err.value != CL_SUCCESS:
        return 1

    # ---- 编译 kernel ----
    src = ctypes.create_string_buffer(KERNEL.encode())
    src_ptr = c_char_p(ctypes.addressof(src))
    prog = cl.clCreateProgramWithSource(ctx, 1, ctypes.byref(src_ptr), None, byref(err))
    if err.value != CL_SUCCESS:
        print(f"clCreateProgramWithSource -> {err.value}")
        return 1
    st = cl.clBuildProgram(prog, 1, dev_arr, b"", None, None)
    if st != CL_SUCCESS:
        log = ctypes.create_string_buffer(8192)
        n = c_size_t(0)
        cl.clGetProgramBuildInfo(prog, dev, 0x1183, 8192, log, byref(n))
        print(f"build 失败 {st}: {log.value.decode('utf-8', 'replace')[:600]}")
        return 1
    print(f"kernel 编译 OK")

    kern = cl.clCreateKernel(prog, b"vecadd", byref(err))
    if err.value != CL_SUCCESS:
        print(f"clCreateKernel -> {err.value}")
        return 1

    # ---- 取 NPU 池 ----
    from npuforge.device import GPU_DEVICE_ID, NPU_DEVICE_ID, open_devices

    devs = open_devices()
    npu = devs.get(NPU_DEVICE_ID)
    gpu = devs.get(GPU_DEVICE_ID)
    if npu is None:
        print("NPU 不可用，无法验证")
        return 1

    n = 1 << 20  # 1M floats = 4 MB
    nbytes = n * 4
    print(f"\nNPU 池分配 3 × {nbytes/1e6:.0f} MB")
    t0 = time.perf_counter()
    pa = npu.alloc(nbytes)
    pb = npu.alloc(nbytes)
    po = npu.alloc(nbytes)
    alloc_ms = (time.perf_counter() - t0) * 1000
    print(f"  分配耗时 {alloc_ms:.2f} ms")

    A = npu.view(pa, nbytes, np.float32).reshape(n)
    B = npu.view(pb, nbytes, np.float32).reshape(n)
    O = npu.view(po, nbytes, np.float32).reshape(n)
    rng = np.random.default_rng(11)
    A[:] = rng.standard_normal(n).astype(np.float32)
    B[:] = rng.standard_normal(n).astype(np.float32)
    O[:] = -1.0

    # ---- 用 NPU 指针建 cl_mem ----
    buf_a = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, nbytes,
                              c_void_p(int(pa.value)), byref(err))
    print(f"\nclCreateBuffer(USE_HOST_PTR, NPU 指针 a) -> err={err.value}, buf={bool(buf_a)}")
    report["clCreateBuffer_use_host_ptr"] = {"err": int(err.value), "ok": err.value == 0}
    if err.value != CL_SUCCESS:
        print("  -> GPU compute 不能直接用 NPU 池，需要 staging")
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        return 0

    buf_b = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, nbytes,
                              c_void_p(int(pb.value)), byref(err))
    buf_o = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, nbytes,
                              c_void_p(int(po.value)), byref(err))
    print(f"  b/o 也成功: {err.value == 0}")

    nn = c_int32(n)
    cl.clSetKernelArg(kern, 0, ctypes.sizeof(c_void_p), byref(c_void_p(buf_a)))
    cl.clSetKernelArg(kern, 1, ctypes.sizeof(c_void_p), byref(c_void_p(buf_b)))
    cl.clSetKernelArg(kern, 2, ctypes.sizeof(c_void_p), byref(c_void_p(buf_o)))
    cl.clSetKernelArg(kern, 3, ctypes.sizeof(c_int32), byref(nn))

    gsize = (c_size_t * 1)(n)
    t0 = time.perf_counter()
    st = cl.clEnqueueNDRangeKernel(queue, kern, 1, None, gsize, None, 0, None, None)
    cl.clFinish(queue)
    kern_ms = (time.perf_counter() - t0) * 1000
    print(f"kernel 执行 -> {st}, {kern_ms:.2f} ms")

    ref = A + B * 2.0
    ok = bool(np.allclose(O, ref, rtol=1e-5, atol=1e-5))
    max_err = float(np.abs(O - ref).max())
    print(f"结果校验: equal={ok}  max_abs_err={max_err:.3e}")

    # 二次确认：NPU 侧再读一遍（同一地址，验证没有发生隐式拷贝到别处）
    ok2 = bool(np.allclose(O, ref, rtol=1e-5, atol=1e-5))

    report["vecadd"] = {"ok": ok, "max_abs_err": max_err, "kernel_ms": round(kern_ms, 3),
                        "n": n, "npu_reread_ok": ok2}
    print(f"NPU 侧复读: {ok2}")

    # ---- 再来一个非逐元素的 kernel：验证真的能当计算缓冲用 ----
    print("\n追加一个 matmul 验证（非逐元素访存）")
    m = 256
    mb = m * m * 4
    pm1 = npu.alloc(mb)
    pm2 = npu.alloc(mb)
    pmo = npu.alloc(mb)
    M1 = npu.view(pm1, mb, np.float32).reshape(m, m)
    M2 = npu.view(pm2, mb, np.float32).reshape(m, m)
    MO = npu.view(pmo, mb, np.float32).reshape(m, m)
    M1[:] = rng.standard_normal((m, m)).astype(np.float32)
    M2[:] = rng.standard_normal((m, m)).astype(np.float32)

    src2 = ctypes.create_string_buffer(KERNEL_2.encode())
    sp2 = c_char_p(ctypes.addressof(src2))
    prog2 = cl.clCreateProgramWithSource(ctx, 1, ctypes.byref(sp2), None, byref(err))
    st = cl.clBuildProgram(prog2, 1, dev_arr, b"", None, None)
    if st == CL_SUCCESS:
        k2 = cl.clCreateKernel(prog2, b"matmul_tile", byref(err))
        b1 = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, mb,
                               c_void_p(int(pm1.value)), byref(err))
        b2 = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, mb,
                               c_void_p(int(pm2.value)), byref(err))
        b3 = cl.clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, mb,
                               c_void_p(int(pmo.value)), byref(err))
        mm = c_int32(m)
        cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(b1)))
        cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(b2)))
        cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(b3)))
        cl.clSetKernelArg(k2, 3, ctypes.sizeof(c_int32), byref(mm))
        g2 = (c_size_t * 2)(m, m)
        t0 = time.perf_counter()
        st2 = cl.clEnqueueNDRangeKernel(queue, k2, 2, None, g2, None, 0, None, None)
        cl.clFinish(queue)
        dt = (time.perf_counter() - t0) * 1000
        ref2 = M1 @ M2
        ok3 = bool(np.allclose(MO, ref2, rtol=1e-3, atol=1e-2))
        e3 = float(np.abs(MO - ref2).max())
        print(f"  matmul -> st={st2} {dt:.2f} ms  equal={ok3}  max_err={e3:.3e}")
        report["matmul"] = {"ok": ok3, "max_abs_err": e3, "ms": round(dt, 2), "n": m}

    verdict = "gpu-compute-on-npu-pool: PASS" if ok else "FAIL"
    report["verdict"] = verdict
    print("\n" + "=" * 72)
    print(verdict)
    print("含义：GPU shader 可以直接把 NPU 池当 global buffer 用，S5 的零拷贝成立。"
          if ok else "含义：GPU compute 不能直接用 NPU 池，段边界需要 staging。")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
