"""OpenCL 运行时（ctypes 直调 OpenCL.dll）。

S0-2 已经用这套绑定证明过 GPU shader 能直接读写 NPU 侧 zeMemAllocHost 分配的内存
（CL_MEM_USE_HOST_PTR 包一层就能当普通 global buffer 用）。S7 要拿它跑自写 kernel，
所以从 probe 脚本提升成库。

只包了自研 kernel 需要的最小子集：context/queue/buffer/program/kernel/enqueue。
不引 pyopencl —— 现有绑定够用，多一个依赖没有收益。
"""

import ctypes
from ctypes import (POINTER, c_float, c_char_p, c_int32, c_size_t, c_uint32, c_uint64,
                    c_void_p, byref)

import numpy as np

CL_SUCCESS = 0
CL_DEVICE_TYPE_GPU = 1 << 2
CL_MEM_READ_WRITE = 1 << 0
CL_MEM_COPY_HOST_PTR = 1 << 5
CL_MEM_USE_HOST_PTR = 1 << 3
CL_TRUE = 1

_PLATFORM_NAME = 0x0902
_DEVICE_NAME = 0x102B
_PROGRAM_BUILD_LOG = 0x1183

_DTYPE = {"float32": np.float32, "float16": np.float16}


class CLError(RuntimeError):
    pass


def _check(st, what):
    if st != CL_SUCCESS:
        raise CLError(f"{what} 失败，cl 错误码 {st}")
    return st


class Buffer:
    def __init__(self, rt, mem, shape, dtype, nbytes, host=None):
        self.rt, self.mem = rt, mem
        self.shape, self.dtype, self.nbytes = tuple(shape), dtype, nbytes
        self.host = host  # USE_HOST_PTR 时别名 host 内存，必须持有引用防 GC

    def read(self, shape=None, dtype=None):
        shape = shape or self.shape
        dtype = np.dtype(dtype or self.dtype)
        out = np.empty(int(np.prod(shape)), dtype)
        _check(self.rt.clEnqueueReadBuffer(self.rt.queue, self.mem, CL_TRUE, 0,
                                           out.nbytes, out.ctypes.data_as(c_void_p),
                                           0, None, None), "clEnqueueReadBuffer")
        return out.reshape(shape)

    def write(self, arr):
        a = np.ascontiguousarray(arr)
        _check(self.rt.clEnqueueWriteBuffer(self.rt.queue, self.mem, CL_TRUE, 0,
                                            a.nbytes, a.ctypes.data_as(c_void_p),
                                            0, None, None), "clEnqueueWriteBuffer")

    def release(self):
        if self.mem:
            self.rt.clReleaseMemObject(self.mem)
            self.mem = None


class Program:
    def __init__(self, rt, prog, source):
        self.rt, self.prog, self.source = rt, prog, source
        self._kernels = {}

    def kernel(self, name):
        if name not in self._kernels:
            err = c_int32(0)
            k = self.rt.clCreateKernel(self.prog, name.encode(), byref(err))
            _check(err.value, f"clCreateKernel({name})")
            self._kernels[name] = k
        return self._kernels[name]

    def __call__(self, name, args, global_size, local_size=None):
        return self.rt.launch(self.kernel(name), args, global_size, local_size)

    def release(self):
        for k in self._kernels.values():
            self.rt.clReleaseKernel(k)
        self._kernels.clear()
        if self.prog:
            self.rt.clReleaseProgram(self.prog)
            self.prog = None


class CL:
    """一个 context + 一个 in-order queue。"""

    def __init__(self, platform_name=None, device_name=None):
        self.lib = ctypes.CDLL("OpenCL.dll")
        b = self._bind
        b("clGetPlatformIDs", [c_uint32, POINTER(c_void_p), POINTER(c_uint32)])
        b("clGetPlatformInfo", [c_void_p, c_uint32, c_size_t, c_void_p, POINTER(c_size_t)])
        b("clGetDeviceIDs", [c_void_p, c_uint64, c_uint32, POINTER(c_void_p), POINTER(c_uint32)])
        b("clGetDeviceInfo", [c_void_p, c_uint32, c_size_t, c_void_p, POINTER(c_size_t)])
        b("clCreateContext", [c_void_p, c_uint32, POINTER(c_void_p), c_void_p, c_void_p,
                              POINTER(c_int32)], rest=c_void_p)
        b("clCreateCommandQueue", [c_void_p, c_void_p, c_uint64, POINTER(c_int32)], rest=c_void_p)
        b("clCreateProgramWithSource", [c_void_p, c_uint32, POINTER(c_char_p),
                                        POINTER(c_size_t), POINTER(c_int32)], rest=c_void_p)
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
        b("clEnqueueReadBuffer", [c_void_p, c_void_p, c_uint32, c_size_t, c_size_t,
                                  c_void_p, c_uint32, c_void_p, c_void_p])
        b("clEnqueueWriteBuffer", [c_void_p, c_void_p, c_uint32, c_size_t, c_size_t,
                                   c_void_p, c_uint32, c_void_p, c_void_p])
        b("clFinish", [c_void_p])
        b("clReleaseMemObject", [c_void_p])
        b("clReleaseKernel", [c_void_p])
        b("clReleaseProgram", [c_void_p])
        b("clReleaseCommandQueue", [c_void_p])
        b("clReleaseContext", [c_void_p])

        plat, dev, self.platform_name, self.device_name = self._pick(platform_name, device_name)
        err = c_int32(0)
        self.dev_arr = (c_void_p * 1)(dev)
        self.ctx = self.clCreateContext(None, 1, self.dev_arr, None, None, byref(err))
        _check(err.value, "clCreateContext")
        self.queue = self.clCreateCommandQueue(self.ctx, dev, 0, byref(err))
        _check(err.value, "clCreateCommandQueue")

    # ---------- 绑定 ----------
    def _bind(self, name, args, rest=c_int32):
        f = getattr(self.lib, name)
        f.argtypes, f.restype = args, rest
        setattr(self, name, f)
        return f

    def _info(self, fn, handle, param):
        n = c_size_t(0)
        fn(handle, param, 0, None, byref(n))
        buf = ctypes.create_string_buffer(n.value)
        fn(handle, param, n.value, buf, byref(n))
        return buf.value.decode("utf-8", "replace")

    def _pick(self, want_plat, want_dev):
        n = c_uint32(0)
        _check(self.clGetPlatformIDs(0, None, byref(n)), "clGetPlatformIDs")
        if n.value == 0:
            raise CLError("没有 OpenCL 平台")
        plats = (c_void_p * n.value)()
        self.clGetPlatformIDs(n.value, plats, byref(n))
        fallback = None
        for p in plats:
            pname = self._info(self.clGetPlatformInfo, p, _PLATFORM_NAME)
            nd = c_uint32(0)
            if self.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, None, byref(nd)) != CL_SUCCESS:
                continue
            if nd.value == 0:
                continue
            devs = (c_void_p * nd.value)()
            self.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd.value, devs, byref(nd))
            for d in devs:
                dname = self._info(self.clGetDeviceInfo, d, _DEVICE_NAME)
                if want_dev and want_dev in dname:
                    return p, d, pname, dname
                if fallback is None:
                    fallback = (p, d, pname, dname)
        if fallback is None:
            raise CLError("没有可用的 GPU 设备")
        return fallback

    # ---------- 资源 ----------
    def buffer(self, data=None, shape=None, dtype="float32", nbytes=None, host_ptr=False,
               flags=CL_MEM_READ_WRITE):
        if data is not None:
            a = np.ascontiguousarray(data)
            nbytes = a.nbytes
            if host_ptr:
                err = c_int32(0)
                mem = self.clCreateBuffer(self.ctx, flags | CL_MEM_USE_HOST_PTR,
                                          nbytes, a.ctypes.data_as(c_void_p), byref(err))
                _check(err.value, "clCreateBuffer(USE_HOST_PTR)")
                return Buffer(self, mem, a.shape, a.dtype.name, nbytes, host=a)
            err = c_int32(0)
            mem = self.clCreateBuffer(self.ctx, flags | CL_MEM_COPY_HOST_PTR,
                                      nbytes, a.ctypes.data_as(c_void_p), byref(err))
            _check(err.value, "clCreateBuffer(COPY_HOST_PTR)")
            return Buffer(self, mem, a.shape, str(a.dtype), nbytes)
        err = c_int32(0)
        mem = self.clCreateBuffer(self.ctx, flags, int(nbytes), None, byref(err))
        _check(err.value, "clCreateBuffer")
        return Buffer(self, mem, shape or (-1,), dtype, nbytes)

    def program(self, source: str) -> Program:
        src = ctypes.create_string_buffer(source.encode())
        p = c_char_p(ctypes.addressof(src))
        err = c_int32(0)
        prog = self.clCreateProgramWithSource(self.ctx, 1, byref(p), None, byref(err))
        _check(err.value, "clCreateProgramWithSource")
        st = self.clBuildProgram(prog, 1, self.dev_arr, b"", None, None)
        if st != CL_SUCCESS:
            log = ctypes.create_string_buffer(16384)
            n = c_size_t(0)
            self.clGetProgramBuildInfo(prog, self.dev_arr[0], _PROGRAM_BUILD_LOG, 16384,
                                       log, byref(n))
            raise CLError(f"kernel 编译失败（{st}）：{log.value.decode('utf-8', 'replace')[:1200]}")
        return Program(self, prog, source)

    # ---------- 执行 ----------
    def launch(self, kern, args, global_size, local_size=None):
        for i, a in enumerate(args):
            if isinstance(a, Buffer):
                _check(self.clSetKernelArg(kern, i, ctypes.sizeof(c_void_p),
                                           byref(c_void_p(a.mem))), "clSetKernelArg")
            elif a is None:  # NULL 指针（可选参数）
                _check(self.clSetKernelArg(kern, i, ctypes.sizeof(c_void_p),
                                           byref(c_void_p(None))), "clSetKernelArg")
            elif isinstance(a, np.ndarray):
                _check(self.clSetKernelArg(kern, i, a.nbytes,
                                           a.ctypes.data_as(c_void_p)), "clSetKernelArg")
            elif isinstance(a, (float, np.floating)):
                # S7-16：float 标量必须按 c_float 传。之前一律当 c_int32，
                # Clip 的 hi=6.0 按整数 6 写进 4 字节，内核当 float 读出来是
                # 8.4e-45（非规格化），于是 min(max(x,0), 8.4e-45) 把输出全压成 0。
                v = c_float(float(a))
                _check(self.clSetKernelArg(kern, i, ctypes.sizeof(v),
                                           byref(v)), "clSetKernelArg")
            else:
                v = c_int32(int(a))
                _check(self.clSetKernelArg(kern, i, ctypes.sizeof(v),
                                           byref(v)), "clSetKernelArg")
        g = (c_size_t * len(global_size))(*global_size)
        l = (c_size_t * len(local_size))(*local_size) if local_size else None
        _check(self.clEnqueueNDRangeKernel(self.queue, kern, len(global_size), None,
                                           g, l, 0, None, None), "clEnqueueNDRangeKernel")

    def finish(self):
        self.clFinish(self.queue)

    def release(self):
        try:
            self.clReleaseCommandQueue(self.queue)
            self.clReleaseContext(self.ctx)
        except Exception:
            pass
