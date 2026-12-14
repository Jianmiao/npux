"""S7-18e：确认 launch 传下去的 grid 与 kernel 看到的 global id 是否一致。

gemm_d 的最小 2-D 用例就错了（每行前四列完全相同），先排除「id 拿不到」这种可能：
这个内核只把 (gid0, gid1, gid2) 原样写进 buffer。
"""
import sys

sys.path.insert(0, ".")
import numpy as np

from npuforge.cl import CL

SRC = r"""
__kernel void dbg_k(__global int* out, const int M, const int N)
{
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    const int z = get_global_id(2);
    const int idx = x + M * (y + N * z);
    out[idx * 3 + 0] = x;
    out[idx * 3 + 1] = y;
    out[idx * 3 + 2] = z;
}
"""

cl = CL()
M, N, B = 4, 3, 2
buf = cl.buffer(np.zeros(M * N * B * 3, np.int32))
cl.program(SRC)("dbg_k", [buf, M, N], (M, N, B), (2, 1, 1))
got = buf.read().astype(np.int32).reshape(-1, 3)
exp = np.array([[x, y, z] for z in range(B) for y in range(N) for x in range(M)], np.int32)
print("got shape", got.shape)
ok = np.array_equal(got, exp)
print("grid 透传一致:", ok)
if not ok:
    print("got 前 6:", got[:6].tolist())
    print("exp 前 6:", exp[:6].tolist())
