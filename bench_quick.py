import sys, time
sys.path.insert(0, r"E:\Intel NPU推理后端自建")
import numpy as np
from npux.diffusion import align as AL
rng = np.random.default_rng(0)
reg = (rng.integers(0, 60000, 6598896)).astype(np.uint16).view(np.float16)
t=time.time(); idx = AL.build_window_index(reg); print("index %.1fs" % (time.time()-t))
w = (rng.integers(0, 60000, 1843200)).astype(np.uint16).view(np.float16)
t=time.time(); b = AL._bits(w).astype(np.uint64); print("bits %.1fs" % (time.time()-t))
t=time.time(); M = b.size-7; h = np.zeros(M, np.uint64); base=np.uint64(1000003)
for k in range(8): h = h*base + b[k:k+M]
print("hash %.1fs" % (time.time()-t))
t=time.time(); lo=np.searchsorted(idx.sorted_h,h,'left'); hi=np.searchsorted(idx.sorted_h,h,'right'); print("search %.1fs" % (time.time()-t))
