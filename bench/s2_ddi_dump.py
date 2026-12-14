"""快照 ZE_extension_graph DDI 表：哪些槽位有实现、哪些为空。"""
import ctypes
import sys

sys.path.insert(0, r"E:\Intel NPU推理后端自建")
from npuforge import zero

rt = zero.Runtime()
tbl = rt._graph_ddi_table
entries = ctypes.cast(tbl.value, ctypes.POINTER(ctypes.c_void_p))

KNOWN = {0: "Create", 1: "Destroy", 2: "GetProperties", 4: "SetArgumentValue",
         6: "AppendGraphExecute", 11: "GetArgumentProperties3",
         21: "GetProperties2", 22: "GraphInitialize"}

print(f"DDI table @ {tbl.value:#x}")
dump = []
for i in range(0, 34):
    p = entries[i]
    if p:
        tag = KNOWN.get(i, "?")
        print(f"  [{i:>2}] {p:#012x}  {tag}")
        dump.append(i)
    else:
        print(f"  [{i:>2}] (null)")
print("\n非空槽位:", dump)
