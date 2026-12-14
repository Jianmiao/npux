"""列出 NPU Level Zero UMD 的导出符号，找 QueryNetwork 相关入口。"""
import pefile

P = r"C:\Windows\System32\DriverStore\FileRepository\npu.inf_amd64_b3a09e583a479e60\npu_level_zero_umd.dll"
pe = pefile.PE(P, fast_load=True)
pe.parse_data_directories(
    directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_EXPORT"]])
names = [s.name.decode() for s in pe.DIRECTORY_ENTRY_EXPORT.symbols if s.name]
print("导出总数", len(names))
hits = [n for n in names if "uery" in n or "raph" in n or "DDI" in n or "ddi" in n]
for n in hits:
    print("  ", n)
