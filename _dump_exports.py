import pefile, sys, os
targets = {
 "UMD": r"C:\Windows\System32\DriverStore\FileRepository\npu.inf_amd64_b3a09e583a479e60\npu_level_zero_umd.dll",
 "BLOB": r"C:\Windows\System32\DriverStore\FileRepository\npu.inf_amd64_b3a09e583a479e60\npu_blob_parser.dll",
 "COMPILER_LOADER": r"C:\Windows\System32\DriverStore\FileRepository\npu.inf_amd64_b3a09e583a479e60\openvino_intel_npu_compiler_loader.dll",
}
for k,p in targets.items():
    pe = pefile.PE(p, fast_load=True)
    pe.parse_data_directories(directories=[pefile.DIRECTORY_ENTRY['IMAGE_DIRECTORY_ENTRY_EXPORT']])
    exps = []
    if hasattr(pe,'DIRECTORY_ENTRY_EXPORT'):
        for e in pe.DIRECTORY_ENTRY_EXPORT.symbols:
            if e.name:
                exps.append(e.name.decode(errors='replace'))
    print(f"\n===== {k} ({len(exps)} exports) =====")
    # categorize
    graph = [x for x in exps if 'Graph' in x or 'graph' in x]
    print("  graph-related:", len(graph))
    for x in graph[:60]: print("   ", x)
    other = [x for x in exps if not ('Graph' in x or 'graph' in x)]
    print("  other sample:", ", ".join(other[:40]))
    pe.close()
