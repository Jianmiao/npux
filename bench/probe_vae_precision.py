"""对比同一 latent 在 bf16 VAE 与 fp16 VAE 下解码出的图像差异。

用途：验证"fp16 VAE 在高分辨率会出色块"这一说法。
两张图由 ComfyUI 以同 seed、同 UNet 精度（bf16）、仅 VAE 精度不同生成，
因此逐像素差异可以认为全部来自 VAE 解码。

输出：
  - 逐通道最大/平均绝对差
  - 纯黑/纯白/饱和像素块的数量与最大连通面积（色块特征）
  - 8x8 网格内的方差异常（块状伪影往往表现为局部死平或死亮）
"""
import sys
import numpy as np
from PIL import Image


def load(path):
    im = Image.open(path).convert("RGB")
    return np.asarray(im).astype(np.int16), im.size


def block_stats(arr, grid=8):
    """把图切成 grid x grid 块，统计每块的均值与标准差。"""
    h, w, _ = arr.shape
    bh, bw = h // grid, w // grid
    stats = []
    for gy in range(grid):
        for gx in range(grid):
            blk = arr[gy * bh:(gy + 1) * bh, gx * bw:(gx + 1) * bw]
            stats.append((gy, gx, float(blk.mean()), float(blk.std())))
    return stats


def saturated_clusters(arr, thresh=2):
    """找接近 0 或 255 的像素，返回占全图比例。"""
    dark = np.all(arr <= thresh, axis=2)
    bright = np.all(arr >= 255 - thresh, axis=2)
    return dark.mean(), bright.mean()


def main(a_path, b_path):
    a, size_a = load(a_path)
    b, size_b = load(b_path)
    if a.shape != b.shape:
        print(f"尺寸不一致: {size_a} vs {size_b}")
        return 1

    d = np.abs(a - b)
    print(f"尺寸        : {size_a}")
    print(f"最大绝对差  : {d.max()}")
    print(f"平均绝对差  : {d.mean():.4f}")
    print(f"差值>8 的像素占比 : {(d.max(axis=2) > 8).mean() * 100:.4f}%")
    print(f"差值>32 的像素占比: {(d.max(axis=2) > 32).mean() * 100:.4f}%")

    for name, arr in (("bf16", a), ("fp16", b)):
        dark, bright = saturated_clusters(arr)
        print(f"{name}: 纯黑像素 {dark * 100:.4f}%  纯白像素 {bright * 100:.4f}%")

    # 块状结构检测：统计 8x8 网格里标准差极低的块（死平区域）
    for name, arr in (("bf16", a), ("fp16", b)):
        stats = block_stats(arr)
        flat = [s for s in stats if s[3] < 1.0]
        print(f"{name}: 平坦块(std<1.0) {len(flat)} / {len(stats)}")
        if flat:
            print("        位置:", [(s[0], s[1]) for s in flat][:8])

    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("用法: python probe_vae_precision.py <bf16.png> <fp16.png>")
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2]))