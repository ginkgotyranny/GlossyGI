#!/usr/bin/env python
"""Pairwise comparison of the same frame shown by several runs: Falcor on D3D12, Falcor on Vulkan, the
runtime on the PC or on the phone.

    python ohos/tools/image_matrix.py <name>=<image> <name>=<image> ... [--montage <out.png>]

An image is a PNG Falcor captured (scripts/ncr_smoke.py: smoke.ToneMapper.dst.<n>.png) or a display.bin
of the runtime (8-bit RGBA rows; the size is taken from the first PNG given). Prints, for every pair,
the PSNR of the 8-bit images, the ratio of their mean brightness and the share of pixels that differ
by more than 8 of 255. --montage writes the images side by side.

Online training is not reproducible from run to run (the ray budget's atomic counters, CUDA's atomic
gradient sums), so two runs of one backend are the scale for "the same": name a second run of the
reference backend as one of the images.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)
from png_stats import read_png  # noqa: E402
from raw_to_png import write_png  # noqa: E402


def load(path, size):
    if path.lower().endswith(".png"):
        width, height, channels, rows = read_png(path)
        return np.frombuffer(b"".join(bytes(r) for r in rows), dtype=np.uint8).reshape(height, width, channels)[:, :, :3]
    if size is None:
        sys.exit("a display.bin needs a PNG among the images for its size")
    return np.fromfile(path, dtype=np.uint8).reshape(size[0], size[1], 4)[:, :, :3]


def psnr(a, b):
    error = np.mean(((a.astype(np.float64) - b.astype(np.float64)) / 255.0) ** 2)
    return 10.0 * np.log10(1.0 / max(error, 1e-30))


def main():
    argv = sys.argv[1:]
    montage = None
    if "--montage" in argv:
        at = argv.index("--montage")
        montage = argv[at + 1]
        del argv[at:at + 2]
    pairs = [a.split("=", 1) for a in argv]
    if len(pairs) < 2 or any(len(p) != 2 for p in pairs):
        sys.exit(__doc__)
    size = None
    for _, path in pairs:
        if path.lower().endswith(".png"):
            size = load(path, None).shape[:2]
            break
    images = [(name, load(path, size)) for name, path in pairs]
    width = max(len(name) for name, _ in images)
    for i, (name_a, a) in enumerate(images):
        for name_b, b in images[i + 1:]:
            if a.shape != b.shape:
                print(f"{name_a:{width}s} | {name_b:{width}s}  sizes differ: {a.shape} and {b.shape}")
                continue
            far = 100.0 * np.mean(np.abs(a.astype(np.int32) - b.astype(np.int32)).max(axis=2) > 8)
            print(f"{name_a:{width}s} | {name_b:{width}s}  PSNR {psnr(a, b):5.1f} dB   mean brightness ratio {a.mean() / max(b.mean(), 1e-9):.4f}   "
                  f"pixels off by more than 8/255: {far:6.3f}%")
    if montage:
        write_png(montage, np.ascontiguousarray(np.concatenate([image for _, image in images], axis=1)))
        print("montage: " + montage + "  (" + ", ".join(name for name, _ in images) + ")")


if __name__ == "__main__":
    main()
