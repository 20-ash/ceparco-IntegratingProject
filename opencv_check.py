"""
opencv_check.py - check the scalar C outputs against OpenCV (README, Verification).

  3x3 2-dir         vs  cv2.Sobel(ksize=3)                      -> |Gx| + |Gy|
  5x5 2-dir         vs  cv2.Sobel(ksize=5)                      -> |Gx| + |Gy|
  5x5 4-dir direct  vs  cv2.Sobel(ksize=5) + cv2.filter2D(Gd, Gdt) -> |Gx|+|Gy|+|Gd|+|Gdt|

5x5 two-direction is divided by 8 and 5x5 four-direction by 16 (integer shift), then
all are clamped to 255, like the C code. Only INTERIOR pixels are compared (1 px border for
3x3, 2 px for 5x5): OpenCV pads the border, this project writes 0 there.

The grayscale conversion is done exactly like stb_image (the C program's loader):
    Y = (77 R + 150 G + 29 B) >> 8
so OpenCV sees the same 8-bit input as the C code. (cv2.IMREAD_GRAYSCALE uses
different weights and would give slightly different inputs.)

Usage (run sobel.exe first, it writes sobel3x3_<tag>.png, sobel5x5_<tag>.png, ...):
    python opencv_check.py <input.png> <folder with the C outputs> <tag>
    python opencv_check.py --all <folder with input_N.png> <folder with the C outputs>
Example, from the build folder after  sobel.exe ..\\results\\input_2.png 30 2 :
    python ..\\opencv_check.py ..\\results\\input_2.png . 2
"""
import glob
import os
import re
import sys

import cv2
import numpy as np

GD = np.array([[-6, -4, -1, -2, 0],
               [-4, -12, -8, 0, 2],
               [-1, -8, 0, 8, 1],
               [-2, 0, 8, 12, 4],
               [0, 2, 1, 4, 6]], dtype=np.float32)

GDT = np.array([[0, -2, -1, -4, -6],
                [2, 0, -8, -12, -4],
                [1, 8, 0, -8, -1],
                [4, 12, 8, 0, -2],
                [6, 4, 1, 2, 0]], dtype=np.float32)


def load_gray_like_stb(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"could not read {path}")
    if img.dtype != np.uint8:
        raise SystemExit(f"{path}: only 8-bit PNGs are supported")
    if img.ndim == 2:
        return img
    if img.shape[2] == 2:          # gray + alpha
        return img[:, :, 0]
    b = img[:, :, 0].astype(np.int32)  # OpenCV loads BGR(A)
    g = img[:, :, 1].astype(np.int32)
    r = img[:, :, 2].astype(np.int32)
    return ((77 * r + 150 * g + 29 * b) >> 8).astype(np.uint8)


def opencv_outputs(src):
    f = src.astype(np.float32)   # float32 holds every value exactly (all are small integers)
    gx3 = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy3 = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    gx5 = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=5)
    gy5 = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=5)
    # filter2D is correlation (no kernel flip), same as the C code
    gd = cv2.filter2D(f, cv2.CV_32F, GD)
    gdt = cv2.filter2D(f, cv2.CV_32F, GDT)

    def clamp(a, shift=0):
        return np.minimum(255, a.astype(np.int32) >> shift).astype(np.uint8)

    return {
        "sobel3x3": (clamp(np.abs(gx3) + np.abs(gy3)), 1),
        "sobel5x5": (clamp(np.abs(gx5) + np.abs(gy5), 3), 2),
        "sobel5x54dir": (clamp(np.abs(gx5) + np.abs(gy5) + np.abs(gd) + np.abs(gdt), 4), 2),
    }


def check(input_path, out_dir, tag):
    src = load_gray_like_stb(input_path)
    h, w = src.shape
    print(f"{input_path}: {w} x {h}")
    ok = True
    for prefix, (ref, b) in opencv_outputs(src).items():
        path = os.path.join(out_dir, f"{prefix}_{tag}.png")
        got = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if got is None:
            print(f"  {prefix:14s} MISSING {path} (run sobel.exe with tag {tag} first)")
            ok = False
            continue
        if got.shape != ref.shape:
            print(f"  {prefix:14s} size mismatch {got.shape} vs {ref.shape}")
            ok = False
            continue
        a = ref[b:h - b, b:w - b].astype(np.int32)
        c = got[b:h - b, b:w - b].astype(np.int32)
        diff = np.abs(a - c)
        bad = int(np.count_nonzero(diff))
        n = a.size
        if bad == 0:
            print(f"  {prefix:14s} matches OpenCV on all {n} interior pixels")
        else:
            ok = False
            y, x = np.argwhere(diff)[0]
            print(f"  {prefix:14s} MISMATCH: {bad} of {n} interior pixels differ (max {diff.max()}); "
                  f"first at (x={x + b}, y={y + b}): OpenCV {a[y, x]}, C {c[y, x]}")
    return ok


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--all":
        in_dir, out_dir = sys.argv[2], sys.argv[3]
        ok = True
        for p in sorted(glob.glob(os.path.join(in_dir, "input_*.png"))):
            tag = re.search(r"input_(\w+)\.png$", p).group(1)
            ok &= check(p, out_dir, tag)
    elif len(sys.argv) == 4:
        ok = check(sys.argv[1], sys.argv[2], sys.argv[3])
    else:
        print(__doc__)
        return 1
    print("\nOPENCV CHECK OK" if ok else "\nOPENCV CHECK FAILED")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
