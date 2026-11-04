"""Read the distinct soft flip probability levels in the 2-bit panel of Fig. 17 of arXiv 2411.16228.

The panel is a raster scatter colored with viridis on [0, 0.5]. Each opaque pixel is mapped to the
nearest viridis color and converted to p = 0.5 * position. Distinct clusters of p are the levels.
Usage: python fig17_levels.py <img-002.png> <img-003.png smask> <img-000.png> <img-001.png smask>
"""
import sys

import numpy as np
from matplotlib import colormaps
from PIL import Image


def levels(rgb_path, mask_path):
    rgb = np.asarray(Image.open(rgb_path).convert("RGB"), float) / 255
    mask = np.asarray(Image.open(mask_path).convert("L"), float) / 255
    px = rgb[mask > 0.98]
    lut = colormaps["viridis"](np.linspace(0, 1, 1001))[:, :3]
    d2 = ((px[:, None, :] - lut[None, :, :]) ** 2).sum(-1) if len(px) < 200000 else None
    if d2 is None:
        idx = np.empty(len(px), int)
        for a in range(0, len(px), 100000):
            idx[a:a + 100000] = ((px[a:a + 100000, None, :] - lut[None]) ** 2).sum(-1).argmin(1)
        err = None
    else:
        idx = d2.argmin(1)
    p = 0.5 * idx / 1000
    return px, p


def report(name, rgb_path, mask_path):
    px, p = levels(rgb_path, mask_path)
    hist, edges = np.histogram(p, bins=np.linspace(0, 0.5, 501))
    peaks = [(round(edges[i] + 0.0005, 4), int(hist[i])) for i in np.argsort(-hist)[:12] if hist[i] > 0]
    print(f"{name}: opaque pixels {len(px)}, distinct p (rounded 0.005) "
          f"{len(np.unique(np.round(p / 0.005)))}")
    print("  top histogram bins (p, count):", sorted(peaks))


if __name__ == "__main__":
    report("2-bit panel", sys.argv[1], sys.argv[2])
    report("64-bit panel", sys.argv[3], sys.argv[4])
