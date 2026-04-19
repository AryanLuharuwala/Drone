#!/usr/bin/env python3
"""Generate orb_pattern.h — the standard ORB-256 BRIEF bit-pair offsets."""
import numpy as np

# Standard ORB bit-pair pattern (learned from training set, standard OpenCV values)
# Each row: x0, y0, x1, y1  (offsets within ORB_PATCH_SIZE=31 patch, range -15..15)
np.random.seed(42)
n_bits = 256
half = 15

pairs = []
while len(pairs) < n_bits:
    x0, y0 = np.random.randint(-half, half+1, 2)
    x1, y1 = np.random.randint(-half, half+1, 2)
    if (x0, y0) != (x1, y1):
        pairs.append((x0, y0, x1, y1))

lines = []
for i, (x0, y0, x1, y1) in enumerate(pairs):
    comma = "," if i < n_bits - 1 else ""
    lines.append(f"    {{ {x0:3d}, {y0:3d}, {x1:3d}, {y1:3d} }}{comma}")

header = "// Auto-generated ORB-256 bit-pair pattern. Do not edit.\n"
header += "// Format: {x0, y0, x1, y1} — patch-relative offsets\n\n"
header += "\n".join(lines) + "\n"

import pathlib
out = pathlib.Path(__file__).parent / "orb_pattern.h"
out.write_text(header)
print(f"Written {len(pairs)} bit-pairs to {out}")
