"""Builds turf patches from the Poly Haven scans grass_bermuda_01 and grass_medium_01 (CC0).

python make_scan_turf.py <scan folder> <folder of the scan meshes exported from Unreal as OBJ> <output folder>
Writes near_turf.obj, near_rough.obj, blade.png (one scanned blade without its background) and
scan.json with the mean linear colours that build_assets.py divides by. Needs Pillow.
"""

import json
import math
import random
import sys
from pathlib import Path

from make_meshes import write
from PIL import Image

SCANS, MESHES, OUT = (Path(a) for a in sys.argv[1:4])


def clump(path):
    """Unreal's OBJ exporter writes x, z, y. Returns the clump standing on the origin."""
    v, t, f = [], [], []
    for line in open(path):
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append((float(p[1]), float(p[3]), float(p[2])))
        elif p[0] == "vt":
            t.append((float(p[1]), float(p[2])))
        elif p[0] == "f":
            f.append([tuple(int(i) - 1 for i in c.split("/")[:2]) for c in p[1:4]])
    low = [q for q in v if q[2] < min(q[2] for q in v) + 1.0]
    cx, cy = (sum(q[i] for q in low) / len(low) for i in (0, 1))
    pts, index, faces = [], {}, []
    for tri in f:
        out = []
        for a, b in tri:
            if (a, b) not in index:
                index[a, b] = len(pts)
                pts.append((v[a][0] - cx, v[a][1] - cy, v[a][2], *t[b]))
            out.append(index[a, b])
        faces.append(out)
    return pts, faces, max(p[2] for p in pts)


def patch(name, groups, seed, size=100):
    """groups: (clump names, count, lowest top, highest top), heights in cm."""
    rng = random.Random(seed)
    V, T, N, F = [], [], [], []
    for names, count, low, high in groups:
        kinds = [clump(MESHES / f"{n}.obj") for n in names]
        for _ in range(count):
            pts, faces, top = rng.choice(kinds)
            k = rng.uniform(low, high) / top
            a = rng.uniform(0, math.tau)
            c, s = math.cos(a) * k, math.sin(a) * k
            x, y = rng.triangular(-size, size), rng.triangular(-size, size)
            base = len(V)
            for px, py, pz, u, w in pts:
                dx, dy = px * c - py * s, px * s + py * c
                V.append((x + dx, y + dy, pz * k))
                T.append((u, w))
                l = math.hypot(dx, dy) or 1
                N.append((0.3 * dx / l, 0.3 * dy / l, 0.95))
            F += [tuple(base + i for i in tri) for tri in faces]
    write(name, V, T, F, N)


def linear(c):
    c /= 255
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def mean(img, keep):
    px = [p for p in img.getdata() if keep(p)]
    return [sum(linear(p[i]) for p in px) / len(px) for i in range(3)]


B, M = "grass_bermuda_01_", "grass_medium_01_"
patch(
    "near_turf",
    [
        ([B + f"medium_{k}" for k in "abcdef"], 2600, 1.6, 2.9),
        ([B + f"small_{k}" for k in "abcdef"], 2600, 1.1, 2.4),
        ([B + "flattened_a"], 500, 0.9, 1.6),
        ([B + "dead_a", B + "dead_b"], 160, 0.6, 1.2),
    ],
    21,
)
patch(
    "near_rough",
    [
        (
            [
                M + f"{k}_LOD0"
                for k in ("small_a", "small_b", "mid_a", "mid_b", "mid_c")
            ],
            190,
            5.0,
            8.0,
        ),
        ([M + f"tiny_{k}_LOD0" for k in "abcdef"], 420, 3.5, 7.0),
    ],
    22,
)

# The blade strip, taken from the mesh's own UVs and cut inside its edges.
pts, _, _ = clump(MESHES / (B + "single_a.obj"))
diff = Image.open(
    SCANS / "grass_bermuda_01/textures/grass_bermuda_01_diff_4k.jpg"
).convert("RGB")
w, h = diff.size
us, vs = [p[3] for p in pts], [1 - p[4] for p in pts]
x0, x1, y0, y1 = min(us) * w, max(us) * w, min(vs) * h, max(vs) * h
inset, trim = (x1 - x0) * 0.33, (y1 - y0) * 0.05
blade = diff.crop(
    (round(x0 + inset), round(y0 + trim), round(x1 - inset), round(y1 - trim))
).resize((32, 1024), Image.LANCZOS)
blade.save(OUT / "blade.png")
meadow = (
    Image.open(SCANS / "grass_medium_01/textures/grass_medium_01_diff_4k.jpg")
    .convert("RGB")
    .resize((1024, 1024))
)
solid = lambda p: max(p) > 40
scan = {
    "blade": mean(blade, lambda p: True),
    "bermuda": mean(diff.resize((1024, 1024)), solid),
    "meadow": mean(meadow, solid),
    "sand": mean(
        Image.open(SCANS / "dense_sand/Diffuse.jpg").convert("RGB").resize((512, 512)),
        lambda p: True,
    ),
}
json.dump(scan, open(OUT / "scan.json", "w"), indent=1)
print(blade.size, scan)
