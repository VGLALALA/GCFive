"""Writes the OBJ meshes the range uses: turf patches, rough tuft, golf ball, flag.

Run with any Python 3; output goes to the folder given as the first argument.
Units are cm. OBJ axes as Unreal imports them are handled in build_assets.py.
"""

import math
import random
import sys
from pathlib import Path

OUT = Path(sys.argv[-1])
OUT.mkdir(parents=True, exist_ok=True)


def write(name, verts, uvs, faces, normals=None):
    with open(OUT / f"{name}.obj", "w") as f:
        f.write(f"o {name}\n")
        for v in verts:
            f.write("v %.5f %.5f %.5f\n" % v)
        for t in uvs:
            f.write("vt %.5f %.5f\n" % t)
        if normals:
            for n in normals:
                f.write("vn %.5f %.5f %.5f\n" % n)
        for a, b, c in faces:
            if normals:
                f.write(f"f {a+1}/{a+1}/{a+1} {b+1}/{b+1}/{b+1} {c+1}/{c+1}/{c+1}\n")
            else:
                f.write(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}\n")
    print(name, len(verts), "vertices", len(faces), "triangles")


def blades(name, count, size, height, width, lean, seed, round_patch=False):
    """Curved blades on a size x size patch. UV: across and along the blade, for the scanned strip."""
    rng = random.Random(seed)
    V, T, N, F = [], [], [], []
    for _ in range(count):
        if round_patch:
            a, r = rng.uniform(0, math.tau), size / 2 * rng.random() ** 0.7
            x, y = r * math.cos(a), r * math.sin(a)
        else:
            # Thins out linearly over one cell, so neighbouring patches add up to an even lawn.
            x, y = rng.triangular(-size, size), rng.triangular(-size, size)
        face = rng.uniform(0, math.tau)
        side = (math.cos(face), math.sin(face))
        ahead = (-side[1], side[0])
        h = height * rng.uniform(0.55, 1.15)
        w = width * rng.uniform(0.7, 1.2)
        bend = lean * rng.uniform(0.2, 1.3) * h
        base = len(V)
        for k, (s, taper) in enumerate(
            [(0.0, 1.0), (0.45, 0.85), (0.8, 0.5), (1.0, 0.0)]
        ):
            off = bend * s * s
            cx, cy, z = (
                x + ahead[0] * off,
                y + ahead[1] * off,
                h * s * (1 - 0.12 * lean * s),
            )
            # Normals lean strongly upwards so that a lawn is lit as a surface, not as cards.
            n = (ahead[0] * -0.35, ahead[1] * -0.35, 0.93)
            sides = (-1, 1) if taper > 0 else (0,)
            for q in sides:
                V.append(
                    (
                        cx + side[0] * w / 2 * taper * q,
                        cy + side[1] * w / 2 * taper * q,
                        z,
                    )
                )
                T.append((0.5 + 0.4 * q, 0.02 + 0.96 * s))
                N.append(n)
        b = base
        F += [
            (b, b + 1, b + 3),
            (b, b + 3, b + 2),
            (b + 2, b + 3, b + 5),
            (b + 2, b + 5, b + 4),
            (b + 4, b + 5, b + 6),
        ]
    write(name, V, T, F, N)


def golf_ball(radius=2.1335, dimples=336):
    """Sphere with dimples on a Fibonacci pattern."""
    phi = (1 + 5**0.5) / 2
    verts = []
    for s1 in (-1, 1):
        for s2 in (-phi, phi):
            verts += [(0, s1, s2), (s1, s2, 0), (s2, 0, s1)]
    verts = [tuple(c / math.sqrt(sum(k * k for k in v)) for c in v) for v in verts]
    faces = []
    for a in range(12):
        for b in range(a + 1, 12):
            for c in range(b + 1, 12):
                e = [math.dist(verts[i], verts[j]) for i, j in ((a, b), (b, c), (a, c))]
                if max(e) < 1.06:
                    va, vb, vc = verts[a], verts[b], verts[c]
                    cr = (
                        (vb[1] - va[1]) * (vc[2] - va[2])
                        - (vb[2] - va[2]) * (vc[1] - va[1]),
                        (vb[2] - va[2]) * (vc[0] - va[0])
                        - (vb[0] - va[0]) * (vc[2] - va[2]),
                        (vb[0] - va[0]) * (vc[1] - va[1])
                        - (vb[1] - va[1]) * (vc[0] - va[0]),
                    )
                    faces.append(
                        (a, b, c)
                        if sum(p * q for p, q in zip(cr, va)) > 0
                        else (a, c, b)
                    )
    for _ in range(6):
        mid, out = {}, []

        def m(i, j):
            k = (min(i, j), max(i, j))
            if k not in mid:
                p = [(x + y) / 2 for x, y in zip(verts[i], verts[j])]
                l = math.sqrt(sum(x * x for x in p))
                verts.append(tuple(x / l for x in p))
                mid[k] = len(verts) - 1
            return mid[k]

        for a, b, c in faces:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = out
    g = math.pi * (3 - 5**0.5)
    centres = []
    for i in range(dimples):
        z = 1 - 2 * (i + 0.5) / dimples
        r = math.sqrt(1 - z * z)
        centres.append((r * math.cos(g * i), r * math.sin(g * i), z))
    cell = {}
    for c in centres:
        cell.setdefault(tuple(int(math.floor(x * 5)) for x in c), []).append(c)
    size, depth = (
        0.085,
        0.0085,
    )  # angular radius, depth as a fraction of the ball radius
    V, N, T = [], [], []
    for v in verts:
        key = tuple(int(math.floor(x * 5)) for x in v)
        best, who = -1.0, None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for c in cell.get((key[0] + dx, key[1] + dy, key[2] + dz), ()):
                        d = v[0] * c[0] + v[1] * c[1] + v[2] * c[2]
                        if d > best:
                            best, who = d, c
        ang = math.acos(max(-1, min(1, best)))
        n, r = v, 1.0
        if ang < size:
            q = ang / size
            r = 1 - depth * (1 - q * q) ** 1.0
            slope = 2 * depth * q / size  # dr/d(angle)
            t = [c - best * x for c, x in zip(who, v)]
            l = math.sqrt(sum(x * x for x in t)) or 1
            n = [x + slope * k / l for x, k in zip(v, t)]
            l = math.sqrt(sum(x * x for x in n))
            n = tuple(x / l for x in n)
        V.append(tuple(x * r * radius for x in v))
        N.append(n)
        T.append((math.atan2(v[1], v[0]) / math.tau + 0.5, v[2] * 0.5 + 0.5))
    write("golf_ball", V, T, faces, N)


def flag():
    """A 50 x 35 cm cloth with a few waves, pole at x = 0."""
    V, T, F, n, m = [], [], [], 24, 10
    for j in range(m + 1):
        for i in range(n + 1):
            u, v = i / n, j / m
            V.append(
                (
                    u * 50 * 0.94,
                    math.sin(u * 8 + v * 1.2) * 4.5 * u,
                    (v - 1) * 35 - u * u * 5,
                )
            )
            T.append((u, v))
    for j in range(m):
        for i in range(n):
            a = j * (n + 1) + i
            F += [(a, a + 1, a + n + 2), (a, a + n + 2, a + n + 1)]
    write("flag", V, T, F)


if __name__ == "__main__":
    # The same lawn in three patch sizes; the small ones follow edges.
    for size in (100, 50, 25):
        share = (size / 100) ** 2
        blades(f"turf_{size}", round(24000 * share), size, 2.4, 0.2, 0.7, 1)
        blades(f"rough_{size}", round(9000 * share), size, 7.0, 0.27, 0.8, 2)
    blades("wild_tuft", 260, 70, 34.0, 0.65, 0.75, 3, round_patch=True)
    golf_ball()
    flag()
