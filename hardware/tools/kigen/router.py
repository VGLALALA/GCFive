"""Grid maze router (A*), written for these two boards.

Model
-----
* The routing area is rasterised on a square grid (pitch `grid` mm) for each routing layer.
* `cu[L]` holds the owner (net id) of real copper per cell; -2 marks no-net copper/obstacles.
* For each track width class there is a "halo" map: a cell is usable as a track centre for
  net N only if no copper of another net lies within width/2 + clearance (+ a grid margin).
* A routing *job* connects a list of pads of one net, optionally joining copper of that net
  already on the board (pre-routed rings, earlier jobs). Tracks are emitted as straight
  segments between grid points (0/45/90 degree moves), vias where the path changes layer.
* A single global clearance is used (the largest the board needs), so every DRC clearance
  between different nets is satisfied by construction.
"""

import heapq
import math

import numpy as np
import pcbnew

MM = 1e6


def mm(v):
    return v / MM


def V(x, y):
    return pcbnew.VECTOR2I(int(round(x * MM)), int(round(y * MM)))


def _seg_dist(X, Y, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 == 0:
        return np.hypot(X - ax, Y - ay)
    t = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0, 1)
    return np.hypot(X - (ax + t * dx), Y - (ay + t * dy))


def _chain(ch):
    return [(mm(ch.CPoint(k).x), mm(ch.CPoint(k).y)) for k in range(ch.PointCount())]


class Router:
    def __init__(
        self,
        B,
        layers,
        grid,
        widths,
        clearance,
        edge_clear,
        via=None,
        layer_cost=None,
        via_cost=30.0,
        hole_clear=0.3,
    ):
        """widths: list of track widths that will be used. via: (diameter, drill) or None."""
        self.B = B
        self.layers = layers
        self.L = len(layers)
        self.g = grid
        self.cl = clearance
        self.edge_clear = edge_clear
        self.via = via
        self.via_cost = via_cost
        self.hole_clear = hole_clear
        self.layer_cost = layer_cost or [1.0] * self.L
        bb = B.board.GetBoardEdgesBoundingBox()
        self.x0, self.y0 = mm(bb.GetX()) - 1, mm(bb.GetY()) - 1
        self.nx = int((mm(bb.GetWidth()) + 2) / grid) + 1
        self.ny = int((mm(bb.GetHeight()) + 2) / grid) + 1
        self.xs = self.x0 + np.arange(self.nx) * grid
        self.ys = self.y0 + np.arange(self.ny) * grid
        self.netid, self.netnames = {}, []
        self.widths = sorted(set(widths))
        self.cu = np.full((self.L, self.ny, self.nx), -1, dtype=np.int32)
        self.trk = np.full((self.L, self.ny, self.nx), -1, dtype=np.int32)
        self.halo = {
            w: np.full((self.L, self.ny, self.nx), -1, dtype=np.int32)
            for w in self.widths
        }
        if via:
            self.halo["via"] = np.full((self.L, self.ny, self.nx), -1, dtype=np.int32)
        self.tracks, self.vias = [], []
        self._outline()
        self._pads()

    # ------------------------------------------------------------------ helpers
    def nid(self, name):
        if name not in self.netid:
            self.netid[name] = len(self.netnames)
            self.netnames.append(name)
        return self.netid[name]

    def r_of(self, key):
        if key == "via":
            return self.via[0] / 2 + self.cl + 0.75 * self.g
        return key / 2 + self.cl + 0.75 * self.g

    def cell(self, x, y):
        return int(round((y - self.y0) / self.g)), int(round((x - self.x0) / self.g))

    def xy(self, j, i):
        return round(self.x0 + i * self.g, 4), round(self.y0 + j * self.g, 4)

    def _win(self, xmin, ymin, xmax, ymax):
        i0 = max(0, int((xmin - self.x0) / self.g))
        i1 = min(self.nx, int((xmax - self.x0) / self.g) + 2)
        j0 = max(0, int((ymin - self.y0) / self.g))
        j1 = min(self.ny, int((ymax - self.y0) / self.g) + 2)
        return j0, j1, i0, i1

    def poly_mask(self, polys, inflate=0.0):
        out = []
        for poly in polys:
            P = np.array(poly)
            (xmin, ymin), (xmax, ymax) = P.min(0) - inflate, P.max(0) + inflate
            j0, j1, i0, i1 = self._win(xmin, ymin, xmax, ymax)
            if j0 >= j1 or i0 >= i1:
                continue
            X, Y = np.meshgrid(self.xs[i0:i1], self.ys[j0:j1])
            inside = np.zeros(X.shape, dtype=bool)
            dmin = np.full(X.shape, np.inf) if inflate > 0 else None
            n = len(P)
            for k in range(n):
                ax, ay = P[k]
                bx, by = P[(k + 1) % n]
                cond = (ay > Y) != (by > Y)
                with np.errstate(divide="ignore", invalid="ignore"):
                    xint = (bx - ax) * (Y - ay) / np.where(
                        by - ay == 0, 1e-30, by - ay
                    ) + ax
                inside ^= cond & (X < xint)
                if inflate > 0:
                    dmin = np.minimum(dmin, _seg_dist(X, Y, ax, ay, bx, by))
            m = (inside | (dmin <= inflate)) if inflate > 0 else inside
            out.append((j0, j1, i0, i1, m))
        return out

    def seg_mask(self, a, b, r):
        j0, j1, i0, i1 = self._win(
            min(a[0], b[0]) - r,
            min(a[1], b[1]) - r,
            max(a[0], b[0]) + r,
            max(a[1], b[1]) + r,
        )
        if j0 >= j1 or i0 >= i1:
            return []
        X, Y = np.meshgrid(self.xs[i0:i1], self.ys[j0:j1])
        return [(j0, j1, i0, i1, _seg_dist(X, Y, a[0], a[1], b[0], b[1]) <= r)]

    def _mark(self, arr, li, owner, regions):
        for j0, j1, i0, i1, m in regions:
            sub = arr[li, j0:j1, i0:i1]
            if owner < 0:
                sub[m] = -2
            else:
                cur = sub[m]
                sub[m] = np.where((cur == -1) | (cur == owner), owner, -2)

    # ----------------------------------------------------------- static obstacles
    def _outline(self):
        board = self.B.board
        polys = pcbnew.SHAPE_POLY_SET()
        board.GetBoardPolygonOutlines(polys, False)
        inside = np.zeros((self.ny, self.nx), dtype=bool)
        edges = []
        for k in range(polys.OutlineCount()):
            o = _chain(polys.Outline(k))
            edges.append(o)
            for j0, j1, i0, i1, m in self.poly_mask([o]):
                inside[j0:j1, i0:i1] |= m
            for h in range(polys.HoleCount(k)):
                hp = _chain(polys.Hole(k, h))
                edges.append(hp)
                for j0, j1, i0, i1, m in self.poly_mask([hp]):
                    inside[j0:j1, i0:i1] &= ~m
        for key in self.halo:
            w = self.via[0] if key == "via" else key
            r = self.edge_clear + w / 2 + 0.75 * self.g
            near = np.zeros((self.ny, self.nx), dtype=bool)
            for poly in edges:
                for k in range(len(poly)):
                    for j0, j1, i0, i1, m in self.seg_mask(
                        poly[k], poly[(k + 1) % len(poly)], r
                    ):
                        near[j0:j1, i0:i1] |= m
            for li in range(self.L):
                self.halo[key][li][~inside | near] = -2
        allz = list(board.Zones())
        for fp in board.GetFootprints():
            allz += list(fp.Zones())
        for z in allz:
            if not z.GetIsRuleArea():
                continue
            pts = _chain(z.Outline().Outline(0))
            for key in self.halo:
                if key == "via":
                    if not z.GetDoNotAllowVias():
                        continue
                    r = self.via[0] / 2 + 0.75 * self.g
                else:
                    if not z.GetDoNotAllowTracks():
                        continue
                    r = key / 2 + 0.75 * self.g
                regs = self.poly_mask([pts], inflate=r)
                for li, lay in enumerate(self.layers):
                    if z.IsOnLayer(lay):
                        self._mark(self.halo[key], li, -2, regs)

    def _pads(self):
        for fp in self.B.board.GetFootprints():
            for pad in fp.Pads():
                attr = pad.GetAttribute()
                c = pad.GetPosition()
                if attr in (pcbnew.PAD_ATTRIB_NPTH, pcbnew.PAD_ATTRIB_PTH):
                    hr = mm(max(pad.GetDrillSize().x, pad.GetDrillSize().y)) / 2
                    for key in self.halo:
                        w = self.via[0] if key == "via" else key
                        r = hr + self.hole_clear + w / 2 + 0.75 * self.g
                        regs = self.seg_mask((mm(c.x), mm(c.y)), (mm(c.x), mm(c.y)), r)
                        for li in range(self.L):
                            if attr == pcbnew.PAD_ATTRIB_NPTH or key == "via":
                                self._mark(self.halo[key], li, -2, regs)
                if attr == pcbnew.PAD_ATTRIB_NPTH:
                    continue
                owner = self.nid(pad.GetNetname()) if pad.GetNetCode() > 0 else -2
                for li, lay in enumerate(self.layers):
                    if not pad.IsOnLayer(lay):
                        continue
                    poly = pcbnew.SHAPE_POLY_SET()
                    pad.TransformShapeToPolygon(
                        poly, lay, 0, int(0.005 * MM), pcbnew.ERROR_OUTSIDE
                    )
                    chains = [
                        _chain(poly.Outline(i)) for i in range(poly.OutlineCount())
                    ]
                    self._mark(self.cu, li, owner, self.poly_mask(chains))
                    for key in self.halo:
                        self._mark(
                            self.halo[key],
                            li,
                            owner,
                            self.poly_mask(chains, inflate=self.r_of(key)),
                        )

    def block(self, pts, layers_idx=None, keys=None):
        regs = self.poly_mask([pts])
        for key in keys or list(self.halo):
            for li in layers_idx if layers_idx is not None else range(self.L):
                self._mark(self.halo[key], li, -2, regs)

    # --------------------------------------------------------------- copper add
    def add_track(self, net, li, pts, width, emit=True):
        owner = self.nid(net)
        for a, b in zip(pts[:-1], pts[1:]):
            self._mark(self.cu, li, owner, self.seg_mask(a, b, width / 2))
            self._mark(self.trk, li, owner, self.seg_mask(a, b, width / 2))
            for key in self.halo:
                self._mark(
                    self.halo[key],
                    li,
                    owner,
                    self.seg_mask(a, b, width / 2 + self.r_of(key)),
                )
        if emit:
            self.tracks.append((net, li, list(pts), width))

    def add_via(self, net, pt):
        owner = self.nid(net)
        d = self.via[0]
        for li in range(self.L):
            self._mark(self.cu, li, owner, self.seg_mask(pt, pt, d / 2))
            self._mark(self.trk, li, owner, self.seg_mask(pt, pt, d / 2))
            for key in self.halo:
                extra = 0.0
                self._mark(
                    self.halo[key],
                    li,
                    owner,
                    self.seg_mask(pt, pt, d / 2 + self.r_of(key) + extra),
                )
        # hole-to-hole: no other via (any net) closer than drill + 0.3 mm centre-to-centre margin
        r_h = self.via[1] + 0.3 + 0.75 * self.g
        for li in range(self.L):
            self._mark(self.halo["via"], li, -2, self.seg_mask(pt, pt, r_h))
        self.vias.append((net, pt))

    # ------------------------------------------------------------------ search
    def connect(
        self,
        net,
        pads,
        width,
        join_existing=True,
        layers_only=None,
        max_expand=4_000_000,
        via_ok=True,
    ):
        """Connect all `pads` (pcbnew PADs) of `net`. Returns list of unconnected pads (empty = ok)."""
        owner = self.nid(net)
        H = self.halo[width]
        lay_ok = [layers_only is None or li in layers_only for li in range(self.L)]
        allowed = [
            ((H[li] == -1) | (H[li] == owner)) & lay_ok[li] for li in range(self.L)
        ]
        vok = None
        if self.via and via_ok:
            HV = self.halo["via"]
            vok = np.ones((self.ny, self.nx), dtype=bool)
            for li in range(self.L):
                vok &= (HV[li] == -1) | (HV[li] == owner)
        groups = []
        for pad in pads:
            cells = set()
            for li, lay in enumerate(self.layers):
                if not pad.IsOnLayer(lay) or not lay_ok[li]:
                    continue
                poly = pcbnew.SHAPE_POLY_SET()
                pad.TransformShapeToPolygon(
                    poly, lay, 0, int(0.005 * MM), pcbnew.ERROR_INSIDE
                )
                chains = [_chain(poly.Outline(i)) for i in range(poly.OutlineCount())]
                for j0, j1, i0, i1, m in self.poly_mask(chains):
                    js, is_ = np.nonzero(m & allowed[li][j0:j1, i0:i1])
                    for j, i in zip(js, is_):
                        cells.add((li, int(j0 + j), int(i0 + i)))
                if not cells:
                    c = pad.GetPosition()
                    j, i = self.cell(mm(c.x), mm(c.y))
                    if 0 <= j < self.ny and 0 <= i < self.nx:
                        allowed[li][j, i] = True
                        cells.add((li, j, i))
            groups.append(cells)
        tree = set()
        if join_existing:
            for li in range(self.L):
                if not lay_ok[li]:
                    continue
                js, is_ = np.nonzero((self.trk[li] == owner) & allowed[li])
                tree |= {(li, int(j), int(i)) for j, i in zip(js, is_)}
        remaining = [
            k for k in range(len(groups)) if groups[k] and not (groups[k] & tree)
        ]
        if not tree:
            if not remaining:
                return []
            tree = set(groups[remaining[0]])
            remaining = remaining[1:]
        failed = []
        while remaining:
            tc = np.array([(j, i) for (_, j, i) in tree])
            if len(tc) > 3000:
                tc = tc[:: len(tc) // 3000 + 1]
            best = None
            for k in remaining:
                pc = np.array([(j, i) for (_, j, i) in groups[k]])
                d = np.min(np.abs(tc[:, None, :] - pc[None, :1, :]).sum(-1))
                if best is None or d < best[0]:
                    best = (d, k)
            k = best[1]
            remaining.remove(k)
            path = self._astar(tree, groups[k], allowed, vok, max_expand)
            if path is None:
                failed.append(pads[k])
                continue
            self._commit(net, path, width, allowed)
            tree |= set(path) | groups[k]
            # cells newly covered by own copper become tree members too
        return failed

    def _astar(self, sources, targets, allowed, vok, max_expand):
        ny, nx, L = self.ny, self.nx, self.L
        tgt = targets
        tj = np.array([j for (_, j, _) in targets], dtype=float)
        ti = np.array([i for (_, _, i) in targets], dtype=float)
        tjm, tim = float(tj.mean()), float(ti.mean())
        rad = float(np.max(np.hypot(tj - tjm, ti - tim)))
        lc = self.layer_cost
        minlc = min(lc)

        def h(j, i):
            d = math.hypot(j - tjm, i - tim) - rad
            return d * minlc if d > 0 else 0.0

        openh, gbest, parent = [], {}, {}
        cnt = 0
        for s in sources:
            li, j, i = s
            if not allowed[li][j, i]:
                continue
            gbest[s] = 0.0
            parent[s] = None
            openh.append((h(j, i), 0.0, cnt, s, -1))
            cnt += 1
        heapq.heapify(openh)
        dirs = (
            (0, 1, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (-1, 0, 1.0),
            (1, 1, 1.41421),
            (1, -1, 1.41421),
            (-1, 1, 1.41421),
            (-1, -1, 1.41421),
        )
        expanded = 0
        vc = self.via_cost
        while openh:
            f, gc, _, s, dprev = heapq.heappop(openh)
            if gc > gbest.get(s, 1e18) + 1e-9:
                continue
            if s in tgt:
                path = []
                while s is not None:
                    path.append(s)
                    s = parent[s]
                return path[::-1]
            expanded += 1
            if expanded > max_expand:
                return None
            li, j, i = s
            A = allowed[li]
            cl_ = lc[li]
            for di in range(8):
                dj, dii, cost = dirs[di]
                j2, i2 = j + dj, i + dii
                if j2 < 0 or i2 < 0 or j2 >= ny or i2 >= nx or not A[j2, i2]:
                    continue
                if dj and dii and not (A[j + dj, i] and A[j, i + dii]):
                    continue
                c2 = gc + cost * cl_ + (0.4 if (dprev != -1 and dprev != di) else 0.0)
                n = (li, j2, i2)
                if c2 < gbest.get(n, 1e18) - 1e-9:
                    gbest[n] = c2
                    parent[n] = s
                    heapq.heappush(openh, (c2 + h(j2, i2), c2, cnt, n, di))
                    cnt += 1
            if vok is not None and vok[j, i]:
                for l2 in range(L):
                    if l2 == li or not allowed[l2][j, i]:
                        continue
                    n = (l2, j, i)
                    c2 = gc + vc
                    if c2 < gbest.get(n, 1e18) - 1e-9:
                        gbest[n] = c2
                        parent[n] = s
                        heapq.heappush(openh, (c2 + h(j, i), c2, cnt, n, -1))
                        cnt += 1
        return None

    def _commit(self, net, path, w, allowed):
        runs, cur = [], [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            if a[0] != b[0]:
                runs.append(cur)
                self.add_via(net, self.xy(a[1], a[2]))
                cur = [b]
            else:
                cur.append(b)
        runs.append(cur)
        for run in runs:
            if len(run) < 2:
                continue
            li = run[0][0]
            pts = [run[0]]
            for k in range(1, len(run) - 1):
                p0, p1, p2 = pts[-1], run[k], run[k + 1]
                d1 = (p1[1] - p0[1], p1[2] - p0[2])
                d2 = (p2[1] - p1[1], p2[2] - p1[2])
                if d1[0] * d2[1] - d1[1] * d2[0] != 0:
                    pts.append(p1)
            pts.append(run[-1])
            self.add_track(net, li, [self.xy(p[1], p[2]) for p in pts], w)
        # refresh allowed maps of this job for own copper growth (halo of own net stays own)

    # -------------------------------------------------------------------- emit
    def emit(self):
        b = self.B.board
        for net, li, pts, w in self.tracks:
            for a, c in zip(pts[:-1], pts[1:]):
                if a == c:
                    continue
                t = pcbnew.PCB_TRACK(b)
                t.SetStart(V(*a))
                t.SetEnd(V(*c))
                t.SetWidth(int(round(w * MM)))
                t.SetLayer(self.layers[li])
                t.SetNet(self.B.net(net))
                b.Add(t)
        for net, pt in self.vias:
            v = pcbnew.PCB_VIA(b)
            v.SetPosition(V(*pt))
            v.SetViaType(pcbnew.VIATYPE_THROUGH)
            v.SetLayerPair(pcbnew.F_Cu, pcbnew.B_Cu)
            v.SetWidth(int(round(self.via[0] * MM)))
            v.SetDrill(int(round(self.via[1] * MM)))
            v.SetNet(self.B.net(net))
            b.Add(v)


def add_zone_copper(R, net, li, pts):
    """Register a (to be created) copper zone outline as copper of `net` for the router."""
    owner = R.nid(net)
    R._mark(R.cu, li, owner, R.poly_mask([pts]))
    R._mark(R.trk, li, owner, R.poly_mask([pts]))
    for key in R.halo:
        R._mark(R.halo[key], li, owner, R.poly_mask([pts], inflate=R.r_of(key)))


def fanout(R, net, pad, width, li=0, max_cells=4000, min_dist=0.0):
    """Connect an SMD pad to a plane by a short track on layer `li` and a via. Returns True on success."""
    from collections import deque

    owner = R.nid(net)
    A = (R.halo[width][li] == -1) | (R.halo[width][li] == owner)
    HV = R.halo["via"]
    vok = np.ones((R.ny, R.nx), dtype=bool)
    for l in range(R.L):
        vok &= (HV[l] == -1) | (HV[l] == owner)
    # no via inside pad copper
    vok &= R.cu[li] != owner
    lay = R.layers[li]
    poly = pcbnew.SHAPE_POLY_SET()
    pad.TransformShapeToPolygon(poly, lay, 0, int(0.005 * MM), pcbnew.ERROR_INSIDE)
    chains = [_chain(poly.Outline(i)) for i in range(poly.OutlineCount())]
    start = []
    for j0, j1, i0, i1, m in R.poly_mask(chains):
        js, is_ = np.nonzero(m & A[j0:j1, i0:i1])
        start += [(int(j0 + j), int(i0 + i)) for j, i in zip(js, is_)]
    if not start:
        c = pad.GetPosition()
        start = [R.cell(mm(c.x), mm(c.y))]
    prev = {s: None for s in start}
    dq = deque(start)
    n = 0
    while dq and n < max_cells:
        c = dq.popleft()
        n += 1
        j, i = c
        if vok[j, i] and prev[c] is not None:
            path = []
            while c is not None:
                path.append((li, c[0], c[1]))
                c = prev[c]
            path = path[::-1]
            R._commit(net, path, width, None)
            R.add_via(net, R.xy(path[-1][1], path[-1][2]))
            return True
        for dj, di in (
            (0, 1),
            (1, 0),
            (0, -1),
            (-1, 0),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ):
            n2 = (j + dj, i + di)
            if 0 <= n2[0] < R.ny and 0 <= n2[1] < R.nx and n2 not in prev and A[n2]:
                if dj and di and not (A[j + dj, i] and A[j, i + di]):
                    continue
                prev[n2] = c
                dq.append(n2)
    return False


def connect_xy(R, net, a, b, width, li=0, radius=0.35, max_expand=3_000_000):
    """Connect the copper of `net` near point a to the copper/pad of `net` near point b."""
    owner = R.nid(net)
    H = R.halo[width]
    allowed = [(H[l] == -1) | (H[l] == owner) for l in range(R.L)]

    def cells(pt):
        out = set()
        for j0, j1, i0, i1, m in R.seg_mask(pt, pt, radius):
            js, is_ = np.nonzero(m)
            for j, i in zip(js, is_):
                jj, ii = int(j0 + j), int(i0 + i)
                if R.cu[li, jj, ii] == owner:
                    allowed[li][jj, ii] = True
                    out.add((li, jj, ii))
        if not out:
            j, i = R.cell(*pt)
            allowed[li][j, i] = True
            out.add((li, j, i))
        return out

    src, dst = cells(a), cells(b)
    if src & dst:
        return True
    path = R._astar(src, dst, allowed, None, max_expand)
    if path is None:
        return False
    R._commit(net, path, width, None)
    return True
