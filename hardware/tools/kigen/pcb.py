"""PCB construction with the KiCad pcbnew Python API.

Builds a board from a kicad-cli netlist, places footprints at script-given positions,
routes with a simple grid A* maze router (rip-up/retry by net reordering), adds zones,
and saves. All geometry is in millimetres.
"""

import math
import os

import pcbnew

from .netlist import read_netlist
from .symlib import STOCK_FP_DIR

MM = 1e6


def V(x, y):
    return pcbnew.VECTOR2I(int(round(x * MM)), int(round(y * MM)))


def mm(v):
    return v / MM


class Board:
    def __init__(self, copper_layers=2):
        self.board = pcbnew.CreateEmptyBoard()
        self.board.SetCopperLayerCount(copper_layers)
        self.nlayers = copper_layers
        self.fps = {}
        self.nets = {}
        self.local_libs = {}
        self.comps = {}
        self.refs_on_fab = False

    # ------------------------------------------------------------- footprints
    def add_local_fp_lib(self, nick, path):
        self.local_libs[nick] = path

    def _fp_path(self, nick):
        if nick in self.local_libs:
            return self.local_libs[nick]
        return os.path.join(STOCK_FP_DIR, nick + ".pretty")

    def net(self, name):
        if name not in self.nets:
            n = pcbnew.NETINFO_ITEM(self.board, name)
            self.board.Add(n)
            self.nets[name] = n
        return self.nets[name]

    def load_netlist(self, path, placement):
        """placement: ref -> (x, y, rot_deg[, 'B'])"""
        self.comps = read_netlist(path)
        missing = [
            r for r in self.comps if r not in placement and not r.startswith("#")
        ]
        if missing:
            raise ValueError("no placement for: " + ", ".join(sorted(missing)))
        for ref, c in sorted(self.comps.items()):
            if not c["footprint"]:
                continue
            nick, name = c["footprint"].split(":", 1)
            fp = pcbnew.FootprintLoad(self._fp_path(nick), name)
            if fp is None:
                raise ValueError(f'footprint {c["footprint"]} not found')
            fp.SetFPID(pcbnew.LIB_ID(nick, name))
            fp.SetReference(ref)
            fp.SetValue(c["value"])
            path_str = c["sheet_tstamps"].rstrip("/") + "/" + c["tstamp"]
            fp.SetPath(pcbnew.KIID_PATH(path_str))
            fp.SetSheetname(c["sheet_names"])
            fp.SetSheetfile(os.path.basename(path).replace(".net", ".kicad_sch"))
            for k, v in c["fields"].items():
                if k in ("Footprint", "Reference", "Value"):
                    continue
                fld = fp.GetField(k)
                if fld:
                    fld.SetText(v)
                else:
                    fp.SetField(k, v)
                    fld = fp.GetField(k)
                if fld and k not in ("Datasheet", "Description"):
                    fld.SetVisible(False)
            if c.get("fab_refs", self.refs_on_fab):
                fp.Reference().SetLayer(pcbnew.F_Fab)
            p = placement[ref]
            self.board.Add(fp)
            fp.SetPosition(V(p[0], p[1]))
            fp.SetOrientationDegrees(p[2])
            if len(p) > 3 and p[3] == "B":
                fp.Flip(fp.GetPosition(), pcbnew.FLIP_DIRECTION_TOP_BOTTOM)
            for pad in fp.Pads():
                num = pad.GetNumber()
                if num in c["pins"]:
                    pad.SetNet(self.net(c["pins"][num]))
            self.fps[ref] = fp
        return self.comps

    def pad(self, ref, num):
        for p in self.fps[ref].Pads():
            if p.GetNumber() == str(num):
                return p
        raise KeyError(f"{ref}.{num}")

    def pad_xy(self, ref, num):
        p = self.pad(ref, num).GetPosition()
        return mm(p.x), mm(p.y)

    # --------------------------------------------------------------- drawing
    def edge_circle(self, cx, cy, r, width=0.1):
        s = pcbnew.PCB_SHAPE(self.board)
        s.SetShape(pcbnew.SHAPE_T_CIRCLE)
        s.SetCenter(V(cx, cy))
        s.SetEnd(V(cx + r, cy))
        s.SetLayer(pcbnew.Edge_Cuts)
        s.SetWidth(int(width * MM))
        self.board.Add(s)

    def edge_poly(self, pts, width=0.1, layer=None):
        layer = pcbnew.Edge_Cuts if layer is None else layer
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            s = pcbnew.PCB_SHAPE(self.board)
            s.SetShape(pcbnew.SHAPE_T_SEGMENT)
            s.SetStart(V(*a))
            s.SetEnd(V(*b))
            s.SetLayer(layer)
            s.SetWidth(int(width * MM))
            self.board.Add(s)

    def edge_arc(self, start, mid, end, width=0.1):
        s = pcbnew.PCB_SHAPE(self.board)
        s.SetShape(pcbnew.SHAPE_T_ARC)
        s.SetArcGeometry(V(*start), V(*mid), V(*end))
        s.SetLayer(pcbnew.Edge_Cuts)
        s.SetWidth(int(width * MM))
        self.board.Add(s)

    def rounded_rect_outline(self, x0, y0, x1, y1, r):
        segs = [
            ((x0 + r, y0), (x1 - r, y0)),
            ((x1, y0 + r), (x1, y1 - r)),
            ((x1 - r, y1), (x0 + r, y1)),
            ((x0, y1 - r), (x0, y0 + r)),
        ]
        for a, b in segs:
            s = pcbnew.PCB_SHAPE(self.board)
            s.SetShape(pcbnew.SHAPE_T_SEGMENT)
            s.SetStart(V(*a))
            s.SetEnd(V(*b))
            s.SetLayer(pcbnew.Edge_Cuts)
            s.SetWidth(int(0.1 * MM))
            self.board.Add(s)
        k = r * (1 - math.sqrt(0.5))
        for (sx, sy), (mx, my), (ex, ey) in [
            ((x1 - r, y0), (x1 - k, y0 + k), (x1, y0 + r)),
            ((x1, y1 - r), (x1 - k, y1 - k), (x1 - r, y1)),
            ((x0 + r, y1), (x0 + k, y1 - k), (x0, y1 - r)),
            ((x0, y0 + r), (x0 + k, y0 + k), (x0 + r, y0)),
        ]:
            self.edge_arc((sx, sy), (mx, my), (ex, ey))

    def text(
        self,
        s,
        x,
        y,
        layer=pcbnew.F_SilkS,
        size=1.0,
        thick=0.15,
        rot=0,
        mirror=False,
        bold=False,
    ):
        t = pcbnew.PCB_TEXT(self.board)
        t.SetText(s)
        t.SetPosition(V(x, y))
        t.SetLayer(layer)
        t.SetTextSize(V(size, size))
        t.SetTextThickness(int(thick * MM))
        t.SetTextAngleDegrees(rot)
        if bold:
            t.SetBold(True)
        if mirror:
            t.SetMirrored(True)
        self.board.Add(t)
        return t

    def silk_line(self, a, b, layer=pcbnew.F_SilkS, width=0.15):
        s = pcbnew.PCB_SHAPE(self.board)
        s.SetShape(pcbnew.SHAPE_T_SEGMENT)
        s.SetStart(V(*a))
        s.SetEnd(V(*b))
        s.SetLayer(layer)
        s.SetWidth(int(width * MM))
        self.board.Add(s)

    def silk_circle(self, c, r, layer=pcbnew.F_SilkS, width=0.15, filled=False):
        s = pcbnew.PCB_SHAPE(self.board)
        s.SetShape(pcbnew.SHAPE_T_CIRCLE)
        s.SetCenter(V(*c))
        s.SetEnd(V(c[0] + r, c[1]))
        s.SetLayer(layer)
        s.SetWidth(int(width * MM))
        if filled:
            s.SetFilled(True)
        self.board.Add(s)

    # ------------------------------------------------------------------ zones
    def zone(
        self,
        net,
        layer,
        pts,
        priority=0,
        clearance=None,
        min_width=0.25,
        connect="full",
        thermal_gap=0.5,
        spoke=0.5,
        name=None,
    ):
        z = pcbnew.ZONE(self.board)
        z.SetLayer(layer)
        if net:
            z.SetNet(self.net(net))
        ol = z.Outline()
        ol.NewOutline()
        for x, y in pts:
            ol.Append(int(round(x * MM)), int(round(y * MM)))
        z.SetAssignedPriority(priority)
        if clearance is not None:
            z.SetLocalClearance(int(clearance * MM))
        z.SetMinThickness(int(min_width * MM))
        z.SetPadConnection(
            pcbnew.ZONE_CONNECTION_FULL
            if connect == "full"
            else pcbnew.ZONE_CONNECTION_THERMAL
        )
        z.SetThermalReliefGap(int(thermal_gap * MM))
        z.SetThermalReliefSpokeWidth(int(spoke * MM))
        z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
        if name:
            z.SetZoneName(name)
        self.board.Add(z)
        return z

    def keepout(
        self,
        pts,
        layers,
        tracks=True,
        vias=True,
        pads=False,
        copper=True,
        footprints=False,
        name=None,
    ):
        z = pcbnew.ZONE(self.board)
        z.SetIsRuleArea(True)
        ls = pcbnew.LSET()
        for l in layers:
            ls.AddLayer(l)
        z.SetLayerSet(ls)
        ol = z.Outline()
        ol.NewOutline()
        for x, y in pts:
            ol.Append(int(round(x * MM)), int(round(y * MM)))
        z.SetDoNotAllowTracks(tracks)
        z.SetDoNotAllowVias(vias)
        z.SetDoNotAllowPads(pads)
        z.SetDoNotAllowZoneFills(copper)
        z.SetDoNotAllowFootprints(footprints)
        if name:
            z.SetZoneName(name)
        self.board.Add(z)
        return z

    def fill_zones(self):
        f = pcbnew.ZONE_FILLER(self.board)
        f.Fill(self.board.Zones())

    def save(self, path):
        self.board.Save(path)


def circle_pts(cx, cy, r, n=72, a0=0.0):
    return [
        (
            cx + r * math.cos(a0 + 2 * math.pi * i / n),
            cy + r * math.sin(a0 + 2 * math.pi * i / n),
        )
        for i in range(n)
    ]


def legalize(boxes, fixed, bounds, margin=0.25, iters=400):
    """Push apart overlapping axis-aligned boxes. boxes: ref -> [cx, cy, hw, hh]; fixed: set of refs.
    bounds: (x0, y0, x1, y1) that box edges must stay inside. Returns list of remaining overlaps.
    """
    refs = list(boxes)
    for it in range(iters):
        moved = False
        for a_i in range(len(refs)):
            a = refs[a_i]
            A = boxes[a]
            for b in refs[a_i + 1 :]:
                Bx = boxes[b]
                ox = (A[2] + Bx[2] + margin) - abs(A[0] - Bx[0])
                oy = (A[3] + Bx[3] + margin) - abs(A[1] - Bx[1])
                if ox <= 0 or oy <= 0:
                    continue
                fa, fb = a in fixed, b in fixed
                if fa and fb:
                    continue
                wa, wb = (0.0, 1.0) if fa else ((1.0, 0.0) if fb else (0.5, 0.5))
                if ox < oy:
                    s = 1 if A[0] >= Bx[0] else -1
                    A[0] += s * ox * wa + s * 0.01
                    Bx[0] -= s * ox * wb + s * 0.01
                else:
                    s = 1 if A[1] >= Bx[1] else -1
                    A[1] += s * oy * wa + s * 0.01
                    Bx[1] -= s * oy * wb + s * 0.01
                moved = True
        for r in refs:
            if r in fixed:
                continue
            Bx = boxes[r]
            Bx[0] = min(max(Bx[0], bounds[0] + Bx[2]), bounds[2] - Bx[2])
            Bx[1] = min(max(Bx[1], bounds[1] + Bx[3]), bounds[3] - Bx[3])
        if not moved:
            break
    left = []
    for i, a in enumerate(refs):
        for b in refs[i + 1 :]:
            A, Bx = boxes[a], boxes[b]
            if (A[2] + Bx[2] + margin) - abs(A[0] - Bx[0]) > 1e-3 and (
                A[3] + Bx[3] + margin
            ) - abs(A[1] - Bx[1]) > 1e-3:
                left.append((a, b))
    return left
