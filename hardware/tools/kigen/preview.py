"""Quick copper preview (PNG) of a .kicad_pcb, for checking generated layouts.

usage: python preview.py board.kicad_pcb out.png [scale_px_per_mm] [layer ...]
"""

import sys

import pcbnew
from PIL import Image, ImageDraw, ImageFont

COLORS = {
    pcbnew.F_Cu: (200, 60, 50),
    pcbnew.B_Cu: (50, 90, 210),
    pcbnew.In1_Cu: (60, 170, 60),
    pcbnew.In2_Cu: (190, 150, 40),
}


def main():
    path, out = sys.argv[1], sys.argv[2]
    s = float(sys.argv[3]) if len(sys.argv) > 3 else 12
    b = pcbnew.LoadBoard(path)
    layers = [b.GetLayerID(n) for n in sys.argv[4:]] or [pcbnew.F_Cu, pcbnew.B_Cu]
    bb = b.GetBoardEdgesBoundingBox()
    x0, y0 = bb.GetX() / 1e6 - 2, bb.GetY() / 1e6 - 2
    W, H = int((bb.GetWidth() / 1e6 + 4) * s), int((bb.GetHeight() / 1e6 + 4) * s)
    img = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(img, "RGBA")

    def P(v):
        return ((v.x / 1e6 - x0) * s, (v.y / 1e6 - y0) * s)

    def poly(ps, fill):
        for i in range(ps.OutlineCount()):
            o = ps.Outline(i)
            pts = [P(o.CPoint(k)) for k in range(o.PointCount())]
            if len(pts) > 2:
                dr.polygon(pts, fill=fill)
            for h in range(ps.HoleCount(i)):
                hh = ps.Hole(i, h)
                hp = [P(hh.CPoint(k)) for k in range(hh.PointCount())]
                if len(hp) > 2:
                    dr.polygon(hp, fill=(255, 255, 255, 255))

    for lay in layers:
        c = COLORS.get(lay, (120, 120, 120))
        for z in b.Zones():
            if z.GetIsRuleArea():
                o = z.Outline().Outline(0)
                dr.polygon(
                    [P(o.CPoint(k)) for k in range(o.PointCount())],
                    outline=(255, 0, 255),
                )
                continue
            if z.IsOnLayer(lay):
                poly(z.GetFilledPolysList(lay), c + (70,))
        for t in b.GetTracks():
            if t.GetLayer() == lay and t.GetClass() == "PCB_TRACK":
                dr.line(
                    [P(t.GetStart()), P(t.GetEnd())],
                    fill=c + (230,),
                    width=max(1, int(t.GetWidth() / 1e6 * s)),
                )
                r = t.GetWidth() / 2e6 * s
                for e in (P(t.GetStart()), P(t.GetEnd())):
                    dr.ellipse(
                        [e[0] - r, e[1] - r, e[0] + r, e[1] + r], fill=c + (230,)
                    )
    for fp in b.GetFootprints():
        for pad in fp.Pads():
            for lay in layers:
                if pad.IsOnLayer(lay):
                    ps = pcbnew.SHAPE_POLY_SET()
                    pad.TransformShapeToPolygon(ps, lay, 0, 5000, pcbnew.ERROR_INSIDE)
                    poly(ps, (0, 0, 0, 150))
                    break
        c = P(fp.GetPosition())
        dr.text((c[0] + 3, c[1] - 12), fp.GetReference(), fill=(0, 0, 0))
    for t in b.GetTracks():
        if t.GetClass() == "PCB_VIA":
            c = P(t.GetPosition())
            r = t.GetWidth(pcbnew.F_Cu) / 2e6 * s
            dr.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(0, 0, 0))
    for d in b.GetDrawings():
        if d.GetLayer() == pcbnew.Edge_Cuts:
            if d.GetShape() == pcbnew.SHAPE_T_CIRCLE:
                c = P(d.GetCenter())
                r = d.GetRadius() / 1e6 * s
                dr.ellipse(
                    [c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=(0, 0, 0), width=2
                )
            else:
                dr.line([P(d.GetStart()), P(d.GetEnd())], fill=(0, 0, 0), width=2)
    img.save(out)


if __name__ == "__main__":
    main()
