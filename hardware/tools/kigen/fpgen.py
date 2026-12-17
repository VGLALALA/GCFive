"""Generate project-local footprints (.kicad_mod) as S-expressions."""

import os
import uuid

from .sexpr import Sym, dump

NS = uuid.UUID("1f0a2b3c-4d5e-6f70-8192-a3b4c5d6e7f8")


def _u(*k):
    return str(uuid.uuid5(NS, "/".join(map(str, k))))


def _stroke(w):
    return [Sym("stroke"), [Sym("width"), w], [Sym("type"), Sym("solid")]]


def _text(kind, val, x, y, layer, hide=False, size=1.0):
    t = [Sym("property"), kind, val, [Sym("at"), x, y, 0], [Sym("layer"), layer]]
    if hide:
        t.append([Sym("hide"), Sym("yes")])
    t.append([Sym("uuid"), _u(kind, val, x, y)])
    t.append(
        [
            Sym("effects"),
            [Sym("font"), [Sym("size"), size, size], [Sym("thickness"), 0.15]],
        ]
    )
    return t


class Footprint:
    def __init__(self, name, descr, tags="", attr="smd"):
        self.name = name
        self.items = []
        self.descr = descr
        self.tags = tags
        self.attr = attr
        self.k = 0

    def line(self, a, b, layer, w=0.12):
        self.k += 1
        self.items.append(
            [
                Sym("fp_line"),
                [Sym("start"), a[0], a[1]],
                [Sym("end"), b[0], b[1]],
                _stroke(w),
                [Sym("layer"), layer],
                [Sym("uuid"), _u(self.name, "l", self.k)],
            ]
        )

    def rect(self, a, b, layer, w=0.12, fill=False):
        self.k += 1
        self.items.append(
            [
                Sym("fp_rect"),
                [Sym("start"), a[0], a[1]],
                [Sym("end"), b[0], b[1]],
                _stroke(w),
                [Sym("fill"), Sym("yes" if fill else "no")],
                [Sym("layer"), layer],
                [Sym("uuid"), _u(self.name, "r", self.k)],
            ]
        )

    def circle(self, c, r, layer, w=0.12, fill=False):
        self.k += 1
        self.items.append(
            [
                Sym("fp_circle"),
                [Sym("center"), c[0], c[1]],
                [Sym("end"), c[0] + r, c[1]],
                _stroke(w),
                [Sym("fill"), Sym("yes" if fill else "no")],
                [Sym("layer"), layer],
                [Sym("uuid"), _u(self.name, "c", self.k)],
            ]
        )

    def text(self, s, x, y, layer, size=1.0):
        self.k += 1
        self.items.append(
            [
                Sym("fp_text"),
                Sym("user"),
                s,
                [Sym("at"), x, y, 0],
                [Sym("layer"), layer],
                [Sym("uuid"), _u(self.name, "t", self.k)],
                [
                    Sym("effects"),
                    [Sym("font"), [Sym("size"), size, size], [Sym("thickness"), 0.15]],
                ],
            ]
        )

    def smd(
        self,
        num,
        x,
        y,
        w,
        h,
        layers=("F.Cu", "F.Paste", "F.Mask"),
        shape="rect",
        paste_margin=None,
        rr=0.1,
    ):
        self.k += 1
        p = [
            Sym("pad"),
            num,
            Sym("smd"),
            Sym(shape),
            [Sym("at"), x, y],
            [Sym("size"), w, h],
            [Sym("layers")] + list(layers),
        ]
        if shape == "roundrect":
            p.append([Sym("roundrect_rratio"), rr])
        if paste_margin is not None:
            p.append([Sym("solder_paste_margin"), paste_margin])
        p.append([Sym("uuid"), _u(self.name, "p", self.k)])
        self.items.append(p)

    def tht(self, num, x, y, d, drill, shape="circle"):
        self.k += 1
        self.items.append(
            [
                Sym("pad"),
                num,
                Sym("thru_hole"),
                Sym(shape),
                [Sym("at"), x, y],
                [Sym("size"), d, d],
                [Sym("drill"), drill],
                [Sym("layers"), "*.Cu", "*.Mask"],
                [Sym("uuid"), _u(self.name, "p", self.k)],
            ]
        )

    def write(self, libdir, ref_y=-3.0, val_y=3.0, model=None):
        os.makedirs(libdir, exist_ok=True)
        e = [
            Sym("footprint"),
            self.name,
            [Sym("version"), 20241229],
            [Sym("generator"), "kigen"],
            [Sym("generator_version"), "10.0"],
            [Sym("layer"), "F.Cu"],
            [Sym("descr"), self.descr],
            [Sym("tags"), self.tags],
            _text("Reference", "REF**", 0, ref_y, "F.SilkS"),
            _text("Value", self.name, 0, val_y, "F.Fab"),
            _text("Datasheet", "", 0, 0, "F.Fab", hide=True),
            _text("Description", self.descr, 0, 0, "F.Fab", hide=True),
            [Sym("attr"), Sym(self.attr)],
        ]
        e += self.items
        e.append([Sym("embedded_fonts"), Sym("no")])
        if model:
            e.append(
                [
                    Sym("model"),
                    model,
                    [Sym("offset"), [Sym("xyz"), 0, 0, 0]],
                    [Sym("scale"), [Sym("xyz"), 1, 1, 1]],
                    [Sym("rotate"), [Sym("xyz"), 0, 0, 0]],
                ]
            )
        with open(
            os.path.join(libdir, self.name + ".kicad_mod"),
            "w",
            encoding="utf-8",
            newline="\n",
        ) as f:
            f.write(dump(e) + "\n")
