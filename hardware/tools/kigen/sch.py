"""Schematic generator.

Every part is placed on a grid, grouped by functional block. Each connected pin gets a
short wire stub ending in a local net label; unconnected pins get a no-connect flag.
Connectivity is therefore fully defined by the `pins` dict of each part, which is the
single source of truth for both schematic and PCB (the PCB is built from the netlist
that kicad-cli exports from this schematic).
"""

import datetime
import uuid as _uuid

from .sexpr import Sym, dump
from .symlib import LibSymbol

GRID = 2.54
# LCSC numbers that were seen on lcsc.com / jlcpcb.com part pages during this design (Dec 2026).
# Every other LCSC number gets " (verify)" appended in the schematic and BOM.
CONFIRMED_LCSC = {
    "C191914",
    "C353368",
    "C13564",
    "C178566",
    "C138687",
    "C77239",
    "C154681",
    "C2676982",
    "C144397",
    "C144395",
    "C158012",
    "C431092",
    "C3105",
    "C151170",
    "C5155171",
    "C87080",
    "C290195",
    "C8598",
    "C123302",
    "C22046",
    "C107626",
    "C5183119",
    "C16496",
}
NS = _uuid.UUID("6c7e3a52-9a0b-4d55-8f39-2a1f1b0c9e11")


def uid(*parts):
    return str(_uuid.uuid5(NS, "/".join(str(p) for p in parts)))


def snap(v, g=1.27):
    return round(round(v / g) * g, 4)


class Part:
    def __init__(
        self, ref, lib_id, value, footprint, pins, group, fields, sym, dnp=False
    ):
        self.ref = ref
        self.lib_id = lib_id
        self.value = value
        self.footprint = footprint
        self.pins = {str(k): v for k, v in pins.items()}
        self.group = group
        self.fields = fields
        self.sym = sym
        self.dnp = dnp


class Design:
    def __init__(self, project, title, rev, paper="A2", company="", comments=()):
        self.project = project
        self.title = title
        self.rev = rev
        self.paper = paper
        self.company = company
        self.comments = list(comments)
        self.parts = []
        self.groups = []
        self.notes = []  # (group, text)
        self._symcache = {}
        self.root_uuid = uid(project, "root")

    def sym(self, lib_id):
        if lib_id not in self._symcache:
            self._symcache[lib_id] = LibSymbol(lib_id)
        return self._symcache[lib_id]

    def add(
        self,
        ref,
        lib_id,
        value,
        footprint,
        pins,
        group="Misc",
        dnp=False,
        in_bom=None,
        **fields,
    ):
        s = self.sym(lib_id)
        known = {p.number for p in s.pins}
        for k in pins:
            if str(k) not in known:
                raise ValueError(
                    f"{ref}: pin {k} not in symbol {lib_id} (has {sorted(known)})"
                )
        if group not in self.groups:
            self.groups.append(group)
        lc = fields.get("LCSC", "")
        if lc[:1] == "C" and lc[1:].isdigit() and lc not in CONFIRMED_LCSC:
            fields["LCSC"] = lc + " (verify)"
        p = Part(ref, lib_id, value, footprint, pins, group, fields, s, dnp)
        p.in_bom = in_bom or s.in_bom
        self.parts.append(p)
        return p

    def note(self, group, text):
        if group not in self.groups:
            self.groups.append(group)
        self.notes.append((group, text))

    # ------------------------------------------------------------------ nets
    def nets(self):
        nets = {}
        for p in self.parts:
            for num, net in p.pins.items():
                if net:
                    nets.setdefault(net, []).append((p, num))
        return nets

    def check(self):
        """Basic sanity: no single-pin nets, every pin assigned or explicitly NC (None)."""
        errs = []
        for net, members in self.nets().items():
            if len(members) < 2:
                errs.append(
                    f"net {net} has only one pin: {members[0][0].ref}.{members[0][1]}"
                )
        for p in self.parts:
            for pin in p.sym.pins:
                if pin.number not in p.pins:
                    errs.append(
                        f"{p.ref} pin {pin.number} ({pin.name}) not assigned (use None for NC)"
                    )
        if errs:
            raise ValueError("\n".join(errs))

    # ------------------------------------------------------------ schematic
    def _font(self, size=1.27):
        return [Sym("effects"), [Sym("font"), [Sym("size"), size, size]]]

    def _prop(self, name, value, x, y, hide=False, justify=None, angle=0):
        e = [Sym("effects"), [Sym("font"), [Sym("size"), 1.27, 1.27]]]
        if justify:
            e.append([Sym("justify")] + [Sym(j) for j in justify.split()])
        p = [Sym("property"), name, value, [Sym("at"), x, y, angle]]
        if hide:
            p.append([Sym("hide"), Sym("yes")])
        p.append(e)
        return p

    def write_sch(self, path):
        self.check()
        items = []
        lib_syms = {}
        wires, labels, ncs, texts = [], [], [], []
        sheet_w = {"A4": 297, "A3": 420, "A2": 594, "A1": 841, "A0": 1189}[self.paper]
        x0, y0 = 25.4, 30.48
        col_x = x0
        col_w_max = 0
        cur_y = y0
        max_y = {"A4": 190, "A3": 277, "A2": 400, "A1": 574, "A0": 821}[self.paper]
        placed = []
        for g in self.groups:
            gparts = [p for p in self.parts if p.group == g]
            gnotes = [t for (gg, t) in self.notes if gg == g]
            # layout parts of this group in rows, max width per group box 160 mm
            blocks = []
            for p in gparts:
                for unit in sorted(p.sym.units):
                    bx = p.sym.bbox(unit)
                    pins = p.sym.unit_pins(unit)

                    # extra room for labels on each side
                    def lab_len(side):
                        L = 0
                        for pin in pins:
                            net = p.pins.get(pin.number)
                            a = int(round(pin.angle)) % 360
                            s = {0: "L", 180: "R", 90: "D", 270: "U"}[a]
                            if s == side and net:
                                L = max(L, 2.54 + 1.0 * len(net) + 1.0)
                            elif s == side:
                                L = max(L, 2.0)
                        return L

                    l, r, u, d = lab_len("L"), lab_len("R"), lab_len("U"), lab_len("D")
                    w = (bx[2] - bx[0]) + l + r + 5.08
                    h = (bx[3] - bx[1]) + u + d + 7.62
                    blocks.append((p, unit, bx, w, h, l, r, u, d))
            gw = min(170.0, max([b[3] for b in blocks] + [60.0]))
            # flow blocks into rows within group width
            rows, row, rw = [], [], 0.0
            for b in blocks:
                if row and rw + b[3] > gw:
                    rows.append(row)
                    row, rw = [], 0.0
                row.append(b)
                rw += b[3]
            if row:
                rows.append(row)
            gw = max([sum(b[3] for b in r_) for r_ in rows] + [gw])
            for t in gnotes:
                gw = max(gw, max(len(l) for l in t.split("\n")) * 0.95)
            gh = (
                10.16
                + sum(max(b[4] for b in r_) for r_ in rows)
                + 5.08 * len(gnotes) * 1.0
                + 2.54
            )
            if cur_y + gh > max_y and cur_y > y0:
                col_x += col_w_max + 12.7
                cur_y = y0
                col_w_max = 0
            # group title
            texts.append((g, col_x, cur_y, 2.0))
            yy = cur_y + 7.62
            for t in gnotes:
                texts.append((t, col_x, yy, 1.27))
                yy += 3.81 * (t.count("\n") + 1)
            yy += 2.54
            for r_ in rows:
                xx = col_x
                rh = max(b[4] for b in r_)
                for p, unit, bx, w, h, l, r, u, d in r_:
                    sx = snap(xx + l - bx[0] + 2.54, GRID)
                    sy = snap(yy + u + bx[3] + 3.81, GRID)
                    placed.append((p, unit, sx, sy, bx))
                    xx += w
                yy += rh
            # frame rectangle for the group
            items.append(
                [
                    Sym("rectangle"),
                    [Sym("start"), col_x - 2.54, cur_y - 5.08],
                    [Sym("end"), col_x + gw + 2.54, yy + 1.27],
                    [Sym("stroke"), [Sym("width"), 0], [Sym("type"), Sym("dash")]],
                    [Sym("fill"), [Sym("type"), Sym("none")]],
                    [Sym("uuid"), uid(self.project, "grp", g)],
                ]
            )
            col_w_max = max(col_w_max, gw + 5.08)
            cur_y = yy + 12.7
        if col_x + col_w_max > sheet_w - 10:
            raise ValueError(
                f"schematic does not fit on {self.paper}: needs {col_x + col_w_max:.0f} mm"
            )

        sym_items = []
        for p, unit, sx, sy, bx in placed:
            lib_syms[p.lib_id] = p.sym.embedded()
            su = uid(self.project, "sym", p.ref, unit)
            pins_done = {}
            for pin in p.sym.unit_pins(unit):
                net = p.pins.get(pin.number)
                px, py = round(sx + pin.x, 4), round(sy - pin.y, 4)
                key = (px, py)
                if key in pins_done:
                    if pins_done[key] != net:
                        raise ValueError(
                            f"{p.ref}: stacked pins at {key} on different nets"
                        )
                    continue
                pins_done[key] = net
                if not net:
                    ncs.append((px, py))
                    continue
                a = int(round(pin.angle)) % 360
                dx, dy, la, just = {
                    0: (-1, 0, 180, "right"),
                    180: (1, 0, 0, "left"),
                    90: (0, 1, 270, "right"),
                    270: (0, -1, 90, "left"),
                }[a]
                ex, ey = round(px + dx * 2.54, 4), round(py + dy * 2.54, 4)
                wires.append((px, py, ex, ey))
                labels.append((net, ex, ey, la, just))
            ref_y = sy - bx[3] - 1.27
            val_y = sy - bx[1] + 1.27
            props = [
                self._prop(
                    "Reference", p.ref, sx, round(ref_y - (1.27 if "U" else 0), 2)
                ),
                self._prop("Value", p.value, sx, round(val_y + 1.27, 2)),
                self._prop("Footprint", p.footprint, sx, sy, hide=True),
                self._prop(
                    "Datasheet",
                    p.fields.get("Datasheet", p.sym.props.get("Datasheet", "~")),
                    sx,
                    sy,
                    hide=True,
                ),
                self._prop(
                    "Description",
                    p.fields.get("Description", p.sym.props.get("Description", "")),
                    sx,
                    sy,
                    hide=True,
                ),
            ]
            for k, v in p.fields.items():
                if k in ("Datasheet", "Description"):
                    continue
                props.append(self._prop(k, v, sx, sy, hide=True))
            inst = [
                Sym("symbol"),
                [Sym("lib_id"), p.lib_id],
                [Sym("at"), sx, sy, 0],
                [Sym("unit"), unit],
                [Sym("exclude_from_sim"), Sym("no")],
                [Sym("in_bom"), Sym(p.in_bom)],
                [Sym("on_board"), Sym(p.sym.on_board)],
                [Sym("dnp"), Sym("yes" if p.dnp else "no")],
                [Sym("uuid"), su],
            ] + props
            for pin in p.sym.unit_pins(unit):
                inst.append(
                    [
                        Sym("pin"),
                        pin.number,
                        [
                            Sym("uuid"),
                            uid(self.project, "pin", p.ref, unit, pin.number),
                        ],
                    ]
                )
            inst.append(
                [
                    Sym("instances"),
                    [
                        Sym("project"),
                        self.project,
                        [
                            Sym("path"),
                            "/" + self.root_uuid,
                            [Sym("reference"), p.ref],
                            [Sym("unit"), unit],
                        ],
                    ],
                ]
            )
            sym_items.append(inst)

        # PWR_FLAGs: nets that have power_in pins but no power_out pin
        flags = []
        for net, members in self.nets().items():
            types = {
                p.sym_pin_type(num) if hasattr(p, "sym_pin_type") else _pin_type(p, num)
                for (p, num) in members
            }
            if "power_in" in types and "power_out" not in types:
                flags.append(net)
        if flags:
            pf = self.sym("power:PWR_FLAG")
            lib_syms["power:PWR_FLAG"] = pf.embedded()
            fx = col_x + col_w_max + 10.16
            if fx > sheet_w - 40:
                fx = sheet_w - 60
            fy = y0
            texts.append(
                ("PWR_FLAG (nets supplied from connectors / regulators)", fx, fy, 1.27)
            )
            fy += 7.62
            for i, net in enumerate(sorted(flags)):
                sx, sy = snap(fx, GRID), snap(fy + i * 7.62, GRID)
                su = uid(self.project, "flag", net)
                inst = [
                    Sym("symbol"),
                    [Sym("lib_id"), "power:PWR_FLAG"],
                    [Sym("at"), sx, sy, 0],
                    [Sym("unit"), 1],
                    [Sym("exclude_from_sim"), Sym("no")],
                    [Sym("in_bom"), Sym("yes")],
                    [Sym("on_board"), Sym("yes")],
                    [Sym("dnp"), Sym("no")],
                    [Sym("uuid"), su],
                    self._prop(
                        "Reference", "#FLG%02d" % (i + 1), sx, sy - 3.0, hide=True
                    ),
                    self._prop("Value", "PWR_FLAG", sx, sy - 3.81),
                    self._prop("Footprint", "", sx, sy, hide=True),
                    self._prop("Datasheet", "~", sx, sy, hide=True),
                    self._prop("Description", "", sx, sy, hide=True),
                    [Sym("pin"), "1", [Sym("uuid"), uid(self.project, "flagpin", net)]],
                    [
                        Sym("instances"),
                        [
                            Sym("project"),
                            self.project,
                            [
                                Sym("path"),
                                "/" + self.root_uuid,
                                [Sym("reference"), "#FLG%02d" % (i + 1)],
                                [Sym("unit"), 1],
                            ],
                        ],
                    ],
                ]
                sym_items.append(inst)
                wires.append((sx, sy, sx, sy + 2.54))
                labels.append((net, sx, sy + 2.54, 270, "right"))

        out = [
            Sym("kicad_sch"),
            [Sym("version"), 20250610],
            [Sym("generator"), "kigen"],
            [Sym("generator_version"), "10.0"],
            [Sym("uuid"), self.root_uuid],
            [Sym("paper"), self.paper],
        ]
        tb = [
            Sym("title_block"),
            [Sym("title"), self.title],
            [Sym("date"), datetime.date.today().isoformat()],
            [Sym("rev"), self.rev],
        ]
        if self.company:
            tb.append([Sym("company"), self.company])
        for i, c in enumerate(self.comments[:9]):
            tb.append([Sym("comment"), i + 1, c])
        out.append(tb)
        out.append([Sym("lib_symbols")] + [lib_syms[k] for k in sorted(lib_syms)])
        for i, (x, y) in enumerate(ncs):
            out.append(
                [
                    Sym("no_connect"),
                    [Sym("at"), x, y],
                    [Sym("uuid"), uid(self.project, "nc", i, x, y)],
                ]
            )
        for i, (x1, y1, x2, y2) in enumerate(wires):
            out.append(
                [
                    Sym("wire"),
                    [Sym("pts"), [Sym("xy"), x1, y1], [Sym("xy"), x2, y2]],
                    [Sym("stroke"), [Sym("width"), 0], [Sym("type"), Sym("default")]],
                    [Sym("uuid"), uid(self.project, "w", i, x1, y1)],
                ]
            )
        for i, (net, x, y, a, just) in enumerate(labels):
            gj = {"right": "right", "left": "left"}[just]
            out.append(
                [
                    Sym("global_label"),
                    net,
                    [Sym("shape"), Sym("passive")],
                    [Sym("at"), x, y, a],
                    [Sym("fields_autoplaced"), Sym("yes")],
                    [
                        Sym("effects"),
                        [Sym("font"), [Sym("size"), 1.0, 1.0]],
                        [Sym("justify"), Sym(gj)],
                    ],
                    [Sym("uuid"), uid(self.project, "lbl", i, net, x, y)],
                    [
                        Sym("property"),
                        "Intersheetrefs",
                        "${INTERSHEET_REFS}",
                        [Sym("at"), x, y, 0],
                        [Sym("hide"), Sym("yes")],
                        [
                            Sym("effects"),
                            [Sym("font"), [Sym("size"), 1.0, 1.0]],
                            [Sym("justify"), Sym("left")],
                        ],
                    ],
                ]
            )
        for i, (t, x, y, sz) in enumerate(texts):
            out.append(
                [
                    Sym("text"),
                    t,
                    [Sym("exclude_from_sim"), Sym("no")],
                    [Sym("at"), x, y, 0],
                    [
                        Sym("effects"),
                        [Sym("font"), [Sym("size"), sz, sz]]
                        + ([[Sym("bold"), Sym("yes")]] if sz > 1.5 else []),
                        [Sym("justify"), Sym("left"), Sym("bottom")],
                    ],
                    [Sym("uuid"), uid(self.project, "txt", i)],
                ]
            )
        out += items
        out += sym_items
        out.append([Sym("sheet_instances"), [Sym("path"), "/", [Sym("page"), "1"]]])
        out.append([Sym("embedded_fonts"), Sym("no")])
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(dump(out) + "\n")


def _pin_type(part, num):
    for p in part.sym.pins:
        if p.number == num:
            return p.etype
    return "passive"
