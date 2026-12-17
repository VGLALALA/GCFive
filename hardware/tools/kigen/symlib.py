"""Load symbols from KiCad .kicad_sym libraries, flatten `extends`, report pins and bbox."""

import copy
import os
import re

from .sexpr import Sym, find, findall, parse

KICAD_ROOT = os.environ.get(
    "KICAD_ROOT", r"C:/Users/Makkapakka/AppData/Local/Programs/KiCad/10.0"
)
STOCK_SYM_DIR = os.path.join(KICAD_ROOT, "share", "kicad", "symbols")
STOCK_FP_DIR = os.path.join(KICAD_ROOT, "share", "kicad", "footprints")

_lib_cache = {}
_extra_libs = {}


def register_lib(nick, path):
    """Register a project-local symbol library."""
    _extra_libs[nick] = path


def _load_lib(nick):
    if nick not in _lib_cache:
        path = _extra_libs.get(nick) or os.path.join(STOCK_SYM_DIR, nick + ".kicad_sym")
        root = parse(open(path, encoding="utf-8").read())
        _lib_cache[nick] = {s[1]: s for s in findall(root, "symbol")}
    return _lib_cache[nick]


class Pin:
    def __init__(self, number, name, etype, x, y, angle, length, unit, hidden):
        self.number = number
        self.name = name
        self.etype = etype
        self.x = x
        self.y = y
        self.angle = angle
        self.length = length
        self.unit = unit
        self.hidden = hidden

    def __repr__(self):
        return f"Pin({self.number},{self.name},{self.etype},u{self.unit},{self.x},{self.y},{self.angle})"


class LibSymbol:
    def __init__(self, lib_id):
        self.lib_id = lib_id
        nick, name = lib_id.split(":", 1)
        lib = _load_lib(nick)
        s = copy.deepcopy(lib[name])
        ext = find(s, "extends")
        if ext:
            parent = copy.deepcopy(lib[ext[1]])
            pname = ext[1]
            # child props override parent props
            child_props = {p[1]: p for p in findall(s, "property")}
            merged = [Sym("symbol"), name]
            for item in parent[2:]:
                if (
                    isinstance(item, list)
                    and item[0] == "property"
                    and item[1] in child_props
                ):
                    merged.append(child_props.pop(item[1]))
                elif isinstance(item, list) and item[0] == "symbol":
                    item[1] = item[1].replace(pname + "_", name + "_", 1)
                    merged.append(item)
                else:
                    merged.append(item)
            # insert remaining child-only properties after the last property
            idx = max(
                i
                for i, it in enumerate(merged)
                if isinstance(it, list) and it[0] == "property"
            )
            for p in child_props.values():
                idx += 1
                merged.insert(idx, p)
            s = merged
        self.name = name
        self.sexpr = s
        self.pins = []
        self.units = set()
        for sub in findall(s, "symbol"):
            m = re.match(r".*_(\d+)_(\d+)$", sub[1])
            unit, style = int(m.group(1)), int(m.group(2))
            if style not in (0, 1):
                continue  # skip De Morgan alternates
            if unit:
                self.units.add(unit)
            for p in findall(sub, "pin"):
                at = find(p, "at")
                hidden = any(
                    (x == "hide")
                    or (
                        isinstance(x, list)
                        and x[0] == "hide"
                        and (len(x) < 2 or x[1] != "no")
                    )
                    for x in p
                )
                self.pins.append(
                    Pin(
                        str(find(p, "number")[1]),
                        str(find(p, "name")[1]),
                        str(p[1]),
                        float(at[1]),
                        float(at[2]),
                        float(at[3]) if len(at) > 3 else 0.0,
                        float(find(p, "length")[1]),
                        unit,
                        hidden,
                    )
                )
        if not self.units:
            self.units = {1}
        self.props = {p[1]: p[2] for p in findall(s, "property")}
        ib, ob = find(s, "in_bom"), find(s, "on_board")
        self.in_bom = str(ib[1]) if ib else "yes"
        self.on_board = str(ob[1]) if ob else "yes"

    def unit_pins(self, unit):
        return [p for p in self.pins if p.unit in (0, unit)]

    def bbox(self, unit):
        """Bounding box in symbol (lib, y-up) coordinates: (xmin, ymin, xmax, ymax)."""
        xs, ys = [], []
        for sub in findall(self.sexpr, "symbol"):
            m = re.match(r".*_(\d+)_(\d+)$", sub[1])
            u, st = int(m.group(1)), int(m.group(2))
            if u not in (0, unit) or st not in (0, 1):
                continue
            for g in sub[2:]:
                if not isinstance(g, list):
                    continue
                if g[0] == "rectangle":
                    for k in ("start", "end"):
                        pt = find(g, k)
                        xs.append(float(pt[1]))
                        ys.append(float(pt[2]))
                elif g[0] in ("polyline", "bezier"):
                    for xy in findall(find(g, "pts"), "xy"):
                        xs.append(float(xy[1]))
                        ys.append(float(xy[2]))
                elif g[0] == "circle":
                    c = find(g, "center")
                    r = float(find(g, "radius")[1])
                    xs += [float(c[1]) - r, float(c[1]) + r]
                    ys += [float(c[2]) - r, float(c[2]) + r]
                elif g[0] == "arc":
                    for k in ("start", "mid", "end"):
                        pt = find(g, k)
                        xs.append(float(pt[1]))
                        ys.append(float(pt[2]))
        for p in self.unit_pins(unit):
            xs.append(p.x)
            ys.append(p.y)
        if not xs:
            return (-2.54, -2.54, 2.54, 2.54)
        return (min(xs), min(ys), max(xs), max(ys))

    def embedded(self):
        """S-expression for the schematic lib_symbols section."""
        s = copy.deepcopy(self.sexpr)
        s[1] = self.lib_id
        return s
