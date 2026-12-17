"""Generate small project-local symbol libraries (.kicad_sym)."""

from .sexpr import Sym, dump


def _eff(hide=False):
    e = [Sym("effects"), [Sym("font"), [Sym("size"), 1.27, 1.27]]]
    if hide:
        e.append([Sym("hide"), Sym("yes")])
    return e


def symbol(name, ref, value, footprint, descr, pins, box):
    """pins: list of (number, name, etype, x, y, angle). box: (x0, y0, x1, y1)."""
    s = [
        Sym("symbol"),
        name,
        [Sym("pin_names"), [Sym("offset"), 1.016]],
        [Sym("exclude_from_sim"), Sym("no")],
        [Sym("in_bom"), Sym("yes")],
        [Sym("on_board"), Sym("yes")],
        [Sym("property"), "Reference", ref, [Sym("at"), 0, box[3] + 1.27, 0], _eff()],
        [Sym("property"), "Value", value, [Sym("at"), 0, box[1] - 1.27, 0], _eff()],
        [Sym("property"), "Footprint", footprint, [Sym("at"), 0, 0, 0], _eff(True)],
        [Sym("property"), "Datasheet", "", [Sym("at"), 0, 0, 0], _eff(True)],
        [Sym("property"), "Description", descr, [Sym("at"), 0, 0, 0], _eff(True)],
        [
            Sym("symbol"),
            name + "_0_1",
            [
                Sym("rectangle"),
                [Sym("start"), box[0], box[3]],
                [Sym("end"), box[2], box[1]],
                [Sym("stroke"), [Sym("width"), 0.254], [Sym("type"), Sym("default")]],
                [Sym("fill"), [Sym("type"), Sym("background")]],
            ],
        ],
    ]
    unit = [Sym("symbol"), name + "_1_1"]
    for num, pname, et, x, y, ang in pins:
        unit.append(
            [
                Sym("pin"),
                Sym(et),
                Sym("line"),
                [Sym("at"), x, y, ang],
                [Sym("length"), 2.54],
                [Sym("name"), pname, _eff()],
                [Sym("number"), num, _eff()],
            ]
        )
    s.append(unit)
    s.append([Sym("embedded_fonts"), Sym("no")])
    return s


def write_lib(path, symbols):
    e = [
        Sym("kicad_symbol_lib"),
        [Sym("version"), 20241209],
        [Sym("generator"), "kigen"],
        [Sym("generator_version"), "10.0"],
    ] + symbols
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(dump(e) + "\n")
