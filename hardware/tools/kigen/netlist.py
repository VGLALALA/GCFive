"""Read a KiCad (kicadsexpr) netlist exported by kicad-cli."""

from .sexpr import find, findall, parse


def read_netlist(path):
    root = parse(open(path, encoding="utf-8").read())
    comps = {}
    for c in findall(find(root, "components"), "comp"):
        ref = c[1][1] if isinstance(c[1], list) else find(c, "ref")[1]
        ref = find(c, "ref")[1]
        fields = {}
        fl = find(c, "fields")
        if fl:
            for f in findall(fl, "field"):
                name = find(f, "name")[1]
                fields[name] = f[2] if len(f) > 2 and not isinstance(f[2], list) else ""
        sp = find(c, "sheetpath")
        tstamps = find(c, "tstamps")
        comps[ref] = {
            "ref": ref,
            "value": find(c, "value")[1],
            "footprint": find(c, "footprint")[1] if find(c, "footprint") else "",
            "fields": fields,
            "sheet_tstamps": find(sp, "tstamps")[1] if sp else "/",
            "sheet_names": find(sp, "names")[1] if sp else "/",
            "tstamp": tstamps[1] if tstamps else "",
            "pins": {},
        }
    for n in findall(find(root, "nets"), "net"):
        name = find(n, "name")[1]
        for node in findall(n, "node"):
            ref = find(node, "ref")[1]
            pin = find(node, "pin")[1]
            if ref in comps:
                comps[ref]["pins"][str(pin)] = name
    return comps
