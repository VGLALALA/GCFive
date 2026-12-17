"""Project files (kicad_pro, lib tables) and kicad-cli driven checks/exports."""

import json
import os
import subprocess

from .symlib import KICAD_ROOT

CLI = os.path.join(KICAD_ROOT, "bin", "kicad-cli.exe")
TEMPLATE = os.path.join(KICAD_ROOT, "share", "kicad", "template")


def write_lib_tables(pdir, fp_local=None, sym_local=None):
    """Project-local tables: stock libraries (from KiCad's template table) + project libs."""
    for kind, local in (("fp", fp_local), ("sym", sym_local)):
        src = (
            open(os.path.join(TEMPLATE, f"{kind}-lib-table"), encoding="utf-8")
            .read()
            .rstrip()
        )
        assert src.endswith(")")
        body = src[:-1].rstrip()
        if local:
            for nick, rel in local.items():
                body += f'\n\t(lib (name "{nick}") (type "KiCad") (uri "${{KIPRJMOD}}/{rel}") (options "") (descr "project-local"))'
        with open(
            os.path.join(pdir, f"{kind}-lib-table"), "w", encoding="utf-8", newline="\n"
        ) as f:
            f.write(body + "\n)\n")


def write_pro(path, name, rules, netclasses, patterns, extra_board=None):
    """rules: dict of design_settings.rules; netclasses: list of dicts(name, clearance, track_width, via_diameter, via_drill)."""
    classes = []
    for nc in netclasses:
        c = {
            "bus_width": 12,
            "clearance": nc["clearance"],
            "diff_pair_gap": 0.25,
            "diff_pair_via_gap": 0.25,
            "diff_pair_width": 0.2,
            "line_style": 0,
            "microvia_diameter": 0.3,
            "microvia_drill": 0.1,
            "name": nc["name"],
            "pcb_color": "rgba(0, 0, 0, 0.000)",
            "schematic_color": "rgba(0, 0, 0, 0.000)",
            "track_width": nc["track_width"],
            "via_diameter": nc.get("via_diameter", 0.6),
            "via_drill": nc.get("via_drill", 0.3),
            "wire_width": 6,
        }
        c["priority"] = 2147483647 if nc["name"] == "Default" else nc.get("priority", 0)
        classes.append(c)
    ds = {
        "rules": rules,
        "track_widths": [0.0] + sorted({nc["track_width"] for nc in netclasses}),
        "via_dimensions": [{"diameter": 0.0, "drill": 0.0}],
        "drc_exclusions": [],
        "meta": {"version": 2},
    }
    if extra_board:
        ds.update(extra_board)
    pro = {
        "board": {"design_settings": ds, "layer_presets": [], "viewports": []},
        "boards": [],
        "cvpcb": {"equivalence_files": []},
        "erc": {
            "erc_exclusions": [],
            "meta": {"version": 0},
            "pin_map": [],
            "rule_severities": {},
        },
        "libraries": {"pinned_footprint_libs": [], "pinned_symbol_libs": []},
        "meta": {"filename": os.path.basename(path), "version": 3},
        "net_settings": {
            "classes": classes,
            "meta": {"version": 4},
            "net_colors": None,
            "netclass_assignments": None,
            "netclass_patterns": [{"netclass": c, "pattern": p} for (p, c) in patterns],
        },
        "pcbnew": {"last_paths": {}, "page_layout_descr_file": ""},
        "schematic": {"legacy_lib_dir": "", "legacy_lib_list": []},
        "sheets": [],
        "text_variables": {},
    }
    # ERC pin_map left empty -> KiCad defaults
    pro["erc"].pop("pin_map")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(pro, f, indent=2)


def cli(*args, check=False, log=print):
    cmd = [CLI] + [str(a) for a in args]
    r = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    log("$ kicad-cli " + " ".join(str(a) for a in args))
    out = (r.stdout or "") + (r.stderr or "")
    if out.strip():
        log(out.strip())
    if check and r.returncode != 0:
        raise RuntimeError(f"kicad-cli failed ({r.returncode})")
    return r.returncode, out
