"""Fabrication outputs, all produced with kicad-cli."""

import csv
import glob
import os
import shutil

from .project import cli


def export_all(pdir, name, copper):
    sch = os.path.join(pdir, name + ".kicad_sch")
    pcb = os.path.join(pdir, name + ".kicad_pcb")
    fab = os.path.join(pdir, "fab")
    ger = os.path.join(fab, "gerbers")
    if os.path.isdir(ger):
        shutil.rmtree(ger)
    os.makedirs(ger)
    layers = copper + ["F.Paste", "F.SilkS", "F.Mask", "Edge.Cuts"]
    if "B.Cu" in copper:
        layers += ["B.Paste", "B.SilkS", "B.Mask"]
    cli(
        "pcb",
        "export",
        "gerbers",
        "--check-zones",
        "--subtract-soldermask",
        "-l",
        ",".join(layers),
        "-o",
        ger,
        pcb,
    )
    cli(
        "pcb",
        "export",
        "drill",
        "--format",
        "excellon",
        "--excellon-separate-th",
        "--generate-map",
        "--map-format",
        "pdf",
        "-u",
        "mm",
        "-o",
        ger + os.sep,
        pcb,
    )
    # zip for upload
    zpath = os.path.join(fab, f"{name}-gerbers")
    shutil.make_archive(zpath, "zip", ger)
    cli(
        "pcb",
        "export",
        "pos",
        "--format",
        "csv",
        "--units",
        "mm",
        "--side",
        "both",
        "--exclude-dnp",
        "-o",
        os.path.join(fab, f"{name}-pos.csv"),
        pcb,
    )
    cli(
        "sch",
        "export",
        "bom",
        "--fields",
        "Reference,Value,Footprint,MPN,LCSC,${QUANTITY}",
        "--labels",
        "Designator,Value,Footprint,Part (suggested),LCSC,Qty",
        "--group-by",
        "Value,Footprint,MPN,LCSC",
        "--ref-range-delimiter",
        "",
        "-o",
        os.path.join(fab, f"{name}-bom.csv"),
        sch,
    )
    cli("sch", "export", "pdf", "-o", os.path.join(fab, f"{name}-schematic.pdf"), sch)
    for side, lay in (("top", "F"), ("bottom", "B")):
        cli(
            "pcb",
            "render",
            "--side",
            side,
            "--quality",
            "high",
            "-w",
            "2000",
            "-h",
            "2000",
            "-o",
            os.path.join(fab, f"{name}-render-{side}.png"),
            pcb,
        )
    svg_layers = {
        "top": ",".join(copper[:1] + ["F.SilkS", "F.Mask", "Edge.Cuts"]),
        "bottom": ",".join(
            (["B.Cu"] if "B.Cu" in copper else []) + ["B.SilkS", "Edge.Cuts"]
        ),
    }
    for side, ls in svg_layers.items():
        out = os.path.join(fab, f"{name}-{side}.svg")
        cli(
            "pcb",
            "export",
            "svg",
            "--mode-single",
            "--fit-page-to-board",
            "--exclude-drawing-sheet",
            "-l",
            ls,
            *(["--mirror"] if side == "bottom" else []),
            "-o",
            out,
            pcb,
        )
