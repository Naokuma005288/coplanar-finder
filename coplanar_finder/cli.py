# SPDX-License-Identifier: GPL-3.0-or-later
"""blender -b scene.blend --command coplanar_finder [--json out.json]      exit code 1 when something was found"""

import argparse
import json

import bpy

from . import scan


def run(argv):
    p = argparse.ArgumentParser(prog="blender -b scene.blend --command coplanar_finder", description=__doc__)
    p.add_argument("file", nargs="?", help=".blend file to open first")
    p.add_argument("--tolerance", type=float, default=0.5, help="largest gap in millimetres (default 0.5)")
    p.add_argument("--angle", type=float, default=0.5, help="largest angle in degrees (default 0.5)")
    p.add_argument("--min-area", type=float, default=1.0, help="smallest overlap in square centimetres (default 1)")
    p.add_argument("--opposite", action="store_true", help="also report faces that look opposite ways")
    p.add_argument("--between-objects", action="store_true", help="ignore overlaps inside one object")
    p.add_argument("--json", help="write all results to this file")
    a = p.parse_args(argv)
    if a.file:
        bpy.ops.wm.open_mainfile(filepath=a.file)
    hits = scan.scan(bpy.context, a.tolerance * 1e-3, a.angle, a.min_area * 1e-4, a.opposite, not a.between_objects)
    for h in hits[:50]:
        print(f"{h.area * 1e4:12.2f} cm2  {h.a}  |  {h.b}  at ({', '.join(f'{c:.3f}' for c in h.centre)})")
    if len(hits) > 50:
        print(f"... and {len(hits) - 50} more")
    print(f"Coplanar Finder: {len(hits)} overlapping places")
    if a.json:
        keys = ("a", "b", "area", "gap", "centre", "normal")
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump([{k: getattr(h, k) for k in keys} for h in hits], f, indent=1, ensure_ascii=False)
    return 1 if hits else 0
