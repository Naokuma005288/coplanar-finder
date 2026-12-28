# SPDX-License-Identifier: GPL-3.0-or-later
"""blender -b --factory-startup --python-exit-code 1 --python tests/test_blender.py"""

import json
import os
import pathlib
import sys
import tempfile

import bpy
from mathutils import Matrix, Quaternion

sys.path.insert(0, str(pathlib.Path(__file__).parents[1]))
import coplanar_finder  # noqa: E402
from coplanar_finder import cli, scan  # noqa: E402

coplanar_finder.register()
C = bpy.context


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def box(name, size, at=(0, 0, 0), mesh=None):
    if mesh is None:
        x, y, z = (s / 2 for s in size)
        v = [(a, b, c) for a in (-x, x) for b in (-y, y) for c in (-z, z)]
        f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(v, [], f)
        mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    ob.location = at
    C.scene.collection.objects.link(ob)
    return ob


def find(**kw):
    C.view_layer.update()
    return scan.scan(C, **kw)


def close(a, b, e=1e-4):
    assert abs(a - b) < e, (a, b)


def test_two_boxes_with_a_common_top():
    clear()
    box("Big", (2, 2, 1), (0, 0, 0))
    box("Small", (1, 1, 1), (0, 0, 0))
    hits = find()
    assert len(hits) == 2, hits  # top and bottom
    close(hits[0].area, 1.0)
    assert {hits[0].a, hits[0].b} == {"Big", "Small"}
    moved, skipped = scan.fix(C, step=0.001)
    assert moved == 2 and not skipped
    assert not find(), find()
    close(max(v.co.z for v in bpy.data.objects["Big"].data.vertices), 0.499, 1e-6)  # the larger one went back
    close(max(v.co.z for v in bpy.data.objects["Small"].data.vertices), 0.5, 1e-6)


def test_turned_scaled_and_mirrored():
    clear()
    m = Matrix.LocRotScale((30, -20, 5), Quaternion((0.9, 0.3, 0.5, -0.2)).normalized(), None)
    for name, s, size in (("Big", (-2, 3, 0.5), (1, 1, 2)), ("Small", (1, 1, 1), (1, 1, 1))):
        ob = box(name, size)
        ob.matrix_world = m @ Matrix.Diagonal((*s, 1))
    hits = find()
    assert len(hits) == 2
    close(hits[0].area, 1.0)
    assert scan.fix(C, step=0.002)[0] == 2
    assert not find()


def test_stack_of_three():
    clear()
    for name, s in (("A", 1), ("B", 2), ("C", 3)):
        box(name, (s, s, 1))
    assert len(find()) == 6
    scan.fix(C, step=0.001)
    assert not find()
    close(max(v.co.z for v in bpy.data.objects["C"].data.vertices), 0.498, 1e-6)


def test_new_search_selects_first_line():
    clear()
    for i in range(3):
        box(f"Big{i}", (2, 2, 1), (i * 5, 0, 0))
        box(f"Small{i}", (1, 1, 1), (i * 5, 0, 0))
    s = C.scene.coplanar_finder
    bpy.ops.coplanar.find()
    assert len(s.hits) == 6
    s.active = 4
    bpy.ops.coplanar.find()
    assert s.active == 0, s.active


def test_moved_face_meets_a_third():
    clear()
    box("Big", (3, 3, 1))
    box("Small", (1, 1, 1))
    box("Middle", (2, 2, 0.998), (3 - 2.2, 0, 0))  # lies exactly where the big one goes
    scan.fix(C, step=0.001)
    assert find()
    scan.fix_all(C, step=0.001)
    assert not find(), find()


def test_parts_of_one_object():
    clear()
    a, b = box("A", (2, 2, 1)), box("B", (1, 1, 1))
    for o in (a, b):
        o.select_set(True)
    C.view_layer.objects.active = a
    bpy.ops.object.join()
    assert len(find()) == 2 and not find(inside_one=False)
    assert scan.fix(C)[0] == 2
    assert not find()


def test_boxes_side_by_side_are_fine():
    clear()
    box("A", (1, 1, 1))
    box("B", (1, 1, 1), (1, 0, 0))  # they touch back to back
    assert not find()
    hits = find(opposite=True)
    assert len(hits) == 1
    close(hits[0].area, 1.0)
    assert scan.fix(C) == (0, {})


def test_shared_mesh_and_modifiers_stay():
    clear()
    big = box("Big", (2, 2, 1))
    box("Copy", None, (10, 0, 0), big.data)
    small = box("Small", (1, 1, 1))
    before = [v.co.copy() for v in big.data.vertices]
    moved, skipped = scan.fix(C)
    assert moved == 2 and not skipped  # the small one moves, because the big one cannot
    assert [v.co for v in big.data.vertices] == before
    assert not find()
    small.data = small.data.copy()
    small.modifiers.new("Bevel", 'BEVEL')
    small.location.z = 0.001
    moved, skipped = scan.fix(C, tolerance=0.002)
    assert moved == 0 and skipped, (moved, skipped)


def test_modifier_result_is_seen():
    clear()
    box("Floor", (10, 10, 1))
    ob = box("Tile", (0.5, 0.5, 1), (0, 0, 0))
    mod = ob.modifiers.new("Array", 'ARRAY')
    mod.count, mod.use_relative_offset, mod.use_constant_offset = 3, False, True
    mod.constant_offset_displace = (1, 0, 0)
    hits = find()
    assert len(hits) == 6, len(hits)
    close(sum(h.area for h in hits), 1.5)


def test_collection_instances():
    clear()
    col = bpy.data.collections.new("Kit")
    ob = box("Part", (1, 1, 1))
    C.scene.collection.objects.unlink(ob)
    col.objects.link(ob)
    for i in range(2):
        e = bpy.data.objects.new(f"Inst{i}", None)
        e.instance_type, e.instance_collection, e.location = 'COLLECTION', col, (i * 0.5, 0, 0)
        C.scene.collection.objects.link(e)
    hits = find()
    assert len(hits) == 4 and "Inst" in hits[0].a, hits  # top, bottom, front, back
    moved, skipped = scan.fix(C)
    assert moved == 0 and set(skipped.values()) == {"instance"}


def test_hidden_objects_and_names():
    clear()
    box("A", (1, 1, 1))
    b = box("B", (1, 1, 1))
    box("C", (1, 1, 1))
    assert len(find()) == 18
    assert len(find(names={"A", "C"})) == 6
    b.hide_viewport = True
    assert len(find()) == 6


def test_operators():
    clear()
    box("Big", (2, 2, 1))
    box("Small", (1, 1, 1))
    C.view_layer.update()
    s = C.scene.coplanar_finder
    assert bpy.ops.coplanar.find() == {'FINISHED'} and len(s.hits) == 2
    s.active = 1
    assert {o.name for o in C.selected_objects} == {"Big", "Small"}
    assert bpy.ops.coplanar.fix(which='ACTIVE') == {'FINISHED'} and len(s.hits) == 1
    assert bpy.ops.coplanar.fix(which='ALL') == {'FINISHED'} and len(s.hits) == 0 and s.searched
    s.selected = True
    for o in C.selected_objects:
        o.select_set(False)
    assert bpy.ops.coplanar.find() == {'FINISHED'} and len(s.hits) == 0


def test_command():
    clear()
    box("Big", (2, 2, 1))
    box("Small", (1, 1, 1))
    C.view_layer.update()
    out = os.path.join(tempfile.mkdtemp(), "out.json")
    assert cli.run(["--json", out]) == 1
    data = json.load(open(out, encoding="utf-8"))
    assert len(data) == 2 and abs(data[0]["area"] - 1) < 1e-6
    scan.fix(C)
    C.view_layer.update()
    assert cli.run([]) == 0


failed = 0
for name, test in list(globals().items()):
    if name.startswith("test_"):
        try:
            test()
            print("CHECK ok", name)
        except Exception as e:
            import traceback
            traceback.print_exc()
            failed += 1
            print("CHECK FAILED", name, repr(e)[:300])
coplanar_finder.unregister()
coplanar_finder.register()
print("CHECK all fine" if not failed else f"CHECK {failed} failed")
if failed:
    raise SystemExit(1)
