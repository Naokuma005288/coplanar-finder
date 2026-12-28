# SPDX-License-Identifier: GPL-3.0-or-later
"""Reads Blender scenes for core.py and moves faces apart. No user interface here."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import core


@dataclass
class Hit:
    """Two flat patches that overlap in one plane."""

    a: str
    b: str
    area: float
    gap: float
    centre: tuple
    normal: tuple
    # (object name, patch key) of both sides, used by fix()
    keys: tuple = field(repr=False, default=())


@dataclass
class _Patch:
    triangles: np.ndarray  # numbers in the triangle list of the object
    normal: np.ndarray
    area: float


class _Piece:
    """One object as it is drawn: modifiers applied, instances included."""

    def __init__(self, name, original, instanced, corners, tris, simple):
        self.name, self.original, self.instanced = name, original, instanced
        self.corners, self.tris, self.simple = corners, tris, simple
        self._label = None

    @property
    def label(self):
        if self._label is None:
            self._label = core.flat_patches(self.corners, self.tris)
        return self._label

    def patch(self, number):
        t = np.nonzero(self.label == number)[0]
        normals, areas = core.triangle_planes(self.tris[t])
        n = (normals * areas[:, None]).sum(0)
        return _Patch(t, n / max(np.linalg.norm(n), 1e-20), float(areas.sum()))


def _read(depsgraph, names):
    pieces, count = [], defaultdict(int)
    for inst in depsgraph.object_instances:
        ob = inst.object
        if ob.type not in {'MESH', 'CURVE', 'SURFACE', 'FONT', 'META'} or not inst.show_self:
            continue
        source = inst.parent.original if inst.is_instance and inst.parent else ob.original
        if names is not None and source.name not in names:
            continue
        mesh = ob.to_mesh()
        if mesh is None:
            continue
        try:
            mesh.calc_loop_triangles()
            n = len(mesh.loop_triangles)
            if not n:
                continue
            co = np.empty(len(mesh.vertices) * 3, np.float32)
            mesh.vertices.foreach_get("co", co)
            corners = np.empty(n * 3, np.int32)
            mesh.loop_triangles.foreach_get("vertices", corners)
        finally:
            ob.to_mesh_clear()
        m = np.array(inst.matrix_world)
        co = co.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3]
        corners = corners.reshape(-1, 3)
        if np.linalg.det(m[:3, :3]) < 0:  # a mirrored object shows its other side
            corners = corners[:, ::-1]
        name = source.name
        count[name] += 1
        if inst.is_instance:
            name = f"{name} [{ob.original.name} {count[name]}]"
        simple = ob.original.type == 'MESH' and not ob.original.modifiers and not ob.original.data.shape_keys
        pieces.append(_Piece(name, ob.original.name, inst.is_instance, corners, co[corners], simple))
    return pieces


def _hits(pieces, tolerance, angle, min_area, opposite, inside_one):
    if not pieces:
        return [], {}
    tris = np.concatenate([p.tris for p in pieces])
    start = np.cumsum([0] + [len(p.tris) for p in pieces])
    # a very small limit per triangle pair; the limit of the user is for the whole patch
    found = core.find_overlaps(tris, tolerance, angle, min(min_area * 1e-3, 1e-7), opposite)
    who = np.searchsorted(start, found["pairs"], "right") - 1
    if not inside_one:
        keep = who[:, 0] != who[:, 1]
        found, who = {k: v[keep] for k, v in found.items()}, who[keep]
    groups = defaultdict(list)
    for k, (i, j) in enumerate(who):
        ti, tj = found["pairs"][k] - start[[i, j]]
        pair = tuple(sorted(((int(i), int(pieces[i].label[ti])), (int(j), int(pieces[j].label[tj])))))
        if pair[0] != pair[1]:
            groups[pair].append(k)
    hits, patches = [], {}
    for pair, ks in groups.items():
        area = float(found["area"][ks].sum())
        if area < min_area:
            continue
        for i, label in pair:
            if (i, label) not in patches:
                patches[i, label] = pieces[i].patch(label)
        middle = ks[int(found["area"][ks].argmax())]  # a point that surely lies in the overlap
        first = patches[pair[0]]
        hits.append(Hit(pieces[pair[0][0]].name, pieces[pair[1][0]].name, area, float(found["gap"][ks].max()),
                        tuple(map(float, found["centre"][middle])), tuple(map(float, first.normal)), pair))
    hits.sort(key=lambda h: (-h.area, h.a, h.b))
    return hits, patches


def scan(context, tolerance=0.0005, angle=0.5, min_area=1e-4, opposite=False, inside_one=True, names=None):
    """All overlapping flat patches of the visible scene, largest first.

    names  a set of object names, or None for every visible object
    """
    pieces = _read(context.evaluated_depsgraph_get(), names)
    return _hits(pieces, tolerance, angle, min_area, opposite, inside_one)[0]


def fix(context, step=0.001, names=None, only=None, **settings):
    """Moves the larger patch of every overlap back by ``step`` metres (more, where several lie in a stack).

    only  a set of indices into the list that scan() returns for the same settings, or None for all
    Returns (number of moved patches, {object name: why it was left alone}).
    """
    pieces = _read(context.evaluated_depsgraph_get(), names)
    hits, patches = _hits(pieces, settings.get("tolerance", 0.0005), settings.get("angle", 0.5),
                          settings.get("min_area", 1e-4), False, settings.get("inside_one", True))
    if only is not None:
        hits = [h for i, h in enumerate(hits) if i in only]
    # a patch that cannot be moved counts as smallest, so its partner moves instead
    skipped, fixed = {}, {}
    for h in hits:
        for key in h.keys:
            why = _why_not(pieces[key[0]])
            if why:
                fixed[key] = why
    size = {k: (-1.0 if k in fixed else p.area) for k, p in patches.items()}
    depth = core.push_depths({h.keys for h in hits}, size)
    moves = defaultdict(list)
    for key, d in depth.items():
        if not d:
            continue
        if key in fixed:  # both sides cannot be moved
            skipped[pieces[key[0]].name] = fixed[key]
            continue
        moves[pieces[key[0]].original].append((key, d))
    moved = 0
    for name, work in moves.items():
        ob = bpy.data.objects[name]
        shift = defaultdict(lambda: np.zeros(3))
        for key, d in work:
            piece, patch = pieces[key[0]], patches[key]
            for v in np.unique(piece.corners[patch.triangles]):
                shift[int(v)] -= patch.normal * d * step
            moved += 1
        back = ob.matrix_world.to_3x3().inverted_safe()
        for v, s in shift.items():
            ob.data.vertices[v].co += back @ Vector(s)
        ob.data.update()
    context.view_layer.update()
    return moved, skipped


def fix_all(context, step=0.001, passes=6, **settings):
    """Repeats fix() with growing steps, because a moved face can meet a third one. Same result as fix()."""
    moved, skipped = fix(context, step=step, **settings)
    for k in range(1, passes):
        if not moved:
            break
        more, skipped = fix(context, step=step * (1 + 0.37 * k), **settings)
        moved += more
        if not more:
            break
    return moved, skipped


def _why_not(piece):
    ob = bpy.data.objects.get(piece.original)
    if piece.instanced:
        return "instance"
    if ob is None or not piece.simple:
        return "modifiers, shape keys or not a mesh"
    if ob.library or ob.data.library or ob.override_library:
        return "linked from another file"
    if ob.data.users > 1:
        return "mesh is shared by several objects"
    if ob.mode != 'OBJECT':
        return "not in Object Mode"
    return None


def view_matrix(hit, distance):
    """Camera-like matrix that looks at a hit from its front."""
    n = Vector(hit.normal)
    return Matrix.Translation(Vector(hit.centre) + n * distance) @ n.to_track_quat('Z', 'Y').to_matrix().to_4x4()
