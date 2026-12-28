# SPDX-License-Identifier: GPL-3.0-or-later
"""Geometry of Coplanar Finder. Only numpy is needed, so it can be tested without Blender.

Input is a triangle soup: ``tris`` with shape (n, 3, 3) in metres.
"""

from __future__ import annotations

import numpy as np

_LEAF = 300  # boxes per group that are compared directly


def triangle_planes(tris):
    """Unit normals and areas of all triangles. Degenerate ones get area 0."""
    c = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(c, axis=1)
    normals = np.divide(c, length[:, None], out=np.zeros_like(c), where=length[:, None] > 1e-14)
    return normals, length * 0.5


def _unique_pairs(a, b, n):
    """Sorted pairs without repeats; a single number per pair sorts much faster than rows."""
    return np.stack(np.divmod(np.unique(a.astype(np.int64) * n + b), n), 1)


def _box_pairs(lo, hi):
    """Index pairs (i < j) of all boxes that touch, found by halving the set again and again."""
    found = []
    stack = [np.arange(len(lo))]
    while stack:
        ids = stack.pop()
        if len(ids) < 2:
            continue
        if len(ids) > _LEAF:
            mid = (lo[ids] + hi[ids]) * 0.5
            best = None
            for axis in range(3):
                cut = np.median(mid[:, axis])
                left, right = lo[ids, axis] <= cut, hi[ids, axis] >= cut
                worst = max(left.sum(), right.sum())
                if best is None or worst < best[0]:
                    best = (worst, left, right)
            if best[0] <= 0.85 * len(ids):
                stack.append(ids[best[1]])
                stack.append(ids[best[2]])
                continue
        ids = np.sort(ids)
        for start in range(0, len(ids), 512):  # blocks keep the memory small
            a = ids[start:start + 512]
            hit = np.ones((len(a), len(ids)), bool)
            for axis in range(3):
                hit &= lo[a, axis][:, None] <= hi[ids, axis][None]
                hit &= hi[a, axis][:, None] >= lo[ids, axis][None]
            i, j = np.nonzero(hit)
            i, j = a[i], ids[j]
            keep = i < j
            found.append(np.stack([i[keep], j[keep]], 1))
    if not found:
        return np.empty((0, 2), np.int64)
    found = np.concatenate(found)
    return _unique_pairs(found[:, 0], found[:, 1], len(lo))


def _clip_areas(a, b):
    """Area and centre of the overlap of 2D triangle pairs, shapes (m, 3, 2), any winding."""
    m = len(a)
    if m == 0:
        return np.zeros(0), np.zeros((0, 2))

    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    flip = cross(b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]) < 0
    b = b.copy()
    b[flip] = b[flip][:, ::-1]
    # Sutherland-Hodgman on all pairs together: a polygon holds up to 6 corners here
    poly = np.zeros((m, 8, 2))
    poly[:, :3] = a
    count = np.full(m, 3)
    row = np.arange(m)
    for k in range(3):
        p, d = b[:, k], b[:, (k + 1) % 3] - b[:, k]
        new, n_new = np.zeros((m, 8, 2)), np.zeros(m, int)
        for s in range(int(count.max(initial=0))):
            live = s < count
            cur = poly[row, np.minimum(s, 7)]
            nxt = poly[row, np.where(s + 1 < count, s + 1, 0)]
            dc, dn = cross(d, cur - p), cross(d, nxt - p)
            inside = live & (dc >= 0)
            r = row[inside]
            new[r, n_new[r]] = cur[r]
            n_new[r] += 1
            r = row[live & ((dc >= 0) != (dn >= 0))]
            t = (dc[r] / (dc[r] - dn[r]))[:, None]
            new[r, n_new[r]] = cur[r] + t * (nxt[r] - cur[r])
            n_new[r] += 1
        poly, count = new, n_new
    area, centre = np.zeros(m), np.zeros((m, 2))
    base = poly[:, 0]
    for s in range(1, 7):
        w = np.where(s + 1 < count, cross(poly[:, s] - base, poly[:, s + 1] - base) * 0.5, 0.0)
        area += w
        centre += w[:, None] * (poly[:, s] + poly[:, s + 1] - 2 * base) / 3
    centre = base + np.divide(centre, area[:, None], out=np.zeros_like(centre), where=np.abs(area[:, None]) > 1e-18)
    return np.abs(area), centre


def find_overlaps(tris, tolerance=0.0005, angle=0.5, min_area=1e-6, opposite=False):
    """Find triangle pairs that lie in (nearly) one plane and cover each other.

    tolerance  largest gap between the two surfaces, metres
    angle      largest angle between the two surfaces, degrees
    min_area   overlaps of a pair smaller than this are ignored, square metres
    opposite   also report surfaces that face opposite ways

    Returns a dict of arrays: ``pairs`` (m, 2), ``area``, ``gap``, ``centre`` (m, 3).
    """
    tris = np.asarray(tris, np.float64)
    empty = dict(pairs=np.empty((0, 2), np.int64), area=np.zeros(0), gap=np.zeros(0), centre=np.zeros((0, 3)))
    if len(tris) < 2:
        return empty
    normals, areas = triangle_planes(tris)
    good = np.nonzero((areas > 0) & np.isfinite(areas))[0]
    if len(good) < 2:
        return empty
    pairs = []
    limit = np.cos(np.radians(angle))
    # Triangles are sorted into rough directions; every group also takes its near neighbours,
    # so no pair is lost at a border between two groups.
    direction = normals[good]
    if opposite:  # one sign for both sides
        first = np.take_along_axis(direction, np.abs(direction).argmax(1)[:, None], 1)
        direction = direction * np.sign(first)
    # Cells are centred on the axes, because most faces of a scene look along one.
    size, reach = 0.25, 2 * np.sin(np.radians(angle) / 2) + 1e-9
    cells = []
    for shift in np.ndindex(2, 2, 2):
        cells.append(np.floor((direction + (np.array(shift) * 2 - 1) * reach) / size + 0.5).astype(np.int64))
    keys = np.concatenate(cells)
    owner = np.tile(np.arange(len(good)), len(cells))
    if opposite:  # directions close to the change of sign belong to both ends
        keys, owner = np.concatenate([keys, -keys]), np.concatenate([owner, owner])
    code = (keys[:, 0] + 16) * 4096 + (keys[:, 1] + 16) * 64 + keys[:, 2] + 16
    code, owner = _unique_pairs(code, owner, len(good)).T
    lo, hi = tris[good].min(1) - tolerance, tris[good].max(1) + tolerance
    for ids in np.split(owner, np.nonzero(np.diff(code))[0] + 1):
        local = _box_pairs(lo[ids], hi[ids])
        if not len(local):
            continue
        i, j = ids[local[:, 0]], ids[local[:, 1]]
        dot = np.einsum("ij,ij->i", direction[i], direction[j])
        keep = (np.abs(dot) if opposite else dot) >= limit
        pairs.append(np.stack([i[keep], j[keep]], 1))
    if not pairs:
        return empty
    pairs = np.sort(np.concatenate(pairs), axis=1)
    pairs = good[_unique_pairs(pairs[:, 0], pairs[:, 1], len(good))]
    out = [[], [], [], []]
    for start in range(0, len(pairs), 200_000):
        p = pairs[start:start + 200_000]
        # the larger triangle gives the plane in which both are laid flat
        big = np.where((areas[p[:, 0]] >= areas[p[:, 1]]), p[:, 0], p[:, 1])
        small = p.sum(1) - big
        n, origin = normals[big], tris[big, 0]
        height = np.einsum("mij,mj->mi", tris[small] - origin[:, None], n)
        near = (height.min(1) <= tolerance) & (height.max(1) >= -tolerance)
        p, big, small, n, origin = p[near], big[near], small[near], n[near], origin[near]
        if not len(p):
            continue
        u = tris[big, 1] - origin
        u /= np.linalg.norm(u, axis=1)[:, None]
        v = np.cross(n, u)
        axes = np.stack([u, v], 2)
        area, mid = _clip_areas(np.einsum("mij,mjk->mik", tris[small] - origin[:, None], axes),
                                np.einsum("mij,mjk->mik", tris[big] - origin[:, None], axes))
        centre = origin + mid[:, :1] * u + mid[:, 1:] * v
        # how far the smaller triangle lies above the plane, at the middle of the overlap
        ns = normals[small]
        gap = np.einsum("ij,ij->i", tris[small, 0] - centre, ns) / np.einsum("ij,ij->i", n, ns)
        keep = (area >= min_area) & (np.abs(gap) <= tolerance)
        for store, value in zip(out, (p, area, np.abs(gap), centre)):
            store.append(value[keep])
    if not out[0]:
        return empty
    return dict(zip(("pairs", "area", "gap", "centre"), (np.concatenate(o) for o in out)))


def flat_patches(corners, tris, angle=0.1):
    """Number the flat patches of one mesh.

    corners  (n, 3) vertex numbers of every triangle
    Triangles belong to one patch when they share an edge and face the same way.
    """
    n = len(corners)
    label = np.arange(n)
    if n < 2:
        return label
    normals, areas = triangle_planes(np.asarray(tris, np.float64))
    edges = np.sort(np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]]), axis=1)
    owner = np.tile(np.arange(n), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    same = np.nonzero((edges[1:] == edges[:-1]).all(1))[0]
    a, b = owner[same], owner[same + 1]
    flat = np.einsum("ij,ij->i", normals[a], normals[b]) >= np.cos(np.radians(angle))
    # triangles without area join whatever they touch
    flat |= (areas[a] == 0) | (areas[b] == 0)
    a, b = a[flat], b[flat]
    while len(a):
        la, lb = label[a], label[b]
        low = np.minimum(la, lb)
        new = label.copy()
        np.minimum.at(new, la, low)
        np.minimum.at(new, lb, low)
        while True:
            jump = new[new]
            if (jump == new).all():
                break
            new = jump
        if (new == label).all():
            break
        label = new
    return label


def push_depths(links, area):
    """How many steps every patch has to go back: the smallest stays, larger ones go behind it.

    links  set of (patch, patch) that overlap; area  dict patch -> area
    """
    smaller = {}
    for a, b in links:
        if a == b:
            continue
        s, l = sorted((a, b), key=lambda k: (round(area[k], 9), k))
        smaller.setdefault(l, set()).add(s)
        smaller.setdefault(s, set())
    depth = {}
    for k in sorted(smaller, key=lambda k: (round(area[k], 9), k)):
        depth[k] = 1 + max((depth[s] for s in smaller[k]), default=-1)
    return depth
