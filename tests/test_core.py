# SPDX-License-Identifier: GPL-3.0-or-later
"""python -m pytest tests/test_core.py      (numpy only, no Blender)"""

import importlib.util
import pathlib

import numpy as np
import pytest

_path = pathlib.Path(__file__).parents[1] / "coplanar_finder" / "core.py"
_spec = importlib.util.spec_from_file_location("core", _path)
core = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(core)


def quad(x0, y0, x1, y1, z=0.0):
    a, b, c, d = (x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)
    return np.array([[a, b, c], [a, c, d]], float)


def rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def total(*parts, **kw):
    return core.find_overlaps(np.concatenate(parts), **kw)["area"].sum()


def test_overlap_area_is_exact():
    assert total(quad(0, 0, 2, 2), quad(1, 1, 3, 3)) == pytest.approx(1.0)


def test_one_inside_the_other():
    assert total(quad(0, 0, 10, 10), quad(4, 4, 5, 6)) == pytest.approx(2.0)


def test_identical_faces():
    assert total(quad(0, 0, 1, 1), quad(0, 0, 1, 1)) == pytest.approx(1.0)


def test_neighbours_that_only_touch_are_fine():
    assert total(quad(0, 0, 1, 1), quad(1, 0, 2, 1), quad(0, 1, 1, 2)) == 0


@pytest.mark.parametrize("gap,found", [(0.0004, True), (0.0006, False), (-0.0004, True), (-0.0006, False)])
def test_gap(gap, found):
    assert (total(quad(0, 0, 1, 1), quad(0, 0, 1, 1, gap), tolerance=0.0005) > 0) == found


def test_opposite_faces_only_on_request():
    back = quad(0, 0, 1, 1)[:, ::-1]
    assert total(quad(0, 0, 1, 1), back) == 0
    assert total(quad(0, 0, 1, 1), back, opposite=True) == pytest.approx(1.0)


def test_crossing_walls_are_not_reported():
    wall = quad(0, 0, 1, 1)[:, :, [0, 2, 1]]
    assert total(quad(0, 0, 1, 1), wall, opposite=True) == 0


def test_any_direction_and_far_from_the_middle():
    rng = np.random.default_rng(1)
    for _ in range(300):
        r, move = rotation(rng), rng.uniform(-500, 500, 3)
        for opposite in (False, True):
            both = np.concatenate([quad(0, 0, 2, 2), quad(1, 1, 3, 3)]) @ r.T + move
            assert core.find_overlaps(both, opposite=opposite)["area"].sum() == pytest.approx(1.0, rel=1e-6)


def test_directions_at_the_change_of_sign():
    rng = np.random.default_rng(2)
    for axis in ((1, 1, 0), (1, -1, 0), (1, 1, 1), (0, 1, -1), (1, 1, -1)):
        n = np.array(axis, float) / np.linalg.norm(axis)
        u = np.cross(n, (0.3, 0.5, 0.9))
        u /= np.linalg.norm(u)
        frame = np.stack([u, np.cross(n, u), n])
        for _ in range(20):
            tilt = quad(0, 0, 1, 1) @ (frame + rng.normal(size=(3, 3)) * 1e-6)
            assert total(quad(0, 0, 1, 1) @ frame, tilt[:, ::-1], opposite=True) == pytest.approx(1.0, rel=1e-3)


def test_same_as_slow_comparison():
    """random triangles in a few planes: the fast search finds what comparing everything finds"""
    rng = np.random.default_rng(3)
    planes = [(rotation(rng), rng.uniform(-3, 3, 3)) for _ in range(4)]
    tris = []
    for _ in range(400):
        r, move = planes[rng.integers(4)]
        flat = np.zeros((3, 3))
        flat[:, :2] = rng.uniform(-2, 2, 2) + rng.uniform(-1, 1, (3, 2))
        tris.append(flat @ r.T + move)
    tris = np.array(tris)
    fast = core.find_overlaps(tris, opposite=True)
    old, core._LEAF = core._LEAF, 10**9
    slow = core.find_overlaps(tris, opposite=True)
    core._LEAF = old
    assert len(fast["pairs"]) > 1000
    assert (fast["pairs"] == slow["pairs"]).all()
    # and the area agrees with counting random points
    for k in rng.integers(0, len(fast["pairs"]), 12):
        a, b = tris[fast["pairs"][k]]
        n = np.cross(a[1] - a[0], a[2] - a[0])
        area = np.linalg.norm(n) / 2
        s = np.sort(rng.random((40000, 2)), 1)
        w = np.stack([s[:, 0], s[:, 1] - s[:, 0], 1 - s[:, 1]], 1)
        p = w @ a
        side = [np.einsum("ij,j->i", np.cross(b[(e + 1) % 3] - b[e], p - b[e]), n) for e in range(3)]
        inside = np.all([x >= 0 for x in side], 0) | np.all([x <= 0 for x in side], 0)
        assert inside.mean() * area == pytest.approx(fast["area"][k], abs=0.02 * area + 1e-3)


def test_broken_triangles_do_no_harm():
    zero = np.zeros((3, 3, 3))
    assert total(quad(0, 0, 1, 1), zero, quad(0, 0, 1, 1)) == pytest.approx(1.0)
    assert len(core.find_overlaps(np.zeros((0, 3, 3)))["pairs"]) == 0


def test_flat_patches_of_a_box_and_a_strip():
    corners = np.array([[0, 1, 2], [0, 2, 3], [0, 4, 5], [0, 5, 1]])
    p = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1)], float)
    label = core.flat_patches(corners, p[corners])
    assert label[0] == label[1] and label[2] == label[3] and label[0] != label[2]
    n = 3000
    p = np.array([(i // 2, i % 2, 0) for i in range(n + 2)], float)
    corners = np.array([(i, i + 1, i + 2) if i % 2 else (i, i + 2, i + 1) for i in range(n)])
    assert (core.flat_patches(corners, p[corners]) == 0).all()


def test_depths_small_stays():
    depth = core.push_depths({("a", "b"), ("b", "c"), ("a", "c")}, dict(a=1.0, b=5.0, c=3.0))
    assert depth == dict(a=0, c=1, b=2)
