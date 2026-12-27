"""Finer triangles where two kinds of ground meet far from the road (`core.class_edges`)."""

import numpy as np
import pytest
from scipy.spatial import Delaunay

from mapcreator.core import class_edges


def _plain(step=32.0, n=30):
    g = np.stack(np.meshgrid(np.arange(n) * step, np.arange(n) * step), -1).reshape(-1, 2)
    return g, Delaunay(g).simplices, 40 * np.sin(g[:, 0] / 90) * np.cos(g[:, 1] / 70)


def _wood(xy):  # a round wood in the middle of the plain
    return np.where(np.hypot(*(xy - 465.0).T) < 220.0, "wood", "paddock")


def _area(pts, tri):
    a, b, c = pts[tri[:, 0]], pts[tri[:, 1]], pts[tri[:, 2]]
    return ((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]) / 2


def _edges(tri):
    return np.unique(np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0, return_counts=True)


def test_a_woods_edge_is_as_fine_as_asked_and_the_rest_stays_coarse():
    pts, tri, h = _plain()
    new, fine, came, up = class_edges.refine(pts, tri, _wood, 12.0, h)
    at = new[fine].mean(axis=1)
    longest = np.linalg.norm(new[fine] - new[np.roll(fine, -1, axis=1)], axis=2).max(axis=1)
    beside = np.abs(np.hypot(*(at - 465.0).T) - 220.0) < 1.0
    assert beside.sum() > 50 and longest[beside].max() <= 12.0
    # The wood drawn is the real one, but for a strip a few metres wide.
    for t, p, off in ((tri, pts, 0.02), (fine, new, 0.006)):
        drawn = _area(p, t)[_wood(p[t].mean(axis=1)) == "wood"].sum()
        assert drawn == pytest.approx(np.pi * 220.0**2, rel=off)
    # Away from its edge every triangle is one of those given.
    far = np.abs(np.hypot(*(at - 465.0).T) - 220.0) > 60.0
    assert {tuple(sorted(t)) for t in fine[far]} <= {tuple(sorted(t)) for t in tri}
    assert len(fine) < 4 * len(tri)


def test_the_ground_is_asked_about_each_triangle_once():
    # A long road has two million triangles and takes ten passes, and most of its triangles are long since settled.
    pts, tri, h = _plain()
    asked = []
    class_edges.refine(pts, tri, lambda xy: asked.append(xy) or _wood(xy), 4.0, h)
    every = np.concatenate(asked)
    # The middle one of a triangle's four pieces has the same middle as the triangle.
    assert len(asked) > 6 and len(every) < 1.2 * len(np.unique(every, axis=0))


def test_the_surface_stays_as_it_was_and_no_point_lies_on_a_neighbours_edge():
    pts, tri, h = _plain()
    new, fine, came, up = class_edges.refine(pts, tri, _wood, 12.0, h)
    assert np.array_equal(new[:len(pts)], pts) and np.array_equal(up[:len(pts)], h)
    area = _area(new, fine)
    assert np.ptp(np.sign(area)) == 0  # none turned over
    assert np.allclose(np.bincount(came, np.abs(area), len(tri)), np.abs(_area(pts, tri)))
    # Each new point is on the plane of the triangle its own came from.
    a, b, c = (np.column_stack([pts, h])[tri[came]][:, k] for k in range(3))
    normal = np.cross(b - a, c - a)
    for k in range(3):
        p = np.column_stack([new, up])[fine[:, k]]
        assert np.abs(np.einsum("ij,ij->i", p - a, normal) / np.linalg.norm(normal, axis=1)).max() < 1e-9
    # Every edge inside has a triangle each side, and the outline is the one given.
    edges, sides = _edges(fine)
    before, was = _edges(tri)
    assert np.array_equal(edges[sides == 1], before[was == 1]) and sides.max() == 2


def test_an_edge_another_mesh_may_share_is_left_whole():
    # A long outline through the wood's edge: the triangles on it can't be halved for ever.
    pts, tri, h = _plain()
    new, fine, _, _ = class_edges.refine(pts, tri, lambda xy: np.where(xy[:, 1] < 37.0 * (xy[:, 0] < 470), "a", "b"), 12.0, h)
    edges, sides = _edges(fine)
    before, was = _edges(tri)
    assert len(fine) > len(tri) and np.array_equal(edges[sides == 1], before[was == 1])


def test_one_kind_of_ground_is_left_as_it_is():
    pts, tri, h = _plain()
    new, fine, came, up = class_edges.refine(pts, tri, lambda xy: np.full(len(xy), "a"), 12.0, h)
    assert np.array_equal(new, pts) and np.array_equal(fine, tri) and np.array_equal(came, np.arange(len(tri)))


def _smoothed(pts, tri, h, kind_of=_wood, fixed=None):
    kinds = np.array(["paddock", "town", "wood"])
    code = np.searchsorted(kinds, kind_of(pts[tri].mean(axis=1)))
    fixed = np.zeros(len(tri), bool) if fixed is None else fixed(pts[tri].mean(axis=1))
    return kinds, code, fixed, class_edges.smooth(pts, tri, code, fixed, h)


def _turns(pts, tri, wood):
    """How far the line round the wood turns at its corners on average, in degrees: a row of teeth turns a lot."""
    a, b = np.sort(tri[wood][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1).T
    edges, n = np.unique(np.column_stack([a, b]), axis=0, return_counts=True)
    edges = edges[n == 1]
    out = []
    for p in np.unique(edges):
        q = edges[(edges == p).any(axis=1)]
        if len(q) == 2:
            u, v = (pts[e[e != p][0]] - pts[p] for e in q)
            out.append(180 - np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))
    return float(np.mean(out))


def test_a_woods_edge_is_a_line_and_not_a_row_of_teeth():
    pts, tri, h = _plain(4.0, 233)
    kinds, code, _, (new, fine, came, kind, up) = _smoothed(pts, tri, h)
    wood = kinds[kind] == "wood"
    assert _turns(pts, tri, kinds[code] == "wood") > 30 and _turns(new, fine, wood) < 25
    assert np.abs(_area(new, fine))[wood].sum() == pytest.approx(np.pi * 220.0**2, rel=0.01)
    assert len(fine) < 1.1 * len(tri)


def test_smoothing_keeps_the_surface_and_every_edge_shared():
    pts, tri, h = _plain(16.0, 59)
    _, _, _, (new, fine, came, kind, up) = _smoothed(pts, tri, h)
    area = _area(new, fine)
    assert np.ptp(np.sign(area)) == 0 and np.abs(area).min() > 0.5
    assert np.allclose(np.bincount(came, np.abs(area), len(tri)), np.abs(_area(pts, tri)))
    a, b, c = (np.column_stack([pts, h])[tri[came]][:, k] for k in range(3))
    normal = np.cross(b - a, c - a)
    for k in range(3):
        p = np.column_stack([new, up])[fine[:, k]]
        assert np.abs(np.einsum("ij,ij->i", p - a, normal) / np.linalg.norm(normal, axis=1)).max() < 1e-9
    edges, sides = _edges(fine)
    before, was = _edges(tri)
    assert sides.max() == 2 and {tuple(e) for e in edges[sides == 1]} == {tuple(e) for e in before[was == 1]}


def test_three_kinds_of_ground_can_meet_at_a_point():
    def kind_of(xy):
        return np.where(xy[:, 1] > 465.0, "town", np.where(xy[:, 0] > 465.0, "wood", "paddock"))

    pts, tri, h = _plain(16.0, 59)
    kinds, code, _, (new, fine, came, kind, up) = _smoothed(pts, tri, h, kind_of)
    drawn = np.bincount(kind, np.abs(_area(new, fine)), 3)
    assert drawn == pytest.approx(np.bincount(code, np.abs(_area(pts, tri)), 3), rel=0.02)


def test_ground_that_ends_on_a_line_of_its_own_keeps_it():
    pts, tri, h = _plain(16.0, 59)
    kinds, code, fixed, (new, fine, came, kind, up) = _smoothed(pts, tri, h, fixed=lambda xy: xy[:, 0] < 465.0)
    kept = np.flatnonzero(fixed)
    whole = np.isin(came, kept)
    assert whole.sum() == len(kept) and np.array_equal(kind[whole], code[came[whole]])
    assert (np.bincount(came, minlength=len(tri))[~fixed] > 1).any()


def test_corners_nearly_in_a_row_dont_keep_it_dividing_for_ever(monkeypatch):
    """The Canning Highway's terrain had a triangle 205 m long and 20 cm high, and its build never ended."""
    pts = np.array([[0.0, 0.0], [160.0, 0.2], [205.0, 0.0], [100.0, 90.0], [100.0, -90.0]])
    tri = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 4, 2]])

    def kind_of(xy):
        return (np.floor(xy[:, 0] / 3.0).astype(int) % 2).astype(str)

    monkeypatch.setattr(class_edges, "MOST_PASSES", 1000)
    new, fine, came = class_edges.refine(pts, tri, kind_of, 12.0)
    assert len(fine) < 2000
    assert np.allclose(np.bincount(came, np.abs(_area(new, fine)), len(tri)), np.abs(_area(pts, tri)))
