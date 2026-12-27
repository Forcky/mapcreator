"""The checks for faults nobody would report (`scripts/check_track.py`), on a made-up straight road."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from mapcreator.core import kn5

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("check_track", ROOT / "scripts" / "check_track.py")
check_track = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_track)

HALF = 3.0


def quad(x0, x1, z0, z1, y=0.0, y1=None):
    """A level sheet, or one that goes from `y` at x0 to `y1` at x1."""
    y1 = y if y1 is None else y1
    return np.array([[x0, y, z0], [x1, y1, z0], [x1, y1, z1], [x0, y, z1]], np.float32), np.array([[0, 2, 1], [0, 3, 2]])


def sheet(z0, z1, y=0.0, *, x1=200.0, step=5.0):
    """The same in tiles, as the ground and road are."""
    parts = [quad(x, x + step, z0, z1, y) for x in np.arange(0.0, x1, step)]
    return np.vstack([p for p, _ in parts]), np.vstack([t + 4 * k for k, (_, t) in enumerate(parts)])


def box(x, z, y0, y1, w=0.1):
    p = np.array([[x + a, y, z + b] for y in (y0, y1) for a, b in ((-w, -w), (w, -w), (w, w), (-w, w))], np.float32)
    return p, np.array([[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7], [4, 5, 6], [4, 6, 7]])


def track(root: Path, meshes: dict, *, bridge=(0.0, 0.0)) -> Path:
    """A work folder with a flat road 200 m east from the origin and these meshes: {name: (points, triangles)}."""
    s = np.arange(0.0, 201.0)
    for name in ("02_profile", "03_section", "04_mesh", "05_track/t/extension"):
        (root / name).mkdir(parents=True)
    np.savez(root / "02_profile/centreline.npz", s=s, xy=np.column_stack([s, 0 * s]), z=0 * s,
             bridge=(s >= bridge[0]) & (s < bridge[1]))
    np.savez(root / "03_section/section.npz", s=s, half_left=0 * s + HALF, half_right=0 * s + HALF)
    (root / "04_mesh/scene.json").write_text(json.dumps({"frame": {"e0": 0.0, "n0": 0.0, "h0": 0.0}}), encoding="utf-8")
    all_of = {"1ROAD_000": sheet(-HALF, HALF), "1GRASS_L": sheet(HALF, 60.0), "1GRASS_R": sheet(-60.0, -HALF)} | meshes
    kn5.write(root / "05_track/t/t.kn5", root="t", textures={"a.dds": b"DDS "}, dummies=[],
              materials=[kn5.Kn5Material("m", textures={"txDiffuse": "a.dds"})],
              meshes=[kn5.Kn5Mesh(n, 0, p, np.tile(np.float32([0, 1, 0]), (len(p), 1)), p[:, [0, 2]], t)
                      for n, (p, t) in all_of.items() if t is not None])
    return root


def test_a_plain_road_with_a_post_beside_it_has_no_faults(tmp_path):
    assert check_track.check(track(tmp_path, {"FURNITURE_0": box(50.0, 4.0, -0.3, 1.0)})) == {}


def test_each_fault_is_found_where_it_is(tmp_path):
    faults = check_track.check(track(tmp_path, {
        "1GRASS_OVER": quad(30.0, 40.0, 0.5, HALF + 1.0, 0.2),
        "RAIL_L_001": box(80.0, 2.0, -0.3, 0.7),  # 1 m in from the edge
        "FURNITURE_0": box(120.0, 5.0, 1.0, 2.0),
        "LANDMARK_0": box(150.0, 8.0, -3.0, -1.0)}))
    over = faults.pop("ground_over_road")
    assert {r["line"] for r in over} <= {"left", "right"} and all(30 <= r["s"] <= 40 for r in over)
    assert over[0]["worst"] == pytest.approx(0.2, abs=0.01)
    assert faults.pop("edge_step", None) is None  # 20 cm is a kerb's height
    (rail,) = faults["on_road"].pop("RAIL_L")
    assert rail["s"] == pytest.approx(80, abs=1) and rail["worst"] == pytest.approx(1.1, abs=0.05)
    assert faults.pop("on_road") == {}
    floating, buried = faults.pop("floating"), faults.pop("buried")
    assert set(floating) == {"FURNITURE"} and floating["FURNITURE"]["worst"][0]["worst"] == pytest.approx(1.0)
    assert set(buried) == {"LANDMARK"} and buried["LANDMARK"]["worst"][0]["worst"] == pytest.approx(1.0)
    assert faults == {}


def test_a_hole_a_kink_and_a_tree_in_the_air(tmp_path):
    root = track(tmp_path, {"1ROAD_000": (np.vstack([quad(0, 100, -HALF, HALF)[0], quad(101.2, 104, -HALF, HALF, 0.0, 0.3)[0],
                                                     quad(104, 200, -HALF, HALF, 0.3)[0]]),
                                          np.vstack([quad(0, 1, 0, 1)[1] + 4 * k for k in range(3)]))})
    (root / "05_track/t/extension/trees.txt").write_text(
        "\n".join(f"tree;{x};{0 if x != 60 else 5};{-20};0;1" for x in range(10, 100, 10)), encoding="utf-8")
    faults = check_track.check(root)
    assert any(abs(r["s"] - 100.5) < 1 for r in faults["road_hole"])
    assert any(103 <= r["s"] <= 105 for r in faults["road_kink"])
    assert [(r["s"], r["worst"]) for r in faults["tree_off_ground"]] == [(60.0, 5.0)]


def test_rails_are_a_fault_only_on_the_routes_own_bridge(tmp_path):
    rails = {"RAILWAY_001": quad(99.0, 101.0, -8.0, 8.0, 0.02)}
    assert check_track.check(track(tmp_path / "crossing", rails)) == {}
    on = check_track.check(track(tmp_path / "bridge", rails, bridge=(80.0, 120.0)))
    assert set(on) == {"rails_on_bridge"} and on["rails_on_bridge"]["RAILWAY"][0]["s"] == pytest.approx(100, abs=1.5)


def test_the_ranking_puts_the_commonest_fault_first():
    a = {"road_kink": [{"s": 5.0, "worst": 0.1}], "floating": {"SIGNAL": {"n": 1, "of": 9, "worst": [{"s": 7.0, "worst": 1.0}]}}}
    b = {"floating": {"SIGNAL": {"n": 2, "of": 9, "worst": [{"s": 9.0, "worst": 2.0}]}}, "texture_missing": ["t.kn5: m: a.dds"]}
    assert check_track.ranked({"a": a, "b": b}) == [("floating: SIGNAL", [("b", 2.0, 9.0), ("a", 1.0, 7.0)]),
                                                    ("road_kink", [("a", 0.1, 5.0)]), ("texture_missing", [("b", 0.0, 0.0)])]
