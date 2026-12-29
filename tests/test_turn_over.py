"""A finished track turned over, left for right (`core.turn_over`)."""

import json
import re

import numpy as np
import pytest
from PIL import Image

from mapcreator.core import ai_line, kn5, turn_over

MAP = "[PARAMETERS]\nWIDTH=1000\nHEIGHT=500\nMARGIN=20\nSCALE_FACTOR=2.5\nX_OFFSET=300.0000\nZ_OFFSET=100.0000\n"
TREES = "configure: size variance = 1, 1\ntree: oak.bin; pos=-10.50, 3.25, -7.00; angle = 90; size = 0.9; width = 1.1\n"
CAMERAS = "[CAMERA_0]\nPOSITION=12.5000 ,1.0000 ,-3.0000\nFORWARD=-0.6000 ,0.0000 ,0.8000\nUP=0.0000 ,1.0000 ,0.0000\n"


@pytest.fixture
def track(tmp_path):
    folder = tmp_path / "hill"
    for sub in ("data", "ai", "extension/trees", "ui"):
        (folder / sub).mkdir(parents=True)
    pos = np.array([[10, 0, 0], [12, 0, 0], [10, 0, 5], [12, 1, 5]], dtype=np.float32)
    nrm = np.tile([0.6, 0.8, 0], (4, 1)).astype(np.float32)
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
    mesh = kn5.Kn5Mesh("1ROAD_000", 0, pos, nrm, uv, np.array([[0, 2, 1], [1, 2, 3]]))
    gates = [kn5.Kn5Dummy(name, kn5.dummy_matrix([x, 1, 0], forward=[0.6, 0, 0.8]))
             for name, x in (("AC_TIME_0_L", 9.0), ("AC_TIME_0_R", 14.0), ("AC_START_0", 11.0))]
    kn5.write(folder / "hill.kn5", root="hill", textures={"a.dds": b"DDS fake"}, materials=[
        kn5.Kn5Material("road", properties={"ksAmbient": 0.4}, textures={"txDiffuse": "a.dds"})], meshes=[mesh], dummies=gates)
    n = 20
    line = ai_line.AiLine(np.column_stack([np.arange(n) + 5.0, np.zeros(n), np.zeros(n)]), np.arange(n, dtype=float),
                          np.tile(np.arange(1.0, 19.0), (n, 1)))
    ai_line.write(folder / "ai" / "fast_lane.ai", line)
    picture = Image.new("RGBA", (8, 4), (0, 0, 0, 0))
    picture.putpixel((1, 2), (255, 255, 255, 255))
    picture.save(folder / "map.png")
    (folder / "data" / "map.ini").write_text(MAP)
    (folder / "data" / "cameras.ini").write_text(CAMERAS)
    (folder / "extension" / "trees" / "trees.txt").write_text(TREES)
    (folder / "road_guide.json").write_text(json.dumps({"line": [[1.5, 2.0, 0.1], [0.0, 3.0, 0.2]], "title": "Left Hill"}))
    (folder / "centreline.geojson").write_text(json.dumps({"features": [
        {"geometry": {"coordinates": [8.5, 46.6]}, "properties": {"side": "left", "superelevation": [-0.02, 0.0, 0.03]}}]}))
    return folder


def _corner(v, tri):
    a, b, c = v["pos"][tri]
    return np.cross(b - a, c - a)


def test_a_model_keeps_its_shape_and_faces_the_driver(track):
    before = kn5.read(track / "hill.kn5")
    turn_over.track(track)
    after = kn5.read(track / "hill.kn5")
    a, b = before["nodes"][1], after["nodes"][1]
    for part in ("pos", "normal", "tangent"):
        assert b["vertices"][part] == pytest.approx(a["vertices"][part] * [-1, 1, 1])
    assert np.array_equal(a["vertices"]["uv"], b["vertices"]["uv"])
    for old, new in zip(a["indices"].reshape(-1, 3), b["indices"].reshape(-1, 3)):
        assert sorted(old) == sorted(new)
        assert _corner(b["vertices"], new) == pytest.approx(_corner(a["vertices"], old) * [-1, 1, 1])
    assert after["textures"] == before["textures"] and after["materials"] == before["materials"]


def test_a_timing_gate_keeps_its_left_on_the_drivers_left(track):
    turn_over.track(track)
    found = {n["name"]: n["matrix"] for n in kn5.read(track / "hill.kn5")["nodes"] if n["class"] == 1}
    left, right = found["AC_TIME_0_L"], found["AC_TIME_0_R"]
    assert left[3, 0] == -14.0 and right[3, 0] == -9.0  # they've changed places, and the names with them
    for name in ("AC_TIME_0_L", "AC_START_0"):
        turn = found[name][:3, :3]
        assert np.linalg.det(turn) == pytest.approx(1.0) and turn[2] == pytest.approx([-0.6, 0, 0.8])


def test_a_line_changes_its_sides_and_which_way_it_turns(track):
    turn_over.track(track)
    line = ai_line.read(track / "ai" / "fast_lane.ai")
    assert line.pos[:, 0] == pytest.approx(-(np.arange(20) + 5.0)) and line.length == pytest.approx(np.arange(20))
    was = np.arange(1.0, 19.0)
    assert line.extra[0, [5, 6]] == pytest.approx(was[[6, 5]]) and line.extra[0, [8, 9, 13]] == pytest.approx(-was[[8, 9, 13]])
    rest = [i for i in range(18) if i not in (5, 6, 8, 9, 13)]
    assert line.extra[0, rest] == pytest.approx(was[rest])


def test_a_place_on_the_map_is_the_same_place_on_it_turned_over(track):
    turn_over.track(track)
    said = float(re.search(r"X_OFFSET=(\S+)", (track / "data" / "map.ini").read_text())[1])
    x = 40.0  # east, so 40 west once it's turned over
    assert (-x + said) / 2.5 == pytest.approx(1000 - (x + 300.0) / 2.5)
    with Image.open(track / "map.png") as picture:
        assert picture.getpixel((6, 2))[3] == 255 and picture.getpixel((1, 2))[3] == 0


def test_trees_cameras_the_guide_and_the_lists(track):
    turn_over.track(track)
    assert "pos=10.50, 3.25, -7.00; angle = 270; size = 0.9" in (track / "extension" / "trees" / "trees.txt").read_text()
    cameras = (track / "data" / "cameras.ini").read_text()
    assert "POSITION=-12.5000 ,1.0000 ,-3.0000\nFORWARD=0.6000 ,0.0000 ,0.8000\nUP=0.0000 ,1.0000" in cameras
    guide = json.loads((track / "road_guide.json").read_text())
    assert guide == {"line": [[-1.5, 2.0, 0.1], [0.0, 3.0, 0.2]], "title": "Left Hill"}
    kerb, = json.loads((track / "centreline.geojson").read_text())["features"]
    assert kerb["properties"] == {"side": "right", "superelevation": [0.02, 0.0, -0.03]}
    assert kerb["geometry"]["coordinates"] == [8.5, 46.6]


def test_twice_changes_nothing_and_the_check_reads_it_as_it_was_built(track):
    def read():
        return {p.relative_to(track).as_posix(): p.read_bytes() for p in sorted(track.rglob("*")) if p.is_file() and p.suffix != ".png"}

    built = read()
    turn_over.track(track)
    turned = read()
    assert all(turned[name] != built[name] for name in built)
    with turn_over.as_built(track, right=True) as folder:
        assert folder != track and folder.name == track.name
        assert (folder / "hill.kn5").read_bytes() == built["hill.kn5"]
        assert (folder / "data" / "map.ini").read_bytes() == built["data/map.ini"]
    assert not folder.exists() and read() == turned
    with turn_over.as_built(track, right=False) as folder:
        assert folder == track
    turn_over.track(track)
    again = read()
    assert {n: json.loads(b) if n.endswith("json") else b for n, b in again.items()} == {
        n: json.loads(b) if n.endswith("json") else b for n, b in built.items()}


def test_a_file_that_isnt_a_model_is_refused():
    with pytest.raises(ValueError, match="KN5"):
        turn_over.model(b"not a model")
