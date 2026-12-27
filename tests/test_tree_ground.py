"""The track stage stands every tree, and its trunk's collider, on the ground as built (`track_stage._tree_ground`): the
scenery stage places them on the height data, while the mesh stage beside it raises and cuts the ground along the road."""

from types import SimpleNamespace

import numpy as np
import pytest

from mapcreator.core import kerbs, scenery
from mapcreator.core.scene import LocalFrame, Mesh, Scene
from mapcreator.pipeline import profile_stage, scenery_stage, section_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir

FRAME = LocalFrame(500.0, 800.0, 90.0)


def ground(name, x0, x1, h0, h1):
    """A strip from easting x0 to x1, rising from h0 to h1."""
    e, n = 500.0 + np.array([x0, x1, x0, x1], float), 800.0 + np.array([-50.0, -50.0, 50.0, 50.0])
    pos = FRAME.to_ac(e, n, np.array([h0, h1, h0, h1], float))
    return Mesh(name, "grass", pos.astype(np.float32), np.tile(np.float32([0, 1, 0]), (4, 1)),
                np.zeros((4, 2), np.float32), np.array([[0, 1, 2], [1, 3, 2]]))


def test_trees_and_their_trunks_stand_on_the_ground_as_built(tmp_path, monkeypatch):
    work = WorkDir(tmp_path)
    e, n = 500.0 + np.array([10.0, 30.0, 45.0, 70.0]), np.full(4, 800.0)
    h = np.full(4, 100.0)  # the height data's ground
    fx = work.stage(scenery_stage.STAGE) / "treefx"
    fx.mkdir(parents=True)
    (fx / "t.bin").write_bytes(b"")
    np.savez(fx / "placement.npz", pos=FRAME.to_ac(e, n, h), model=np.zeros(4, np.int64), size=np.ones(4),
             angle=np.zeros(4), width=np.ones(4), names=np.array(["t"]))
    trunks = scenery.trunk_colliders(np.column_stack([e, n]), h, np.full(4, 0.2), np.zeros(4), np.zeros(4), FRAME)
    # A fill's batter 8 m up falling to the height data's ground, a footpath, a road (which no tree stands on), nothing.
    built = Scene(FRAME, [ground("1GRASS_T000", 0, 20, 108.0, 104.0), ground(f"{kerbs.FOOTWAY}000A", 20, 40, 100.3, 100.3),
                          ground("1ROAD_000", 40, 60, 99.0, 99.0)])
    scenes = [built, Scene(FRAME, trunks)]
    top = track_stage._tree_ground(work, built)
    track_stage._stand_trunks(scenes, top)
    ext = tmp_path / "ext"
    ext.mkdir()
    assert track_stage._write_tree_fx(work, ext, ground=top)[1] == 4
    listed = [line for line in (ext / "trees" / "trees.txt").read_text().splitlines() if line.startswith("tree")]
    at = [float(line.split("pos=")[1].split(",")[1].split(";")[0]) + FRAME.h0 for line in listed]
    assert at == pytest.approx([106.0, 100.3, 100.0, 100.0], abs=0.02)
    # The lighter trees are the same trees less some away from the road, with other model files, drawn here: the scenery
    # stage knows only one kind. The road is 5 m wide along the first tree, and the last two are 2 m apart.
    p = dict(np.load(fx / "placement.npz"))
    p["pos"][2] = FRAME.to_ac(np.array([568.0]), np.array([800.0]), np.array([100.0]))[0]
    p["size"] = np.array([1, 1, 0.9, 1.0])
    np.savez(fx / "placement.npz", **p)
    monkeypatch.setattr(track_stage.drawn_once, "tree", lambda settings, name, lighter: SimpleNamespace(
        name=name, box=(10.0, 3.0), data=f"{name} {lighter}".encode()))
    np.savez(work.stage(profile_stage.STAGE) / "centreline.npz", xy=np.array([[510.0, 700.0], [510.0, 800.0], [510.0, 900.0]]),
             heading=np.full(3, np.pi / 2))
    np.savez(work.stage(section_stage.STAGE) / "section.npz", half_left=np.full(3, 2.5), half_right=np.full(3, 2.5))
    light = tmp_path / "light"
    light.mkdir()
    assert track_stage._write_tree_fx(work, light, scene=built, ground=top, lighter=True)[1] == 3
    lines = [line for line in (light / "trees" / "trees.txt").read_text().splitlines() if line.startswith("tree")]
    assert lines == [listed[0], listed[1], listed[3]]
    assert (ext / "trees" / "t.bin").read_bytes() == b"" and (light / "trees" / "t.bin").read_bytes() == b"t True"
    pos = scenes[1].meshes[0].positions.reshape(4, 2 * scenery.TRUNK_SIDES, 3)
    assert pos[:, :, 1].min(axis=1) + FRAME.h0 == pytest.approx(np.array(at) + scenery.TRUNK_COLLIDER[0], abs=0.02)


def test_a_track_without_trees_has_no_ground_to_look_up(tmp_path):
    scenes = [Scene(FRAME, [ground("1GRASS_T000", 0, 20, 100.0, 100.0)])]
    assert track_stage._tree_ground(WorkDir(tmp_path), scenes[0]) is None
    track_stage._stand_trunks(scenes, None)
