"""The rally stage boards at the timing gates (`core.stage_boards`, the forestry tracks research's phase 3): where each
board goes from its layout's own gates, moving out of a mouth or left out, a short stage's warning, the atlas, the
meshes standing off the road on both sides, and each layout's KN5 holding its own set (the track stage and the
validator)."""

import json

import numpy as np
import pytest

from mapcreator import regions
from mapcreator.core import ai_line, kn5, mesh, stage_boards, validate
from mapcreator.core import centreline as cl
from mapcreator.core import profile as pf
from mapcreator.core import section as sec
from mapcreator.core.layout import (AI_END_SHORT_M, GATE_FROM_END_M, RoadModel, finish_distance,
                                    gate_distances, layouts_for, logic_dummies)
from mapcreator.core.scene import Scene
from mapcreator.pipeline import mesh_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir

KINDS = list(stage_boards.KINDS)


def spots_by_kind(spots):
    return {s.kind: s for s in spots}


# -- where -------------------------------------------------------------------------------------------------------------

def test_a_long_stage_gets_all_five_boards_at_their_distances_from_the_gates():
    length = 3000.0
    start, finish = GATE_FROM_END_M, finish_distance(length)
    got = spots_by_kind(stage_boards.plan(length, start, finish))
    assert list(got) == KINDS
    assert got["start"].d_m == start
    assert got["control_end"].d_m == start + 25.0  # MA 7.02 5.1(a)
    assert got["finish_warning"].d_m == finish - 100.0  # MA 7.02 5.2(b)
    assert got["finish"].d_m == finish
    # 150 m into the 250 m run-off would pass where the AI stops (100 m from the end): half the run-off instead.
    assert got["stop"].d_m == finish + 125.0
    assert got["stop"].d_m <= length - stage_boards.AI_STOPPED_FROM_END_M
    assert all(s.shift_m == 0.0 and s.left_out is None for s in got.values())


def test_wide_signs_keep_off_the_stretches_where_a_board_would_hide_them():
    length = 3233.0  # Elimbah's: its STOP board stood at 3,108 m, 9 m before a sign with the towns ahead
    off = stage_boards.keeps_wide_signs_off(length)

    def clear(d):
        return not any(a <= d <= b for a, b in off)

    assert not clear(3117.0) and clear(3080.0) and not clear(3200.0)
    boards = stage_boards.plan(length, GATE_FROM_END_M, finish_distance(length))
    assert not any(clear(b.planned_m + m) for b in boards for m in (-19.0, 0.0, 44.0))
    assert clear(length / 2) and clear(10.0) and clear(finish_distance(length) - 30.0)
    # With the start gate as far in as the most cars need.
    assert off[0][1] == pytest.approx(50.0 + 96.0 + stage_boards.CONTROL_END_AFTER_M + stage_boards.WIDE_SIGN_PAST_M)


def test_the_boards_follow_gates_that_moved_out_of_a_mouth():
    length = 2000.0
    start, finish = 46.5, finish_distance(length) + 12.0
    got = spots_by_kind(stage_boards.plan(length, start, finish))
    assert got["start"].d_m == 46.5 and got["control_end"].d_m == 71.5
    assert got["finish"].d_m == finish and got["finish_warning"].d_m == finish - 100.0


def test_a_board_due_in_a_side_road_s_mouth_moves_to_the_nearest_clear_place():
    length = 3000.0
    start, finish = GATE_FROM_END_M, finish_distance(length)
    warn = finish - 100.0
    avoid = [(warn - 4.0, warn + 9.0, "side_road")]
    got = spots_by_kind(stage_boards.plan(length, start, finish, avoid))["finish_warning"]
    assert got.d_m == warn - 4.0 - stage_boards.CLEAR_M and got.shift_m == pytest.approx(-4.5)
    assert got.record()["shift_m"] == -4.5


def test_a_board_with_nowhere_clear_within_its_shift_is_left_out_with_the_reason():
    length = 3000.0
    start, finish = GATE_FROM_END_M, finish_distance(length)
    end = start + 25.0
    avoid = [(end - 30.0, end + 30.0, "bridge")]
    got = spots_by_kind(stage_boards.plan(length, start, finish, avoid))
    assert got["control_end"].d_m is None and got["control_end"].left_out == "bridge"
    assert got["control_end"].record() == {"kind": "control_end", "label": "End of Control Zone",
                                           "planned_m": end, "left_out": "bridge"}
    # The same bridge reaches over the start gate's place: that board moves back off it.
    assert got["start"].d_m == end - 30.0 - stage_boards.CLEAR_M and got["start"].shift_m == pytest.approx(-5.5)
    assert got["finish"].d_m == finish  # and nothing else moves


def test_the_boards_stay_in_driving_order_and_apart():
    length = 3000.0
    start, finish = GATE_FROM_END_M, finish_distance(length)
    # The start board pushed forward by a mouth would crowd the end of the control zone: that moves on too.
    avoid = [(start - 15.0, start + 18.0, "side_road")]
    got = [s for s in stage_boards.plan(length, start, finish, avoid) if s.d_m is not None]
    d = [s.d_m for s in got]
    assert d == sorted(d) and min(np.diff(d)) >= stage_boards.MIN_GAP_M


def test_a_short_stage_leaves_the_warning_out_rather_than_crowd_the_start():
    # 200 m: the finish 50 m from the end, 100 m after the start; the warning would stand on the start gate.
    length = 200.0
    start, finish = GATE_FROM_END_M, finish_distance(length)
    got = spots_by_kind(stage_boards.plan(length, start, finish))
    assert got["finish_warning"].d_m is None and got["finish_warning"].left_out == "too_near_start"
    assert got["start"].d_m == start and got["finish"].d_m == finish
    # Half the 50 m run-off; there's no room before where the AI stops, so it only keeps off the end wall.
    assert got["stop"].d_m == finish + 25.0 <= length - stage_boards.END_CLEAR_M


@pytest.mark.parametrize("length, kept", [(249.0, False), (251.0, True)])
def test_the_warning_needs_50_m_after_the_start(length, kept):
    start, finish = GATE_FROM_END_M, finish_distance(length)
    got = spots_by_kind(stage_boards.plan(length, start, finish))["finish_warning"]
    assert (got.d_m is not None) == kept
    if kept:
        assert got.d_m >= start + stage_boards.WARNING_MIN_AFTER_START_M


def test_padded_intervals_keep_boards_further_off_bridges_and_tunnels():
    assert stage_boards.padded([(100.0, 140.0)], "bridge") == [(97.0, 143.0, "bridge")]
    assert stage_boards.padded([(100.0, 140.0)], "side_road") == [(100.0, 140.0, "side_road")]


# -- the faces ---------------------------------------------------------------------------------------------------------

def test_the_atlas_draws_each_board_in_its_colours():
    img = np.asarray(stage_boards.atlas()).astype(int)
    assert img.shape == (512, 1024, 3)

    def cell(kind):
        i, j = stage_boards.CELLS[kind]
        c = stage_boards.CELL_PX
        return img[j * c:(j + 1) * c, i * c:(i + 1) * c].reshape(-1, 3)

    def share(px, colour, tol=12):
        return float((np.abs(px - np.array(colour)).max(axis=1) <= tol).mean())

    assert share(cell("start"), stage_boards.RED) > 0.4
    assert share(cell("finish"), stage_boards.RED) > 0.4
    assert share(cell("stop"), stage_boards.RED) > 0.5 and share(cell("stop"), stage_boards.WHITE) > 0.05
    assert share(cell("finish_warning"), stage_boards.YELLOW) > 0.4
    # The chequered flags: black and white squares on the warning and the finish, none on the start's plain flag.
    for kind in ("finish_warning", "finish"):
        assert share(cell(kind), stage_boards.BLACK) > 0.08 and share(cell(kind), stage_boards.WHITE) > 0.04
    beige, black = share(cell("control_end"), stage_boards.BEIGE), share(cell("control_end"), stage_boards.BLACK)
    assert beige > 0.4 and 0.2 < black < 0.5  # three black stripes across the beige
    # Every face keeps off pure white: a retroreflective face square to the beam clips at night.
    faces = np.concatenate([cell(k) for k in KINDS])
    assert faces.max() <= 240


def test_the_materials_take_the_closure_signs_values_by_day_and_at_night():
    mats = stage_boards.materials()
    assert set(mats) == {stage_boards.MATERIAL, stage_boards.RETRO_MATERIAL, stage_boards.RED_RETRO_MATERIAL}
    assert all(m.texture == stage_boards.TEXTURE for m in mats.values())
    assert all(m.properties["ksSpecular"] == 0.0 for m in mats.values())
    assert mats[stage_boards.RETRO_MATERIAL].night_diffuse == 0.9 and mats[stage_boards.MATERIAL].night_diffuse == 0.35
    # The red faces come down at night as the plain material does: at 0.9 they read pale pink (15 Dec).
    assert mats[stage_boards.RED_RETRO_MATERIAL].night_diffuse == 0.35
    scene = Scene(None, materials=mats)
    rows = [type("M", (), {"name": n, "properties": dict(m.properties)})() for n, m in mats.items()]
    assert track_stage.retro_materials([scene], rows) == {stage_boards.MATERIAL: (0.35, 0.6),
                                                          stage_boards.RETRO_MATERIAL: (0.9, 0.6),
                                                          stage_boards.RED_RETRO_MATERIAL: (0.35, 0.6)}


def test_the_red_faces_are_on_their_own_material(road_scene):
    line, prof, half, sl, sr, frame, _ = road_scene
    road = road_model(line, prof, half, sl, sr, False)
    start, finish = gate_distances(road)
    built = stage_boards.build(stage_boards.plan(road.length, start, finish), road, frame, ground=flat)
    quads = {mat: sum(len(m.triangles) // 2 for m in built.meshes if m.material == mat)
             for mat in stage_boards.FACE_MATERIALS}
    red = sum(len(s.sides) for s in built.spots if s.kind in stage_boards.RED_KINDS)
    assert red and quads[stage_boards.RED_RETRO_MATERIAL] == red
    assert quads[stage_boards.RETRO_MATERIAL] == built.stats["boards"] - red
    assert stage_boards.faces(built.meshes) == built.stats["boards"]


# -- the meshes, and each layout's KN5 ---------------------------------------------------------------------------------

def flat(e, n):
    return 100.0 + 0.0 * np.asarray(e, float)


def synthetic(length_m=1500.0):
    """A gently curving synthetic road over flat ground, as `test_core_build` builds one: its centreline, profile,
    half widths and slopes, frame and road meshes."""
    t = np.linspace(0, length_m, 80)
    line = cl.smooth(np.column_stack([500000 + t, 5250000 + 20 * np.sin(t / 150)]))
    prof = pf.smooth_profile(line.s, flat(line.xy[:, 0], line.xy[:, 1]), np.zeros(len(line.s), bool))
    w, _ = sec.width_from_tags({"highway": "secondary"})
    half = sec.eased(line.s, np.full(len(line.s), w)) / 2
    sl, sr = sec.half_slopes(np.zeros(len(line.s)), np.full(len(line.s), sec.CROWN))
    frame = mesh_stage.frame_for(line.xy, prof.z)
    rb = mesh.build_ribbon(line.xy, prof.z, line.heading, line.curvature, half, half, sl, sr, flat)
    meshes = mesh.ribbon_meshes(rb, line.s, frame, style=np.full(len(line.s), sec.style_code(False, False)))
    return line, prof, half, sl, sr, frame, meshes


def road_model(line, prof, half, sl, sr, reverse):
    return RoadModel.from_arrays(line.s, line.xy, prof.z, line.heading, line.curvature, prof.grade, half, half, sl,
                                 sr, reverse)


@pytest.fixture(scope="module")
def road_scene():
    return synthetic()


def test_each_board_stands_beyond_both_edges_on_the_ground_facing_oncoming_traffic(road_scene):
    line, prof, half, sl, sr, frame, meshes = road_scene
    road = road_model(line, prof, half, sl, sr, False)
    start, finish = gate_distances(road)
    built = stage_boards.build(stage_boards.plan(road.length, start, finish), road, frame, ground=flat)
    assert built.stats["boards"] == 10 and stage_boards.faces(built.meshes) == 10
    assert all(s.sides == ["L", "R"] for s in built.spots)
    assert all(m.name.startswith("STAGEBOARD_") and m.renderable for m in built.meshes)
    assert not any(m.name.startswith(("CLOSURE_", "SIGN_", "1WALL")) for m in built.meshes)
    surface = validate.RoadSurface(validate.mesh_nodes(meshes)["nodes"])
    xz = np.concatenate([m.positions for m in built.meshes])[:, [0, 2]].astype(float)
    assert not surface.covers(xz).any()
    # Posts reach into the ground; faces from 1 m up.
    y = np.concatenate([m.positions for m in built.meshes])[:, 1].astype(float) + frame.h0
    assert y.min() == pytest.approx(100.0 - stage_boards.POST_SINK_M, abs=0.05)
    face = next(m for m in built.meshes if m.material == stage_boards.RED_RETRO_MATERIAL)  # the start's
    fy = face.positions[:, 1].astype(float) + frame.h0
    assert fy.min() == pytest.approx(100.0 + stage_boards.BOTTOM_M, abs=0.05)
    # Faces point back down the road: against the direction of travel at the start gate.
    p = road.at(start)
    fwd = np.array([np.cos(p["heading"]), 0.0, -np.sin(p["heading"])])
    near = np.linalg.norm(face.positions[:, [0, 2]] - frame.to_ac(p["e"], p["n"], 0.0)[[0, 2]], axis=1) < 10
    assert near.sum() == 8 and (face.normals[near] @ fwd < -0.99).all()
    # Every triangle wound to its normal, as `closures._to_ac` winds them.
    for m in built.meshes:
        t = m.positions.astype(float)[m.triangles]
        assert ((np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * m.normals[m.triangles].mean(axis=1)).sum(1) > 0).all()


def test_a_wider_stretch_moves_the_boards_out_and_the_safety_net_drops_one_on_the_road(road_scene):
    line, prof, half, sl, sr, frame, _ = road_scene
    road = road_model(line, prof, half, sl, sr, False)
    start, finish = gate_distances(road)

    def lateral(built):
        face = next(m for m in built.meshes if m.material == stage_boards.RED_RETRO_MATERIAL)  # the start's
        p = road.at(start)
        c = frame.to_ac(p["e"], p["n"], 0.0)[[0, 2]]
        d = np.linalg.norm(face.positions[:, [0, 2]] - c, axis=1)
        return d[d < 10].min()

    plain = stage_boards.build(stage_boards.plan(road.length, start, finish), road, frame, ground=flat)
    wide = stage_boards.build(stage_boards.plan(road.length, start, finish), road, frame, ground=flat,
                              wider=[(start - 5, start + 5, 1.5)])
    assert lateral(wide) == pytest.approx(lateral(plain) + 1.5, abs=0.05)
    # Where the road as built reaches over a board's place, the safety net drops it and records why.
    gone = stage_boards.build(stage_boards.plan(road.length, start, finish), road, frame, ground=flat,
                              on_road=lambda xz: np.full(len(xz), True))
    assert gone.meshes == [] and gone.stats["boards"] == 0
    assert all(s.dropped == {"L": "on_road", "R": "on_road"} for s in gone.spots)
    assert gone.records()[0]["dropped"] == {"L": "on_road", "R": "on_road"}


def test_the_track_stage_gives_each_layout_its_own_boards_and_the_validator_checks_them(road_scene, tmp_path):
    line, prof, half, sl, sr, frame, meshes = road_scene
    scene = Scene(frame, meshes=meshes)
    logic = []
    for lay in layouts_for("both"):
        road = road_model(line, prof, half, sl, sr, lay.reverse)
        logic.append((lay, road, [], [], [], gate_distances(road)))
    work = WorkDir(tmp_path)
    boards = track_stage._stage_boards(logic, scene, work)
    doc = json.loads((tmp_path / track_stage.STAGE / track_stage.STAGE_BOARDS).read_text())
    assert set(doc["layouts"]) == {"forward", "reverse"}
    assert all(doc["layouts"][k]["count"] == 10 for k in doc["layouts"])
    assert [b["kind"] for b in doc["layouts"]["reverse"]["boards"]] == KINDS
    assert doc["layouts"]["forward"]["gates_m"]["start"] == logic[0][1].start_m >= GATE_FROM_END_M
    # The two layouts' boards stand in different places: forward's start where reverse's run-off is.
    fwd = np.concatenate([m.positions for m in boards["forward"].meshes])
    rev = np.concatenate([m.positions for m in boards["reverse"].meshes])
    assert fwd.shape == rev.shape and not np.allclose(np.sort(fwd, axis=0), np.sort(rev, axis=0))

    board_scene = track_stage._board_scene(boards, frame, tmp_path, regions.TASMANIA)
    names = sorted({m.material for m in meshes}) + list(board_scene.materials)
    mats = [kn5.Kn5Material(n, textures={"txDiffuse": "a.dds"}) for n in names]
    index = {n: i for i, n in enumerate(names)}
    base = [track_stage._kn5_mesh(m, index) for m in meshes]

    def write(lay, road, own):
        dummies = [kn5.Kn5Dummy(d.name, kn5.dummy_matrix(d.position, d.forward, d.up))
                   for d in logic_dummies(road, frame)]
        path = tmp_path / f"t_{lay.key}.kn5"
        kn5.write(path, root="t", textures={"a.dds": b"DDS x"}, materials=mats,
                  meshes=base + [track_stage._kn5_mesh(m, index) for m in own], dummies=dummies)
        ai = tmp_path / f"{lay.key}.ai"
        ai_line.write(ai, ai_line.build(road, frame, end_short_m=AI_END_SHORT_M))
        rep = validate.Report()
        data, _ = validate._kn5_checks(rep, path)
        return rep, data, ai_line.read(ai)

    for lay, road, *_ in logic:
        rep, data, line_ = write(lay, road, boards[lay.key].meshes)
        validate.stage_board_checks(rep, lay.key, data, line=line_, expected=doc["layouts"][lay.key]["count"])
        assert rep.ok and not rep.warnings, (rep.failed, rep.warnings)
        assert any("stand off the road" in p for p in rep.passed)
        assert any("its own 10 stage boards" in p for p in rep.passed)
        assert any("every stage board faces its own traffic" in p for p in rep.passed)

    # The reverse layout's KN5 written with the forward boards: as many, but they face the wrong way; and a KN5 with
    # none fails its count.
    lay, road = logic[1][0], logic[1][1]
    rep, data, line_ = write(lay, road, boards["forward"].meshes)
    validate.stage_board_checks(rep, "reverse", data, line=line_, expected=10)
    assert any("face its own traffic (10 of 10 don't)" in f for f in rep.failed)
    rep, data, line_ = write(lay, road, [])
    validate.stage_board_checks(rep, "reverse", data, line=line_, expected=10)
    assert any("its own 10 stage boards (0)" in f for f in rep.failed)


def test_a_board_over_the_road_fails_validation(road_scene, tmp_path):
    line, prof, half, sl, sr, frame, meshes = road_scene
    road = road_model(line, prof, half, sl, sr, False)
    start, finish = gate_distances(road)
    built = stage_boards.build(stage_boards.plan(road.length, start, finish), road, frame, ground=flat)
    p = road.at(start)
    names = sorted({m.material for m in meshes} | {stage_boards.MATERIAL, *stage_boards.FACE_MATERIALS})
    index = {n: i for i, n in enumerate(names)}
    # One board straight onto the road's centreline.
    face = next(m for m in built.meshes if m.material == stage_boards.RED_RETRO_MATERIAL)  # the start's
    pos = face.positions.astype(float).copy()
    pos[:4, [0, 2]] = frame.to_ac(p["e"], p["n"], 0.0)[[0, 2]] + np.array([[0.4, 0], [-0.4, 0], [-0.4, 0], [0.4, 0]])
    bad = type(face)(face.name, face.material, pos.astype(np.float32), face.normals, face.uvs, face.triangles)
    path = tmp_path / "t.kn5"
    kn5.write(path, root="t", textures={"a.dds": b"DDS x"},
              materials=[kn5.Kn5Material(n, textures={"txDiffuse": "a.dds"}) for n in names],
              meshes=[track_stage._kn5_mesh(m, index) for m in meshes + [bad]],
              dummies=[kn5.Kn5Dummy(d.name, kn5.dummy_matrix(d.position, d.forward, d.up))
                       for d in logic_dummies(road, frame)])
    rep = validate.Report()
    data, _ = validate._kn5_checks(rep, path)
    validate.stage_board_checks(rep, "main", data)
    assert any("stand off the road" in f for f in rep.failed)


def test_no_boards_and_none_expected_checks_nothing():
    rep = validate.Report()
    validate.stage_board_checks(rep, "main", {"nodes": [], "materials": []})
    assert rep.passed == rep.failed == rep.warnings == []

