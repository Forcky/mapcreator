import io
import struct

import numpy as np
import pytest
from PIL import Image

from mapcreator.core import ai_line, kn5, package, textures
from mapcreator.core.layout import RoadModel, layouts_for, logic_dummies
from mapcreator.core.scene import LocalFrame

FRAME = LocalFrame(500_000.0, 5_200_000.0, 10.0)


def _quad(name="1ROAD_000", material=0):
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1]], dtype=np.float32)
    nrm = np.tile([0, 1, 0], (4, 1)).astype(np.float32)
    uv = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
    tri = np.array([[0, 2, 1], [1, 2, 3]])
    return kn5.Kn5Mesh(name, material, pos, nrm, uv, tri)


def _write(tmp_path, meshes=None, dummies=None, textures_=None, materials=None):
    path = tmp_path / "t.kn5"
    kn5.write(path, root="t", textures=textures_ or {"a.dds": b"DDS fake"},
              materials=materials or [kn5.Kn5Material("road", properties={"ksAmbient": 0.4, "ksEmissive": (0, 0, 0)},
                                                      textures={"txDiffuse": "a.dds"})],
              meshes=meshes or [_quad()], dummies=dummies or [])
    return path


def test_kn5_round_trip(tmp_path):
    m = kn5.dummy_matrix([1, 2, 3], forward=[0, 0, 1])
    path = _write(tmp_path, dummies=[kn5.Kn5Dummy("AC_PIT_0", m)])
    data = kn5.read(path)
    assert data["version"] == 6
    assert data["textures"] == {"a.dds": b"DDS fake"}
    mat = data["materials"][0]
    assert mat["shader"] == "ksPerPixel" and mat["textures"] == {"txDiffuse": "a.dds"}
    assert mat["properties"]["ksAmbient"][0] == pytest.approx(0.4)
    root, mesh, dummy = data["nodes"]
    assert root["class"] == 1 and root["children"] == 2
    assert mesh["name"] == "1ROAD_000" and len(mesh["vertices"]) == 4 and mesh["children"] == 0
    assert mesh["indices"].tolist() == [0, 2, 1, 1, 2, 3]
    assert dummy["matrix"][3, :3] == pytest.approx([1, 2, 3])


def test_vertex_layout_is_44_bytes_pos_normal_uv_tangent(tmp_path):
    data = kn5.read(_write(tmp_path))
    v = data["nodes"][1]["vertices"]
    assert v.dtype.itemsize == 44
    assert v["uv"][3] == pytest.approx([1, 1])
    assert np.allclose(np.linalg.norm(v["tangent"], axis=1), 1)


@pytest.mark.parametrize("textures, step, off_deg", [
    ({"txDiffuse": "a.dds"}, 64, 0.8), ({"txDiffuse": "a.dds", "txNormal": "a.dds"}, 1024, 0.06)])
def test_normals_and_tangents_are_rounded_too_little_to_see(tmp_path, textures, step, off_deg):
    """The tangents of a material with no normal map further, since its shader doesn't read them."""
    rng = np.random.default_rng(4)
    m = _quad()
    m.positions, m.uvs = rng.normal(0, 9, (3000, 3)).astype(np.float32), rng.normal(0, 1, (3000, 2)).astype(np.float32)
    n = rng.normal(size=(3000, 3))
    m.normals = (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32)
    m.triangles = np.arange(3000).reshape(-1, 3)
    path = _write(tmp_path, meshes=[m], materials=[kn5.Kn5Material("m", textures=textures)])
    v = kn5.read(path)["nodes"][1]["vertices"]
    exact = kn5.tangents(*(a.astype(float) for a in (m.positions, m.normals, m.uvs)), m.triangles)
    for got, want, step, off_deg in ((v["normal"], m.normals, 1024, 0.06), (v["tangent"], exact, step, off_deg)):
        got = got.astype(float)
        assert np.array_equal(got * step, np.round(got * step))
        length = np.linalg.norm(got, axis=1)
        assert np.abs(length - 1).max() < 1.0 / step  # the normals' as the validator wants them
        assert np.degrees(np.arccos(np.clip((got * want).sum(axis=1) / length, -1, 1))).max() < off_deg
    assert np.array_equal(v["pos"], m.positions) and np.array_equal(v["uv"], m.uvs)  # the ground itself isn't touched


def test_writer_refuses_known_crash_causes(tmp_path):
    with pytest.raises(ValueError, match="duplicate node"):
        _write(tmp_path, meshes=[_quad("1ROAD_A"), _quad("1ROAD_A")])
    with pytest.raises(ValueError, match="missing texture"):
        _write(tmp_path, materials=[kn5.Kn5Material("m", textures={"txDiffuse": "nope.dds"})])
    big = _quad()
    big.positions = np.zeros((70_000, 3), np.float32)
    with pytest.raises(ValueError, match="vertices"):
        _write(tmp_path, meshes=[big])
    with pytest.raises(ValueError, match="ASCII"):
        _write(tmp_path, meshes=[_quad("1ROAD_é")])


def test_dummy_matrix_is_a_proper_rotation_with_z_forward():
    m = kn5.dummy_matrix([0, 0, 0], forward=[1, 0.2, 0])
    r = m[:3, :3]
    assert np.allclose(r @ r.T, np.eye(3)) and np.linalg.det(r) == pytest.approx(1)
    assert r[1] == pytest.approx([0, 1, 0])
    assert r[2] == pytest.approx([1, 0, 0])


def _road(n=600, reverse=False):
    s = np.arange(n, dtype=float)
    radius = 40.0
    heading = np.where(s < 300, 0.0, (s - 300) / radius)  # straight, then a left-hand arc
    e = np.cumsum(np.cos(heading)) + 500_000
    nn = np.cumsum(np.sin(heading)) + 5_200_000
    curvature = np.where(s < 300, 0.0, 1 / radius)
    z = 20 + 0.03 * s
    half = np.full(n, 3.2)
    slope = np.full(n, 0.025)
    return RoadModel.from_arrays(s, np.column_stack([e, nn]), z, heading, curvature, np.full(n, 0.03),
                                 half, half, slope, slope, reverse)


def test_dummies_left_is_left_and_spawn_is_behind_the_gate():
    road = _road()
    d = {x.name: x for x in logic_dummies(road, FRAME)}
    # Driving east along the straight: left is north, which is -Z in AC axes.
    assert d["AC_AB_START_L"].position[2] < d["AC_AB_START_R"].position[2]
    assert d["AC_START_0"].position[0] < d["AC_AB_START_L"].position[0]
    assert d["AC_HOTLAP_START_0"].position[0] < d["AC_START_0"].position[0]
    assert d["AC_START_0"].forward == pytest.approx([1, 0, 0])


def test_reverse_layout_runs_the_other_way():
    fwd, rev = _road(), _road(reverse=True)
    assert rev.length == pytest.approx(fwd.length)
    assert rev.e[0] == pytest.approx(fwd.e[-1])
    assert rev.curvature[0] == pytest.approx(-fwd.curvature[-1])  # left-hander becomes a right-hander
    assert rev.grade[0] == pytest.approx(-0.03)
    assert [lay.key for lay in layouts_for("both")] == ["forward", "reverse"]
    assert layouts_for("forward")[0].key == ""


def test_ai_line_brakes_before_the_bend_and_round_trips(tmp_path):
    line = ai_line.build(_road(), FRAME)
    v = line.extra[:, 0]

    def at(d):  # the speed where the line passes `d` metres along the road (its points are about 5 m apart)
        return float(np.interp(d, line.station, v))

    assert at(150) > at(400)  # straight faster than a 40 m bend
    assert at(400) == pytest.approx(np.sqrt(ai_line.MU * ai_line.G * 40), rel=0.05)
    assert at(280) < at(200)  # already braking before the bend starts at 300 m
    assert np.all(line.pos[:, 1] > 0)
    path = tmp_path / "ai" / "fast_lane.ai"
    ai_line.write(path, line)
    n = len(line.pos)
    assert path.stat().st_size == 16 + 20 * n + 4 + 72 * n + 4
    assert struct.unpack_from("<4i", path.read_bytes())[:2] == (7, n)
    back = ai_line.read(path)
    assert back.pos == pytest.approx(line.pos, abs=1e-3)
    assert back.extra[:, 0] == pytest.approx(v, rel=1e-6)


def test_dds_header_and_mip_chain():
    dds = textures.to_dds_dxt1(textures.asphalt(64))
    assert dds[:4] == b"DDS " and dds[84:88] == b"DXT1"
    h, w, _linear, _depth, mips = struct.unpack_from("<5I", dds, 12)
    assert (w, h, mips) == (64, 64, 5)  # 64, 32, 16, 8, 4
    assert len(dds) == 128 + 8 * (256 + 64 + 16 + 4 + 1)
    im = Image.open(io.BytesIO(dds))
    im.load()
    assert im.size == (64, 64)


def test_textures_tile_seamlessly():
    a = np.asarray(textures.grass(128)).astype(float)
    edge = np.abs(a[0] - a[-1]).mean()
    interior = np.abs(np.diff(a, axis=0)).mean()
    assert edge < 3 * interior


def test_map_ini_maps_world_to_pixels():
    xz = np.array([[-500.0, 200.0], [300.0, -900.0], [800.0, 50.0]])
    im, text = package.map_files(xz)
    vals = dict(line.split("=") for line in text.split("\r\n") if "=" in line)
    sf, xo, zo = float(vals["SCALE_FACTOR"]), float(vals["X_OFFSET"]), float(vals["Z_OFFSET"])
    px = (xz + [xo, zo]) / sf
    assert px.min() == pytest.approx(package.MAP_MARGIN, abs=1)
    assert int(vals["WIDTH"]) == im.size[0] and int(vals["HEIGHT"]) == im.size[1]
    assert (px[:, 0] <= im.size[0]).all() and (px[:, 1] <= im.size[1]).all()


@pytest.mark.parametrize("heading,label", [(0.0, "east"), (np.pi / 2, "north"), (np.pi / 4, "north-east"),
                                           (-np.pi / 4, "south-east"), (np.pi, "west")])
def test_compass(heading, label):
    assert package.compass(heading) == label


def test_the_finish_leaves_a_run_off_and_the_ai_slows_over_it():
    from mapcreator.core import layout, package

    assert layout.finish_distance(12_800.0) == 12_800.0 - layout.RUNOFF_M
    assert layout.finish_distance(1_000.0) == 1_000.0 - 150.0  # a short route gives up a share, not 250 m
    assert layout.finish_distance(200.0) == 200.0 - layout.GATE_FROM_END_M  # never less than before
    # The AI eases off after the finish and stops for good before its line ends, short of the end wall. The last
    # pace is 0: a hint scales AC's corner speed, so anything above 0 barely slows a car on a straight (4 Nov).
    length = 12_800.0
    finish = layout.finish_distance(length)
    sections = ai_line.runoff_hints(length, finish)
    assert [pace for *_, pace in sections] == [0.5, 0.2, 0.0]
    assert all(a[1] == b[0] for a, b in zip(sections, sections[1:])) and sections[-1][1] == 1.0
    last = length - layout.AI_END_SHORT_M
    assert sections[0][0] == pytest.approx((finish - ai_line.END_INSET_M) / (last - ai_line.END_INSET_M))
    assert sections[1][0] == pytest.approx((last - 150 - ai_line.END_INSET_M) / (last - ai_line.END_INSET_M))
    text = package.ai_hints_ini(sections)
    assert text.count("[HINT_") == 3 and "[HINT_2]\r\nSTART=" in text and text.rstrip().endswith("VALUE=0")
    # A short route's run-off keeps only the sections that fit, still ending at the end of the line, and the AI
    # still stops: the stop is never the section that's dropped.
    short = ai_line.runoff_hints(300.0, layout.finish_distance(300.0))
    assert short and short[-1][1] == 1.0 and all(a < b for a, b, _ in short) and short[-1][2] == 0.0


def test_the_ai_line_stops_short_of_the_end_wall():
    s = np.arange(0.0, 1000.0)
    flat = np.zeros(s.size)
    road = RoadModel.from_arrays(s, np.column_stack([s, flat]), flat, flat, flat, flat, np.full(s.size, 3.0),
                                 np.full(s.size, 3.0), flat, flat, False)
    from mapcreator.core import layout

    line = ai_line.build(road, LocalFrame(0.0, 0.0, 0.0), end_short_m=layout.AI_END_SHORT_M)
    assert line.pos[0][0] == pytest.approx(ai_line.END_INSET_M)
    assert line.pos[-1][0] <= 999.0 - layout.AI_END_SHORT_M + 1.0


def test_the_ai_stops_past_the_finish_gate():
    # New Town reverse (16 Dec): 672 m, the finish gate moved 5.3 m on to 576.5 m. The stop started at 572 m (60 m
    # before the line's end), the AI braked for it, and no car reached the gate.
    from mapcreator.core import layout

    length = 672.0
    last = length - layout.AI_END_SHORT_M
    for finish in (layout.finish_distance(length), layout.finish_distance(length) + 5.3):
        sections = ai_line.runoff_hints(length, finish)
        stop = next(a for a, _, p in sections if p == 0)
        stop_m = ai_line.END_INSET_M + stop * (last - ai_line.END_INSET_M)
        assert stop_m == pytest.approx(finish + layout.AI_STOP_AFTER_FINISH_M)
        assert sections[0][0] == pytest.approx((finish - ai_line.END_INSET_M) / (last - ai_line.END_INSET_M))
    # A long run-off's stop is 60 m before the line's end, as before.
    long = ai_line.runoff_hints(12_800.0, layout.finish_distance(12_800.0))
    stop = next(a for a, _, p in long if p == 0)
    assert ai_line.END_INSET_M + stop * (12_760.0 - ai_line.END_INSET_M) == pytest.approx(12_760.0 - 60.0)


def test_the_ai_stops_at_the_stop_board():
    # Blackfish Road (15 Dec): the STOP board 125 m past the finish, the stop 150 m past it, and every car stopped
    # about 20 m past the board. The stop now starts just before the board, and the ramp before it ends there.
    from mapcreator.core import layout, stage_boards

    length = 12_800.0
    last = length - layout.AI_END_SHORT_M
    finish = layout.finish_distance(length)
    board = next(sp for sp in stage_boards.plan(length, layout.GATE_FROM_END_M, finish) if sp.kind == "stop").d_m
    sections = ai_line.runoff_hints(length, finish, stop_board=board)

    def metres(f):
        return ai_line.END_INSET_M + f * (last - ai_line.END_INSET_M)

    assert [p for *_, p in sections] == [0.5, 0.2, 0.0]
    assert all(a[1] == b[0] for a, b in zip(sections, sections[1:])) and sections[-1][1] == 1.0
    assert metres(sections[0][0]) == pytest.approx(finish)
    assert metres(sections[2][0]) == pytest.approx(board - layout.AI_STOP_BEFORE_BOARD_M)
    # A board close to the finish: the ramp's first section reaches the stop, and the AI still crosses the gate.
    near = ai_line.runoff_hints(length, finish, stop_board=finish + 12.0)
    assert [p for *_, p in near] == [0.5, 0.0]
    assert metres(near[1][0]) == pytest.approx(finish + layout.AI_STOP_AFTER_FINISH_M)
    # On a short run-off the board's stop is still before the line's end, and with none the ramp is as before.
    short = layout.finish_distance(300.0)
    assert ai_line.runoff_hints(300.0, short, stop_board=300.0 - 15.0)[-1] == ai_line.runoff_hints(300.0, short)[-1]
    assert ai_line.runoff_hints(length, finish, stop_board=None) == ai_line.runoff_hints(length, finish)
