"""The wear drawn on sealed roads (`core.road_wear`): where it lies, how much of it there is, and what it keeps off."""

import numpy as np
import pytest

from mapcreator.core import mesh, rain, textures, validate, wear_pictures
from mapcreator.core import road_wear as rw
from mapcreator.core.scene import LocalFrame, Material, Scene
from mapcreator.pipeline import track_stage

N = 3001
FRAME = LocalFrame(0.0, 0.0, 50.0)
COUNTRY = {"highway": "tertiary"}


def _road(half=3.2, bend_at=1500.0, radius=30.0):
    """3 km of road running east with one bend to the left of 60 m, its camber turning over all the way along."""
    s = np.arange(N, dtype=float)
    curvature = np.where(np.abs(s - bend_at) < 30, 1 / radius, 0.0) if bend_at else np.zeros(N)
    heading = np.cumsum(curvature)
    xy = np.cumsum(np.column_stack([np.cos(heading), np.sin(heading)]), axis=0)
    z = 50.0 + 4.0 * np.sin(s / 90.0)
    tilt, h = 0.05 * np.sin(s / 25.0), np.full(N, half)
    rb = mesh.build_ribbon(xy, z, heading, curvature, h, h, 0.02 + tilt, 0.02 - tilt,
                           lambda e, n: np.full(np.shape(e), 40.0))
    return rb, s, xy, heading, curvature


def _build(road, tags=COUNTRY, seed=1, **more):
    rb, s, _, _, curvature = road
    no = np.zeros(N, bool)
    given = {"runs": [{"tags": tags}], "run": np.zeros(N, int), "sealed": ~no, "single": no, "bare": no, "kerbed": no,
             "oneway": no, "curvature": curvature, "clear": no, "tracks_only": no, "seed": seed}
    return rw.build(rb, s, FRAME, **{**given, **more})


def _places(road, built):
    """Each vertex's station and offset, and which picture it's from (by the texture's place)."""
    _, _, xy, heading, _ = road
    p = np.concatenate([m.positions for m in built.meshes]).astype(float)
    uv = np.concatenate([m.uvs for m in built.meshes]) * wear_pictures.SIZE_PX
    e, n, _ = FRAME.from_ac(p)
    i = np.array([np.argmin(np.hypot(*(xy - q).T)) for q in np.column_stack([e, n])])
    d = np.column_stack([e, n]) - xy[i]
    c, si = np.cos(heading[i]), np.sin(heading[i])
    return i + d[:, 0] * c + d[:, 1] * si, d[:, 1] * c - d[:, 0] * si, uv


def _in(boxes, uv):
    return np.any([(uv[:, 0] >= x) & (uv[:, 0] <= x + w) & (uv[:, 1] >= y) & (uv[:, 1] <= y + h) for x, y, w, h in boxes],
                  axis=0)


@pytest.fixture(scope="module")
def road():
    return _road()


@pytest.fixture(scope="module")
def built(road):
    return _build(road)


def test_every_piece_lies_on_the_road_under_its_painted_lines(road, built):
    rb, s = road[:2]
    top = validate._Cover(np.concatenate([m.positions[m.triangles] for m in mesh.ribbon_meshes(rb, s, FRAME)
                                          if m.name.startswith("1ROAD")]).astype(float)).top
    spread = np.random.default_rng(0).dirichlet([1, 1, 1], 8)
    for m in built.meshes:
        m.validate()
        p = m.positions[m.triangles].astype(float)
        assert (np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 1] > 0).all()
        q = np.einsum("kj,tjx->ktx", spread, p).reshape(-1, 3)
        over = q[:, 1] - top(q[:, [0, 2]])
        assert np.isfinite(over).all()  # none of it past the road's edge
        assert over.min() > 0.004 and over.max() < 0.020
        # Drawn only: no wheel ever meets it.
        assert not validate.is_road_mesh(m.name) and not m.name[0].isdigit() and not m.cast_shadows
        assert m.material == rw.MATERIAL and m.lod_out_m == rw.LOD_M


def test_it_is_light(built):
    # 3 km of road, its camber turning over all the way.
    assert sum(len(m.triangles) for m in built.meshes) < 12_000 and len(built.meshes) <= 16


def test_the_same_road_wears_the_same_way_each_time(road, built):
    again, other = _build(road), _build(road, seed=2)
    assert built.stats == again.stats != other.stats
    assert all((a.positions == b.positions).all() and (a.uvs == b.uvs).all() for a, b in zip(built.meshes, again.meshes))


def test_a_lane_each_way_has_its_own_wheel_tracks(road, built):
    at, off, uv = _places(road, built)
    strip = _in([wear_pictures.STRIP], uv)
    assert built.stats["wheel_tracks_m"] == pytest.approx(2 * (N - 1))
    assert np.abs(np.abs(off[strip]) - 1.6).max() < rw.STRIP_M / 2 + 0.05
    assert (off[strip] > 0).any() and (off[strip] < 0).any() and np.abs(off[strip]).min() > 0.25  # off the centre line


def test_none_where_it_must_keep_off(road):
    at = road[1]
    clear, sealed, tracks_only = (at > 500) & (at < 700), at < 2000, (at > 1000) & (at < 1300)
    m = _build(road, {"highway": "tertiary", "smoothness": "bad"}, clear=clear, sealed=sealed, tracks_only=tracks_only)
    where, _, uv = _places(road, m)
    assert not ((where > 501.5) & (where < 698.5)).any() and where.max() < 2000.5
    bridge = (where > 1001.5) & (where < 1298.5)
    assert bridge.any() and _in([wear_pictures.STRIP], uv[bridge]).all()
    assert not _in([wear_pictures.STRIP], uv[(where > 1800) & (where < 1990)]).all()  # patches elsewhere
    assert not _build(road, sealed=np.zeros(N, bool)).meshes


def test_no_patch_covers_a_painted_line(road):
    """Nor another patch: the road's own dashes and edge lines are part of its texture, under all of this."""
    m = _build(road, {"highway": "tertiary", "smoothness": "bad"})
    _, off, uv = _places(road, m)
    square = _in(wear_pictures.PATCHES, uv)
    assert m.stats["patches"] > 20
    assert np.abs(off[square]).min() > 0.1 and np.abs(off[square]).max() < 3.2 - 0.3


def test_how_much_goes_by_the_kind_of_road_and_what_osm_says_of_it():
    assert rw.kind({"highway": "trunk_link"}, False) == "motorway"
    assert [rw.kind({"highway": "secondary"}, k) for k in (False, True)] == ["main", "town"]
    assert [rw.kind({"highway": "residential"}, k) for k in (False, True)] == ["country", "street"]
    says = ("excellent", "good", None, "intermediate", "bad")
    runs = [{"tags": {"highway": "residential"} | ({"smoothness": v} if v else {})} for v in says]
    much, dark, _ = rw.amounts(runs, np.arange(5), np.ones(5, bool), np.ones(5))
    patches, cracks = (much[:, rw.WHAT.index(k)] for k in ("patches", "cracks_across"))
    assert patches[0] == cracks[0] == 0 and (np.diff(patches) > 0).all()
    assert (np.diff(cracks) >= 0).all() and (np.diff(dark) != 0).all() and dark[0] == dark.min()
    # Trenches are for a town's pipes; and the oldest stretch of the worst road still has a limit.
    country, _, _ = rw.amounts(runs, np.arange(5), np.zeros(5, bool), np.ones(5))
    assert country[:, rw.WHAT.index("trenches_across")].max() == 0
    worst, _, _ = rw.amounts(runs, np.arange(5), np.ones(5, bool), np.full(5, rw.TIRED_MOST))
    assert worst[4, 0] == pytest.approx(rw.MOST * rw.KINDS["street"][0])


def test_the_lanes(road):
    s, half = road[1], np.full(N, 6.0)
    no, on = np.zeros(N, bool), np.ones(N, bool)
    say = {"single": no, "oneway": no, "bare": no}

    def got(**more):
        return [(lane.a, lane.b, round(float(lane.middle[lane.a]), 2), lane.way, lane.lined)
                for lane in rw.lanes(s, half, half, on, **{**say, **more})]

    assert got() == [(0, N, 1.7, 1, True), (0, N, -1.7, -1, True)]  # traffic keeps left, near the middle
    assert got(oneway=on, bare=on) == [(0, N, 1.7, 1, False), (0, N, -1.7, 1, False)]
    assert got(single=on) == [(0, N, 0.0, 0, False)]
    painted = [{"from_m": 1000.0, "to_m": 1500.0, "way_ids": [1], "lanes": [[1, []], [1, []], [-1, []]]}]
    assert got(painted=painted) == [(1000, 1501, 3.6, 1, True), (1000, 1501, 0.0, 1, True), (1000, 1501, -3.6, -1, True),
                                    (0, 1001, 1.7, 1, True), (0, 1001, -1.7, -1, True),
                                    (1500, N, 1.7, 1, True), (1500, N, -1.7, -1, True)]


def test_cars_skid_before_a_tight_bend_in_their_own_lane():
    road = _road(radius=20.0)
    s, curvature = road[1], road[4]
    (a, b, lost), = rw.braking(s, curvature, np.full(N, 25.0))
    assert 1380 < a < 1420 < 1460 < b < 1480 and lost > 12
    assert not rw.braking(s, np.zeros(N), np.full(N, 25.0))
    seen = set()
    for seed in range(12):
        m = _build(road, seed=seed)
        at, off, uv = _places(road, m)
        for side, before in ((1, at < 1480), (-1, at > 1520)):
            mine = _in(wear_pictures.SKIDS, uv) & (np.sign(off) == side)
            assert before[mine].all()
            seen |= {side} if mine.any() else set()
    assert seen == {1, -1}


def test_the_rows_kept_follow_a_road_that_twists():
    ts = np.arange(41.0)
    path, twist = np.column_stack([ts, 0 * ts]), (0.002 * ts)[:, None]
    assert rw._kept(path, [0.03, 0.002], 0 * twist).tolist() == [0, 40]
    kept = rw._kept(path, [0.03, 0.002], twist)
    assert np.diff(twist[kept, 0]).max() <= 4 * rw.FLAT_M and len(kept) < 41
    path[17, 1] = 0.01  # a step that can't be left out
    assert {16, 17, 18} <= set(rw._kept(path, [0.03, 0.002], 0 * twist).tolist())


def test_the_pictures_keep_apart_and_wear_grows_down_the_strip():
    sheet = np.asarray(wear_pictures.sheet())
    assert sheet.shape == (wear_pictures.SIZE_PX, wear_pictures.SIZE_PX, 4)
    alpha, used = sheet[..., 3].astype(int), np.zeros(sheet.shape[:2], int)
    for x, y, w, h in (wear_pictures.STRIP, *wear_pictures.CRACKS, *wear_pictures.SKIDS, *wear_pictures.PATCHES,
                       *wear_pictures.HOLES):
        used[y:y + h, x:x + w] += 1
        assert alpha[y:y + h, x:x + w].max() > 30
        assert alpha[y:y + h, [x, x + w - 1]].max() <= 8  # it ends inside its box
    assert used.max() == 1 and alpha[used == 0].max() == 0
    x, _, w, _ = wear_pictures.STRIP
    down = alpha[:, x:x + w].max(axis=1)
    assert down[:40].max() == 0 and (np.diff(down) >= 0).all() and 100 < down[-1] < 128  # it never hides the road
    # A crack's picture repeats along it.
    x, _, w, _ = wear_pictures.CRACKS[1]
    assert np.abs(np.argmax(alpha[0, x:x + w]) - np.argmax(alpha[-1, x:x + w])) <= 4


def test_its_material_is_see_through_and_leaves_the_depth_alone(tmp_path):
    scene = Scene(FRAME, materials={rw.MATERIAL: rw.material(), "kerb": Material("kerb", "kerb")})
    scene.save(tmp_path)
    tex, mats, index = track_stage._materials_and_textures(None, [Scene.load(tmp_path)])
    wear, kerb = mats[index[rw.MATERIAL]], mats[index["kerb"]]
    assert (wear.shader, wear.blend, wear.depth_mode) == ("ksPerPixelAlpha", 1, 1) and kerb.depth_mode == 0
    assert tex["road_wear.dds"] == textures.to_dds(textures.LIBRARY[rw.TEXTURE](), "DXT5")
    assert rain.kind(rw.MATERIAL) == rain.PUDDLES
