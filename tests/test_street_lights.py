"""Street lights (`core.street_lights`): which roads are lit, where the columns stand and what they keep clear of, their
meshes, and the lights CSP makes of them at night."""

import json

import numpy as np
import pytest
import shapely

from mapcreator.core import bridges, kerbs, package, power, signals, street_lights as sl, stub_closures, validate
from mapcreator.core.layout import RoadModel
from mapcreator.core.scene import LocalFrame, Mesh, Scene
from mapcreator.pipeline import mesh_stage, scenery_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir

N = 401
S = np.arange(N, dtype=float)
HALF = np.full(N, 4.0)
RESIDENTIAL = {"highway": "residential"}
FRAME = LocalFrame(0.0, 0.0, 0.0)


def weights(left=1.0, right=1.0):
    return {"L": np.full(N, left), "R": np.full(N, right)}


def planned(tags=RESIDENTIAL, kerb=None, half=HALF, **kw):
    return sl.plan(S, np.zeros(N, int), [tags], half, half, weights() if kerb is None else kerb, **kw)


def road(kerb=None):
    k = weights() if kerb is None else kerb
    wide = {side: np.full(N, 2.0) for side in "LR"}
    ks = kerbs.Kerbs(k, wide, wide, {side: np.zeros(N, bool) for side in "LR"})
    zero = np.zeros(N)
    return signals._Road(S, np.column_stack([S, zero]), zero + 10.0, zero, HALF, HALF, zero, zero, ks)


# -- which roads -------------------------------------------------------------------------------------------------------

def test_a_kerbed_street_is_lit_and_a_country_road_is_dark():
    assert planned().lit.all()
    assert planned(kerb=weights(0.0, 0.0)) is None


@pytest.mark.parametrize("value", ["no", "disused", "No"])
def test_a_way_tagged_unlit_is_dark_even_with_kerbs(value):
    assert planned({**RESIDENTIAL, "lit": value}) is None


@pytest.mark.parametrize("value", ["yes", "24/7", "automatic", "limited"])
def test_a_way_tagged_lit_is_lit_without_kerbs_on_the_verge(value):
    bare = weights(0.0, 0.0)
    p = planned({"highway": "trunk", "lit": value}, kerb=bare)
    assert p.free["L"].all() and p.free["R"].all()
    lights, _ = sl.place(p, road(bare))
    assert {abs(q.n) for q in lights} == {4.0 + sl.VERGE_OFFSET_M}


def test_a_short_break_in_the_kerbs_is_lit_on_the_verge_and_a_long_one_or_an_unlit_way_is_dark():
    k = weights()
    for side in "LR":
        k[side][100:300] = 0.0
    p = planned(kerb=k)
    assert p.lit.all()
    inside = [q for q in sl.place(p, road(k))[0] if 100 <= q.i < 300]
    assert len(inside) == 4 and all(abs(q.n) == 4.0 + sl.VERGE_OFFSET_M for q in inside)
    for side in "LR":
        k[side][60:340] = 0.0
    assert not planned(kerb=k).lit[60:340].any()
    k = weights()
    run = np.zeros(N, int)
    run[100:200] = 1
    for side in "LR":
        k[side][100:200] = 0.0
    unlit = sl.plan(S, run, [RESIDENTIAL, {**RESIDENTIAL, "lit": "no"}], HALF, HALF, k)
    assert not unlit.lit[100:200].any() and unlit.lit[:100].all()


def test_a_street_kerbed_on_one_side_has_its_lights_there():
    p = planned({"highway": "secondary"}, kerb=weights(0.0, 1.0))
    lights, missed = sl.place(p, road(weights(0.0, 1.0)))
    assert lights and not missed and {q.side for q in lights} == {"R"}


# -- the rule ----------------------------------------------------------------------------------------------------------

def test_local_streets_have_low_lights_on_one_side_and_main_roads_tall_ones_on_alternate_sides():
    local, _ = sl.place(planned(), road())
    assert {q.kind for q in local} == {sl.LOCAL} and {q.side for q in local} == {"L"}
    assert [q.i for q in local] == list(range(25, 401, 50))
    main, _ = sl.place(planned({"highway": "secondary"}), road())
    assert {q.kind for q in main} == {sl.MAIN}
    assert [q.i for q in main] == list(range(20, 401, 40))
    assert "".join(q.side for q in main) == "LRLRLRLRLR"
    assert planned(half=np.full(N, 6.5)).main.all()  # a wide street is lit as a main road


def test_a_column_stands_behind_the_kerb_face_on_the_footpath():
    (first, *_), _ = sl.place(planned(), road())
    assert first.n == pytest.approx(4.0 + kerbs.CHANNEL_M + kerbs.POST_BEHIND_M)
    assert first.h == pytest.approx(10.0 + kerbs.RAMP_RISE_M + kerbs.PATH_FALL * (
        kerbs.CHANNEL_M + kerbs.POST_BEHIND_M - kerbs.KC_WIDTH_M))
    assert first.inward[1] == pytest.approx(-1.0)


def test_a_column_due_in_a_mouth_moves_clear_of_it_with_a_margin():
    mouth = {side: np.zeros(N, bool) for side in "LR"}
    mouth["L"][20:31] = True
    (first, *_), _ = sl.place(planned(blocked=mouth), road())
    assert first.side == "L" and first.i in (18, 32) and abs(first.shift_m) == 7.0


def test_a_long_mouth_puts_it_on_the_other_side_and_both_sides_leave_it_out():
    mouth = {side: np.zeros(N, bool) for side in "LR"}
    mouth["L"][5:50] = True
    (first, *_), missed = sl.place(planned(blocked=mouth), road())
    assert (first.side, first.i, missed) == ("R", 25, 0)
    mouth["R"][5:50] = True
    (first, *_), missed = sl.place(planned(blocked=mouth), road())
    assert (first.i, missed) == (75, 1)


def test_guard_rails_keep_columns_off_a_verge_but_not_off_a_footpath():
    rails = {side: np.ones(N, bool) for side in "LR"}
    assert planned(rails=rails).free["L"].all()
    p = planned({"highway": "trunk", "lit": "yes"}, kerb=weights(0.0, 0.0), rails=rails)
    assert p.lit.all() and not p.free["L"].any()


def test_columns_keep_clear_of_posts_trees_spawns_and_bridges_over_the_road():
    y = 4.0 + kerbs.CHANNEL_M + kerbs.POST_BEHIND_M
    at = np.array([[25.0, y]])
    for what, gap in (("standing", sl.CLEAR_M), ("trunks", sl.TREE_CLEAR_M), ("spawns", sl.SPAWN_CLEAR_M)):
        (first, *_), _ = sl.place(planned(), road(), **{what: at})
        assert gap <= abs(first.e - 25.0) <= gap + 1.0, what
    (first, *_), _ = sl.place(planned(), road(), under=lambda e, n: 20.0 < e < 30.0 and n < y - 1.0)
    assert first.i in (20, 30)  # the lantern over the road counts, not the column alone


def test_no_column_stands_on_the_road_as_built():
    y = 4.0 + kerbs.CHANNEL_M + kerbs.POST_BEHIND_M

    def paved(en):  # another stretch of road over the left footpath from 20 to 30 m, and over both from 60 to 100 m
        e, n = en[:, 0], en[:, 1]
        return ((e > 20.0) & (e < 30.0) & (n > y - 1.0)) | ((e > 60.0) & (e < 100.0) & (np.abs(n) > y - 1.0))

    before, _ = sl.place(planned(), road())
    lights, missed = sl.place(planned(), road(), on_road=paved)
    assert missed == 1 and len(lights) == len(before) - 1  # the one due at 75 m has nowhere to go
    assert lights[0].side == "L" and lights[0].i in (19, 31)
    assert not paved(np.array([[p.e, p.n] for p in lights])).any()


# -- where cars run wide -----------------------------------------------------------------------------------------------

def bend(radius, a=150, b=200):
    k = np.zeros(N)
    k[a:b + 1] = 1.0 / radius
    return k


@pytest.mark.parametrize("turn,inside,outside", [(1.0, "L", "R"), (-1.0, "R", "L")])
def test_cars_run_wide_and_cut_in_at_a_bend_well_under_the_limit_and_a_little_past_it(turn, inside, outside):
    flat = np.zeros(N)
    got = sl.runs_wide(S, turn * bend(25.0), flat, np.full(N, 60.0))  # a bend for about 33 km/h
    for side, past in ((outside, sl.RUN_OUT_M), (inside, sl.CUT_IN_M)):
        on = np.flatnonzero(got[side])
        assert on[0] == pytest.approx(150 - past, abs=5) and on[-1] == pytest.approx(200 + past, abs=5)
        assert len(on) == on[-1] - on[0] + 1
    # A bend for 47 km/h: under 80% of 60, not of 50, which is also what a street with no limit is taken to have.
    for limit, wide in ((60.0, True), (50.0, False), (np.nan, False)):
        got = sl.runs_wide(S, turn * bend(49.0), flat, np.full(N, limit))
        assert got[inside].any() == got[outside].any() == wide
    got = sl.runs_wide(S, turn * bend(25.0, 150, 153), flat)  # a kink in the centreline
    assert not got["L"].any() and not got["R"].any()


def test_a_column_inside_a_street_corner_stands_back_from_the_cars_that_cut_it():
    wide = sl.runs_wide(S, bend(11.0, 70, 80), np.zeros(N))
    lights, missed = sl.place(planned(wide=wide), road())
    corner = [p for p in lights if p.side == "L" and 60 <= p.i <= 90]
    assert missed == 0 and [p.set_back for p in corner] == [True]
    assert corner[0].n == pytest.approx(4.0 + kerbs.CHANNEL_M + sl.SET_BACK_M)


def test_cars_run_wide_all_along_a_roundabout_s_arc_on_its_outer_side():
    got = sl.runs_wide(S, np.zeros(N), np.zeros(N), arcs=[("L", 100, 140)])
    assert np.flatnonzero(got["L"]).tolist() == list(range(100 - int(sl.RUN_OUT_M), 141 + int(sl.RUN_OUT_M)))
    assert not got["R"].any()


@pytest.mark.parametrize("tags,arm", [(RESIDENTIAL, 3.0), ({"highway": "secondary"}, 4.5)])
def test_a_column_where_cars_run_wide_stands_past_the_footpath_with_a_longer_arm(tags, arm):
    wide = {"L": S <= 100.0, "R": np.zeros(N, bool)}
    seen = []

    def ground(e, n):
        seen.append((e, n))
        return 11.5 if e < 50.0 else np.nan

    lights, missed = sl.place(planned(tags, wide=wide), road(), ground=ground)
    back = [p for p in lights if p.set_back]
    assert missed == 0 and back and {id(p) for p in back} == {id(p) for p in lights if p.side == "L" and p.i <= 100}
    for p in back:
        assert p.n == pytest.approx(4.0 + kerbs.CHANNEL_M + sl.SET_BACK_M) and p.kind.arm_m == arm
        # On the ground as built; where that has a hole, on the footpath as the kerbs have it.
        assert p.h == pytest.approx(11.5) if p.e < 50.0 else 10.0 < p.h < 10.5
    assert all(p.kind in (sl.MAIN, sl.LOCAL) for p in lights if not p.set_back)
    made = sl.build(lights, missed, FRAME)
    assert made.stats["set_back"] == len(back) == sum("set_back" in d for d in made.records(S))
    assert made.stats["local"] + made.stats["main"] == len(lights)


def test_on_a_verge_too_it_stands_further_back():
    wide = {side: np.ones(N, bool) for side in "LR"}
    p = planned({"highway": "trunk", "lit": "yes"}, kerb=weights(0.0, 0.0), wide=wide)
    (first, *_), _ = sl.place(p, road(weights(0.0, 0.0)))
    assert abs(first.n) == pytest.approx(4.0 + sl.VERGE_BACK_M) and first.kind.arm_m == 4.5


def test_the_plan_s_file_keeps_where_cars_run_wide_and_one_from_before_it_has_none():
    wide = {"L": S < 50.0, "R": S > 300.0}
    a = planned(wide=wide).arrays()
    got = sl.Plan.from_arrays(a).wide
    assert (got["L"] == wide["L"]).all() and (got["R"] == wide["R"]).all()
    assert sl.Plan.from_arrays(planned().arrays()).wide is None


# -- meshes ------------------------------------------------------------------------------------------------------------

def built(tags):
    lights, missed = sl.place(planned(tags), road())
    return lights, sl.build(lights, missed, FRAME)


@pytest.mark.parametrize("tags,kind", [(RESIDENTIAL, sl.LOCAL), ({"highway": "primary"}, sl.MAIN)])
def test_each_light_is_one_lens_cluster_over_the_road_and_its_column_is_solid(tags, kind):
    lights, out = built(tags)
    for m in out.meshes:
        m.validate()
    (lens,) = [m for m in out.meshes if m.material == sl.LENS[kind.key]]
    pts = lens.positions.astype(float).reshape(len(lights), -1, 3)
    assert np.linalg.norm(pts - pts[:, :1], axis=2).max() < sl.CLUSTER_M  # CSP makes one light of each
    offset = np.abs(pts[:, :, 2].mean(axis=1))
    column = 4.0 + kerbs.CHANNEL_M + kerbs.POST_BEHIND_M
    assert np.allclose(offset, column - kind.arm_m - kind.lantern[0] / 2, atol=1e-3) and (offset < 4.0).all()
    assert pts[:, :, 1].min() > 10.0 + validate.OVERHEAD_CLEARANCE_M
    (wall,) = [m for m in out.meshes if not m.renderable]
    assert wall.name.startswith("1WALL_STREETLIGHT_")
    assert len(wall.positions) == 20 * len(lights)
    assert np.abs(wall.positions[:, 2]).min() > 4.0 + kerbs.KC_WIDTH_M  # behind the kerb's hidden ramp
    assert out.stats["lights"] == len(lights) == len(out.records(S))


def test_the_validator_knows_the_columns_as_scenery_colliders():
    for group in (validate.SCENERY_COLLIDERS, [(w, p[0]) for w, p, _ in validate.JUNCTION_CLEAR]):
        assert any(prefix == "1WALL_STREETLIGHT_" for _, prefix in group)
    assert "1WALL_STREETLIGHT_" in validate.KERB_COLLIDERS


# -- CSP ---------------------------------------------------------------------------------------------------------------

def config(**kw):
    text = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="0", **kw)
    return text, validate.ini_sections(text)


@pytest.mark.parametrize("more", [{}, {"retro_materials": {"a": (2.0, 0.6), "b": (2.0, 0.6)}, "tunnel_lights": True}])
def test_lights_are_on_at_night_only_without_shadows_and_the_lenses_glow(more):
    text, sections = config(street_lights=[sl.MAIN, sl.LOCAL], **more)
    series = [v for n, v in sections if n.startswith("LIGHT_SERIES_") and v["MATERIALS"].startswith("street_light")]
    assert [v["MATERIALS"] for v in series] == ["street_light_main", "street_light_local"]
    assert all(v["CONDITION"] == "NIGHT_SMOOTH" and v["SHADOWS"] == "0" for v in series)
    (glow,) = [v for n, v in sections if n.startswith("MATERIAL_ADJUSTMENT_") and "street_light_main" in v["MATERIALS"]]
    assert glow["CONDITION"] == "NIGHT_SMOOTH" and glow["VALUE_0_OFF"] == "0, 0, 0"
    assert text.count("INCLUDE: common/conditions.ini") == 1
    names = [n for n, _ in sections if n.startswith("MATERIAL_ADJUSTMENT_")]
    assert len(set(names)) == len(names)


def test_a_road_without_street_lights_has_no_series():
    text, _ = config()
    assert "LIGHT_SERIES" not in text and "conditions.ini" not in text


# -- the track stage ---------------------------------------------------------------------------------------------------

def test_the_track_stage_places_them_clear_of_trees_and_signs_and_writes_where(tmp_path):
    work = WorkDir(tmp_path)
    y = 4.0 + kerbs.CHANNEL_M + kerbs.POST_BEHIND_M
    np.savez(work.stage(mesh_stage.STAGE) / mesh_stage.STREET_LIGHTS, **planned().arrays())
    fx = work.stage(scenery_stage.STAGE) / "treefx"
    fx.mkdir()
    np.savez(fx / "placement.npz", pos=FRAME.to_ac(np.array([25.0]), np.array([y]), np.array([10.0])))
    r = road()
    c = {"s": S, "xy": r.xy, "z": r.z, "heading": r.heading}
    sec = {"half_left": HALF, "half_right": HALF, "slope_left": np.zeros(N), "slope_right": np.zeros(N)}
    sign = FRAME.to_ac(np.array([75.0, 75.1, 75.0]), np.full(3, y), np.array([10.0, 10.0, 12.0])).astype(np.float32)
    post = Mesh("SIGN_0", "sign", sign, np.tile(np.float32([0, 0, 1]), (3, 1)), np.zeros((3, 2), np.float32),
                np.array([[0, 1, 2]]))
    zero = np.zeros(N)
    model = RoadModel.from_arrays(S, r.xy, r.z, zero, zero, zero, HALF, HALF, zero, zero, False)
    out = tmp_path / track_stage.STAGE
    out.mkdir(exist_ok=True)
    corner = FRAME.to_ac(np.array([170.0, 180.0, 170.0, 180.0]), np.array([4.0, 4.0, 9.0, 9.0]), np.full(4, 10.0))
    side_road = Mesh("1ROAD_900", "road", corner.astype(np.float32), np.tile(np.float32([0, 1, 0]), (4, 1)),
                     np.zeros((4, 2), np.float32), np.array([[0, 1, 2], [1, 3, 2]]))
    scene = track_stage._street_lights(work, c, sec, r.kerbs, [Scene(FRAME, [post, side_road])], {}, [model], out)
    doc = json.loads((out / track_stage.STREET_LIGHTS).read_text())
    assert [d["station_m"] for d in doc["drawn"]][2:] == [125.0, 169.0, 225.0, 275.0, 325.0, 375.0]
    assert abs(doc["drawn"][0]["e"] - 25.0) >= sl.TREE_CLEAR_M and abs(doc["drawn"][1]["e"] - 75.0) >= sl.CLEAR_M
    assert set(scene.materials) >= {"street_light", "street_light_local"}
    assert (out / "street_light.png").exists()
    (work.root / mesh_stage.STAGE / mesh_stage.STREET_LIGHTS).unlink()
    assert track_stage._street_lights(work, c, sec, r.kerbs, [Scene(FRAME, [post])], {}, [model], out) is None
    assert not (out / track_stage.STREET_LIGHTS).exists()  # a stale one from an earlier run goes


def flat(name, x0, x1, y0, y1, h):
    corner = FRAME.to_ac(np.array([x0, x1, x0, x1], float), np.array([y0, y0, y1, y1], float), np.full(4, float(h)))
    return Mesh(name, "x", corner.astype(np.float32), np.tile(np.float32([0, 1, 0]), (4, 1)),
                np.zeros((4, 2), np.float32), np.array([[0, 1, 2], [1, 3, 2]]))


def beside_a_house(tmp_path, monkeypatch, p, *more):
    """The lights the track stage makes of the plan `p` on a flat street with raised ground beside it and a house, and
    the meshes `more`."""
    lights, build = [], sl.build
    monkeypatch.setattr(sl, "build", lambda got, *rest: lights.extend(got) or build(got, *rest))
    work = WorkDir(tmp_path)
    np.savez(work.stage(mesh_stage.STAGE) / mesh_stage.STREET_LIGHTS, **p.arrays())
    r, zero = road(), np.zeros(N)
    c = {"s": S, "xy": r.xy, "z": r.z, "heading": r.heading}
    sec = {"half_left": HALF, "half_right": HALF, "slope_left": zero, "slope_right": zero}
    model = RoadModel.from_arrays(S, r.xy, r.z, zero, zero, zero, HALF, HALF, zero, zero, False)
    out = tmp_path / track_stage.STAGE
    out.mkdir(exist_ok=True)
    scene = Scene(FRAME, [flat("1GRASS_T000", 0, 400, 4, 40, 10.75), flat("1FOOTWAY_000A", 0, 400, 4, 6, 10.25),
                          flat("BUILDING_ROOF_RED_E0N", 20, 32, 6.2, 20, 16.0), *more])
    track_stage._street_lights(work, c, sec, r.kerbs, [scene], {}, [model], out)
    return lights, json.loads((out / track_stage.STREET_LIGHTS).read_text())


def test_a_column_set_back_stands_on_the_built_ground_and_never_in_a_building(tmp_path, monkeypatch):
    wide = {"L": np.ones(N, bool), "R": np.zeros(N, bool)}
    (first, second, *_), told = beside_a_house(tmp_path, monkeypatch, planned(wide=wide))
    assert first.side == "L" and first.set_back and not 19.8 < first.e < 32.2  # due at 25 m, in the house
    assert second.e == pytest.approx(75.0) and second.n == pytest.approx(4.0 + kerbs.CHANNEL_M + sl.SET_BACK_M)
    assert second.h == pytest.approx(10.75) and told["drawn"][1]["set_back"] and told["set_back"] == told["lights"]


def test_columns_set_back_and_mapped_ones_both_stand_on_the_built_ground(tmp_path, monkeypatch):
    """A mapped one at its own place, in an awning's shade or not, and the rest where the rule has them."""
    wide = {"L": S > 200, "R": np.zeros(N, bool)}
    p = with_columns([(25.0, 7.0, 6.5, 1.5)], planned(wide=wide))
    lights, told = beside_a_house(tmp_path, monkeypatch, p)
    (real,), back = [q for q in lights if q.mapped], [q for q in lights if q.set_back]
    assert (real.e, real.n, real.h) == (25.0, 7.0, pytest.approx(10.75)) and not real.set_back
    assert back and all(q.h == pytest.approx(10.75) and q.e > 200 for q in back)
    assert told["mapped"] == 1 and told["set_back"] == len(back)


def test_no_column_stands_in_a_street_drawn_on_the_ground_beside_the_road(tmp_path, monkeypatch):
    """In Brisbane (Dec 2026) one in thirty stood in the asphalt of a street alongside."""
    street = flat("1GRASS_T001", 65, 85, 4, 12, 10.75)
    street.material = "terrain_street"
    in_it = {}
    for name, more in (("grass", ()), ("street", (street,))):
        (tmp_path / name).mkdir()
        _, told = beside_a_house(tmp_path / name, monkeypatch, planned(), *more)
        in_it[name] = sum(64.9 < d["e"] < 85.1 and d["n"] > 0 for d in told["drawn"])
        assert told["no_clear_place"] == 0
    assert in_it == {"grass": 1, "street": 0}


# -- mapped columns ----------------------------------------------------------------------------------------------------

def with_columns(columns, p=None, half=HALF):
    r = road()
    return sl.with_columns(p, S, r.xy, r.heading, half, half, columns)


def test_mapped_columns_stand_at_their_own_places_and_the_rule_lights_only_what_is_far_from_them():
    p = with_columns([(50.0, 7.0, 12.0, 4.5), (100.0, -9.5, 6.5, 0.0)], planned())
    lights, missed = sl.place(p, road(), ground=lambda e, n: 11.0)
    real = [q for q in lights if q.mapped]
    assert missed == 0 and [(q.e, q.n, q.h) for q in real] == [(50.0, 7.0, 11.0), (100.0, -9.5, 11.0)]
    assert [(q.kind.key, q.kind.height_m, q.kind.arm_m) for q in real] == [
        ("main", 12.0, 4.5), ("local", 6.5, sl.POST_TOP_ARM_M)]
    assert [q.inward.tolist() for q in real] == [pytest.approx([0, -1]), pytest.approx([0, 1])]
    ruled = [q.e for q in lights if not q.mapped]
    assert ruled and min(ruled) > 100.0 + sl.COVER_M - sl.MAX_SHIFT_M
    built = sl.build(lights, missed, FRAME)
    assert built.stats["mapped"] == 2 and built.records(S)[0]["height_m"] == 12.0


@pytest.mark.parametrize("tags, half, kind", [(RESIDENTIAL, HALF, sl.LOCAL), ({"highway": "primary"}, HALF, sl.MAIN)])
def test_a_column_of_unknown_height_and_arm_has_its_road_s_usual_ones(tags, half, kind):
    p = with_columns([(50.0, 7.0, np.nan, np.nan), (100.0, 7.0, 5.0, 0.0)], planned(tags))
    assert p.columns.shape[0] == 2 and not np.isnan(p.columns).any()
    first, second = (q for q in sl.place(p, road())[0] if q.mapped)
    assert (first.kind.height_m, first.kind.arm_m) == (kind.height_m, kind.arm_m)
    assert (second.kind.height_m, second.kind.arm_m) == (5.0, sl.POST_TOP_ARM_M)


def test_the_councils_lights_go_through_the_mirror_to_their_own_regions(tmp_path):
    from types import SimpleNamespace

    from mapcreator import regions
    from mapcreator.providers.councils import kerb_lines as kl
    from mapcreator.providers.councils import street_lights as csl

    perth = csl.rows([({"LIGHT_CATEGORY": "Pole singl"}, {"x": 391000.0, "y": 6463000.0}),
                      ({"LIGHT_CATEGORY": "Heritage l"}, {"x": 391020.0, "y": 6463000.0}),
                      ({"LIGHT_CATEGORY": "Bollard"}, {"x": 391030.0, "y": 6463000.0}),
                      ({"LIGHT_CATEGORY": "Pole singl"}, {})], csl.PERTH_POLES)
    launceston = csl.rows([({}, {"x": 511000.0, "y": 5411000.0})])
    path = tmp_path / "kerbs.sqlite"
    kl.write_mirror(path, {}, {}, lights={csl.PERTH_LIGHTS: perth, csl.LAUNCESTON_LIGHTS: launceston})
    settings = SimpleNamespace(kerb_lines=str(path))
    box = (390900.0, 6462900.0, 391100.0, 6463100.0)
    got = regions.australia(50).street_lights([box, box], settings)  # in two boxes, once
    assert np.array_equal(got[:, :4], [(391000, 6463000, np.nan, np.nan), (391020, 6463000, csl.POST_TOP_M, 0)],
                          equal_nan=True)
    assert regions.australia(50).street_lights_attribution.holder == "City of Perth"
    assert len(regions.TASMANIA.street_lights([(510900.0, 5410900.0, 511100.0, 5411100.0)], settings)) == 1
    assert regions.TASMANIA.street_lights_attribution.holder == "City of Launceston"
    assert regions.TASMANIA.street_lights([(526000.0, 5251000.0, 526500.0, 5251500.0)], settings) is None  # Hobart
    old = tmp_path / "old.sqlite"
    kl.write_mirror(old, {}, {})
    assert regions.australia(50).street_lights([box], SimpleNamespace(kerb_lines=str(old))) is None
    assert regions.australia(50).street_lights([box], SimpleNamespace(kerb_lines="")) is None


def test_columns_light_a_road_the_rule_leaves_dark():
    dark = planned(kerb=weights(0.0, 0.0))
    assert dark is None
    p = with_columns([(50.0, 6.0, 10.5, 3.0)], dark)
    lights, _ = sl.place(sl.Plan.from_arrays(p.arrays()), road(weights(0.0, 0.0)))
    assert [(q.e, q.n, q.mapped) for q in lights] == [(50.0, 6.0, True)]


def test_columns_of_another_road_past_the_ends_or_of_another_kind_change_nothing():
    p = planned()
    assert with_columns([(50.0, 4.0 + sl.COLUMN_REACH_M + 1, 6.5, 1.5), (-20.0, 6.0, 6.5, 1.5), (50.0, 6.0, 30.0, 0.0),
                         (50.0, 6.0, 1.0, 0.0), (50.0, 0.0, 6.5, 1.5)], p) is p
    assert with_columns([], None) is None


def test_a_plan_written_before_mapped_columns_still_reads():
    old = planned().arrays()
    del old["columns"]
    assert len(sl.Plan.from_arrays(old).columns) == 0


def test_a_mapped_column_moves_only_as_far_as_it_must_and_goes_if_that_isn_t_enough():
    p = with_columns([(50.0, 7.0, 6.5, 1.5)])
    (light,), _ = sl.place(p, road(), standing=[(50.0, 7.0)])
    assert sl.CLEAR_M <= np.hypot(light.e - 50, light.n - 7) <= sl.CLEAR_M + 0.5
    assert light.n >= 7.0  # never towards the road
    lights, missed = sl.place(p, road(), on_road=lambda en: np.ones(len(en), bool))
    assert not lights and missed == 1


def test_a_mapped_column_on_a_bridge_stands_on_its_parapet_at_the_deck_s_height():
    """The ground at its place is the river's, 12 m down; one mapped well past the parapet lights the road below."""
    p = with_columns([(50.0, 7.5, 6.5, 1.5), (100.0, -12.0, 6.5, 1.5), (200.0, 7.5, 6.5, 1.5)])
    deck = {side: (S >= 30.0) & (S <= 120.0) for side in "LR"}
    lights, missed = sl.place(p, road(), ground=lambda e, n: -2.0 if e < 150.0 else 10.0, parapets=deck)
    assert missed == 1 and [q.e for q in lights] == [50.0, 200.0]
    on, past = lights
    strip = HALF[0] + bridges.KERB_M  # the kerb strip is drivable, so the column's collider keeps off it
    assert strip + on.kind.column_d / 2 < on.n < strip + bridges.PARAPET_W
    assert on.h == pytest.approx(10.0 + bridges.KERB_RISE_M) and on.mapped and past.n == 7.5


@pytest.mark.parametrize("below, arm, moved", [(1.0, 1.5, 0.0), (3.0, 0.2, 0.0), (3.0, 1.5, 1.0), (3.0, 4.5, None)])
def test_a_mapped_column_down_a_bank_never_hangs_its_lantern_low_over_the_road(below, arm, moved):
    """It moves out until the lantern is off the road, and goes where that's too far."""
    p = with_columns([(50.0, HALF[0] + 1.0, 6.5, arm)])
    lights, missed = sl.place(p, road(), ground=lambda e, n: 10.0 - below)
    assert ([q.shift_m for q in lights], missed) == (([], 1) if moved is None else ([moved], 0))


def test_a_mapped_column_stands_clear_of_a_mouth_the_road_as_built_doesn_t_cover():
    """A slip ramp's nose island, or the ground just beyond a side road's mouth: the validator wants both clear."""
    p = with_columns([(50.0, 7.0, 6.5, 1.5)])
    gore = shapely.box(40.0, 4.0, 51.0, 8.0)
    (light,), missed = sl.place(p, road(), mouths=gore)
    half = (light.kind.column_d + sl.COLLIDER_OVER_M) / 2
    assert missed == 0 and light.mapped and 0 < light.shift_m <= sl.COLUMN_NUDGE_M
    assert not shapely.box(light.e - half, light.n - half, light.e + half, light.n + half).intersects(gore)
    lights, missed = sl.place(p, road(), mouths=shapely.box(40.0, 4.0, 60.0, 12.0))
    assert not lights and missed == 1
    (light,), _ = sl.place(p, road(), mouths=shapely.unary_union([]))
    assert light.shift_m == 0


def test_the_track_says_which_lights_are_estimated(tmp_path):
    work = WorkDir(tmp_path)
    for lights, mapped, line in ((5, 5, ""), (5, 3, track_stage.STREET_LIGHTS_PART_LINE),
                                 (5, 0, track_stage.STREET_LIGHTS_LINE)):
        work.write_json(track_stage.STAGE, track_stage.STREET_LIGHTS, {"lights": lights, "mapped": mapped})
        assert track_stage._lights_note(work) == line


def test_a_map_that_can_t_be_read_leaves_the_rule_s_lights(caplog):
    from types import SimpleNamespace

    def down(boxes, settings):
        raise OSError("no such file")

    c = {"xy": np.column_stack([S, np.zeros(N)])}
    assert mesh_stage.street_light_columns(SimpleNamespace(street_lights=down), None, c) == ((), [])
    assert "spaced by the rule" in caplog.text
    got, credits = mesh_stage.street_light_columns(SimpleNamespace(
        street_lights=lambda boxes, settings: np.ones((1, 4)), street_lights_attribution="credit"), None, c)
    assert len(got) == 1 and credits == ["credit"]
    assert mesh_stage.street_light_columns(SimpleNamespace(), None, c) == ((), [])


# -- OpenStreetMap's lights --------------------------------------------------------------------------------------------

def with_traced(columns, p=None, half=HALF):
    r = road()
    return sl.with_traced(p, S, r.xy, r.heading, half, half, columns)


def traced(*xs, n=6.0):
    """OSM's lights at these places along the road, their heights and arms not known."""
    return [(x, n if k % 2 else -n, np.nan, np.nan) for k, x in enumerate(xs)]


def test_a_run_of_osm_s_lights_stand_at_their_own_places_and_the_rule_takes_over_past_its_ends():
    p = with_traced(traced(100, 140, 180, 220), planned())
    assert np.flatnonzero(~p.lit).tolist() == list(range(75, 246))
    lights, _ = sl.place(p, road())
    assert [(q.e, q.n) for q in lights if q.mapped] == [(100, -6), (140, 6), (180, -6), (220, 6)]
    ruled = [q.e for q in lights if not q.mapped]
    assert min(ruled) < 100 and max(ruled) > 300
    assert min(abs(e - x) for e in ruled for x in (100, 220)) >= sl.TRACED_EDGE_M - sl.MAX_SHIFT_M
    assert {q.kind.height_m for q in lights} == {sl.LOCAL.height_m}


@pytest.mark.parametrize("columns", [
    [], traced(100, 140, 180),  # too few
    traced(20, 60, 100, 200, 240, 280),  # too few either side of a gap
    traced(100, 140, 180, 220, n=4.0 + sl.COLUMN_REACH_M + 1), traced(100, 140, 180, 220, n=0.5)])  # another road's; on it
def test_a_few_of_osm_s_lights_or_another_road_s_change_nothing(columns):
    p = planned()
    assert with_traced(columns, p) is p
    assert with_traced(columns, None) is None


def test_osm_s_lights_light_a_road_the_rule_leaves_dark_and_may_stand_a_little_inside_its_edge():
    p = with_traced(traced(100, 140, 180, 220, n=4.0 - sl.TRACED_INSIDE_M + 0.1))
    assert not p.lit.any() and len(p.columns) == 4
    lights, _ = sl.place(p, road(weights(0.0, 0.0)), on_road=lambda en: np.abs(en[:, 1]) < 3.0)
    assert len(lights) == 4 and all(q.mapped and abs(q.n) > 3.0 for q in lights)  # moved off the road as built


def test_a_council_s_lights_stand_first_and_osm_s_only_far_from_them():
    council = with_columns([(20.0, 7.0, 10.0, 3.0)], planned())
    p = with_traced(traced(40, 80, 120, 160, 200, 240, 280), council)
    assert p.columns[0].tolist() == council.columns[0].tolist()  # so the first are the council's, for the lists
    assert p.columns[1:, 2].tolist() == [160, 200, 240, 280]
    near = with_traced(traced(40, 60, 80, 100), council)
    assert near is council


def test_osm_s_lights_come_from_the_index_with_their_heights_and_only_those_on_a_column(tmp_path, monkeypatch, caplog):
    from types import SimpleNamespace

    from pyproj import Transformer

    from mapcreator import regions
    from mapcreator.providers.base import LONLAT_CRS
    from mapcreator.providers.osm import features, index

    east, north = 500_000.0, 5_800_000.0
    to = Transformer.from_crs(28355, LONLAT_CRS, always_xy=True)
    lamps = [{}, {"height": "10.5 m", "lamp_mount": "bent_mast"}, {"height": "tall", "lamp_mount": "straight_mast"},
             {"height": "0"}, {"support": "power_pole"}, {"lamp_mount": "high_mast"}, {"support": "wall"},
             {"tunnel": "yes"}, {"lamp_type": "floodlight"}, {"disused": "yes"}, {"indoor": "no"}]
    nodes = []
    for k, tags in enumerate(lamps):
        lon, lat = to.transform(east + 20 * k, north)
        nodes.append(f'<node id="{k + 1}" lon="{lon:.7f}" lat="{lat:.7f}"><tag k="highway" v="street_lamp"/>'
                     + "".join(f'<tag k="{a}" v="{b}"/>' for a, b in tags.items()) + "</node>")
    source, out = tmp_path / "x.osm", tmp_path / "i.sqlite"
    source.write_text('<osm version="0.6">' + "".join(nodes) + "</osm>", encoding="utf-8")
    index.build_index(source, out, reader="xml")
    boxes = [(east - 5, north - 5, east + 205, north + 5), (east + 15, north - 5, east + 45, north + 5)]  # overlapping
    for region in (regions.australia(55), regions.TASMANIA):
        got = region.traced_lights(boxes, SimpleNamespace(osm_index=str(out)))
        assert np.round((got[:, 0] - east) / 20).tolist() == [0, 1, 2, 3, 4, 10]
        nan = np.nan
        assert np.array_equal(got[:, 2:], [(nan, nan), (10.5, nan), (nan, 0), (nan, nan), (nan, nan), (nan, nan)],
                              equal_nan=True)
    lights = regions.australia(55).traced_lights
    assert lights(boxes, SimpleNamespace(osm_index="")) is None
    # An index from before they were kept: the rule alone.
    monkeypatch.setattr(features, "query", lambda *a: (_ for _ in ()).throw(index.IndexUnavailable("old")))
    assert lights(boxes, SimpleNamespace(osm_index=str(out))) is None and "old" in caplog.text


def test_osm_s_lights_that_can_t_be_read_leave_the_rule_s(caplog):
    from types import SimpleNamespace

    def down(boxes, settings):
        raise OSError("no such file")

    c = {"xy": np.column_stack([S, np.zeros(N)])}
    assert len(mesh_stage.traced_lights(SimpleNamespace(traced_lights=down), None, c)) == 0
    assert "spaced by the rule" in caplog.text
    assert len(mesh_stage.traced_lights(SimpleNamespace(), None, c)) == 0
    assert len(mesh_stage.traced_lights(SimpleNamespace(traced_lights=lambda b, s: np.ones((2, 4))), None, c)) == 2


def test_a_track_with_a_council_s_lights_and_osm_s_credits_both_and_ships_the_list_of_them(tmp_path):
    from mapcreator.providers.base import OSM_STREET_LIGHTS
    from mapcreator.providers.councils import street_lights as csl
    from mapcreator.regions import australia

    at = np.array([500_000.0, 5_800_000.0])
    c = {"s": S, "xy": np.column_stack([S, np.zeros(N)]) + at, "heading": np.zeros(N)}
    sec = {"half_left": HALF, "half_right": HALF}
    moved = lambda rows: [(e + at[0], n + at[1], h, a) for e, n, h, a in rows]  # noqa: E731
    council = sl.with_columns(planned(), S, c["xy"], c["heading"], HALF, HALF, moved([(20.0, 7.0, 10.0, 3.0)]))
    credit, run = csl.ATTRIBUTIONS[csl.LAUNCESTON_LIGHTS], moved(traced(200, 240, 280, 320))
    listed = tmp_path / "combined_street_lights.geojson"

    def added(plan, credits, lights):
        return mesh_stage.with_traced_lights(plan, credits, lights, c, sec, australia(55), tmp_path)

    assert added(council, [credit], ()) == (council, [credit])
    assert added(council, [credit], run[:3]) == (council, [credit])  # too few to use
    plan, credits = added(planned(), [], run)  # OSM's alone: credited, and no list to ship
    assert len(plan.columns) == 4 and credits == [OSM_STREET_LIGHTS] and not listed.exists()
    plan, credits = added(council, [credit], run)
    assert len(plan.columns) == 5 and credits == [credit, OSM_STREET_LIGHTS]
    doc = json.loads(listed.read_text(encoding="utf-8"))
    assert [f["properties"]["sources"][0] == credit.dataset for f in doc["features"]] != [] and len(doc["features"]) == 5
    assert len(doc["sources"]) == 2 and doc["features"][0]["properties"]["height_m"] == 10.0


# -- roundabouts -------------------------------------------------------------------------------------------------------

def on_a_ring(split=False, tags=RESIDENTIAL, kerbed=True, blocked=None):
    """The lights of a town roundabout (`test_roundabouts.built_town`), its plan's rings, and its ground as built."""
    import test_roundabouts as tr

    _, c, sec, rings, _, _, _, kb, _, meshes, _ = tr.divided_built(town=True) if split else tr.built_town()
    n = len(c["s"])
    k = kb.k if kerbed else {side: np.zeros(n) for side in "LR"}
    if not kerbed:
        rings = [{key: v for key, v in r.items() if key != "kerb"} for r in rings]
    p = sl.plan(c["s"], np.zeros(n, int), [tags], sec["half_left"], sec["half_right"], k, blocked=blocked)
    if p is None:
        return None, [], rings, meshes, c, tr.FRAME
    r = signals._Road(c["s"], c["xy"], c["z"], c["heading"], sec["half_left"], sec["half_right"], sec["slope_left"],
                      sec["slope_right"], kb if kerbed else None)
    lit = sl.rings_for(rings, p)
    return sl.place(p, r, rings=lit), lit, rings, meshes, c, tr.FRAME


@pytest.mark.parametrize("split", [False, True])
def test_a_town_roundabout_is_lit_along_the_route_s_arc_and_round_the_rest_of_the_ring(split):
    (lights, _), lit, (ring,), meshes, c, frame = on_a_ring(split)
    a, b = lit[0].arc
    arc = [p for p in lights if p.ring is None and a <= p.i <= b]
    rest = [p for p in lights if p.ring is not None]
    assert arc and rest and {p.side for p in arc + rest} == {lit[0].side}
    assert max(np.diff([a, *(p.i for p in arc), b])) <= 1.5 * sl.RING_SPACING_M  # the car's own way round has no dark hole
    # All outside the ring, clear of each other, each standing on the footpath as built and off every road.
    middle = np.array(ring["centre"])
    for p in rest:
        assert np.hypot(p.e - middle[0], p.n - middle[1]) > ring["radius_m"]
        assert all(np.hypot(p.e - q.e, p.n - q.n) >= sl.RING_LIGHTS_M for q in lights if q is not p)
        assert np.dot(p.inward, middle - (p.e, p.n)) > 0
    xy = np.array([(p.e, p.n) for p in arc + rest])
    top = stub_closures.TopSurface(meshes, frame, [(*(xy.min(axis=0) - 5), *(xy.max(axis=0) + 5))],
                                   prefixes=stub_closures.GROUND_PREFIXES + (kerbs.FOOTWAY,))
    for p in arc + rest:
        assert float(top(p.e, p.n)) == pytest.approx(p.h, abs=0.05)
    built_lights = sl.build(lights, 0, frame)
    roads = [m for m in meshes if validate.is_road_mesh(m.name)]
    assert validate.drop_colliders_on_road(built_lights.meshes, roads)[1] == []
    assert built_lights.stats["on_rings"] == len(rest)
    rec = built_lights.records(c["s"])
    assert [("ring" in d, "station_m" in d) for d in rec] == [(p.ring is not None, p.ring is None) for p in lights]


@pytest.mark.parametrize("arc", [(a, a + 44) for a in range(20, 330, 13)])
@pytest.mark.parametrize("tags,kind", [(RESIDENTIAL, sl.LOCAL), ({"highway": "secondary"}, sl.MAIN)])
def test_a_street_s_own_lights_leave_no_dark_patch_either_side_of_a_ring(arc, tags, kind):
    got = sl.due(S, planned(tags), [sl.Ring(0, "R", arc, kind, road(), np.ones(N, bool))])
    d = np.array([d for d, _, _ in got])
    on = np.array([only is not None for _, _, only in got])
    assert d[on].tolist() == [arc[0] + 11.0, arc[0] + 33.0]
    beside = np.diff(d)[on[1:] != on[:-1]]  # between an arc's light and the street's next
    assert (beside >= sl.RING_APART_M).all() and (beside <= sl.RING_NEXT_M * 1.1 + 0.5).all()
    assert np.diff(d).max() <= kind.spacing_m * 1.1 and (np.diff(d) > 0).all()
    assert d[0] <= max(kind.spacing_m / 2 * 1.1, arc[0] + 11.0) and N - 1 - d[-1] <= kind.spacing_m


def test_a_street_s_spacings_are_shortened_to_fit_up_to_a_ring_and_run_as_ever_past_it():
    ring = sl.Ring(0, "R", (180, 224), sl.LOCAL, road(), np.ones(N, bool))
    got = [d for d, _, _ in sl.due(S, planned(), [ring])]
    before, after = [d for d in got if d < 191], [d for d in got if d > 213]
    assert len(before) == 4 and 191 - before[-1] <= sl.RING_NEXT_M
    assert after[0] == pytest.approx(213 + sl.RING_NEXT_M, abs=0.5)
    assert np.allclose(np.diff(after), sl.LOCAL.spacing_m, atol=0.5)


def test_a_street_with_no_ring_keeps_its_spacing_from_each_end_of_each_lit_stretch():
    p = planned()
    p.lit[150:220] = False
    assert [d for d, _, _ in sl.due(S, p)] == pytest.approx([25, 75, 125, 245, 295, 345, 395])


def test_a_roundabout_tagged_unlit_or_out_in_the_country_has_no_lights():
    assert on_a_ring(tags={"highway": "residential", "lit": "no"})[0] is None
    assert on_a_ring(kerbed=False)[0] is None


def test_an_unkerbed_roundabout_tagged_lit_has_its_lights_on_the_verge():
    (lights, _), lit, *_ = on_a_ring(kerbed=False, tags={"highway": "secondary", "lit": "yes"})
    assert any(p.ring is not None for p in lights)
    road = lit[0].road
    p = next(p for p in lights if p.ring is not None)
    assert np.hypot(*(road.xy[p.i] - (p.e, p.n))) == pytest.approx(road.half[p.side][p.i] + sl.VERGE_OFFSET_M, abs=0.01)


def test_on_the_arc_a_light_may_stand_right_up_to_a_side_road_s_mouth(monkeypatch):
    import test_roundabouts as tr

    from mapcreator.core import junctions, roundabouts

    _, c, sec, (ring,), plan, *_ = tr.built_town()
    s = c["s"]
    a, b = ring["mouth"]["rows"]
    side = "R" if ring["island_side"] == "left" else "L"
    # A side road on the arc's outer side, as wide as they come, and the same one out on the street.
    def mouth(at, margin):
        return {k: (np.abs(s - at) <= 6.0 + margin) & (k == side) for k in "LR"}

    middle, street = float(s[(a + b) // 2]), float(s[a] - 80.0)
    wide = {k: mouth(middle, 5.0)[k] | mouth(street, 5.0)[k] for k in "LR"}
    own = junctions.Mouth({"id": -1}, side, middle, middle - 6.0, middle + 6.0, np.zeros((2, 2)), 3.0, None)
    ramp = {k: (np.abs(s - middle - 12.0) <= 2.0) & (k == side) for k in "LR"}
    monkeypatch.setattr(junctions, "mouths", lambda *args, margin_m, **kw: [own] if margin_m == 0.0 else [])
    got = mesh_stage.up_to_mouths_on_arcs({k: wide[k] | ramp[k] for k in "LR"}, [own.junction], plan, [ring], c, sec,
                                          ramp)
    arc = roundabouts.cam_mask([ring], s)
    assert (got[side][arc] == (mouth(middle, 0.0)[side] | ramp[side])[arc]).all()
    assert (got[side][~arc] == wide[side][~arc]).all() and got[side][~arc].any()
    assert got["L" if side == "R" else "R"][arc].all()  # the island's side


# -- mapped lights on timber poles -------------------------------------------------------------------------------------

def drawn_poles(*xy, height=11.0):
    """Power poles as the scenery stage draws them, standing on level ground 10 m up."""
    lines = [power.Line(np.array(xy, float), "distribution", 11.0)]
    plan = power.plan(lines, np.column_stack([S, np.zeros(N)]), 4.0)
    built, _ = power.meshes(plan, lambda e, n: np.full(np.shape(e), 10.0), FRAME, np.full(len(plan.supports), 5.0))
    return [m for m in built if m.name.startswith("POWER_POLES")]


def test_the_power_poles_are_read_back_from_their_meshes_one_row_each():
    got = sl.power_poles(drawn_poles((40.0, 7.0), (90.0, 8.0), (140.0, 7.5)), FRAME)
    got = got[np.argsort(got[:, 0])]
    assert got[:, :2] == pytest.approx(np.array([(40.0, 7.0), (90.0, 8.0), (140.0, 7.5)]), abs=0.02)
    assert (got[:, 2] > 20.9).all()  # 11 m poles
    assert sl.power_poles([], FRAME).shape == (0, 3)


def test_a_mapped_light_on_a_timber_pole_hangs_from_the_power_pole_drawn_there():
    p = with_columns([(50.0, 7.0, 8.0, 1.5, 1.0)])
    (light,), missed = sl.place(p, road(), poles=[(52.0, 8.0, 21.0)], standing=[(52.0, 8.0)], ground=lambda e, n: 10.0)
    assert (light.e, light.n, light.kind.height_m, light.on_power_pole, missed) == (52.0, 8.0, 8.0, True, 0)
    built = sl.build([light], 0, FRAME)
    assert built.stats["on_power_poles"] == 1 and built.records(S)[0]["pole"] == "power"
    assert all(m.renderable for m in built.meshes)  # the pole has a collider of its own
    low = min(float(m.positions[:, 1].min()) for m in built.meshes)
    assert low > 17.0  # and nothing but the arm and the lantern is drawn


def test_a_light_never_hangs_above_a_power_pole_s_crossarm():
    p = with_columns([(50.0, 7.0, 12.0, 3.0, 1.0)])
    (light,), _ = sl.place(p, road(), poles=[(50.0, 7.0, 19.0)], ground=lambda e, n: 10.0)
    assert light.h + light.kind.height_m == pytest.approx(19.0 - sl.POLE_CLEAR_M)


@pytest.mark.parametrize("poles", [(), [(50.0, 7.0 + sl.POLE_REACH_M + 0.5, 21.0)], [(50.0, -3.0, 21.0)]])
def test_without_a_power_pole_beside_it_a_timber_light_has_a_timber_pole_of_its_own(poles):
    p = with_columns([(50.0, 7.0, 8.0, 1.5, 1.0)])
    (light,), _ = sl.place(sl.Plan.from_arrays(p.arrays()), road(), poles=poles, ground=lambda e, n: 10.0)
    assert (light.e, light.n, light.timber, light.on_power_pole) == (50.0, 7.0, True, False)
    built = sl.build([light], 0, FRAME)
    assert built.stats["on_timber_poles"] == 1 and any(not m.renderable for m in built.meshes)
    top = max(float(m.positions[:, 1].max()) for m in built.meshes if m.renderable)
    assert top == pytest.approx(18.0 + sl.POLE_OVER_M, abs=0.01)


def test_a_steel_column_keeps_clear_of_a_power_pole_and_never_hangs_from_it():
    p = with_columns([(50.0, 7.0, 8.0, 1.5)])
    (light,), _ = sl.place(p, road(), poles=[(50.0, 7.5, 21.0)], standing=[(50.0, 7.5)])
    assert not light.timber and np.hypot(light.e - 50.0, light.n - 7.5) >= sl.CLEAR_M
