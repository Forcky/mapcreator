"""Vineyards, orchards and crops in rows (`core.farm_rows`): what the land use maps give, where the rows stand, and what
the track stage keeps of them."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import farm_rows as fr
from mapcreator.core import grass, scenery, treefx, validate
from mapcreator.core.scene import LocalFrame, Mesh, Scene
from mapcreator.pipeline import mesh_stage, scenery_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.tas_list import land_use

S = np.arange(0.0, 1001.0, 2.0)
ROAD = np.column_stack([S, np.zeros(len(S))])
C = {"s": S, "xy": ROAD, "z": np.zeros(len(S)), "heading": np.zeros(len(S))}
SEC = {"half_left": np.full(len(S), 3.0), "half_right": np.full(len(S), 3.0)}
FRAME = LocalFrame(0.0, 0.0, 0.0)
NONE = np.zeros((0, 2))
VERGE = shapely.LineString(ROAD).buffer(3.0 + fr.ROAD_CLEAR_M, cap_style="flat")


def FLAT(x, y):
    return np.zeros(len(x))


def NO_WATER(x, y):
    return np.full(len(x), np.nan)


def field(kind, box=(200, 12, 400, 112)):
    return fr.Farm(shapely.box(*box), kind)


def built(kind, box=(200, 12, 400, 112), **kw):
    return fr.build(fr.strips([field(kind, box)], ROAD, VERGE, NONE), C, SEC, FRAME, kw.pop("ground", FLAT), **kw)


@pytest.mark.parametrize("alum, commodity, kind", [
    (449, "GRAPES WINE", fr.VINES), (349, "", fr.VINES), (440, "GRAPES WINE", fr.VINES),
    (441, "CHERRIES", fr.ORCHARD), (440, "UNKNOWN", fr.ORCHARD), (440, "APPLES", fr.ORCHARD),
    (442, "OLIVES", fr.OLIVES), (443, "WALNUTS", fr.NUTS), (348, "", fr.CITRUS), (445, "BLUEBERRIES", fr.BERRIES),
    (445, "STRAWBERRIES", None), (331, "", fr.CEREAL), (444, "", fr.VINES), (432, "", None), (433, "LUCERNE", None),
    (320, "", None), (210, "", None), (0, "", None)])
def test_only_what_grows_in_rows_is_drawn(alum, commodity, kind):
    assert fr.kind_of(alum, commodity) == kind


def test_an_unnamed_crop_is_drawn_by_a_lot_that_never_changes():
    kinds = [fr.kind_of(430, "", k) for k in range(300)]
    assert set(kinds) == set(fr.CROPS) and kinds == [fr.kind_of(430, "", k) for k in range(300)]
    assert fr.GREEN not in {fr.kind_of(330, "", k) for k in range(300)}  # nothing green in a dryland paddock in summer


@pytest.mark.parametrize("deg", [0, 30, 75, 90, 160])
def test_rows_run_along_the_paddocks_long_side(deg):
    poly = shapely.affinity.rotate(shapely.box(0, 0, 300, 120), deg, origin=(0, 0))
    assert abs((np.degrees(fr.direction(poly)) - deg + 90) % 180 - 90) < 0.5


@pytest.mark.parametrize("kind", fr.STRIPS)
def test_rows_stand_in_their_paddock_clear_of_the_road_and_of_real_trees(kind):
    farm, tree = field(kind, (200, 4, 400, 104)), np.array([[300.0, 30.0]])
    rows = fr.strips([farm], ROAD, VERGE, tree)[kind]
    lines = shapely.linestrings(np.stack([rows.a, rows.b], axis=1))
    inside = farm.polygon.buffer(-fr.SPECS[kind].headland_m + 0.01)
    assert len(rows) > 20 and shapely.covers(inside, lines).all() and not shapely.intersects(VERGE.buffer(-0.01), lines).any()
    assert shapely.distance(lines, shapely.Point(tree[0])).min() > fr.TRUNK_CLEAR_M - 0.01
    offs = np.unique(rows.a[:, 1].round(3))
    assert np.allclose(np.diff(offs), fr.SPECS[kind].spacing_m, atol=0.01)
    if kind in fr.CROPS:
        assert rows.a[:, 1].max() <= fr.CROP_REACH_M


def test_a_farm_out_of_reach_draws_nothing_and_every_farm_that_draws_something_is_in_reach():
    for kind in fr.SPECS:
        for y in (12, 30, 60, 295, 305, 700):
            farm = field(kind, (200, y, 400, y + 100))
            drawn = (any(len(r) for r in fr.strips([farm], ROAD, None, NONE).values())
                     or len(fr.trees([farm], ROAD, S, None, NONE, np.random.default_rng(1))) > 0)
            assert fr.within_reach([farm], ROAD) == (y < 300) and (not drawn or y < 300)
    assert not fr.within_reach([field(fr.VINES, (200, 12, 220, 22))], ROAD)  # too small
    assert not fr.within_reach([], ROAD)


def test_far_rows_are_one_strip_and_near_ones_five():
    stats = built(fr.VINES, (200, 12, 400, 300))
    near = sum(len(m.triangles) for m in stats.meshes if m.name.startswith("FARM_VINES_") and "_FAR_" not in m.name)
    far = sum(len(m.triangles) for m in stats.meshes if m.name.startswith("FARM_VINES_FAR"))
    rows = fr.strips([field(fr.VINES, (200, 12, 400, 300))], ROAD, VERGE, NONE)[fr.VINES]
    assert near == 10 * rows.near.sum() and far == 4 * (~rows.near).sum()
    length = np.hypot(*(rows.b - rows.a).T)
    assert length[~rows.near].mean() > 1.8 * fr.CELL_M and length[rows.near].max() <= fr.CELL_M + 0.01


@pytest.mark.parametrize("kind", fr.STRIPS)
def test_a_strip_shows_a_face_to_each_side_and_its_picture_is_upright(kind):
    """The game culls back faces, so the triangles' winding decides who sees a row."""
    for m in built(kind).meshes:
        if not m.name.startswith("FARM_") or "POSTS" in m.name:
            continue
        p = np.asarray(m.positions, float)[m.triangles]
        up = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        up /= np.linalg.norm(up, axis=1)[:, None]
        assert (up[:, 2] > 0.9).any() and (up[:, 2] < -0.9).any()
        assert (up[:, 1] > -0.1).all()  # a top faces the sky
        # The leaves outside a row's middle face outwards, and are lit so.
        n = np.asarray(m.normals, float)[m.triangles[:, 0]]
        lit = np.abs(n[:, 2]) > 0.1
        assert (np.sign(n[lit][:, 2]) == np.sign(up[lit][:, 2])).all()
        v, y = np.asarray(m.uvs)[:, 1], np.asarray(m.positions)[:, 1]
        upright = np.abs(up[:, 1]) < 0.5
        t = m.triangles[upright]
        assert (v[t][np.arange(len(t)), y[t].argmax(1)] < v[t][np.arange(len(t)), y[t].argmin(1)]).all()


def test_rows_follow_the_ground_and_go_where_there_is_none():
    b = built(fr.VINES, ground=lambda x, y: np.where(x > 300, np.nan, 0.1 * x))
    row = np.concatenate([m.positions for m in b.meshes if m.name.startswith("FARM_VINES")])
    assert row[:, 0].max() <= 300
    height = row[:, 1] - 0.1 * row[:, 0]
    assert height.min() > -0.1 and height.max() < 2.0
    steep = built(fr.VINES, ground=lambda x, y: np.where(x > 300, 0.9 * x, 0.0))
    assert max(m.positions[:, 0].max() for m in steep.meshes if "POSTS" not in m.name) <= 306


@pytest.mark.parametrize("kind", fr.STRIPS)
def test_no_strip_hangs_over_a_hollow_or_is_buried_in_a_hump(kind):
    def ground(x, y):
        return 0.5 * np.sin(np.asarray(x) / 4.0)

    for m in built(kind, ground=ground).meshes:
        if not m.name.startswith("FARM_") or "POSTS" in m.name:
            continue
        p = np.asarray(m.positions, float)
        # Between each strip's two feet, the ground is never far off the straight line.
        xa, xb = p[::4, 0], p[1::4, 0]
        assert np.abs((ground(xa, None) + ground(xb, None)) / 2 - ground((xa + xb) / 2, None)).max() < 0.08


def test_an_orchards_cards_across_the_row_follow_a_side_slope():
    b = built(fr.ORCHARD, (200, 12, 400, 112), ground=lambda x, y: 0.4 * np.asarray(y))
    p = np.concatenate([m.positions for m in b.meshes]).reshape(-1, 4, 3)
    across = p[np.ptp(p[:, :, 2], axis=1) > 1]
    assert len(across) and np.abs(across[:, :2, 1] - 0.4 * -across[:, :2, 2] + fr.SINK_M).max() < 0.01


def test_nothing_stands_in_water_or_on_the_roads_side_of_a_fence():
    dam = shapely.box(250, 30, 300, 60)
    fence = np.array([[150.0, 20.0], [450.0, 20.0]])
    b = built(fr.VINES, clear=lambda xy: fr.beyond_fences(xy, [fence], ROAD),
              water=lambda x, y: np.where(shapely.contains_xy(dam, x, y), 0.0, np.nan))
    pos = np.concatenate([m.positions for m in b.meshes])
    assert (-pos[:, 2]).min() > 20 + fr.FENCE_CLEAR_M - 0.3
    assert not shapely.contains_xy(dam.buffer(-6.1), pos[:, 0], -pos[:, 2]).any()


def test_a_fence_far_from_a_point_says_nothing_about_it():
    fence = np.array([[150.0, 20.0], [200.0, 20.0]])
    xy = np.array([[170.0, 10], [170, 21], [170, 25], [400, 10], [170, 200]])
    assert fr.beyond_fences(xy, [fence], ROAD).tolist() == [False, False, True, True, True]


def test_end_posts_are_solid_only_within_a_cars_reach():
    b = built(fr.VINES, (200, 12, 400, 112))
    solid = [m for m in b.meshes if m.name.startswith(fr.POST_COLLIDER)]
    x = np.concatenate([m.positions for m in solid])
    ends = b.stats[fr.VINES]["end_posts_solid"]
    # Two ends to each row whose posts are in reach of the road's edge, 3 m out.
    rows = np.arange(12 + 1.25, 112, 2.5)
    assert ends == 2 * ((rows >= 17) & (rows <= 3 + scenery.TRUNK_REACH_M)).sum()
    assert -x[:, 2].min() < 3 + scenery.TRUNK_REACH_M + 0.1
    assert all(m.name.startswith(dict(validate.NET_COLLIDERS)["tree"]) for m in solid)


@pytest.mark.parametrize("kind", fr.TREES)
def test_orchards_stand_in_rows_within_the_budget(kind):
    farms = [field(kind, (0, 4, 1000, 300))]
    rng = np.random.default_rng(1)
    t = fr.trees(farms, ROAD, S, VERGE, np.array([[500.0, 50.0]]), rng)
    spec = fr.SPECS[kind]
    assert 100 < len(t) <= fr.MAX_TREES_PER_KM * 1.01
    assert not shapely.intersects(VERGE.buffer(-0.5), shapely.points(t.xy)).any()  # a trunk is planted a little off
    assert np.hypot(*(t.xy - [500, 50]).T).min() > fr.TRUNK_CLEAR_M
    off = (t.xy[:, 1] - 4) % spec.spacing_m
    assert np.abs(off - off.mean()).max() < 0.5
    assert spec.model in treefx.PLANTED or treefx.model(spec.model)


def test_an_orchard_is_models_by_the_road_and_strips_behind_with_no_gap_or_overlap():
    farms = [field(fr.ORCHARD, (200, 4, 400, 104))]
    t = fr.trees(farms, ROAD, S, VERGE, NONE, np.random.default_rng(1))
    rows = fr.strips(farms, ROAD, VERGE, NONE)[fr.ORCHARD]
    assert t.xy[:, 1].max() < fr.FRONT_M + 0.5 < rows.a[:, 1].min() + 0.5
    lines = np.unique(np.r_[t.xy[:, 1].round(0), rows.a[:, 1].round(0)])
    assert np.diff(lines[np.r_[True, np.diff(lines) > 1.5]]).max() <= fr.SPECS[fr.ORCHARD].spacing_m + 1
    # Rows square to the road: each is cut at one length's end.
    farms = [field(fr.ORCHARD, (200, 4, 260, 204))]
    t = fr.trees(farms, ROAD, S, VERGE, NONE, np.random.default_rng(1))
    rows = fr.strips(farms, ROAD, VERGE, NONE)[fr.ORCHARD]
    first = np.minimum(rows.a[:, 1], rows.b[:, 1]).min()
    assert 0 <= first - t.xy[:, 1].max() + 0.4 < fr.SPECS[fr.ORCHARD].along_m + 0.8


@pytest.mark.parametrize("name", treefx.PLANTED)
def test_orchard_models_are_light(name):
    m = treefx.model(name)
    height, radius = m.box
    assert 3 < height < 5 and radius < 3.5
    counts = [sum(len(g.tri) for g in lod.values()) for lod in m.lods]
    assert counts[0] < 2000 and counts[-1] < 400 and counts == sorted(counts, reverse=True)
    assert treefx.MODEL_LOD_ENDS_M[name] == treefx.PLANTED_LOD_ENDS_M


def test_the_maps_own_low_crowns_go_and_a_tall_shelter_belt_stays():
    farms = [field(fr.VINES), field(fr.ORCHARD, (500, 12, 700, 112)), field(fr.GREEN, (800, 12, 900, 112))]
    xy = np.array([[300.0, 50], [310, 50], [600, 50], [610, 50], [850, 50], [450, 50]])
    h = np.array([3.0, 12.0, 4.0, 15.0, 3.0, 3.0])
    assert fr.own_crowns(farms, xy, h, real=True).tolist() == [True, False, True, False, False, False]
    assert fr.own_crowns(farms, xy, h, real=False).tolist() == [True, True, True, True, False, False]


def test_crops_are_laid_over_pasture_alone():
    areas = [(shapely.box(0, 0, 100, 100), grass.PASTURE), (shapely.box(100, 0, 200, 100), grass.FOREST)]
    g = grass.GroundMap(grass.with_crops(areas, [(shapely.box(50, 0, 150, 100), grass.CROP_GREEN)]))
    got = g.classes(np.array([[25.0, 50], [75, 50], [125, 50]])).tolist()
    assert got == [grass.PASTURE, grass.CROP_GREEN, grass.FOREST]
    assert grass.with_crops(areas, []) is areas


# -- the maps ------------------------------------------------------------------------------------------------------------

def feature(oid, code, commodity="UNKNOWN", source="Field survey", box=(0, 0, 100, 100)):
    x0, y0, x1, y1 = box
    return {"attributes": {"OBJECTID": oid, "LU_CODEN": code, "COMMOD_DESC": commodity, "SOURCE_DATA": source},
            "geometry": {"rings": [[[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]]]}}


def test_paddocks_drawn_over_google_or_esri_imagery_are_never_used():
    got = land_use.from_features([feature(1, 449, "GRAPES WINE", "WineTas"), feature(2, 441, "APPLES", "Google Earth"),
                                  feature(3, 441, "APPLES", "ESRI World Imagery"), feature(1, 449, "GRAPES WINE"),
                                  feature(4, 441, "APPLES", None), feature(5, 420)])
    assert [f.kind for f in got] == [fr.VINES, fr.ORCHARD]


def test_a_paddock_the_server_simplified_to_nothing_is_left_out():
    empty = feature(1, 449, "GRAPES WINE")
    empty["geometry"]["rings"] = [[[0, 0], [1, 1], [0, 0]]]
    assert land_use.from_features([empty, {"attributes": feature(2, 449)["attributes"], "geometry": None}]) == []


# -- between the stages ----------------------------------------------------------------------------------------------------

def stage(tmp_path, farms, fords=()):
    out = WorkDir(tmp_path).stage(scenery_stage.STAGE)
    trees = scenery.Trees(np.array([[500.0, 12.0], [900.0, -20.0]]), np.full(2, 20.0))
    scenery_stage._tree_fx(trees, np.zeros(2), FRAME, np.random.default_rng(3), out)
    before = dict(np.load(out / "treefx" / "placement.npz"))
    job = SimpleNamespace(track_id="t", layouts=SimpleNamespace(value="both"))
    credits = []
    summary, solid = scenery_stage._farm_rows(fr.FarmMap(farms, ("the map",)) if farms else None, None, job, C, SEC,
                                              trees.xy, FLAT, FRAME, out, credits, None, [VERGE], fords=fords)
    return before, dict(np.load(out / "treefx" / "placement.npz")), summary, solid, credits


def scene():
    pos = np.array([[-50.0, 0, 350], [1050, 0, 350], [1050, 0, -350], [-50, 0, -350]])
    ground = Mesh("1GRASS_T000", "grass", pos, np.tile([0.0, 1, 0], (4, 1)), np.zeros((4, 2)),
                  np.array([[0, 1, 2], [0, 2, 3]]))
    dam = Mesh("WATER_000", "water", pos * [0.05, 1, 0.05] + [300, 0.1, -30], np.tile([0.0, 1, 0], (4, 1)),
               np.zeros((4, 2)), np.array([[0, 1, 2], [0, 2, 3]]))
    return Scene(FRAME, [ground, dam])


def test_orchard_trees_join_the_tree_list_and_change_no_tree(tmp_path):
    before, after, summary, solid, credits = stage(tmp_path, [field(fr.ORCHARD, (200, 4, 400, 104)), field(fr.OLIVES, (500, 4, 700, 200))])
    n = len(before["pos"])
    assert np.array_equal(before["pos"], after["pos"][:n]) and np.array_equal(before["model"], after["model"][:n])
    assert summary["trees"] == len(after["pos"]) - n and credits == ["the map"]
    assert {str(after["names"][k]) for k in np.unique(after["model"][n:])} == {"orchard_tree", "tea_tree"}
    assert (tmp_path / "04b_scenery" / "treefx" / "orchard_tree.bin").exists()
    assert summary["colliders"] > 10 and all(m.name.startswith(scenery_stage.ORCHARD_MESH) for m in solid)


def test_the_track_stage_builds_the_rows_and_drops_what_stands_in_a_dam_or_before_a_fence(tmp_path):
    farms = [field(fr.VINES, (500, 12, 700, 112)), field(fr.ORCHARD, (200, 4, 400, 104)), field(fr.CEREAL, (720, 12, 900, 112))]
    _, after, summary, solid, _ = stage(tmp_path, farms)
    work = WorkDir(tmp_path)
    work.write_json(mesh_stage.STAGE, mesh_stage.FENCES, {"fences": [{"line": [[150.0, 12.0], [450.0, 12.0]]}]})
    ground = track_stage._FarmGround(work, C, scene())
    scenes = [Scene(FRAME, list(solid))]
    count = lambda: sum(len(m.positions) for m in scenes[0].meshes) // (2 * scenery.TRUNK_SIDES)  # noqa: E731
    was = count()
    gone = np.array(ground.drop_orchard_trees(scenes))
    dam = (np.abs(gone[:, 0] - 325) <= 27.5) & (np.abs(gone[:, 1] + 30) <= 17.5)
    assert dam.sum() > 20 and (~dam).sum() > 20 and (-gone[~dam][:, 1] <= 12 + fr.FENCE_CLEAR_M + 0.01).all()
    assert 0 < count() < was
    summary = {}
    rows = ground.scene(SEC, tmp_path, summary)
    assert set(summary["farm_rows"]) == {fr.VINES, fr.CEREAL, fr.ORCHARD}
    assert set(rows.materials) == {fr.ROW_MATERIAL, fr.CROP_MATERIAL, fr.ORCHARD_MATERIAL, fr.POST_MATERIAL} == set(rows.textures)


def test_attribution_says_the_rows_are_estimates_and_a_rebuild_without_takes_it_away(tmp_path):
    stage(tmp_path, [field(fr.VINES)])
    work = WorkDir(tmp_path)
    assert track_stage._farm_note(work) == fr.NOTE
    track_stage._write_attribution(tmp_path, [], "T", farm_note=track_stage._farm_note(work))
    assert all(line in (tmp_path / "ATTRIBUTION.txt").read_text(encoding="utf-8") for line in fr.NOTE)
    assert json.loads((work.root / scenery_stage.STAGE / scenery_stage.FARM_ROWS).read_text())["rows_km"][fr.VINES] > 1
    assert stage(tmp_path, [])[2:4] == ({}, [])
    assert track_stage._farm_note(work) == () and track_stage._FarmGround(work, C, scene()).scene(SEC, tmp_path, {}) is None


def test_a_land_use_failure_costs_only_the_rows():
    def broken(*a, **k):
        raise OSError("down")

    assert scenery_stage._farms(SimpleNamespace(farms=broken), None, ROAD) is None
    assert scenery_stage._farms(SimpleNamespace(), None, ROAD) is None


# -- the mainland, from OpenStreetMap ----------------------------------------------------------------------------------------

def test_osms_paddocks_come_first_and_the_land_use_map_fills_in(tmp_path, monkeypatch):
    from pyproj import Transformer

    from mapcreator.providers.abares import clum
    from mapcreator.providers.base import LONLAT_CRS, OSM_CROPS
    from mapcreator.providers.osm import crops, features, index
    from mapcreator.regions import australia

    east, north = 500_000.0, 5_800_000.0
    to = Transformer.from_crs(28355, LONLAT_CRS, always_xy=True)
    nodes, ways = [], []

    def area(i, box, **tags):
        ring = list(shapely.box(*box).exterior.coords)[:-1]
        for k, (x, y) in enumerate(ring):
            lon, lat = to.transform(east + x, north + y)
            nodes.append(f'<node id="{10 * i + k}" lon="{lon:.7f}" lat="{lat:.7f}"/>')
        refs = "".join(f'<nd ref="{10 * i + k}"/>' for k in (0, 1, 2, 3, 0))
        ways.append(f'<way id="{i}">{refs}' + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")

    area(1, (0, 20, 200, 120), landuse="vineyard")
    area(2, (300, 20, 500, 120), landuse="orchard", trees="olive_trees")
    area(3, (600, 20, 700, 120), landuse="orchard")
    area(4, (800, 20, 900, 120), landuse="orchard", trees="banana_plants")
    source, out = tmp_path / "x.osm", tmp_path / "i.sqlite"
    source.write_text('<osm version="0.6">' + "".join(nodes + ways) + "</osm>", encoding="utf-8")
    index.build_index(source, out, reader="xml")

    class Land:
        def __init__(self, *_):
            pass

        def load_corridor(self, *_):
            pass

        def farms(self):  # the same vineyard, coarsely, another one, and a crop
            return [fr.Farm(shapely.box(east - 30, north, east + 230, north + 150), fr.VINES),
                    fr.Farm(shapely.box(east - 500, north, east - 300, north + 150), fr.VINES),
                    fr.Farm(shapely.box(east - 900, north, east - 700, north + 150), fr.CEREAL)]

    monkeypatch.setattr(clum, "Clum", Land)
    region, line = australia(55), np.array([[east - 600, north], [east + 900, north]])

    def read(osm, land):
        return region.farms(line, 300.0, SimpleNamespace(osm_index=osm, clum_source=land))

    both = read(str(out), "clum.tif")
    assert sorted(f.kind for f in both.farms) == sorted([fr.VINES, fr.OLIVES, fr.ORCHARD, fr.VINES])
    assert both.attributions == (OSM_CROPS, clum.ATTRIBUTION)
    assert [f.credit for f in both.farms] == [OSM_CROPS] * 3 + [clum.ATTRIBUTION]
    assert [f.kind for f in read("", "clum.tif").farms] == [fr.VINES, fr.VINES]
    assert read(str(out), "").attributions == (OSM_CROPS,) and read("", "") is None
    # An index from before they were kept: the land use map alone.
    monkeypatch.setattr(features, "query", lambda *a: (_ for _ in ()).throw(index.IndexUnavailable("old")))
    assert len(read(str(out), "clum.tif").farms) == 2
    assert crops.kind_of({"landuse": "orchard", "trees": "pineapple"}) is None


def test_a_paddock_cut_in_two_along_its_rows_keeps_the_rows_of_both_halves():
    """Dec 2026: the row lines that fell in the gap between the halves crashed builds beside split paddocks."""
    whole = shapely.box(5, 5, 195, 95)
    halves = shapely.difference(whole, shapely.box(-1, 40, 201, 60))
    farm = fr.Farm(shapely.box(0, 0, 200, 100), "x")
    offs, span = fr._pieces(farm, whole, 3.0)[1:]
    cut_offs, cut_span = fr._pieces(farm, halves, 3.0)[1:]
    outside = (abs(offs) < 40) | (abs(offs) > 60)  # across the rows either way
    assert 0 < outside.sum() < len(offs)
    np.testing.assert_allclose(cut_offs, offs[outside])
    np.testing.assert_allclose(cut_span, span[outside])
