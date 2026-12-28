"""OpenStreetMap's guard rails and other safety barriers beside a road (`providers.osm.road_barriers`, `core.road_survey`)."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import road_survey as rs
from mapcreator.core.road_survey import CONCRETE, RAIL, WIRE, Barrier, Side, Stretch, Survey
from mapcreator.pipeline import mesh_stage, section_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.base import OSM_ROAD_BARRIERS, Attribution
from mapcreator.providers.osm import index, road_barriers
from mapcreator.regions import australia

HALF, N = 3.5, 601
EPSG = 28355


def line(*pts):
    return shapely.LineString(pts)


def traced(*pts, kind=RAIL):
    return Barrier(line(*pts), kind, road_barriers.SOURCE, traced=True)


def road():
    s = np.arange(N, dtype=float)
    return s, np.column_stack([s, np.zeros(N)]), np.zeros(N)


def along(survey):
    half = np.full(N, HALF)
    return rs.project(*road(), half, half, survey)


def masks(a, **on):
    slope = {k: np.zeros(N, bool) for k in "LR"}
    for k, (x0, x1) in on.items():
        slope[k][x0:x1 + 1] = True
    return rs.rails(road()[0], a, slope)[0]


@pytest.mark.parametrize("tags, kind", [
    ({"barrier": "guard_rail"}, RAIL),
    ({"barrier": "guard_rail", "material": "wood"}, RAIL),
    ({"barrier": "guard_rail", "material": "concrete", "layer": "0"}, CONCRETE),
    ({"barrier": "jersey_barrier"}, CONCRETE),
    ({"barrier": "cable_barrier", "disused": "no"}, WIRE),
    ({"barrier": "jersey_barrier", "material": "plastic"}, None),
    ({"barrier": "guard_rail", "material": "tyres"}, None),
    ({"barrier": "retaining_wall"}, None),
    ({"barrier": "guard_rail", "bridge": "yes"}, None),
    ({"barrier": "guard_rail", "layer": "1"}, None),
    ({"barrier": "guard_rail", "tunnel": "yes"}, None),
    ({"barrier": "guard_rail", "abandoned": "yes"}, None),
])
def test_what_each_mapped_barrier_is(tags, kind):
    got = road_barriers.barrier(line((0, 0), (9, 0)), tags)
    assert (got.kind if got else None) == kind
    assert got is None or got.traced


def test_a_mapped_rail_stands_on_the_verge_where_it_is_mapped_and_ends_there():
    a = along(Survey(barriers=[traced((100, 5.5), (200, 5.5)), traced((300, -3.0), (400, -2.8), kind=WIRE)]))
    m = masks(a)
    assert rs._runs(m["L"]) == [(100, 200)] and rs._runs(m["R"]) == [(300, 400)]
    beyond = rs.beyond_edge(road()[0], a, {k: np.full(N, HALF) for k in "LR"})
    assert np.allclose(beyond["L"][100:201], 2.0)
    assert np.allclose(beyond["R"][300:401], rs.STANDARD_M)  # drawn on the road's edge: never on the road
    assert a.sources == set() and rs.notes(a) == [rs.TRACED_NOTE]


def test_a_barrier_down_the_middle_of_a_road_mapped_as_one_line_is_left_out():
    assert not masks(along(Survey(barriers=[traced((100, 0.3), (200, 0.3), kind=CONCRETE)])))["L"].any()


def test_a_barrier_past_another_road_is_that_road_s():
    other = line((0, 7.5), (320, 7.5), (330, 60))  # the other carriageway, which leaves at 320 m
    rail = traced((100, 11), (400, 11))
    assert rs._runs(masks(along(Survey(barriers=[rail])))["L"]) == [(100, 400)]
    got = rs._runs(masks(along(Survey(barriers=[rail], roads=[other, line((0, 0), (600, 0))])))["L"])
    assert len(got) == 1 and 318 <= got[0][0] <= 326 and got[0][1] == 400
    median = traced((100, 5), (300, 5))  # and one between the two is this road's
    assert rs._runs(masks(along(Survey(barriers=[median], roads=[other])))["L"]) == [(100, 300)]


def test_what_is_far_off_or_only_just_reaches_the_road_is_not_the_road_s():
    far, end = traced((100, 12), (200, 12)), traced((300, 30), (302, 5), (306, 5))
    assert not masks(along(Survey(barriers=[far, end])))["L"].any()


def test_a_rail_carried_on_by_the_slope_comes_in_without_a_step():
    s = road()[0]
    a = along(Survey(barriers=[traced((100, 6.5), (200, 6.5))]))
    m = masks(a, L=(150, 300))
    assert rs._runs(m["L"]) == [(100, 300)]
    beyond = rs.beyond_edge(s, a, {k: np.full(N, HALF) for k in "LR"})["L"]
    got = rs.flared(s, m["L"], beyond, np.isfinite(a.mapped["L"]), 1.0)
    assert got[200] == pytest.approx(3.0) and got[210] == pytest.approx(2.0) and np.isnan(got[225])
    assert np.isnan(got[:100]).all() and np.nanmax(np.abs(np.diff(got[100:220]))) <= 0.11


def test_the_survey_s_file_keeps_which_barriers_are_osm_s(tmp_path):
    a = along(Survey(barriers=[traced((100, 5.5), (200, 5.5))]))
    np.savez(tmp_path / "a.npz", **a.arrays())
    with np.load(tmp_path / "a.npz") as f:
        back = rs.Along.from_arrays(f)
    assert np.array_equal(back.traced["L"], a.traced["L"]) and back.traced["L"].sum() == 101


def _stage(tmp_path, region):
    s, xy, h = road()
    return section_stage._road_survey(None, region, WorkDir(tmp_path), {"s": s, "xy": xy, "heading": h}, np.full(N, HALF))


def test_a_track_s_barriers_are_all_an_authority_s_or_all_osm_s(tmp_path):
    rail = Survey(barriers=[traced((400, 5.5), (500, 5.5))])
    credit = Attribution("Roads", "a State", "CC BY 4.0", "https://example.org")

    def region(survey, mapped=lambda b, s: rail):
        return SimpleNamespace(road_survey=survey, road_barriers=mapped, road_survey_attributions={"X": credit})

    def stretch(**kw):
        return lambda b, s: Survey([Stretch(line((0, 0), (100, 0)), source="X", **kw)])

    # The State codes the barriers of any of it, even as none there: OSM's aren't asked for.
    def never(boxes, settings):
        raise AssertionError("OSM's barriers were read")

    got, credits = _stage(tmp_path, region(stretch(left=Side(rs.NONE)), never))
    assert got.knows_barriers() and not got.traced["L"].any() and credits == [credit]
    # It gives only the lanes: they stay the State's, and the barriers are OSM's.
    got, credits = _stage(tmp_path, region(stretch(lane_m=(3.2, 3.2))))
    assert got.lane[0][50] == 3.2 and got.traced["L"][450] and credits == [credit]
    # There's no survey, or it can't be read.
    got, credits = _stage(tmp_path, region(None))
    assert got.traced["L"][450] and credits == [] and section_stage.road_survey(WorkDir(tmp_path)).traced["L"][450]
    assert _stage(tmp_path, region(None, lambda b, s: Survey())) == (None, [])


def _index(tmp_path, *ways):
    """An index with each way (tags, points in metres round the region's origin) in it."""
    region = australia(EPSG - 28300)
    e, n = region.to_xy().transform(145.5, -37.5)
    to, nodes, out = region.to_lonlat(), [], []
    for i, (tags, pts) in enumerate(ways, 1):
        refs = []
        for x, y in pts:
            lon, lat = to.transform(e + x, n + y)
            nodes.append(f'<node id="{len(nodes) + 1}" lon="{lon:.8f}" lat="{lat:.8f}"/>')
            refs.append(f'<nd ref="{len(nodes)}"/>')
        out.append(f'<way id="{i}">{"".join(refs)}{"".join(f"<tag k={k!r} v={v!r}/>" for k, v in tags.items())}</way>')
    src = tmp_path / "roads.osm"
    src.write_text(f'<?xml version="1.0"?><osm version="0.6">{"".join(nodes)}{"".join(out)}</osm>', encoding="utf-8")
    index.build_index(src, tmp_path / "roads.sqlite", reader="xml")
    return region, (e, n), SimpleNamespace(osm_index=str(tmp_path / "roads.sqlite"))


def test_the_region_reads_the_barriers_and_the_roads_beside_them(tmp_path):
    region, (e, n), settings = _index(
        tmp_path, ({"highway": "primary"}, [(0, 0), (600, 0)]),
        ({"highway": "primary", "bridge": "yes", "layer": "1"}, [(50, -90), (60, 90)]),
        ({"barrier": "guard_rail"}, [(100, 6), (200, 6)]), ({"barrier": "retaining_wall"}, [(300, 6), (400, 6)]))
    boxes = [(e - 10, n - 100, e + 310, n + 100), (e + 290, n - 100, e + 610, n + 100)]
    got = region.road_barriers(boxes, settings)
    assert [(b.kind, round(b.line.length)) for b in got.barriers] == [(RAIL, 100)]
    assert [round(r.length) for r in got.roads] == [600]
    assert not region.road_barriers(boxes[1:], settings)
    assert not region.road_barriers(boxes, SimpleNamespace(osm_index=""))


def test_the_list_of_barriers_ships_where_the_ground_s_slope_added_some(tmp_path):
    region = australia(55)
    s, xy, h = road()
    work = WorkDir(tmp_path)
    heights = Attribution("Heights", "a State", "CC BY 4.0", "https://example.org")
    work.write_json(mesh_stage.profile_stage.STAGE, "attributions.json", [asdict(heights)])
    a = along(Survey(barriers=[traced((100, 5.5), (200, 5.5), kind=WIRE)]))
    m, kinds, _ = rs.rails(s, a, {"L": s > 550, "R": np.zeros(N, bool)})
    bridge = (s > 300) & (s < 320)
    m = {k: v | bridge for k, v in m.items()}
    items = mesh_stage._combined_barriers(work, region, {"s": s, "xy": xy, "heading": h},
                                          {"half_left": np.full(N, HALF), "half_right": np.full(N, HALF)}, m, a.traced, kinds,
                                          None, bridge)
    assert [(i.credits, i.properties["kind"], i.properties["place"]) for i in items] == [
        ([OSM_ROAD_BARRIERS], WIRE, None), ([heights], RAIL, "estimated")]
