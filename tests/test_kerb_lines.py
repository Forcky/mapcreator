"""The councils' own kerb lines (`providers.councils.kerb_lines`, `core.kerbs.council_sides`): the mirror file, the
GeoPackage's geometry, where they set the kerb, and building on without them."""

import io
import sqlite3
import zipfile

import numpy as np
import pytest
import shapely

from mapcreator.core import kerbs
from mapcreator.providers.councils import kerb_lines as kl
from tests.test_kerbs import plan_of, straight


def lines(kerb_y=(5.0, -5.0), edge_y=(), x0=0.0, x1=1000.0):
    out = kl.KerbLines()
    for y in kerb_y:
        out.lines.append((kl.HOBART, kl.KERB, shapely.LineString([(x0, y), (x1, y)])))
    for y in edge_y:
        out.lines.append((kl.HOBART, kl.EDGE, shapely.LineString([(x0, y), (x1, y)])))
    out.sources.add(kl.HOBART)
    return out


def test_the_mirror_round_trips_and_is_read_by_box(tmp_path):
    path = tmp_path / "kerb_lines.sqlite"
    kl.write_mirror(path, {kl.HOBART: [(kl.KERB, shapely.LineString([(0, 0), (10, 0)])),
                                       (kl.EDGE, shapely.LineString([(500, 0), (510, 0)]))],
                           kl.GLENORCHY: [(kl.KERB, shapely.LineString([(0, 5), (10, 5)]))]}, {})
    got = kl.read(path, (-1, -1, 20, 20))
    assert sorted((s, k) for s, k, _ in got.lines) == [(kl.GLENORCHY, kl.KERB), (kl.HOBART, kl.KERB)]
    assert {a.licence for a in got.attributions()} == {"CC BY 4.0", "CC BY 3.0 AU"}
    assert not kl.read(path, (1000, 1000, 1001, 1001)).lines
    assert not path.with_suffix(".sqlite.part").exists()


def test_a_mirror_of_another_format_is_refused(tmp_path):
    path = tmp_path / "old.sqlite"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE meta (key TEXT, value TEXT)")
    con.execute("INSERT INTO meta VALUES ('format_version', '0')")
    con.commit()
    con.close()
    with pytest.raises(ValueError):
        kl.read(path, (0, 0, 1, 1))


def test_glenorchy_s_geopackage_geometry_is_read_past_its_header(tmp_path):
    gpkg = tmp_path / "Kerbs.gpkg"
    con = sqlite3.connect(gpkg)
    con.execute("CREATE TABLE gpkg_geometry_columns (table_name TEXT, column_name TEXT)")
    con.execute("INSERT INTO gpkg_geometry_columns VALUES ('Kerbs', 'geom')")
    con.execute('CREATE TABLE "Kerbs" (id INTEGER, geom BLOB)')
    wkb = shapely.to_wkb(shapely.LineString([(1, 2), (3, 4)]))
    header = b"GP" + bytes([0, 0b0000_0011]) + (28355).to_bytes(4, "little") + bytes(32)  # an xy envelope
    con.execute('INSERT INTO "Kerbs" VALUES (1, ?)', (header + wkb,))
    con.commit()
    con.close()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.write(gpkg, "Kerbs.gpkg")
    (kind, line), = kl.glenorchy_lines(buf.getvalue())
    assert kind == kl.KERB and list(line.coords) == [(1.0, 2.0), (3.0, 4.0)]


def test_the_councils_areas():
    assert kl.areas_for((526000, 5251000, 527000, 5252000)) == [kl.HOBART]  # Hobart's CBD
    assert kl.GLENORCHY in kl.areas_for((518000, 5258000, 519000, 5259000))
    assert not kl.areas_for((535000, 5250000, 536000, 5251000))  # Bellerive, across the river: Clarence


def test_a_box_in_one_zone_never_meets_another_zone_s_lines(tmp_path):
    x, y = 540000.0, 6900000.0
    path = tmp_path / "kerbs.sqlite"
    line = shapely.LineString([(x, y), (x + 10, y)])
    kl.write_mirror(path, {kl.HOBART: [(kl.KERB, line)], kl.GOLD_COAST: [(kl.EDGE, line)]}, {})
    box = (x - 5, y - 5, x + 5, y + 5)
    assert [(s, k) for s, k, _ in kl.read(path, box, 28356).lines] == [(kl.GOLD_COAST, kl.EDGE)]
    assert [(s, k) for s, k, _ in kl.read(path, box).lines] == [(kl.HOBART, kl.KERB)]
    assert kl.areas_for(box, 28356) == [kl.GOLD_COAST] and kl.areas_for(box) == []


def test_the_gold_coast_s_kerbs_are_told_from_its_unkerbed_edges(monkeypatch):
    from types import SimpleNamespace

    kinds = ["BARRIER KERB AND CHANNEL", "MOUNTABLE KERB", "CHANNEL", "EDGE RESTRAINT", "CONC", None]
    asked = []

    def get(url, params=None, **kw):
        asked.append(params)
        feats = [{"attributes": {"ROAD_EDGE_TYPE": k}, "geometry": {"paths": [[[0, 0], [5, 0]]]}} for k in kinds]
        return SimpleNamespace(json=lambda: {"features": feats, "exceededTransferLimit": len(asked) < 2})

    monkeypatch.setattr(kl, "_get", get)
    got = kl.gold_coast_lines((0, 0, 10, 10))
    assert [k for k, _ in got] == [kl.KERB, kl.KERB, kl.EDGE, kl.EDGE] * 2
    assert [p["resultOffset"] for p in asked] == [0, len(kinds)] and asked[0]["outSR"] == asked[0]["inSR"] == 28356


def test_the_region_reads_a_council_s_lines_in_its_own_zone_only(tmp_path):
    from types import SimpleNamespace

    from mapcreator import regions

    x, y = 540000.0, 6900000.0
    path = tmp_path / "kerbs.sqlite"
    kl.write_mirror(path, {kl.GOLD_COAST: [(kl.KERB, shapely.LineString([(x, y), (x + 10, y)]))]}, {})
    box, settings = (x - 5, y - 5, x + 5, y + 5), SimpleNamespace(kerb_lines=str(path), act_assets="")
    assert regions.australia(56).kerb_lines([box], settings).sources == {kl.GOLD_COAST}
    assert regions.australia(55).kerb_lines([box], settings) is None  # the ACT's, from its own mirror
    assert regions.TASMANIA.kerb_lines([box], settings) is None


def test_the_seal_s_edge_is_a_kerb_only_where_no_kerb_line_is_near():
    seals = [shapely.box(0, 0, 50, 8), shapely.box(50, 0, 100, 8)]  # one road, in two pieces
    kerb = shapely.LineString([(0, 8.4), (100, 8.4)])
    (edge,) = kl.seal_edges(seals, [kerb])
    assert edge.bounds == pytest.approx((0, 0, 100, 8.4 - kl.PERTH_SEAL_CLEAR_M), abs=0.05)  # not across the join
    assert kl.seal_edges([], [kerb]) == [] and sum(e.length for e in kl.seal_edges(seals, [])) == pytest.approx(216, abs=0.01)


def test_an_esri_polygon_s_hole_is_cut_out():
    outer, hole = [[0, 0], [0, 10], [10, 10], [10, 0], [0, 0]], [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]]
    assert kl.polygon({"rings": [outer, hole]}).area == 96 and kl.polygon({"rings": [hole, outer]}).area == 96
    assert kl.polygon({}) is None and kl.polygon({"rings": [[[0, 0], [1, 1], [0, 0]]]}) is None


def test_launceston_s_and_perth_s_lines_are_all_kerbs(monkeypatch):
    from types import SimpleNamespace

    def get(url, params=None, **kw):
        seal = kl.PERTH_SEAL_LAYER in url
        g = ({"rings": [[[0, 0], [0, 8], [90, 8], [90, 0], [0, 0]]]} if seal else
             {"paths": [[[0, 8], [90, 8]]]})
        return SimpleNamespace(json=lambda: {"features": [{"attributes": {}, "geometry": g}, {"attributes": {}}]})

    monkeypatch.setattr(kl, "_get", get)
    assert [(k, line.length) for k, line in kl.launceston_lines()] == [(kl.KERB, 90.0)]
    first, *more = kl.perth_lines((0, 0, 90, 8))
    assert first[1].length == 90 and [k for k, _ in more] == [kl.KERB] and more[0][1].length == pytest.approx(100, abs=.2)
    assert kl.areas_for((511000, 5411000, 512000, 5412000)) == [kl.LAUNCESTON]
    assert kl.areas_for((391000, 6463000, 392000, 6464000), 28350) == [kl.PERTH]


def test_council_kerb_lines_set_the_kerb_faces_even_with_no_buildings():
    p = plan_of(centroids=np.zeros((0, 2)), council=lambda boxes: lines(kerb_y=(5.2, -4.4)))
    assert p.any()
    # The width is the council's, 9.6 m, with the road in the middle of it.
    assert p.half["L"][500] + kerbs.CHANNEL_M == pytest.approx(4.8, abs=0.05)
    assert p.half["R"][500] + kerbs.CHANNEL_M == pytest.approx(4.8, abs=0.05)
    assert p.summary["council_m"]["L"] > 900


def test_a_council_s_edge_of_formation_keeps_that_side_bare_in_a_town():
    p = plan_of(council=lambda boxes: lines(kerb_y=(5.0,), edge_y=(-4.0,)))
    assert p.kerb["L"][500] == 1.0 and p.kerb["R"][500] == 0.0
    p = plan_of(council=lambda boxes: lines(kerb_y=(), edge_y=(4.0, -4.0)))
    assert not p.any()  # the council says the road is unkerbed, whatever the buildings say


def test_without_council_lines_the_rule_kerbs_the_town_as_in_phase_1():
    rule = plan_of()
    for council in (None, lambda boxes: None, lambda boxes: kl.KerbLines()):
        p = plan_of(council=council)
        assert np.array_equal(p.kerb["L"], rule.kerb["L"]) and np.allclose(p.half["L"], rule.half["L"])


@pytest.mark.parametrize("tags", [{"highway": "residential"}, {"highway": "tertiary", "lanes": "2"},
                                  {"highway": "primary"}, {"highway": "trunk", "lanes": "4", "oneway": "yes"},
                                  {"highway": "secondary", "parking:both": "no"}])
def test_council_lines_override_the_calibrated_rule_on_every_class(tags):
    """Where a council has the kerbs, the road is as wide as they stand apart, whatever the rule's class width (8.0 m to
    14.9 m here)."""
    p = plan_of(tags, council=lambda boxes: lines(kerb_y=(3.6, -3.9)), half=2.0)
    assert p.half["L"][500] + kerbs.CHANNEL_M == pytest.approx(3.75, abs=0.05)
    assert p.half["R"][500] + kerbs.CHANNEL_M == pytest.approx(3.75, abs=0.05)
    rule = plan_of(tags, half=2.0)
    assert (rule.half["L"][500] + rule.half["R"][500] + 2 * kerbs.CHANNEL_M ==
            pytest.approx(kerbs.kerb_to_kerb(tags, 4.0, False)))


def broken(y, *breaks, x1=1000.0):
    """A kerb line at `y` along the whole road, but for its breaks: (from, to)."""
    ends = [0.0, *(v for b in breaks for v in b), x1]
    return [(kl.HOBART, "kerb", shapely.LineString([(a, y), (b, y)])) for a, b in zip(ends[::2], ends[1::2])]


def test_a_line_that_wanders_between_two_straight_kerbs_doesn_t_bend_them():
    """OSM's line over a 7.4 m street is a metre to one side here and a metre to the other there."""
    s, xy, heading = straight()
    off = np.sin(s / 40.0)
    kerb_lines = [shapely.LineString(np.column_stack([xy[:, 0], y - off])) for y in (3.7, -3.7)]
    p = plan_of(council=lambda boxes: kl.KerbLines([(kl.HOBART, "kerb", k) for k in kerb_lines], {kl.HOBART}))
    for side in "LR":
        assert np.abs(p.half[side][50:950] + kerbs.CHANNEL_M - 3.7).max() < 0.1


def test_a_kerb_runs_straight_on_across_a_side_street_s_mouth():
    p = plan_of(council=lambda boxes: kl.KerbLines([*broken(7.0, (400.0, 440.0)), *broken(-7.0, (400.0, 440.0))],
                                                   {kl.HOBART}))
    assert np.abs(p.half["L"][300:600] + kerbs.CHANNEL_M - 7.0).max() < 0.05  # and not the rule's 4.0 m for the break
    assert p.council_kerb["L"][300:600].all()


def test_a_long_break_and_one_the_council_marks_unkerbed_aren_t_bridged():
    at = np.arange(0.0, 200.0, 2.0)
    face, edge = np.where((at < 60) | (at > 100), 5.0, np.nan), np.zeros(len(at), bool)
    assert np.isfinite(kerbs._bridged(face, edge, at)).all()
    assert np.isnan(kerbs._bridged(np.where((at < 60) | (at > 130), 5.0, np.nan), edge, at)).any()
    edge[40] = True
    assert np.isnan(kerbs._bridged(face, edge, at)).any()


def test_two_kerbs_too_unlike_to_be_one_road_s_don_t_shift_it():
    """A divided road's own kerb on the left, the other carriageway's far one on the right for 40 m: no pair to centre in."""
    at = np.arange(0.0, 200.0, 2.0)
    left, bare = np.full(len(at), 4.6), np.zeros(len(at), bool)
    right = np.where((at >= 80) & (at < 120), 13.0, 4.0)
    out = kerbs._centred({"L": (left, bare), "R": (right, bare)}, at)
    assert np.allclose(out["L"][0], 4.3)
    assert np.allclose(out["R"][0], right + 0.3)


def test_council_lines_far_from_the_road_or_across_it_aren_t_its_kerb():
    s, xy, heading = straight(11)
    far = kerbs.council_sides(xy, heading, np.arange(11), [shapely.LineString([(0, 20), (10, 20)])], [])
    assert np.isnan(far["L"][0]).all()
    across = kerbs.council_sides(xy, heading, np.arange(11), [shapely.LineString([(5, -3), (5, 3)])], [])
    assert np.isnan(across["L"][0]).all()  # a kerb line square to the road (a crossing's ramp) isn't its edge


def test_without_the_mirror_a_road_in_a_council_s_area_gets_a_warning_and_the_rule(tmp_path, caplog):
    from mapcreator import config
    from mapcreator.job import Job
    from mapcreator.pipeline import route_stage, section_stage
    from mapcreator.pipeline.workdir import WorkDir

    n = 1001
    s = np.arange(n, dtype=float)
    xy = np.column_stack([526000.0 + s, np.full(n, 5251000.0)])  # in Hobart's area
    houses = [shapely.box(526000 + x, 5251015, 526008 + x, 5251025) for x in np.arange(300, 700, 12)]

    class Region:
        epsg = 28355
        buildings = staticmethod(lambda bbox, st: houses)
        parcels = None
        buildings_attribution = parcels_attribution = None
        kerb_lines = staticmethod(lambda boxes, st: None)  # no mirror configured

    work = WorkDir(tmp_path)
    np.savez_compressed(work.stage(route_stage.STAGE) / "route.npz", xy=xy)
    job = Job.model_validate({"track_id": "t", "junctions": "none",
                              "waypoints": [{"lon": 147.3, "lat": -42.8}, {"lon": 147.31, "lat": -42.8}]})
    c = {"s": s, "xy": xy, "heading": np.zeros(n), "run": np.zeros(n, int)}
    p = section_stage._kerbs(job, config.load(), Region, work, c, [{"tags": {"highway": "residential"}}],
                             np.full(n, 3.0), np.zeros(n, bool))
    assert p.any() and not p.council and p.summary["council_lines"] == "not_configured"
    assert "no councils' kerb lines configured" in caplog.text


def test_a_council_kerb_wider_than_the_rule_s_edge_and_a_bare_side_are_both_kept_clear_of_trees():
    """A council's kerb 9 m out on the left (the rule would put it 4.0 m out) and its Edge of Formation on the right:
    every tree spot on either drawn road is cleared, as is the plain clearance past the bare side's edge."""
    p = plan_of(council=lambda boxes: lines(kerb_y=(9.0,), edge_y=(-4.0,)))
    assert p.kerb["L"][500] == 1.0 and p.kerb["R"][500] == 0.0
    assert p.half["L"][500] + kerbs.CHANNEL_M == pytest.approx(9.0, abs=0.05)
    s, xy, heading = straight(len(p.half["L"]))
    kb = kerbs.Kerbs.from_section(kerbs.arrays(p))
    trees, buildings = kerbs.clear_zones(xy, heading, p.half["L"], p.half["R"], kb, 4.0, 2.0)
    for y in np.arange(-p.half["R"][500] - 3.9, 9.0 + 0.7, 0.25):  # the bare side's clearance to just short of the
        assert trees.contains(shapely.Point(500, y)), y  # kerbed side's street-tree place
    assert not trees.contains(shapely.Point(500, 9.0 + 0.9))
    assert buildings.contains(shapely.Point(500, -p.half["R"][500] - 1.9))


def test_a_kerb_comes_in_to_a_tight_bend_gently_and_never_stands_out_in_it_as_a_nose():
    """Wide kerbs either side of a bend that can't be: the road narrows on its way in and widens on its way out, by
    BEND_FLARE at most, and stands as it was away from the bend."""
    half, cap = np.full(201, 7.0), np.full(201, 99.0)
    cap[95:106] = 4.0
    got = kerbs.flared(half, cap, 1.0)
    assert got[95:106] == pytest.approx(4.0) and np.abs(np.diff(got)).max() <= kerbs.BEND_FLARE + 1e-9
    reach = int(np.ceil(3.0 / kerbs.BEND_FLARE))
    assert (got[:95 - reach] == 7.0).all() and (got[106 + reach:] == 7.0).all()
    assert kerbs.flared(half, np.full(201, 99.0), 1.0) is half  # no tight bend: nothing changes


def test_a_short_bulge_beside_a_tight_bend_is_levelled_and_one_elsewhere_stays():
    half, cap = np.full(301, 4.0), np.full(301, 99.0)
    half[40:55] = half[156:170] = 6.0
    half[175:] = 4.2
    cap[145:156] = 3.8
    got = kerbs.flared(half, cap, 1.0)
    assert (got[40:55] == 6.0).all() and got[140:175].max() <= 4.2


def test_the_road_never_reaches_past_the_middle_of_a_tight_bend():
    """A corner of 8 m radius whose council kerb is 7 m out on its inside: the kerb, the footpath and all
    stay short of the bend's middle, so no two cross-sections meet; off the bend the council's kerb stands."""
    n, radius = 401, 8.0
    s = np.arange(n, dtype=float)
    bend = np.where((s >= 194) & (s < 206), 1.0 / radius, 0.0)
    for sign, side, other in ((1.0, "L", "R"), (-1.0, "R", "L")):
        heading = sign * np.cumsum(bend)
        xy = np.cumsum(np.column_stack([np.cos(heading), np.sin(heading)]), axis=0)
        houses = np.vstack([xy[::12] + (0, 20), xy[::12] - (0, 20)])
        apron = np.column_stack([-np.sin(heading), np.cos(heading)]) * sign * 7.0 + xy
        council = kl.KerbLines([(kl.HOBART, kl.KERB, shapely.LineString(apron[a:b])) for a, b in ((0, 197), (203, n))],
                               {kl.HOBART})
        p = kerbs.plan(s, xy, heading, np.zeros(n, int), [{"highway": "residential"}], np.full(n, 3.0),
                       np.full(n, 3.0), centroids=houses, council=lambda boxes: council)
        out = p.half[side] + kerbs.KC_WIDTH_M + p.path[side]
        assert p.kerb[side][200] == 1.0 and p.path[side][200] >= kerbs.PATH_MIN_M and p.half[side][200] >= 3.0
        assert out[195:205].max() <= kerbs.BEND_SHARE * radius + 0.02
        edge = xy + np.column_stack([-np.sin(heading), np.cos(heading)]) * (sign * out)[:, None]
        ahead = np.einsum("ij,ij->i", np.diff(edge, axis=0), np.diff(xy, axis=0))
        assert ahead[5:-5].min() > 0  # the footpath's back edge always runs on, never back
        for at in (100, 300):  # and away from it the council's kerb stands
            assert p.half[side][at] + kerbs.CHANNEL_M == pytest.approx(7.0, abs=0.1)
        assert (p.half[other][150:250] >= 3.0).all()
