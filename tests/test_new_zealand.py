"""New Zealand as a trial region: LINZ's heights and canopy, the speed limit register, land cover and road rules."""

import json
import sqlite3
from dataclasses import replace

import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin

from mapcreator import config, regions
from mapcreator.core import buildings, furniture, lcdb, police_car, shrubs, species, speed_zones, treefx
from mapcreator.core import grass as ground_classes
from mapcreator.core.road_rules import AUSTRALIA, NEW_ZEALAND
from mapcreator.job import Job
from mapcreator.providers.base import OSM_BUILDINGS, OSM_LAND_COVER
from mapcreator.providers.landcare import lcdb as lcdb_source
from mapcreator.providers.linz import canopy, heights, sheets
from mapcreator.providers.nzta import speed_limits
from mapcreator.providers.osm import features, index, land_cover
from mapcreator.providers.speed_zones import Area, SpeedZones
from mapcreator.regions import new_zealand
from mapcreator.regions.new_zealand import NEW_ZEALAND as REGION
from mapcreator.service import refusals, routing
from tests.test_furniture import build, road

CROWN_RANGE = [(168.8300, -44.9850), (168.9050, -44.9600)]


# -- the region --------------------------------------------------------------------------------------------------------

class At:
    def __init__(self, lon, lat):
        self.lon, self.lat = lon, lat


def test_a_job_file_can_ask_for_new_zealand():
    assert regions.job_region([At(*p) for p in CROWN_RANGE]) is REGION
    job = Job(track_id="nz_test", waypoints=[{"lon": lon, "lat": lat} for lon, lat in CROWN_RANGE])
    assert regions.job_region(job.waypoints) is REGION
    assert REGION.epsg == 2193 and REGION.country == "New Zealand"


def test_the_service_offers_it():
    assert regions.COUNTRIES["new_zealand"] and [r.key for r in regions.REGIONS] [:3] == ["tas", "au55", "nz"]
    assert routing.check_region([At(*p) for p in CROWN_RANGE]) is REGION
    assert regions.region_for(147.3, -42.8) is regions.TASMANIA and regions.region_for(115.9, -31.95).key == "au50"
    with pytest.raises(regions.OutOfArea, match="Australia, New Zealand"):
        regions.region_for(160.0, -40.0)
    assert "New Zealand" in refusals.TEXT["out_of_area"][1]


def test_a_road_cannot_cross_the_tasman():
    with pytest.raises(regions.OutOfArea):
        regions.job_region([At(*CROWN_RANGE[0]), At(147.1, -42.8)])


def test_australian_regions_are_as_they_were():
    for region in (regions.TASMANIA, *(regions.australia(z) for z in range(49, 57))):
        assert region.rules is AUSTRALIA and region.country == "Australia"
        assert region.far_heights is None  # DEM-S


def test_its_sources_are_credited_and_may_be_shared():
    credits = [*REGION.attributions, REGION.buildings_attribution, REGION.parcels_attribution,
               lcdb_source.ATTRIBUTION, OSM_LAND_COVER, *REGION.speed_limits_attributions.values(), *canopy.Canopy.attributions,
               heights.CONTOURS]
    assert all(a.licence == "CC BY 4.0" or a.dataset.startswith("OpenStreetMap") or "ODbL" in a.licence for a in credits)
    assert all(a.redistributable for a in credits)


def test_no_australian_police_car_or_state():
    assert police_car.jurisdiction_for(REGION, CROWN_RANGE) == ""
    assert police_car.state_name(REGION, CROWN_RANGE) == "New Zealand"
    assert police_car.jurisdiction_for(None, [(144.96, -37.81)]) == "vic"


# -- LINZ's rasters ----------------------------------------------------------------------------------------------------

def sheet(folder, name, value, cell_m, hole=None):
    """A whole sheet at a coarse cell, one value but for its south-east corner cell's block."""
    row, column = sheets.ROWS.index(name[:2]), int(name[2:])
    w, h = (int(m / cell_m) for m in sheets.SHEET_M)
    z = np.full((h, w), value, dtype=np.float32)
    if hole is not None:
        z[hole] = -9999.0
    folder.mkdir(exist_ok=True)
    with rasterio.open(folder / f"{name}.tiff", "w", driver="GTiff", width=w, height=h, count=1, dtype="float32",
                       crs="EPSG:2193", nodata=-9999.0,
                       transform=from_origin(sheets.ORIGIN[0] + column * sheets.SHEET_M[0],
                                             sheets.ORIGIN[1] - row * sheets.SHEET_M[1], cell_m, cell_m)) as ds:
        ds.write(z, 1)


def test_the_sheets_names_run_as_linz_draws_them():
    assert len(sheets.ROWS) == len(set(sheets.ROWS))
    assert not any(set(r) & set("IO") for r in sheets.ROWS)
    # CB11's own corner in its file's header.
    row = sheets.ROWS.index("CB")
    assert sheets.sheet_name(row, 11) == "CB11"
    assert (sheets.ORIGIN[0] + 11 * 24000, sheets.ORIGIN[1] - row * 36000) == (1252000.0, 5046000.0)


def test_heights_run_across_a_sheets_edge_and_stop_at_the_sea(tmp_path):
    sheet(tmp_path / "dem", "CB11", 100.0, 40.0)
    sheet(tmp_path / "dem", "CB12", 140.0, 40.0)
    m = sheets.Mosaic("dem", 40.0, tmp_path / "cache", block=100, source=str(tmp_path / "dem"))
    assert m.sheets() == {"CB11", "CB12"}
    y, edge = 5046000.0 - 500.0, 1276000.0
    m.load_corridor([(edge - 500, y), (edge + 500, y)], 100.0)
    assert m.sample([edge - 300, edge, edge + 300], [y] * 3) == pytest.approx([100.0, 120.0, 140.0])
    m.load_corridor([(edge, 5046000.0 + 600), (edge, 5046000.0 + 700)], 50.0)  # CA11 and CA12: no such sheets
    assert np.isnan(m.sample([edge], [5046000.0 + 650])).all()


def test_a_block_is_asked_for_once_and_holes_are_not_heights(tmp_path):
    sheet(tmp_path / "dem", "CB11", 7.0, 40.0, hole=(slice(0, 5), slice(0, 5)))
    kw = {"block": 100, "source": str(tmp_path / "dem")}
    m = sheets.Mosaic("dem", 40.0, tmp_path / "cache", **kw)
    line = [(1252000.0 + 100, 5046000.0 - 100), (1252000.0 + 1000, 5046000.0 - 1000)]
    m.load_corridor(line, 50.0)
    assert np.isnan(m.sample(*line[0])) and m.sample(*line[1]) == pytest.approx(7.0)
    (tmp_path / "dem" / "CB11.tiff").unlink()
    again = sheets.Mosaic("dem", 40.0, tmp_path / "cache", **kw)
    again.load_corridor(line, 50.0)
    assert again.sample(*line[1]) == pytest.approx(7.0)


def test_a_file_that_cannot_be_read_is_not_the_sea(tmp_path):
    (tmp_path / "dem").mkdir()
    (tmp_path / "dem" / "CB11.tiff").write_bytes(b"cut short")
    m = sheets.Mosaic("dem", 40.0, tmp_path / "cache", block=100, source=str(tmp_path / "dem"))
    with pytest.raises(rasterio.errors.RasterioError):
        m.load_corridor([(1252100.0, 5045900.0), (1252200.0, 5045800.0)], 10.0)


def test_far_land_is_read_at_wider_cells(tmp_path):
    sheet(tmp_path / "dem", "CB11", 50.0, 40.0)
    m = sheets.Mosaic("dem", 40.0, tmp_path / "cache", block=75, coarser=4, source=str(tmp_path / "dem"))
    assert m.res_x == 160.0
    m.load_corridor([(1262000.0, 5040000.0), (1263000.0, 5039000.0)], 500.0)
    assert m.sample(1262500.0, 5039500.0) == pytest.approx(50.0)
    with pytest.raises(ValueError):  # blocks have to divide a sheet
        sheets.Mosaic("dem", 40.0, tmp_path / "cache", block=77, source=str(tmp_path / "dem"))


def test_the_list_of_sheets_outlives_an_outage(tmp_path, monkeypatch):
    path = tmp_path / "linz" / "a_b.json"
    path.parent.mkdir()
    path.write_text(json.dumps(["CB11"]))
    monkeypatch.setattr(sheets, "LIST_KEPT_S", -1.0)

    def down(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(sheets.patience, "ask", down)
    assert sheets.sheets("a/b", tmp_path) == {"CB11"}
    with pytest.raises(RuntimeError):  # and with no list, a failure isn't an empty country
        sheets.sheets("c/d", tmp_path)


class Flat:
    """A ground model at one height."""

    def __init__(self, z):
        self.z = z

    def _read_block(self, key):
        return np.full((500, 500), self.z, dtype=np.float32)


def test_trees_are_the_surface_less_the_ground(tmp_path, monkeypatch):
    top = np.full((500, 500), 20.0, dtype=np.float32)
    yy, xx = np.mgrid[0:500, 0:500]
    d = np.hypot(yy - 100, xx - 200)
    top[d < 5] = 32.0 - d[d < 5]  # a crown 12 m high
    top[300, :] = 34.0  # a wire, one cell wide
    top[200:203, 200:203] = 22.5  # a mānuka 2.5 m high
    top[200:203, 300:303] = 21.5  # a bush
    top[400:420, 400:420] = 200.0  # a cloud
    top[450:, 450:] = np.nan
    monkeypatch.setattr(sheets.Mosaic, "_fetch", lambda self, key: top.copy())
    monkeypatch.setattr(sheets.Mosaic, "sheets", lambda self: frozenset({"CB11"}))
    c = canopy.Canopy(tmp_path, ground=Flat(20.0))
    x, y = 1252250.0, 5045750.0
    c.load_corridor([(x, y), (x + 1, y)], 10.0)
    assert len(c.blocks) == 1
    xy, h = c.crowns()
    order = np.argsort(-h)
    xy, h = xy[order], h[order]
    assert len(xy) == 2 and h[0] == pytest.approx(11.0, abs=1.01) and h[1] == pytest.approx(2.5)
    assert np.hypot(*(xy[0] - [1252200.5, 5045899.5])) < 1.5
    assert c.known(np.array([x]), np.array([y])).all()
    assert not c.known(np.array([1252490.0]), np.array([5045510.0])).any()


# -- speed limits ------------------------------------------------------------------------------------------------------

RING = [[0, 0], [0, 100], [100, 100], [100, 0], [0, 0]]  # clockwise, as Esri draws an outer ring


def feature(oid, limit, **kw):
    return {"attributes": {"OBJECTID": oid, "speedLimitZoneValue": limit, "speedLimitZoneName": "A ROAD ", **kw},
            "geometry": {"rings": [RING]}}


def test_only_the_limits_in_force_count():
    now = 1_000.0
    got = speed_limits.from_features([
        feature(1, "80", whenEffective=500), feature(2, "60", whenEffective=2_000), feature(3, "70", whenIneffective=900),
        feature(4, "50", speedLimitZoneEndDate=1_500), feature(5, "Variable"), feature(6, "85"), feature(1, "80")], now)
    assert [(z.id, z.limit, z.label) for z in got.zones] == [(1, 80, "A ROAD"), (4, 50, "A ROAD")]


def test_a_road_takes_its_own_zone_inside_the_districts():
    s = np.arange(0.0, 1000.0, 2.0)
    xy = np.column_stack([s, np.zeros(len(s))])
    zones = [Area(1, "own road", 80, shapely.box(300, -10, 700, 10)), Area(2, "district", 100, shapely.box(-9e3, -9e3, 9e3, 9e3)),
             Area(3, "a side street", 50, shapely.box(500, -200, 520, 200))]
    got = speed_zones.project(s, xy, np.zeros(len(s)), zones)
    assert got.covered.all() and np.array_equal(got.forward, got.backward)
    assert got.forward[0] == got.forward[-1] == 100
    assert set(got.forward[(s > 310) & (s < 690)]) == {80}  # a side street's 20 m isn't a zone of the road's


def test_outside_every_area_there_is_no_limit():
    s = np.arange(0.0, 200.0, 2.0)
    got = speed_zones.project(s, np.column_stack([s, s * 0]), s * 0, [Area(1, "", 50, shapely.box(900, 0, 950, 50))])
    assert not got.covered.any() and np.isnan(got.forward).all()
    assert len(SpeedZones([Area(1, "", 50, shapely.box(0, 0, 1, 1))]).merged(
        SpeedZones([Area(1, "", 50, shapely.box(0, 0, 1, 1))])).zones) == 1


# -- land cover --------------------------------------------------------------------------------------------------------

def test_no_class_gives_a_gum():
    gums = {species.DRY_SMOOTH, species.DRY_ROUGH, species.WET, species.SNOW_GUM, species.REGROWTH, species.MALLEE,
            species.WATTLE}
    codes = sorted({*lcdb.GROUND_OF, *lcdb.FAMILIES})
    areas = [(shapely.box(i * 100, 0, i * 100 + 100, 100), k) for i, k in enumerate(codes)]
    m = lcdb.LcdbMap(areas)
    xy = np.array([(i * 100 + 7 * j, 13.0 * j) for i in range(len(codes) + 1) for j in range(1, 8)])
    for h in (4.5, 20.0, 39.0, 60.0):
        got = m.families(xy, np.full(len(xy), h))
        assert not gums & set(got) and all(f in species.HEIGHT_M for f in got)
        for family in set(got):  # nor does a family's own model at that height
            drawn = next(models for upto, models in treefx.FAMILY_BANDS[family] if h < upto)
            assert not any(name.startswith("euc") for name in drawn), (family, h)


def test_the_bush_is_beech_and_the_plantations_pine():
    m = lcdb.LcdbMap([(shapely.box(0, 0, 100, 100), 69), (shapely.box(100, 0, 200, 100), 71), (shapely.box(200, 0, 300, 100), 58)])
    xy = np.array([(50.0, 50.0), (150.0, 50.0), (250.0, 50.0), (500.0, 50.0)])
    assert list(m.at(xy)) == [69, 71, 58, -1]
    assert list(m.families(xy, np.full(4, 5.0)))[:3] == [species.RAINFOREST, species.PINE, species.TEA_TREE]
    assert list(m.codes(m.at(xy))) == ["LCDB69", "LCDB71", "LCDB58", ""]
    assert list(m.height_caps(m.at(xy))) == [90.0, 90.0, 45.0, 45.0]
    assert not m.ferns_per_ha(xy).any() and not m.wet_forest(xy).any()


def test_every_class_has_a_ground():
    known = {c.key for c in ground_classes.CLASSES}
    assert set(lcdb.GROUND) <= known
    g = lcdb.ground_map([(shapely.box(0, 0, 100, 100), 43), (shapely.box(100, 0, 200, 100), 21)])
    assert list(g.classes(np.array([(50.0, 50.0), (150.0, 50.0)]))) == ["tussock", "bare"]
    assert g.look is ground_classes.TEMPERATE and len(g.water_areas) == 1


def test_osm_s_land_cover_comes_in_the_same_classes():
    said = [({"natural": "wood"}, 69), ({"natural": "wood", "leaf_type": "needleleaved"}, 71), ({"landuse": "forest"}, 71),
            ({"landuse": "forest", "leaf_type": "needleleaved"}, 71), ({"landuse": "forest", "leaf_type": "broadleaved"}, 69),
            ({"landuse": "forest", "leaf_cycle": "deciduous"}, 68), ({"natural": "scrub"}, 52), ({"natural": "heath"}, 56),
            ({"natural": "wetland", "wetland": "swamp"}, 45), ({"natural": "wetland", "wetland": "mangrove"}, 70),
            ({"natural": "shingle"}, 16), ({"landuse": "residential"}, 1), ({"landuse": "industrial"}, 1)]
    assert [land_cover.land_class(tags) for tags, _ in said] == [code for _, code in said]
    assert {code for _, code in said} <= set(lcdb.GROUND_OF)


AT = {"wellington": (175.2, -41.1), "hobart": (147.3, -42.8)}


def mapped(tmp_path, *things, first=0):
    """An index of squares about a kilometre wide: (place, size against it, tags), their OSM ids from `first` on."""
    nodes, ways = [], []
    for n, (place, size, tags) in enumerate(things, first):
        x, y = AT[place]
        for i, (a, b) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
            nodes.append(f'<node id="{n * 10 + i + 1}" lon="{x + a * 0.012 * size}" lat="{y + b * 0.009 * size}"/>')
        refs = "".join(f'<nd ref="{n * 10 + i + 1}"/>' for i in (0, 1, 2, 3, 0))
        ways.append(f'<way id="{n + 1}">{refs}{"".join(f"<tag k={k!r} v={v!r}/>" for k, v in tags.items())}</way>')
    src = tmp_path / "x.osm"
    src.write_text(f'<osm version="0.6">{"".join(nodes + ways)}</osm>', encoding="utf-8")
    index.build_index(src, tmp_path / "x.sqlite", reader="xml")
    return tmp_path / "x.sqlite"


def test_the_index_keeps_new_zealand_s_land_cover_and_not_australia_s(tmp_path):
    built = mapped(tmp_path, ("hobart", 1, {"natural": "wood"}), ("wellington", 1, {"natural": "wood"}),
                   ("wellington", 0.5, {"natural": "scrub", "name": "x"}), ("wellington", 0.2, {"landuse": "residential"}))
    everywhere = {28355: (520_000, 5_250_000, 530_000, 5_270_000), 2193: (1_760_000, 5_440_000, 1_800_000, 5_460_000)}
    assert features.query(built, "land_cover", everywhere[28355], 28355) == []
    settings = replace(config.load(), cache_dir=tmp_path, osm_index=str(built))
    got = land_cover.areas(settings, [everywhere[2193]], 2193)
    assert [code for _, code in got] == [52, 69, 1]  # the smaller first, and a town after them
    x, y = got[0][0].centroid.coords[0]
    cut = land_cover.areas(settings, [(x, y, x + 5000, y + 5000)], 2193)
    assert 0 < cut[0][0].area < got[0][0].area / 3
    assert land_cover.areas(settings, [], 2193) == []


def test_two_countries_indexes_join_into_what_one_of_both_would_be(tmp_path):
    places = [("hobart", 1, {"building": "house"}), ("hobart", 0.8, {"natural": "water"}),
              ("wellington", 1, {"building": "yes"}), ("wellington", 1, {"natural": "wood"}),
              ("wellington", 0.5, {"highway": "residential", "name": "x"})]
    alone = []
    for name, of in (("au", places[:2]), ("nz", places[2:]), ("both", places)):
        (tmp_path / name).mkdir()
        alone.append(mapped(tmp_path / name, *of, first=len(places) if name == "nz" else 0))
    au, nz, both = alone
    joined = tmp_path / "joined.sqlite"
    counts = index.join_indexes(au, nz, joined)
    assert (counts["buildings"], counts["roads"], counts["water"], counts["land_cover"]) == (2, 1, 1, 1)
    assert index.metadata(joined)["source"] == "x.osm + x.osm" and index.metadata(joined)["buildings"] == "2"
    boxes = {28355: (520_000, 5_250_000, 530_000, 5_270_000), 2193: (1_740_000, 5_420_000, 1_800_000, 5_460_000)}
    for epsg, box in boxes.items():
        assert len(index.buildings(joined, box, epsg)) == len(index.buildings(both, box, epsg)) == 1
        for kind in ("water", "land_cover"):
            got, want = (features.query(i, kind, box, epsg) for i in (joined, both))
            assert [f.tags for f in got] == [f.tags for f in want]
    # Australia's own index from before land cover was kept can be joined too: it has no road in New Zealand.
    forget(au, "land_cover")
    assert index.join_indexes(au, nz, joined)["land_cover"] == 1
    assert len(features.query(joined, "land_cover", boxes[2193], 2193)) == 1
    with pytest.raises(ValueError, match="same place"):
        index.join_indexes(nz, nz, joined)
    forget(nz, "water")
    with pytest.raises(index.IndexUnavailable, match=r"\(water\)"):
        index.join_indexes(au, nz, joined)
    assert index.metadata(joined)["roads"] == "1" and not list(tmp_path.glob("*.partial"))  # the last good one stays


def forget(path, kind):
    """Makes an index one from before a kind of feature was kept."""
    with sqlite3.connect(path) as con:
        rules = json.loads(con.execute("SELECT value FROM meta WHERE key = 'feature_kinds'").fetchone()[0])
        del rules[kind]
        con.execute("UPDATE meta SET value = ? WHERE key = 'feature_kinds'", (json.dumps(rules),))
        con.execute("DELETE FROM meta WHERE key = ?", (kind,))
    con.close()


def test_osm_s_buildings_stand_in_where_linz_s_cannot_be_read(tmp_path, monkeypatch):
    built = mapped(tmp_path, ("wellington", 1, {"building": "house", "building:levels": "2"}))
    settings = replace(config.load(), cache_dir=tmp_path, osm_index=str(built), nz_records="nz.sqlite")
    box = (1_740_000, 5_420_000, 1_800_000, 5_460_000)

    def refused(*args):
        raise OSError("403 Forbidden")

    monkeypatch.setattr(new_zealand.buildings, "records", refused)
    (b,) = REGION.building_records(box, settings)
    assert (b.kind, b.levels) == ("house", 2) and buildings.credits({b.source}, REGION) == [OSM_BUILDINGS]
    assert REGION.buildings(box, settings).sources == {b.source}
    monkeypatch.setattr(new_zealand.buildings, "records", lambda *a: [buildings.Building(b.poly)])
    (b,) = REGION.building_records(box, settings)
    assert b.levels == 2 and buildings.credits({b.source}, REGION) == [new_zealand.buildings.ATTRIBUTION]
    with pytest.raises(OSError):
        monkeypatch.setattr(new_zealand.buildings, "records", refused)
        REGION.building_records(box, replace(settings, osm_index=""))


@pytest.mark.parametrize("kept", ["", "whole", "without the limits", "broken", "missing"])
def test_no_build_asks_the_services_a_worker_may_not_reach(kept, tmp_path, monkeypatch):
    """Without a local file, with one, with one that lacks a layer or the place, and with one that can't be read."""
    from mapcreator.providers import nz_records, parcels

    asked = []
    monkeypatch.setattr(parcels, "_get", lambda url, *a, **kw: asked.append(url))
    monkeypatch.setattr(parcels, "arcgis_features", lambda url, *a, **kw: asked.append(url))
    path = tmp_path / "nz.sqlite"
    if kept in ("whole", "without the limits"):
        file = nz_records.Writer(path)
        for layer in (new_zealand.buildings.LAYER, new_zealand.cadastre.LAYER, speed_limits.LAYER, lcdb_source.LAYER):
            if kept == "whole" or layer is not speed_limits.LAYER:
                file.finish(layer, "2026-12-29", None)  # nothing anywhere
        file.close()
    elif kept == "broken":
        path.write_text("not a database")
    built = mapped(tmp_path, ("wellington", 1, {"building": "house"}))
    settings = replace(config.load(), cache_dir=tmp_path, osm_index=str(built), nz_records=str(path) if kept else "")
    monkeypatch.setattr(new_zealand, "_grown", lambda *a: None)
    road = np.column_stack([np.linspace(1_270_000.0, 1_271_000.0, 101), np.full(101, 5_009_000.0)])  # in Otago
    box = (1_269_000.0, 5_008_000.0, 1_272_000.0, 5_010_000.0)
    for ask in (lambda: REGION.building_records(box, settings), lambda: REGION.buildings(box, settings),
                lambda: REGION.parcels(box, settings), lambda: REGION.speed_limits([box], settings),
                lambda: REGION.vegetation(road, 310.0, settings), lambda: REGION.grass(road, 700.0, settings)):
        try:
            ask()
        except (ValueError, sqlite3.Error):  # said in the build's log; the stages go on without
            assert kept not in ("", "whole")
    assert asked == []
    if not kept:
        assert REGION.parcels(box, settings) is None and REGION.speed_limits([box], settings) is None
        assert len(REGION.building_records((1_740_000, 5_420_000, 1_800_000, 5_460_000), settings)) == 1
        assert REGION.building_records(box, replace(settings, osm_index="")) == []


def test_an_extract_without_new_zealand_is_not_searched_for_its_land_cover(tmp_path):
    osmium = pytest.importorskip("osmium")
    for name, box, wanted in (("au", (112.0, -44.0, 154.0, -9.0), False), ("nz", (166.0, -48.0, 179.0, -34.0), True),
                              ("both", (112.0, -48.0, 179.0, -9.0), True), ("unsaid", None, True)):
        header = osmium.io.Header()
        if box:
            header.add_box(osmium.osm.Box(*box))
        with osmium.SimpleWriter(str(tmp_path / f"{name}.osm.pbf"), header=header) as out:
            out.add_node(osmium.osm.mutable.Node(id=1, location=(150.0, -40.0)))
        kinds = features._reached(tmp_path / f"{name}.osm.pbf")
        assert ("land_cover" in kinds) is wanted and set(features.KINDS) - set(kinds) <= {
            "land_cover", "open_land", "passing_place"}


def test_low_bush_is_scrub_not_a_forests_bare_floor():
    forest, pasture = (shapely.box(0, 0, 400, 100), 69), (shapely.box(400, 0, 500, 100), 40)

    def grown(x, y):
        return np.select([x < 100, x < 200, x < 300], [2.0, 12.0, 6.0 * (np.abs(y - 50) < 2)], np.nan)

    at = np.array([(50.0, 50.0), (150.0, 50.0), (250.0, 50.0), (350.0, 50.0), (450.0, 50.0)])
    ground = lcdb.ground_map([forest, pasture], grown=grown)
    # Low all round; tall; a lone crown in grass; a height nobody has.
    assert list(ground.classes(at)) == ["heath", "forest", "rough", "forest", "pasture"]
    assert list(lcdb.ground_map([forest, pasture]).classes(at)) == ["forest"] * 4 + ["pasture"]


def test_low_bush_is_drawn_as_its_leaves_with_bushes_as_tall_as_it_is():
    def grown(x, y):
        return np.select([x < 100, x < 200, x < 300], [0.2, 1.2, 5.0], np.nan)

    ground = lcdb.ground_map([(shapely.box(0, 0, 400, 100), 52)], grown=grown)  # mānuka and kānuka
    at = np.array([(50.0, 50.0), (150.0, 50.0), (250.0, 50.0), (350.0, 50.0)])
    rough, heath, bush = (ground_classes.BY_KEY[k].material for k in ("rough", "heath", "bush"))
    # Beside the road the ground under the bushes; farther out what's seen is the bush, but for where there's none.
    assert list(ground.materials(at, np.full(4, 8.0))) == [rough] * 4
    assert list(ground.materials(at, np.full(4, 60.0))) == [rough, bush, bush, bush]
    assert list(lcdb.ground_map([(shapely.box(0, 0, 400, 100), 52)]).materials(at, np.full(4, 60.0))) == [heath] * 4
    c = shrubs.from_ground(ground)(at)
    # None in grass, none under a tree, and the mainland's share where nobody measured.
    assert c.share.tolist() == [0.0, shrubs.MEASURED_COVER, 0.0, shrubs.MAINLAND_HEATH[0]]
    assert c.height[1] == 1.2 and c.model[[1, 3]].tolist() == [shrubs.BUSH, shrubs.HEATH]
    # A cutting's trees have bush under them, where the road looks in.
    steep = shrubs.from_ground(ground, lambda x, y: 1.2 * np.asarray(y))(at)
    assert steep.share[2] == shrubs.MEASURED_COVER and steep.height[2] == shrubs.MAX_HEIGHT_M


def test_bush_no_map_has_is_bush_all_the_same_but_not_a_hedge_or_a_town():
    def grown(x, y):
        return np.select([x < 100, (x > 148) & (x < 154), (x > 200) & (x < 300), x > 400], [2.0, 6.0, 9.0, 3.0], 0.0)

    ground = lcdb.ground_map([(shapely.box(0, 0, 400, 100), 40), (shapely.box(400, 0, 500, 100), 1)], grown=grown)
    at = np.array([(50.0, 50.0), (150.0, 50.0), (250.0, 50.0), (350.0, 50.0), (450.0, 50.0)])
    assert list(ground.classes(at)) == ["heath", "pasture", "heath", "pasture", "pasture"]


def test_one_map_or_the_other_says_what_covers_the_land(monkeypatch, tmp_path):
    road = np.column_stack([np.linspace(0.0, 1000.0, 101), np.zeros(101)])
    beech, pines = (shapely.box(-50, -50, 1050, 50), 69), (shapely.box(300, -50, 400, 50), 71)
    settings = replace(config.load(), cache_dir=tmp_path, osm_index="x", nz_records="nz.sqlite")
    monkeypatch.setattr(new_zealand, "_grown", lambda *a: None)

    def ask(lcdb_has, osm_has):
        def answer(what):
            def areas(*a, **kw):
                if isinstance(what, Exception):
                    raise what
                return what
            return areas
        monkeypatch.setattr(lcdb_source, "areas", answer(lcdb_has))
        monkeypatch.setattr(land_cover, "areas", answer(osm_has))
        trees = REGION.vegetation(road, 310.0, settings)
        ground = REGION.grass(road, 700.0, settings, elevation=lambda x, y: np.where(x < 500, 200.0, 900.0))
        return trees, ground

    trees, ground = ask([beech], [pines])
    assert trees.attributions == ground.attributions == (lcdb_source.ATTRIBUTION,)
    # The copy of one region's runs out halfway along the road: the whole road is OpenStreetMap's.
    trees, ground = ask([(shapely.box(-50, -50, 500, 50), 69)], [pines])
    assert trees.attributions == ground.attributions == (OSM_LAND_COVER,)
    at = np.array([(350.0, 0.0), (100.0, 0.0), (900.0, 0.0)])
    assert list(trees.at(at)) == [71, 40, 40]
    assert list(ground.classes(at)) == [ground_classes.FOREST, ground_classes.PASTURE, ground_classes.TUSSOCK]
    assert ask(OSError("down"), [pines])[0].attributions == (OSM_LAND_COVER,)
    # With neither, trees still have kinds, none a gum, and nobody is credited.
    trees, ground = ask([], index.IndexUnavailable("old"))
    assert ground is None and trees.attributions == () and len(trees) == 0
    assert set(trees.families(at, np.array([5.0, 20.0, 50.0]))) == {species.TEA_TREE, species.RAINFOREST, species.CONIFER}


# -- posts and signs ---------------------------------------------------------------------------------------------------

def built(rules):
    """A straight kilometre, 100 km/h then 60."""
    r = road(np.zeros(1000))
    return build(r, limits=np.where(r["s"] < 500, 100.0, 60.0), rules=rules)


def test_new_zealand_posts_stand_closer_and_lower():
    _, au, _ = built(AUSTRALIA)
    meshes, nz, tex = built(NEW_ZEALAND)
    assert nz["guide_posts"]["L"] > au["guide_posts"]["L"]
    posts = [m for m in meshes if m.material == furniture.REFLECTOR_MATERIAL]
    assert max(float(m.positions[:, 1].max()) for m in posts) < 100.9 - furniture.REFLECTOR_TOP_M  # on the road at 100 m
    # Each post: white to one way's traffic, yellow to the other's, on a material that's less bright at night.
    count = {}
    for cell, material in (("reflector_white", furniture.REFLECTOR_MATERIAL),
                           ("reflector_yellow", furniture.YELLOW_REFLECTOR_MATERIAL)):
        used = np.concatenate([m.uvs for m in meshes if m.material == material])
        a, _, b, _ = tex.cells[cell]
        assert ((used[:, 0] >= a - 1e-6) & (used[:, 0] <= b + 1e-6)).all()
        count[cell] = len(used)
    assert count["reflector_white"] == count["reflector_yellow"] > 0
    night = furniture.NIGHT_DIFFUSE
    assert night[furniture.YELLOW_REFLECTOR_MATERIAL] < night[furniture.REFLECTOR_MATERIAL]
    # Nothing white gets into the yellow: no specular, and 25 m off or more the mips still hold its colour alone.
    assert furniture.KN5_PROPERTIES[furniture.YELLOW_REFLECTOR_MATERIAL]["ksSpecular"] == 0
    pixels = np.asarray(tex.image, float)
    u0, v0, u1, v1 = tex.cells["reflector_yellow"]
    for level in range(5):
        size = 2 ** level
        small = pixels.reshape(pixels.shape[0] // size, size, pixels.shape[1] // size, size, 3).mean((1, 3))
        rows, cols = (np.arange(int(np.floor(a * n - 0.5)), int(np.ceil(b * n - 0.5)) + 1)
                      for a, b, n in ((v0, v1, small.shape[0]), (u0, u1, small.shape[1])))
        assert (small[np.ix_(rows, cols)][..., 2] < 1).all(), level


def test_new_zealand_limits_are_discs_on_both_sides():
    _, au, _ = built(AUSTRALIA)
    meshes, nz, tex = built(NEW_ZEALAND)
    assert (au["speed_signs"], nz["speed_signs"]) == (4, 6)  # the two at the change have a second each, the first ones not
    face = np.concatenate([m.positions for m in meshes if m.material == furniture.RETRO_MATERIAL])
    high = face[:, 1].max() - face[:, 1].min()
    assert high == pytest.approx(0.75, abs=0.15)  # the verge falls a little
    x0, y0, x1, y1 = (int(round(v * n)) for v, n in zip(tex.cells["speed_60"], (*tex.image.size, *tex.image.size)))
    assert x1 - x0 == y1 - y0
    rim = tex.image.getpixel((x0 + 4, (y0 + y1) // 2))
    assert rim[0] > 180 and rim[1] < 60


def test_the_disc_faces_who_reads_it():
    b = furniture._Builder(furniture.atlas([50], rules=NEW_ZEALAND))
    b.disc(0.0, 0.0, 0.0, np.array([1.0, 0.0]), 0.75, 1.5, "speed_50")
    pos, nrm, uv, _ = (np.array(v) for v in b.parts[furniture.RETRO_MATERIAL])
    assert (nrm @ [1.0, 0.0, 0.0] == -1.0).all()  # towards traffic going east
    u0, _, u1, _ = b.tex.cells["speed_50"]
    rightmost = pos[np.argmax(uv[:, 0])]
    assert rightmost[1] < -0.3  # the figures' right is the south side, right of someone going east
    area = sum(np.linalg.norm(np.cross(pos[t[1]] - pos[t[0]], pos[t[2]] - pos[t[0]])) / 2
               for t in b.parts[furniture.RETRO_MATERIAL][3])
    assert area == pytest.approx(np.pi * 0.375 ** 2, rel=0.02)


def test_the_australian_atlas_is_untouched():
    a, b = furniture.atlas([50, 100]), furniture.atlas([50, 100], rules=AUSTRALIA)
    assert np.array_equal(np.asarray(a.image), np.asarray(b.image)) and "post_left" not in a.cells


def test_the_bush_s_height_is_read_a_lot_of_points_at_a_time(monkeypatch):
    # All at once, 25 places round each of a million points took a build over 5 GB (30 Dec 2026).
    asked = []

    def grown(x, y):
        asked.append(len(x))
        return np.where(np.sin(x / 40) + np.cos(y / 55) > 0.3, 6.0, 0.2)

    scrub, pasture = (shapely.box(0, 0, 400, 1000), 52), (shapely.box(400, 0, 1000, 1000), 40)
    ground = lcdb.ground_map([scrub, pasture], grown=grown)
    xy = np.random.default_rng(5).uniform(0, 1000, (3000, 2))
    whole, growth = ground.classes(xy), ground.growth(xy)
    monkeypatch.setattr(lcdb, "NEAR_LOT", 70)
    asked.clear()
    assert (ground.classes(xy) == whole).all() and (ground.growth(xy) == growth).all()
    assert max(asked) == 70 * len(lcdb.WIDER) and len(set(whole)) > 1
    assert ground.growth(np.zeros((0, 2))).shape == (0,)
