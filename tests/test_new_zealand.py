"""New Zealand as a trial region: LINZ's heights and canopy, the speed limit register, land cover and road rules."""

import json
import subprocess
import sys

import numpy as np
import pytest
import rasterio
import shapely
from rasterio.transform import from_origin

from mapcreator import regions
from mapcreator.core import furniture, lcdb, police_car, species, speed_zones, treefx
from mapcreator.core import grass as ground_classes
from mapcreator.core.road_rules import AUSTRALIA, NEW_ZEALAND
from mapcreator.job import Job
from mapcreator.providers.linz import canopy, heights, sheets
from mapcreator.providers.nzta import speed_limits
from mapcreator.providers.speed_zones import Area, SpeedZones
from mapcreator.regions.new_zealand import NEW_ZEALAND as REGION
from mapcreator.service import routing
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


def test_the_service_does_not_offer_it():
    for lon, lat in CROWN_RANGE:
        with pytest.raises(regions.OutOfArea):
            regions.region_for(lon, lat)
    with pytest.raises(Exception, match="(?i)australia"):
        routing.check_region([At(*p) for p in CROWN_RANGE])
    assert not regions.NEW_ZEALAND_OPEN and all(r.country == "Australia" for r in regions.REGIONS)


OPENED = """
import importlib.util, json, sys
spec = importlib.util.find_spec("mapcreator.regions")
source = open(spec.origin, encoding="utf-8").read()
assert source.count("\\nNEW_ZEALAND_OPEN = False\\n") == 1
regions = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = regions
exec(compile(source.replace("NEW_ZEALAND_OPEN = False", "NEW_ZEALAND_OPEN = True"), spec.origin, "exec"), regions.__dict__)
from mapcreator.service import api, refusals, routing

def region(*points):
    try:
        return regions.same_region(list(points)).key
    except regions.OutOfArea as e:
        return str(e)

here, hobart, perth = (168.95, -44.98), (147.3, -42.8), (115.9, -31.95)
print(json.dumps({"names": routing.supported_regions(), "page": [r.key for r in api.REGIONS], "nz": region(here, here),
                  "tas": region(hobart), "wa": region(perth), "both": region(here, hobart), "sea": region((160.0, -40.0)),
                  "fix": refusals.TEXT["out_of_area"][1]}))
"""


def test_one_line_opens_it():
    ran = subprocess.run([sys.executable, "-c", OPENED], capture_output=True, text=True, check=True)
    got = json.loads(ran.stdout)
    assert got["names"] == "Tasmania, Australia, New Zealand" and got["page"] == ["tas", "au55", "nz"]
    assert (got["nz"], got["tas"], got["wa"]) == ("nz", "tas", "au50")
    assert "same region" in got["both"] and got["sea"].endswith("Australia and New Zealand") and "New Zealand" in got["fix"]


def test_a_road_cannot_cross_the_tasman():
    with pytest.raises(regions.OutOfArea):
        regions.job_region([At(*CROWN_RANGE[0]), At(147.1, -42.8)])


def test_australian_regions_are_as_they_were():
    for region in (regions.TASMANIA, *(regions.australia(z) for z in range(49, 57))):
        assert region.rules is AUSTRALIA and region.country == "Australia"
        assert region.far_heights is None  # DEM-S


def test_its_sources_are_credited_and_may_be_shared():
    credits = [*REGION.attributions, REGION.buildings_attribution, REGION.parcels_attribution,
               REGION.vegetation_attribution, *REGION.speed_limits_attributions.values(), *canopy.Canopy.attributions,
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
    top[400:420, 400:420] = 200.0  # a cloud
    top[450:, 450:] = np.nan
    monkeypatch.setattr(sheets.Mosaic, "_fetch", lambda self, key: top.copy())
    monkeypatch.setattr(sheets.Mosaic, "sheets", lambda self: frozenset({"CB11"}))
    c = canopy.Canopy(tmp_path, ground=Flat(20.0))
    x, y = 1252250.0, 5045750.0
    c.load_corridor([(x, y), (x + 1, y)], 10.0)
    assert len(c.blocks) == 1
    xy, h = c.crowns()
    assert len(xy) == 1 and h[0] == pytest.approx(11.0, abs=1.01)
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
    used = np.concatenate([m.uvs for m in posts])
    white, yellow = (tex.cells[c] for c in ("reflector_white", "reflector_yellow"))
    of = [((used[:, 0] >= a - 1e-6) & (used[:, 0] <= b + 1e-6)).sum() for a, _, b, _ in (white, yellow)]
    assert of[0] == of[1] == len(used) / 2  # each post: white to one way's traffic, yellow to the other's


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
