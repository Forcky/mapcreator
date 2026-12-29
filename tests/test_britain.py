"""Britain (`regions.britain`): where its data lies, whose heights a road gets, and what stands and grows there."""

import os
import time
from dataclasses import replace

import numpy as np
import pytest
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin

from mapcreator import config, regions
from mapcreator.core import furniture, houses, kerbs, species, textures, treefx, woods
from mapcreator.core import grass as grass_core
from mapcreator.core.beamng import seasons as beam_seasons
from mapcreator.core.road_rules import AUSTRALIA, BRITAIN
from mapcreator.providers.britain import grid, heights, scotland
from mapcreator.providers.esa import worldcover
from mapcreator.providers.osm import index, land_cover
from mapcreator.regions import britain

SNAKE_PASS, GLENCOE, BATH = (-1.86, 53.43), (-4.99, 56.67), (-2.36, 51.38)
TO_WORK = Transformer.from_crs(4258, grid.EPSG, always_xy=True)


# -- the region ----------------------------------------------------------------------------------------------------------


def test_a_job_file_can_ask_for_britain_and_the_service_offers_it(monkeypatch):
    from types import SimpleNamespace

    points = [SimpleNamespace(lon=lon, lat=lat) for lon, lat in (SNAKE_PASS, (-1.85, 53.44))]
    assert regions.job_region(points) is britain.BRITAIN
    assert regions.region_for(*SNAKE_PASS) is britain.BRITAIN
    assert regions.supported() == "Australia, New Zealand and Britain"
    monkeypatch.setitem(regions.COUNTRIES, "britain", False)  # a service without its maps
    with pytest.raises(regions.OutOfArea):
        regions.region_for(*SNAKE_PASS)
    assert regions.job_region(points) is britain.BRITAIN


def test_its_box_holds_some_of_its_neighbours_and_it_does_not():
    ends = {"Mull of Galloway": (-4.86, 54.64), "Mull of Kintyre": (-5.8, 55.3), "Islay": (-6.3, 55.6), "Lewis": (-7.0, 58.2),
            "Portpatrick": (-5.12, 54.84), "Holyhead": (-4.7, 53.31), "St Davids Head": (-5.31, 51.9),
            "Land's End": (-5.72, 50.07), "Scilly": (-6.3, 49.92), "Dover": (1.35, 51.13), "Lowestoft": (1.76, 52.48),
            "Unst": (-0.85, 60.8)}
    others = {"Belfast": (-5.93, 54.6), "Portaferry": (-5.45, 54.38), "Rathlin": (-6.2, 55.3), "Dublin": (-6.25, 53.35),
              "Rosslare": (-6.35, 52.25), "Malin Head": (-7.37, 55.38), "Point of Ayre": (-4.37, 54.42),
              "Douglas": (-4.48, 54.15), "Calais": (1.84, 50.95), "Cap Gris-Nez": (1.58, 50.87), "Dieppe": (1.08, 49.93)}
    assert [k for k, p in ends.items() if not britain.BRITAIN.contains(*p)] == []
    assert [k for k, p in others.items() if britain.BRITAIN.contains(*p)] == []


def test_its_sources_are_credited_and_may_be_shared():
    r = britain.BRITAIN
    credits = [*r.attributions, heights.ENGLAND, heights.WALES, scotland.ATTRIBUTION, grid.ATTRIBUTION]
    assert all(a.licence and a.licence_url.startswith("https://") for a in credits)
    assert heights.ENGLAND.licence == heights.WALES.licence == "Open Government Licence v3.0"
    assert heights.ENGLAND not in r.attributions  # a road in Scotland has none of it: a build credits what it used
    assert r.north and not regions.TASMANIA.north and r.rules is BRITAIN


def test_houses_are_of_what_is_quarried_or_fired_nearby():
    main = {name: britain._houses(at).walls[0][0] for name, at in {
        "Manchester": (-2.24, 53.48), "London": (-0.1, 51.5), "Bath": BATH, "Stow-on-the-Wold": (-1.72, 51.93),
        "Hope, Derbyshire": (-1.74, 53.35), "Hawes": (-2.2, 54.3), "Glencoe": GLENCOE, "Llandovery": (-3.8, 52.0),
        "Betws-y-Coed": (-3.8, 53.09), "St Austell": (-4.79, 50.34)}.items()}
    assert main == {"Manchester": "brick_orange", "London": "brick_orange", "Bath": "stone_buff",
                    "Stow-on-the-Wold": "stone_buff", "Hope, Derbyshire": "stone_grey", "Hawes": "stone_grey",
                    "Glencoe": "harling", "Llandovery": "harling", "Betws-y-Coed": "stone_grey", "St Austell": "harling"}
    xy = np.column_stack(TO_WORK.transform(*np.array([BATH, BATH]).T))
    assert britain.BRITAIN.houses(xy) is britain.BUFF
    for style in (britain.BRICK, britain.BUFF, britain.GREY, britain.WHITE):
        assert {name for name, _ in style.walls} <= set(houses.WALLS)
        assert sum(p for _, p in style.walls) == pytest.approx(1) == sum(p for _, p in style.roofs)


def test_a_town_s_walls_are_of_stone_where_its_houses_are(monkeypatch):
    asked = []
    monkeypatch.setattr(regions, "_osm_fences", lambda epsg, **more: lambda bbox, settings: asked.append(more) or [])
    for at in ((-0.1, 51.5), BATH, (-4.12, 53.12), GLENCOE):
        x, y = TO_WORK.transform(*at)
        assert britain.BRITAIN.fences((x - 100, y - 100, x + 100, y + 100), config.load()) == []
    assert [a["stone_towns"] for a in asked] == [False, True, True, True]
    assert [a["drystone"] for a in asked] == ["drystone", "drystone_buff", "drystone", "drystone"]  # Bath's is limestone


# -- where the National Grid lies ----------------------------------------------------------------------------------------


def test_the_grid_is_where_the_ordnance_survey_says():
    # The worked example of its "A guide to coordinate systems in Great Britain": Caister water tower.
    lon, lat = 1 + 42 / 60 + 57.8663 / 3600, 52 + 39 / 60 + 28.8282 / 3600
    there = grid.ToGrid()
    at = TO_WORK.transform(lon, lat)
    assert np.hypot(*np.subtract(there.transform(*at), (651409.804, 313177.450))) < 0.15
    x, y = np.array([450_000.0, 600_000.0]), np.array([5_900_000.0, 5_700_000.0])
    assert np.abs(np.subtract(there.back(*there.transform(x, y)), (x, y))).max() < 0.01


def test_a_map_drawn_with_the_plain_shift_is_metres_out():
    drawn, there = grid.ToDrawn(), grid.ToGrid()
    at = TO_WORK.transform(*GLENCOE)
    plain = Transformer.from_crs(grid.HELMERT, 3857, always_xy=True)
    x, y = drawn.transform(*at)
    assert np.allclose((x, y), plain.transform(*there.transform(*at)))
    true = Transformer.from_crs(grid.EPSG, 3857, always_xy=True).transform(*at)
    assert 1.0 < np.hypot(x - true[0], y - true[1]) * np.cos(np.radians(GLENCOE[1])) < 5.0
    assert np.abs(np.subtract(drawn.back(x, y), at)).max() < 0.01


def test_whose_survey_a_place_has():
    """Buxton, Brecon, Edinburgh, a moor in the far north that nobody has flown, and the sea."""
    at = [(405_900, 373_400), (304_500, 228_600), (325_000, 673_000), (250_000, 930_000), (600_000, 600_000), (-5, 5)]
    assert heights.nation(*np.array(at, float).T).tolist() == [1, 2, 3, 0, 0, 0]


# -- Scotland's newer surveys --------------------------------------------------------------------------------------------


def test_squares_are_named_as_the_ordnance_survey_does():
    assert scotland.square(216_600, 771_300, 1000) == "NN1671"  # Ben Nevis
    assert scotland.square(216_600, 771_300, 5000) == "NN17SE"
    assert scotland.square(216_600, 771_300, 10_000) == "NN17"
    assert scotland.square(530_000, 180_000, 10_000) == "TQ38"  # London
    assert scotland.square(345_000, 1_010_000, 1000) == "HY4510"  # Orkney


def survey_files(tmp_path, *files):
    """(survey, model, square's corner, side, height or grid of heights) as GeoTIFFs where the bucket would have them."""
    for survey, model, (east, north), z in files:
        side = survey.side_m
        data = np.broadcast_to(np.asarray(z, np.float32), (side, side)).copy()
        name = scotland.square(east, north, side)
        path = tmp_path / "bucket" / survey.path(model) / f"{name}{survey.ending.format(model.upper())}.tif"
        path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(path, "w", driver="GTiff", width=side, height=side, count=1, dtype="float32", nodata=-9999.0,
                           transform=from_origin(east, north + side, 1.0, 1.0)) as ds:
            ds.write(data, 1)
    have = {}
    for survey, model, (east, north), _ in files:
        have.setdefault((survey, model), set()).add(scotland.square(east, north, survey.side_m))
    return {"at": str(tmp_path / "bucket"), "lists": lambda survey, model: frozenset(have.get((survey, model), ()))}


E, N = 250_000.0, 600_000.0


def work(east, north):
    return grid.ToGrid().back(np.asarray(east, float), np.asarray(north, float))


def corridor(a, b, y=500.0):
    return np.column_stack(work([E + a, E + b], [N + y, N + y]))


def test_the_newer_survey_lies_over_the_older_and_gives_way_to_it(tmp_path):
    class Older:
        attribution = heights.ENGLAND

        def load_corridor(self, line, buffer_m):
            return 1

        def covers(self, *box):
            return True

        def sample(self, x, y):
            return np.full(np.shape(x), 7.0)

    kw = survey_files(tmp_path, (scotland.PROGRAMME, "dtm", (E, N), 20.0), (scotland.COAST, "dtm", (E, N), 90.0))
    g = scotland.Ground(tmp_path, grid.EPSG, beyond=Older(), surveys=scotland.Surveys(
        scotland.NEWER, "dtm", tmp_path, grid.EPSG, **kw))
    g.load_corridor(corridor(300, 1400), 30.0)
    z = g.sample(*work([E + 500, E + 990, E + 1200], [N + 500] * 3))
    assert z[0] == pytest.approx(20.0) and 7.0 < z[1] < 12.0 and z[2] == 7.0
    assert g.attributions == (scotland.ATTRIBUTION, heights.ENGLAND)


def test_kent_doesn_t_ask_scotland(tmp_path):
    class South:
        attributions = (heights.ENGLAND,)
        loaded = 0

        def load_corridor(self, line, buffer_m):
            self.loaded += 1
            return 3

        def sample(self, x, y):
            return np.full(np.shape(x), 4.0)

    def never(survey, model):
        raise AssertionError("asked for the list")

    south = South()
    g = scotland.Ground(tmp_path, grid.EPSG, beyond=south, surveys=scotland.Surveys(
        scotland.NEWER, "dtm", tmp_path, grid.EPSG, at=str(tmp_path), lists=never))
    line = np.column_stack(work([610_000, 611_000], [140_000, 140_000]))
    assert g.load_corridor(line, 50.0) == 3 and south.loaded == 1
    assert g.sample(*line.T).tolist() == [4.0, 4.0] and g.attributions == (heights.ENGLAND,)


def test_the_list_of_squares_outlives_an_outage(tmp_path, monkeypatch):
    s, asked = scotland.PROGRAMME, []
    keys = [f"{s.path('dtm')}/{name}{s.ending.format('DTM')}.tif" for name in ("NX1234", "NX1235", "NX1236")]

    def page(url, params, headers, timeout):
        asked.append(params["start-after"])
        left = [k for k in keys if k > params["start-after"]]
        text = "".join(f"<Contents><Key>{k}</Key></Contents>" for k in left[:2])
        return f"<IsTruncated>{'true' if len(left) > 2 else 'false'}</IsTruncated>{text}"

    monkeypatch.setattr(scotland.patience, "get", page)
    monkeypatch.setattr(scotland.patience, "ask", lambda host, send, read: send(1.0))
    assert scotland.squares(s, "dtm", tmp_path) == {"NX1234", "NX1235", "NX1236"}
    assert asked == ["", keys[1]]
    assert len(scotland.squares(s, "dtm", tmp_path)) == 3 and len(asked) == 2  # kept
    (path,) = (tmp_path / "scotland").glob("*.json")
    os.utime(path, (time.time() - 2 * scotland.LIST_KEPT_S,) * 2)
    monkeypatch.setattr(scotland.patience, "ask", lambda *a: (_ for _ in ()).throw(RuntimeError("down")))
    assert len(scotland.squares(s, "dtm", tmp_path)) == 3
    path.unlink()
    with pytest.raises(RuntimeError, match="down"):
        scotland.squares(s, "dtm", tmp_path)


def test_trees_are_the_surface_less_the_ground_of_the_same_survey(tmp_path):
    s = scotland.PHASES[0]
    yy, xx = np.mgrid[0:s.side_m, 0:s.side_m]
    # A crown 14 m high round (620, 500) from the north-west corner, a wire a cell wide, and a bird 200 m up.
    crown = np.clip(14.0 - np.hypot(xx - 620, yy - 4500) * 1.5, 0.0, None)
    wire = np.where(yy == 4400, 25.0, 0.0)
    bird = np.where(np.hypot(xx - 700, yy - 4550) < 5, 200.0, 0.0)
    kw = survey_files(tmp_path, (s, "dtm", (E, N), 100.0), (s, "dsm", (E, N), 100.0 + crown + wire + bird))
    canopy = scotland.Canopy(tmp_path, grid.EPSG, **kw)
    canopy.load_corridor(corridor(500, 800), 150.0)
    xy, height = canopy.crowns()
    assert len(xy) == 1 and 12.0 < height[0] <= 14.0
    assert np.hypot(*(xy[0] - np.column_stack(work([E + 620.5], [N + 499.5]))[0])) < 1.5
    assert canopy.known(*work([E + 620], [N + 500])).all() and not canopy.known(*work([E - 300], [N + 500])).any()


# -- its land cover, its seasons, its signs ------------------------------------------------------------------------------


@pytest.mark.parametrize("tags, code", [
    ({"natural": "wood", "leaf_type": "broadleaved"}, woods.BROADLEAVED), ({"natural": "wood"}, woods.WOOD),
    ({"landuse": "forest"}, woods.NEEDLELEAVED), ({"landuse": "forest", "leaf_type": "mixed"}, woods.WOOD),
    ({"natural": "heath"}, woods.HEATHER), ({"natural": "moor"}, woods.HEATHER), ({"natural": "scrub"}, woods.SCRUB),
    ({"natural": "wetland"}, woods.BOG), ({"natural": "wetland", "wetland": "bog"}, woods.BOG),
    ({"natural": "wetland", "wetland": "saltmarsh"}, woods.SALTMARSH),
    ({"natural": "wetland", "wetland": "reedbed"}, woods.MARSH), ({"natural": "grassland"}, woods.WILD_GRASS),
    ({"landuse": "farmland"}, woods.PLOUGHED), ({"landuse": "meadow"}, woods.GRAZED), ({"natural": "scree"}, woods.STONES),
    ({"landuse": "residential"}, 1)])
def test_what_covers_the_land(tags, code):
    assert land_cover.european_class(tags) == code
    assert code in woods.GROUND_OF


def test_oak_in_the_woods_spruce_in_the_plantations_and_no_gums():
    plant = woods.planting(wood=(woods.D, woods.D, woods.C))
    assert plant.families[woods.BROADLEAVED] == (woods.D,) and plant.families[woods.WOOD] == (woods.D, woods.D, woods.C)
    assert set(plant.families[woods.NEEDLELEAVED]) == {woods.C, woods.P}
    grown = {f for families in plant.families.values() for f in families} | {*plant.wild, *plant.scrub, plant.tall}
    assert grown <= {woods.D, woods.C, woods.P, woods.W} and grown <= set(species.FAMILIES)


def test_a_field_is_ploughed_where_the_satellite_saw_crops_and_grazed_where_it_did_not(tmp_path, monkeypatch):
    class Cover:
        def __init__(self, *a):
            pass

        def load_corridor(self, xy, reach):
            pass

        def classes(self, x, y):
            return np.where(np.asarray(x) < 1000.0, worldcover.CROP, 30)

    from mapcreator.regions import mapped

    fields = [(shapely.box(x, 0, x + 300, 200), woods.PLOUGHED) for x in (0, 400, 1200)]
    wood = (shapely.box(0, 500, 900, 900), woods.WOOD)
    settings, line = replace(config.load(), cache_dir=tmp_path), np.array([[0.0, 0.0], [1500.0, 0.0]])
    monkeypatch.setattr(worldcover, "WorldCover", Cover)
    got = [code for _, code in mapped._farmed(COUNTRY, line, [*fields, wood], settings)]
    assert set(got[:2]) <= {woods.RIPE, woods.GREEN_CROP} and got[2:] == [woods.GRAZED, woods.WOOD]
    monkeypatch.setattr(worldcover, "WorldCover", lambda *a: (_ for _ in ()).throw(OSError("down")))
    assert [c for _, c in mapped._farmed(COUNTRY, line, fields, settings)] == [woods.GRAZED] * 3


class COUNTRY:
    epsg = grid.EPSG


def test_its_fields_are_green_all_year_and_its_moors_brown():
    look = grass_core.EUROPE
    grey = {}
    for ground, name in look.textures.items():
        r, g, b = np.asarray(textures.ground_cut(64, colours=textures.CUT_GREY) if name == "ground_cut_grey" else
                             textures.ground_cover(name, 64), float).mean(axis=(0, 1))
        grey[ground] = (g - r, g - b)
    assert grey[grass_core.PASTURE][0] > 8 > 0 > grey[grass_core.HEATH][0]
    assert max(map(abs, grey[grass_core.CUT])) < 20  # stone, not Australia's red clay


def test_autumn_comes_in_october():
    south, north = (treefx.seasons(["oak_tree"], north=n) for n in (False, True))
    assert south != north

    def at(lut, day):  # the share of leaves turned, `day` of the year from 0 to 1
        t = (day + 10.0) / 365.0
        return np.interp(t, *np.array(lut).T)

    turned = {month: (at(treefx.AUTUMN_LUT, d), at(treefx.AUTUMN_LUT_NORTH, d)) for month, d in
              {"January": 15, "July": 196, "November": 314}.items()}
    assert turned["November"][1] == 0.75 == turned["January"][1] and turned["July"][1] == 0 == turned["November"][0]
    for season in beam_seasons.Season:  # a level made for one season has its date
        here, there = (beam_seasons.look(season, None, 0.0, 100.0, 300.0, north=n).day.month for n in (False, True))
        assert 4 <= abs(here - there) <= 8


def test_a_limit_is_in_miles_an_hour_and_the_country_s_own_is_a_stripe():
    assert [furniture.signed(v * 1.609344, BRITAIN) for v in (20, 30, 40, 50, 60, 70)] == [
        20, 30, 40, 50, furniture.NATIONAL, furniture.NATIONAL]
    assert furniture.signed(60.0, AUSTRALIA) == 60
    tex = furniture.atlas([0, 30], rules=BRITAIN)
    x0, y0, x1, y1 = (int(round(v * n)) for v, n in zip(tex.cells["speed_0"], (*tex.image.size, *tex.image.size)))
    side = x1 - x0

    def seen(across, down):
        return tex.image.getpixel((x0 + int(side * across), y0 + int(side * down)))

    assert max(seen(0.5, 0.5)) < 40 and max(seen(0.25, 0.75)) < 40 and max(seen(0.75, 0.25)) < 40  # lower left to upper right
    assert min(seen(0.3, 0.3)) > 230 and min(seen(0.7, 0.7)) > 230


def test_a_kerb_has_no_channel_there():
    from mapcreator.core.scene import Mesh

    def strip(name, wide, x):
        p = np.array([[x, 0, 0], [x + wide, 0, 0], [x + wide, 0, 9], [x, 0, 9]], np.float32)
        uv = np.array([[0, 0], [wide, 0], [wide, 9], [0, 9]], np.float32) / kerbs.KERB_TILE_M
        return name, p, uv

    _, a, ua = strip("", kerbs.CHANNEL_M, 0.0)
    _, b, ub = strip("", 0.15, 1.0)
    tri = np.array([[0, 1, 2], [0, 2, 3]])
    both = Mesh(f"{kerbs.VISUAL}_000", "kerb", np.vstack([a, b]), np.tile(np.array([0, 1, 0], np.float32), (8, 1)),
                np.vstack([ua, ub]), np.vstack([tri, tri + 4]))
    other = replace(both, name="1ROAD_000")
    got = kerbs.without_channels([both, other])
    assert [(m.name, len(m.triangles)) for m in got] == [(both.name, 2), (f"{both.name}_C", 2), ("1ROAD_000", 4)]
    kept, channel, _ = got
    assert kept.material == "kerb" and channel.material == kerbs.PATH_MATERIALS[False]
    assert kept.positions[:, 0].min() == 1.0 and channel.positions[:, 0].max() == pytest.approx(kerbs.CHANNEL_M)
    assert channel.uvs[:, 0].max() * kerbs.PATH_TILE_M == pytest.approx(kerbs.CHANNEL_M)  # the asphalt at its own scale


# -- its buildings -------------------------------------------------------------------------------------------------------


def test_a_box_s_buildings_are_read_from_the_map_once_a_build(tmp_path, monkeypatch):
    """A dozen things ask for the same ones, and round a long road through London each reading took half a minute."""
    from mapcreator.providers import corridor_memo

    streets = [(0.0, 6.0, "house"), (6.0, 6.0, "house"), (12.0, 6.0, "house"), (100.0, 40.0, "retail")]
    asked = []
    monkeypatch.setattr(index, "building_records", lambda path, box, epsg: asked.append(box) or [
        (shapely.box(x, 0.0, x + w, 9.0), {"building": kind}) for x, w, kind in streets])
    settings = replace(config.load(), osm_index=str(tmp_path / "gb.sqlite"))
    corridor_memo.clear()
    box = (0.0, 0.0, 1000.0, 1000.0)
    first, again = (britain.BRITAIN.building_records(box, settings) for _ in range(2))
    outlines = britain.BRITAIN.buildings(box, settings)
    assert len(asked) == 1 and first == again and first[0] is not again[0]  # each asker's own
    assert [b.homes for b in first] == [3, 1]  # a terrace
    assert [g.wkb for g in outlines] == [b.poly.wkb for b in first] and outlines.sources == {""}
    britain.BRITAIN.buildings((0.0, 0.0, 500.0, 500.0), settings)  # another box, and another build
    corridor_memo.clear()
    britain.BRITAIN.buildings(box, settings)
    assert len(asked) == 3
    corridor_memo.clear()
    assert britain.BRITAIN.buildings(box, replace(settings, osm_index="")) == []


# -- its map index joined to the others' ---------------------------------------------------------------------------------


def test_an_index_from_before_europe_was_kept_joins_and_one_with_a_road_there_doesn_t(tmp_path):
    from tests.test_new_zealand import mapped  # an index of squares near Wellington and Hobart

    (tmp_path / "a").mkdir(), (tmp_path / "b").mkdir()
    wood = {"natural": "wood"}
    one = mapped(tmp_path / "a", ("hobart", 1, {"building": "house"}))
    two = mapped(tmp_path / "b", ("wellington", 1, wood), ("wellington", 0.5, {"highway": "residential"}), first=1)
    import json
    import sqlite3

    def only(path, *kept):
        """Its land cover kept for these boxes alone; one by itself is written as an index of early December has it."""
        with sqlite3.connect(path) as con:
            rules = json.loads(con.execute("SELECT value FROM meta WHERE key = 'feature_kinds'").fetchone()[0])
            rules["land_cover"]["within"] = kept[0] if len(kept) == 1 else list(kept)
            con.execute("UPDATE meta SET value = ? WHERE key = 'feature_kinds'", (json.dumps(rules),))
        con.close()

    europe, new_zealand = [-25.0, 34.0, 45.0, 72.0], [165.0, -48.0, 180.0, -34.0]
    only(one, europe)
    only(two, new_zealand)
    out = tmp_path / "joined.sqlite"
    assert index.join_indexes(one, two, out)["land_cover"] == 1
    joined = json.loads(index.metadata(out)["feature_kinds"])["land_cover"]["within"]
    assert sorted(joined) == sorted([europe, new_zealand])
    assert index.join_indexes(out, mapped_again(tmp_path, europe, new_zealand, only), tmp_path / "more.sqlite")
    only(two, europe)  # a road near Wellington, and no word of what covers the land there
    only(one, europe, new_zealand)
    with pytest.raises(index.IndexUnavailable, match=r"\(land_cover\)"):
        index.join_indexes(one, two, out)


def mapped_again(tmp_path, *boxes):
    from tests.test_new_zealand import mapped

    *boxes, only = boxes
    (tmp_path / "c").mkdir()
    path = mapped(tmp_path / "c", ("hobart", 0.5, {"building": "yes"}), first=7)
    only(path, *boxes)
    return path
