"""Microsoft's building outlines from Overture Maps: the mirror's file, reading it by box, and filling OSM's gaps."""

import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config, regions
from mapcreator.core import buildings as bc
from mapcreator.core import measured_buildings as mb
from mapcreator.core import reach
from mapcreator.core.buildings import Building
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.overture import buildings as ob

EPSG = 28354
LON, LAT = 138.61, -34.83  # Pooraka, South Australia


def _house(lon, lat, w=0.00015, h=0.0001):
    return shapely.box(lon, lat, lon + w, lat + h)


def _squares(polygons):
    out = {}
    for tile, ring in ob.rings(polygons):
        out.setdefault(tile, []).append(ring)
    return sorted(out.items())


def _box(lon0, lat0, lon1, lat1):
    x, y = Transformer.from_crs(LONLAT_CRS, EPSG, always_xy=True).transform([lon0, lon1], [lat0, lat1])
    return x[0], y[0], x[1], y[1]


def test_outlines_come_back_as_they_went_in(tmp_path):
    path = tmp_path / "outlines.sqlite"
    houses = [_house(LON, LAT), _house(LON + 0.02, LAT), shapely.Polygon([(LON, LAT + 0.001), (LON + 1e-4, LAT + 0.001),
                                                                          (LON, LAT + 0.0011)])]
    assert ob.write_mirror(path, _squares(houses), {"release": "test"}) == 3
    got = ob.read(path, _box(LON - 0.001, LAT - 0.001, LON + 0.001, LAT + 0.002), EPSG)
    assert len(got) == 2 and {b.source for b in got} == {ob.SOURCE} and {b.kind for b in got} == {"unknown"}
    want = shapely.transform(houses[0], lambda c: np.column_stack(
        Transformer.from_crs(LONLAT_CRS, EPSG, always_xy=True).transform(c[:, 0], c[:, 1])))
    assert max(shapely.area(shapely.intersection(b.poly, want)) for b in got) == pytest.approx(want.area, rel=0.02)


def test_an_outline_in_the_next_square_that_reaches_into_the_box_is_found(tmp_path):
    path = tmp_path / "outlines.sqlite"
    long = shapely.box(138.6085, LAT, 138.6165, LAT + 0.0002)  # its middle is past 138.61, a square's edge
    ob.write_mirror(path, _squares([long]), {})
    assert len(ob.read(path, _box(138.6084, LAT - 0.0001, 138.6088, LAT + 0.0003), EPSG)) == 1
    assert ob.read(path, _box(138.600, LAT - 0.0001, 138.6080, LAT + 0.0003), EPSG) == []


def test_of_a_box_round_a_road_only_the_outlines_near_the_road_are_kept(tmp_path):
    path = tmp_path / "outlines.sqlite"
    ob.write_mirror(path, _squares([_house(LON, LAT), _house(LON + 0.03, LAT)]), {})
    west, south, _, _ = _box(LON, LAT, LON + 0.01, LAT)
    box = reach.scenery_box([(west, south), (west, south + 5000), (west + 5000, south + 5000)])
    assert len(ob.read(path, box, EPSG)) == 1 and len(ob.read(path, tuple(box), EPSG)) == 2


def test_courtyards_and_shapes_too_big_for_a_building_are_left_out():
    ring = shapely.Polygon(_house(LON, LAT).exterior.coords, [_house(LON + 5e-5, LAT + 3e-5, 2e-5, 2e-5).exterior.coords])
    suburb = shapely.box(LON, LAT, LON + 0.02, LAT + 0.001)
    two = shapely.MultiPolygon([_house(LON, LAT), _house(LON + 0.001, LAT)])
    got = list(ob.rings([ring, suburb, two, shapely.Point(LON, LAT)]))
    assert [len(r) for _, r in got] == [4, 4, 4]


def test_a_file_of_another_format_is_refused(tmp_path):
    path = tmp_path / "outlines.sqlite"
    ob.write_mirror(path, _squares([_house(LON, LAT)]), {})
    with sqlite3.connect(path) as con:
        con.execute("UPDATE meta SET value = '0' WHERE key = 'format_version'")
    con.close()
    with pytest.raises(ValueError, match="build the file again"):
        ob.read(path, _box(LON, LAT, LON + 0.001, LAT + 0.001), EPSG)


def test_outlines_stand_only_where_there_is_no_building_yet():
    mapped = Building(shapely.box(0, 0, 10, 10), "house")
    over, beside = Building(shapely.box(5, 5, 20, 20), source="M"), Building(shapely.box(30, 0, 45, 12), source="M")
    assert mb.fill([mapped], [over, beside]) == [mapped, beside]
    assert mb.fill([], [over]) == [over]
    assert mb.fill([mapped], []) == [mapped]


def _region_settings(path):
    return SimpleNamespace(**{**vars(config.load()), "osm_index": None, "building_outlines": str(path)})


def test_the_mainland_fills_its_gaps_from_the_file_and_credits_it(tmp_path):
    region = regions.region_for(LON, LAT)
    box = _box(LON - 0.001, LAT - 0.001, LON + 0.002, LAT + 0.001)
    path = tmp_path / "outlines.sqlite"
    ob.write_mirror(path, _squares([_house(LON, LAT), _house(LON + 0.001, LAT)]), {})
    assert len(region.building_records(box, _region_settings(path))) == 2
    footprints = region.buildings(box, _region_settings(path))
    assert len(footprints) == 2 and footprints.sources == {ob.SOURCE}
    assert bc.credits(footprints.sources, region) == [ob.ATTRIBUTION]
    assert region.building_records(box, _region_settings("")) == []


def test_a_file_that_cannot_be_read_costs_the_outlines_and_not_the_build(tmp_path, caplog):
    region = regions.region_for(LON, LAT)
    box = _box(LON - 0.001, LAT - 0.001, LON + 0.002, LAT + 0.001)
    assert region.building_records(box, _region_settings(tmp_path / "missing.sqlite")) == []
    (tmp_path / "broken.sqlite").write_text("not a database, however long this line may be" * 10)
    assert region.building_records(box, _region_settings(tmp_path / "broken.sqlite")) == []
    assert caplog.text.count("building outlines unavailable") == 2


def test_the_licence_and_credit():
    assert ob.ATTRIBUTION.licence == "ODbL 1.0" and ob.ATTRIBUTION.redistributable
