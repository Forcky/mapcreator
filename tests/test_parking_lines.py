"""Brisbane City Council's parking lines (`providers.councils.parking_lines`): the portal's lines mirrored in MGA56,
read as kerb restrictions that say what is painted, and drawn through `core.parking` as paint only."""

from dataclasses import replace

import numpy as np
import pytest
import shapely

from mapcreator import config
from mapcreator.core import kerbs, parking
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import kerb_use as ku
from mapcreator.providers.councils import parking_lines as pl
from mapcreator.regions import australia, region_for

HALF = 4.0
FACE = HALF + kerbs.CHANNEL_M
WIDE = 7.0  # a carriageway wide enough for angle bays (`parking._fit_angles`)
WIDE_FACE = WIDE + kerbs.CHANNEL_M
# A box in Brisbane's CBD (MGA56) and a line in it.
X, Y = 502400.0, 6961200.0
BOX = (X - 10.0, Y - 10.0, X + 40.0, Y + 10.0)


def feature(marking, colour="Yellow", life="In Service", coords=((153.0251, -27.4698), (153.0253, -27.4697)),
            kind="LineString"):
    g = {"type": kind, "coordinates": [list(map(list, coords))] * 2 if kind == "MultiLineString"
         else list(map(list, coords))}
    return {"type": "Feature", "geometry": g,
            "properties": {"pavementmarkingsubtype": marking, "markingcolour": colour, "assetlifecycle": life}}


def b(kind_or_marking, x0, x1, off=FACE, rid=1, colour="Yellow"):
    """A Brisbane marking along y = off (left of a road east along y = 0) from x0 to x1, as the mirror reads it."""
    return pl.restriction(rid, kind_or_marking, colour, shapely.LineString([(x0, off), (x1, off)]))


def project(rs, n=401, half=HALF):
    s = np.arange(n, dtype=float)
    k = np.zeros(n)
    k[20:n - 20] = 1.0
    return parking.project(s, np.column_stack([s, np.zeros(n)]), np.zeros(n), np.full(n, half), np.full(n, half),
                           {"L": k, "R": k.copy()}, rs)


# -- the portal and the mirror -----------------------------------------------------------------------------------------

def test_the_export_keeps_in_service_kerb_markings_projected_to_mga56():
    rows = pl.rows_from_geojson({"features": [
        feature("No Stopping Line"), feature("Continuous Edge Line", "White"),
        feature("No Stopping Line", life="Disposal Complete"), feature("Loading Zone", life="Preliminary"),
        feature("Parallel Parking Bays - Corner Marking", "White", kind="MultiLineString"),
        {"type": "Feature", "geometry": None, "properties": {"pavementmarkingsubtype": "Taxi Rank"}}]})
    assert [(m, c) for m, c, _ in rows] == [("No Stopping Line", "Yellow"),
                                             ("Parallel Parking Bays - Corner Marking", "White"),
                                             ("Parallel Parking Bays - Corner Marking", "White")]
    x, y = rows[0][2].coords[0]
    assert 502000 < x < 503000 and 6960500 < y < 6962000  # Adelaide Street, MGA zone 56
    assert rows[0][2].length == pytest.approx(22.4, abs=1.0)


def test_the_mirror_holds_the_lines_in_their_own_tables_and_an_older_one_reads_as_none(tmp_path):
    line = shapely.LineString([(X, Y), (X + 20.0, Y)])
    path = tmp_path / "m.sqlite"
    kl.write_mirror(path, {}, {pl.BRISBANE_PARKING_LINES: {"url": pl.EXPORT, "licence": "CC BY 4.0"}},
                    parking_lines={pl.BRISBANE_PARKING_LINES: [("No Stopping Line", "Yellow", line),
                                                               ("Continuous Edge Line", "White", line),
                                                               ("Angle Parking Bays", "White", line)]})
    got = pl.read(path, BOX)
    assert len(got) == 2 and got.sources == {pl.BRISBANE_PARKING_LINES}
    angle, ns = sorted(got.restrictions, key=lambda r: r.type)
    assert (angle.type, angle.angle, angle.lined, angle.signed) == ("parking", pl.ANGLE_DEG, True, False)
    assert (ns.type, ns.yellow, ns.signed) == ("roanostd", True, False)
    assert not len(pl.read(path, (0.0, 0.0, 1.0, 1.0)))
    assert got.attributions()[0].holder == "© Brisbane City Council"
    assert ku.read(path, BOX) is None  # Hobart's table isn't there: no crossing over
    old = tmp_path / "old.sqlite"
    kl.write_mirror(old, {}, {})
    assert pl.read(old, BOX) is None


def test_every_marking_maps_to_a_type_core_parking_knows():
    for marking, (kind, *_rest) in pl.MARKINGS.items():
        assert kind in parking.PRIORITY, marking
    assert b("No Stopping Line", 0, 10).yellow and not b("No Stopping Line", 0, 10, colour="White").yellow
    assert b("Continuous Edge Line", 0, 10) is None and b("Unspecified Zone", 0, 10) is None
    # Angled motorcycle bays drawn car-deep reached into the traffic lane: parallel marks instead.
    assert b("Motorcycle Parking Bays - Angled", 0, 10, colour="White").angle is None


def test_only_mga_zone_56_reads_brisbane_and_outside_its_area_nothing(tmp_path):
    line = shapely.LineString([(X, Y), (X + 20.0, Y)])
    path = tmp_path / "m.sqlite"
    kl.write_mirror(path, {}, {}, parking_lines={pl.BRISBANE_PARKING_LINES: [("No Stopping Line", "Yellow", line)]})
    base = replace(config.load(), cache_dir=tmp_path, work_dir=tmp_path)
    region = region_for(153.025, -27.47)
    assert region is australia(56) and region.epsg == pl.EPSG
    assert australia(55).kerb_use is not region.kerb_use and australia(54).kerb_use is None  # 55: Melbourne's
    got = region.kerb_use([BOX, BOX], replace(base, kerb_lines=str(path)))
    assert len(got) == 1 and got.sources == {pl.BRISBANE_PARKING_LINES}
    assert not len(region.kerb_use([(300000.0, 6900000.0, 300100.0, 6900100.0)], replace(base, kerb_lines=str(path))))
    assert region.kerb_use([BOX], replace(base, kerb_lines="")) is None
    old = tmp_path / "old.sqlite"
    kl.write_mirror(old, {}, {})
    assert region.kerb_use([BOX], replace(base, kerb_lines=str(old))) is None


# -- through core.parking ----------------------------------------------------------------------------------------------

def test_brisbane_zones_are_paint_only_yellow_and_bays_never_signed():
    zones = project([b("No Stopping Line", 100.0, 120.0, off=WIDE_FACE, rid=1),
                     b("Parallel Parking Bays - Corner Marking", 120.0, 150.0, off=WIDE_FACE - 1.6, rid=2,
                       colour="White"),
                     b("Loading Zone", 160.0, 180.0, off=WIDE_FACE, rid=3),
                     b("Angle Parking Bays", 200.0, 220.0, off=WIDE_FACE, rid=4, colour="White")], half=WIDE)
    got = [(z["type"], round(z["from_m"]), round(z["to_m"]), z["yellow"], z["lined"], z["signed"]) for z in zones]
    assert got == [("roanostd", 100, 120, True, False, False), ("parking", 120, 150, False, True, False),
                   ("roaldzn", 160, 180, False, False, False), ("parking", 200, 220, False, True, False)]
    assert zones[-1]["angle"] == pl.ANGLE_DEG and "angle" not in zones[1]
    assert not parking.post_plan(zones, {"L": lambda st: 1, "R": lambda st: -1})


def test_parallel_and_angle_bays_of_one_type_stay_apart():
    zones = project([b("Parallel Parking Bays - Corner Marking", 100.0, 130.0, off=WIDE_FACE, rid=1, colour="White"),
                     b("Angle Parking Bays", 130.0, 160.0, off=WIDE_FACE, rid=2, colour="White")], half=WIDE)
    assert [z.get("angle") for z in zones] == [None, pl.ANGLE_DEG]
    narrow = project([b("Angle Parking Bays", 130.0, 160.0, rid=2, colour="White")])  # 8.9 m: past the middle
    assert "angle" not in narrow[0] and narrow[0]["angle_dropped"] == pl.ANGLE_DEG


def test_angle_bays_from_a_zone_s_angle_are_drawn_as_angle_lines():
    from tests.test_parking import kerbed_road

    s, xy, heading, kb, rb = kerbed_road()
    z = {"side": "L", "from_m": 100.0, "to_m": 126.0, "type": "parking", "yellow": False, "lined": True,
         "signed": False, "angle": 45.0}
    blocked = {k: np.zeros(len(s), bool) for k in "LR"}
    got = parking.paint(parking.builder([]), [z], rb, s, kb.k, blocked)
    assert got.bays == int(26.0 // parking.ANGLE_BAY_M) and got.lines_m == 0.0
