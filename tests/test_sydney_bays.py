"""The City of Sydney's accessible parking bays (`providers.councils.sydney_bays`): points laid along their street,
mirrored in MGA56 beside Brisbane's lines, and drawn through `core.parking`."""

from dataclasses import replace

import pytest
import shapely

from mapcreator import config
from mapcreator.core import parking
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import parking_lines as pl
from mapcreator.providers.councils import sydney_bays as sb
from mapcreator.regions import australia, region_for
from tests.test_melbourne_bays import FACE, project

X, Y = 334000.0, 6250000.0  # the city, MGA56
BOX = (X - 10.0, Y - 20.0, X + 210.0, Y + 20.0)
ROADS = [("Crown Street", shapely.LineString([(X, Y), (X + 200.0, Y)])),
         ("Crown Street", shapely.LineString([(X + 200.0, Y), (X + 200.0, Y + 200.0)])),
         ("Other Lane", shapely.LineString([(X, Y + 5.0), (X + 200.0, Y + 5.0)]))]


def point(x=X + 100.0, y=Y + 6.0, **attrs):
    return ({"Street": "Crown Street", "SideOfStreet": "Northside", "NumberParkingSpaces": 1, "ParkingSpaceWidth": 3.2,
             "ParkingSpaceLength": 7.8, "ParkingSpaceAngle": "Parallel", "SignText": None} | attrs, x, y)


# -- points to lengths of kerb -----------------------------------------------------------------------------------------

def test_a_point_becomes_a_length_along_its_own_street():
    (spaces, angle, sign, line), = sb.bays([point(SignText=" Mobility  Parking\xa0Only ")], ROADS)
    assert (spaces, angle, sign) == (1, None, "Mobility Parking Only")
    assert [tuple(c) for c in line.coords] == [(X + 96.1, Y + 6.0), (X + 103.9, Y + 6.0)]
    (_, _, _, round_the_corner), = sb.bays([point(X + 206.0, Y + 100.0, SideOfStreet="Eastside")], ROADS)
    assert round_the_corner.coords[0][0] == pytest.approx(round_the_corner.coords[1][0])


@pytest.mark.parametrize("attrs,length", [
    ({"NumberParkingSpaces": 2, "ParkingSpaceLength": 15.6}, 15.6),  # both bays' length
    ({"NumberParkingSpaces": 2, "ParkingSpaceLength": 5.4}, 10.8),  # one bay's
    ({"NumberParkingSpaces": 3, "ParkingSpaceLength": None}, 18.0), ({"NumberParkingSpaces": None}, 7.8),
    ({"ParkingSpaceAngle": "90-degree", "ParkingSpaceWidth": 3.2}, 3.2),
    ({"ParkingSpaceAngle": "60 rear to kerb", "NumberParkingSpaces": 2, "ParkingSpaceWidth": 2.4}, 5.543)])
def test_the_bays_are_as_long_as_the_row_says(attrs, length):
    (_, angle, _, line), = sb.bays([point(**attrs)], ROADS)
    assert line.length == pytest.approx(length, abs=0.001)
    assert angle == {"90-degree": 90.0, "60 rear to kerb": 60.0}.get(attrs.get("ParkingSpaceAngle"))


def test_a_point_that_contradicts_its_row_or_has_no_street_is_left_out():
    wrong = [point(SideOfStreet="Southside"), point(SideOfStreet=None), point(Street="Crown Streetq"),
             point(Street=None), point(y=Y + 30.0)]
    assert sb.bays(wrong, ROADS) == []


@pytest.mark.parametrize("sign,want", [
    ("Mobility Parking Only", (None, None, None)), ("4P Mobility Parking Only 8am-10pm", ("4P", "8am", "10pm")),
    ("4P Mobility Parking 6am-10pm", ("4P", "6am", "10pm")), ("4P Mobility Parking Space", ("4P", None, None)),
    ("Loading zone from 6am to 10pm, Monday to Saturday. Mobility parking other times", (None, None, None)),
    ("30 minute parking", (None, None, None)), (None, (None, None, None))])
def test_only_a_plain_sign_s_limit_and_hours_are_taken(sign, want):
    r = sb.restriction(1, 1, None, sign, shapely.LineString([(0, 0), (6, 0)]))
    assert (r.park_time, r.time_from, r.time_to) == want
    assert (r.type, r.signed, r.lined, r.yellow) == ("roadis", True, True, False)


# -- the mirror and the region -----------------------------------------------------------------------------------------

def _mirror(path):
    brisbane = [("No Stopping Line", "Yellow", shapely.LineString([(502000.0, 6961000.0), (502020.0, 6961000.0)]))]
    kl.write_mirror(path, {}, {sb.SYDNEY_BAYS: {"url": sb.BAYS, "licence": "CC BY 4.0"}},
                    parking_lines={pl.BRISBANE_PARKING_LINES: brisbane},
                    sydney_bays={sb.SYDNEY_BAYS: sb.bays([point(SignText="4P Mobility Parking Only 8am-10pm")], ROADS)})


def test_mga_zone_56_reads_sydney_s_bays_and_brisbane_s_lines_each_in_its_own_area(tmp_path):
    path = tmp_path / "m.sqlite"
    _mirror(path)
    base = replace(config.load(), cache_dir=tmp_path, work_dir=tmp_path)
    region = region_for(151.21, -33.88)
    assert region is australia(56) and region.epsg == sb.EPSG
    got = region.kerb_use([BOX, BOX], replace(base, kerb_lines=str(path)))
    assert [(r.type, r.park_time, r.spaces) for r in got.restrictions] == [("roadis", "4P", 1)]
    assert [a.holder for a in got.attributions()] == ["© City of Sydney"]
    north = region.kerb_use([(501990.0, 6960990.0, 502030.0, 6961010.0)], replace(base, kerb_lines=str(path)))
    assert [r.type for r in north.restrictions] == ["roanostd"] and north.sources == {pl.BRISBANE_PARKING_LINES}
    assert region.kerb_use([BOX], replace(base, kerb_lines="")) is None


def test_a_mirror_without_sydney_s_bays_still_gives_brisbane_its_lines(tmp_path):
    path = tmp_path / "old.sqlite"
    line = shapely.LineString([(502000.0, 6961000.0), (502020.0, 6961000.0)])
    kl.write_mirror(path, {}, {}, parking_lines={pl.BRISBANE_PARKING_LINES: [("No Stopping Line", "Yellow", line)]})
    settings = replace(config.load(), kerb_lines=str(path))
    assert sb.read(path, BOX) is None and australia(56).kerb_use([BOX], settings) is None
    assert len(australia(56).kerb_use([(501990.0, 6960990.0, 502030.0, 6961010.0)], settings)) == 1


# -- through core.parking ----------------------------------------------------------------------------------------------

def test_an_accessible_bay_is_a_signed_blue_zone_on_its_own_kerb():
    road = [("Crown Street", shapely.LineString([(0.0, 0.0), (400.0, 0.0)]))]
    rows = sb.bays([point(100.0, FACE - 1.0, SignText="4P Mobility Parking Only 8am-10pm")], road)
    (z,) = project([sb.restriction(k, *row) for k, row in enumerate(rows)])
    assert (z["side"], z["type"], z["spaces"], z["signed"], z["lined"]) == ("L", "roadis", 1, True, True)
    assert 95 <= z["from_m"] < z["to_m"] <= 105
    assert parking.panel_lines(z) == ("4P", "DISABLED", "ONLY", "8AM-10PM") and parking.colours("roadis")[1] == parking.BLUE
