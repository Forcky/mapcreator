"""The City of Melbourne's parking bays (`providers.councils.melbourne_bays`): bay points chained into kerb runs,
joined to their zones' sign plates, mirrored in MGA55 and drawn through `core.parking`."""

from dataclasses import replace

import numpy as np
import pytest
import shapely

from mapcreator import config
from mapcreator.core import kerbs, parking
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import kerb_use as ku
from mapcreator.providers.councils import melbourne_bays as mb
from mapcreator.regions import australia, region_for

HALF = 4.0
FACE = HALF + kerbs.CHANNEL_M
# A box in Melbourne's CBD (MGA55).
X, Y = 320500.0, 5813000.0
BOX = (X - 10.0, Y - 10.0, X + 80.0, Y + 10.0)


def bays(n, step, x0=0.0, y=0.0, seg=1, kids=None):
    return [(seg, (kids or [None] * n)[k], x0 + k * step, y) for k in range(n)]


def project(rs, n=401, half=HALF):
    s = np.arange(n, dtype=float)
    k = np.zeros(n)
    k[20:n - 20] = 1.0
    return parking.project(s, np.column_stack([s, np.zeros(n)]), np.zeros(n), np.full(n, half), np.full(n, half),
                           {"L": k, "R": k.copy()}, rs)


# -- bays to runs ------------------------------------------------------------------------------------------------------

def test_parallel_bays_chain_into_one_run_half_a_bay_past_each_end():
    got = mb.runs(bays(5, 6.0, x0=100.0), {})
    assert len(got) == 1
    zone, spaces, angle, line = got[0]
    assert (zone, spaces, angle) == (None, 5, None)
    assert line.length == pytest.approx(30.0) and line.coords[0][0] == pytest.approx(97.0)


@pytest.mark.parametrize("step,angle", [(2.55, 90.0), (2.7, 90.0), (3.0, 60.0), (3.7, 45.0), (5.6, None)])
def test_the_bays_spacing_says_their_angle(step, angle):
    assert mb.runs(bays(6, step), {})[0][2] == angle


def test_lone_bays_other_segments_and_long_gaps_are_apart():
    got = mb.runs(bays(1, 6.0, x0=0.0) + bays(3, 6.0, x0=500.0, seg=2) + bays(3, 6.0, x0=520.0, seg=3)
                  + bays(2, 6.0, x0=900.0, seg=4) + bays(2, 6.0, x0=930.0, seg=4), {})
    assert sorted(n for _, n, _, _ in got) == [2, 2, 3, 3]


def test_a_run_takes_its_one_known_zone_and_splits_where_zones_differ():
    one = mb.runs(bays(4, 6.0, kids=[None, "11", None, None]), {"11": 7001})
    assert [(z, n) for z, n, _, _ in one] == [(7001, 4)]
    two = mb.runs(bays(4, 6.0, kids=["11", None, "12", None]), {"11": 7001, "12": 7002})
    assert [(z, n) for z, n, _, _ in two] == [(7001, 1), (None, 1), (7002, 1), (None, 1)]
    assert sum(ln.length for *_, ln in two) == pytest.approx(24.0)
    assert two[0][3].coords[-1][0] == pytest.approx(3.0)  # cut halfway between bays


# -- plates ------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("code,want", [("MP2P", ("roameter", "2P")), ("2P", ("roaptl", "2P")),
                                       ("LZ30", ("roaldzn", "30")), ("QP", ("roaptl", "1/4P")),
                                       ("FP1P", ("roaptl", "1P")), ("FP15", ("roaptl", "15")),
                                       ("DP2P", ("roadis", "2P")), ("PP", None), ("SP", None)])
def test_plate_codes(code, want):
    assert mb._code(code) == want
    if want:
        assert want[0] in parking.PRIORITY


def test_clock_and_days_as_a_sign_has_them():
    assert [mb._clock(t) for t in ("07:00:00", "07:30:00", "19:00:00", "00:00:00", "12:00:00")] == [
        "7am", "7.30am", "7pm", "12Midnight", "12Noon"]
    assert mb._days("Mon-Fri") == ["mon", "tue", "wed", "thu", "fri"]
    assert mb._days("Sat-Sun") == ["sat", "sun"] and mb._days("Sat") == ["sat"] and mb._days("") == []


def test_a_zone_shows_its_longest_weekday_plate_and_disabled_only_alone():
    plates = [("Mon-Fri", "16:00:00", "19:00:00", "MP2P"), ("Mon-Fri", "07:00:00", "16:00:00", "LZ30"),
              ("Sat-Sun", "07:00:00", "22:00:00", "MP2P")]
    assert mb._primary(plates)[3] == "LZ30"
    assert mb._primary([("Mon-Sun", "07:00:00", "22:00:00", "DP2P"),
                        ("Mon-Fri", "07:00:00", "19:00:00", "MP3P")])[3] == "MP3P"
    assert mb._primary([("Mon-Sun", "07:00:00", "22:00:00", "DP2P")])[3] == "DP2P"
    assert mb._primary([("Mon-Fri", "07:30:00", "18:30:00", "PP")]) is None


def test_a_run_is_signed_from_its_plates_and_otherwise_marked_bays_only():
    line = shapely.LineString([(0, 0), (30, 0)])
    plates = {7001: [("Mon-Fri", "07:00:00", "19:00:00", "MP2P")]}
    r = mb.restriction(1, 7001, 5, None, line, plates)
    assert (r.type, r.park_time, r.day_from, r.day_to, r.signed, r.lined, r.spaces) == (
        "roameter", "2P", "Mon", "Fri", True, True, 5)
    z = {"type": r.type, "park_time": r.park_time, "day_from": r.day_from, "day_to": r.day_to,
         "time_from": r.time_from, "time_to": r.time_to}
    assert parking.panel_lines(z) == ("2P", "METER", "7AM-7PM", "MON-FRI")
    plain = mb.restriction(2, 7999, 5, 90.0, line, plates)
    assert (plain.type, plain.signed, plain.lined, plain.angle) == ("parking", False, True, 90.0)


# -- the portal and the mirror -----------------------------------------------------------------------------------------

def test_the_exports_read_as_bays_zones_and_plates_in_mga55():
    got = mb.bays_from_records([{"roadsegmentid": 20456, "kerbsideid": "8888", "latitude": -37.8049227,
                                 "longitude": 144.9599359},
                                {"roadsegmentid": 20456, "kerbsideid": None, "latitude": None, "longitude": 1.0}])
    assert len(got) == 1 and got[0][:2] == (20456, "8888")
    assert 319000 < got[0][2] < 322000 and 5812000 < got[0][3] < 5815000  # Queen Victoria Market, MGA zone 55
    assert mb.zones_from_records([{"kerbsideid": 8888, "zone_number": 7394}, {"kerbsideid": 1, "zone_number": None}]) \
        == {"8888": 7394}
    assert mb.plates_from_records([{"parkingzone": 7500, "restriction_days": "Mon-Fri",
                                    "time_restrictions_start": "07:00:00", "time_restrictions_finish": "19:00:00",
                                    "restriction_display": "MP2P "}]) == [
        (7500, "Mon-Fri", "07:00:00", "19:00:00", "MP2P")]


def _mirror(path):
    runs = [(7001, 5, None, shapely.LineString([(X, Y), (X + 30.0, Y)])),
            (None, 10, 90.0, shapely.LineString([(X + 40.0, Y), (X + 66.0, Y)]))]
    plates = [(7001, "Mon-Fri", "07:00:00", "19:00:00", "MP2P"), (7001, "Sat-Sun", "07:00:00", "22:00:00", "MP2P")]
    kl.write_mirror(path, {}, {mb.MELBOURNE_BAYS: {"url": mb.BAYS, "licence": "CC BY 4.0"}},
                    melbourne_bays={mb.MELBOURNE_BAYS: (runs, plates)})


def test_the_mirror_holds_runs_and_plates_and_an_older_one_reads_as_none(tmp_path):
    path = tmp_path / "m.sqlite"
    _mirror(path)
    got = mb.read(path, BOX)
    assert len(got) == 2 and got.sources == {mb.MELBOURNE_BAYS}
    meter, plain = sorted(got.restrictions, key=lambda r: r.type, reverse=True)
    assert (meter.type, meter.park_time, meter.spaces, meter.signed) == ("roameter", "2P", 5, True)
    assert (plain.type, plain.spaces, plain.angle, plain.signed) == ("parking", 10, 90.0, False)
    assert not len(mb.read(path, (0.0, 0.0, 1.0, 1.0)))
    assert got.attributions()[0].holder == "© City of Melbourne"
    assert ku.read(path, BOX) is None
    old = tmp_path / "old.sqlite"
    kl.write_mirror(old, {}, {})
    assert mb.read(old, BOX) is None


def test_mga_zone_55_reads_melbourne_and_outside_its_area_nothing(tmp_path):
    path = tmp_path / "m.sqlite"
    _mirror(path)
    base = replace(config.load(), cache_dir=tmp_path, work_dir=tmp_path)
    region = region_for(144.963, -37.813)
    assert region is australia(55) and region.epsg == mb.EPSG
    got = region.kerb_use([BOX, BOX], replace(base, kerb_lines=str(path)))
    assert len(got) == 2 and got.sources == {mb.MELBOURNE_BAYS}
    assert not len(region.kerb_use([(400000.0, 5800000.0, 400100.0, 5800100.0)], replace(base, kerb_lines=str(path))))
    assert region.kerb_use([BOX], replace(base, kerb_lines="")) is None
    old = tmp_path / "old.sqlite"
    kl.write_mirror(old, {}, {})
    assert region.kerb_use([BOX], replace(base, kerb_lines=str(old))) is None


# -- through core.parking ----------------------------------------------------------------------------------------------

def test_runs_become_zones_that_keep_their_bay_count_and_sign():
    plates = {7001: [("Mon-Fri", "07:00:00", "19:00:00", "MP2P")]}
    face = 7.0 + kerbs.CHANNEL_M  # a carriageway wide enough for angle bays
    runs = mb.runs(bays(5, 6.0, x0=103.0, y=face - 1.05, kids=["1", None, None, None, None])
                   + bays(10, 2.6, x0=201.3, y=face + 1.5, seg=2), {"1": 7001})
    zones = project([mb.restriction(k, z, n, a, ln, plates) for k, (z, n, a, ln) in enumerate(runs)], half=7.0)
    got = [(z["type"], round(z["from_m"]), round(z["to_m"]), z["spaces"], z["signed"], z.get("angle")) for z in zones]
    assert got == [("roameter", 100, 130, 5, True, None), ("parking", 200, 226, 10, False, 90.0)]


def test_angle_bays_that_count_themselves_are_spaced_by_their_count():
    from tests.test_parking import kerbed_road

    s, xy, heading, kb, rb = kerbed_road()
    z = {"side": "L", "from_m": 100.0, "to_m": 130.0, "type": "parking", "yellow": False, "lined": True,
         "signed": False, "angle": 60.0, "spaces": 10}
    blocked = {k: np.zeros(len(s), bool) for k in "LR"}
    assert parking.paint(parking.builder([]), [z], rb, s, kb.k, blocked).bays == 10
    z["spaces"] = 30  # 1 m bays: not believed, the usual spacing instead
    assert parking.paint(parking.builder([]), [z], rb, s, kb.k, blocked).bays == int(30.0 // parking.ANGLE_BAY_M)


def test_one_zone_split_by_a_short_gap_is_one_zone_with_one_set_of_posts():
    plates = {7572: [("Mon-Fri", "07:00:00", "16:00:00", "LZ30")]}
    line_a = shapely.LineString([(100.0, FACE - 1.05), (112.0, FACE - 1.05)])
    line_b = shapely.LineString([(114.0, FACE - 1.05), (126.0, FACE - 1.05)])
    zones = project([mb.restriction(1, 7572, 2, None, line_a, plates), mb.restriction(2, 7572, 2, None, line_b, plates)])
    assert [(z["type"], round(z["from_m"]), round(z["to_m"]), z["spaces"]) for z in zones] == [("roaldzn", 100, 126, 4)]
    far = shapely.LineString([(120.0, FACE - 1.05), (132.0, FACE - 1.05)])
    apart = project([mb.restriction(1, 7572, 2, None, line_a, plates), mb.restriction(2, 7572, 2, None, far, plates)])
    assert len(apart) == 2  # an 8 m gap: two zones


def test_angle_bays_the_carriageway_can_t_hold_are_drawn_parallel():
    angle = mb.restriction(1, None, 10, 90.0, shapely.LineString([(100.0, FACE + 1.5), (126.0, FACE + 1.5)]), {})
    parallel = mb.restriction(2, None, 4, None, shapely.LineString([(100.0, -FACE + 1.05), (124.0, -FACE + 1.05)]), {})
    wide = project([angle], half=7.0)  # 14.9 m face to face; the bays end 2.45 m short of the middle
    assert wide[0]["angle"] == 90.0 and "angle_dropped" not in wide[0]
    narrow = project([angle, parallel], half=6.0)  # 4.9 m from the middle, but parallel bays across: 3.0 - 0.1 left
    bays = next(z for z in narrow if z["side"] == "L")
    assert "angle" not in bays and bays["angle_dropped"] == 90.0
    middle = project([angle])  # 8.9 m: 3.9 m clear, but the bays reach past the middle (Lonsdale Street's)
    assert "angle" not in middle[0] and middle[0]["angle_dropped"] == 90.0
