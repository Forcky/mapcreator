"""Councils' parking bays drawn as outlines (`providers.councils.kerb_bays`): an outline to a length of kerb, the
words to a sign's days and hours, the mirror's tables, and Launceston's and Perth's own kinds."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import regions
from mapcreator.core import parking
from mapcreator.providers.councils import kerb_bays as kb
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import launceston_bays as lb
from mapcreator.providers.councils import perth_bays as pb

KERB = shapely.LineString([(0, 0), (100, 0)])


def box(x0, y0, x1, y1, turn=0.0):
    return shapely.affinity.rotate(shapely.box(x0, y0, x1, y1), turn, origin=(x0, y0))


def at_kerb(outline):
    lines = np.array([KERB], dtype=object)
    return kb.kerb_length(outline, lines, shapely.STRtree(lines))


# -- outlines ----------------------------------------------------------------------------------------------------------

def test_a_parallel_bay_is_its_own_length_of_kerb():
    spaces, angle, line = at_kerb(box(20, 0.2, 26, 2.4))
    assert (spaces, angle) == (1, None)
    assert shapely.get_coordinates(line) == pytest.approx(np.array([(20, 0), (26, 0)]))


def test_a_long_outline_is_several_bays_and_a_deep_one_a_row_across_the_kerb():
    assert at_kerb(box(20, 0, 38, 2.2))[:2] == (3, None)
    assert at_kerb(box(20, 0, 46, 5.2))[:2] == (10, 90.0)


@pytest.mark.parametrize("turn, angle", [(90, 90.0), (62, 60.0), (45, 45.0), (135, 45.0)])
def test_a_bay_at_an_angle_takes_the_kerb_its_width_covers(turn, angle):
    spaces, got, line = at_kerb(box(50, 0, 55.4, 2.6, turn))
    assert (spaces, got) == (1, angle)
    assert line.length == pytest.approx(2.6 / np.sin(np.radians(angle)), abs=0.01)
    assert abs(line.centroid.x - 50) < 3.0  # by the end at the kerb, not the middle of the bay


def test_a_bay_away_from_every_kerb_is_left_out():
    assert at_kerb(box(20, 1.6, 26, 3.8)) is None
    assert kb.at_kerbs([("signed", 60, None, box(20, 9, 26, 11))], [KERB]) == []
    assert kb.at_kerbs([("signed", 60, None, box(20, 0, 26, 2))], []) == []


def test_of_two_restrictions_on_one_bay_the_one_that_holds_by_day_is_kept():
    here = box(20, 0, 26, 2)
    got = kb.at_kerbs([("night", None, "MON-SUN 6PM-6AM", here), ("day", 30, "MON-FRI 8AM-6PM", here),
                       ("next", 30, "MON-FRI 8AM-6PM", box(26, 0, 32, 2))], [KERB])
    assert [b.kind for b in got] == ["day", "next"]


# -- words -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("words, days, times, hours", [
    ("3P 9:00am-5:30pm Mon-Fri 9:00am-4:00pm Sat", ("mon", "fri"), ("9am", "5.30pm"), 5 * 8.5),
    ("MOTOR VEHICLE 2 HOUR MON-SAT 8AM-6PM, SUN 12-6PM", ("mon", "sat"), ("8am", "6pm"), 50),
    ("1/4 PMon-Fri 8-4", ("mon", "fri"), ("8am", "4pm"), 40),
    ("9-11:30am Sat", ("sat", "sat"), ("9am", "11.30am"), 0),
    ("LOADING ZONE MON-FRI 6AM-NOON", ("mon", "fri"), ("6am", "noon"), 25),
    ("NO STOPPING DAILY 5PM-12AM", ("mon", "sun"), ("5pm", "midnight"), 10),
    ("Taxi zone", (None, None), (None, None), 60),
    ("Vehicles from the hotel", (None, None), (None, None), 60),
    ("ALL OTHER TIMES", (None, None), (None, None), 0),
    (None, (None, None), (None, None), 60),
])
def test_words_give_a_sign_s_days_and_hours(words, days, times, hours):
    h = kb.hold(words)
    assert (h.day_from, h.day_to) == days and (h.time_from, h.time_to) == times and h.minutes == hours * 60


# -- the councils' kinds -----------------------------------------------------------------------------------------------

def bay(kind, minutes=None, words=None, spaces=1, angle=None):
    return kb.Bay(kind, minutes, words, spaces, angle, shapely.LineString([(0, 0), (6, 0)]))


def test_launceston_s_kinds():
    out = {k: lb.restriction(1, bay(k, m)) for k, m in (("signed", 60), ("unrestricted", None), ("permit", None),
                                                        ("motorbike", None), ("no standing", None), ("parklet", None))}
    assert out["parklet"] is None
    assert {k: (r.type, r.lined, r.signed) for k, r in out.items() if r} == {
        "signed": ("roaptl", True, True), "unrestricted": ("parking", True, False),
        "permit": ("roaothp", True, True), "motorbike": ("roamp", True, True),
        "no standing": ("roanostd", False, True)}
    assert out["motorbike"].spaces is None
    line = lb.restriction(2, bay(lb.YELLOW))
    assert line.yellow and not line.signed and line.type == "roanostd"


def test_launceston_s_inactive_bays_and_planned_lines_are_left_out():
    here, a = box(20, 0, 26, 2), {"Class": "Signed", "Parktime_mins": 120, "Signinfo": " 2P  9am-5pm Mon-Fri ",
                                  "Mode": "Active"}
    got = lb.rows([(a, here), (a | {"Mode": "Inactive"}, box(40, 0, 46, 2)), (a | {"Class": None}, box(50, 0, 56, 2))],
                  [({"Mode": m, "Code": c}, KERB) for m, c in (("Active", "Yellow Line"), ("Proposed", "Yellow Line"),
                                                               ("Active", "White Line"))], [KERB])
    assert [(b.kind, b.minutes, b.words) for b in got] == [("signed", 120, "2P 9am-5pm Mon-Fri"),
                                                           (lb.YELLOW, None, None)]


def test_perth_s_kinds():
    def kind(name, words=None):
        r = pb.restriction(1, bay(name, pb.limit(words), words))
        return r and (r.type, r.park_time)

    assert kind("motor vehicle parking", "MOTOR VEHICLE 3HOUR NO FEE") == ("roaptl", "180")
    assert kind("paid motor vehicle parking", "MOTOR VEHICLE 2 HOUR") == ("roameter", "120")
    assert kind("paid motorcycle parking") == ("roamp", None)
    assert kind("loading zone", "LOADING ZONE 30 MIN") == ("roaldzn", "30")
    assert kind("acrod parking") == ("roadis", None)
    assert kind("no standing", "NO STANDING RESIDENTS PERMITS EXCEPTED") == ("roaothp", None)
    assert kind("charter vehicle") is None


def test_every_kind_is_one_the_parking_module_draws():
    kinds = {k for pair in lb.KINDS.values() for k in pair} | {k for _, pair in pb.KINDS for k in pair}
    assert kinds <= set(parking.PRIORITY)
    assert lb.MARKED <= parking.MARKABLE


# -- the mirror --------------------------------------------------------------------------------------------------------

def mirror(path):
    bays = {c.source: [kb.Bay("signed" if c is lb.COUNCIL else "motor vehicle parking", 60, "MON-FRI 8AM-6PM", 2, 45.0,
                              shapely.LineString([(c.area[0] + 500, c.area[1] + 500),
                                                  (c.area[0] + 506, c.area[1] + 500)]))]
            for c in (lb.COUNCIL, pb.COUNCIL)}
    kl.write_mirror(path, {}, {}, kerb_bays=bays)
    return bays


def test_the_mirror_round_trips_and_each_region_reads_its_own(tmp_path):
    path = tmp_path / "kerbs.sqlite"
    bays = mirror(path)
    settings = SimpleNamespace(kerb_lines=str(path))
    for region, council, there in ((regions.TASMANIA, lb.COUNCIL, "launceston_bays"),
                                   (regions.australia(50), pb.COUNCIL, "perth_bays")):
        x, y = council.area[0] + 500, council.area[1] + 500
        near = [(x - 50, y - 50, x + 50, y + 50), (x - 10, y - 10, x + 90, y + 90)]
        got = region.kerb_use(near, settings)  # in both boxes, once
        assert got.sources == {there} and [a.holder for a in got.attributions()] == [council_holder(council)]
        (r,) = got.restrictions
        assert (r.type, r.park_time, r.spaces, r.angle, r.day_from, r.time_to) == (
            "roaptl", "60", 2, 45.0, "mon", "6pm")
        assert r.line.equals(bays[there][0].line)


def council_holder(council):
    return {"launceston_bays": "City of Launceston", "perth_bays": "City of Perth"}[council.source]


def test_a_mirror_from_before_the_bays_has_none(tmp_path):
    path = tmp_path / "kerbs.sqlite"
    kl.write_mirror(path, {}, {})
    a = pb.AREA
    assert pb.read(path, a) is None
    assert regions.australia(50).kerb_use([a], SimpleNamespace(kerb_lines=str(path))) is None


def test_a_live_read_is_cached_and_asks_only_in_the_council_s_area(tmp_path, monkeypatch):
    asked = []

    def fetch(bbox, agent):
        asked.append(bbox)
        return [bay("motor vehicle parking", 60)]

    council = kb.Council(pb.PERTH_BAYS, pb.EPSG, pb.AREA, pb.restriction, fetch)
    x, y = pb.AREA[:2]
    first, again = (council.live((x, y, x + 10, y + 10), tmp_path, "test") for _ in range(2))
    assert len(asked) == 1 and first.restrictions == again.restrictions and len(first.restrictions) == 1
    assert not council.live((0, 0, 1, 1), tmp_path, "test").restrictions and len(asked) == 1
