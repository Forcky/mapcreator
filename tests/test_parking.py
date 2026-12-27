"""Parking restrictions along kerbed town roads, phase 3b (`core.parking`, `providers.councils.kerb_use`): the council's
lines mirrored and projected onto the kerb as built, bays and yellow lines as paint, parking signs on the footpath,
OSM's oriented parking, and the council's driveways as crossings."""

import numpy as np
import pytest
import shapely

from mapcreator.core import kerbs, mesh, parking, section, signals
from mapcreator.core.scene import LocalFrame
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import kerb_use as ku

FRAME = LocalFrame(0.0, 0.0, 0.0)
GROUND = 10.0
HALF = 4.0


def r(kind, x0, x1, off=HALF + kerbs.CHANNEL_M, rid=None, **kw):
    """A restriction along y = off (left of a road east along y = 0) from x0 to x1."""
    fields = {"park_time": None, "spaces": None, "day_from": None, "day_to": None, "time_from": None,
              "time_to": None, "notes": None, **kw}
    return ku.Restriction(rid if rid is not None else int(x0 * 10 + off), kind, fields["park_time"], fields["spaces"],
                          fields["day_from"], fields["day_to"], fields["time_from"], fields["time_to"],
                          fields["notes"], shapely.LineString([(x0, off), (x1, off)]))


def straight(n=401):
    s = np.arange(n, dtype=float)
    return s, np.column_stack([s, np.zeros(n)]), np.zeros(n)


def kerb_all(n=401):
    k = np.zeros(n)
    k[20:n - 20] = 1.0
    return {"L": k, "R": k.copy()}


def project(rs, n=401):
    s, xy, heading = straight(n)
    return parking.project(s, xy, heading, np.full(n, HALF), np.full(n, HALF), kerb_all(n), rs)


# -- the mirror --------------------------------------------------------------------------------------------------------

def test_the_mirror_holds_kerb_use_in_its_own_tables_and_an_older_one_reads_as_none(tmp_path):
    line = shapely.LineString([(520000.0, 5250000.0), (520020.0, 5250000.0)])
    rows = [("roameter", "60", 3, "Mon", "Sat", "8.30am", "6pm", None, line)]
    path = tmp_path / "m.sqlite"
    kl.write_mirror(path, {kl.HOBART: [(kl.KERB, line)]}, {}, kerb_use={ku.HOBART_KERB_USE: rows})
    got = ku.read(path, (519990.0, 5249990.0, 520030.0, 5250010.0))
    assert len(got) == 1 and got.sources == {ku.HOBART_KERB_USE}
    x = got.restrictions[0]
    assert (x.type, x.park_time, x.spaces, x.day_from, x.time_to) == ("roameter", "60", 3, "Mon", "6pm")
    assert x.line.length == pytest.approx(20.0)
    assert not len(ku.read(path, (0.0, 0.0, 1.0, 1.0)))
    assert "CC BY 4.0" in got.attributions()[0].licence
    old = tmp_path / "old.sqlite"
    kl.write_mirror(old, {kl.HOBART: [(kl.KERB, line)]}, {})
    assert ku.read(old, (519990.0, 5249990.0, 520030.0, 5250010.0)) is None


def test_removed_or_untyped_lines_are_not_mirrored():
    path = [[0.0, 0.0], [10.0, 0.0]]
    assert ku._row({"Type_Description": "roameter", "Status": "Active", "Number_Spaces": 0}, path)[2] is None
    assert ku._row({"Type_Description": "roameter", "Status": "Removed"}, path) is None
    assert ku._row({"Type_Description": None}, path) is None
    assert ku._row({"Type_Description": "roanostd", "Notes": " Yellow Line "}, path)[7] == "Yellow Line"


def test_the_region_reads_none_without_the_table(tmp_path):
    from dataclasses import replace

    from mapcreator import config
    from mapcreator.regions import TASMANIA

    line = shapely.LineString([(520000.0, 5250000.0), (520020.0, 5250000.0)])
    old = tmp_path / "old.sqlite"
    kl.write_mirror(old, {kl.HOBART: [(kl.KERB, line)]}, {})
    base = replace(config.load(), cache_dir=tmp_path, work_dir=tmp_path)
    assert TASMANIA.kerb_use([(519990.0, 5249990.0, 520030.0, 5250010.0)], replace(base, kerb_lines=str(old))) is None
    assert TASMANIA.kerb_use([(0, 0, 1, 1)], replace(base, kerb_lines="")) is None


# -- projecting onto the kerb ------------------------------------------------------------------------------------------

def test_a_restriction_along_the_kerb_is_a_zone_on_that_side_by_station():
    zones = project([r("roameter", 100.0, 130.0, park_time="60", spaces=5)])
    assert len(zones) == 1
    z = zones[0]
    assert z["side"] == "L" and z["from_m"] == pytest.approx(99.5) and z["to_m"] == pytest.approx(130.5)
    assert z["lined"] and z["signed"] and not z["yellow"] and z["spaces"] == 5


def test_a_sketched_line_a_metre_or_two_off_is_still_its_kerb_s_and_one_far_off_isn_t():
    zones = project([r("roaptl", 100.0, 130.0, off=HALF + kerbs.CHANNEL_M + 1.8, rid=1),
                     r("roaptl", 200.0, 230.0, off=-(HALF + kerbs.CHANNEL_M - 1.5), rid=2),
                     r("roaptl", 300.0, 330.0, off=HALF + 12.0, rid=3)])
    assert [(z["side"], round(z["from_m"])) for z in zones] == [("L", 100), ("R", 200)]


def test_where_two_overlap_the_more_restrictive_wins_and_prohibition_is_left_out():
    zones = project([r("roameter", 100.0, 160.0, rid=1), r("roanostd", 140.0, 150.0, rid=2, notes="Yellow Line"),
                     r("roaprohib", 100.0, 200.0, rid=3)])
    assert [(z["type"], round(z["from_m"]), round(z["to_m"])) for z in zones] == [
        ("roameter", 100, 140), ("roanostd", 140, 150), ("roameter", 150, 160)]
    ns = zones[1]
    assert ns["yellow"] and not ns["signed"]


def test_a_line_across_the_road_and_a_short_zone_are_left_out():
    across = ku.Restriction(1, "roanostd", None, None, None, None, None, None, None,
                            shapely.LineString([(100.0, 2.6), (100.0, 9.0)]))
    assert not project([across, r("roaldzn", 150.0, 151.5, rid=2)])


def test_flags_from_the_notes():
    assert parking._flags("roameter", "Signed, no lines")["lined"] is False
    assert parking._flags("roameter", None)["lined"] is True
    assert parking._flags("roanostd", "2m Yellow Line") == {"yellow": True, "lined": False, "signed": False}
    assert parking._flags("roanostd", "signs and yellow line")["signed"] is True
    assert parking._flags("roadrive", None)["signed"] is False
    assert parking._flags("roanostd", None) == {"yellow": False, "lined": False, "signed": True}


def test_osm_bays_only_where_it_gives_an_orientation_and_clear_of_mouths():
    n = 401
    s = np.arange(n, dtype=float)
    tags = [{"highway": "residential", "parking:left": "lane", "parking:left:orientation": "parallel",
             "parking:lane:right": "diagonal"}, {"highway": "residential", "parking:both": "lane"}]
    run = np.where(s < 200, 0, 1)
    keep = {"L": (s >= 140) & (s <= 160), "R": np.zeros(n, bool)}
    zones = parking.osm_zones(s, run, tags, [False, False], kerb_all(n), [], keep)
    got = [(z["side"], z["type"], round(z["from_m"]), round(z["to_m"])) for z in zones]
    assert ("L", "osm_parallel", 20, 140) in got and ("L", "osm_parallel", 160, 200) in got
    assert ("R", "osm_diagonal", 20, 200) in got
    assert not any(z["from_m"] >= 200 for z in zones)  # `parking:both=lane` with no orientation: nothing
    turned = parking.osm_zones(s, run, tags, [True, False], kerb_all(n), [], keep)
    assert {z["side"] for z in turned if z["type"] == "osm_diagonal"} == {"L"}
    council = [{"side": "R", "from_m": 50.0, "to_m": 120.0}]
    assert not any(z["side"] == "R" and z["from_m"] < 120 < z["to_m"]
                   for z in parking.osm_zones(s, run, tags, [False, False], kerb_all(n), council, keep))


# -- what the panels say -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value, text", [("2P", "2P"), ("60", "1P"), ("120", "2P"), ("30", "1/2P"), ("15", "1/4P"),
                                         ("10", "10 MIN"), ("", None), (None, None)])
def test_park_time_as_a_sign_has_it(value, text):
    assert parking.limit_text(value) == text


def test_panel_lines_from_the_fields():
    meter = {"type": "roameter", "park_time": "60", "day_from": "Mon", "day_to": "Sat", "time_from": "8.30am",
             "time_to": "6pm"}
    assert parking.panel_lines(meter) == ("1P", "METER", "8.30AM-6PM", "MON-SAT")
    assert parking.panel_lines({"type": "roaresp", "park_time": "2P", "notes": "Area 11", "day_from": "Mon",
                                "day_to": "Fri", "time_from": "8am", "time_to": "12Midnight"}) == (
        "2P", "AREA 11 PERMITS", "EXCEPTED", "8AM-MIDNIGHT", "MON-FRI")
    assert parking.panel_lines({"type": "roanostd"}) == ("NO", "STOPPING")
    assert parking.panel_lines({"type": "roaldzn", "day_from": "Sat", "day_to": "Sat"}) == ("LOADING", "ZONE", "SAT")
    assert parking.colours("roanostd")[0] == parking.RED and parking.colours("roaptl")[0] == parking.GREEN
    assert parking.colours("roadis")[1] == parking.BLUE


def test_the_atlas_holds_each_panel_once_in_a_power_of_two_texture():
    keys = [("roaptl", (f"{k}P",), "R") for k in range(1, 40)] + [("roaptl", ("1P",), "R")]
    a = parking.atlas(keys)
    w, h = a.image.size
    assert w == 1024 and h & (h - 1) == 0 and h >= 5 * parking.CELL_H
    assert len([c for c in a.cells if isinstance(c, tuple)]) == 39
    assert {"galv", "back", "paint_white", "paint_yellow"} <= set(a.cells)


# -- paint and posts ---------------------------------------------------------------------------------------------------

def kerbed_road(n=401):
    s, xy, heading = straight(n)
    k = kerbs.ramp_in((s >= 20) & (s <= n - 20), s, kerbs.KERB_TAPER_M)
    kb = kerbs.Kerbs({"L": k, "R": k}, {"L": np.full(n, 2.5), "R": np.full(n, 2.5)},
                     {"L": np.full(n, 2.5), "R": np.full(n, 2.5)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    rb = mesh.build_ribbon(xy, np.full(n, GROUND), heading, np.zeros(n), np.full(n, HALF), np.full(n, HALF),
                           np.full(n, section.CROWN), np.full(n, section.CROWN),
                           lambda x, y: np.full(np.shape(x), GROUND - 0.3), **kb.ribbon())
    return s, xy, heading, kb, rb


def zone(kind, a, b, side="L", **kw):
    return {"side": side, "from_m": a, "to_m": b, "type": kind, **parking._flags(kind, kw.get("notes")), **kw}


def test_bays_are_6_m_t_and_l_marks_2_1_m_out_and_yellow_lines_sit_in_the_channel():
    s, xy, heading, kb, rb = kerbed_road()
    zones = [zone("roameter", 100.0, 130.5), zone("roanostd", 140.0, 150.0, notes="Yellow Line"),
             zone("roaptl", 200.0, 230.0, spaces=5, notes="Signed, no lines")]
    b = parking.builder([])
    blocked = {k: np.zeros(len(s), bool) for k in "LR"}
    got = parking.paint(b, zones, rb, s, kb.k, blocked)
    assert got.bays == 5 and got.bay_zones == 1 and got.yellow_m == pytest.approx(10.0)
    pos = np.array(b.parts[parking.PAINT_MATERIAL][0])
    yellow = pos[(pos[:, 0] > 141) & (pos[:, 0] < 149)]
    assert np.allclose(np.abs(yellow[:, 1]), HALF + kerbs.CHANNEL_M - parking.YELLOW_OUT_M, atol=0.05)
    assert yellow[:, 2].max() < GROUND + 0.03  # on the channel, not the kerb
    bays = pos[(pos[:, 0] > 99) & (pos[:, 0] < 132)]
    assert np.abs(bays[:, 1]).min() == pytest.approx(HALF + kerbs.CHANNEL_M - parking.BAY_WIDTH_M, abs=0.01)
    blocked["L"][110:122] = True  # a driveway's crossing: the bays either side only
    b2 = parking.builder([])
    assert parking.paint(b2, zones[:1], rb, s, kb.k, blocked).bays == 2


def test_a_permit_bay_is_painted_only_where_its_source_marks_it():
    s, xy, heading, kb, rb = kerbed_road()
    clear = {k: np.zeros(len(s), bool) for k in "LR"}
    for lined, bays in ((True, 3), (False, 0)):
        z = zone("roaothp", 100.0, 118.0, spaces=3) | {"lined": lined}
        assert parking.paint(parking.builder([]), [z], rb, s, kb.k, clear).bays == bays


def test_posts_at_each_end_shared_where_zones_meet_with_repeaters_and_one_for_a_bus_stop():
    zones = [zone("roameter", 100.0, 170.0), zone("roaldzn", 170.0, 180.0), zone("roabus", 200.0, 215.0),
             zone("roadrive", 230.0, 235.0), zone("roanostd", 240.0, 250.0, notes="yellow line"),
             zone("roaptl", 100.0, 120.0, side="R")]
    flow = {"L": lambda st: 1, "R": lambda st: -1}
    plan = parking.post_plan(zones, flow)
    left = [(round(p.station, 1), [z["type"] for z, _ in p.panels]) for p in plan if p.side == "L"]
    assert left == [(100.3, ["roameter"]), (123.3, ["roameter"]), (146.7, ["roameter"]),
                    (169.7, ["roameter", "roaldzn"]), (179.7, ["roaldzn"]), (200.3, ["roabus"])]
    right = [(round(p.station, 1), a) for p in plan if p.side == "R" for _, a in p.panels]
    assert right == [(100.3, "back"), (119.7, "ahead")]  # traffic on the right drives against the stations


def test_signs_stand_on_the_footpath_solid_and_off_blocked_stations():
    s, xy, heading, kb, rb = kerbed_road()
    zones = [zone("roameter", 100.0, 140.0, park_time="60"), zone("roanostd", 140.0, 160.0)]
    flow = {"L": lambda st: 1, "R": lambda st: -1}
    plan = parking.post_plan(zones, flow)
    b = parking.builder(parking.panel_keys(plan))
    road = signals._Road(s, xy, np.full(len(s), GROUND), heading, np.full(len(s), HALF), np.full(len(s), HALF),
                         np.zeros(len(s)), np.zeros(len(s)), kb)
    blocked = {k: np.zeros(len(s), bool) for k in "LR"}
    blocked["L"][98:104] = True
    got = parking.signs(b, plan, road, flow, blocked)
    assert got.posts == 4 and got.panels == 5 and not got.left_out  # 40 m: a repeater halfway
    first = got.records[0]
    assert first["station_m"] >= 104 and first["n"] == pytest.approx(HALF + kerbs.CHANNEL_M + kerbs.POST_BEHIND_M)
    out = parking.meshes(b, FRAME)
    names = {m.name for m in out}
    assert any(n.startswith("1WALL_PARKING_") for n in names) and any(n.startswith("PARKING_") for n in names)
    assert not next(m for m in out if m.name.startswith("1WALL_PARKING_")).renderable
    # Another post standing where one would go: it moves along.
    b2 = parking.builder(parking.panel_keys(plan))
    again = parking.signs(b2, plan, road, flow, blocked, others=[(got.records[0]["e"], got.records[0]["n"])])
    assert again.records[0]["station_m"] != first["station_m"]


def test_a_post_stands_clear_of_the_view_of_a_no_turn_sign_where_its_zone_has_room():
    s, xy, heading, kb, rb = kerbed_road()
    flow = {"L": lambda st: 1, "R": lambda st: -1}
    road = signals._Road(s, xy, np.full(len(s), GROUND), heading, np.full(len(s), HALF), np.full(len(s), HALF),
                         np.zeros(len(s)), np.zeros(len(s)), kb)
    blocked = {k: np.zeros(len(s), bool) for k in "LR"}

    def stations(zones, signs):
        plan = parking.post_plan(zones, flow)
        got = parking.signs(parking.builder(parking.panel_keys(plan)), plan, road, flow, blocked, read_past=signs)
        assert not got.left_out
        return [r["station_m"] for r in got.records]

    e, n, _ = road.place(road.index(142.0), "L", kerbs.POST_BEHIND_M)
    long = [zone("roanostd", 120.0, 140.0)]
    plain, moved = stations(long, []), stations(long, [(e, n)])
    assert plain[-1] == pytest.approx(139.7, abs=0.6) and moved[-1] <= 142.0 - parking.SIGHT_M
    assert moved[:-1] == plain[:-1]
    # A shorter zone's end post moves past the zone's middle for it.
    tight = [zone("roanostd", 123.5, 139.5)]
    e2, n2, _ = road.place(road.index(136.0), "L", kerbs.POST_BEHIND_M)
    blocked["L"][136:142] = True  # a driveway's crossing, as beside Davey Street's no-right-turn sign
    assert stations(tight, [(e2, n2)])[-1] == pytest.approx(131.0, abs=1.1)
    blocked["L"][:] = False
    # A post past the sign, on the other side of the road, or with no room to move stays where it was.
    assert stations([zone("roanostd", 143.0, 160.0)], [(e, n)]) == stations([zone("roanostd", 143.0, 160.0)], [])
    right = [zone("roanostd", 120.0, 140.0, side="R")]
    assert stations(right, [(e, n)]) == stations(right, [])
    short = [zone("roabus", 138.0, 141.0)]
    assert stations(short, [(e, n)]) == stations(short, [])


def test_no_post_stands_near_the_route_s_ends_where_the_grid_and_pits_are():
    s, xy, heading, kb, rb = kerbed_road()
    zones = [zone("roameter", 25.0, 40.0), zone("roameter", 100.0, 115.0), zone("roaptl", 330.0, 379.0)]
    flow = {"L": lambda st: 1, "R": lambda st: -1}
    plan = parking.post_plan(zones, flow)
    road = signals._Road(s, xy, np.full(len(s), GROUND), heading, np.full(len(s), HALF), np.full(len(s), HALF),
                         np.zeros(len(s)), np.zeros(len(s)), kb)
    blocked = {k: np.zeros(len(s), bool) for k in "LR"}
    got = parking.signs(parking.builder(parking.panel_keys(plan)), plan, road, flow, blocked)
    kept = [r["station_m"] for r in got.records if "left_out" not in r]
    assert kept and all(parking.END_CLEAR_M <= st <= s[-1] - parking.END_CLEAR_M for st in kept)
    assert [r["left_out"] for r in got.records if "left_out" in r] == ["route_end"] * got.left_out
    assert got.left_out == 5  # both ends of the first zone; the last zone's ends and repeater


def test_the_council_s_driveways_become_crossings():
    s, xy, heading, kb, rb = kerbed_road()
    ds = parking.driveways([zone("roadrive", 150.0, 155.0), zone("roameter", 100.0, 140.0)])
    assert len(ds) == 1
    x, records = kerbs.crossovers(s, ds, kb)
    assert x["L"][152] == 1.0 and records[0]["kind"] == "council_driveway"


def test_the_summary_counts_metres_by_type():
    zs = [zone("roameter", 100.0, 130.0), zone("roanostd", 130.0, 140.0, notes="Yellow Line")]
    got = parking.summary(zs)
    assert got["zone_m"] == {"roameter": 30.0, "roanostd": 10.0} and got["yellow_zones"] == 1
    assert got["signed_zones"] == 1
