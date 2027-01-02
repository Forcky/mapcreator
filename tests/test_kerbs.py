"""Kerbs and footpaths on town roads, phase 1 (`core.kerbs`): the town-road rule, the KC profile over its hidden ramp,
the kerb returns, the driveways' crossings, the FOOTWAY surface, and building on with no parcels or footprints."""

import numpy as np
import pytest
import shapely

from mapcreator.core import grass, kerbs, mesh, package, section, signals, streets, stubs, usual_roads, validate
from mapcreator.core.layout import RoadModel
from mapcreator.core.scene import LocalFrame
from mapcreator.job import Job
from mapcreator.service import db

FRAME = LocalFrame(0.0, 0.0, 0.0)
GROUND = 10.0


def straight(n=1001):
    s = np.arange(n, dtype=float)
    return s, np.column_stack([s, np.zeros(n)]), np.zeros(n)


def town(x0, x1, every=12.0, offset=20.0):
    """House centroids both sides of the road from x0 to x1, one every `every` metres."""
    xs = np.arange(x0, x1, every)
    return np.vstack([np.column_stack([xs, np.full(len(xs), offset)]),
                      np.column_stack([xs, np.full(len(xs), -offset)])])


def plan_of(tags=None, centroids=None, n=1001, half=3.0, **kw):
    s, xy, heading = straight(n)
    tags = tags if tags is not None else {"highway": "residential"}
    return kerbs.plan(s, xy, heading, np.zeros(n, int), [tags], np.full(n, half), np.full(n, half),
                      centroids=town(300, 700) if centroids is None else centroids, **kw)


# -- the town-road rule ------------------------------------------------------------------------------------------------

def test_maxspeed_is_read_in_km_h_and_au_defaults():
    assert kerbs.maxspeed_kmh({"maxspeed": "50"}) == 50
    assert kerbs.maxspeed_kmh({"maxspeed": "60 km/h"}) == 60
    assert kerbs.maxspeed_kmh({"maxspeed": "AU:urban"}) == 50
    assert kerbs.maxspeed_kmh({"maxspeed": "AU:rural"}) == 100
    assert kerbs.maxspeed_kmh({"maxspeed": "30 mph"}) == pytest.approx(48.3, abs=0.1)
    assert kerbs.maxspeed_kmh({}) is None
    assert kerbs.town_speed({}) and kerbs.town_speed({"maxspeed": "60"}) and not kerbs.town_speed({"maxspeed": "70"})


def test_motorways_and_fast_trunk_roads_are_never_kerbed():
    assert kerbs.never_kerbed({"highway": "motorway"})
    assert kerbs.never_kerbed({"highway": "trunk", "maxspeed": "80"})
    assert not kerbs.never_kerbed({"highway": "trunk", "maxspeed": "60"})
    assert not kerbs.never_kerbed({"highway": "residential"})


def test_gaps_under_100_m_close_and_stretches_under_150_m_drop():
    s = np.arange(1000, dtype=float)
    m = (s >= 100) & (s < 300) | (s >= 360) & (s < 450) | (s >= 700) & (s < 800)
    out = kerbs.stretches(m, s)
    assert out[100:450].all()  # the 60 m gap closed, so the 90 m piece joins the first
    assert not out[700:800].any()  # 100 m on its own: dropped
    hard = np.zeros(1000, bool)
    hard[320] = True  # a bridge in the gap stays bare, and the street carries on past it
    out = kerbs.stretches(m, s, hard=hard)
    assert out[100:320].all() and not out[320] and out[321:450].all()
    hard[320:440] = True  # but not for the last 10 m
    out = kerbs.stretches(m, s, hard=hard)
    assert out[100:320].all() and not out[320:].any()


def test_a_longer_gap_closes_where_the_road_still_looks_like_a_street():
    s = np.arange(1500, dtype=float)
    m = (s < 300) | (s >= 640) & (s < 900) | (s >= 1310)
    street = (s >= 300) & (s < 640) & (s % 10 != 0)  # nine tenths of the first gap
    street |= (s >= 900) & (s < 1310)  # and all of the second, too long
    assert not kerbs.stretches(m, s)[300:640].any()
    out = kerbs.stretches(m, s, street=street)
    assert out[:900].all() and not out[900:1310].any()
    assert not kerbs.stretches(m, s, street=street & (s % 3 == 0))[300:640].any()


def test_a_city_street_with_few_buildings_keeps_its_kerbs_and_a_country_road_doesn_t():
    """Hobart's waterfront (27 Dec 2026): 346 m of a one-way street with four lanes had none, between two kerbed ones."""
    s = np.arange(800, dtype=float)
    xy = np.column_stack([s, np.zeros(800)])
    houses = [(x, y) for x in (*range(0, 250, 20), *range(550, 800, 20)) for y in (-20.0, 20.0)]

    def kerbed(tags):
        p = kerbs.plan(s, xy, np.zeros(800), np.zeros(800, int), [tags], np.full(800, 6.0), np.full(800, 6.0),
                       centroids=houses)
        return p.kerb["L"][300:500]

    assert kerbed({"highway": "trunk", "maxspeed": "50", "oneway": "yes", "lanes": "4"}).min() == 1.0
    assert kerbed({"highway": "tertiary", "maxspeed": "50"}).max() == 0.0


def test_a_town_stretch_is_kerbed_and_the_country_either_side_is_not():
    p = plan_of()
    k = p.kerb["L"]
    assert k[400:600].min() == 1.0
    assert k[:250].max() == 0.0 and k[760:].max() == 0.0
    assert p.summary["kerbed_m"] > 300


@pytest.mark.parametrize("tags", [{"highway": "residential", "maxspeed": "80"}, {"highway": "motorway"},
                                  {"highway": "trunk", "maxspeed": "100"}])
def test_no_kerb_on_a_fast_road_even_through_a_town(tags):
    assert not plan_of(tags).any()


def test_no_kerb_on_unsealed_road_or_with_too_few_buildings():
    n = 1001
    assert not plan_of(unsealed=np.ones(n, bool)).any()
    assert not plan_of(centroids=town(300, 700, every=60.0)).any()
    assert not plan_of(centroids=np.zeros((0, 2))).any()


def test_a_bridge_and_its_margin_stay_bare_inside_a_town():
    n = 1001
    blocked = np.zeros(n, bool)
    blocked[495:505] = True
    k = plan_of(blocked=blocked).kerb["L"]
    assert k[490:510].max() == 0.0  # the bridge and BLOCK_MARGIN_M either side
    assert k[400:470].min() == 1.0 and k[530:600].min() == 1.0


def test_a_slip_lane_takes_the_kerb_off_its_own_side_and_only_the_way_it_goes():
    """Fremantle's Marine Terrace: three slip lanes in 800 m took it off both sides for 220 m each, so the street went
    from kerbs and footpaths to a country road's verges and guide posts and back three times."""
    s, _, _ = straight()
    beside = kerbs.gores(s, [(500.0, "right", "ahead")])
    p = plan_of(gores=beside)
    whole = plan_of()
    assert (p.kerb["L"] == whole.kerb["L"]).all()
    assert p.kerb["R"][490:611].max() == 0.0
    assert p.kerb["R"][400:485].min() == 1.0 and p.kerb["R"][615:660].min() == 1.0
    assert (p.half["L"] == whole.half["L"]).all()
    # As wide as mapped there, or its island has no room and the slip lane isn't built.
    assert p.half["R"][490:611] == pytest.approx(3.0) and p.half["R"][400:450] == pytest.approx(whole.half["R"][400:450])

    back = kerbs.gores(s, [(500.0, "left", "back")])
    assert np.flatnonzero(back["L"])[[0, -1]].tolist() == [390, 510] and not back["R"].any()
    either = kerbs.gores(s, [(500.0, "left", None)])
    assert np.flatnonzero(either["L"])[[0, -1]].tolist() == [390, 610]
    # 15 m of kerb between two isn't built.
    two = kerbs.gores(s, [(300.0, "left", "ahead"), (435.0, "left", "ahead")])
    assert two["L"][290:546].all()


def test_a_councils_kerb_along_a_slip_lane_is_not_the_roads_own():
    s, _, _ = straight()
    p = plan_of(half=3.5, council=council_at(4.5, 9.0), gores=kerbs.gores(s, [(500.0, "right", "ahead")]))
    without = plan_of(half=3.5, council=council_at(4.5, 9.0))
    assert p.kerb["R"][495:605].max() == 0.0 and p.kerb["L"][495:605].min() == 1.0
    assert p.half["R"][550] < without.half["R"][550] - 1.0


# -- width -------------------------------------------------------------------------------------------------------------

def k2k(tags, cbd=False):
    """The rule's kerb to kerb for a way with these tags, from the road as `core.section` maps it."""
    return kerbs.kerb_to_kerb(tags, section.width_from_tags(tags)[0], cbd)


@pytest.mark.parametrize("tags, cbd, expected", [
    # each class's measured median (25 Nov 2026, the councils' kerb lines)
    ({"highway": "residential"}, False, 8.0),
    ({"highway": "unclassified"}, False, 8.0),
    ({"highway": "living_street"}, False, 8.0),
    ({"highway": "residential", "oneway": "yes"}, False, 7.3),  # a one-way local street (28 Nov 2026)
    ({"highway": "tertiary", "oneway": "yes"}, False, 10.0),  # one-way tertiary and above: the class's
    ({"highway": "tertiary"}, False, 10.0),
    ({"highway": "secondary"}, False, 12.8),
    ({"highway": "primary"}, False, 12.8),
    ({"highway": "trunk", "maxspeed": "60"}, False, 12.8),
    # marked lanes on a two-way road: at least a collector's 11.0 m; not on a one-way road
    ({"highway": "residential", "lanes": "2"}, False, 11.0),
    ({"highway": "tertiary", "lanes": "2"}, False, 11.0),
    ({"highway": "secondary", "lanes": "2"}, False, 12.8),
    ({"highway": "tertiary", "lanes": "2", "oneway": "yes"}, False, 10.0),
    # a multi-lane road: its lanes x the lane width plus two channels, and no parking lanes on top (was 18.6 m)
    ({"highway": "trunk", "lanes": "4", "oneway": "yes"}, False, 4 * 3.5 + 0.9),
    ({"highway": "trunk", "lanes": "3", "oneway": "yes"}, False, 12.8),
    ({"highway": "primary", "lanes": "4"}, False, 4 * 3.4 + 0.9),
    # no on-street parking, by side; never narrower than the road plus its channels
    ({"highway": "secondary", "parking:both": "no"}, False, 12.8 - 2 * 2.3),
    ({"highway": "secondary", "parking:left": "separate"}, False, 12.8 - 2.3),
    ({"highway": "secondary", "parking:lane:right": "no"}, False, 12.8 - 2.3),
    ({"highway": "secondary", "parking:both": "lane"}, False, 12.8),
    ({"highway": "residential", "parking:both": "no"}, False, 2 * 2.9 + 0.9),
    # CBD-dense: at least 12.5 m
    ({"highway": "residential"}, True, 12.5),
    ({"highway": "primary"}, True, 12.8),
    # a `width` tag wins: the road is drawn that wide (`core.section`), and its channels are outside it
    ({"highway": "residential", "width": "11"}, False, 11.0 + 0.9),
    ({"highway": "trunk", "lanes": "4", "width": "15"}, False, 15.0 + 0.9),
])
def test_kerb_to_kerb_by_class_and_tags(tags, cbd, expected):
    assert k2k(tags, cbd) == pytest.approx(expected)


@pytest.mark.parametrize("tags, cbd, expected", [
    # one carriageway of a divided road: 8.3 m whatever its class (was its class's, 12.8 m on a primary road)
    ({"highway": "primary", "lanes": "2", "oneway": "yes"}, False, 8.3),
    ({"highway": "residential", "oneway": "yes"}, False, 8.3),
    ({"highway": "secondary", "lanes": "1", "oneway": "yes"}, True, 8.3),  # no CBD floor: the carriageway's own
    ({"highway": "trunk", "lanes": "3", "oneway": "yes", "maxspeed": "60"}, False, 3 * 3.5 + 0.9),  # its lanes' floor
    ({"highway": "primary", "oneway": "yes", "width": "9"}, False, 9.0 + 0.9),  # a `width` tag still wins
])
def test_one_carriageway_of_a_divided_road_is_drawn_as_the_carriageway(tags, cbd, expected):
    assert kerbs.kerb_to_kerb(tags, section.width_from_tags(tags)[0], cbd, divided=True) == pytest.approx(expected)


def test_kerb_to_kerb_is_never_narrower_than_the_road_was():
    assert kerbs.kerb_to_kerb({"highway": "residential", "width": "11"}, 5.8, False) == pytest.approx(11.0)
    assert kerbs.kerb_to_kerb({"highway": "residential"}, 9.0, False) == pytest.approx(9.9)  # 9 m plus two channels
    assert kerbs.kerb_to_kerb({"highway": "residential"}, 25.0, False) == pytest.approx(section.MAX_WIDTH)


@pytest.mark.parametrize("tags,expected", [
    ({"highway": "primary"}, 6.7), ({"highway": "residential"}, 5.5), ({"highway": "secondary", "lanes": "2"}, 6.2),
    ({"highway": "tertiary", "width": "7"}, 7.0),
])
def test_a_country_with_widths_of_its_own_has_no_parking_lanes_added(tags, expected):
    tags = usual_roads.with_usual(tags, usual_roads.BRITAIN)
    for cbd in (False, True):
        assert kerbs.kerb_to_kerb(tags, section.width_from_tags(tags)[0], cbd) == pytest.approx(expected + 0.9)


def test_the_rule_meets_the_held_out_streets_measured_medians():
    """The calibration's hold-out: the 30% of streets left out of the fit (tests/data/README.md). Each class with 5 km
    or more of them comes within 0.7 m of its measured median; primary and trunk roads have one street each there."""
    import json
    from pathlib import Path

    data = json.loads((Path(__file__).parent / "data" / "kerb_widths_holdout.json").read_text())
    by_class = {}
    for g in data["groups"]:
        hw = g["tags"]["highway"]
        c = hw if hw in data["classes"] else "local"
        by_class.setdefault(c, []).append((k2k(g["tags"], g["cbd"]), g["metres"]))
    tested = 0
    for c, v in data["classes"].items():
        if v["metres"] < 5000:
            continue
        kk, m = np.array(by_class[c]).T
        order = np.argsort(kk)
        median = kk[order][np.searchsorted(np.cumsum(m[order]), m.sum() / 2)]
        assert abs(median - v["measured_median"]) <= 0.7, (c, median, v["measured_median"])
        tested += 1
    assert tested == 3  # local, tertiary, secondary


@pytest.mark.parametrize("subset", ["divided_carriageway", "one_way_local"])
def test_the_rule_meets_the_held_out_carriageways_and_one_way_streets(subset):
    """The held-out divided carriageways (where the median's kerb was measured, not the far carriageway's) and one-way
    local streets (28 Nov 2026): the rule's median within 1.0 m of the measured, where the old rule was 5.0 and 1.6 m
    off. Under a kilometre each, so a looser bound than the classes'."""
    import json
    from pathlib import Path

    data = json.loads((Path(__file__).parent / "data" / "kerb_widths_holdout.json").read_text())["subsets"][subset]
    kk, m = np.array([(kerbs.kerb_to_kerb(g["tags"], section.width_from_tags(g["tags"])[0], g["cbd"],
                                          data["divided"]), g["metres"]) for g in data["groups"]]).T
    order = np.argsort(kk)
    median = kk[order][np.searchsorted(np.cumsum(m[order]), m.sum() / 2)]
    assert abs(median - data["measured_median"]) <= 1.0, (median, data["measured_median"])


def test_a_divided_run_is_kerbed_at_the_carriageways_width():
    tags = {"highway": "primary", "lanes": "2", "oneway": "yes", "name": "Long Road"}
    plain, divided = plan_of(tags), plan_of(tags, divided_runs=[True])
    assert (divided.half["L"][500] + kerbs.CHANNEL_M) * 2 == pytest.approx(kerbs.DIVIDED_KERB_TO_KERB_M)
    assert (plain.half["L"][500] + kerbs.CHANNEL_M) * 2 == pytest.approx(12.8)
    assert divided.summary["divided_m"] == divided.summary["kerbed_m"] and "divided_m" not in plain.summary


def _carriageways(other: str | None = "opposite", gap_deg: float = 0.00018, name: str = "Long Road",
                  two_way: bool = False):
    """Long Road one way east for 1 km, and its other carriageway 20 m north: one way west (`opposite`), east
    (`same`), or none."""
    from pyproj import Transformer

    from mapcreator.providers.osm import graph

    to_xy = Transformer.from_crs(4326, 28355, always_xy=True)
    lat = -42.8
    nodes = [{"type": "node", "id": i, "lon": 147.300 + 0.001 * i, "lat": lat} for i in range(13)]
    ways = [{"type": "way", "id": 1, "nodes": list(range(13)),
             "tags": {"highway": "primary", "name": "Long Road", **({} if two_way else {"oneway": "yes"})}}]
    if other:
        nodes += [{"type": "node", "id": 100 + i, "lon": 147.300 + 0.001 * i, "lat": lat + gap_deg} for i in range(13)]
        order = [100 + i for i in (reversed(range(13)) if other == "opposite" else range(13))]
        ways.append({"type": "way", "id": 2, "nodes": order,
                     "tags": {"highway": "primary", "name": name, "oneway": "yes"}})
    g = graph.build({"elements": nodes + ways}, to_xy)
    route = graph.route(g, np.column_stack(to_xy.transform([147.3005, 147.3115], [lat, lat])))
    return g, route


@pytest.mark.parametrize("kw, expected", [
    ({}, True),  # the same name, one way the other way, 20 m off
    ({"other": "same"}, False),  # one way the same way: two one-way streets, or a slip lane
    ({"other": None}, False),  # a one-way street
    ({"name": "Short Road"}, False),  # another road's
    ({"gap_deg": 0.0006}, False),  # 67 m off: further than DIVIDED_M
    ({"two_way": True}, False),  # the route's own road two-way: not a carriageway
])
def test_a_divided_roads_carriageway_is_found_by_the_route_stage(kw, expected):
    from mapcreator.core import signs
    from mapcreator.pipeline import route_stage

    g, route = _carriageways(**kw)
    tags = route.ways[int(route.seg_way[0])]["tags"]
    assert signs.divided_carriageway(g, route.xy, tags) is expected
    (run,) = route_stage.runs(route, g)
    assert run.get("divided", False) is expected


# -- the build's log ---------------------------------------------------------------------------------------------------

def test_the_kerb_summary_is_one_line_for_the_log():
    summary = {"kerbed_m": 2287.0, "kerb_to_kerb_m": {"median": 15.8, "p10": 12.1, "p90": 18.9},
               "council": ["hobart"], "council_lines": "ok", "council_bare_m": {"L": 104.0, "R": 0.0},
               "footpath_source_m": {"parcels": 2724.0, "standard": 1056.0}, "parcels": "ok", "divided_m": 310.0}
    assert kerbs.summary_line(summary) == (
        "kerbs: kerbed 2287 m, kerb to kerb median 15.8 m (p10 12.1, p90 18.9), divided carriageways 310 m, council "
        "hobart (ok), bare L 104 m / R 0 m, footpath sides from parcels 2724 m, standard widths 1056 m (parcels ok)")
    rules = {"kerbed_m": 400.0, "kerb_to_kerb_m": {"median": 8.0, "p10": 8.0, "p90": 8.0}, "council_lines": "none",
             "footpath_source_m": {"parcels": 0.0, "standard": 800.0}, "parcels": "none"}
    assert kerbs.summary_line(rules) == (
        "kerbs: kerbed 400 m, kerb to kerb median 8.0 m (p10 8.0, p90 8.0), council none (none), footpath sides from "
        "parcels 0 m, standard widths 800 m (parcels none)")
    assert kerbs.summary_line({"kerbed_m": 0.0, "off": "job"}) == "kerbs: kerbed 0 m (off: job)"
    assert kerbs.summary_line({"kerbed_m": 0.0, "rule_m": 0.0}) == "kerbs: kerbed 0 m (no town stretch)"


def test_the_road_widens_to_kerb_to_kerb_easing_in_and_is_unchanged_outside():
    p = plan_of()
    lip = p.half["L"]
    assert lip[0] == 3.0 and lip[-1] == 3.0  # outside the stretch, as it was
    assert (lip[400:600] + kerbs.CHANNEL_M) * 2 == pytest.approx(kerbs.LOCAL_KERB_TO_KERB_M)  # kerb face to kerb face
    a = int(np.flatnonzero(p.kerb["L"] > 0)[0])
    assert lip[a + 5] < lip[a + 40]  # easing in over WIDTH_EASE_M
    assert np.abs(np.diff(lip)).max() < 0.2  # no step


# -- footpaths ---------------------------------------------------------------------------------------------------------

def test_footpath_sides_from_sidewalk_tags_turned_round_for_a_reversed_way():
    assert kerbs.footpath_sides({}) == (True, True)
    assert kerbs.footpath_sides({"sidewalk": "no"}) == (False, False)
    assert kerbs.footpath_sides({"sidewalk": "left"}) == (True, False)
    assert kerbs.footpath_sides({"sidewalk": "left"}, True) == (False, True)
    assert kerbs.footpath_sides({"sidewalk:right": "no"}) == (True, False)
    assert kerbs.footpath_sides({"sidewalk": "separate"}) == (True, True)
    assert kerbs.footpath_surface({"sidewalk:surface": "paving_stones"}, "L") is True
    assert kerbs.footpath_surface({"sidewalk:left:surface": "asphalt"}, "R", True) is False
    assert kerbs.footpath_surface({}, "L") is None


def parcels_beside(back_m, x0=0.0, x1=1000.0):
    """Lots either side of the road, their boundary `back_m` from the centreline."""
    return [shapely.box(x0, back_m, x1, back_m + 30), shapely.box(x0, -back_m - 30, x1, -back_m)]


def test_the_footpath_reaches_the_parcels_boundary_and_a_wide_suburban_verge_is_a_path_and_grass():
    face = kerbs.LOCAL_KERB_TO_KERB_M / 2
    p = plan_of(parcels=parcels_beside(face + 2.5))  # 2.5 m behind a local road's kerb face
    assert p.path["L"][500] == pytest.approx(2.5, abs=0.05)
    assert p.paved["L"][500] == pytest.approx(2.5, abs=0.05)
    p = plan_of(parcels=parcels_beside(face + 4.0))
    assert p.path["L"][500] == pytest.approx(4.0, abs=0.05)
    assert p.paved["L"][500] == pytest.approx(kerbs.PATH_DEFAULT_M)  # a 1.5 m path at the kerb, grass behind
    p = plan_of(parcels=parcels_beside(face + 9.0))  # too far to be the footpath's
    assert p.path["L"][500] == pytest.approx(kerbs.PATH_DEFAULT_M)


def test_a_building_over_the_boundary_pulls_the_footpath_in_unless_it_would_leave_too_little():
    back = kerbs.CBD_KERB_TO_KERB_M / 2 + 3.5  # walls on the edge make it CBD-dense: a 12.5 m road

    def over(depth):  # a continuous wall along each side, standing `depth` over the reserve's edge
        return [shapely.box(250, back - depth, 760, back + 15), shapely.box(250, -back - 15, 760, -back + depth)]

    def path(depth):
        p = plan_of(parcels=parcels_beside(back), buildings=over(depth), centroids=town(300, 700))
        assert p.cbd[500]
        return p.path["L"][500]

    assert path(1.0) == pytest.approx(2.5, abs=0.05)
    # An awning mapped as a building, 3 m over the edge, would leave 0.5 m: the reserve's edge stands instead.
    assert path(3.0) == pytest.approx(3.5, abs=0.05)


def test_a_cbd_footpath_runs_to_the_building_line_past_the_suburban_limit():
    """Collins Street east (21 Dec 2026): the reserve 5.5-7.5 m behind the kerb with the shopfronts on it. The footpath
    reaches them there, where a suburb's verge that wide would be too far to be the footpath's."""
    face = kerbs.CBD_KERB_TO_KERB_M / 2
    back = face + 7.5
    walls = [shapely.box(x, back, x + 20, back + 15) for x in np.arange(250, 760, 22)]
    walls += [shapely.box(x, -back - 15, x + 20, -back) for x in np.arange(250, 760, 22)]
    p = plan_of(parcels=parcels_beside(back), buildings=walls, centroids=town(300, 700))
    assert p.cbd[500]
    assert p.path["L"][500] == pytest.approx(7.5, abs=0.05)
    assert p.paved["L"][500] == pytest.approx(7.5, abs=0.05)
    far = face + kerbs.PATH_CBD_MAX_M + 2.0  # still a limit: further than this isn't the footpath's
    walls = [shapely.box(x, far, x + 20, far + 15) for x in np.arange(250, 760, 22)]
    walls += [shapely.box(x, -far - 15, x + 20, -far) for x in np.arange(250, 760, 22)]
    p = plan_of(parcels=parcels_beside(far), buildings=walls, centroids=town(300, 700))
    if p.cbd[500]:
        assert p.path["L"][500] == pytest.approx(kerbs.PATH_CBD_M)


def test_with_no_parcels_footpaths_take_the_standard_width():
    """The graceful fallback: no cadastre (the mainland, or theLIST unreachable) is the rule's standard widths."""
    for parcels in (None, lambda boxes: None):
        p = plan_of(parcels=parcels)
        assert p.any()
        assert p.path["L"][500] == pytest.approx(kerbs.PATH_DEFAULT_M)
        assert p.summary["footpath_source_m"]["parcels"] == 0


def footpath(near_face_m, x0=0.0, x1=1000.0, ground=streets.CONCRETE, width=1.2):
    """A footpath mapped on the left, its near edge that far behind the kerb's face (4.0 m out from the line)."""
    y = 4.0 + near_face_m + width / 2
    return streets.Street(shapely.LineString([(x0, y), (x1, y)]), width, streets.PATH, ground)


def test_a_footpath_mapped_behind_a_nature_strip_leaves_grass_at_the_kerb():
    plain = plan_of(tags={"highway": "tertiary", "width": "8"})
    assert plain.paved["L"][500] == plain.path["L"][500] == pytest.approx(kerbs.PATH_DEFAULT_M)
    p = plan_of(tags={"highway": "tertiary", "width": "8"}, footpaths=lambda boxes: [footpath(2.5)])
    assert p.paved["L"][500] == 0 and p.path["L"][500] == pytest.approx(kerbs.PATH_DEFAULT_M)
    assert p.paved["R"][500] == pytest.approx(kerbs.PATH_DEFAULT_M)  # nothing mapped there
    kerbed = p.summary["kerbed_m"]
    assert p.summary["nature_strip_m"] == {"L": kerbed, "R": 0.0} and p.summary["no_footpath_m"]["L"] == 0
    # The ground at the kerb is no wider than leaves room for the mapped one, even where the parcels say so.
    p = plan_of(tags={"highway": "tertiary", "width": "8"}, footpaths=lambda boxes: [footpath(2.0)],
                parcels=parcels_beside(4.0 + 5.0))
    assert p.path["L"][500] == pytest.approx(2.0, abs=0.01) and p.path["R"][500] == pytest.approx(5.0, abs=0.01)


def test_there_is_no_nature_strip_in_front_of_shops_that_stand_on_the_footpath():
    tags = {"highway": "tertiary", "width": "8"}
    shops = [shapely.box(x, 4.0 + 2.5 + 1.2 + 0.4, x + 14, 30) for x in np.arange(300, 420, 18)]  # with lanes between
    p = plan_of(tags=tags, footpaths=lambda boxes: [footpath(2.5)], buildings=shops)
    assert p.paved["L"][360] == p.path["L"][360] == pytest.approx(2.5 + 1.2)
    assert p.paved["L"][600] == 0 and p.summary["nature_strip_m"]["L"] > 200
    # One house near the footpath takes no strip away.
    p = plan_of(tags=tags, footpaths=lambda boxes: [footpath(2.5)], buildings=shops[:1])
    assert (p.paved["L"][p.kerb["L"] > 0] == 0).all()


def test_a_side_with_no_footpath_mapped_is_given_a_nature_strip_and_one_behind_it():
    tags = {"highway": "tertiary", "width": "8"}
    p = plan_of(tags=tags, strips=True)
    kerbed = p.kerb["L"] > 0
    for side in "LR":
        assert p.path[side][500] == pytest.approx(kerbs.USUAL_STRIP_M) and (p.paved[side][kerbed] == 0).all()
        assert (p.walk[side][kerbed] == kerbs.USUAL_PATH_M).all() and p.walk[side][0] == 0
    assert p.summary["made_up_strip_m"] == p.summary["nature_strip_m"] == dict.fromkeys("LR", p.summary["kerbed_m"])
    assert {"walk_left", "walk_right"} <= set(kerbs.arrays(p))
    assert "walk_left" not in kerbs.arrays(plan_of(tags=tags))
    # As wide as the mapped ones' on that side of the street, and a mapped one isn't drawn twice.
    p = plan_of(tags=tags, strips=True, footpaths=lambda boxes: [footpath(2.0, x1=500)])
    assert p.path["L"][600] == pytest.approx(2.0, abs=0.05) and p.path["R"][600] == pytest.approx(kerbs.USUAL_STRIP_M)
    assert p.walk["L"][400] == 0 < p.walk["L"][600]
    # Nobody walks where OSM says there's no footpath.
    p = plan_of(tags={**tags, "sidewalk": "right"}, strips=True)
    assert not p.walk["L"].any() and p.walk["R"][500] > 0


def test_a_made_up_nature_strip_needs_room_before_the_reserve_s_edge_and_the_buildings():
    tags = {"highway": "tertiary", "width": "8"}  # its kerb faces 4.0 m out
    p = plan_of(tags=tags, strips=True, parcels=parcels_beside(4.0 + 3.5))
    assert p.path["L"][500] == pytest.approx(3.5 - kerbs.USUAL_PATH_M, abs=0.05) and p.paved["L"][500] == 0
    p = plan_of(tags=tags, strips=True, parcels=parcels_beside(4.0 + 2.0))  # not enough: a footpath at the kerb
    assert not p.walk and p.paved["L"][500] == p.path["L"][500] == pytest.approx(2.0, abs=0.05)
    # A row of shops at the footpath's back has none in front, nor has a stretch too short for one between two such rows.
    shops = [shapely.box(x, 4.0 + 4.0, x + 14, 30) for x in [*range(300, 420, 16), *range(450, 520, 16)]]
    p = plan_of(tags=tags, strips=True, buildings=shops)
    assert (p.walk["L"][310:510] == 0).all() and (p.paved["L"][310:510] > 0).all()
    assert p.walk["L"][600] > 0 and p.walk["R"][400] > 0


def test_a_footpath_mapped_at_the_kerb_is_the_built_one_in_its_own_material():
    for ground, concrete in ((streets.CONCRETE, True), (streets.SEALED, False)):
        p = plan_of(tags={"highway": "tertiary", "width": "8"}, footpaths=lambda boxes: [footpath(0.4, ground=ground)],
                    concrete_paths=not concrete)
        assert p.paved["L"][500] == pytest.approx(kerbs.PATH_DEFAULT_M)
        assert p.concrete["L"][500] == concrete and p.concrete["R"][500] != concrete  # the right's is what most are
    p = plan_of(tags={"highway": "tertiary", "width": "8", "sidewalk:both:surface": "asphalt"}, concrete_paths=True)
    assert not p.concrete["L"][500]


def test_the_parcels_are_fetched_only_for_the_kerbed_stretches():
    asked = []

    def parcels(boxes):
        asked.extend(boxes)
        return parcels_beside(7.0)

    plan_of(parcels=parcels)
    assert asked and all(b[0] >= 250 - 50 and b[2] <= 760 + 50 for b in asked)
    asked.clear()
    plan_of(centroids=np.zeros((0, 2)), parcels=parcels)
    assert not asked  # nothing kerbed, nothing fetched


def test_cbd_dense_where_walls_stand_on_the_reserve_s_edge():
    back = 4.45 + 2.8
    walls = [shapely.box(x, back, x + 20, back + 15) for x in np.arange(300, 700, 22)]
    walls += [shapely.box(x, -back - 15, x + 20, -back) for x in np.arange(300, 700, 22)]
    p = plan_of(parcels=parcels_beside(back), buildings=walls, centroids=town(300, 700))
    assert p.cbd[400:600].all()
    assert (p.half["L"][450:550] + kerbs.CHANNEL_M) * 2 == pytest.approx(12.5)
    assert p.concrete["L"][500]
    suburb = [shapely.box(x, back + 6, x + 12, back + 18) for x in np.arange(300, 700, 22)]
    assert not plan_of(parcels=parcels_beside(back), buildings=suburb).cbd.any()


# -- the profile and its ramp ------------------------------------------------------------------------------------------

def rows(k=1.0, x=0.0, paved=1.5, out_m=3.0, n=3):
    lip = np.column_stack([np.arange(n, dtype=float), np.full(n, 5.0), np.full(n, GROUND)])
    out = lip + [0.0, out_m, 0.0]
    out[:, 2] = GROUND + kerbs.RAMP_RISE_M + kerbs.PATH_FALL * (out_m - kerbs.KC_WIDTH_M)
    return kerbs.columns(lip, out, np.full(n, k), np.full(n, x), np.full(n, paved))


def test_the_kc_profile_and_its_hidden_ramp():
    c = rows()
    # The ramp: from the channel's lip to the kerb's back, 150 mm over 600 mm.
    assert c.back[0, 1] - c.lip[0, 1] == pytest.approx(kerbs.RAMP_M)
    assert c.back[0, 2] - c.lip[0, 2] == pytest.approx(kerbs.RAMP_RISE_M)
    # The drawn kerb: a 450 mm channel dipping to the face's toe, a face battered 40 mm up to the 110 mm top.
    assert c.toe[0, 1] - c.lip[0, 1] == pytest.approx(0.45)
    assert c.toe[0, 2] == pytest.approx(GROUND - kerbs.CHANNEL_DIP_M)
    assert c.top[0, 1] - c.toe[0, 1] == pytest.approx(0.04)
    assert c.top[0, 2] - c.toe[0, 2] == pytest.approx(0.15, abs=0.01)
    assert c.back[0, 2] > c.top[0, 2]  # the top falls 1 in 30 to the road
    # The footpath: paved 1.5 m from the face, rising 2% away.
    assert c.paved[0, 1] - c.lip[0, 1] == pytest.approx(0.45 + 1.5)
    assert c.paved[0, 2] - c.back[0, 2] == pytest.approx(0.02 * (1.95 - 0.6), abs=1e-6)


def test_a_tapered_kerb_end_lies_in_the_verge_s_plane():
    c = rows(k=0.0)
    lip, out = c.lip[0], c.out[0]
    for p in (c.toe[0], c.top[0], c.back[0], c.paved[0]):
        t = (p[1] - lip[1]) / (out[1] - lip[1])
        assert p[2] == pytest.approx(lip[2] + t * (out[2] - lip[2]))


def test_a_vehicular_crossing_lowers_the_face_and_lengthens_the_ramp():
    c = rows(x=1.0)
    assert c.back[0, 1] - c.lip[0, 1] == pytest.approx(kerbs.CROSSOVER_KC_M)
    assert c.toe[0, 2] - c.lip[0, 2] == pytest.approx(kerbs.CROSSOVER_LIP_M)
    assert c.back[0, 2] - c.lip[0, 2] == pytest.approx(kerbs.RAMP_RISE_M)  # the footpath still starts at kerb height


def kerbed_road(n=401, half=3.0):
    s, xy, heading = straight(n)
    k = kerbs.ramp_in((s >= 100) & (s <= 300), s, kerbs.KERB_TAPER_M)
    z = np.zeros(n)
    kb = kerbs.Kerbs({"L": k, "R": k}, {"L": np.full(n, 2.5), "R": np.full(n, 2.5)},
                     {"L": np.full(n, 2.5), "R": np.full(n, 2.5)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    rb = mesh.build_ribbon(xy, np.full(n, GROUND), heading, z, np.full(n, half), np.full(n, half),
                           np.full(n, section.CROWN), np.full(n, section.CROWN),
                           lambda x, y: np.full(np.shape(x), GROUND - 0.3), **kb.ribbon())
    return s, rb, kb


def test_the_ground_behind_a_footpath_eases_to_its_back_edge_with_no_ramp_to_lift_a_car():
    """The footpath stands 0.4 m over the DEM here: the skirt takes that difference out evenly to its outer edge (still
    on the DEM) rather than in its first fifth, which made a 1 in 4 ramp against the footpath (New Town, Dec 2026)."""
    s, rb, kb = kerbed_road()
    i = 200  # full-height kerb
    for cols in (list(range(rb.road_cols.start, -1, -1)), list(range(rb.road_cols.stop - 1, rb.e.shape[1]))):
        back, rest = cols[1], cols[1:]
        d = np.hypot(np.diff(rb.e[i, rest]), np.diff(rb.n[i, rest]))
        grade = np.diff(rb.h[i, rest]) / d
        assert rb.h[i, back] - (GROUND - 0.3) > 0.3  # the back edge well above the ground
        assert np.abs(grade).max() < 0.06
        assert np.ptp(grade) < 0.01  # one even fall: no crease within the skirt
        assert rb.h[i, cols[-1]] == pytest.approx(GROUND - 0.3)  # the skirt's edge meets the terrain on the DEM
    j = 20  # not kerbed: the skirt as it always was, on the DEM
    assert np.allclose(rb.h[j, :rb.road_cols.start - 1], GROUND - 0.3)


def test_a_footpath_s_and_its_grass_s_texture_lies_on_the_ground_at_any_easting_and_northing():
    """Laid from AC's x and z as the verges' are: from the region's northings (millions of metres) a 32-bit float keeps
    a texture coordinate only to 1/16 of the texture, and the strips showed as flat bands (New Town, Dec 2026)."""
    n, e0, n0 = 401, 525_000.0, 5_255_000.0
    s, rb, _ = kerbed_road(n)
    rb.e, rb.n = rb.e + e0, rb.n + n0
    pieces = kerbs.Pieces.empty()
    cols = kerbs.ribbon_columns(rb, "L", np.ones(n), np.zeros(n), np.full(n, 1.0))  # 1 m paved, then grass
    kerbs.add_strip(pieces, cols, np.ones(n - 1, bool), s, kerbs.windows(s), np.zeros(n - 1, bool))
    out = {m.name: m for m in kerbs.meshes(pieces, LocalFrame(e0, n0, 0.0))}
    assert out["1GRASS_K000"].material == "terrain"  # the ground behind it, not the mown verge
    path, ground = out["1FOOTWAY_000A"], out["1GRASS_K000"]
    assert np.abs(path.uvs * kerbs.PATH_TILE_M - path.positions[:, [0, 2]]).max() < 1e-3
    # Laid as the terrain's pasture is, so the texture runs on from one to the other.
    pasture = grass.BY_KEY[grass.PASTURE]
    assert pasture.warp and pasture.material == ground.material
    assert np.abs(ground.uvs - mesh.warped_uv(*ground.positions[:, [0, 2]].T, pasture.tile_m)).max() < 1e-4
    assert all(np.spacing(np.abs(m.uvs).max()) < 1e-4 for m in (path, ground))


def test_a_long_street_s_kerbs_hold_only_their_own_rows():
    """Each piece once held the whole road's rows, so memory went by the square of the road's length: 54 km of London
    took 5 GB for its kerbs alone (Dec 2026)."""
    n = 6001  # six windows
    s, rb, _ = kerbed_road(n)
    p = np.zeros(n)
    p[1500:1503] = 1.0  # a pram ramp's level foot
    cols = kerbs.ribbon_columns(rb, "L", np.ones(n), np.zeros(n), np.full(n, 1.0), p)
    win = kerbs.windows(s)
    pieces, alone = kerbs.Pieces.empty(), kerbs.Pieces.empty()
    kerbs.add_strip(pieces, cols, np.ones(n - 1, bool), s, win, np.zeros(n - 1, bool), p)
    most = np.bincount(win).max() + 1
    kinds = (pieces.visual, pieces.ramp, pieces.pram, pieces.tgsi, pieces.paths, pieces.grass)
    assert all(kinds) and len(set(win)) > 3
    assert all(len(pos) <= 2 * most for kind in kinds for ps in kind.values() for pos, _, _ in ps)
    for w in np.unique(win):  # window by window comes to the same meshes
        kerbs.add_strip(alone, cols, win == w, s, win, np.zeros(n - 1, bool), p)
    for a, b in zip(kerbs.meshes(pieces, FRAME), kerbs.meshes(alone, FRAME), strict=True):
        assert a.name == b.name and np.array_equal(a.positions, b.positions) and np.array_equal(a.uvs, b.uvs)


def test_the_ramp_is_hidden_road_sharing_the_road_s_edge_and_the_footpath_s_vertices():
    s, rb, kb = kerbed_road()
    pieces = kerbs.Pieces.empty()
    for side in "LR":
        cols = kerbs.ribbon_columns(rb, side, kb.k[side], np.zeros(len(s)), kb.paved[side])
        kerbs.add_strip(pieces, cols, kb.quads(side), s, kerbs.windows(s), np.zeros(len(s) - 1, bool))
    out = kerbs.meshes(pieces, FRAME)
    names = {m.name for m in out}
    assert {"KERB_000", "1ROAD_KB000", "1FOOTWAY_000A"} <= names
    ramp = next(m for m in out if m.name == "1ROAD_KB000")
    assert not ramp.renderable and kerbs.is_ramp(ramp.name) and validate.is_road_mesh(ramp.name)
    assert not kerbs.is_ramp("1ROAD_BK0L") and kerbs.is_ramp("1ROAD_JKB003")
    road = mesh.ribbon_meshes(rb, s, FRAME, skirt=True, kerb={k: kb.quads(k) for k in "LR"})
    others = np.vstack([m.positions for m in road + out if m.name != "1ROAD_KB000" and validate.is_ground_mesh(m.name)])
    from scipy.spatial import cKDTree
    gap, _ = cKDTree(others).query(ramp.positions)
    assert gap.max() < 1e-4  # every ramp vertex is the road's edge or the footpath's start
    # No hole round the kerb: the verge quads are taken out where it runs, and it meets the terrain.
    terrain = mesh.terrain_meshes(rb, 60.0, lambda x, y: np.full(np.shape(x), GROUND - 0.3), FRAME)
    assert not validate.ground_holes(validate.mesh_nodes(road + out + terrain), near_m=20.0)[0].size


# -- crossings at driveways ------------------------------------------------------------------------------------------

class _Mouth:
    def __init__(self, side, s0, s1, kind="driveway"):
        self.side, self.s0, self.s1 = side, s0, s1
        self.junction = {"kind": kind, "way_id": 1}


def test_a_driveway_on_a_kerbed_stretch_gets_a_crossing_with_wings_and_close_ones_join():
    s, rb, kb = kerbed_road()
    x, recs = kerbs.crossovers(s, [_Mouth("L", 199, 201), _Mouth("L", 204, 206), _Mouth("R", 50, 52)], kb)
    assert len(recs) == 2  # the right-hand one isn't on a kerbed stretch
    assert x["L"][199] == 1.0 and x["L"][202] == 1.0  # 3.6 m crossings 1.4 m apart: joined, no kerb between
    assert x["L"][198] == pytest.approx(0.8, abs=0.01) and x["L"][197] == 0.0  # a 1 m wing from 198.2 m
    assert not x["R"].any()
    clear = {"L": np.zeros(len(s), bool), "R": np.zeros(len(s), bool)}
    clear["L"][198:202] = True  # a side road's mouth
    x, recs = kerbs.crossovers(s, [_Mouth("L", 199, 201)], kb, clear)
    assert not recs and not x["L"].any()


# -- returns -----------------------------------------------------------------------------------------------------------

def test_kerb_returns_are_5_m_or_8_m_where_either_road_is_secondary_or_above():
    assert kerbs.return_radius({"highway": "residential"}, {"highway": "unclassified"}) == 5.0
    assert kerbs.return_radius({"highway": "tertiary"}, {"highway": "residential"}) == 5.0
    assert kerbs.return_radius({"highway": "secondary"}, {"highway": "residential"}) == 8.0
    assert kerbs.return_radius({"highway": "residential"}, {"highway": "primary_link"}) == 8.0


def test_a_kerbed_junction_s_stub_flares_at_its_return_and_its_kerb_runs_round_it():
    from tests.test_stubs import FRAME as SFRAME, flat, junction, road

    c, sec = road()
    j = {**junction(300.0, 90.0), "flare_radius_m": kerbs.RETURN_M}
    plain = stubs.plan([junction(300.0, 90.0)], c, sec, flat())["stubs"][0]
    st = stubs.plan([j], c, sec, flat())["stubs"][0]
    assert st["flares"]["upstream"]["radius_m"] == pytest.approx(5.0, abs=0.3)
    assert plain["flares"]["upstream"]["radius_m"] == pytest.approx(8.0, abs=0.3)
    n = len(c["s"])
    k = np.ones(n)
    kb = kerbs.Kerbs({"L": k, "R": k}, {"L": np.full(n, 2.5), "R": np.full(n, 2.5)},
                     {"L": np.full(n, 2.5), "R": np.full(n, 2.5)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    st["kerb"] = True
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], flat(), **kb.ribbon())
    b = stubs.build([st], rb, c["s"], SFRAME, flat(), skirt=True, main_xy=c["xy"], kerbs=kb)
    assert b.stats["kerb_returns"] == 2
    names = {m.name for m in b.meshes}
    assert {"KERB_J000", "1ROAD_JKB000"} <= names
    # The stub's own kerb runs STUB_KERB_M up its edges, then tapers off.
    d = np.arange(30.0)
    w = kerbs.stub_weights(d, True)
    assert w[:10].min() == 1.0 and w[13:].max() == 0.0
    assert not kerbs.stub_weights(d, False).any()


def test_between_two_side_roads_that_leave_together_each_kerb_rises_from_nothing():
    """No return leads to a kerb there: at full height from its first row, its end stood open over the ground, a wedge
    of sky 2 m long."""
    from tests.test_stubs import CLUSTERS, FRAME as SFRAME, flat, road

    c, sec = road()
    pair = [{**j, "flare_radius_m": kerbs.RETURN_M} for j in CLUSTERS["one_node"]]
    plan = stubs.plan(pair, c, sec, flat())["stubs"]
    assert len(plan) == 2 and plan[0]["cluster"] == plan[1]["cluster"]
    for st in plan:
        st["kerb"] = True
    n = len(c["s"])
    kb = kerbs.Kerbs({"L": np.ones(n), "R": np.ones(n)}, {"L": np.full(n, 2.5), "R": np.full(n, 2.5)},
                     {"L": np.full(n, 2.5), "R": np.full(n, 2.5)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], flat(), **kb.ribbon())
    b = stubs.build(plan, rb, c["s"], SFRAME, flat(), skirt=True, main_xy=c["xy"], kerbs=kb)
    assert b.stats["clusters"] == 1 and b.stats["kerb_returns"] == 2
    behind = kerbs.RAMP_RISE_M + kerbs.PATH_FALL * (mesh.VERGE_M - kerbs.KC_WIDTH_M)
    other = [sb.e[0].mean() for sb in b.footprint.ribbons][::-1]
    for sb, away in zip(b.footprint.ribbons, other):
        rise = {col: sb.h[:, col] - sb.h[:, edge] for col, edge in ((sb.road_cols.start - 1, sb.road_cols.start),
                                                                    (sb.road_cols.stop, sb.road_cols.stop - 1))}
        inner, outer = sorted(rise, key=lambda col: abs(sb.e[0, col] - away))
        assert rise[inner][0] == pytest.approx(-mesh.VERGE_M * mesh.VERGE_FALL, abs=1e-6)  # a plain verge's
        assert rise[outer][0] == pytest.approx(behind, abs=1e-6)  # its return's
        assert rise[inner][3:7] == pytest.approx(behind, abs=1e-6) and rise[outer][:7] == pytest.approx(behind, abs=1e-6)
    w = kerbs.stub_weights(np.arange(30.0), True, rising=True)
    assert w[0] == 0.0 and w[2:10].min() == 1.0 and w[13:].max() == 0.0
    short = kerbs.stub_weights(np.arange(7.0), True)  # a stub that ends before its kerb would
    assert short[:5].min() == 1.0 and short[-1] == 0.0


def _kerbed_junction(drop, **kw):
    """A kerbed road with one kerbed side road, on flat ground `drop` below it: (stations, ribbon, `stubs.build`'s)."""
    from tests.test_stubs import FRAME as SFRAME, GROUND as ROAD_H, flat, junction, road

    c, sec = road()
    st = stubs.plan([{**junction(300.0, 90.0), "flare_radius_m": kerbs.RETURN_M}], c, sec, flat())["stubs"][0]
    st["kerb"] = True
    n = len(c["s"])
    k = np.ones(n)
    kb = kerbs.Kerbs({"L": k, "R": k}, {"L": np.full(n, 2.5), "R": np.full(n, 2.5)},
                     {"L": np.full(n, 2.5), "R": np.full(n, 2.5)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    caps = stubs.mainline_caps([st], c["xy"], c["heading"])
    ground = flat(ROAD_H - drop)
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], ground, skirt_cap_l=caps[0], skirt_cap_r=caps[1],
                           run_out=True, **kb.ribbon())
    b = stubs.build([st], rb, c["s"], SFRAME, ground, skirt=True, main_xy=c["xy"], kerbs=kb, **kw)
    return st, rb, b, ground


def test_the_ground_in_a_side_road_s_corner_eases_down_from_its_footpaths_and_returns():
    """Beside the mouth each road's skirt is held to about 0.5 m and a kerb return has none, so the footpath's whole
    height over the ground went in a step of up to 1 in 1 (West Hobart and New Town, Dec 2026)."""
    _, before, b0, dem = _kerbed_junction(0.5)
    assert before.corners is None
    st, rb, b, _ = _kerbed_junction(0.5, corners=np.zeros((0, 2)))
    left = st["side"] == "left"
    back, outer = (rb.road_cols.start - 1, 0) if left else (rb.road_cols.stop, rb.e.shape[1] - 1)
    row = st["mouth"]["rows"][0]
    span = np.hypot(rb.e[row, outer] - rb.e[row, back], rb.n[row, outer] - rb.n[row, back])
    assert span < 2.5  # held short by the side road
    assert (before.h[row, back] - before.h[row, outer]) / span > 0.25
    assert 0 < (rb.h[row, back] - rb.h[row, outer]) / span < 0.12
    assert np.allclose(rb.h[:, back], before.h[:, back])  # the footpath stays where it was
    # A return's edge meets the ground at its own height, which falls away gently in every direction off the pieces.
    ground = rb.run_out(dem)
    for xy, h in b.footprint.edges:
        assert np.allclose(ground(xy[:, 0], xy[:, 1]), h, atol=0.02)
        for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
            far = xy + 1.0 * np.array([np.cos(a), np.sin(a)])
            assert np.abs(ground(far[:, 0], far[:, 1]) - h).max() < 0.15
    # The DEM's own from BANK_MAX_M out, and nothing raised above the footpaths.
    pts = np.vstack([xy for xy, _ in b.footprint.edges])
    assert ground(pts[:, 0] + 300.0, pts[:, 1]) == pytest.approx(dem(pts[:, 0], pts[:, 1]))
    assert max(np.max(r.h) for r in [rb, *b.footprint.ribbons]) <= max(
        np.max(r.h) for r in [before, *b0.footprint.ribbons]) + 1e-9
    # The stub's grass is drawn at its raised ribbon's heights.
    grass = np.concatenate([m.positions[:, 1] for m in b.meshes if m.name.startswith("1GRASS_J")])
    grass0 = np.concatenate([m.positions[:, 1] for m in b0.meshes if m.name.startswith("1GRASS_J")])
    assert len(grass) == len(grass0) and (grass >= grass0 - 1e-5).all() and (grass > grass0 + 0.1).any()


def test_a_corner_s_ground_is_left_alone_above_the_footpaths_and_short_of_another_road():
    _, rb, b, dem = _kerbed_junction(-0.6, corners=np.zeros((0, 2)))  # a cutting: the ground stands above them
    assert rb.corners is None and rb.run_out(dem) is dem
    _, plain, b0, _ = _kerbed_junction(-0.6)
    assert np.array_equal(rb.h, plain.h)
    # Another road's centreline 5 m out from a return, away from the junction: no bank reaches past half way to it.
    st, wide, b, dem = _kerbed_junction(0.5, corners=np.zeros((0, 2)))
    xy = b.footprint.edges[0][0]
    p, mid = xy[len(xy) // 2], sum(st["mouth"]["rows"]) // 2
    out = p - np.array([wide.e[mid, wide.road_cols.start + 2], wide.n[mid, wide.road_cols.start + 2]])
    out /= np.hypot(*out)
    _, rb, _, _ = _kerbed_junction(0.5, corners=(p + 5.0 * out)[None])
    q = (p + 4.0 * out)[None]
    assert wide.corners(q)[0] > 0.1 and rb.corners(q)[0] == 0.0


# -- what stands beside a kerbed road ---------------------------------------------------------------------------------

def test_posts_stand_on_the_footpath_behind_the_kerb_face():
    n = 101
    s, xy, heading = straight(n)
    k = np.zeros(n)
    k[50:] = 1.0
    kb = kerbs.Kerbs({"L": k, "R": k}, {"L": np.full(n, 2.5), "R": np.full(n, 2.5)},
                     {"L": np.full(n, 2.5), "R": np.full(n, 2.5)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    road = signals._Road(s, xy, np.full(n, GROUND), heading, np.full(n, 4.0), np.full(n, 4.0), np.zeros(n),
                         np.zeros(n), kb)
    e, nn, h = road.place(80, "L", signals.POST_OFFSET_M)
    assert nn == pytest.approx(4.0 + kerbs.CHANNEL_M + kerbs.POST_BEHIND_M)
    assert h > GROUND + kerbs.RAMP_RISE_M - 1e-9
    e, nn, h = road.place(20, "L", signals.POST_OFFSET_M)
    assert nn == pytest.approx(4.0 + signals.POST_OFFSET_M) and h < GROUND


def test_the_ai_line_keeps_its_margin_from_the_kerb_face_plus_0_3_m():
    n = 11
    s, xy, heading = straight(n)
    k = np.ones(n)
    road = RoadModel.from_arrays(s, xy, np.zeros(n), heading, np.zeros(n), np.zeros(n), np.full(n, 4.0),
                                 np.full(n, 4.0), np.zeros(n), np.zeros(n), False, k, k)
    assert road.face_left[0] == pytest.approx(4.45)
    assert road.line_left[0] == pytest.approx(4.45 - 0.3)
    rev = RoadModel.from_arrays(s, xy, np.zeros(n), heading, np.zeros(n), np.zeros(n), np.full(n, 4.0),
                                np.full(n, 4.0), np.zeros(n), np.zeros(n), True, k, np.zeros(n))
    assert rev.face_left[0] == pytest.approx(4.0) and rev.face_right[0] == pytest.approx(4.45)


def test_trees_keep_to_the_kerb_or_behind_the_footpath_and_buildings_off_it():
    n = 401
    s, xy, heading = straight(n)
    k = np.zeros(n)
    k[100:300] = 1.0
    kb = kerbs.Kerbs({"L": k, "R": k}, {"L": np.full(n, 3.0), "R": np.full(n, 3.0)},
                     {"L": np.full(n, 3.0), "R": np.full(n, 3.0)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    trees, buildings = kerbs.clear_zones(xy, heading, np.full(n, 4.0), np.full(n, 4.0), kb, 4.0, 2.0)
    face = 4.45
    assert trees.contains(shapely.Point(200, face + 0.5))  # too near the kerb
    assert not trees.contains(shapely.Point(200, face + 0.9))  # a street tree's place
    assert trees.contains(shapely.Point(200, face + 2.0))  # in the footpath
    assert not trees.contains(shapely.Point(200, face + 3.5))  # behind it
    assert trees.contains(shapely.Point(20, 7.5))  # off the kerbed stretch, as before: 4 m past a 4 m half
    assert buildings.contains(shapely.Point(200, face + 2.8)) and not buildings.contains(shapely.Point(200, face + 3.0))


def test_a_side_with_no_kerb_beside_a_kerbed_one_is_kept_clear_from_its_own_wider_edge():
    """The CBD's failing trunk (24 Nov): kerbed on the right, a council's Edge of Formation on the left, whose drawn
    edge (8.85 m out) is far past the plain stretches' widest (4 m). A tree 7.7 m out stood on the road."""
    n = 401
    s, xy, heading = straight(n)
    k_l, k_r = np.zeros(n), np.zeros(n)
    k_r[100:300] = 1.0
    half_l = np.full(n, 4.0)
    half_l[100:300] = 8.85
    kb = kerbs.Kerbs({"L": k_l, "R": k_r}, {"L": np.full(n, 1.5), "R": np.full(n, 3.0)},
                     {"L": np.full(n, 1.5), "R": np.full(n, 3.0)}, {"L": np.zeros(n, bool), "R": np.zeros(n, bool)})
    trees, buildings = kerbs.clear_zones(xy, heading, half_l, np.full(n, 4.0), kb, 4.0, 2.0)
    assert trees.contains(shapely.Point(200, 7.7))  # on the road: cleared
    assert trees.contains(shapely.Point(200, 8.85 + 3.9))  # and the plain clearance past its own edge
    assert not trees.contains(shapely.Point(200, 8.85 + 4.2))
    assert buildings.contains(shapely.Point(200, 8.85 + 1.9)) and not buildings.contains(shapely.Point(200, 8.85 + 2.2))
    assert not trees.contains(shapely.Point(200, -(4.45 + 0.9)))  # the kerbed side keeps its street-tree place


# -- the FOOTWAY surface -----------------------------------------------------------------------------------------------

def test_footway_is_road_s_grip_and_not_valid_track_written_only_when_used():
    plain = package.surfaces_ini()
    assert "FOOTWAY" not in plain
    text = package.surfaces_ini(footway=True)
    blocks = {b.split("KEY=")[1].split("\r\n")[0]: b for b in text.split("[SURFACE_")[1:]}
    assert "IS_VALID_TRACK=0" in blocks["FOOTWAY"] and "FRICTION=1\r\n" in blocks["FOOTWAY"]
    assert "IS_VALID_TRACK=1" in blocks["ROAD"]
    assert validate.undefined_surfaces(["1FOOTWAY_000A"], plain) == ["1FOOTWAY_000A"]
    assert validate.undefined_surfaces(["1FOOTWAY_000A"], text) == []
    assert validate.is_ground_mesh("1FOOTWAY_000A") and not validate.is_road_mesh("1FOOTWAY_000A")


# -- the job option and the fallbacks ---------------------------------------------------------------------------------

def test_the_kerbs_option_defaults_to_auto_and_leaves_earlier_track_ids_alone():
    base = {"track_id": "x", "waypoints": [{"lon": 147.3, "lat": -42.8}, {"lon": 147.31, "lat": -42.8}]}
    a, b = Job.model_validate(base), Job.model_validate({**base, "kerbs": "auto"})
    assert a.kerbs.value == "auto" and db.route_hash(a) == db.route_hash(b)
    assert db.route_hash(Job.model_validate({**base, "kerbs": "none"})) != db.route_hash(a)
    assert "kerbs" not in db.job_dict(a)


class _Region:
    def __init__(self, buildings=None, parcels=None, paths=None):
        self.buildings, self.parcels, self.paths = buildings, parcels, paths
        self.buildings_attribution = self.parcels_attribution = None

    def to_lonlat(self):
        from mapcreator.regions import australia

        return australia(55).to_lonlat()


def _section_kerbs(tmp_path, region, kerbs_option="auto"):
    from mapcreator import config
    from mapcreator.pipeline import route_stage, section_stage
    from mapcreator.pipeline.workdir import WorkDir

    n = 1001
    s, xy, heading = straight(n)
    work = WorkDir(tmp_path)
    np.savez_compressed(work.stage(route_stage.STAGE) / "route.npz", xy=xy)
    job = Job.model_validate({"track_id": "t", "junctions": "none", "kerbs": kerbs_option,
                              "waypoints": [{"lon": 147.3, "lat": -42.8}, {"lon": 147.31, "lat": -42.8}]})
    c = {"s": s, "xy": xy, "heading": heading, "run": np.zeros(n, int)}
    runs = [{"tags": {"highway": "residential"}}]
    return section_stage._kerbs(job, config.load(), region, work, c, runs, np.full(n, 3.0), np.zeros(n, bool))


def test_no_parcels_source_builds_kerbs_at_the_standard_widths_with_a_warning(tmp_path, caplog):
    houses = [shapely.box(x, 15, x + 8, 25) for x in np.arange(300, 700, 12)]

    def broken(bbox, settings):
        raise ConnectionError("unreachable")

    p = _section_kerbs(tmp_path, _Region(buildings=lambda b, st: houses, parcels=broken))
    assert p.any() and p.summary["parcels"] == "unavailable"
    assert p.path["L"][500] == pytest.approx(kerbs.USUAL_STRIP_M) and p.walk["L"][500] == kerbs.USUAL_PATH_M
    assert "land parcels unavailable" in caplog.text


def test_the_section_stage_takes_the_region_s_footpaths_and_credits_them(tmp_path, caplog):
    from mapcreator.pipeline import section_stage
    from mapcreator.pipeline.workdir import WorkDir

    houses = [shapely.box(x, 15, x + 8, 25) for x in np.arange(300, 700, 12)]
    p = _section_kerbs(tmp_path, _Region(buildings=lambda b, st: houses, paths=lambda b, st: [footpath(2.5)]))
    assert p.summary["nature_strip_m"]["L"] > 0 == p.summary["made_up_strip_m"]["L"] and p.concrete["R"][500]
    credits = WorkDir(tmp_path).read_json(section_stage.STAGE, section_stage.ATTRIBUTIONS)
    assert [c["dataset"] for c in credits if "paths" in c["dataset"]] == ["Streets, driveways, tracks and paths beside the road"]

    def broken(bbox, settings):
        raise OSError("down")

    region = _Region(buildings=lambda b, st: houses, paths=broken)
    p = _section_kerbs(tmp_path / "b", region)
    assert p.summary["made_up_strip_m"]["L"] > 0 and "mapped footpaths unavailable" in caplog.text
    region.asphalt_footpaths = True  # Tasmania's are hard against the kerb
    p = _section_kerbs(tmp_path / "c", region)
    assert p.summary["nature_strip_m"]["L"] == 0 and p.paved["L"][500] > 0 and not p.concrete["L"][500]


def test_no_footprints_means_no_kerbs_and_the_build_goes_on(tmp_path, caplog):
    def broken(bbox, settings):
        raise ConnectionError("unreachable")

    p = _section_kerbs(tmp_path, _Region(buildings=broken))
    assert not p.any() and p.summary["off"] == "buildings_unavailable"
    assert "no kerbs" in caplog.text
    assert not _section_kerbs(tmp_path, _Region(), "none").any()


def test_the_section_stage_logs_the_kerb_summary_in_one_info_line(tmp_path, caplog):
    houses = [shapely.box(x, 15, x + 8, 25) for x in np.arange(300, 700, 12)]
    with caplog.at_level("INFO", logger="mapcreator.pipeline.section_stage"):
        p = _section_kerbs(tmp_path, _Region(buildings=lambda b, st: houses))
    lines = [r for r in caplog.records if r.getMessage().startswith("kerbs: ")]
    assert len(lines) == 1 and lines[0].levelname == "INFO"
    assert lines[0].getMessage() == kerbs.summary_line(p.summary)
    assert lines[0].getMessage().startswith(f"kerbs: kerbed {p.summary['kerbed_m']:.0f} m, kerb to kerb median 8.0 m")
    assert "council none (none)" in lines[0].getMessage() and "(parcels none)" in lines[0].getMessage()
    caplog.clear()
    with caplog.at_level("INFO", logger="mapcreator.pipeline.section_stage"):
        _section_kerbs(tmp_path, _Region(), "none")
    assert [r.getMessage() for r in caplog.records] == ["kerbs: kerbed 0 m (off: job)"]


# -- the safety net before validation ----------------------------------------------------------------------------------

def test_a_point_under_a_large_road_triangle_crowded_by_small_ones_is_on_the_road():
    """A large triangle's centroid can be further from a point it holds than 16 small triangles' are (a wide half
    beside a narrow one): the road surface looks further (`validate.NEAR_TRIANGLES`)."""
    big = np.array([[0.0, 1.0, 0.0], [100.0, 1.0, 0.0], [0.0, 1.0, 100.0]], np.float32)
    small = np.array([[[3.0 + 0.2 * i, 1.0, 3.0], [3.1 + 0.2 * i, 1.0, 3.0], [3.0 + 0.2 * i, 1.0, 3.1]]
                      for i in range(30)], np.float32)
    nodes = [{"class": 2, "name": "1ROAD_000", "vertices": {"pos": big}, "indices": np.array([0, 1, 2])},
             {"class": 2, "name": "1ROAD_001", "vertices": {"pos": small.reshape(-1, 3)},
              "indices": np.arange(90)}]
    road = validate.RoadSurface(nodes)
    assert road._heights(2.0, 2.0, 16) == []  # the 16 nearest are the small ones
    assert road.covers(np.array([[2.0, 2.0], [200.0, 200.0]])).tolist() == [True, False]
    assert road.height(2.0, 2.0) == pytest.approx(1.0)


def _road_square(frame, x0=0.0, x1=40.0, y0=-4.0, y1=4.0):
    from mapcreator.core.scene import Mesh

    pos = frame.to_ac(np.array([x0, x1, x1, x0]), np.array([y0, y0, y1, y1]), np.zeros(4))
    return Mesh("1ROAD_000", "road", pos.astype(np.float32), np.tile([0, 1, 0], (4, 1)).astype(np.float32),
                np.zeros((4, 2), np.float32), np.array([[0, 1, 2], [0, 2, 3]]))


def test_a_post_whose_corner_rounds_onto_the_road_is_dropped_whole():
    """The finished track's check takes a collider's corners to the centimetre. A signal post in Ballarat stood 4 mm off
    the road, and its box's faces, each with corners of its own, went one at a time (Dec 2026)."""
    from mapcreator.core.scene import LocalFrame, Mesh

    frame = LocalFrame(0.0, 0.0, 0.0)
    road = _road_square(frame)

    def box(name, x, near):
        """A post's box, its near face `near` north of the origin: four walls, no corner shared between them."""
        ring = [(x, near), (x + 0.1, near), (x + 0.1, near + 0.1), (x, near + 0.1)]
        pos, tri = [], []
        for (e0, n0), (e1, n1) in zip(ring, ring[1:] + ring[:1]):
            tri += [[len(pos), len(pos) + 1, len(pos) + 2], [len(pos), len(pos) + 2, len(pos) + 3]]
            pos += [frame.to_ac(e, n, h) for e, n, h in ((e0, n0, 0.0), (e1, n1, 0.0), (e1, n1, 2.5), (e0, n0, 2.5))]
        pos = np.array(pos, np.float32).reshape(-1, 3)
        return Mesh(name, "x", pos, np.zeros_like(pos), np.zeros((len(pos), 2), np.float32), np.array(tri))

    near, clear = box("1WALL_SIGNAL_0", 10.0, 4.004), box("1WALL_SIGNAL_1", 20.0, 4.02)
    assert not validate.RoadSurface(validate.mesh_nodes([road])["nodes"]).covers(near.positions[:, [0, 2]]).any()
    kept, dropped = validate.drop_colliders_on_road([road, near, clear], [road])
    assert [(d["what"], round(d["x"], 2)) for d in dropped] == [("signal post", 10.05)]
    assert [m.name for m in kept] == ["1ROAD_000", "1WALL_SIGNAL_1"] and len(kept[1].positions) == 16


def test_a_tree_or_post_collider_on_the_road_is_dropped_and_the_rest_kept(tmp_path, caplog):
    from mapcreator.core import scenery
    from mapcreator.core.scene import LocalFrame, Scene
    from mapcreator.pipeline import track_stage

    frame = LocalFrame(0.0, 0.0, 0.0)
    road = _road_square(frame)
    xy = np.array([[10.0, 1.0], [20.0, 9.0], [30.0, -3.95]])  # on the road; well off it; its edge over the road's
    (trunks,) = scenery.trunk_colliders(xy, np.zeros(3), np.full(3, 0.2), np.zeros(3), np.zeros(3), frame)
    kept, dropped = validate.drop_colliders_on_road([road, trunks], [road])
    assert [d["what"] for d in dropped] == ["tree", "tree"]
    assert sorted(round(d["x"]) for d in dropped) == [10, 30]
    (left,) = [m for m in kept if m.name == trunks.name]
    assert len(left.positions) == len(trunks.positions) // 3 and left.triangles.max() < len(left.positions)
    nodes = validate.mesh_nodes(kept)["nodes"]
    surface = validate.RoadSurface(nodes)
    assert not surface.covers(left.positions[:, [0, 2]]).any()  # the validator's own check now passes
    # A post's box the same way; a mesh with nothing left goes.
    from mapcreator.core.scene import Mesh

    box = Mesh("1WALL_SIGNAL_0", "x", trunks.positions[:16], trunks.normals[:16], trunks.uvs[:16],
               trunks.triangles[np.all(trunks.triangles < 16, axis=1)])
    kept, dropped = validate.drop_colliders_on_road([road, box], [road])
    assert [d["what"] for d in dropped] == ["signal post"] and [m.name for m in kept] == ["1ROAD_000"]
    # The track stage logs each, and its tree leaves the Tree FX list.
    scene = Scene(frame=frame, meshes=[road, trunks])
    with caplog.at_level("INFO"):
        out = track_stage._drop_colliders_on_road([scene])
    assert len(out) == 2 and "tree collider dropped: it stood on the road" in caplog.text and "MGA" in caplog.text
    warned = [r for r in caplog.records if r.levelname == "WARNING"]
    counted = [r.getMessage() for r in caplog.records if r.levelname == "INFO"]
    assert len(warned) == 2 and counted == ["colliders dropped: 2 (tree 2)"]  # a warning each, and the count
    from mapcreator.pipeline import scenery_stage
    from mapcreator.pipeline.workdir import WorkDir

    work = WorkDir(tmp_path)
    fx = work.stage(scenery_stage.STAGE) / "treefx"
    fx.mkdir(parents=True)
    (fx / "t.bin").write_bytes(b"")
    pos = frame.to_ac(xy[:, 0], xy[:, 1], np.zeros(3))
    np.savez(fx / "placement.npz", pos=pos, model=np.zeros(3, np.int64), size=np.ones(3), angle=np.zeros(3),
             width=np.ones(3), names=np.array(["t"]))
    ext = tmp_path / "ext"
    ext.mkdir()
    assert track_stage._write_tree_fx(work, ext, without=[(d["x"], d["z"]) for d in out])[1] == 1


def test_nothing_is_dropped_when_every_collider_is_off_the_road():
    from mapcreator.core import scenery
    from mapcreator.core.scene import LocalFrame

    frame = LocalFrame(0.0, 0.0, 0.0)
    road = _road_square(frame)
    (trunks,) = scenery.trunk_colliders(np.array([[20.0, 9.0]]), np.zeros(1), np.full(1, 0.2), np.zeros(1),
                                        np.zeros(1), frame)
    kept, dropped = validate.drop_colliders_on_road([road, trunks], [road])
    assert not dropped and kept[1] is trunks


def test_a_footpath_a_few_millimetres_wide_leaves_no_gap_behind_the_ramp():
    # Dec 2026, in Melbourne: a 7 mm wide footpath was dropped as a sliver, so the ramp's back met nothing.
    n = 5
    lip = np.column_stack([np.zeros(n), np.arange(n, dtype=float), np.zeros(n)])
    out = lip + [4.0, 0.0, 0.1]
    cols = kerbs.columns(lip, out, np.ones(n), np.zeros(n), np.full(n, kerbs.RAMP_M - kerbs.CHANNEL_M + 0.007))
    assert np.array_equal(cols.back, cols.paved)
    wide = kerbs.columns(lip, out, np.ones(n), np.zeros(n), np.full(n, 1.5))
    assert np.allclose(wide.paved[:, 0], kerbs.CHANNEL_M + 1.5)


def test_a_kerb_on_a_verge_narrowing_to_the_channel_s_width_leaves_no_sliver_uncovered():
    """Dec 2026, Bligh Street in Hobart: verges of 0.432, 0.455 and 0.478 m left 0, 5 and 28 mm of grass behind the
    footpath, and the first piece, too thin to draw, was a hole in the ground."""
    for widths in ((0.432, 0.455, 0.478), (0.40, 0.44, 0.46), (0.46, 0.465, 0.469), (1.5, 1.505, 1.6)):
        n = np.arange(len(widths), dtype=float)
        lip = np.column_stack([n, 0 * n, 0 * n])
        out = np.column_stack([n, widths, 0 * n])
        paved = 0.0 if widths[0] < 1 else 1.05
        cols = kerbs.columns(lip, out, np.ones(len(n)), np.zeros(len(n)), np.full(len(n), paved))
        quads = np.ones(len(n) - 1, bool)
        for a, b in ((cols.back, cols.paved), (cols.paved, cols.out)):
            left_out = ~kerbs._area_ok(a, b, quads)
            gap = np.hypot(*(b - a)[:, :2].T)
            assert not (left_out & (np.maximum(gap[:-1], gap[1:]) > 0)).any(), widths


def test_a_suburb_s_footpath_doesn_t_bulge_where_the_reserve_s_depth_changes():
    """Paved to the reserve up to 3 m deep and 1.5 m wide past that, it widened for the few metres the reserve's edge
    took from one depth to the other: 535 places in 95 km of town kerbs (Dec 2026)."""
    def deep(*spans, n=200):
        w = np.full(n, 1.5)
        for a, b, m in spans:
            w[a:b] = m
        return np.convolve(np.pad(w, 3, mode="edge"), np.full(7, 1 / 7), mode="valid")

    town, cbd = np.zeros(200, bool), np.ones(200, bool)
    width = deep((60, 140, 5.5))  # a wide verge from 60 to 140 m
    assert ((width > 1.6) & (width <= 3.0)).any()
    assert np.allclose(kerbs._paved(width, town, 1.0), 1.5)
    assert np.array_equal(kerbs._paved(width, cbd, 1.0), width)  # a CBD's is paved to the reserve
    width = deep((60, 140, 2.6), (95, 103, 5.0))  # paved to a reserve 2.6 m deep, past a gap in it
    paved = kerbs._paved(width, town, 1.0)
    assert np.allclose(paved[70:130], 2.6, atol=0.05) and np.allclose(paved[:50], 1.5) and np.allclose(paved[150:], 1.5)
    assert np.abs(np.diff(paved)).max() < 0.35 and (paved <= width).all()
    width = deep((60, 70, 1.2))  # where the reserve is shallower the path is as narrow as that, however short
    assert kerbs._paved(width, town, 1.0)[64] == pytest.approx(1.2)
    width = np.where(np.arange(200) < 80, 0.0, 2.4)  # no kerb, then a stretch of one width: that, to its end
    assert np.array_equal(kerbs._paved(width, town, 1.0), width)


# -- a road authority's survey of which sides have a kerb --------------------------------------------------------------

def surveyed(left, right, n=1001):
    return {"L": np.full(n, float(left)), "R": np.full(n, float(right))}


def test_a_survey_says_where_a_kerb_is_instead_of_the_town_rule():
    s = straight()[0]
    assert not plan_of(surveyed=surveyed(0, 0)).any()  # a town the survey has no kerb in
    one = plan_of(surveyed=surveyed(1, 0))
    assert (one.kerb["L"][10:-10] == 1).all() and not one.kerb["R"].any()  # with no buildings too, on that side alone
    unsaid = plan_of(surveyed=surveyed(np.nan, np.nan))
    np.testing.assert_array_equal(unsaid.kerb["L"], plan_of().kerb["L"])
    # Only the town's own part has a footpath, unless OSM tags one.
    town_part = (s > 320) & (s < 680)
    assert (one.paved["L"][town_part] > 0).all() and not one.paved["L"][(s > 20) & (s < 200)].any()
    tagged = plan_of({"highway": "residential", "sidewalk": "left"}, surveyed=surveyed(1, 1))
    assert (tagged.paved["L"][20:-20] > 0).all() and not tagged.paved["R"].any()
    assert one.summary["surveyed_m"] == {"kerb": {"L": 1001.0, "R": 0.0}, "none": {"L": 0.0, "R": 1001.0}}


@pytest.mark.parametrize("cls, limit, kerbed", [("primary", "80", True), ("primary", "90", False), ("trunk", "80", True),
                                                ("motorway", "80", False)])
def test_a_surveyed_kerb_stands_on_roads_up_to_80_km_h(cls, limit, kerbed):
    p = plan_of({"highway": cls, "maxspeed": limit}, centroids=np.zeros((0, 2)), surveyed=surveyed(1, 1))
    assert p.any() == kerbed


# -- a council's kerbs that aren't quite this road's --------------------------------------------------------------------

def council_at(left, right):
    """A council's plain kerbs `left` and `right` metres from the road's line, along all of it; None for none."""
    from mapcreator.providers.councils.kerb_lines import KERB, KerbLines

    lines = [("launceston", KERB, shapely.LineString([(0, y), (1000, y)])) for y in (left, right and -right) if y]
    return lambda boxes: KerbLines(lines, {"launceston"})


def test_a_divided_road_doesn_t_take_the_far_carriageway_s_kerb_for_its_own():
    p = plan_of(half=3.5, council=council_at(3.6, 12.0), divided_runs=[True])
    assert p.half["L"][500] == pytest.approx(3.6 - kerbs.CHANNEL_M, abs=0.05)
    assert p.half["L"][500] + p.half["R"][500] + 2 * kerbs.CHANNEL_M == pytest.approx(kerbs.DIVIDED_KERB_TO_KERB_M, abs=0.1)
    assert not p.council_kerb["R"].any() and p.council_kerb["L"][500]
    # Nor is it centred between its own kerb and that one.
    nearer = plan_of(half=3.5, council=council_at(5.7, 11.2), divided_runs=[True])
    assert nearer.half["L"][500] == pytest.approx(5.7 - kerbs.CHANNEL_M, abs=0.05) and not nearer.council_kerb["R"].any()
    alone = plan_of(half=3.5, council=council_at(None, 12.0), divided_runs=[True])
    assert not alone.council_kerb or not alone.council_kerb["R"].any()
    both_ways = plan_of(half=3.5, council=council_at(3.6, 12.0))  # not divided: a wide road is as wide as it is
    assert both_ways.half["R"][500] == pytest.approx(12.0 - kerbs.CHANNEL_M, abs=0.05)


def test_a_divided_road_s_lane_left_too_narrow_by_the_map_s_line_is_given_its_width_from_the_other():
    p = plan_of(half=3.5, council=council_at(2.7, 5.5), divided_runs=[True])
    assert p.half["L"][500] == pytest.approx(2.7 + kerbs.COUNCIL_CENTRE_M - kerbs.CHANNEL_M, abs=0.05)  # centred, as any road
    assert p.half["L"][500] + p.half["R"][500] == pytest.approx(2.7 + 5.5 - 2 * kerbs.CHANNEL_M, abs=0.05)
    p = plan_of(half=3.5, council=council_at(2.7, 8.8), divided_runs=[True])  # too far off the middle for that
    assert p.half["L"][500] == pytest.approx(kerbs.COUNCIL_LANE_M, abs=0.05)
    assert p.half["L"][500] + p.half["R"][500] == pytest.approx(2.7 + 8.8 - 2 * kerbs.CHANNEL_M, abs=0.1)
    narrow = plan_of(half=2.0, council=council_at(2.7, 2.9), divided_runs=[True])  # a narrow street: shared alike, no wider
    assert narrow.half["L"][500] == pytest.approx(2.8 - kerbs.CHANNEL_M, abs=0.05)


def test_a_council_s_edge_opens_out_along_the_road_not_at_once():
    from mapcreator.providers.councils.kerb_lines import KERB, KerbLines

    lines = [("launceston", KERB, shapely.LineString(p))
             for p in ([(0, 4), (1000, 4)], [(0, -4), (500, -4)], [(500, -12), (1000, -12)])]
    half = plan_of(half=3.5, council=lambda boxes: KerbLines(lines, {"launceston"})).half["R"]
    assert half[300] == pytest.approx(4 - kerbs.CHANNEL_M, abs=0.05) and half[600] == pytest.approx(12 - kerbs.CHANNEL_M, abs=0.05)
    assert np.abs(np.diff(half[350:650])).max() <= kerbs.COUNCIL_TAPER + 1e-6


def corner(radius_m: float, before_m: int = 120):
    """A road that turns left by 90 degrees round a corner, a station a metre: (s, xy, heading)."""
    turn = int(np.ceil(radius_m * np.pi / 2))
    heading = np.concatenate([[0.0], np.cumsum(np.concatenate([np.zeros(before_m), np.full(turn, np.pi / 2 / turn), np.zeros(before_m)]))])
    middle = (heading[1:] + heading[:-1]) / 2
    xy = np.vstack([[0.0, 0.0], np.cumsum(np.column_stack([np.cos(middle), np.sin(middle)]), axis=0)])
    return np.arange(len(xy), dtype=float), xy, heading


def test_no_kerb_inside_a_corner_tighter_than_the_road_is_wide():
    """Queen Street in Auckland: the route turns with a radius of 6 m on a road mapped 16 m wide. The kerb folded over itself, one leg's
    footpath lay over the other's channel, and the build failed its check of the ground over the road."""
    def planned(radius_m):
        s, xy, heading = corner(radius_m)
        n = len(s)
        return kerbs.plan(s, xy, heading, np.zeros(n, int), [{"highway": "secondary", "lanes": "4"}], np.full(n, 8.0), np.full(n, 8.0),
                          centroids=np.repeat(xy[::20], 40, axis=0) + 25.0)

    p = planned(6.0)
    assert (p.kerb["R"][10:-10] > 0.99).all()  # the outside of it keeps its kerb
    bare = np.flatnonzero(p.kerb["L"] == 0)
    assert set(range(118, 132)) <= set(bare) and bare[(bare > 10) & (bare < 240)].min() > 105 and bare[(bare > 10) & (bare < 240)].max() < 145
    assert (p.kerb["L"][10:100] > 0.99).all() and (p.half["L"][10:-10] >= 8.0).all()  # and the road stays as wide as it's mapped
    assert (planned(20.0).kerb["L"][10:-10] > 0.99).all()  # one that it fits round keeps its kerb


def test_a_route_that_comes_by_again_is_no_fold():
    s = np.arange(601.0)
    xy = np.column_stack([np.where(s < 300, s, 600 - s), np.where(s < 300, 0.0, 6.0)])
    heading = np.where(s < 300, 0.0, np.pi)
    far = np.abs(s - 300) > 60
    assert not kerbs.folded(s, xy, heading, {side: np.full(601, 10.0) for side in "LR"})["L"][far].any()
