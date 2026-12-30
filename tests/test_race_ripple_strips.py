"""Ripple strips along a race track's corners (`core.race.ripple_strips`)."""

import itertools

import numpy as np
import pytest
import shapely

from mapcreator.core import race
from mapcreator.core.race import layouts
from mapcreator.core.race import ripple_strips as rs
from mapcreator.core.scene import LocalFrame

HALF = 5.0
VERGE_FALL = 0.06


def oval(straight=300.0, radius=50.0, bank=0.03, patches=()):
    """An anticlockwise oval 10 m wide on a 2% hill, falling to its left, with a 6% verge beyond its edges."""
    lap = 2 * (straight + np.pi * radius)
    s = np.linspace(0.0, lap, round(lap) + 1)
    at = (s + straight / 2) % (straight + np.pi * radius)
    k = np.where(at >= straight, 1 / radius, 0.0)
    fine = np.arange(0.0, lap + 0.005, 0.01)
    kf = np.where((fine + straight / 2) % (straight + np.pi * radius) >= straight, 1 / radius, 0.0)
    hf = np.concatenate([[0.0], np.cumsum(kf[:-1] * 0.01)])
    x = np.concatenate([[0.0], np.cumsum(np.cos(hf[:-1]) * 0.01)])
    y = np.concatenate([[0.0], np.cumsum(np.sin(hf[:-1]) * 0.01)])
    xy = np.column_stack([np.interp(s, fine, x), np.interp(s, fine, y)])
    xy[-1] = xy[0]
    z = 100 + 0.02 * xy[:, 0]
    width = np.full(len(s), HALF)
    line = shapely.LineString(xy)
    ring = shapely.Polygon(xy)

    def ground(e, n):
        p = shapely.points(e, n)
        on = shapely.get_coordinates(shapely.line_interpolate_point(line, shapely.line_locate_point(line, p)))
        off = shapely.distance(line, p) * np.where(shapely.contains(ring, p), 1, -1)
        edge = np.clip(off, -HALF, HALF)
        return 100 + 0.02 * on[..., 0] - bank * edge - VERGE_FALL * np.abs(off - edge)

    return race.Context(s, xy, z, np.interp(s, fine, hf), k, width, width, np.full(len(s), bank),
                        np.full(len(s), -bank), LocalFrame(0, 0, 100), ground, 0.0, line.buffer(HALF),
                        corners=race.corners(s, k), patches=list(patches))


def venue(**facts):
    return race.Venue(1, "Test", facts=facts)


def fact(ctx, a, b, side, **more):
    off = 5.5 if side == "L" else -5.5
    return {"xy": [ctx.beside(d, off) for d in np.linspace(a, b, 6)], "place": "inside", "estimated": False, **more}


def test_the_rule_puts_one_inside_and_one_on_the_way_out():
    ctx = oval()
    records = rs.plan(venue(), ctx)
    assert [(r["place"], r["side"]) for r in records].count(("inside", "L")) == 2
    assert [(r["place"], r["side"]) for r in records].count(("outside", "R")) == 2
    assert all(r["estimated"] for r in records)
    c = ctx.corners[0]
    out = min((r for r in records if r["place"] == "outside"), key=lambda r: r["from_m"])
    assert out["from_m"] == pytest.approx(c.apex_m + rs.OUTSIDE_AFTER_M)
    # A 180 degree corner has a long one, within the corner.
    inside = min((r for r in records if r["place"] == "inside"), key=lambda r: r["from_m"])
    assert inside["to_m"] - inside["from_m"] == pytest.approx(rs.LONG_SHARE * (c.to_m - c.from_m))
    assert c.from_m <= inside["from_m"] and inside["to_m"] <= c.to_m


def test_a_corner_known_to_have_none_gets_none():
    ctx = oval()
    first, second = ctx.corners
    for bare, other in ((first, second), (second, first)):
        records = rs.plan(venue(no_ripple_strips=[{"xy": ctx.beside(bare.apex_m + 5, 4)}]), ctx)
        assert sorted(r["place"] for r in records) == ["inside", "outside"]
        assert all(abs((r["from_m"] + r["to_m"]) / 2 - other.apex_m) < 80 for r in records)


def test_an_oval_has_none_by_rule():
    ctx = oval()
    assert rs.plan(venue(), ctx) and rs.plan(venue(steep_banks={"most_deg": 31}), ctx)  # a road course over its banks
    assert rs.plan(venue(oval={"value": True}), ctx) == []


def test_a_way_out_stops_short_of_the_next_strip_on_its_side():
    ctx = oval()
    ctx.corners = [race.Corner(1, 100, 120, 140, "R", 40, 60), race.Corner(2, 150, 180, 200, "L", 40, 60),
                   race.Corner(3, 205, 215, 225, "R", 40, 60)]
    records = rs.plan(venue(), ctx)
    first = next(r for r in records if r["place"] == "outside" and r["from_m"] == 135)
    assert first["to_m"] == 180 - rs.INSIDE_M / 2 - rs.BETWEEN_M
    for side in "LR":
        mine = sorted((r["from_m"], r["to_m"]) for r in records if r["side"] == side)
        assert all(b[0] >= a[1] for a, b in itertools.pairwise(mine))


def test_facts_replace_the_rule_whichever_way_they_were_traced():
    ctx = oval()
    one = fact(ctx, 160, 200, "L", colours=["blue", "white"], block_m=0.95)
    back = {**one, "xy": one["xy"][::-1]}
    for f in (one, back):
        (r,) = rs.plan(venue(ripple_strips=[f]), ctx)
        assert r["side"] == "L" and not r["estimated"] and r["colours"] == ["blue", "white"]
        assert (r["from_m"], r["to_m"]) == (pytest.approx(160, abs=0.5), pytest.approx(200, abs=0.5))


def test_a_strip_over_the_join_is_whole():
    ctx = oval()
    records = rs.plan(venue(ripple_strips=[fact(ctx, ctx.length - 20, ctx.length + 20, "R")]), ctx)
    assert records[0]["to_m"] - records[0]["from_m"] == pytest.approx(40, abs=0.5)
    mesh = rs.build(records, ctx).meshes[0]
    assert np.linalg.norm(np.diff(mesh.positions[1::5], axis=0), axis=1).max() < 1.1


def test_no_strip_across_a_pit_lane_mouth():
    ctx = oval()
    x, y = ctx.beside(30, -8)
    mouth = shapely.box(x - 5, y - 5, x + 5, y + 5)
    ctx.patches = [race.Patch("pit", mouth, lambda e, n: 0 * e, "PITLANE", "road")]
    records = rs.plan(venue(ripple_strips=[fact(ctx, 5, 70, "R", place="outside")]), ctx)
    assert len(records) == 2 and records[0]["to_m"] < 25 and records[1]["from_m"] > 35


def test_a_link_leaving_the_other_side_cuts_nothing_here():
    ctx = oval()
    x, y = ctx.beside(30, 3)  # most of it over the road and to the left, 0.4 m of it past the right edge
    ctx.patches = [race.Patch("link", shapely.box(x - 5, y - 8.4, x + 5, y + 8), lambda e, n: 0 * e, "LINK", "road")]
    assert len(rs.plan(venue(ripple_strips=[fact(ctx, 5, 70, "R", place="outside")]), ctx)) == 1
    assert len(rs.plan(venue(ripple_strips=[fact(ctx, 5, 70, "L", place="outside")]), ctx)) == 2


def test_the_rule_keeps_off_a_mapped_barrier_and_a_traced_strip_does_not():
    ctx = oval()
    near = [ctx.beside(d, -6.3) for d in range(300, 331)]
    place = race.Venue(1, "Test", barriers=[{"id": 1, "tags": {"barrier": "wall"}, "xy": near}])
    out = [r for r in rs.plan(place, ctx) if r["side"] == "R" and r["from_m"] < 330]
    assert out and all(r["to_m"] < 300 for r in out)
    traced = [fact(ctx, 290, 330, "R", place="outside")]
    (r,) = rs.plan(race.Venue(1, "Test", barriers=place.barriers, facts={"ripple_strips": traced}), ctx)
    assert r["to_m"] == pytest.approx(330, abs=0.5)


def test_a_strip_shows_above_raised_run_off():
    ctx = oval()
    verge = ctx.ground
    line = shapely.LineString(ctx.xy)
    ctx.ground = lambda e, n: verge(e, n) + 0.12 * np.clip(shapely.distance(line, shapely.points(e, n)) - HALF, 0, None)
    (r,) = rs.plan(venue(ripple_strips=[fact(ctx, 160, 200, "R", place="outside")]), ctx)
    rows = rs.build([r], ctx).meshes[0].positions.reshape(-1, 5, 3).astype(float)
    e, n, h = ctx.frame.from_ac(rows[:, 3])
    assert (h - ctx.ground(e, n)).max() == pytest.approx(r["rise_m"], abs=2e-3) and (h > ctx.ground(e, n) - 1e-3).all()


def test_a_strip_shows_above_a_verge_that_climbs_at_once_and_narrows_short_of_a_bank():
    ctx = oval()
    verge = ctx.ground
    line = shapely.LineString(ctx.xy)

    def past(e, n):
        return np.clip(shapely.distance(line, shapely.points(e, n)) - HALF, 0, None)

    (r,) = rs.plan(venue(ripple_strips=[fact(ctx, 160, 200, "R", place="outside")]), ctx)
    ctx.ground = lambda e, n: verge(e, n) + 0.03 * np.minimum(past(e, n) / 0.3, 1)
    rows = rs.build([r], ctx).meshes[0].positions.reshape(-1, 5, 3).astype(float)
    e, n, h = ctx.frame.from_ac(rows[8:-8, 1:4].reshape(-1, 3))
    assert (h > ctx.ground(e, n) - 1e-3).all() and past(e, n).max() == pytest.approx(r["width_m"], abs=0.03)
    ctx.ground = lambda e, n: verge(e, n) + np.maximum(past(e, n) - 0.6, 0)  # a bank at 45 degrees, 0.6 m out
    rows = rs.build([r], ctx).meshes[0].positions.reshape(-1, 5, 3).astype(float)
    e, n, h = ctx.frame.from_ac(rows[8:-8, 3])
    assert rs.BANK_MIN_M < past(e, n).max() < r["width_m"] - 0.1
    assert (rows[8:-8, 3, 1] - rows[8:-8, 1, 1]).max() < rs.BANK_RISE * past(e, n).max() + 2 * r["rise_m"]


def test_a_strip_has_a_row_every_half_metre_however_long_the_road_s_steps():
    ctx = oval()
    (r,) = rs.plan(venue(ripple_strips=[fact(ctx, 20, 60, "R")]), ctx)
    d = np.array([0.0, 2.0, 2.3])
    at, h = rs._finer(d, np.array([10.0, 14.0, 15.0]))
    assert at.tolist() == [0, 0.5, 1, 1.5, 2, 2.3] and h.tolist() == [10, 11, 12, 13, 14, 15]
    assert len(rs.build([r], ctx).meshes[0].positions) >= 5 * 80


def test_nothing_on_a_strip_is_a_step():
    ctx = oval()
    built = rs.build(rs.plan(venue(), ctx), ctx)
    assert [m.name for m in built.meshes] == ["1KERB_001", "1KERB_002", "1KERB_003", "1KERB_004"]
    for r, m in zip(built.records, built.meshes, strict=True):
        m.validate()
        rows = m.positions.reshape(-1, 5, 3).astype(float)
        e, n, h = ctx.frame.from_ac(rows)
        g = ctx.ground(e.ravel(), n.ravel()).reshape(e.shape)
        assert np.abs(h[:, 1] - g[:, 1]).max() < 0.005  # level with the road at its edge
        assert (h[:, 0] < g[:, 0]).all() and (h[:, 4] < g[:, 4]).all()  # both rims are under what's beside them
        assert (h[:, 2:4] > g[:, 2:4]).all()  # its top is clear of the verge
        assert (h[:, 3] - h[:, 1]).max() == pytest.approx(r["rise_m"], abs=1e-3)
        for a, b, steepest in ((1, 2, 0.051), (2, 3, 0.051), (3, 4, 0.22)):
            run = np.hypot(*(rows[:, b, [0, 2]] - rows[:, a, [0, 2]]).T)
            assert (np.abs(rows[:, b, 1] - rows[:, a, 1]) / run).max() < steepest
        # Along it, the back rises from the ends no faster than 1 in 40 over the hill's own 2%.
        step = np.diff(rows[:, 3], axis=0)
        assert (np.abs(step[:, 1]) / np.hypot(step[:, 0], step[:, 2])).max() < 0.02 + 0.025 + 0.003
        assert (m.normals[:, 1] > 0.9).all()


def test_its_blocks_are_whole_and_painted():
    ctx = oval()
    built = rs.build(rs.plan(venue(ripple_strips=[fact(ctx, 160, 200, "L", colours=["blue", "white"])]), ctx), ctx)
    assert built.meshes[0].uvs[:, 0].max() * 2 == pytest.approx(40 / rs.SHAPES["inside"]["block_m"], abs=1)
    assert set(built.materials) == set(built.textures) == {"ripple_blue_white"}
    px = np.asarray(built.textures["ripple_blue_white"], dtype=float)
    px = px[:180]  # the painted top
    assert px[:, :120, 2].mean() - px[:, :120, 0].mean() > 60 and abs(px[:, 136:, 2].mean() - px[:, 136:, 0].mean()) < 20
    assert built.zones.area == pytest.approx(40 * 1.6, rel=0.25)


def test_a_track_with_no_corners_has_none():
    ctx = oval()
    ctx.corners = []
    built = rs.build(rs.plan(venue(), ctx), ctx)
    assert not built.meshes and built.zones is None


def test_baskervilles_strips_are_all_there():
    from pyproj import Transformer

    from mapcreator.providers import venues

    facts = venues.load(139014945, Transformer.from_crs(4326, 28355, always_xy=True))
    strips = facts["ripple_strips"]
    assert [s["place"] for s in strips].count("inside") == 7 and len(strips) == 13
    for s in strips:
        assert s["licence"] == "CC BY 3.0 AU" and set(s["colours"]) <= set(rs.COLOURS)
        assert 9 < shapely.LineString(s["xy"]).length < 95
    assert venues.attributions({"ripple_strips": strips})


def test_a_strip_stops_at_a_bridge_whose_kerb_and_wall_stand_where_it_would():
    ctx = oval()
    whole = rs.plan(venue(), ctx)
    r = next(r for r in whole if r["place"] == "inside")
    mid = (r["from_m"] + r["to_m"]) / 2
    # A bridge from the middle of the strip on, its kerb a metre wide along the road's edge.
    ctx.bridge_kerbs = shapely.LineString([ctx.beside(d, HALF + 0.5) for d in np.arange(mid, mid + 60.0, 2.0)]).buffer(0.5)
    left = [q for q in rs.plan(venue(), ctx) if q["side"] == r["side"] and q["from_m"] < mid + 60.0
            and q["to_m"] > r["from_m"]]
    assert [q["from_m"] for q in left] == [r["from_m"]] and mid - 3.0 < left[0]["to_m"] < mid
    assert len(rs.plan(venue(), ctx)) == len(whole)


def test_a_link_road_s_corners_have_strips_of_their_own_clear_of_the_loop():
    from tests import test_race_layouts as t

    ctx = t.context()
    v = t.venue(t.way(7, t.BUMP))
    ctx.patches, ctx.road = layouts.patches(v, ctx), ctx.tarmac
    found = rs.plan(v, ctx)
    mine = [r for r in found if r.get("layout")]
    assert {r["layout"] for r in mine} == {"layout_2"} and all(r["estimated"] for r in mine)
    assert ("inside", "R") in [(r["place"], r["side"]) for r in mine]  # the top of the bump turns right
    assert [r for r in found if not r.get("layout")] == rs.plan(t.venue(), ctx)[:len(found) - len(mine)]
    built = rs.build(found, ctx)
    link = layouts._outline(layouts.walks(v, ctx)[1], ctx)
    for mesh, r in zip(built.meshes, found, strict=True):
        if not r.get("layout"):
            continue
        d, e, n, h, *_ = np.array(r["edge"]).T
        assert np.all(shapely.distance(link.boundary, shapely.points(e, n)) < 0.1)  # along the link's edge
        assert np.all(np.abs(h - ctx.ground(e, n)) < 0.01)
        east, north, _ = ctx.frame.from_ac(mesh.positions)
        assert not shapely.intersects_xy(ctx.road.buffer(-0.1), east, north).any()
    # Traced strips are all there are, and an oval has none.
    assert not [r for r in rs.plan(t.venue(t.way(7, t.BUMP), ripple_strips=[fact(ctx, 10, 30, "L")]), ctx)
                if r.get("layout")]
    assert rs.plan(t.venue(t.way(7, t.BUMP), banking={}), ctx) == []


def test_two_links_along_one_road_have_its_strips_once():
    from tests import test_race_layouts as t

    ctx = t.context()
    longer = np.vstack([t.BUMP[:-2], [[t.E0 + 500, t.N0 + 20], [t.E0 + 530, t.N0]]])
    v = t.venue(t.way(7, t.BUMP), t.way(8, longer))
    ctx.patches = layouts.patches(v, ctx)
    mine = [r for r in rs.plan(v, ctx) if r.get("layout")]
    lines = [shapely.LineString(np.array(r["edge"])[:, 1:3]) for r in mine]
    assert len(lines) >= 2
    for a, b in itertools.combinations(lines, 2):
        assert a.distance(b) > 0.2


def test_a_corner_known_to_have_none_doesn_t_strip_another_layout_of_its_own():
    from tests import test_race_layouts as t

    ctx = t.context()
    v = t.venue(t.way(7, t.BUMP), no_ripple_strips=[{"xy": (t.E0 + 20, t.N0 + 280)}])
    ctx.patches = layouts.patches(v, ctx)
    assert [r["place"] for r in rs.plan(v, ctx) if r.get("layout")].count("inside") >= 1


def test_beside_a_verge_that_climbs_a_strip_takes_longer_to_rise():
    along = np.arange(0.0, 30.0, 0.5)
    flat = rs._taper(along, np.full(60, 0.05), 2.0)
    assert flat[4] == 1.0 and flat[2] == pytest.approx(0.5)
    climbs = rs._taper(along, np.full(60, 0.18), 2.0)
    assert (np.diff(climbs) * 0.18 <= rs.CLIMB * 0.5 + 1e-9).all() and climbs[-1] == 1.0
    assert rs._taper(along[:9], np.full(9, 0.18), 2.0)[4] == 1.0  # a short one is full by its middle


def test_a_row_on_the_seam_between_two_pieces_of_ground_goes_by_those_beside_it():
    """Cadwell Park's and the Nordschleife's had a notch of 5 to 10 cm, one row long, where the ground answered nothing."""
    ctx = oval()
    (r,) = rs.plan(venue(ripple_strips=[fact(ctx, 160, 200, "R")]), ctx)
    verge, line = ctx.ground, shapely.LineString(ctx.xy)
    climbs = lambda e, n: verge(e, n) + 0.1 * np.clip(shapely.distance(line, shapely.points(e, n)) - HALF, 0, None)
    ctx.ground = climbs
    whole = rs.build([r], ctx).meshes[0].positions

    def seam(e, n):
        h = np.array(climbs(e, n), dtype=float)
        if h.size > 20:
            h[20] = np.nan
        return h

    ctx.ground = seam
    assert rs.build([r], ctx).meshes[0].positions == pytest.approx(whole, abs=0.003)
