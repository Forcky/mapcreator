"""Footbridges over a race track (`core.race.footbridges`)."""

import numpy as np
import pytest
import shapely

from mapcreator.core import race, validate
from mapcreator.core.race import footbridges
from mapcreator.core.scene import LocalFrame

HALF = 5.0


def context(ground=lambda e, n: 0.0 * e, tarmac=None, barriers=()):
    """A straight track east along n = 0, 10 m wide."""
    s = np.arange(201.0)
    z = np.zeros(201)
    road = shapely.box(0, -HALF, 200, HALF)
    return race.Context(s, np.column_stack([s, z]), z, z, z, z + HALF, z + HALF, z, z, LocalFrame(0, 0, 0), ground,
                        0.0, road if tarmac is None else road.union(tarmac),
                        records={"barriers": [{"line": b} for b in barriers]})


def crossing(deck, at_m, **more):
    return {"id": 0, "way_id": 7, "kind": "path", "relation": "over", "at_m": 100.0, "name": None, "tags": {},
            "route": {}, "structure": {"deck": deck, "deck_at_m": at_m, "approaches": [[], []]}, **more}


def venue(*crossings, **facts):
    return race.Venue(1, None, facts={"paths_over": list(crossings), **facts})


STRAIGHT = [[100.0, -12.0], [100.0, 12.0]]
# As Symmons Plains' is mapped: the stairs are the bridge way's first and last legs.
THREE_LEGS = [[110.0, -12.0], [100.0, -12.0], [100.0, 14.0], [91.0, 17.0]]


def heights(built, part):
    return np.concatenate([m.positions[:, 1] for m in built.meshes if part in m.name])


def test_a_bridge_way_is_split_at_its_bends():
    deck, before, after = footbridges.legs(np.array(THREE_LEGS), 22.0)
    assert deck.tolist() == THREE_LEGS[1:3]
    assert before.tolist() == [THREE_LEGS[1], THREE_LEGS[0]] and after.tolist() == THREE_LEGS[2:]
    deck, before, after = footbridges.legs(np.array(STRAIGHT), 12.0)
    assert deck.tolist() == STRAIGHT and before is None and after is None


def test_the_deck_is_level_and_clears_the_highest_tarmac():
    pit = shapely.box(0, 6, 200, 9)  # a pit lane beside the track, 0.8 m above it
    ctx = context(lambda e, n: np.where(n > 5.5, 0.8, 0.0), pit)
    rec, = footbridges.plan(venue(crossing(STRAIGHT, 12.0)), ctx)
    assert rec["drawn"] and rec["estimated"] and rec["clearance_from"] == "estimated"
    assert rec["top"] == pytest.approx(0.8 + footbridges.CLEARANCE_M + footbridges.MARGIN_M + footbridges.DEPTH_M)
    built = footbridges.build([rec], ctx)
    assert heights(built, "_DECK").min() >= 0.8 + validate.OVERHEAD_CLEARANCE_M - 1e-3
    deck, = [m for m in built.meshes if "_DECK" in m.name]
    assert (np.abs(deck.positions[:, 2]) < HALF).sum() >= 8  # the validator measures a deck at its vertices
    assert heights(built, "_BOARD").min() >= 0.8 + validate.OVERHEAD_CLEARANCE_M - 1e-3
    for m in built.meshes:
        m.validate()


@pytest.mark.parametrize("facts, tags, clearance, source", [
    ([{"way": 7, "clearance_m": 5.5}], "5.0", 5.5, "facts"),
    ([], "5.0", 5.0, "maxheight"),
    ([], "4.2", 4.2, "maxheight"),
    ([{"way": 8, "clearance_m": 5.5}], None, 4.6, "estimated"),
])
def test_a_known_height_wins(facts, tags, clearance, source):
    cr = crossing(STRAIGHT, 12.0, route={"maxheight": tags} if tags else {})
    rec, = footbridges.plan(venue(cr, footbridges=facts), context())
    assert (rec["clearance_m"], rec["clearance_from"]) == (clearance, source)
    assert rec.get("maxheight_m") == (4.2 if clearance == 4.2 else None)


def test_mapped_legs_are_the_stairs():
    rec, = footbridges.plan(venue(crossing(THREE_LEGS, 22.0)), context())
    assert rec["deck_m"] == 26.0
    first, last = rec["stairs"]
    assert first["direction"] == last["direction"] == "osm"
    assert first["to"][0] > first["from"][0] and first["to"][1] == pytest.approx(-12.0)
    assert last["to"][0] < last["from"][0] and last["to"][1] > last["from"][1]
    # 5 m up in steps the code allows: about 10 m of stairs.
    rise = first["climb_m"] / first["risers"]
    assert 0.115 <= rise <= 0.19
    assert np.hypot(*np.subtract(first["to"], first["from"])) == pytest.approx(29 * 0.28 + 1.2)


def test_stairs_meet_the_ground_at_their_foot():
    def ground(e, n):
        return 0.1 * np.maximum(np.abs(n) - HALF, 0.0) * np.sign(n)  # rising to the north, falling to the south

    ctx = context(ground)
    rec, = footbridges.plan(venue(crossing(STRAIGHT, 12.0)), ctx)
    for st in rec["stairs"]:
        assert rec["top"] - st["climb_m"] == pytest.approx(ground(*map(np.array, st["to"])), abs=0.05)
    assert rec["stairs"][0]["risers"] > rec["stairs"][1]["risers"]


def test_facts_turn_the_stairs():
    facts = [{"way": 7, "colour": "dark", "board": False, "source": "a photo", "licence": "CC BY 3.0 AU",
              "stairs": [{"end": "end", "xy": [[100.0, 12.0], [90.0, 12.0]]}]}]
    ctx = context()
    rec, = footbridges.plan(venue(crossing(STRAIGHT, 12.0), footbridges=facts), ctx)
    assert [s["direction"] for s in rec["stairs"]] == ["rule", "facts"]
    assert rec["stairs"][1]["to"][0] < 95.0
    assert rec["source"] == "a photo" and "board" not in rec
    built = footbridges.build([rec], ctx)
    assert set(built.materials) == set(built.textures) == {"footbridge_steel_dark"}


def test_ends_stand_behind_the_barriers():
    rec, = footbridges.plan(venue(crossing(STRAIGHT, 12.0)), context(barriers=[[[0, 12.5], [200, 12.5]]]))
    assert rec["extended_m"][0] == 0.0
    landing = rec["deck"][1][1] - rec["width_m"] / 2
    assert landing == pytest.approx(12.5 + footbridges.BARRIER_CLEAR_M, abs=footbridges.EXTEND_STEP_M)
    # Too far on to reach: the end stays where it's mapped, and its stairs turn before the barrier.
    ctx = context(barriers=[[[0, 19.0], [200, 19.0]]])
    rec, = footbridges.plan(venue(crossing(STRAIGHT, 12.0)), ctx)
    assert rec["drawn"] and rec["extended_m"] == [0.0, 0.0]
    st = rec["stairs"][1]
    assert not shapely.LineString([st["from"], st["to"]]).buffer(0.9).intersects(shapely.LineString([[0, 19], [200, 19]]))


def test_nothing_solid_stands_on_the_tarmac():
    ctx = context(barriers=[[[0, 9.0], [200, 9.0]], [[0, -9.0], [200, -9.0]]])
    rec, = footbridges.plan(venue(crossing([[100.0, -6.0], [100.0, 6.0]], 6.0)), ctx)
    built = footbridges.build([rec], ctx)
    walls = [m for m in built.meshes if not m.renderable]
    assert {m.name.split("_FB")[0] for m in walls} == {"1WALL_PIER", "1WALL_ABUT"}
    for m in walls:
        assert (np.abs(m.positions[:, 2]) >= 9.0 + footbridges.BARRIER_CLEAR_M - 1e-3).all()
    assert built.zones.distance(ctx.tarmac) >= footbridges.TARMAC_CLEAR_M


def test_a_long_deck_has_posts_off_the_tarmac():
    rec, = footbridges.plan(venue(crossing([[100.0, -30.0], [100.0, 30.0]], 30.0)), context())
    assert rec["piers"]
    for x in rec["piers"]:
        assert abs(-30.0 + x) > HALF + footbridges.TARMAC_CLEAR_M


def test_faces_turn_outwards():
    ctx = context()
    built = footbridges.build(footbridges.plan(venue(crossing(THREE_LEGS, 22.0)), ctx), ctx)
    for m in (m for m in built.meshes if m.renderable):
        p, t = m.positions.astype(float), m.triangles
        face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        big = np.linalg.norm(face, axis=1) > 1e-6
        assert (np.einsum("ij,ij->i", face, m.normals[t[:, 0]].astype(float))[big] > 0).all(), m.name


def test_a_deck_that_curls_round_has_a_length_to_every_panel():
    # A promenade's end, a loop 9 m across: its inner side is much shorter than its middle.
    a = np.linspace(0.0, 1.8 * np.pi, 20)
    loop = np.column_stack([104.5 - 4.5 * np.cos(a), 40.0 + 4.5 * np.sin(a)])
    line = np.vstack([[100.0, -12.0], loop])
    for side in (1.0, -1.0):
        for piece in footbridges._frame(line, 5.0, 1.8, side):
            assert np.linalg.norm(piece.nrm, axis=1) == pytest.approx(1.0)


def test_what_isnt_a_footbridge_over_the_track_is_passed_over():
    under = crossing(STRAIGHT, 12.0, relation="under")
    rail = crossing(STRAIGHT, 12.0, kind="railway")
    flat = crossing(None, 0.0)
    assert footbridges.plan(venue(under, rail, flat), context()) == []
    assert footbridges.plan(race.Venue(1, None), context()) == []
    assert len(footbridges.plan(venue(crossing(STRAIGHT, 12.0), crossing(STRAIGHT, 12.0)), context())) == 1


def test_no_room_is_said():
    rec, = footbridges.plan(venue(crossing(STRAIGHT, 12.0)), context(tarmac=shapely.box(0, 0, 200, 40)))
    assert not rec["drawn"] and "no room" in rec["reason"]
    assert footbridges.build([rec], context()).meshes == []


def test_the_board_hangs_over_the_track_and_faces_both_ways():
    ctx = context(tarmac=shapely.box(0, 6, 200, 20))  # a pit apron wider than the track
    rec, = footbridges.plan(venue(crossing([[100.0, -12.0], [100.0, 24.0]], 12.0)), ctx)
    assert rec["board"] == [12.0, 6.0]
    board, = [m for m in footbridges.build([rec], ctx).meshes if "_BOARD" in m.name]
    assert np.abs(board.positions[:, 2]).max() == pytest.approx(3.0)
    assert sorted(set(board.normals[:, 0].round(3).tolist())) == [-1.0, 1.0]


def test_baskervilles_stairs_are_known():
    from pyproj import Transformer

    from mapcreator.providers import venues

    known, = venues.load(139014945, Transformer.from_crs(4326, 28355, always_xy=True))["footbridges"]
    assert known["way"] == 1030896559 and known["colour"] in footbridges.COLOURS and known["source"]
    assert [s["end"] for s in known["stairs"]] == ["start", "end"]
    assert all(np.shape(s["xy"]) == (2, 2) for s in known["stairs"])


def test_flights_are_even():
    assert footbridges._flights(18) == [18]
    assert footbridges._flights(19) == [10, 9]
    assert footbridges._flights(37) == [13, 12, 12]


def test_known_stairs_stay_beside_a_pit_lane():
    ctx = context(tarmac=shapely.box(0, 6, 200, 10.3))  # stairs that turn beside it come within a metre of it
    leg = [[100.0, 12.8], [90.0, 12.2]]
    way = crossing([[100.0, -12.0], [100.0, 12.8]], 12.0)
    known = [{"way": 7, "stairs": [{"end": "end", "xy": leg}]}]
    rec, = footbridges.plan(venue(way, footbridges=known), ctx)
    assert rec["stairs"][1]["direction"] == "facts" and rec["stairs"][1]["to"][0] < 95.0
    way["structure"]["approaches"] = [[], leg]  # a path only suggests where they are
    rec, = footbridges.plan(venue(way), ctx)
    assert rec["stairs"][1]["direction"] == "rule"


@pytest.mark.parametrize("storeys", [1, 2])
def test_an_end_mapped_in_a_pit_building_goes_in_upstairs(storeys):
    ctx = context()
    ctx.records["pit_buildings"] = [{"item": "garages", "from_storey": 0, "storeys": storeys,
                                     "xy": [[80, 8], [120, 8], [120, 20], [80, 20], [80, 8]]}]
    rec, = footbridges.plan(venue(crossing(STRAIGHT, 12.0)), ctx)
    assert rec["drawn"] and rec["stairs"][0]["risers"]
    built = footbridges.build([rec], ctx)
    solid = np.concatenate([m.positions for m in built.meshes if m.name.startswith("1WALL")])
    if storeys == 2:
        assert rec["stairs"][1] is None and rec["deck"][1] == [100.0, 12.0]
        assert (-solid[:, 2]).max() < 0.0  # nothing stands at that end
    else:  # no floor up there for it to lead to
        assert rec["stairs"][1]["risers"]
