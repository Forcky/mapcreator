"""The green signs with the towns ahead and how far each is (`core.distance_signs`, `providers.osm.ahead`)."""

import math

import numpy as np
import pytest

from mapcreator.core import distance_signs, sign_boards
from mapcreator.core.distance_signs import Ahead
from mapcreator.core.posted_signs import Sign
from mapcreator.providers.osm import ahead, index

EPSG = 28355
S = np.arange(0.0, 9001.0, 10.0)
XY = np.column_stack([S, np.zeros_like(S)])


def _way(*named):
    return [Ahead(n, kind, km) for n, kind, km in named]


def test_the_next_place_then_the_towns_as_far_as_the_first_city():
    road = _way(("Near", "town", 0.8), ("Ross", "village", 9.0), ("Tunbridge", "village", 25.0), ("Oatlands", "town", 48.0),
                ("Kempton", "village", 80.0), ("Hobart", "city", 118.0), ("Kingston", "town", 130.0))
    assert [a.name for a in distance_signs.chosen(road)] == ["Ross", "Oatlands", "Hobart"]
    many = _way(*((f"Town {c}", "town", 10.0 * k) for k, c in enumerate("ABCDEFG", 1)))
    assert [a.name for a in distance_signs.chosen(many)] == ["Town A", "Town B", "Town C", "Town G"]
    assert distance_signs.chosen(_way(("Eucla", "town", 400.0))) == []


@pytest.mark.parametrize("ref, number", [("B12", "B12"), ("A1;M1", "A1"), ("55", "55"), (None, None), ("MR 181;C7", "C7"),
                                         ("Tourist Drive 4", None)])
def test_a_roads_number_is_the_first_a_sign_would_have(ref, number):
    assert distance_signs.number_on(ref) == number


@pytest.mark.parametrize("message, text", [
    ("B12 [MALLEE HWY] PARILLA 19 LAMEROO 33 TAILEM BEND 138 ADELAIDE 234",
     "B12|Parilla\t19|Lameroo\t33|Tailem Bend\t138|Adelaide\t234"),
    ("A1 [PT WAKEFIELD RD] VIRGINIA 16 (GAWLER 36) PT AUGUSTA 292", "A1|Virginia\t16|(Gawler\t36)|Pt Augusta\t292"),
    ("REASS IRON KNOB 88", "Iron Knob\t88"), ("MCLAREN VALE 20", "McLaren Vale\t20"),
    ("LANGHORNE CK VICTOR HARBOR B37 ^", None), ("REASSURANCE", None), ("B23 (VICTOR HARBOR) 56 ADELAIDE 106", None),
    ("", None), (None, None)])
def test_a_recorded_signs_words_are_read_only_where_theyre_plain(message, text):
    assert distance_signs.listed(message) == text


def _plan(limits, numbers="B7", road=(("Ross", "town", 9.4), ("Hobart", "city", 118.0)), **kw):
    asked = []

    def source(i, facing, number):
        asked.append((i, facing, number))
        return _way(*road)

    got = distance_signs.plan(source, S, XY, limits, numbers=[numbers] * len(S), **kw)
    return got, asked


def test_one_stands_past_the_towns_last_limit_each_way():
    out_of_town = np.where((S > 3000) & (S < 4000), 60.0, 100.0)
    got, asked = _plan(out_of_town)
    assert [(q.facing, q.side, round(S[q.station], -1)) for q in got] == [(1, "L", 4180.0), (-1, "R", 2820.0)]
    assert got[0].sign.text == "B7|Ross\t9|Hobart\t118" and [a[1:] for a in asked] == [(1, "B7"), (-1, "B7")]
    assert _plan(out_of_town, oneway=np.ones(len(S), bool))[0][0].facing == 1
    assert len(_plan(out_of_town, oneway=np.ones(len(S), bool))[0]) == 1
    assert _plan(out_of_town, numbers=None)[0] == [] and _plan(out_of_town, road=())[0] == []
    assert _plan(np.where(S < 3000, 40.0, 70.0))[0] == []  # still in town


def test_one_stands_past_a_numbered_roads_junction_and_none_soon_after_another():
    fast = np.full(len(S), 100.0)
    got, _ = _plan(fast, crossed={300, 400})
    assert [(q.facing, S[q.station]) for q in got] == [(1, 3400.0), (-1, 3600.0)]


def test_it_moves_on_to_level_ground_or_isnt_there():
    fast = np.full(len(S), 100.0)
    got, _ = _plan(fast, crossed={300}, room=lambda i, side, w: S[i] >= 3500 if side == "L" else False)
    assert [(q.facing, S[q.station]) for q in got] == [(1, 3500.0)]


def test_it_moves_on_or_else_back_to_where_no_board_of_the_tracks_hides_it():
    fast = np.full(len(S), 100.0)

    def at(hidden, **kw):  # past the junction at 3,000 m the rule wants one at 3,400 for one way and at 2,600 for the other
        got, _ = _plan(fast, crossed={300}, seen=lambda i, facing: not hidden(S[i], facing), **kw)
        return [(q.facing, S[q.station]) for q in got]

    assert at(lambda s, facing: facing > 0 and 3380 <= s <= 3440) == [(1, 3450.0), (-1, 2600.0)]
    assert at(lambda s, facing: facing > 0 and s >= 3350) == [(1, 3340.0), (-1, 2600.0)]  # none further on: back
    assert at(lambda s, facing: s >= 3250) == [(-1, 2600.0)]
    assert at(lambda s, facing: s >= 3350, room=lambda i, side, w: S[i] <= 3320) == [(1, 3320.0), (-1, 2600.0)]


def test_the_board_is_as_big_as_its_words_need_and_drawn_white_on_green_with_a_yellow_number():
    short, long = (distance_signs.layout(t)[0] for t in ("B7|Ross\t9", "B7|Campbell Town\t109|Launceston\t170"))
    assert short[0] < long[0] < 4.0 and short[1] == pytest.approx(0.2 * (2 + 0.6 + 1.0)) and long[1] > short[1]
    text = "B7|Campbell Town\t109|Launceston\t170"
    f = sign_boards.face_of(Sign("x", (0.0, 0.0), "G4-1", text=text))
    assert f.size == long
    a = sign_boards.atlas([(f, f.size)])
    u0, v0, u1, v1 = a.cells[f.key]
    w, h = a.image.size
    cell = np.asarray(a.image.crop((round(u0 * w), round(v0 * h), round(u1 * w), round(v1 * h))), int)
    green = np.abs(cell - sign_boards.GREEN).sum(2) < 60
    white = (cell > 200).all(2)
    yellow = (cell[..., 0] > 200) & (cell[..., 1] > 150) & (cell[..., 2] < 90)
    assert green.mean() > 0.5 and white[:, : cell.shape[1] // 2].any() and white[:, -cell.shape[1] // 4:].any()
    rows = np.flatnonzero(yellow.any(1))
    assert len(rows) and rows.max() < cell.shape[0] / 3  # the number's on the top line, to the left
    assert np.flatnonzero(yellow.any(0)).max() < cell.shape[1] / 3
    # Nothing runs over the edge: inside the border it's green all round.
    m = round(0.06 * cell.shape[0] / f.size[1]) + 1
    assert green[m + 1, m + 2:-m - 2].all() and green[m + 2:-m - 2, m + 1].all()


# ----- the road followed -----

def _road(tmp_path, ways, towns):
    """An index of ways (their tags and their points, metres east and north of a town) and of towns."""
    lon0, lat0 = 147.0, -42.0
    k = math.cos(math.radians(lat0))
    ids, nodes = {}, []

    def node(p, tags=""):
        if p not in ids or tags:
            ids.setdefault(p, len(ids) + 1)
            n = ids[p] if not tags else 10_000 + len(nodes)
            nodes.append(f'<node id="{n}" lon="{lon0 + p[0] / 111195 / k:.7f}" lat="{lat0 + p[1] / 111195:.7f}">{tags}</node>')
        return ids[p]

    drawn = []
    for i, (tags, pts) in enumerate(ways, 1):
        refs = "".join(f'<nd ref="{node(p)}"/>' for p in pts)
        said = "".join(f'<tag k="{a}" v="{b}"/>' for a, b in ({"highway": "primary"} | tags).items())
        drawn.append(f'<way id="{i}">{refs}{said}</way>')
    for name, kind, p in towns:
        node(p, f'<tag k="place" v="{kind}"/><tag k="name" v="{name}"/>')
    src = tmp_path / "road.osm"
    src.write_text(f'<?xml version="1.0"?><osm version="0.6">{"".join(nodes)}{"".join(drawn)}</osm>', encoding="utf-8")
    index.build_index(src, tmp_path / "road.sqlite", reader="xml")
    from pyproj import Transformer
    return tmp_path / "road.sqlite", Transformer.from_crs(4326, EPSG, always_xy=True).transform(lon0, lat0)


def test_the_road_is_followed_by_its_number_to_the_towns_on_it(tmp_path):
    b7 = {"ref": "B7"}
    path, start = _road(tmp_path, [
        (b7, [(-9000, 0), (0, 0), (5000, 0)]), ({"junction": "roundabout"}, [(5000, 0), (5030, 30), (5060, 0), (5000, 0)]),
        (b7 | {"ref": "A1;B7"}, [(5060, 0), (5060, 12000)]), ({"ref": "B70"}, [(5060, 0), (30000, 0)]),
        (b7, [(5060, 12000), (5060, 30000), (5060, 50000)])],
        [("Behind", "town", (-6000, 100)), ("Northam", "town", (5500, 12000)), ("Off", "town", (15000, 0)),
         ("Hut", "hamlet", (5060, 20000)), ("Top", "village", (5060, 30200)), ("City", "city", (6000, 50000))])
    got = ahead.along(path, start, (1.0, 0.0), "B7", EPSG)
    assert [(a.name, a.kind) for a in got] == [("Northam", "town"), ("Top", "village"), ("City", "city")]
    assert [a.km for a in got] == pytest.approx([17.1, 35.3, 55.1], abs=0.15)
    assert [(a.name, round(a.km)) for a in ahead.along(path, start, (-1.0, 0.0), "B7", EPSG)] == [("Behind", 6)]
    assert ahead.along(path, start, (1.0, 0.0), "C3", EPSG) == []


def test_a_divided_road_isnt_followed_back_down_its_other_side(tmp_path):
    one = {"ref": "A5", "oneway": "yes"}
    path, start = _road(tmp_path, [
        (one, [(-3000, 0), (0, 0), (4000, 0)]), (one, [(4000, 20), (0, 20), (-3000, 20)]),
        ({"ref": "A5"}, [(4000, 0), (4010, 10), (9000, 10)]), ({"ref": "A5"}, [(4010, 10), (4000, 20)]),
        ({"ref": "A5"}, [(-3000, 0), (-3010, 10), (-9000, 10)]), ({"ref": "A5"}, [(-3010, 10), (-3000, 20)])],
        [("Eastway", "town", (9000, 0)), ("Westway", "town", (-9000, 0))])
    assert [a.name for a in ahead.along(path, start, (1.0, 0.0), "A5", EPSG)] == ["Eastway"]


def test_an_index_without_the_places_says_so(tmp_path, monkeypatch):
    from mapcreator.providers.osm import features
    from mapcreator.providers.osm.roads import INDEX_ERRORS

    monkeypatch.delitem(features.KINDS, "place")
    path, start = _road(tmp_path, [({"ref": "B7"}, [(0, 0), (5000, 0)])], [])
    with pytest.raises(INDEX_ERRORS):
        ahead.along(path, start, (1.0, 0.0), "B7", EPSG)


# ----- in the build -----

def _stage(region, limits, recorded=None, found=(), ground=0.0):
    from types import SimpleNamespace

    from mapcreator.pipeline import mesh_stage

    n = len(S)
    c = {"s": S, "xy": XY, "z": np.zeros(n), "heading": np.zeros(n), "run": np.zeros(n, int)}
    sec = {"half_left": np.full(n, 3.5), "half_right": np.full(n, 3.5)}
    dem = SimpleNamespace(sample=lambda e, n_: np.where(n_ > 0, ground, 0.0))
    return mesh_stage._distance_signs(region, None, c, sec, [{"tags": {"ref": "B7", "oneway": "no"}}], list(found), dem,
                                      limits, limits, recorded)


def test_the_build_puts_them_up_from_the_road_as_drawn():
    from types import SimpleNamespace

    from mapcreator.core import posted_signs
    from mapcreator.core.mesh import LocalFrame
    from mapcreator.core.signals import _Road

    asked = []

    def places_ahead(start, heading, number, settings):
        asked.append((round(start[0], -1), round(heading[0]), number))
        return _way(("Ross", "town", 9.4), ("Hobart", "city", 118.0))

    region = SimpleNamespace(places_ahead=places_ahead, posted_signs_with_names={"SOUTH"})
    limits = np.where((S > 3000) & (S < 4000), 60.0, 100.0)
    got = _stage(region, limits)
    assert [q.facing for q in got] == [1, -1] and [a[1:] for a in asked] == [(1, "B7"), (-1, "B7")]
    # None where the authority lists its own, and none without the index's places.
    theirs = posted_signs.Posted([Sign("a", (0.0, 0.0), "W1-3(L)", source="SOUTH")], None)
    assert _stage(region, limits, theirs) == [] == _stage(SimpleNamespace(), limits)
    # A side road with a number of its own is a junction that has them; one without isn't.
    fast = np.full(len(S), 100.0)
    side = {"at_m": 5000.0, "tags": {"ref": "C3"}}
    assert [S[q.station] for q in _stage(region, fast, found=[side])] == [5400.0, 4600.0]
    assert _stage(region, fast, found=[side | {"tags": {"ref": "B7"}}]) == [] == _stage(region, fast, found=[side | {"tags": {}}])
    # Nor is there one where a bank stands beside the road.
    assert [q.side for q in _stage(region, limits, ground=2.5)] == ["R"]
    # It's a wide board on two posts, off the road.
    zero, half = np.zeros(len(S)), np.full(len(S), 3.5)
    built = sign_boards.build(sign_boards.named(got[:1]), _Road(S, XY, zero, zero, half, half, zero, zero, None),
                              LocalFrame(0.0, 0.0, 0.0))
    face = np.concatenate([m.positions for m in built.meshes if m.material == sign_boards.RETRO_MATERIAL])
    assert (built.stats["boards"], built.stats["posts"]) == (1, 2)
    assert np.ptp(face[:, 2]) == pytest.approx(got[0].sign.board[0], abs=0.05) and np.abs(face[:, 2]).min() > 3.5
    assert face[:, 1].min() > 1.4


def test_the_track_says_whats_estimated():
    from types import SimpleNamespace

    from mapcreator.pipeline import track_stage

    class Root:
        def __truediv__(self, _):
            return self

        def exists(self):
            return True

    for count, said in ((0, []), (2, [distance_signs.ATTRIBUTION_NOTE])):
        work = SimpleNamespace(root=Root(), read_json=lambda stage, name, count=count: {"made_up_distances": count})
        assert track_stage._sign_notes(work) == said
