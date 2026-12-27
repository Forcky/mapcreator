"""The signs with a town's name (`core.town_names`): where the made-up ones stand, what they say, how they're built, and
where their names come from."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import regions
from mapcreator.core import posted_signs, sign_boards, town_names
from mapcreator.core.posted_signs import Sign
from mapcreator.core.scene import LocalFrame
from mapcreator.core.signals import _Road
from mapcreator.core.town_names import Place
from mapcreator.pipeline import mesh_stage, track_stage
from mapcreator.providers.osm import features, index
from mapcreator.providers.osm import places as osm_places

N = 2001
S = np.arange(N, dtype=float)
XY = np.column_stack([S, np.zeros(N)])  # heading east
H = np.zeros(N)
TOWN = Place("Oldfield", (1500.0, 80.0))


def limits(*steps, first=100.0):
    """The limit at each station: `first`, then each step's from its station on."""
    out = np.full(N, first)
    for at, value in steps:
        out[at:] = value
    return out


def plan(places, lim, back=None, **kw):
    return [(p.station, p.side, p.facing, p.sign.text) for p in town_names.plan(places, S, XY, H, lim, back, **kw)]


# -- the names -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, name", [
    ("Mount Barker", "MOUNT BARKER"), (" O'Halloran  Hill ", "O'HALLORAN HILL"), ("ST. KILDA", "ST. KILDA"),
    ("RIVER TORRENS", "RIVER TORRENS"), ("", None), (None, None), ("Town Name", None), ("SIGN MISSING", None),
    ("Unknown", None), ("60", None), ("DISTRICT COUNCIL OF BARKER", None), ("Ox", None), ("A" * 40, None)])
def test_a_name_is_read_only_where_the_record_gives_one(text, name):
    assert town_names.name_on(text) == name


def test_a_longer_name_has_a_wider_board_up_to_the_widest():
    (short, h), (long, _) = (town_names.board(n, "large") for n in ("KOPI", "MOUNT PLEASANT"))
    assert h == town_names.BOARD_M["large"] and short < long <= town_names.MOST_M
    assert town_names.board("MOUNT PLEASANT", "small")[0] < long
    assert town_names.board("A" * 28, "large")[0] == town_names.MOST_M


# -- where they stand --------------------------------------------------------------------------------------------------

def test_a_name_stands_just_before_the_town_s_speed_sign_once_each_way():
    # 100, 80, 60 through the town, and 100 again past it.
    lim = limits((800, 80.0), (1000, 60.0), (1900, 100.0))
    assert plan([TOWN], lim) == [(798, "L", 1, "OLDFIELD"), (1901, "R", -1, "OLDFIELD")]
    boards = [p.sign.board[1] for p in town_names.plan([TOWN], S, XY, H, lim)]
    assert boards == [town_names.BOARD_M["large"]] * 2
    # On a road that was no faster than 80, the smaller board.
    assert [p.sign.board[1] for p in town_names.plan([TOWN], S, XY, H, limits((1000, 60.0), first=80.0))] == [
        town_names.BOARD_M["small"]]


def test_none_where_no_town_is_ahead_or_the_limit_stays_high():
    lim = limits((1000, 60.0))
    assert plan([], lim) == plan([Place("Oldfield", (500.0, 0.0))], lim) == []  # none, or behind
    assert plan([Place("Oldfield", (1050.0, 0.0))], lim) == plan([Place("Oldfield", (3100.0, 0.0))], lim) == []
    assert plan([Place("Oldfield", (1200.0, 900.0))], lim) == []  # off to the side
    assert plan([TOWN], limits((1000, 90.0), first=110.0)) == plan([TOWN], limits()) == []
    assert plan([Place("Town Name", TOWN.xy)], lim) == []


def test_the_nearest_town_ahead_is_the_one_named():
    far = Place("Farther", (1900.0, 0.0))
    assert plan([far, TOWN], limits((1000, 60.0))) == [(998, "L", 1, "OLDFIELD")]


def test_none_for_the_traffic_that_isn_t_there_nor_at_the_track_s_ends():
    lim = limits((1900, 100.0), first=60.0)
    assert plan([TOWN], lim) == [(1901, "R", -1, "OLDFIELD")]
    assert plan([TOWN], lim, oneway=np.ones(N, bool)) == []
    assert plan([TOWN], limits(), lim) == [(1901, "R", -1, "OLDFIELD")]  # the other way's own limits
    assert plan([Place("Oldfield", (500.0, 0.0))], limits((3, 60.0))) == []


def test_a_name_stands_further_out_where_a_board_of_the_tracks_would_hide_it():
    lim = limits((1000, 60.0))
    assert plan([TOWN], lim, seen=lambda i, facing: True) == [(998, "L", 1, "OLDFIELD")]
    assert plan([TOWN], lim, seen=lambda i, facing: not 960 <= i <= 1020) == [(959, "L", 1, "OLDFIELD")]
    assert plan([TOWN], lim, seen=lambda i, facing: i < 850) == []
    assert plan([TOWN], limits((75, 60.0)), seen=lambda i, facing: i < 70) == []  # nor at the track's end


# -- as built ------------------------------------------------------------------------------------------------------------

def road():
    e = np.full(N, 3.5)
    return _Road(S, XY, np.zeros(N), H, e, e, np.zeros(N), np.zeros(N), None)


def built(placed, **kw):
    return sign_boards.build(sign_boards.named(placed), road(), LocalFrame(0.0, 0.0, 0.0), **kw)


def test_a_wide_board_has_two_posts_and_a_narrow_one_has_one():
    long_ = town_names.plan([Place("Mount Pleasant", TOWN.xy)], S, XY, H, limits((1000, 60.0)))
    short = town_names.plan([Place("Kopi", TOWN.xy)], S, XY, H, limits((1000, 60.0), first=80.0))
    wide, narrow = built(long_), built(short)
    assert (wide.stats["boards"], wide.stats["posts"]) == (1, 2)
    assert (narrow.stats["boards"], narrow.stats["posts"]) == (1, 1)
    # The board stands off the road, on the left of the traffic coming in.
    face = [m for m in wide.meshes if m.material == sign_boards.RETRO_MATERIAL]
    z = np.concatenate([m.positions[:, 2] for m in face])
    assert z.max() - z.min() == pytest.approx(long_[0].sign.board[0], abs=0.05)
    assert min(abs(z)) > 3.5


def test_a_name_moves_out_of_a_wide_mouth_that_would_leave_out_other_signs():
    placed = town_names.plan([TOWN], S, XY, H, limits((1000, 60.0)))
    mouth = (S >= 982) & (S <= 1018)  # as Macclesfield's: 17 m and more each way, where other signs move 15 m at most
    got = built(placed, blocked={"L": mouth, "R": mouth})
    assert got.stats["left_out"] == 0 and got.records[0]["e"] == pytest.approx(981.0, abs=0.1)
    mouth = (S >= 960) & (S <= 1035)
    assert built(placed, blocked={"L": mouth, "R": mouth}).records[0]["left_out"] == "no_clear_place"


def test_a_name_beside_a_speed_sign_stands_over_it():
    placed = town_names.plan([TOWN], S, XY, H, limits((1000, 60.0)))

    def lowest(**kw):
        return min(m.positions[:, 1].min() for m in built(placed, **kw).meshes if m.material == sign_boards.RETRO_MATERIAL)

    assert lowest(speed=[(1000, "L")]) >= sign_boards.OVER_SPEED_M - 0.1 > lowest()  # on a verge that falls away
    assert lowest(speed=[(1000, "R")]) == lowest() == lowest(speed=[(1200, "L")])


def test_a_name_is_drawn_black_on_white_in_its_texture():
    q, = town_names.plan([TOWN], S, XY, H, limits((1000, 60.0)))
    face = sign_boards.face_of(q.sign)
    assert face.key == "large_OLDFIELD"
    tex = sign_boards.atlas([(face, q.sign.board)])
    img = np.asarray(tex.image.convert("L"), float)
    u0, v0, u1, v1 = tex.cells[face.key]
    cell = img[round(v0 * img.shape[0]):round(v1 * img.shape[0]), round(u0 * img.shape[1]):round(u1 * img.shape[1])]
    assert 0.08 < (cell < 100).mean() < 0.5 < (cell > 180).mean()
    assert sign_boards.face_of(Sign("1", (0, 0), "G6-1", text="Town Name")) is None
    assert sign_boards.face_of(Sign("1", (0, 0), "G6-2", text="TODD RIVER")).key == "large_TODD RIVER"


# -- where the names come from -----------------------------------------------------------------------------------------

OSM_XML = """<?xml version='1.0' encoding='UTF-8'?><osm version="0.6">
<node id="1" lat="-35.10" lon="138.80" version="1"><tag k="place" v="town"/><tag k="name" v="Oldfield"/></node>
<node id="2" lat="-35.11" lon="138.80" version="1"><tag k="place" v="suburb"/><tag k="name" v="Newfield"/></node>
<node id="3" lat="-35.12" lon="138.80" version="1"><tag k="place" v="hamlet"/></node>
<node id="4" lat="-35.13" lon="138.80" version="1"><tag k="place" v="village"/><tag k="name" v="Kopi"/></node>
<node id="5" lat="-34.10" lon="138.80" version="1"><tag k="place" v="village"/><tag k="name" v="Elsewhere"/></node>
</osm>"""


def test_towns_villages_and_hamlets_with_a_name_come_from_the_index(tmp_path):
    (tmp_path / "x.osm").write_text(OSM_XML, encoding="utf-8")
    assert index.build_index(tmp_path / "x.osm", tmp_path / "x.sqlite", reader="xml")["place"] == 4
    region = regions.australia(54)
    e, n = region.to_xy().transform(138.80, -35.12)
    box = (e - 5000, n - 5000, e + 5000, n + 5000)
    settings = SimpleNamespace(osm_index=str(tmp_path / "x.sqlite"))
    assert sorted(p.name for p in region.places(box, settings)) == ["Kopi", "Oldfield"]
    assert region.places(box, SimpleNamespace(osm_index="")) == []


def test_the_parts_of_a_city_have_no_name_sign_of_their_own(tmp_path):
    """A city of 471,000 reaches 10 km from its middle, and one whose people aren't given 2.5 km."""
    def node(i, km, kind, name, more=""):
        return (f'<node id="{i}" lat="{-35 - km / 111.195:.6f}" lon="149.0" version="1"><tag k="place" v="{kind}"/>'
                f'<tag k="name" v="{name}"/>{more}</node>')

    nodes = [node(1, 0, "city", "Bigton", '<tag k="population" v="471000"/>'), node(2, 3, "town", "South Bigton"),
             node(3, 9, "town", "Woden"), node(4, 9, "village", "Hall"), node(5, 11, "town", "Queanbeyan"),
             node(6, 40, "city", "Littleton"), node(7, 42, "town", "Kingston"), node(8, 43, "town", "East Littleton")]
    (tmp_path / "x.osm").write_text(f'<?xml version="1.0"?><osm version="0.6">{"".join(nodes)}</osm>', encoding="utf-8")
    index.build_index(tmp_path / "x.osm", tmp_path / "x.sqlite", reader="xml")
    got = osm_places.query(tmp_path / "x.sqlite", (600_000, 6_000_000, 800_000, 6_200_000), 28355)
    assert sorted(p.name for p in got) == ["East Littleton", "Hall", "Queanbeyan"]
    # A distance sign does name the towns a city has grown around, but not a part of it called after it.
    far = osm_places.everywhere(tmp_path / "x.sqlite", ("city", "town"))
    assert [p.name for p in far] == ["Bigton", "Woden", "Queanbeyan", "Littleton", "Kingston", "East Littleton"]


def test_an_index_from_before_leaves_the_track_without_them(tmp_path, monkeypatch):
    kinds = {k: v for k, v in features.KINDS.items() if k != osm_places.KIND}
    (tmp_path / "x.osm").write_text(OSM_XML, encoding="utf-8")
    with monkeypatch.context() as m:
        m.setattr(features, "KINDS", kinds)
        index.build_index(tmp_path / "x.osm", tmp_path / "x.sqlite", reader="xml")
    assert regions.australia(54).places((0, 0, 1e6, 1e7), SimpleNamespace(osm_index=str(tmp_path / "x.sqlite"))) == []


def test_none_are_made_up_on_a_road_whose_authority_lists_its_own():
    region = SimpleNamespace(places=lambda box, settings: [TOWN], posted_signs_with_names={"SOUTH"})
    c = {"s": S, "xy": XY, "heading": H, "run": np.zeros(N, int)}
    runs = [{"tags": {"oneway": "no"}}]
    lim = limits((1000, 60.0))

    def names(*sources):
        listed = [Sign(k, (900.0, 0.0), "W1-3(L)", source=k) for k in sources]
        return mesh_stage._town_names(region, None, c, runs, lim, lim, posted_signs.Posted(listed, None))

    assert len(names()) == len(names("WEST")) == 1
    assert names("SOUTH") == names("WEST", "SOUTH") == []
    assert regions.australia(54).posted_signs_with_names == {"SOUTH_AUSTRALIA"}
    assert len(mesh_stage._town_names(region, None, c, runs, lim, lim, None)) == 1
    assert mesh_stage._town_names(SimpleNamespace(), None, c, runs, lim, lim, None) == []


def test_the_track_says_where_the_made_up_ones_stand_is_estimated(tmp_path):
    folder = tmp_path / mesh_stage.STAGE
    folder.mkdir()
    work = SimpleNamespace(root=tmp_path, read_json=lambda stage, name: json.loads((tmp_path / stage / name).read_text()))
    assert track_stage._sign_notes(work) == []
    for count, said in ((0, []), (2, [town_names.ATTRIBUTION_NOTE])):
        (folder / mesh_stage.SIGN_BOARDS).write_text(json.dumps({"made_up_names": count}))
        assert track_stage._sign_notes(work) == said


def test_the_made_up_ones_are_credited_to_openstreetmap_in_the_combined_list(tmp_path):
    region = regions.australia(54)
    e, n = region.to_xy().transform(138.8, -35.1)
    real = [{"id": "a", "station": 1, "side": "L", "facing": 1, "faces": ["give_way"]},
            {"id": "OLDFIELD forward", "station": 9, "side": "L", "facing": 1, "faces": ["large_OLDFIELD"], "e": e, "n": n},
            {"id": "OLDFIELD backward", "station": 9, "side": "R", "facing": -1, "faces": ["large_OLDFIELD"],
             "left_out": "no_clear_place"}]
    source = next(iter(region.posted_signs_attributions))
    recorded = posted_signs.Posted([Sign("a", (e, n), "R1-2", source=source)], None)
    got = mesh_stage._combined_boards(region, [], real, recorded)
    assert [i.properties["kind"] for i in got] == ["R1-2", "made up"]
    assert isinstance(got[1].geometry, shapely.Point) and "OpenStreetMap" in got[1].credits[0].holder
