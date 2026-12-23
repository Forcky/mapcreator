"""Old masonry arch bridges (`core.stone_arches`): which bridges are one, where the arches stand, and how they're built."""

import math

import numpy as np
import pytest

from mapcreator.core import bridges, stone_arches, textures
from mapcreator.pipeline import route_stage
from mapcreator.providers import masonry_bridges
from mapcreator.regions import region_for
from test_bridges import FRAME, built, graded, gully, road, triangles

RICHMOND = {"stone": "sandstone", "spans_m": [4.3, 8.1, 8.3, 8.5, 8.3, 4.1], "semicircular": True, "by": "published",
            "name": "Richmond Bridge", "source": "a plan"}
TAGGED = {"stone": "bluestone", "spans_m": None, "semicircular": False, "by": "osm", "source": "OSM"}


@pytest.mark.parametrize("tags, stone", [
    ({"bridge:structure": "arch", "bridge:material": "sandstone"}, "sandstone"),
    ({"bridge:structure": "Arch", "material": "stone"}, "sandstone"),
    ({"bridge:structure": "humpback", "material": "bluestone"}, "bluestone"),
    ({"bridge:structure": "arch", "bridge:material": "brick", "material": "steel"}, "brick"),
    ({"bridge:structure": "arch", "bridge:material": "concrete", "material": "stone"}, None),
    ({"bridge:structure": "arch"}, None),  # most arches are concrete or steel
    ({"bridge:structure": "beam", "material": "stone"}, None),
    ({"material": "stone"}, None),
])
def test_only_an_arch_of_masonry_is_one_by_its_tags(tags, stone):
    found = stone_arches.from_tags({"bridge": "yes", **tags})
    assert (found or {}).get("stone") == stone


def test_the_route_stage_keeps_the_tags_that_say_so():
    assert {"bridge:structure", "bridge:material", "material"} <= set(route_stage.KEEP_TAGS)


def test_every_way_a_bridge_is_mapped_in_must_say_so():
    c, _ = road(gully())
    c["run"][200:] = 1
    arch = {"tags": {"bridge": "yes", "bridge:structure": "arch", "material": "stone"}}
    assert set(stone_arches.styles(c, [arch, arch], bridges.rows(c))) == {165}
    assert not stone_arches.styles(c, [arch, {"tags": {"bridge": "yes"}}], bridges.rows(c))


def test_a_listed_bridge_is_found_by_place_and_by_direction_where_only_one_carriageway_is_old():
    c, _ = road(gully())
    runs = [{"tags": {"bridge": "yes"}}]
    entry = {**RICHMOND, "xy": (200.0, 30.0), "within_m": 40.0, "heading": None}
    assert stone_arches.styles(c, runs, bridges.rows(c), [entry])[165]["name"] == "Richmond Bridge"
    assert not stone_arches.styles(c, runs, bridges.rows(c), [{**entry, "xy": (200.0, 45.0)}])
    assert stone_arches.styles(c, runs, bridges.rows(c), [{**entry, "heading": 0.3}])
    assert not stone_arches.styles(c, runs, bridges.rows(c), [{**entry, "heading": math.pi}])


def test_the_published_list_is_in_the_regions_built_and_found_from_their_routes():
    for b in masonry_bridges.BRIDGES:
        region = region_for(b["lon"], b["lat"])
        assert b["stone"] in stone_arches.STONES and b["source"]
        to_xy = region.to_xy()
        at = np.array(to_xy.transform(b["lon"], b["lat"]))
        (found,) = masonry_bridges.near(to_xy, np.array([at - 200, at + 200]))
        assert found["name"] == b["name"] and np.allclose(found["xy"], at)
        assert not masonry_bridges.near(to_xy, np.array([at + 500, at + 900]))
    credit = masonry_bridges.attribution(["Ross Bridge"]).line()
    assert "Ross Bridge" in credit and "Richmond" not in credit


def test_published_arches_keep_their_size_where_they_fit_and_shrink_together_where_they_don_t():
    s = np.arange(100.0)
    full = stone_arches.arches(RICHMOND, s, np.full(100, 8.0), 20, 75)
    assert [round(a["to_m"] - a["from_m"], 1) for a in full] == RICHMOND["spans_m"]
    assert all(a["rise_m"] == pytest.approx((a["to_m"] - a["from_m"]) / 2, abs=0.01) for a in full)
    assert (full[0]["from_m"] + full[-1]["to_m"]) / 2 == pytest.approx(47.5, abs=0.01)
    small = stone_arches.arches(RICHMOND, s, np.full(100, 8.0), 20, 60)
    ratio = np.array([a["to_m"] - a["from_m"] for a in small]) / RICHMOND["spans_m"]
    assert ratio == pytest.approx(np.full(6, ratio[0]), abs=0.01) and ratio[0] < 0.9
    assert small[0]["from_m"] >= 20 and small[-1]["to_m"] <= 60
    assert len(stone_arches.arches(RICHMOND, s, np.full(100, 8.0), 20, 38)) == 2  # not that bridge's arches any more


def test_unknown_spans_are_equal_arches_of_about_8_m_as_high_as_the_gap_allows():
    s = np.arange(100.0)
    for length, count in ((8, 1), (18, 2), (40, 4)):
        got = stone_arches.arches(TAGGED, s, np.full(100, 9.0), 20, 20 + length)
        spans = [a["to_m"] - a["from_m"] for a in got]
        assert len(got) == count and max(spans) - min(spans) < 0.02 and 6.5 < spans[0] < 9.5
        assert got[0]["rise_m"] == pytest.approx(spans[0] / 2, abs=0.01)  # deep: semicircles
    low = stone_arches.arches(TAGGED, s, np.full(100, 3.0), 20, 60)
    assert 1.0 < low[0]["rise_m"] < 2.0  # shallow: flatter, springing above the ground
    assert stone_arches._crown(8.0) + low[0]["rise_m"] < 3.0


def test_piers_keep_off_what_runs_under_the_bridge():
    s, gap = np.arange(100.0), np.full(100, 8.0)
    plain = stone_arches.arches(TAGGED, s, gap, 20, 60)
    pier = (plain[0]["to_m"], plain[1]["from_m"])
    moved = stone_arches.arches(TAGGED, s, gap, 20, 60, [pier])
    assert not any(a["to_m"] < pier[1] and b["from_m"] > pier[0] for a, b in zip(moved, moved[1:]))
    assert stone_arches.arches(TAGGED, s, gap, 20, 60, [(20.0, 60.0)]) is None
    assert len(stone_arches.arches(RICHMOND, s, gap, 20, 75, [(20.0, 75.0)])) == 6  # a real one stands where it stands


def test_a_bridge_whose_piers_can_t_keep_clear_is_a_beam_deck_after_all():
    c, _ = road(gully())
    (b,) = bridges.plan(c, keep_out=[(150.0, 250.0)], masonry={165: TAGGED})
    assert b["look"] == "open" and "arches" not in b and "masonry" not in b


def test_the_open_span_grows_to_hold_published_arches_within_the_mapped_bridge():
    dem = gully(width=40.0)
    c, _ = road(dem)
    (beam,), (arched,) = bridges.plan(c), bridges.plan(c, masonry={165: RICHMOND})
    a, b = arched["open_rows"]
    assert a < beam["open_rows"][0] and b > beam["open_rows"][1] and 165 <= a and b <= 235
    assert arched["arches"][1]["to_m"] - arched["arches"][1]["from_m"] == pytest.approx(8.1, abs=0.01)
    assert arched["piers_m"] == []


CASES = [dict(), dict(radius=150.0, dem=lambda x, y: np.full(np.shape(x), 12.0)),
         dict(grade=0.05, dem=graded(gully(), 0.05)), dict(angle=0.7)]


@pytest.mark.parametrize("style", [RICHMOND, TAGGED], ids=["published", "tagged"])
@pytest.mark.parametrize("kw", CASES, ids=["straight", "curved", "graded", "turned"])
def test_an_arched_bridge_is_sound_and_a_car_meets_what_it_would_on_any_other(kw, style):
    c, sec, plan, dk, rb, meshes, deck, stats = built(masonry={165: style}, **kw)
    (b,) = plan
    assert b["look"] == "open" and stats["arches"] == len(b["arches"]) and stats["piers"] == 0
    assert not bridges.faults(dk.records(rb), meshes + deck, FRAME)
    stone = f"bridge_{style['stone']}"
    assert {m.material for m in deck if m.renderable} == {"kerb", stone, f"{stone}_dressed", f"{stone}_under"}
    assert {m.material for m in deck if m.renderable} <= {"kerb", *stone_arches.MATERIAL_TABLE}
    for m in deck:
        m.validate()
        p = m.positions.astype(float)[m.triangles]
        cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        n = m.normals[m.triangles].mean(axis=1)
        if m.renderable:
            assert ((cross * n).sum(axis=1) > -1e-6).all(), m.name  # every face turned the way it's lit
    # The kerb strip and the colliders are the generic bridge's, whatever the style.
    plain = built(**kw)[6]
    solid = {m.name: m.positions for m in plain if m.name.startswith("1")}
    assert solid.keys() == {m.name for m in deck if m.name.startswith("1")}
    assert all(np.array_equal(m.positions, solid[m.name]) for m in deck if m.name.startswith("1"))


def test_each_arch_is_open_from_side_to_side_and_each_pier_reaches_the_ground():
    dem = gully(depth=10.0, width=80.0)
    c, sec, (b,), dk, rb, meshes, deck, _ = built(dem=dem, masonry={165: RICHMOND})
    tri = triangles(deck, "BRIDGE_0")
    y = {}
    for k, arch in enumerate(b["arches"]):
        mid = (arch["from_m"] + arch["to_m"]) / 2
        # Straight across the bridge under the arch's middle, a metre below its crown: nothing in the way.
        low = tri[(tri[..., 0].min(axis=1) < mid + 0.1) & (tri[..., 0].max(axis=1) > mid - 0.1)]
        y[k] = low[..., 1].min()
        span = arch["to_m"] - arch["from_m"]
        assert y[k] == pytest.approx(20.0 - stone_arches._crown(span), abs=0.3)
    for p, q in zip(b["arches"], b["arches"][1:]):
        at = (p["to_m"] + q["from_m"]) / 2
        near = tri[(tri[..., 0].min(axis=1) <= at) & (tri[..., 0].max(axis=1) >= at)]
        assert near[..., 1].min() < dem(at, 0.0)


def test_a_shallow_old_bridge_has_stone_parapets_on_the_ground_and_a_failed_one_loses_its_arches():
    c, sec, (b,), dk, rb, meshes, deck, stats = built(dem=gully(depth=1.0), masonry={165: TAGGED})
    assert b["look"] == "parapets" and b["masonry"]["stone"] == "bluestone" and "arches" not in b
    assert {m.material for m in deck if m.renderable} == {"kerb", "bridge_bluestone", "bridge_bluestone_dressed"}
    c, sec, plan, dk, *_ = built(masonry={165: TAGGED})
    dk.close({0: ["ground"]})
    assert "arches" not in plan[0] and plan[0]["look"] == "parapets" and plan[0]["masonry"]


def test_the_parapet_is_as_high_as_its_collider_and_flush_with_it():
    base = np.column_stack([np.arange(10.0), np.zeros(10)])
    for sign in (1.0, -1.0):
        parts = stone_arches.parapet(base, np.zeros(10), sign, 0.35)
        wall = np.concatenate([p.pos for p in parts[stone_arches.FACE]] + [parts[stone_arches.DRESSED][0].pos])
        assert wall[:, 2].max() == pytest.approx(bridges.COLLIDER[1])
        every = np.concatenate([p.pos for ps in parts.values() for p in ps])
        assert (every[:, 1] * sign).min() > -1e-6  # nothing stands on the road's side of it


def test_the_stone_textures_wrap_and_every_material_has_one():
    for texture, _ in stone_arches.MATERIAL_TABLE.values():
        assert texture in textures.LIBRARY
    assert textures.MASONRY_TILE_M == stone_arches.TILE_M
    for stone in stone_arches.STONES:
        image = np.asarray(textures.masonry(stone, 256)).astype(float)
        inside = np.abs(np.diff(image, axis=1)).mean()
        assert np.abs(image[:, 0] - image[:, -1]).mean() < 4 * inside
        assert np.array_equal(image, np.asarray(textures.masonry(stone, 256)))


def test_the_end_posts_are_stone_drums_with_level_joints():
    post = stone_arches._post(np.array([3.0, 4.0]), 0.3, 1.0, 2.55, 12)
    wall = slice(0, 48)
    height, across = post.pos[wall, 2], post.uv[wall, 0]
    # The dressed stone's joints run up its texture: across it goes with height alone, so they lie level.
    assert np.allclose(across, (2.55 - height) / stone_arches.DRESSED_M)
    assert np.allclose(np.linalg.norm(post.nrm, axis=1), 1.0)
    face = np.cross(post.pos[post.tri[:, 1]] - post.pos[post.tri[:, 0]], post.pos[post.tri[:, 2]] - post.pos[post.tri[:, 0]])
    assert (np.sum(face * post.nrm[post.tri[:, 0]], axis=1) > 0).all()  # wound outwards
