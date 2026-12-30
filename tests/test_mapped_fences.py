"""Mapped fences, walls and hedges (`core.mapped_fences`): what each is, where it stands and how it's drawn; and OSM's from
the index."""

import io
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from PIL import Image
from pyproj import Transformer

from mapcreator import config
from mapcreator.core import fences, textures
from mapcreator.core import mapped_fences as mf
from mapcreator.core.scene import LocalFrame, Scene
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.osm import barriers, index
from mapcreator.regions import australia

E0, N0 = 500_000.0, 5_800_000.0
FRAME = LocalFrame(E0, N0, 0.0)
S = np.arange(0.0, 401.0)
ROAD = np.column_stack([E0 + S, np.full(len(S), N0)])
C = {"s": S, "xy": ROAD, "heading": np.zeros(len(S))}
SEC = {"half_left": np.full(len(S), 3.0), "half_right": np.full(len(S), 3.0)}
VERGE = {"L": np.full(len(S), 2.0), "R": np.full(len(S), 2.0)}


def line(*xy):
    return shapely.LineString([(E0 + x, N0 + y) for x, y in xy])


def fence(*xy, look="", height=None):
    return mf.Mapped(line(*xy), look, height)


def house(x, y, w=14.0, d=12.0):
    return shapely.box(E0 + x, N0 + y, E0 + x + w, N0 + y + d)


STREET = [house(x, 26.0) for x in range(0, 400, 20)] + [house(x, 48.0) for x in range(0, 400, 20)]


def settled(*found, houses=STREET, state="vic"):
    return mf.settled(list(found), ROAD, houses, state)


def placed(*found, **kw):
    return mf.placed(list(found), C, SEC, VERGE, **kw)


def flat(h=20.0):
    return lambda e, n: np.full(np.shape(e), h)


# -- what each is --------------------------------------------------------------------------------------------------------

def test_a_yard_s_fence_is_timber_or_steel_in_the_state_s_own_share_and_as_high_as_most():
    found = [fence((x, 22 + x % 3), (x, 42)) for x in np.arange(0.0, 390.0, 1.7)]
    for state, share in (("nt", 0.84), ("tas", 0.3)):
        got = settled(*found, state=state)
        assert {f.look for f in got} == {mf.SHEET, mf.TIMBER} and {f.height_m for f in got} == {1.8}
        assert np.mean([f.look == mf.SHEET for f in got]) == pytest.approx(share, abs=0.1)
    assert [f.look for f in settled(*found)] == [f.look for f in settled(*found)]


def test_away_from_homes_it_s_chain_link_in_town_and_wire_in_the_country():
    oval = fence((100, 10), (160, 10))
    assert [f.look for f in settled(oval, houses=[h for h in STREET if h.centroid.x - E0 > 200])] == [mf.MESH]
    assert [f.look for f in settled(oval, houses=[])] == [mf.WIRE]


@pytest.mark.parametrize("behind, front", [(2.0, False), (6.0, True), (11.0, True), (14.0, False)])
def test_a_fence_along_the_road_with_a_house_a_few_metres_behind_is_a_low_front_fence(behind, front):
    got = settled(fence((100, 26 - behind), (160, 26 - behind)))
    assert all((f.height_m <= mf.FRONT_HEIGHT_M) is front for f in got)
    if front:
        assert all(f.look in (mf.BARS, mf.PICKET, mf.BRICK) for f in got)


def test_only_the_front_of_a_yard_s_line_is_low():
    got = settled(fence((100, 48), (100, 20), (160, 20), (160, 48)))
    low = [f for f in got if f.height_m <= mf.FRONT_HEIGHT_M]
    assert len(got) == 3 and len(low) == 1 and low[0].line.length == pytest.approx(60, abs=5)
    assert sum(f.line.length for f in got) == pytest.approx(28 + 60 + 28)


def test_what_the_map_says_stands():
    got = settled(fence((100, 32), (160, 32), look=mf.NOISE), fence((200, 32), (260, 32), height=2.4),
                  fence((0, 32), (30, 32), look=mf.HEDGE, height=9.0), fence((0, 900), (30, 900)))
    assert [(f.look, f.height_m) for f in got][0] == (mf.NOISE, 4.0) and got[1].height_m == 2.4 and len(got) == 2


@pytest.mark.parametrize("look, y, want", [
    (mf.TIMBER, 8, mf.RAILS), (mf.TIMBER, 22, mf.TIMBER), (mf.METAL, 22, mf.SHEET), (mf.METAL, 8, mf.BARS)])
def test_wood_and_metal_go_by_what_s_beside_them(look, y, want):
    assert settled(fence((100, y), (160, y), look=look))[0].look == want


# -- where they stand ------------------------------------------------------------------------------------------------------

def test_one_on_the_verge_is_moved_out_to_its_edge_and_one_further_in_is_left_out():
    got, stats = placed(fence((100, 4.0), (200, 4.0), look=mf.MESH, height=2.0))
    assert np.allclose(got[0].xy[:, 1] - N0, 3 + 2 + mf.OUT_M) and stats["moved_m"] == pytest.approx(100, abs=3)
    got, stats = placed(fence((100, -2.0), (200, -2.0), look=mf.MESH, height=2.0))
    assert not got and stats["on_the_road_m"] == pytest.approx(100, abs=3)


@pytest.mark.parametrize("look", [mf.DRYSTONE, mf.HEDGE, mf.TIMBER])
@pytest.mark.parametrize("y", [3.5, 5.0, 5.3])
def test_a_wall_goes_round_behind_the_signs_at_the_verge_s_edge(look, y):
    wall = mf.Mapped(line((100, y), (300, y)), look, 1.2)
    board = shapely.LineString([(E0 + 200, N0 + 5.0 - 0.225), (E0 + 200, N0 + 5.0 + 0.225)])  # 2 m past the edge
    (plain,), _ = placed(wall)
    (behind,), _ = placed(wall, signs=np.array([[E0 + 200, N0 + 5.0, 0.225], [E0 + 150, N0 - 5.0, 0.225]]))
    half = mf.THICK_M.get(look, 0.0) / 2
    assert board.distance(shapely.LineString(plain.xy)) < half + 0.05
    assert half + 0.03 < board.distance(shapely.LineString(behind.xy)) < half + 0.15
    # Only there: elsewhere it stands where it did, and the sign over the road moves nothing.
    before, after = (shapely.LineString(f.xy) for f in (plain, behind))
    for x in (110, 150, 190, 210, 290):
        across = line((x, 0), (x, 12))
        assert before.intersection(across).distance(after.intersection(across)) < 0.03
    assert after.length < before.length + 0.3  # round it in a gentle bow


def test_a_wall_well_behind_a_sign_stays_and_one_across_the_road_s_side_too():
    signs = np.array([[E0 + 200, N0 + 5.0, 0.3]])
    for wall in (mf.Mapped(line((100, 6.0), (300, 6.0)), mf.DRYSTONE, 1.2), mf.Mapped(line((203, 5.5), (203, 30)), mf.DRYSTONE, 1.2)):
        (a,), _ = placed(wall)
        (b,), _ = placed(wall, signs=signs)
        assert np.allclose(a.xy, b.xy)


def test_one_across_the_road_stops_at_the_verge_on_both_sides():
    got, _ = placed(fence((150, -40), (150, 40), look=mf.SHEET, height=1.8))
    assert len(got) == 2
    for f in got:
        assert 3 + 2 <= np.abs(f.xy[:, 1] - N0).min() <= 3 + 2 + 2.1


def test_the_ground_kept_clear_is_the_same_asked_piece_by_piece():
    """A city's thousands of houses are asked one by one where a fence meets them, not joined for every fence."""
    keep = [shapely.box(E0 + x, N0 + y, E0 + x + 12, N0 + y + 8) for x, y in ((120, 6), (133, 4), (160, 30), (170, 9.5))]
    runs = [((100, 10), (200, 10)), ((100, 14.2), (200, 14.2)), ((126, 6), (126, 40)), ((100, 25), (200, 36))]
    got, _ = placed(*(fence(*r, look=mf.SHEET, height=1.8) for r in runs), keep_out=shapely.unary_union(keep))
    clear = shapely.unary_union(keep).buffer(mf.THICK_M.get(mf.SHEET, 0.0) / 2 + mf.CLEAR_M)
    alone = [f for r in runs for f in placed(fence(*r, look=mf.SHEET, height=1.8))[0]]
    want = [p for f in alone for p in shapely.get_parts(shapely.LineString(f.xy).difference(clear)) if p.length >= mf.SHORTEST_M]
    assert len(got) == len(want) > len(runs)
    assert all(shapely.LineString(f.xy).hausdorff_distance(w) < 1e-3 for f, w in zip(got, want))


def test_ground_whose_grown_outline_crosses_itself_is_put_right(monkeypatch):
    """Growing a big town's ground in one piece can give an outline that crosses itself, and cutting with it stopped the
    whole build (GEOS: "side location conflict"). Here the yard in the middle of a block comes back drawn twice."""
    block = shapely.Polygon(shapely.box(E0 + 120, N0 + 8, E0 + 180, N0 + 30).exterior.coords,
                            [shapely.box(E0 + 135, N0 + 12, E0 + 165, N0 + 26).exterior.coords])
    runs = [fence((100, 20), (200, 20), look=mf.SHEET, height=1.8), fence((100, 34), (200, 34), look=mf.SHEET, height=1.8)]
    want, _ = placed(*runs, keep_out=block)
    assert [round(shapely.LineString(f.xy).length) for f in want] == [20, 30, 20, 100]
    grow, crossed = shapely.buffer, []

    def broken(g, by, *a, **k):
        out = grow(g, by, *a, **k)
        if by and isinstance(out, np.ndarray) and len(out) == 1:
            (yard,) = out[0].interiors
            x0, y0, x1, y1 = yard.bounds
            out[0] = shapely.Polygon(out[0].exterior.coords, [yard.coords, shapely.box(x0, y0, x1, y0 + 2).exterior.coords])
            crossed.append(not shapely.is_valid(out[0]))
        return out
    monkeypatch.setattr(shapely, "buffer", broken)
    got, _ = placed(*runs, keep_out=block)
    assert crossed == [True] and len(got) == len(want)
    assert all(shapely.LineString(f.xy).hausdorff_distance(shapely.LineString(w.xy)) < 1e-3 for f, w in zip(got, want))


def test_none_in_a_driveway_beside_a_bridge_or_far_away():
    drive = shapely.box(E0 + 140, N0, E0 + 144, N0 + 50)
    got, _ = placed(fence((100, 10), (200, 10), look=mf.SHEET, height=1.8), keep_out=drive)
    assert sorted(round(shapely.LineString(f.xy).length) for f in got) == [40, 56]
    near, far = fence((100, 6), (200, 6), look=mf.SHEET, height=1.8), fence((100, 30), (200, 30), look=mf.SHEET, height=1.8)
    bridge = (S > 90) & (S < 210)
    assert len(placed(near, far, blocked=bridge)[0]) == 1
    assert not placed(fence((100, 80), (200, 80), look=mf.SHEET, height=1.8))[0]


def test_a_post_and_wire_one_is_left_to_the_paddock_fences_builder():
    got, _ = placed(fence((100, 12), (200, 12), look=mf.WIRE, height=1.2))
    runs = mf.wires(got, C)
    assert not mf.build(got, FRAME, flat()).meshes
    built = fences.build(fences.Plan(runs, {}), FRAME, flat(), flat(np.nan))
    assert built.meshes and built.records[0]["side"] == "" and np.allclose(runs[0].s, runs[0].xy[:, 0] - E0, atol=0.6)


# -- drawing them --------------------------------------------------------------------------------------------------------

LOOKS = [look for look in mf.HEIGHT_M if look != mf.WIRE]


@pytest.mark.parametrize("look", LOOKS)
def test_each_look_is_drawn_from_its_own_band_of_the_texture_and_faces_outwards(look):
    got, _ = placed(fence((100, 12), (112, 12), (112, 20), look=look, height=mf.HEIGHT_M[look]))
    built = mf.build(got, FRAME, flat())
    seen = [m for m in built.meshes if m.renderable]
    assert len(seen) == 1 and seen[0].material == (
        mf.DRY_LOOKS[look] if look in mf.DRY_LOOKS else mf.SHUT if look in mf.THICK_M else mf.OPEN)
    m = seen[0]
    m.validate()
    assert m.positions[:, 1].max() == pytest.approx(20 + mf.HEIGHT_M[look], abs=1e-3)
    assert m.positions[:, 1].min() == pytest.approx(20 - mf.SINK_M, abs=1e-3)
    bands = mf._bands(m.material)
    tones = [bands[(look, k)] for k in range(mf.TONES[look])]
    assert any(a - 1e-6 <= m.uvs[:, 1].min() and m.uvs[:, 1].max() <= b + 1e-6 for a, b in tones)
    p = m.positions[m.triangles]
    turned = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert ((turned * m.normals[m.triangles[:, 0]]).sum(axis=1) > 0).all()


def test_a_fence_follows_the_ground_and_stops_where_there_is_none():
    def hill(e, n):
        x = np.asarray(e) - E0
        return np.where(x < 150, 20 + 3 * np.sin(x / 12), np.nan)

    got, _ = placed(fence((100, 12), (200, 12), look=mf.TIMBER, height=1.8))
    built = mf.build(got, FRAME, hill)
    top = built.meshes[0].positions
    e, _, h = FRAME.from_ac(top[top[:, 1] > hill(top[:, 0] + E0, 0) + 1])
    assert e.max() - E0 <= 150 and np.abs(h - hill(e, 0) - 1.8).max() < 0.1
    assert built.stats["built_m"] == pytest.approx(50, abs=2)


@pytest.mark.parametrize("look", [mf.HEDGE, mf.DRYSTONE, mf.TIMBER])
def test_one_on_a_bank_shows_no_daylight_under_its_lower_side(look):
    def bank(e, n):
        return 20 + 0.6 * (np.asarray(n) - N0)

    got, _ = placed(fence((100, 12), (160, 12), look=look, height=1.5))
    built = mf.build(got, FRAME, bank)
    for m in built.meshes:
        e, n, h = FRAME.from_ac(m.positions)
        over = h - bank(e, n)
        feet = over < 0.7
        assert feet.any() and over[feet].max() < -0.1
        assert over[~feet].max() == pytest.approx(1.5 + 0.6 * mf.THICK_M[look] / 2, abs=0.03)  # its top is level


def test_a_car_stops_at_one_near_the_road_but_not_at_rails_or_one_far_off():
    def solid(y, look):
        built = mf.build(placed(fence((100, y), (160, y), look=look, height=mf.HEIGHT_M[look]))[0], FRAME, flat())
        return [m.name for m in built.meshes if not m.renderable]

    assert solid(12, mf.SHEET) == ["1WALL_FENCE_000"] and not solid(12, mf.RAILS) and not solid(45, mf.SHEET)


def test_the_scene_keeps_them_with_their_materials_and_textures(tmp_path):
    got, _ = placed(*(fence((20 + 20 * k, 12), (35 + 20 * k, 12), look=look, height=mf.HEIGHT_M[look])
                      for k, look in enumerate(LOOKS)))
    built = mf.build(got, FRAME, flat())
    assert set(built.materials) == set(built.textures) == {mf.SHUT, mf.OPEN, mf.DRY, mf.DRY_BUFF}
    for name, image in built.textures.items():
        assert image.size == (mf.WIDE_PX, mf.TALL_PX[name]) and image.mode == ("RGBA" if name == mf.OPEN else "RGB")
        image.save(tmp_path / f"{name}.png")
    Scene(FRAME, built.meshes, built.materials, textures={n: str(tmp_path / f"{n}.png") for n in built.textures}
          ).save(tmp_path)
    back = Scene.load(tmp_path)
    assert [m.name for m in back.meshes] == [m.name for m in built.meshes]
    assert {n: m.kind for n, m in back.materials.items()} == {
        mf.SHUT: "opaque", mf.OPEN: "alpha_test", mf.DRY: "opaque", mf.DRY_BUFF: "opaque"}


def test_the_textures_repeat_along_a_fence_and_have_room_for_every_band():
    img = np.asarray(mf.texture(mf.SHUT), float)
    assert np.abs(img[:, 0] - img[:, -1]).mean() < 6 * np.abs(np.diff(img, axis=1)).mean() + 2
    for material, bands in mf.BANDS.items():
        assert sum(tones * px for _, tones, px in bands) <= mf.TALL_PX[material]


# -- OSM's ---------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("tags, want", [
    ({"barrier": "fence"}, ("", None)), ({"barrier": "hedge", "height": "2 m"}, (mf.HEDGE, 2.0)),
    ({"barrier": "fence", "fence_type": "chain_link"}, (mf.MESH, None)),
    ({"barrier": "fence", "fence_type": "Noise barrier"}, (mf.NOISE, None)),
    ({"barrier": "fence", "leisure": "pitch"}, (mf.MESH, None)), ({"barrier": "fence", "amenity": "school"}, (mf.BARS, None)),
    ({"barrier": "wall"}, (mf.WALL, None)), ({"barrier": "wall", "wall": "noise_barrier", "height": "4"}, (mf.NOISE, 4.0)),
    ({"barrier": "wall", "material": "brick", "height": "low"}, (mf.BRICK, None)),
    ({"barrier": "wall", "wall": "jersey_barrier"}, None), ({"barrier": "fence", "layer": "1"}, None),
    ({"barrier": "fence", "disused": "yes"}, None), ({"barrier": "fence", "bridge": "no"}, ("", None))])
def test_the_map_s_words_for_a_fence(tags, want):
    got = barriers.fence(line((0, 0), (10, 0)), tags)
    assert (got and (got.look, got.height_m)) == want


def _extract(path):
    to_lonlat = Transformer.from_crs(28355, LONLAT_CRS, always_xy=True)
    nodes, body = [], []
    for points, tags in (([(0, 0), (300, 0)], {"highway": "residential"}),
                         ([(10, 10), (60, 10), (60, 40), (10, 10)], {"barrier": "fence", "leisure": "pitch"}),
                         ([(100, 10), (160, 10)], {"barrier": "wall"}), ([(200, 10), (260, 10)], {"barrier": "kerb"})):
        refs = []
        for x, y in points:
            lon, lat = to_lonlat.transform(E0 + x, N0 + y)
            nodes.append(f'<node id="{len(nodes) + 1}" lon="{lon:.7f}" lat="{lat:.7f}"/>')
            refs.append(f'<nd ref="{len(nodes)}"/>')
        body.append(f'<way id="{len(body) + 1}">' + "".join(refs)
                    + "".join(f'<tag k="{k}" v="{v}"/>' for k, v in tags.items()) + "</way>")
    path.write_text('<osm version="0.6">' + "".join(nodes + body) + "</osm>", encoding="utf-8")
    return path


def test_the_region_s_fences_come_from_the_index_and_from_no_public_server(tmp_path):
    out, bbox = tmp_path / "i.sqlite", (E0 - 200, N0 - 200, E0 + 500, N0 + 200)
    index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    settings = replace(config.load(), cache_dir=tmp_path, osm_index=str(out))
    found = australia(55).fences(bbox, settings)
    assert sorted((f.look, round(f.line.length)) for f in found) == [(mf.MESH, 138), (mf.WALL, 60)]
    assert australia(55).fences(bbox, replace(settings, osm_index="")) == []
    assert australia(55).fences(bbox, replace(settings, osm_index=str(tmp_path / "none.sqlite"))) == []


def test_a_country_of_dry_stone_walls_has_them_out_of_town(tmp_path):
    out, bbox = tmp_path / "i.sqlite", (E0 - 200, N0 - 200, E0 + 500, N0 + 200)
    index.build_index(_extract(tmp_path / "x.osm"), out, reader="xml")
    settings = replace(config.load(), cache_dir=tmp_path, osm_index=str(out))
    found = barriers.fences(settings, bbox, 28355, drystone=mf.DRYSTONE)
    assert sorted(f.look for f in found) == [mf.FIELD_WALL, mf.MESH]
    found = barriers.fences(settings, bbox, 28355, drystone=mf.DRYSTONE_BUFF, stone_towns=True)
    assert sorted(f.look for f in found) == [mf.DRYSTONE_BUFF, mf.MESH]
    wall = fence((20, 12), (60, 12), look=mf.FIELD_WALL)
    (field,), (yard,) = settled(wall, houses=[]), settled(wall)
    assert (field.look, field.height_m) == (mf.DRYSTONE, mf.HEIGHT_M[mf.DRYSTONE])
    assert yard.look in (mf.BRICK, mf.DRYSTONE)
    got, _ = placed(field)
    built = [m for m in mf.build(got, FRAME, flat()).meshes if not m.name.startswith("1WALL")]
    assert {(m.material, m.cast_shadows, m.lod_out_m) for m in built} == {(mf.DRY, True, mf.LOD_M)}
    assert np.ptp(np.concatenate([m.positions for m in built])[:, 1]) == pytest.approx(mf.HEIGHT_M[mf.DRYSTONE], abs=0.35)


def test_a_source_that_fails_costs_the_fences_not_the_track():
    class Region:
        buildings = None

        @staticmethod
        def fences(bbox, settings):
            raise OSError("down")

    for region in (Region, object()):
        built, wires = mesh_stage._mapped_fences(region, None, C, SEC, None, FRAME, "vic", [], zones=[],
                                                 blocked=np.zeros(len(S), bool))
        assert not built.meshes and not built.lines and not wires


def test_bars_and_pickets_keep_their_share_of_the_fence_at_every_size_of_the_texture():
    """A cut-out is drawn where it's at least half solid, so bars averaged into the gaps between them were gone from 40 m."""
    material = mf.Built(meshes=[SimpleNamespace(material=mf.OPEN)]).materials[mf.OPEN]
    im = mf.texture(mf.OPEN)
    sizes = [_alpha(textures.to_dds(im, "DXT5", uprights=u)) for u in (material.uprights, None)]
    band = {look: sum(mf._bands(mf.OPEN)[(look, 0)]) / 2 for look in (mf.BARS, mf.PICKET)}
    for look, share in ((mf.BARS, 0.215), (mf.PICKET, 0.6)):
        for a in sizes[0][:7]:
            assert (a[int(band[look] * len(a))] >= 128).mean() == pytest.approx(share, abs=0.09)
    assert not (sizes[1][5][int(band[mf.BARS] * 32)] >= 128).any()  # as it was, and as chain link still is
    mesh = sum(mf._bands(mf.OPEN)[(mf.MESH, 0)]) / 2
    for a, b in zip(sizes[0][:7], sizes[1][:7], strict=True):
        assert (a[int(mesh * len(a))] == b[int(mesh * len(b))]).all()


def _alpha(dds: bytes) -> list[np.ndarray]:
    """How solid each pixel of each size in a DXT5 DDS is."""
    side, sizes, at = int.from_bytes(dds[12:16], "little"), int.from_bytes(dds[28:32], "little"), 128
    out = []
    for i in range(sizes):
        px = max(4, side >> i)
        head = bytearray(dds[:128])
        head[12:16] = head[16:20] = px.to_bytes(4, "little")
        head[28:32] = (1).to_bytes(4, "little")
        out.append(np.asarray(Image.open(io.BytesIO(bytes(head) + dds[at:at + px * px])))[..., 3])
        at += px * px
    return out


@pytest.mark.parametrize("look", [mf.SHEET, mf.HEDGE])
def test_a_fence_s_own_side_ends_clear_of_the_ground_it_s_kept_off(look):
    ramp = shapely.box(E0 + 148.0, N0 + 5.0, E0 + 152.0, N0 + 11.0)
    got, _ = placed(fence((100, 8), (200, 8), look=look, height=1.8), keep_out=ramp)
    assert len(got) == 2
    clear = mf.THICK_M[look] / 2 + mf.CLEAR_M
    assert min(ramp.distance(shapely.LineString(f.xy)) for f in got) == pytest.approx(clear, abs=0.01)
