"""A finished track as a BeamNG.drive level (`docs/beamng.md`): the files it's written in, and that they agree."""

import dataclasses
import json
import shutil
import struct
import zipfile
from xml.etree import ElementTree

import numpy as np
import pytest
import shapely
from PIL import Image
from test_circuit import ROUND_THE_BLOCK, built, made_up_region, town  # noqa: F401 - `built` is a fixture

from mapcreator import config
from mapcreator.core import grass, grassfx, treefx
from mapcreator.core.beamng import check, formats, from_ac, ground, plants
from mapcreator.job import Job
from mapcreator.pipeline import beamng_level
from mapcreator.providers.osm import roads as osm_roads

ROUTE = Job(track_id="block", waypoints=ROUND_THE_BLOCK, circuit=True)


def square(z=0.0, half=10.0, material="m"):
    pos = np.array([[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]], float)
    return formats.Part(material, pos, np.tile([0.0, 0, 1], (4, 1)), pos[:, :2] / 7, np.array([[0, 1, 2], [0, 2, 3]]))


# -- files ---------------------------------------------------------------------------------------------------------------

def test_our_axes_turn_into_the_game_s_without_turning_a_face_over():
    assert from_ac([1.0, 2.0, 3.0]).tolist() == [1.0, -3.0, 2.0]  # east, up, south -> east, north, up
    a, b, c = np.array([[0.0, 0, 0], [0, 0, 1], [1, 0, 0]])  # faces up (+y)
    assert np.cross(b - a, c - a)[1] > 0
    assert np.cross(from_ac(b) - from_ac(a), from_ac(c) - from_ac(a))[2] > 0


def test_a_terrain_file_is_laid_out_as_documented():
    heights = np.arange(16, dtype=np.uint16).reshape(4, 4) * 1000
    layers = np.zeros((4, 4), np.uint8)
    layers[3, 3], layers[0, 1] = 1, formats.HOLE
    data = formats.ter(heights, layers, ["grass", "rock"])
    assert data[:5] == bytes([9]) + struct.pack("<I", 4)
    assert struct.unpack_from("<16H", data, 5) == tuple(heights.ravel())  # the south row first, west to east
    assert data[5 + 32:5 + 48] == layers.tobytes()
    assert data[5 + 48:] == struct.pack("<I", 2) + b"\x05grass\x04rock"
    back = formats.read_ter(data)
    assert np.array_equal(back[0], heights) and np.array_equal(back[1], layers) and back[2] == ["grass", "rock"]


@pytest.mark.parametrize("size, names", [(3, ["a"]), (4, []), (4, [""])])
def test_a_terrain_the_game_can_t_read_is_refused(size, names):
    with pytest.raises(ValueError):
        formats.ter(np.zeros((size, size), np.uint16), np.zeros((size, size), np.uint8), names)


def test_a_shape_reads_back_as_it_was_with_its_details_and_what_s_felt():
    text = formats.dae([(200, [square(material="road")]), (20, [square(1.0, material="road"), square(2.0, material="kerb")])],
                       collision=square(3.0, material="road"), billboard_px=5)
    parts = formats.read_dae(text)
    assert list(parts) == ["d0_0_a200", "d1_0_a20", "d1_1_a20", "Colmesh-1"]
    assert [p.material for p in parts.values()] == ["road", "road", "kerb", "road"]
    p = parts["d1_1_a20"]
    want = square(2.0)
    assert np.allclose(p.pos, want.pos) and np.allclose(p.nrm, want.nrm) and np.allclose(p.uv, want.uv, atol=1e-4)
    assert np.array_equal(p.tri, want.tri)
    assert "<up_axis>Z_UP</up_axis>" in text
    base = next(n for n in ElementTree.fromstring(text).iter(f"{{{formats.COLLADA}}}node") if n.get("name") == "base00")
    assert [n.get("name") for n in base] == ["bb_autobillboard5", "start01"]


def test_a_big_part_is_cut_into_pieces_that_together_are_the_same():
    n = 400
    pos = np.random.default_rng(1).random((3 * n, 3))
    part = formats.Part("m", pos, pos, pos[:, :2], np.arange(3 * n).reshape(-1, 3))
    pieces = formats.split(part, 300)
    assert len(pieces) > 3 and max(len(p.pos) for p in pieces) <= 300
    assert np.allclose(np.concatenate([p.pos[p.tri] for p in pieces]), pos[part.tri])


@pytest.mark.parametrize("direction", [(0, 1), (0, -1), (1, 0), (-0.6, 0.8)])
def test_a_start_s_matrix_turns_a_car_s_front_along_the_road(direction):
    m = np.array(formats.facing(direction)).reshape(3, 3).T  # written column by column
    assert np.allclose(m @ [0, -1, 0], [*direction, 0]) and np.isclose(np.linalg.det(m), 1)


def test_a_turn_is_counter_clockwise_seen_from_above():
    m = np.array(formats.turned(30)).reshape(3, 3).T
    assert np.allclose(m @ [1, 0, 0], [np.sqrt(3) / 2, 0.5, 0], atol=1e-5) and np.isclose(np.linalg.det(m), 1)


def test_every_slot_of_a_terrain_material_is_filled():
    shared = {k: f"/{k}.png" for k in ("colour", "grey_macro", "grey_detail", "normal", "normal_macro", "normal_detail", "rough",
                                       "white", "half")}
    m = formats.terrain_material("x_ground", "GRASS", shared, 16.0)
    slots = [k for k in m if k.endswith("Tex")]
    assert len(slots) == 15 and all(m[f"{k}Size"] > 0 for k in slots)
    assert m["baseColorBaseTex"] == "/colour.png" and m["baseColorBaseTexSize"] == 16.0


# -- the ground ------------------------------------------------------------------------------------------------------------

def test_the_terrain_is_as_fine_as_the_road_s_span_lets_it_be():
    short = ground.fitting(np.array([[0.0, 0], [700, 300]]))
    assert (short.cell, short.size) == (1.0, 1024)
    long = ground.fitting(np.array([[0.0, 0], [3900, 100]]))
    assert (long.cell, long.size) == (1.0, 4096)
    longer = ground.fitting(np.array([[0.0, 0], [6000, 100]]))
    assert (longer.cell, longer.size) == (2.0, 4096)
    assert longer.inside(np.array([[0.0, 0], [6000, 100]])).all()
    with pytest.raises(ValueError):
        ground.fitting(np.array([[0.0, 0], [9000, 0]]))


def test_the_highest_triangle_over_a_post_gives_its_height_and_its_kind():
    grid = ground.Grid(0, 0, 1.0, 64)
    tilted = np.array([[[0, 0, 0], [40, 0, 40], [40, 40, 40]], [[0, 0, 0], [40, 40, 40], [0, 40, 0]]], float)
    over = square(100.0, 5.0)
    over = (over.pos + (20, 20, 0))[over.tri]
    top, which = ground.rasterise(grid, np.concatenate([over, tilted]), np.array([7, 7, 1, 2]), chunk=300)
    assert np.allclose(top[10, :11], np.arange(11), atol=1e-4) and top[20, 20] == 100
    assert which[20, 20] == 7 and which[2, 30] == 1 and which[30, 2] == 2
    assert which[50, 50] == 255 and np.isnan(top[50, 50])


def test_the_ground_stays_under_the_road_and_meets_what_s_beside_it():
    grid = ground.Grid(-128, -128, 1.0, 256)
    x, y = grid.points()
    data = (0.05 * x + 10).astype(np.float32)
    built_ = np.where(np.abs(x) < 110, data + 1, np.nan)
    laid = np.where(np.abs(x) <= 5, 10.5 + 0.05 * x, np.nan)
    z = ground.heights(grid, data, built_, laid, np.full_like(data, np.nan))
    under = laid - z
    assert np.allclose(under[60, np.abs(x[60]) == 5], ground.UNDER_M[0], atol=1e-4)
    assert np.allclose(under[60, np.abs(x[60]) <= 3], ground.UNDER_M[2], atol=1e-4)
    assert np.allclose((z - data)[60, (np.abs(x[60]) > 6) & (np.abs(x[60]) < 40)], 1, atol=1e-4)  # the track's own ground
    # That's a bank half a metre over the road: next to it, it starts level with the road, and never comes up through it.
    assert np.allclose(z[60, np.abs(x[60]) == 6], (10.5 + 0.05 * x[60])[np.abs(x[60]) == 6], atol=1e-4)
    assert np.allclose((z - data)[60, np.abs(x[60]) > 100], 0, atol=1e-4)  # the height data's


def test_a_pond_has_a_bed_and_a_gap_in_the_data_is_filled():
    grid = ground.Grid(0, 0, 1.0, 64)
    data = np.full((64, 64), 5.0, np.float32)
    data[:10, :10] = np.nan
    none = np.full((64, 64), np.nan, np.float32)
    water = none.copy()
    water[30:50, 30:50] = 5.0
    z = ground.heights(grid, data, none, none, water)
    assert z[0, 0] == 5.0
    assert z[30, 40] == pytest.approx(5 - 0.25) and z[40, 40] == pytest.approx(5 - ground.WATER_BED[2])
    assert (z[np.isfinite(water)] < 5).all()


def test_heights_survive_being_stored():
    z = np.array([[-11.3, 0.0], [248.45, 331.0]], np.float32)
    stored, low, span = ground.stored(z)
    assert np.allclose(stored * (span / formats.HEIGHT_STEPS) + low, z, atol=0.01)


def test_far_ground_is_kept_only_outside_the_terrain_and_goes_down_under_its_edge():
    grid = ground.Grid(-32, -32, 1.0, 64)
    z = np.zeros((64, 64), np.float32)
    assert ground.beyond(grid, z, square(0.0, 10.0)) is None
    far = square(0.0, 10.0)
    far.pos = np.vstack([far.pos, far.pos + (100, 0, 0), far.pos[:1] + (0, -100, 0)])
    far.nrm, far.uv = np.tile([0.0, 0, 1], (9, 1)), np.zeros((9, 2))
    far.tri = np.vstack([far.tri, far.tri + 4, [8, 1, 0]])
    left = ground.beyond(grid, z, far)
    assert len(left.tri) == 3
    inside = grid.inside(left.pos)
    assert inside.sum() == 2 and (left.pos[inside, 2] == -6).all() and (left.pos[~inside, 2] == 0).all()


# -- plants ----------------------------------------------------------------------------------------------------------------

def test_a_tree_has_three_details_its_own_materials_and_a_trunk_that_stops_a_car():
    model = treefx.model("euc_young")
    parts = formats.read_dae(plants.shape(model, {"bark": "b", "leaves": "l"}))
    assert {n.rsplit("_a", 1)[-1] for n in parts} == {*map(str, plants.DETAIL_PX), "Colmesh-1"}
    assert max(p.pos[:, 2].max() for p in parts.values()) == pytest.approx(model.box[0], abs=0.6)
    felt = parts["Colmesh-1"]
    corners = felt.pos[felt.tri]
    out = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    middle = corners.mean(axis=1) - felt.pos.mean(axis=0)
    assert ((out * middle).sum(axis=1) > 0).all()  # every face looks outwards


def test_grass_takes_the_ground_s_colour_and_keeps_its_own_stalks():
    atlas = grassfx.atlas()
    im = np.asarray(plants.tinted(atlas, np.array([120.0, 100.0, 60.0])), float)
    x, y, w, h = grassfx.POA.pixels()
    cell = im[y:y + h, x:x + w][np.asarray(atlas)[y:y + h, x:x + w, 3] > 200][:, :3]
    assert np.allclose(cell[:, 0] / cell[:, 1], 1.2, atol=0.05)
    assert np.array_equal(im[..., 3], np.asarray(atlas, float)[..., 3])


def test_light_comes_through_a_leaf():
    m = formats.material("grass", "/c.png", leaf=True)
    assert m["subSurface"] is True and m["subSurfaceIntensity"] == 1 and m["invertBackFaceNormals"] is True
    assert "subSurface" not in formats.material("road", "/c.png")


def test_ground_cover_grows_where_grass_does():
    look = grass.TASMANIA
    assert plants.cover("c", "l", "m", grass.BY_KEY[grass.FOREST], look) is None
    for kind in (grass.PASTURE, grass.TUSSOCK, grass.ROUGH):
        c = plants.cover("c", "l", "m", grass.BY_KEY[kind], look)
        assert 0 < len(c["Types"]) <= plants.MOST_KINDS
        for t in c["Types"]:
            u, v, w, h = t["billboardUVs"]
            assert 0 <= u and u + w <= 1 and 0 <= v and v + h <= 1
            assert t["layer"] == "l" and t["probability"] > 0 and t["sizeMin"] <= t["sizeMax"]


def test_every_look_has_grass_to_grow():
    assert all(beamng_level.grass_atlas(look) in grassfx.LAYOUTS for look in grass.LOOKS.values())


# -- a whole level -----------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def level(built, tmp_path_factory):  # noqa: F811
    """The made-up block of `test_circuit`, as a level."""
    work, _ = built
    out = tmp_path_factory.mktemp("beamng")
    before = {p: p.stat().st_mtime_ns for p in work.root.rglob("*")}
    with pytest.MonkeyPatch.context() as m:
        m.setattr(beamng_level, "region_of", lambda w: made_up_region(ROUTE.waypoints))
        m.setattr(osm_roads, "for_bbox", lambda *a, **k: town())
        stats = beamng_level.build(work, dataclasses.replace(config.load(), meta_canopy=False), out, "the_block")
    assert {p: p.stat().st_mtime_ns for p in work.root.rglob("*")} == before  # it changes nothing it reads
    return out, stats, work


def test_a_level_s_files_agree_with_each_other(level):
    out, stats, _ = level
    root = out / "levels" / "the_block"
    assert check.problems(root) == []
    assert sum(stats["trees"].values()) > 100 and stats["terrain"] == [1024, 1.0]
    with zipfile.ZipFile(out / "the_block.zip") as z:
        assert {n for n in z.namelist()} == {p.relative_to(out).as_posix() for p in root.rglob("*") if p.is_file()}
    text = (root / "ATTRIBUTION.txt").read_text(encoding="utf-8")
    assert "OpenStreetMap" in text and "Assetto Corsa" not in text and "CSP" not in text


def test_the_ground_never_comes_through_the_road(level):
    root = level[0] / "levels" / "the_block"
    block = next(o for o in check.objects(root) if o["class"] == "TerrainBlock")
    stored, *_ = formats.read_ter((root / "theTerrain.ter").read_bytes())
    z = stored * (block["maxHeight"] / formats.HEIGHT_STEPS) + block["position"][2]
    grid = ground.Grid(*block["position"][:2], block["squareSize"], len(stored))
    seen, verges = 0, set()
    for o in check.objects(root):
        if o["class"] == "TSStatic" and o["name"].startswith("built"):
            assert o["collisionType"] == "Visible Mesh Final"
            for p in formats.read_dae((root / o["shapeName"].removeprefix("/levels/the_block/")).read_text(encoding="utf-8")).values():
                if p.material.startswith("the_block_grass"):
                    verges.add(p.material)
                if p.material == "the_block_road":
                    pos = p.pos + o["position"]
                    middle = pos[p.tri].mean(axis=1)
                    seen += len(middle)
                    assert (middle[:, 2] - grid.height(z, middle)).min() > 0
    assert seen > 1000
    assert any("_by_terrain" in v for v in verges)  # its grass is coloured for the ground beside it


def test_a_player_starts_on_the_road_and_the_traffic_knows_it(level):
    root = level[0] / "levels" / "the_block"
    objects = check.objects(root)
    route = next(o for o in objects if o["name"] == "route")
    line = np.array(route["nodes"])
    assert route["drivability"] == 1 and route["lanesLeft"] == route["lanesRight"] == 1
    starts = {o["name"]: o for o in objects if o["class"] == "SpawnSphere"}
    info = json.loads((root / "info.json").read_text(encoding="utf-8"))
    assert info["defaultSpawnPointName"] in starts and {s["objectname"] for s in info["spawnPoints"]} == set(starts)
    assert info["roadRules"]["rightHandDrive"] is True  # cars keep left
    assert info["region"] == "asiaPacific"  # one the game knows, or all its traffic is one kind of car
    for o in starts.values():
        near = np.hypot(*(line[:, :2] - o["position"][:2]).T)
        assert 1 < shapely.LineString(line[:, :2]).distance(shapely.Point(o["position"][:2])) < 2  # in its lane
        assert near.min() < 6 and abs(line[near.argmin(), 2] - o["position"][2]) < 1.5
    assert sum(o["class"] == "DecalRoad" for o in objects) > 1
    geo = json.loads((root / "side_roads.geojson").read_text(encoding="utf-8"))
    assert geo["features"] and all(f["properties"]["license"] == "ODbL-1.0" for f in geo["features"])


def test_it_s_morning_as_the_game_counts_time_today(level):
    day = next(o for o in check.objects(level[0] / "levels" / "the_block") if o["class"] == "TimeOfDay")
    assert day["enableStartTimeFallBack"] is False and day["startTime"] == day["time"] == 0.9


def test_the_check_finds_what_s_wrong(level, tmp_path):
    root = tmp_path / "the_block"
    shutil.copytree(level[0] / "levels" / "the_block", root)
    (root / "art/shapes/world/spare.color.png").write_bytes(b"")
    (root / "art/terrains/white.data.png").unlink()
    Image.new("RGB", (512, 512)).save(root / "art/terrains/grey_macro.color.png")
    path = root / "main/MissionGroup/roads/items.level.json"
    road = json.loads(path.read_text(encoding="utf-8").splitlines()[0]) | {"name": "theTerrain", "material": "gone"}
    path.write_text(path.read_text(encoding="utf-8") + json.dumps(road) + "\n", encoding="utf-8")
    path = root / "art/road/main.materials.json"
    path.write_text(path.read_text(encoding="utf-8").replace("the_block_side_road_gravel", "the_block_texture_set"), encoding="utf-8")
    found = "\n".join(check.problems(root))
    for words in ("nothing uses art/shapes/world/spare.color.png", "white.data.png, which isn't there", "ground's texture set says",
                  "two objects are called theTerrain", "has no material gone", "two materials are called the_block_texture_set"):
        assert words in found
