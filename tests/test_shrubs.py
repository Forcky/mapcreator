"""Heath, scrub and gorse bushes (`core.shrubs`): where the maps put them, how many, and their Tree FX models."""

import io
import json
import re
import threading
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import grass, shrubs, species, sprites, treefx
from mapcreator.core import scenery
from mapcreator.core.scene import LocalFrame, Mesh, Scene
from mapcreator.pipeline import mesh_stage, scenery_stage, track_stage
from mapcreator.pipeline.runner import run_stages
from mapcreator.pipeline.workdir import WorkDir

S = np.arange(0.0, 2001.0, 2.0)
ROAD = np.column_stack([S, np.zeros(len(S))])
FLAT = staticmethod(lambda x, y: np.zeros(len(x))).__func__
VERGE = shapely.LineString(ROAD).buffer(8.0)
FAR_TREE = np.array([[1000.0, 500.0]])


def _cover(share=0.4, height=1.5, model=shrubs.HEATH):
    return lambda xy: shrubs.Cover(np.full(len(xy), share), np.full(len(xy), height), np.full(len(xy), model))


def _place(cover=None, trees=FAR_TREE, ground=FLAT, seed=1):
    region = shapely.LineString(ROAD).buffer(shrubs.REACH_M).difference(VERGE)
    return shrubs.place(region, cover or _cover(), ground, trees, ROAD, S, np.random.default_rng(seed)), region


def test_only_heath_scrub_and_mapped_gorse_hold_bushes():
    # Every code of TASVEG's scrub and heathland group that the ground draws as heath, and nothing it draws otherwise.
    assert all(grass.tasveg_class(c) == grass.HEATH for c in shrubs.TASVEG)
    assert shrubs.tasveg_cover("SCH") == (0.90, 1.0, shrubs.HEATH)
    for code in ("DOB", "FAL", "FUR", "SRF", "SRH", "MBS", "GTL", "RMT", ""):
        assert shrubs.tasveg_cover(code)[0] == 0
    # Of the weeds, only gorse.
    assert shrubs.tasveg_cover("FWU", "GO")[2] == shrubs.GORSE and shrubs.tasveg_cover("FWU", "GO")[0] > 0
    assert shrubs.tasveg_cover("FWU", "PI")[0] == shrubs.tasveg_cover("FWU")[0] == 0


def test_tasmania_goes_by_the_community_each_point_stands_in():
    vmap = species.VegetationMap([species.Community(shapely.box(0, 0, 100, 100), "SCH"),
                                  species.Community(shapely.box(100, 0, 200, 100), "FWU", weed="GO"),
                                  species.Community(shapely.box(200, 0, 300, 100), "DOB")])
    c = shrubs.from_communities(vmap)(np.array([[50.0, 50], [150, 50], [250, 50], [500, 50]]))
    assert (c.share > 0).tolist() == [True, True, False, False]
    assert c.model[:2].tolist() == [shrubs.HEATH, shrubs.GORSE]


def test_the_mainland_goes_by_the_heath_ground_class():
    gmap = grass.GroundMap([(shapely.box(0, 0, 100, 100), grass.HEATH), (shapely.box(100, 0, 200, 100), grass.FOREST)])
    c = shrubs.from_ground(gmap)(np.array([[50.0, 50], [150, 50], [500, 50]]))
    assert c.share.tolist() == [shrubs.MAINLAND_HEATH[0], 0, 0]


def test_bushes_cover_about_the_published_share_near_the_road():
    placed, region = _place(_cover(0.10))
    near = np.abs(placed.xy[:, 1]) < shrubs.FULL_M
    band = region.intersection(shapely.box(0, -shrubs.FULL_M, 2000, shrubs.FULL_M)).area
    assert near.sum() * np.pi * shrubs.CLUMP_M[0] ** 2 / band == pytest.approx(0.10, rel=0.25)
    assert shapely.contains_xy(region, placed.xy[:, 0], placed.xy[:, 1]).all()
    assert placed.height.min() >= shrubs.MIN_HEIGHT_M and placed.height.max() <= shrubs.MAX_HEIGHT_M
    assert np.array_equal(placed.xy, _place(_cover(0.10))[0].xy)


def test_a_kilometre_never_holds_more_than_the_budget_and_stays_thickest_by_the_road():
    placed, _ = _place(_cover(0.9))
    km = np.bincount((placed.xy[:, 0] // 1000).astype(int).clip(0, 1))
    assert (km <= shrubs.MAX_PER_KM + 5).all() and km.min() > 0.95 * shrubs.MAX_PER_KM
    d = np.abs(placed.xy[:, 1])
    assert ((d > 8) & (d < 13)).sum() > 2 * ((d > 28) & (d < 33)).sum() > 0


def test_none_against_a_trunk_or_off_the_ground():
    trees = np.column_stack([np.arange(0, 2000, 3.0), np.full(667, 12.0)])
    placed, _ = _place(trees=trees)
    gap = np.sqrt(((placed.xy[:, None] - trees[None]) ** 2).sum(-1)).min(axis=1)
    assert gap.min() >= shrubs.TRUNK_CLEAR_M
    assert len(_place(ground=lambda x, y: np.full(len(x), np.nan))[0]) == 0
    assert len(_place(_cover(0.0))[0]) == 0
    assert len(_place(trees=np.zeros((0, 2)))[0]) > 0  # treeless heath still has bushes


@pytest.mark.parametrize("name", list(treefx.SHRUBS))
def test_the_models_are_light_and_the_other_models_unchanged(name):
    model = treefx.model(name)
    tris = model.triangles
    assert tris[0] <= 160 and tris == sorted(tris, reverse=True) and tris[-1] <= 30
    own = treefx.bush_textures() if name == treefx.MANUKA_SHRUB else treefx.shrub_textures()
    tex = treefx.texture_files() | own
    with zipfile.ZipFile(io.BytesIO(treefx.model_bin(model, tex))) as z:
        bark = {"bark.dds", "bark_nm.dds"} if "bark" in model.lods[0] else set()
        assert {n for n in z.namelist() if n.endswith(".dds")} == {*own, "leaves_nm.dds"} | bark
        ini = z.read("tree.ini").decode()
        assert [float(d) for d in re.findall(r"DISTANCE=(\S+)", ini)] == list(treefx.SHRUB_LOD_ENDS_M)
    other = treefx.model("tea_tree")
    assert treefx.model_bin(other, tex) == treefx.model_bin(other, treefx.texture_files())


def test_heath_leaves_pass_tree_fxs_leaf_test():
    px = np.asarray(sprites.shrub_sprays()).astype(int)[:, :sprites.SHRUB_CELL]
    solid = px[..., 3] > 200
    assert solid.mean() > 0.2
    assert ((px[..., 1] - px[..., 0])[solid] >= sprites.MIN_LEAF_GREEN - 2).mean() > 0.9


def _stage(tmp_path, codes=(("SCH", ""), ("FWU", "GO")), vmap=True, ground_map=None, kerbed=None, sight=None, fords=()):
    n = len(S)
    c = {"s": S, "xy": ROAD, "z": np.zeros(n), "heading": np.zeros(n), "curvature": np.zeros(n)}
    sec = {"half_left": np.full(n, 3.0), "half_right": np.full(n, 3.0)}
    step = 2000 / len(codes)
    vmap = species.VegetationMap([species.Community(shapely.box(i * step, -60, (i + 1) * step, 60), code, weed=weed)
                                  for i, (code, weed) in enumerate(codes)]) if vmap else None
    region = SimpleNamespace(grass=ground_map)
    trees = scenery.Trees(np.array([[500.0, 12.0], [900.0, -20.0]]), np.full(2, 20.0))
    frame = LocalFrame(0.0, 0.0, 0.0)
    out = WorkDir(tmp_path).stage(scenery_stage.STAGE)
    scenery_stage._tree_fx(trees, np.zeros(2), frame, np.random.default_rng(3), out)
    before = dict(np.load(out / "treefx" / "placement.npz"))
    job = SimpleNamespace(track_id="t", layouts=SimpleNamespace(value="both"))
    summary = scenery_stage._shrubs(region, None, vmap, job, c, sec, trees.xy, FLAT, SimpleNamespace(sample=FLAT),
                                    frame, out, kerbed, sight, [VERGE], fords=fords)
    return before, dict(np.load(out / "treefx" / "placement.npz")), summary


def test_bushes_join_the_tree_list_and_change_no_tree(tmp_path):
    before, after, summary = _stage(tmp_path)
    n = len(before["model"])
    for key in ("pos", "model", "size", "angle", "width"):
        assert np.array_equal(after[key][:n], before[key])
    # No bush is a council street tree, and those stay marked: the track stage takes out any that hide a sign.
    assert np.array_equal(after["street"], np.r_[before["street"], np.zeros(summary["placed"], bool)])
    assert list(after["names"]) == [*before["names"], treefx.HEATH_SHRUB, treefx.GORSE_SHRUB]
    assert summary["heath_shrub"] > 100 and summary["gorse_shrub"] > 100
    assert len(after["model"]) - n == summary["placed"] == summary["heath_shrub"] + summary["gorse_shrub"]
    # Gorse only where it's mapped, and each at its own height and spread.
    x, k = after["pos"][n:, 0], after["model"][n:]
    gorse = k == len(before["names"]) + 1
    assert (x[gorse] >= 1000).all() and (x[~gorse] < 1000).all()
    for name, mine in ((treefx.HEATH_SHRUB, ~gorse), (treefx.GORSE_SHRUB, gorse)):
        height, half_w = treefx.shrub_model(name).box
        size, width = after["size"][n:][mine], after["width"][n:][mine]
        assert (size * height).max() <= shrubs.MAX_HEIGHT_M + 1e-6
        assert 0.8 < (size * width * half_w).min() and (size * width * half_w).max() < 1.8
        assert (size > treefx.SIZE_CLIP[0]).all() and (size < treefx.SIZE_CLIP[1]).all()


def test_bushes_keep_off_spawns_sight_lines_and_kerbed_streets(tmp_path):
    from mapcreator.core.layout import RoadModel, layouts_for, spawn_xy

    _, after, _ = _stage(tmp_path, codes=(("SCH", ""),))
    pos = after["pos"][2:]
    zero, half = np.zeros(len(S)), np.full(len(S), 3.0)
    spots = np.vstack([spawn_xy(RoadModel.from_arrays(S, ROAD, zero, zero, zero, zero, half, half, zero, zero,
                                                      lay.reverse)) for lay in layouts_for("both")])
    gap = np.sqrt(((pos[:, None, 0] - spots[None, :, 0]) ** 2 + (-pos[:, None, 2] - spots[None, :, 1]) ** 2)).min()
    assert gap > scenery_stage.SPAWN_CLEAR_M + 0.8
    line = shapely.MultiLineString([[(600, 0), (600, 35)]])
    _, after, _ = _stage(tmp_path, codes=(("SCH", ""),), sight=line)
    pos = after["pos"][2:]
    assert np.abs(pos[(pos[:, 2] < 0), 0] - 600).min() > 0.8
    side = (S >= 1000).astype(float)
    kerbed = SimpleNamespace(k={"L": side, "R": np.zeros(len(S))})
    _, after, _ = _stage(tmp_path, codes=(("SCH", ""),), kerbed=kerbed)
    assert after["pos"][2:, 0].max() < 1001


def test_none_stands_in_a_fords_water(tmp_path):
    def by_the_ford(after):
        x, side = after["pos"][2:, 0], np.abs(after["pos"][2:, 2])
        return int(((x > 910) & (x < 1090) & (side < 8.5)).sum())

    heath = (("SCH", ""),)
    dry, wet = (_stage(tmp_path / str(i), codes=heath, fords=f)[1] for i, f in enumerate(
        ([], [{"from_s": 900.0, "to_s": 1100.0, "level": 0.3}])))
    assert by_the_ford(dry) > 0 and by_the_ford(wet) == 0


def _ground(height):
    """A mesh stage's scene of bare ground, its height a function of the distance across the road (y)."""
    x, y = np.meshgrid([-50.0, 2050.0], np.arange(-62.0, 63.0, 2.0), indexing="ij")
    pos = np.column_stack([x.ravel(), height(y.ravel()), -y.ravel()])
    n = y.shape[1]
    i = np.arange(n - 1)
    tri = np.vstack([np.column_stack([i, i + n, i + 1]), np.column_stack([i + 1, i + n, i + n + 1])])
    mesh = Mesh("1GRASS_T000", "grass", pos, np.tile([0.0, 1.0, 0.0], (len(pos), 1)), np.zeros((len(pos), 2)), tri)
    return Scene(LocalFrame(0.0, 0.0, 0.0), [mesh])


def test_bushes_stand_on_the_ground_as_built_and_no_tree_moves(tmp_path):
    p = _stage(tmp_path, codes=(("SCH", ""),))[1]
    # The scenery stage had it flat. As built it's a 25% bank on one side, and a cutting's near-sheer face on the other.
    q = track_stage._stand_bushes(WorkDir(tmp_path), p, _ground(lambda y: np.where(y > 0, 0.25 * y, -3.0 * y)))
    assert np.array_equal(q["pos"][:2], p["pos"][:2]) and (q["model"][:2] == p["model"][:2]).all()
    y = -q["pos"][2:, 2]
    assert (y > 0).all() and len(y) == (-p["pos"][2:, 2] > 0).sum()  # none on the face, all on the bank
    assert np.allclose(q["pos"][2:, 1], 0.25 * y, atol=1e-3)
    # No ground at all: none stands.
    assert len(track_stage._stand_bushes(WorkDir(tmp_path), p, Scene(LocalFrame(0.0, 0.0, 0.0)))["model"]) == 2


def test_new_zealands_bush_is_leafy_below_its_base_too():
    for lod in treefx.shrub_model(treefx.MANUKA_SHRUB).lods:
        y = lod["bush"].pos[:, 1]
        assert y.min() < -0.6 * y.max()


def test_measured_bush_stands_out_over_the_hills_thickest_by_the_road_and_on_slopes():
    near, far = shrubs.HILLS
    line = shapely.LineString(ROAD)
    region = line.buffer(far.reach[1]).difference(line.buffer(far.reach[0]))
    cover = _cover(share=shrubs.MEASURED_COVER, height=1.5, model=shrubs.BUSH)
    by_road = shrubs.place(line.buffer(near.reach[1]).difference(VERGE), cover, FLAT, FAR_TREE, ROAD, S,
                           np.random.default_rng(1), near)
    thin = _cover(share=0.1, height=1.5, model=shrubs.BUSH)  # well under the most in a kilometre
    flat, steep = (shrubs.place(region, thin, z, FAR_TREE, ROAD, S, np.random.default_rng(1), far)
                   for z in (FLAT, lambda x, y: 0.7 * np.asarray(y, float)))
    d = [shapely.distance(shapely.points(p.xy), line) for p in (by_road, flat)]
    assert (d[0] < 20).sum() / 12 > 1.1 * (d[0] > 35).sum() / 10 and 45 <= d[1].min() and d[1].max() <= 250
    # Few on the ground below the road, where nobody sees them.
    hill = shrubs.place(line.buffer(30).difference(VERGE), thin, lambda x, y: 0.4 * np.asarray(y, float), FAR_TREE, ROAD, S,
                        np.random.default_rng(1), near)
    side = hill.xy[:, 1] - ROAD[0, 1]
    assert (side < -10).sum() < 0.5 * (side > 10).sum()
    assert len(steep) > 1.7 * len(flat)
    assert len(shrubs.place(region, cover, FLAT, FAR_TREE, ROAD, S, np.random.default_rng(1), far)) <= 2 * far.per_km
    assert flat.radius.mean() == pytest.approx(1.5 * shrubs.BUSH_SPREAD * far.wider, rel=0.05)


@pytest.mark.parametrize("name", [treefx.HEATH_SHRUB, treefx.GORSE_SHRUB])
def test_a_bush_reaches_the_ground_below_it_on_a_slope(name):
    """The game stands its base on the ground under its middle, so its leaves go on down past it, all round."""
    model = treefx.shrub_model(name)
    height, radius = model.box
    for lod in model.lods:
        pos = lod["shrubs"].pos
        low = pos[pos[:, 1] < -0.95 * treefx.SHRUB_SKIRT * treefx.SHRUBS[name][1]]
        angles = np.sort(np.arctan2(low[:, 2], low[:, 0]))
        assert np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max() < np.radians(80)
        assert np.hypot(low[:, 0], low[:, 2]).min() >= 0.68 * radius


def test_gorse_takes_the_sun_but_not_much_of_a_level_beam():
    """Pale as it is, it was white in the headlights when it faced them."""
    def lit(name, light):
        leaves = treefx.shrub_model(name).lods[0]["shrubs"]
        near = leaves.pos[:, 2] > 0.3  # the side a driver sees
        return np.clip(leaves.nrm[near] @ np.array(light), 0, None).mean()

    beam, sun, sun_ahead = (0, 0, 1), (0, 0.77, 0.64), (0, 0.77, -0.64)
    assert lit(treefx.GORSE_SHRUB, beam) < 0.5 * lit(treefx.HEATH_SHRUB, beam)
    assert lit(treefx.GORSE_SHRUB, sun) > 0.8 and lit(treefx.GORSE_SHRUB, sun_ahead) > 0.5
    assert float(treefx.MODEL_SHADING[treefx.GORSE_SHRUB]["BRIGHTNESS"]) <= 0.65  # at 0.9 it was white all the same


def test_none_touches_a_paddock_fence_though_the_fences_are_built_last(tmp_path):
    """The mesh stage builds them beside the scenery stage, and can finish after it."""
    work, line, listed = WorkDir(tmp_path), [[400.0, 12.0], [420.0, 12.0], [800.0, 14.0]], {}
    scenery_done = threading.Event()

    def mesh(*_):
        assert scenery_done.wait(60)
        work.write_json(mesh_stage.STAGE, mesh_stage.FENCES, {"fences": [{"line": line}]})
        return {}

    def bushes(*_):
        listed["placed"] = _stage(tmp_path, codes=(("SCH", ""),))[1]
        scenery_done.set()
        return {}

    def track(*_):
        ext = tmp_path / "ext"
        ext.mkdir()
        listed["written"] = track_stage._write_tree_fx(work, ext, scene=_ground(lambda x: 0.0 * x))[1]
        return {}

    run_stages({"mesh": mesh, "scenery": bushes, "track": track}, ["mesh", "scenery", "track"], None, None, work)
    p = listed["placed"]
    gap = shapely.distance(shapely.points(p["pos"][:, 0], -p["pos"][:, 2]), shapely.LineString(line))
    spread = p["size"] * p["width"] * treefx.shrub_model(treefx.HEATH_SHRUB).box[1]
    touching = (np.arange(len(gap)) >= 2) & (gap <= spread)  # the first two are trees
    assert touching.sum() > 10 and listed["written"] == len(gap) - touching.sum()


def test_the_mainland_reads_its_ground_classes_and_a_failure_costs_nothing(tmp_path):
    heath = grass.GroundMap([(shapely.box(0, -60, 2000, 60), grass.HEATH)])
    assert _stage(tmp_path, vmap=False, ground_map=lambda *a, **k: heath)[2]["heath_shrub"] > 100
    assert _stage(tmp_path, vmap=False, ground_map=lambda *a, **k: None)[2] == {}

    def broken(*a, **k):
        raise OSError("no file")

    before, after, summary = _stage(tmp_path, vmap=False, ground_map=broken)
    assert summary == {} and np.array_equal(before["pos"], after["pos"])


def test_attribution_says_the_bushes_are_modelled(tmp_path):
    _stage(tmp_path)
    work = WorkDir(tmp_path)
    assert track_stage._shrub_note(work) == shrubs.NOTE
    track_stage._write_attribution(tmp_path, [], "T", shrub_note=track_stage._shrub_note(work))
    text = (tmp_path / "ATTRIBUTION.txt").read_text(encoding="utf-8")
    assert all(line in text for line in shrubs.NOTE) and "modelled" in shrubs.NOTE[0]
    assert json.loads((work.root / scenery_stage.STAGE / scenery_stage.SHRUBS).read_text())["placed"] > 0
    _stage(tmp_path, codes=(("DOB", ""),))  # a rebuild with none takes the note away again
    assert track_stage._shrub_note(work) == ()
