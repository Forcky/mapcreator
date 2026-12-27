"""Tree ferns (`core.ferns`): which forests hold them, where they stand, and their Tree FX model."""

import io
import json
import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core import ferns, gates, scenery, species, sprites, treefx
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import scenery_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.nsw.svtm import Pct
from mapcreator.providers.qld.regional_ecosystems import RegionalEcosystem

S = np.arange(0.0, 2001.0, 2.0)
ROAD = np.column_stack([S, np.zeros(len(S))])
FLAT = staticmethod(lambda x, y: np.zeros(len(x))).__func__


def _shade(spacing=8.0):
    gx, gy = np.meshgrid(np.arange(0, 2000, spacing), np.arange(-60, 61, spacing))
    return np.column_stack([gx.ravel(), gy.ravel()]) + 0.1


def _place(per_ha=150.0, ground=FLAT, trees=None, seed=1):
    region = shapely.LineString(ROAD).buffer(ferns.REACH_M).difference(shapely.LineString(ROAD).buffer(7.0))
    return ferns.place(region, lambda xy: np.full(len(xy), per_ha), ground, _shade() if trees is None else trees, ROAD,
                       S, np.random.default_rng(seed)), region


def test_only_wet_forest_and_rainforest_hold_tree_ferns():
    # Tasmania's published counts, and none for dry forest, paddocks, scrub, or a rainforest the plan leaves out.
    assert ferns.tasveg_per_ha("WRE") == 150 and ferns.tasveg_per_ha("RMT") == 180 and ferns.tasveg_per_ha("WOR") == 105
    assert not any(ferns.tasveg_per_ha(c) for c in ("DOB", "DPU", "FAG", "FUR", "SLS", "RMS", "MBS", ""))
    assert all(species.kind(c) == "woody" for c in ferns.TASVEG_PER_HA)
    assert ferns.evc_per_ha("Wet Forest") == pytest.approx(144, abs=1)
    assert ferns.evc_per_ha("Wet Forest/Damp Forest Mosaic") == ferns.evc_per_ha("Wet Forest")
    assert ferns.evc_per_ha("Cool Temperate Rainforest") > ferns.evc_per_ha("Damp Forest") > 0
    assert ferns.evc_per_ha("Grassy Dry Forest") == ferns.evc_per_ha("Shrubby Foothill Forest") == 0
    assert set(ferns.NVIS_PER_HA) == {1, 3, 6, 60}  # not 2 (tropical) or 62 (dry rainforest and vine thicket)


@pytest.mark.parametrize("pct,some", [
    (Pct("Antarctic Beech Cool Temperate Rainforest", "Cool Temperate Rainforests", "Rainforests"), True),
    (Pct("Dry vine scrub", "Dry Rainforests", "Rainforests"), False),
    (Pct("Escarpment Fern Wet Forest", "x", "Wet Sclerophyll Forests (Shrubby sub-formation)"), True),
    (Pct("Blackbutt Wet Forest", "x", "Wet Sclerophyll Forests (Grassy sub-formation)"), False),
    (Pct("Bracken Fern Dry Forest", "x", "Dry Sclerophyll Forests (Shrubby sub-formation)"), False)])
def test_nsw_communities(pct, some):
    assert (ferns.svtm_per_ha(pct) > 0) is some


@pytest.mark.parametrize("text,some", [
    ("Simple microphyll fern forest with Cyathea leichhardtiana", True), ("Notophyll vine-fern forest", True),
    ("Semi-evergreen vine thicket with Brachychiton rupestris", False), ("Eucalyptus crebra woodland", False)])
def test_queensland_ecosystems(text, some):
    assert (ferns.qld_re_per_ha(RegionalEcosystem("12.8.1", "6a", text, "", "")) > 0) is some
    assert ferns.qld_re_per_ha(RegionalEcosystem("non-remnant", "", text, "", "")) == 0


def test_tasveg_ferns_go_by_the_community_each_point_stands_in():
    vmap = species.VegetationMap([species.Community(shapely.box(0, 0, 100, 100), "WRE"),
                                  species.Community(shapely.box(100, 0, 200, 100), "DOB")])
    assert vmap.ferns_per_ha(np.array([[50.0, 50], [150, 50], [500, 50]])).tolist() == [150, 0, 0]


def test_about_the_published_count_stands_on_flat_ground():
    placed, region = _place(per_ha=100.0)
    assert len(placed) / (region.area / 10_000) == pytest.approx(100, rel=0.15)
    assert shapely.contains_xy(region, placed.xy[:, 0], placed.xy[:, 1]).all()
    assert placed.trunk.min() >= ferns.TRUNK_M[2] and placed.trunk.max() <= ferns.TRUNK_M[3]
    again, _ = _place(per_ha=100.0)
    assert np.array_equal(placed.xy, again.xy)


def test_a_kilometre_never_holds_more_than_the_budget():
    placed, _ = _place(per_ha=360.0)
    km = np.bincount((placed.xy[:, 0] // 1000).astype(int).clip(0, 1))
    assert (km <= ferns.MAX_PER_KM + 5).all()  # binned here by x, there by station
    assert placed.xy.shape[0] <= 2 * ferns.MAX_PER_KM
    assert km.min() > 0.95 * ferns.MAX_PER_KM


def test_gullies_hold_more_than_ridges():
    ripple = lambda x, y: 6 * np.cos(np.asarray(x) * 2 * np.pi / 200)  # noqa: E731 - ridges at 0, gullies at 100
    placed, _ = _place(per_ha=60.0, ground=ripple)
    phase = np.cos(placed.xy[:, 0] * 2 * np.pi / 200)
    assert (phase < -0.5).sum() > 3 * (phase > 0.5).sum()


def test_none_in_the_open_above_the_limit_or_against_a_trunk():
    assert len(_place(trees=np.array([[1000.0, 20.0]]))[0].xy) < 20  # one tree shades 15 m round it
    assert len(_place(trees=np.zeros((0, 2)))[0]) == 0
    assert len(_place(per_ha=0.0)[0]) == 0
    assert len(_place(ground=lambda x, y: np.full(len(x), 1100.0))[0]) == 0
    trees = _shade()
    placed, _ = _place(trees=trees)
    gap = np.sqrt(((placed.xy[:, None] - trees[None]) ** 2).sum(-1)).min(axis=1)
    assert gap.min() >= ferns.TRUNK_CLEAR_M


def test_the_model_is_light_and_carries_only_its_own_textures():
    model = treefx.fern_model()
    tris = model.triangles
    assert tris[0] <= 500 and tris == sorted(tris, reverse=True) and tris[-1] < tris[0] / 3
    tex = treefx.texture_files() | treefx.fern_textures()
    with zipfile.ZipFile(io.BytesIO(treefx.model_bin(model, tex))) as z:
        assert {n for n in z.namelist() if n.endswith(".dds")} == {"bark.dds", "bark_nm.dds", "fronds.dds",
                                                                   "leaves_nm.dds"}
        assert f"DISTANCE={treefx.FERN_LOD_ENDS_M[-1]:.1f}" in z.read("tree.ini").decode()
    # And the other models don't change for it.
    other = treefx.model("tea_tree")
    assert treefx.model_bin(other, tex) == treefx.model_bin(other, treefx.texture_files())
    px = np.asarray(sprites.frond()).astype(int)
    solid = px[..., 3] > 200
    assert ((px[..., 1] - px[..., 0])[solid] >= sprites.MIN_LEAF_GREEN - 2).mean() > 0.85  # Tree FX's leaf test


def _stage(tmp_path, per_ha=150.0, understorey=None, fords=()):
    n = len(S)
    c = {"s": S, "xy": ROAD, "z": np.zeros(n), "heading": np.zeros(n), "curvature": np.zeros(n)}
    sec = {"half_left": np.full(n, 3.0), "half_right": np.full(n, 3.0)}
    vmap = SimpleNamespace(ferns_per_ha=lambda xy: np.full(len(xy), per_ha), attributions=())
    region = SimpleNamespace(understorey=understorey)
    trees = scenery.Trees(_shade(), np.full(len(_shade()), 20.0))
    frame = LocalFrame(0.0, 0.0, 0.0)
    out = WorkDir(tmp_path).stage(scenery_stage.STAGE)
    scenery_stage._tree_fx(trees, np.zeros(len(trees)), frame, np.random.default_rng(3), out)
    before = dict(np.load(out / "treefx" / "placement.npz"))
    job = SimpleNamespace(track_id="t", layouts=SimpleNamespace(value="both"))
    summary, colliders = scenery_stage._tree_ferns(region, None, vmap, job, c, sec, trees.xy, FLAT, frame, out, [],
                                                   None, None, [shapely.LineString(ROAD).buffer(7.5)], fords=fords)
    return before, dict(np.load(out / "treefx" / "placement.npz")), summary, colliders


def test_ferns_join_the_tree_list_and_change_no_other_tree(tmp_path):
    before, after, summary, colliders = _stage(tmp_path)
    n = len(before["model"])
    for key in ("pos", "model", "size", "angle", "width"):
        assert np.array_equal(after[key][:n], before[key])
    assert list(after["names"]) == [*before["names"], treefx.TREE_FERN]
    assert (after["model"][n:] == len(before["names"])).all() and len(after["model"]) - n == summary["placed"] > 500
    assert (after["size"][n:] < treefx.SIZE_CLIP[1]).all() and (after["size"][n:] > treefx.SIZE_CLIP[0]).all()
    # Crowns stay a fern's, whatever the trunk's height: 1.5 to 3 m.
    crown = after["size"][n:] * after["width"][n:] * treefx.fern_model().box[1]
    assert crown.min() > 1.3 and crown.max() < 3.2
    assert colliders and all(m.name.startswith("1WALL_TRUNK_F_") and not m.renderable for m in colliders)


def test_none_stands_in_a_ford_s_water(tmp_path):
    def by_the_ford(after):
        x, side = after["pos"][:, 0], np.abs(after["pos"][:, 2])
        return int(((after["model"] == len(after["names"]) - 1) & (x > 900) & (x < 1100) & (side < 8.5)).sum())

    dry = _stage(tmp_path / "dry")[1]
    ford = {"from_s": 900.0, "to_s": 1100.0, "level": 0.3}  # over the road and the flat ground beside it
    wet = _stage(tmp_path / "wet", fords=[ford])[1]
    assert by_the_ford(dry) > 0 and by_the_ford(wet) == 0
    assert _stage(tmp_path / "out", fords=[dict(ford, left_out="at_an_end")])[2] == _stage(tmp_path / "dry")[2]


def test_attribution_says_the_ferns_are_modelled(tmp_path):
    _stage(tmp_path)
    work = WorkDir(tmp_path)
    assert track_stage._fern_note(work) == ferns.NOTE
    assert "modelled" in ferns.NOTE[0] and "estimates" in ferns.NOTE[0]
    track_stage._write_attribution(tmp_path, [], "T", fern_note=track_stage._fern_note(work))
    assert ferns.NOTE[0] in (tmp_path / "ATTRIBUTION.txt").read_text(encoding="utf-8")
    assert json.loads((work.root / scenery_stage.STAGE / scenery_stage.FERNS).read_text())["placed"] > 0
    # A rebuild with none takes the note away again.
    _, after, summary, colliders = _stage(tmp_path, per_ha=0.0)
    assert summary == {} and not colliders and treefx.TREE_FERN not in after["names"]
    assert track_stage._fern_note(work) == ()


def test_an_understorey_map_comes_before_the_trees_own_and_its_failure_costs_nothing(tmp_path):
    none = SimpleNamespace(ferns_per_ha=lambda xy: np.zeros(len(xy)), attributions=())
    assert _stage(tmp_path, understorey=lambda *a: none)[2] == {}

    def broken(*a):
        raise OSError("no file")

    assert _stage(tmp_path, understorey=broken)[2]["placed"] > 0
