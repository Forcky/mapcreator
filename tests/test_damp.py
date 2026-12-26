"""Damp road under wet forest (`core.damp`): where it is, the grip steps, the look, and the AI's pace."""

import numpy as np
import pytest
import shapely

from mapcreator.core import damp, mesh, package, species, textures, validate
from mapcreator.core.scene import LocalFrame, Mesh
from mapcreator.providers.nsw.svtm import Pct
from mapcreator.providers.qld.regional_ecosystems import RegionalEcosystem

S = np.arange(0.0, 3001.0)
EAST = np.column_stack([S, np.zeros(len(S))])
FLAT = staticmethod(lambda x, y: np.zeros(np.shape(x))).__func__
HOBART = -42.9


def _trees(x0, x1, off=6.0, spacing=5.0):
    x, y = np.meshgrid(np.arange(x0, x1, spacing), np.concatenate([np.arange(off, 60, spacing), -np.arange(off, 60, spacing)]))
    return np.column_stack([x.ravel(), y.ravel()])


def _plan(trees, height=25.0, wet=lambda p: np.ones(len(p), bool), ground=FLAT, lat=HOBART, **kw):
    h = np.full(len(trees), height)
    return damp.plan(S, EAST, np.zeros(len(S)), wet, trees, h, h, ground, lat, **kw)


def test_only_wet_forest_and_rainforest_count():
    assert all(damp.wet_tasveg(c) for c in ("WOU", "WRE", "RMT", "RMS", "NAR"))
    assert not any(damp.wet_tasveg(c) for c in ("DOB", "MBS", "FAG", "SLS", "NBA", ""))
    assert damp.wet_evc("Wet Forest") and damp.wet_evc("Cool Temperate Rainforest/Damp Forest Mosaic")
    assert not damp.wet_evc("Dry Rainforest") and not damp.wet_evc("Grassy Dry Forest")
    shrubby, rain = "Wet Sclerophyll Forests (Shrubby sub-formation)", "Rainforests"
    assert damp.wet_svtm(Pct("x", "x", shrubby)) and damp.wet_svtm(Pct("x", "Cool Temperate Rainforests", rain))
    assert not damp.wet_svtm(Pct("x", "Dry Rainforests", rain)) and not damp.wet_svtm(Pct("x", "x", "Grasslands"))
    for bvg, wet in (("2a", True), ("8a", True), ("7a", False), ("8b", False), ("20a", False)):
        assert damp.wet_qld_re(RegionalEcosystem("7.3.10", bvg, "", "", "")) is wet


def test_the_maps_say_where_wet_forest_is():
    vmap = species.VegetationMap([species.Community(shapely.box(0, 0, 100, 100), "RMT"),
                                  species.Community(shapely.box(100, 0, 200, 100), "MBS")])
    assert vmap.wet_forest(np.array([[50.0, 50], [150, 50], [500, 50]])).tolist() == [True, False, False]


def test_an_open_road_gets_all_the_sun_and_the_shade_comes_from_the_sun_s_side():
    one, z, none = np.array([[0.0, 0.0]]), np.zeros(1), np.zeros((0, 2))
    assert damp.sunshine(one, z, none, np.zeros(0), np.zeros(0), FLAT, HOBART) == pytest.approx(1.0)
    row = np.column_stack([np.arange(-60.0, 61, 4), np.full(31, 8.0)])
    h = np.full(31, 25.0)
    north = damp.sunshine(one, z, row, h, h, FLAT, HOBART)[0]
    south = damp.sunshine(one, z, row * [1, -1], h, h, FLAT, HOBART)[0]
    assert north < 0.5 and south > 0.95
    assert damp.sunshine(one, z, row * [1, -1], h, h, FLAT, -HOBART)[0] == pytest.approx(north)  # the other hemisphere
    # A road under a steep south-facing slope is in its shadow; under a north-facing one, not.
    hill = damp.sunshine(one, z, none, np.zeros(0), np.zeros(0), lambda x, y: np.maximum(y, 0) * 1.5, HOBART)[0]
    assert hill < 0.35


def test_damp_where_wet_forest_shades_the_road_and_nowhere_else():
    doc = _plan(_trees(1000, 2000))
    (a, b), = doc["runs"]
    assert a == pytest.approx(1000, abs=60) and b == pytest.approx(2000, abs=60)
    assert a % 48 == b % 48 == 24  # so each change starts and stops where the textures start again
    assert _plan(np.zeros((0, 2)))["runs"] == []  # wet forest on the map, but open to the sun
    assert _plan(_trees(1000, 2000), wet=lambda p: np.zeros(len(p), bool))["runs"] == []  # dry forest
    assert _plan(_trees(1000, 1100))["runs"] == []  # too short to be more than its own ends
    joined = _plan(np.vstack([_trees(600, 1200), _trees(1290, 2000)]))["runs"]
    assert len(joined) == 1  # a short gap in the trees doesn't dry it


def test_the_whole_road_and_a_lap():
    assert _plan(_trees(-100, 3100))["runs"] == [[0.0, 3000.0]]
    doc = _plan(_trees(-100, 1500), closed=True)
    (a, b), = doc["runs"]
    assert a == 24.0 and doc["snap_m"] == pytest.approx(24.0)
    # A lap damp all round, where the damp texture doesn't come out whole: dry over the join.
    everywhere = _trees(-100, 3100)
    assert _plan(everywhere, closed=True)["runs"] == [[24.0, 2952.0]]


def test_a_tunnel_is_dry():
    roofed = (S >= 1300) & (S <= 1700)
    assert len(_plan(_trees(500, 2500), roofed=roofed)["runs"]) == 2


def test_grip_falls_in_small_steps():
    for key, steps in damp.STEPS.items():
        mu = [damp.DRY[key], *(m for _, m in steps)]
        assert all(0 < x - y <= 0.0601 for x, y in zip(mu, mu[1:]))
    dry = {s["KEY"]: float(s["FRICTION"]) for s in (*package.SURFACES, package.GRAVEL_SURFACE, package.DIRT_SURFACE)}
    assert all(dry[k] == v for k, v in damp.DRY.items())
    ini = package.surfaces_ini(gravel=True, damp_keys={"DAMPA", "MOISTB"})
    assert package.surface_keys(ini) == {"ROAD", "GRASS", "GRAVEL", "DAMPA", "MOISTB"}
    assert package.surface_keys(package.surfaces_ini()) == {"ROAD", "GRASS"}
    keys = package.SURFACE_KEYS
    assert not [(a, b) for a in keys for b in keys if a != b and a in b]
    assert all(validate.is_road_mesh(f"1{k}_000") for k in damp.KEYS)


def _road(name="1ROAD_000", material="road", tile=12.0, a=0, b=3000):
    rows = np.arange(a, b + 1.0)
    x, y = np.repeat(rows, 2), np.tile([3.0, -3.0], len(rows))
    pos = LocalFrame(0, 0, 0).to_ac(x, y, np.zeros(len(x)))
    uv = np.column_stack([np.tile([0.0, 1.0], len(rows)), x / tile])
    return mesh._mesh(name, material, pos, mesh._grid_triangles(len(rows), 2), uv)


@pytest.mark.parametrize("name,material,tile", [("1ROAD_000", "road", 12.0), ("1GRAVEL_003", "gravel_narrow", 24.0),
                                                ("1DIRT_001", "dirt", 24.0)])
def test_the_road_is_split_without_changing_its_shape(name, material, tile):
    whole = _road(name, material, tile)
    doc = {"runs": [[936.0, 1992.0]], "snap_m": 24.0}
    parts, mats = damp.split_road([whole], doc, S, EAST, LocalFrame(0, 0, 0))
    assert sum(len(p.triangles) for p in parts) == len(whole.triangles)
    assert len({p.name for p in parts}) == len(parts)
    key = name[1:].split("_")[0]
    steps = [k for k, _ in damp.STEPS[key]]
    grip = dict(damp.STEPS[key]) | {key: damp.DRY[key]}
    at = {}
    for p in parts:
        k = p.name[1:].split("_")[0]
        for x in p.positions[p.triangles].mean(axis=1)[:, 0]:
            at[round(float(x), 1)] = grip[k]
    mu = np.array([at[x] for x in sorted(at)])
    assert np.abs(np.diff(mu)).max() <= 0.0601  # never two steps at once
    assert mu[0] == mu[-1] == damp.DRY[key] and mu[len(mu) // 2] == grip[steps[-1]]
    assert set(mats) == {material + x for x in damp.SUFFIX.values()}
    # Along a change its half of the texture runs once, start to end; the dashes stay where they were.
    for p in parts:
        if p.material.endswith("_ends"):
            start, half = (912.0, 0.0) if p.positions[:, 0].mean() < 1500 else (1968.0, 0.5)
            assert np.allclose(p.uvs[:, 1], half + (p.positions[:, 0] - start) / 96.0, atol=1e-4)
        elif p.material.endswith("_damp"):
            assert np.allclose(p.uvs[:, 1], p.positions[:, 0] / 48.0, atol=1e-3)


def test_side_roads_follow_the_route_and_tunnels_kerbs_and_bridges_stay_dry():
    doc = {"runs": [[936.0, 1992.0]], "snap_m": 24.0}
    side = [_road("1ROAD_J002", a=1200, b=1230), _road("1ROAD_J000", a=100, b=130)]
    kept = [_road("1ROAD_X001", a=1200, b=1230), _road("1ROAD_TN004", a=1300, b=1330),
            _road("1ROAD_BK0L", "kerb", a=1200, b=1230), _road("1GRASS_V010L", "grass", a=1200, b=1230)]
    parts, _ = damp.split_road(side + kept, doc, S, EAST, LocalFrame(0, 0, 0))
    assert [p.name for p in parts] == ["1DAMPC_J002", "1ROAD_J000", *(m.name for m in kept)]
    assert isinstance(parts[0], Mesh) and parts[0].material == "road_damp"


@pytest.mark.parametrize("road", ["road_marked", "gravel_road_narrow"])
def test_the_textures_join_up(road):
    full, ends = (np.asarray(textures.LIBRARY[f"{road}_damp{x}"](), float) for x in ("", "_ends"))
    assert full.shape == (2048, 512, 3) and ends.shape == (4096, 512, 3)
    start, end = ends[:2048], ends[2048:]
    dry = np.asarray(textures.LIBRARY[road]().resize((512, 1024 if "gravel" in road else 512)), float)
    assert full.mean() < 0.8 * dry.mean()
    for half in (start[:40], end[-40:]):
        assert half.mean() == pytest.approx(dry.mean(), rel=0.06)
    for half in (start[-40:], end[:40]):
        assert half.mean() == pytest.approx(full.mean(), rel=0.1)
    # The damp texture and the change's meet mid-pattern, row for row, with no step in it.
    for a, b in ((full[0], start[-1]), (full[-1], end[0]), (full[0], full[-1])):
        assert np.abs(a.mean(axis=-1) - b.mean(axis=-1)).mean() < 8 and a.mean() == pytest.approx(b.mean(), rel=0.03)
    # The damp dries out along the whole change, never within a couple of metres across the whole road.
    metres = ends[np.arange(96 * 42) * len(ends) // (96 * 42)].reshape(96, -1).mean(axis=1)
    assert np.abs(metres[2:] - metres[:-2]).max() < 0.12 * dry.mean()
    # The texture repeats, so its first and last rows blend: both must be dry, or a dark line crosses the road.
    assert ends[0].mean() == pytest.approx(ends[-1].mean(), rel=0.06)


def test_the_ai_slows_on_top_of_its_other_hints():
    assert damp.pace("ROAD") == pytest.approx(0.915, abs=0.001) and damp.pace("GRAVEL") > damp.pace("ROAD")
    out = damp.slower([(0.2, 0.4, 0.8), (0.9, 1.0, 0.0)], [(0.3, 0.6, 0.9)])
    assert out == [(0.2, 0.3, 0.8), (0.3, 0.4, 0.72), (0.4, 0.6, 0.9), (0.9, 1.0, 0.0)]
    doc = {"runs": [[936.0, 1992.0]], "snap_m": 24.0}
    runs = damp.ai_runs(doc, lambda d: np.where(d < 1500, "ROAD", "GRAVEL"), 3000.0)
    assert [r[2] for r in runs] == [damp.pace("ROAD"), damp.pace("GRAVEL")]
    assert runs[0][0] == 892.0 and runs[0][1] == runs[1][0] == 1500.0


def test_each_layout_comes_damp_and_dry():
    keys = [damp.layout_key(k, c) for k in ("forward", "reverse") for c in (damp.DAMP, damp.DRY_ROAD)]
    assert keys == ["forward", "forward_dry", "reverse", "reverse_dry"] and all(len(k) <= 15 for k in keys)
    assert [damp.layout_key("", c) for c in ("", damp.DAMP, damp.DRY_ROAD)] == ["", "damp", "dry"]
    both, one = {"forward": 1, "reverse": 2}, {"main": 3}
    assert [damp.by_layout(both, k) for k in keys] == [1, 1, 2, 2]
    assert damp.by_layout(one, "damp") == damp.by_layout(one, "dry") == damp.by_layout(one, "main") == 3
    assert damp.by_layout({}, "dry") is None
