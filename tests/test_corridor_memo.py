"""One read of each vegetation map's corridor per build (`providers.corridor_memo`): the mesh stage's ground classes
and the scenery stage's trees share it, and each gets exactly what its own read used to give it."""

import csv
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin

from mapcreator import regions
from mapcreator.core import landcover, reach, species
from mapcreator.pipeline.runner import run_stages
from mapcreator.providers import corridor_memo
from mapcreator.providers.dcceew import nvis
from mapcreator.providers.esa import worldcover
from mapcreator.providers.nsw import svtm
from mapcreator.providers.tas_list import land_use, tasveg

MGA56 = 28356
TREES_M = reach.SCENERY_M + 10  # the scenery stage's reach for the vegetation map


# -- The memo ---------------------------------------------------------------------------------------------------------

def test_two_callers_share_one_load():
    calls = []
    first = corridor_memo.shared(("k",), lambda: calls.append(1) or object())
    assert corridor_memo.shared(("k",), lambda: calls.append(1) or object()) is first
    assert len(calls) == 1
    assert corridor_memo.shared(("other",), lambda: calls.append(1) or object()) is not first


def test_two_threads_load_once_and_neither_sees_a_half_loaded_reader():
    calls, started = [], threading.Event()

    def load():
        calls.append(1)
        reader = SimpleNamespace(cells=None)
        started.set()
        time.sleep(0.2)  # the other thread asks while this one is still loading
        reader.cells = np.ones(3)
        return reader

    got = [None, None]

    def ask(i):
        if i:
            started.wait(5)
        got[i] = corridor_memo.shared(("slow",), load)

    threads = [threading.Thread(target=ask, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(calls) == 1
    assert got[0] is got[1] and got[1].cells is not None


def test_a_failed_load_is_tried_again():
    def broken():
        raise OSError("mirror unreadable")

    with pytest.raises(OSError):
        corridor_memo.shared(("k",), broken)
    assert corridor_memo.shared(("k",), lambda: 5) == 5


def test_the_memo_is_bounded():
    for i in range(corridor_memo.MAX_ENTRIES + 5):
        corridor_memo.shared(("k", i), lambda: i)
    assert corridor_memo.held() == corridor_memo.MAX_ENTRIES
    calls = []
    corridor_memo.shared(("k", 0), lambda: calls.append(1))  # the oldest went first
    assert calls == [1]


def test_a_build_keeps_nothing_for_the_next():
    loads = []

    def stage(job, settings, work):
        corridor_memo.shared(("veg",), lambda: loads.append(1) or "map")
        return {}

    def later(job, settings, work):
        held.append(corridor_memo.held())
        return {}

    held = []
    stages = {"mesh": stage, "scenery": stage, "track": later}
    run_stages(stages, list(stages), None, None, None)
    assert loads == [1]  # the pair shared one load
    assert held == [0]  # dropped once the pair finished
    run_stages(stages, list(stages), None, None, None)
    assert loads == [1, 1]  # the next build loads its own
    assert corridor_memo.held() == 0


def test_the_corridor_key_is_the_centreline():
    xy = np.array([[0.0, 0.0], [10.0, 5.0]])
    assert corridor_memo.corridor_key(xy) == corridor_memo.corridor_key(xy.copy().astype(np.float32).astype(float))
    assert corridor_memo.corridor_key(xy) != corridor_memo.corridor_key(xy + 0.5)


# -- Synthetic mirrors: SVTM over several blocks, with cleared land and the border; NVIS round it ---------------------

PCTS = [(0, "Not classified", "Not classified", "Not classified"),
        (3154, "Northern Melaleuca quinquenervia Swamp Forest", "Coastal Swamp Forests", "Forested Wetlands"),
        (1083, "Blue Mountains Heath", "Sydney Montane Heaths", "Heathlands"),
        (1000, "Liverpool Plains grassland mainly on basaltic black earth soils", "Western Slopes Grasslands",
         "Grasslands"),
        (405, "Narrow-leaved Ironbark - White Cypress Pine - Buloke tall open forest", "Western Slopes Dry Sclerophyll "
              "Forests", "Dry Sclerophyll Forests (Shrubby sub-formation)")]


def _patches(rng, shape, values, cell):
    """Blocky patches of `values`, `cell` cells a side."""
    coarse = rng.choice(values, size=(shape[0] // cell + 1, shape[1] // cell + 1))
    return np.kron(coarse, np.ones((cell, cell), dtype=coarse.dtype))[:shape[0], :shape[1]]


@pytest.fixture
def mirrors(tmp_path):
    """A 7 km square of SVTM (5 m) round a point near Sydney, in patches of the PCTs, cleared land and, along the
    north, outside NSW; and NVIS (100 m) 60 km square round it, in patches of subgroups."""
    rng = np.random.default_rng(7)
    centre = np.array([320_000.0, 6_220_000.0])
    ex, ny = Transformer.from_crs(MGA56, svtm.EPSG, always_xy=True).transform(*centre)
    cells = _patches(rng, (1400, 1400), np.array([0, 0, 3154, 1083, 1000, 405], dtype=np.uint16), 37)
    cells[:150] = svtm.NO_DATA
    path = tmp_path / "svtm.tif"
    with rasterio.open(path, "w", driver="GTiff", width=1400, height=1400, count=1, dtype="uint16", crs="EPSG:3308",
                       nodata=svtm.NO_DATA, transform=from_origin(ex - 3500, ny + 3500, 5, 5)) as dst:
        dst.write(cells, 1)
    with open(tmp_path / "svtm.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["PCTID", "PCTName", "vegClass", "vegForm"])
        w.writerows(PCTS)
    nx, nyy = Transformer.from_crs(MGA56, nvis.EPSG, always_xy=True).transform(*centre)
    groups = _patches(rng, (600, 600), np.array([3, 5, 9, 19, 22, 25, 28, 98, 99], dtype=np.uint8), 6)
    npath = tmp_path / "mvs.tif"
    # A little off the corridor's box on the west, so a read there runs past the raster's edge.
    with rasterio.open(npath, "w", driver="GTiff", width=600, height=600, count=1, dtype="uint8",
                       crs=f"EPSG:{nvis.EPSG}", transform=from_origin(nx - 1500, nyy + 30_000, 100, 100)) as dst:
        dst.write(groups, 1)
    s = np.linspace(0, 1, 60)
    line = np.column_stack([centre[0] - 2500 + 5000 * s, centre[1] - 1500 + 2600 * s + 600 * np.sin(6 * s)])
    return SimpleNamespace(svtm=str(path), nvis=str(npath), line=line, centre=centre)


def _pts(line, rng, reach_m, n=4000):
    """Points scattered within `reach_m` of the line."""
    corridor = shapely.LineString(line).buffer(reach_m)
    w, s, e, n_ = corridor.bounds
    xy = np.column_stack([rng.uniform(w, e, n * 3), rng.uniform(s, n_, n * 3)])
    return xy[shapely.contains_xy(corridor, xy[:, 0], xy[:, 1])][:n]


def test_an_svtm_subset_is_what_its_own_read_gives(mirrors):
    big = svtm.Svtm(mirrors.svtm, MGA56)
    big.load_corridor(mirrors.line, reach.GROUND_M, halo_m=species.SVTM_NEAREST_M)
    for reach_m, halo_m in ((TREES_M, species.SVTM_NEAREST_M), (reach.GROUND_M, 0.0), (60.0, 30.0)):
        own = svtm.Svtm(mirrors.svtm, MGA56)
        own.load_corridor(mirrors.line, reach_m, halo_m=halo_m)
        cut = big.subset(mirrors.line, reach_m, halo_m)
        assert list(cut.blocks) == list(own.blocks) and cut.halo == own.halo
        for key in own.blocks:
            assert np.array_equal(cut.blocks[key], own.blocks[key])
    assert len(big.blocks) > 1
    with pytest.raises(ValueError):
        big.subset(mirrors.line, reach.GROUND_M + 3000)


def test_an_nvis_subset_is_what_its_own_read_gives(mirrors):
    big = nvis.Nvis(mirrors.nvis, MGA56)
    big.load_corridor(mirrors.line, landcover.REGION_M)
    for reach_m in (TREES_M, reach.GROUND_M, 5_000.0, landcover.REGION_M):
        own = nvis.Nvis(mirrors.nvis, MGA56)
        own.load_corridor(mirrors.line, reach_m)
        cut = big.subset(mirrors.line, reach_m)
        assert cut.cells.shape == own.cells.shape and np.array_equal(cut.cells, own.cells)
        assert cut._transform == own._transform
    assert (big.cells == nvis.NO_DATA).any()  # the read ran past the raster, as a boundless read fills it


class _Cover:
    """WorldCover without the network: tree cover in stripes."""

    def __init__(self, *a, **k):
        pass

    def load_corridor(self, *a, **k):
        pass

    def classes(self, x, y):
        return np.where((np.asarray(x) // 300) % 2 == 0, 10, 30).astype(np.int32)


def _old_vegetation(settings, line, reach_m):
    """The trees' map as the scenery stage read it before the reads were shared."""
    n = nvis.Nvis(settings.nvis_source, MGA56)
    n.load_corridor(line, reach_m)
    nvis_map = species.NvisMap(n, attributions=(nvis.ATTRIBUTION,))
    s = svtm.Svtm(settings.svtm_source, MGA56)
    s.load_corridor(line, reach_m, halo_m=species.SVTM_NEAREST_M)
    return species.SvtmMap(s, nvis_map, attributions=(svtm.ATTRIBUTION,))


def test_the_stages_read_each_map_once_and_get_what_they_got_before(mirrors, monkeypatch):
    monkeypatch.setattr(worldcover, "WorldCover", _Cover)
    settings = SimpleNamespace(nvis_source=mirrors.nvis, svtm_source=mirrors.svtm, evc_source="", clum_source="",
                               cache_dir=None)
    old_trees = _old_vegetation(settings, mirrors.line, TREES_M)  # before counting: a plain read

    reads = {"svtm": 0, "nvis": 0}
    for name, cls in (("svtm", svtm.Svtm), ("nvis", nvis.Nvis)):
        def counted(self, *a, _real=cls.load_corridor, _name=name, **k):
            reads[_name] += 1
            time.sleep(0.05)  # widen the window in which the other thread could read too
            return _real(self, *a, **k)
        monkeypatch.setattr(cls, "load_corridor", counted)

    region = regions.australia(56)
    out = {}

    def trees():
        out["trees"] = region.vegetation(mirrors.line, TREES_M, settings)

    def ground():
        out["ground"] = region.grass(mirrors.line, reach.GROUND_M, settings,
                                     elevation=lambda x, y: np.full(len(x), 300.0))

    threads = [threading.Thread(target=trees), threading.Thread(target=ground)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert reads == {"svtm": 1, "nvis": 1}

    new_trees = out["trees"]
    rng = np.random.default_rng(3)
    xy = _pts(mirrors.line, rng, reach.SCENERY_M)
    height = rng.uniform(5, 30, len(xy))
    assert len(new_trees) == len(old_trees)
    assert np.array_equal(new_trees.at(xy), old_trees.at(xy))
    assert np.array_equal(new_trees.families(xy, height), old_trees.families(xy, height))
    assert new_trees.attributions == old_trees.attributions

    # The ground's classes as the mesh stage read them before: SVTM at its reach with no halo, NVIS round the region.
    monkeypatch.undo()
    monkeypatch.setattr(worldcover, "WorldCover", _Cover)
    corridor_memo.clear()
    old_s = svtm.Svtm(mirrors.svtm, MGA56)
    old_s.load_corridor(mirrors.line, reach.GROUND_M)
    old_n = nvis.Nvis(mirrors.nvis, MGA56)
    old_n.load_corridor(mirrors.line, landcover.REGION_M)
    pts = _pts(mirrors.line, rng, reach.GROUND_M)
    new_s = regions._svtm_corridor(mirrors.svtm, MGA56, mirrors.line, reach.GROUND_M)
    new_n = regions._nvis_corridor(mirrors.nvis, MGA56, mirrors.line, landcover.REGION_M)
    assert np.array_equal(new_s.pcts(pts[:, 0], pts[:, 1]), old_s.pcts(pts[:, 0], pts[:, 1]))
    assert np.array_equal(new_n.subgroups(pts[:, 0], pts[:, 1]), old_n.subgroups(pts[:, 0], pts[:, 1]))
    assert len(out["ground"]) and out["ground"].attributions == regions._mainland_grass(MGA56)(
        mirrors.line, reach.GROUND_M, settings, elevation=lambda x, y: np.full(len(x), 300.0)).attributions


def test_a_stage_on_its_own_reads_for_itself(mirrors):
    settings = SimpleNamespace(nvis_source=mirrors.nvis, svtm_source=mirrors.svtm)
    old = _old_vegetation(settings, mirrors.line, TREES_M)
    new = regions.australia(56).vegetation(mirrors.line, TREES_M, settings)
    xy = _pts(mirrors.line, np.random.default_rng(5), reach.SCENERY_M)
    assert len(new) == len(old) and np.array_equal(new.families(xy, np.full(len(xy), 12.0)),
                                                   old.families(xy, np.full(len(xy), 12.0)))


# -- TASVEG: one query a build, the trees' part filtered from it ------------------------------------------------------

def _ring(poly):
    return [list(map(float, c)) for c in shapely.orient_polygons(poly, exterior_cw=True).exterior.coords]


def _server(polygons):
    """A stand-in for theLIST: the features (in OBJECTID order) whose polygons touch the query polygon."""
    def fetch(geometry, settings):
        rings = geometry["rings"]
        area = shapely.Polygon(rings[0], rings[1:])
        return [{"attributes": {"OBJECTID": oid, "VEGCODE": code}, "geometry": {"rings": [_ring(p)]}}
                for oid, (p, code) in enumerate(polygons, start=1) if area.intersects(p)]
    return fetch


@pytest.fixture
def tas_polygons():
    """A 40 km road (three query pieces) and polygons across its corridor: some well inside the trees' reach, some
    only between the trees' 610 m and the ground's 710 m, some past both, and long ones spanning pieces."""
    rng = np.random.default_rng(11)
    s = np.linspace(0, 40_000, 400)
    line = np.column_stack([500_000 + s, 5_200_000 + 300 * np.sin(s / 3000)])
    polys = []
    for x in np.arange(500_000, 540_000, 700):
        for off in (0, 400, 640, 700, 760, 900, -650, -720):
            y = 5_200_000 + 300 * np.sin((x - 500_000) / 3000) + off
            polys.append((shapely.box(x, y - 20, x + rng.uniform(100, 600), y + 20), "DOB" if off < 650 else "FAL"))
    polys.append((shapely.box(510_000, 5_200_000 + 615, 530_000, 5_200_000 + 700), "WOU"))  # spans pieces
    return line, polys


def test_tasveg_asks_once_a_build_and_the_trees_get_their_own_querys_polygons(tas_polygons, tmp_path, monkeypatch):
    line, polys = tas_polygons
    fetch = _server(polys)
    calls = []

    def counted(geometry, settings):
        calls.append(geometry["rings"][0][0])
        time.sleep(0.02)
        return fetch(geometry, settings)

    monkeypatch.setattr(land_use, "_page", lambda *a: {"features": []})  # no paddocks: the ground asks for them too
    settings = SimpleNamespace(cache_dir=tmp_path / "cache", user_agent="test")
    # The old way: each stage queries its own reach.
    monkeypatch.setattr(tasveg, "_fetch", fetch)
    old_trees = tasveg.communities(line, TREES_M, SimpleNamespace(cache_dir=tmp_path / "old", user_agent="test"))
    old_ground = tasveg.communities(line, reach.GROUND_M,
                                    SimpleNamespace(cache_dir=tmp_path / "old", user_agent="test"))
    assert len(old_trees) < len(old_ground)  # some polygons are only in the ground's reach

    monkeypatch.setattr(tasveg, "_fetch", counted)
    out = {}
    threads = [threading.Thread(target=lambda: out.update(trees=regions.TASMANIA.vegetation(line, TREES_M, settings))),
               threading.Thread(target=lambda: out.update(ground=regions.TASMANIA.grass(line, reach.GROUND_M,
                                                                                        settings)))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    pieces = len(tasveg._pieces(line, reach.GROUND_M))
    assert pieces == 3 and len(calls) == pieces  # each piece asked for once, by one stage
    assert len(list((tmp_path / "cache" / "tasveg").glob("*.json"))) == pieces  # and one cache entry each

    def same(a, b):
        return [(c.code, c.polygon.wkb) for c in a] == [(c.code, c.polygon.wkb) for c in b]

    assert same(out["trees"].communities, old_trees)
    assert [g.wkb for g, _ in out["ground"].areas] == [c.polygon.wkb for c in old_ground]

    # From the cache alone, in a later build, the trees still get the same polygons.
    corridor_memo.clear()
    monkeypatch.setattr(tasveg, "_fetch", lambda *a: pytest.fail("asked theLIST with the answer cached"))
    assert same(tasveg.communities(line, TREES_M, settings, query_m=reach.GROUND_M), old_trees)
    assert same(tasveg.communities(line, reach.GROUND_M, settings, query_m=reach.GROUND_M), old_ground)
