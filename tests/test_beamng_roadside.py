"""Houses and trees along a level's side roads further out than the track's own (`core.beamng.roadside`)."""

import json
from dataclasses import replace

import numpy as np
import pytest
import shapely
from mapcreator.core import buildings, combined, reach
from mapcreator.core.beamng import ground, roadside
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline import beamng_roadside
from mapcreator.providers.base import OSM_BUILDING_HEIGHTS, Attribution

ROUTE = shapely.LineString([(0, 0), (0, 1000)])
SIDE = np.array([(0, 500), (4000, 500)])
INSIDE = shapely.box(-2000, -2000, 5000, 3000)


def strip():
    return roadside.strips([SIDE], [ROUTE], INSIDE)


def test_a_side_road_has_more_beside_it_from_where_the_track_s_own_ends():
    got = strip()
    assert got.length == pytest.approx(roadside.OUT_M - reach.SCENERY_M, abs=1)
    assert got.bounds == pytest.approx((reach.SCENERY_M, 500, roadside.OUT_M, 500), abs=0.5)
    assert roadside.strips([], [ROUTE], INSIDE).is_empty and roadside.squares(roadside.strips([], [ROUTE], INSIDE), [ROUTE]) == []
    assert roadside.strips([SIDE], [ROUTE], shapely.box(-2000, -2000, 1000, 3000)).bounds[2] == 1000  # not over the level's edge


def test_a_map_is_asked_for_squares_the_nearest_first_that_hold_all_that_s_beside():
    far, boxes = (np.array(some) for some in zip(*roadside.squares(strip(), [ROUTE])))
    assert (np.diff(far) >= 0).all() and far == pytest.approx(shapely.distance(ROUTE, shapely.box(*boxes.T)))
    assert shapely.union_all(shapely.box(*boxes.T)).contains(strip().buffer(roadside.HOUSES_M))


def land(size=1024, cell=4.0):
    grid = ground.Grid(-1000.0, -1500.0, cell, size)
    x, _ = grid.points()
    names = ["terrain", "terrain_canopy", "terrain_forest", "terrain_street"]
    # Forest on the route's one side and open ground on its other; further out trees, then a town.
    layers = np.where(x < 0, 2, np.where(x < 700, 0, np.where(x < 1000, 1, 3)))
    return grid, layers.astype(np.uint8), names


def known(rng, each=((-600, 0, 60.0, "tall"), (0, 600, 5.0, "small"))):
    some = [(kind, np.column_stack([rng.uniform(a, b, n := int((b - a) * 1000 / 1e4 * per_ha)), rng.uniform(0, 1000, n), np.full(n, 7.0)]))
            for a, b, per_ha, kind in each]
    pos = np.concatenate([p for _, p in some])
    return {"kind": np.concatenate([np.full(len(p), k) for k, p in some]), "pos": pos, "angle": np.zeros(len(pos)), "size": np.full(len(pos), 1.5)}


def test_trees_stand_there_as_close_as_on_the_track_s_own_ground_of_that_kind():
    rng = np.random.default_rng(1)
    grid, layers, names = land()
    off = shapely.buffer(shapely.LineString(SIDE), 4.5)
    got = roadside.trees(strip(), [ROUTE], off, grid, layers, names, known(rng), rng)
    p = got["pos"]
    assert (np.abs(p[:, 1] - 500) > 4.5).all() and (np.abs(p[:, 1] - 500) <= roadside.TREES_M).all()
    assert (p[:, 0] > reach.SCENERY_M - roadside.TREES_M).all() and (got["size"] == 1.5).all()
    wide = 2 * (roadside.TREES_M - 4.5)
    trees, town = p[:, 0] < 1000, p[:, 0] >= 1000
    on_canopy = trees & (p[:, 0] >= 700)
    assert on_canopy.sum() / (300 * wide / 1e4) == pytest.approx(60 * 600_000 / shapely.area(shapely.buffer(ROUTE, 600)) * 2, rel=0.5)
    assert set(got["kind"][on_canopy]) == {"tall"} and set(got["kind"][town]) == {"small"}  # a town's are its gardens'
    assert 0 < town.sum() / 500 < on_canopy.sum() / 300 / 4


def test_too_many_trees_are_the_nearest_ones(monkeypatch):
    monkeypatch.setattr(roadside, "MOST_TREES", 40)
    rng = np.random.default_rng(1)
    grid, layers, names = land()
    got = roadside.trees(strip(), [ROUTE], shapely.Polygon(), grid, layers, names, known(rng), rng)
    assert len(got["pos"]) == 40 == len(got["kind"]) and got["pos"][:, 0].max() < 900


def test_no_trees_where_the_track_has_none():
    grid, layers, names = land()
    none = {k: v[:0] for k, v in known(np.random.default_rng(1)).items()}
    assert len(roadside.trees(strip(), [ROUTE], shapely.Polygon(), grid, layers, names, none, np.random.default_rng(1))["pos"]) == 0


FRAME = LocalFrame(500_000.0, 5_000_000.0, 30.0)
OURS = Attribution("Houses", "A council", "CC BY 4.0", "https://example.org/by")


class Here:
    def transform(self, x, y):
        return x, y


class Region:
    buildings_attribution, buildings_credits, houses, mirrored = OURS, {}, None, False

    def to_lonlat(self):
        return Here()

    def __init__(self, polys, fails=False):
        self.at, self.asked, self.fails = [buildings.Building(shapely.transform(p, lambda xy: xy + (FRAME.e0, FRAME.n0))) for p in polys], [], fails

    def building_records(self, box, settings):
        self.asked.append(box)
        if self.fails:
            raise OSError("no answer")
        return [replace(b) for b in self.at if b.poly.intersects(shapely.box(*box))]


def houses(region, tmp_path):
    monkey = pytest.MonkeyPatch()
    monkey.setattr(beamng_roadside.scenery_stage, "_solar_share", lambda region, xy: 0.0)
    monkey.setattr(roadside, "SQUARE_M", 1000.0)
    try:
        return beamng_roadside.houses(region, None, FRAME, [ROUTE], strip(), shapely.buffer(shapely.LineString(SIDE), 4), lambda xy: xy[:, 0] / 100, tmp_path)
    finally:
        monkey.undo()


def test_houses_stand_along_it_once_each_and_none_of_the_track_s_own(tmp_path):
    def house(x, y):
        return shapely.box(x, y, x + 14, y + 10)

    region = Region([house(300, 520), house(593, 520), house(800, 520), house(995, 520), house(1200, 470), house(1200, 495), house(1200, 700)])
    got = houses(region, tmp_path)
    assert len(region.asked) > 1  # and the one across the edge of two squares is there once
    x = sorted(round(b.poly.centroid.x - FRAME.e0) for b in got.chosen)
    assert x == [807, 1002, 1207]
    walls = np.concatenate([m.positions for m in got.scene.meshes if m.name.startswith("BUILDING_WALL")])
    assert walls[:, 0].min() == pytest.approx(800, abs=1) and walls[walls[:, 0] < 900, 1].min() == pytest.approx(8 - buildings.SINK_M, abs=0.1)
    assert {m.material for m in got.scene.meshes if m.renderable} <= set(got.scene.materials)
    assert {m.texture for m in got.scene.materials.values()} == set(got.scene.textures)
    assert got.credits(region) == [OURS] and not got.listed(tmp_path, region)  # none of it is OpenStreetMap's
    got.chosen[0].osm = True
    assert got.credits(region) == [OURS, OSM_BUILDING_HEIGHTS] and got.listed(tmp_path, region)
    assert json.loads((tmp_path / "combined_buildings.geojson").read_text())["license"] == combined.LICENCE


def test_no_more_is_asked_for_once_there_are_enough_nearer_ones(tmp_path, monkeypatch):
    monkeypatch.setattr(roadside, "MOST_HOUSES", 2)
    region = Region([shapely.box(x, 520, x + 14, 530) for x in (700, 750, 800, 1200)])
    got = houses(region, tmp_path)
    assert [round(b.poly.centroid.x - FRAME.e0) for b in got.chosen] == [707, 757] and all(box[0] < FRAME.e0 + 1000 for box in region.asked)


def test_a_level_does_without_them_where_the_map_doesn_t_answer(tmp_path):
    region = Region([shapely.box(800, 520, 814, 530)], fails=True)
    got = houses(region, tmp_path)
    assert not got.chosen and not got.scene.meshes and len(region.asked) == 1
