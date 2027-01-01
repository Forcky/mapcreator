"""A finished track as a BeamNG.drive level (`docs/beamng.md`): the files it's written in, and that they agree."""

import collections
import dataclasses
import io
import itertools
import json
import math
import os
import re
import shutil
import struct
import types
import zipfile
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
import shapely
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from test_circuit import E0, N0, ROUND_THE_BLOCK, SIDE, STREET, block, built, made_up_region, osm, town  # noqa: F401 - `built` is a fixture

from mapcreator import config, regions
from mapcreator.core import (buildings, canopies, car_parks, damp, decks, far_ground, fences, gates, grass, grassfx, parking, playgrounds, reach,
                             scenery, signals, signs, snow, sports_grounds, street_lights, textures, treefx,
                             validate)
from mapcreator.core.beamng import beds, bus_routes, check, dds, drift_zones, escape, formats, freeroam, from_ac, ground, guard_rails, loose, narrows, openings, plants, races, rally, road_app, runaway, seasons, side_bridges, side_lines, street_names, timed_runs, traffic_lights, turn_over, water
from mapcreator.core import roadside as roadside_core
from mapcreator.core.road_rules import AUSTRALIA
from mapcreator.core.scene import LocalFrame, Material, Mesh, Scene
from mapcreator.core.turn_over import track as turn_track_over
from mapcreator.job import Job, Season, Waypoint
from mapcreator.pipeline import beamng_level, beamng_pictures, beamng_track, mesh_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.ga.dem_5m import NationalElevation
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
    for span, cell in ((6000, 2), (9000, 4), (30_000, 8), (60_000, 16)):
        longer = ground.fitting(np.array([[0.0, 0], [span, 100]]))
        assert (longer.cell, longer.size) == (cell, 4096)
        assert longer.inside(np.array([[0.0, 0], [span, 100]])).all()
    with pytest.raises(ValueError):
        ground.fitting(np.array([[0.0, 0], [66_000, 0]]))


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
    # That's a bank half a metre over the road. It never comes up through it, and is lowered no more than that takes.
    road = np.array([[[-5.0, -100, 10.25], [5, -100, 10.75], [5, 100, 10.75]], [[-5, -100, 10.25], [5, 100, 10.75], [-5, 100, 10.25]]])
    under_it = ground.sunk(grid, z, road, np.full(2, 0.02), np.zeros((256, 256), bool))
    assert (under_it[:, np.abs(x[0]) <= 5] < laid[:, np.abs(x[0]) <= 5]).all() and np.allclose(under_it[60, np.abs(x[60]) == 6], z[60, np.abs(x[60]) == 6], atol=0.01)
    # Where only the height data has it, it starts level with the road.
    bank = ground.heights(grid, data + 1, np.full_like(data, np.nan), laid, np.full_like(data, np.nan))
    assert np.allclose(bank[60, np.abs(x[60]) == 6], (10.5 + 0.05 * x[60])[np.abs(x[60]) == 6], atol=1e-4)
    assert np.allclose((z - data)[60, np.abs(x[60]) > 100], 0, atol=1e-4)  # the height data's


def test_there_s_no_hollow_beside_a_road_that_falls_towards_its_edge():
    """Inside a corner of Queen Street in Auckland the ground was carried on down from the slope of a kerb, and a wheel fell 40 cm."""
    grid = ground.Grid(-32, -32, 1.0, 64)
    x, _ = grid.points()
    level_, none = np.full((64, 64), 10.0, np.float32), np.full((64, 64), np.nan)
    laid = np.where(x < 0, 10 - 0.4 * (x + 4), np.nan)  # it comes down to 8.8 m at its edge
    assert (ground.heights(grid, level_, level_, laid, none)[:, x[0] >= 0] == 10).all()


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


def test_a_beach_goes_down_into_the_water_as_the_track_s_own_ground_does():
    """The sea's surface goes on under the beach in squares of 16 m or so. At Slapton in Devon each was dug out of it, a step of up to 2 m."""
    grid = ground.Grid(0, 0, 2.0, 64)
    slope = np.broadcast_to(3 - 0.1 * np.arange(64.0), (64, 64)).astype(np.float32)  # level with the water at post 30
    water, none = np.full((64, 64), np.nan), np.full((64, 64), np.nan)
    for row in range(0, 64, 8):
        water[row:row + 8, 16 + row % 16:] = 0.0  # in from post 16 or 24
    z = ground.heights(grid, slope, slope, none, water)
    assert np.allclose(z[:, :30], slope[:, :30]) and np.ptp(z, axis=0).max() < 1e-6 and np.diff(z, axis=1).min() > -0.65
    assert (z[:, 31:] <= -ground.WATER_BED[1]).all()
    far = ground.heights(grid, slope, none, none, water)  # past the track's own ground the water's outline is all there is to go by
    assert (far[0, 16:] < 0).all()


def hills(grid, high=3.0, long=37.0):
    x, y = grid.points()
    return (high * np.sin(x / long) * np.cos(y / long)).astype(np.float32)


def test_coarse_ground_goes_down_only_where_something_lies_too_low_over_it():
    grid = ground.Grid(-512, -512, 8.0, 128)
    z = hills(grid)
    # A road over the hills, level across and following them along its middle every 5 m: in places under the ground.
    y = np.arange(-300, 301, 5.0)
    mid = 3 * np.sin(0 / 37) * np.cos(y / 37) + 0.05 * np.cos(y / 5)
    left, right = np.column_stack([np.full(len(y), -4), y, mid]), np.column_stack([np.full(len(y), 4), y, mid])
    road = np.concatenate([np.stack([left[:-1], right[:-1], right[1:]], 1), np.stack([left[:-1], right[1:], left[1:]], 1)])
    none = np.zeros((128, 128), bool)
    low = ground.sunk(grid, z, road, np.full(len(road), 0.15), none)
    assert (low <= z).all() and (low < z - 0.05).any()
    gap = ground.along_edges(road, 0.5)
    gap = gap[:, 2] - grid.height(low, gap)
    assert gap.min() > 0.14
    assert np.array_equal(low[:, :60], z[:, :60])  # nothing lies there
    holes = ground.squares(grid, road)
    assert np.array_equal(ground.sunk(grid, z, road, np.full(len(road), 0.15), holes), z)  # no ground there to come through


def test_a_triangle_smaller_than_a_square_is_found_and_so_is_the_inside_of_a_big_one():
    grid = ground.Grid(0, 0, 10.0, 16)
    small = np.array([[[33, 41, 0], [35, 41, 0], [35, 43, 0]]], float)
    assert np.argwhere(ground.squares(grid, small)).tolist() == [[4, 3]]
    big = np.array([[[1, 1, 0], [149, 1, 0], [1, 149, 0]]], float)
    assert ground.squares(grid, big)[:7, :7].all()
    assert not ground.squares(grid, np.zeros((0, 3, 3))).any()


def test_ground_under_a_bridge_is_the_ground_and_not_its_deck():
    built_, laid = np.zeros((4, 4), np.float32), np.full((4, 4), 0.1, np.float32)
    laid[1], built_[3] = 6.0, np.nan
    got = ground.under_decks(laid, built_)
    assert np.isnan(got[1]).all() and np.isfinite(got[[0, 2, 3]]).all()


def test_what_s_laid_under_a_bridge_is_the_ground_there_and_not_its_deck():
    """A deck 8 m wide along y, 6 m up, over a road along x whose own ground stops beside it, in ground known everywhere else."""
    grid = ground.Grid(-32.0, -32.0, 1.0, 65)

    def slab(x0, y0, x1, y1, z):
        return np.array([[(x0, y0, z), (x1, y0, z), (x1, y1, z)], [(x0, y0, z), (x1, y1, z), (x0, y1, z)]], float)
    tri = np.concatenate([slab(-4, -30, 4, 30, 6.0), slab(-30, -5, 30, 5, 0.1)])
    x, y = grid.points()
    built_ = np.where(np.abs(y) <= 8, np.nan, np.where(np.abs(y) > 20, 5.9, 0.0))
    laid = ground.rasterise(grid, tri)[0]
    got = ground.under_spans(grid, laid, tri, slab(-3.5, -20, 3.5, 20, 5.2), built_)
    under = np.abs(x) <= 3
    assert np.allclose(got[(np.abs(y) <= 5) & (np.abs(x) <= 30)], 0.1)  # the road, all the way
    assert np.isnan(got[under & (np.abs(y) > 5) & (np.abs(y) <= 8)]).all()  # nothing's known there but the deck
    assert np.allclose(got[under & (np.abs(y) > 21) & (np.abs(y) <= 30)], 6.0)  # and past its open part it's on the ground
    assert np.array_equal(ground.under_spans(grid, laid, tri, np.zeros((0, 3, 3)), built_), laid, equal_nan=True)


def test_far_land_takes_over_from_the_track_s_own_without_a_step():
    near, far = np.full((8, 200), np.nan, np.float32), np.full((8, 200), 10.0, np.float32)
    near[:, :50] = 14.0
    z = ground.joined(near, far, 8.0)
    assert (z[:, :50] == 14).all() and (z[:, -100:] == 10).all()
    assert np.abs(np.diff(z, axis=1)).max() < 0.2
    assert np.array_equal(ground.joined(np.full_like(far, np.nan), far, 8.0), far)


def test_a_ridge_the_coarse_land_cuts_off_leaves_no_cliff_past_the_track_s_ground():
    # The track's own ground ends along a slanting line, where it's from 10 m under to 40 m over the coarse land, by turns.
    y, x = np.mgrid[0:300, 0:300] * 2.0
    near = np.where(x + 0.3 * y < 250, 15 + 25 * np.sin(y / 25), np.nan)
    far = np.where(x + 0.3 * y > 240, 0.0, np.nan)
    z = ground.joined(near, far, 2.0)
    steep = max(np.abs(np.diff(z, axis=k)).max() for k in (0, 1)) / 2
    assert steep < 2  # the track's own is at 1 there
    assert np.array_equal(z[np.isfinite(near)], near[np.isfinite(near)].astype(np.float32)) and np.abs(z[:, -1]).max() < 1
    # A gap in both, far from the coarse land, is closed from the ground round it.
    near[100:110, 10:20] = np.nan
    z = ground.joined(near, far, 2.0)
    assert np.isfinite(z).all() and np.abs(np.diff(z[95:115, 5:25], axis=0)).max() < 6


def test_a_sliver_across_a_valley_is_no_land():
    tri = np.array([[(0, 0, 290), (256, -320, 283), (288, -352, 284)], [(0, 0, 0), (200, 0, 0), (0, 200, 0)], [(0, 0, 0), (9, 0, 0), (9, 0.1, 0)]], float)
    assert np.array_equal(ground.without_slivers(tri), tri[1:])


def test_ground_laid_over_the_terrain_goes_down_under_it_only_where_it_ends():
    grid = ground.Grid(-32, -32, 1.0, 64)
    z = np.full((64, 64), -0.05, np.float32)
    x = np.arange(-10.0, 11, 10)
    pos = np.array([[a, b, 0] for b in x for a in x])
    tri = np.array([t for i in (0, 1, 3, 4) for t in ([i, i + 1, i + 4], [i, i + 4, i + 3])])
    part = formats.Part("m", pos, np.tile([0.0, 0, 1], (9, 1)), pos[:, :2], tri)
    use = pos[tri].mean(axis=1)[:, 1] < 0  # its southern half
    laid = ground.dipped(grid, z, part, use, np.unique(ground.corners(pos[tri[~use]])))
    assert len(laid.tri) == 4
    end = laid.pos[:, 1] == 0
    assert np.allclose(laid.pos[end, 2], -0.05 - ground.EDGE_UNDER_M) and (laid.pos[~end, 2] == 0).all()


def test_the_tracks_own_ground_comes_down_to_the_terrain_before_it_ends():
    # The end of North Quay in Brisbane (30 Dec 2026): the terrain is lowered under the track's own ground, and the last corner but
    # one of that stood 30 cm over it, 0.7 m from where it ends: a ridge across the lanes that wrecked two cars.
    grid = ground.Grid(-32, -32, 2.0, 32)
    z = np.full((32, 32), -0.3, np.float32)
    road = np.array([[(-5, -9, 0), (0, -9, 0), (0, 9, 0)], [(-5, -9, 0), (0, 9, 0), (-5, 9, 0)]], float)

    def eased(*x):  # the last two are where it ends, and past that
        m = Mesh("1GRASS_T000", "terrain", np.array([[a, 0, 0] for a in x]), np.tile([0, 1.0, 0], (5, 1)), np.zeros((5, 2)), np.array([[0, 1, 2], [2, 3, 4]]))
        beamng_level._eased(grid, z, [m], np.unique(ground.corners(np.array([[a, 0, 0] for a in x[3:]]))), road)
        return m.positions[:, 1]

    rise = beamng_level.EASED
    assert np.allclose(eased(0, 1.2, 4, 4.7, 9), [0, -0.3 + 3.5 * rise, -0.3 + 0.7 * rise, 0, 0], atol=1e-6)
    # Where it ends close to the road there's no room for that, and it comes down no faster from the road's edge.
    assert np.allclose(eased(0, 0.3, 0.6, 1, 5), [0, -0.2 * rise, -0.5 * rise, 0, 0], atol=1e-6)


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

def test_every_plant_a_road_can_have_has_its_pictures():
    for name in (*treefx.MODEL_NAMES, *treefx.SHRUBS, treefx.TREE_FERN):
        used = {m for lod in treefx.model(name).lods for m in lod}
        assert used <= set(plants.PICTURES), name


def test_the_wind_moves_a_tree_s_leaves_and_leaves_its_wood_alone():
    model = treefx.model("euc_tall")
    parts = formats.read_dae(plants.shape(model, {"bark": "b", "leaves": "l"}))
    for name, p in parts.items():
        if name.startswith("Colmesh"):
            assert p.rgb is None
        elif p.material == "b":
            assert not p.rgb.any()
        else:
            out = np.hypot(p.pos[:, 0], p.pos[:, 1])
            red, green, blue = p.rgb.T
            assert 0 <= green.min() < 0.3 and 0.7 < green.max() <= 1
            assert np.corrcoef(out, red)[0, 1] > 0.9 and red.min() < 0.1 and 0.9 < red.max() <= 1  # the further out, the further it swings
            assert plants.FLUTTER[0] <= blue.min() and blue.max() <= plants.FLUTTER[1]
    tall, low = (plants.definition(n, "", treefx.model(n)) for n in ("euc_tall", "manuka_shrub"))
    assert 0 < tall["trunkBendScale"] < low["trunkBendScale"] < 0.07  # the most the game's own trees have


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
    m = formats.material("grass", "/c.png", both_sides=True, leaf=True)
    assert m["subSurface"] is True and m["subSurfaceIntensity"] == 1 and m["invertBackFaceNormals"] is True
    assert "subSurface" not in formats.material("road", "/c.png")
    assert formats.material("fence", "/c.png", both_sides=True)["invertBackFaceNormals"] is True  # its back is lit too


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


# -- seasons -----------------------------------------------------------------------------------------------------------------

LINE = snow.Line((None,) * 4 + (1900, 1500, 1400, 1400, 1500, 1800, None, None), 140.0)


def test_a_job_can_ask_for_each_season():
    assert list(Season) == list(seasons.Season)


def test_snow_lies_as_high_as_in_the_season_s_month():
    summer, autumn, winter, spring = (seasons.look(s, LINE, 1000.0, 1600.0, 2200.0) for s in seasons.Season)
    assert not summer.snow and not summer.snowfall and summer.snowy_trees_m is None
    assert [*winter.snow.values()] == [snow.PATCHY, snow.BROKEN, snow.FULL] and [*winter.snow] == sorted(winter.snow)
    assert min(winter.snow) < 1400 < min(spring.snow) < 1800 < min(autumn.snow) + 250  # patches start below where half is white
    assert winter.snowfall and not autumn.snowfall
    assert not seasons.look(seasons.Season.WINTER, None, 1000.0, 1600.0, 2200.0).snow  # a place without a snow line
    assert not seasons.look(seasons.Season.WINTER, LINE, 0.0, 300.0, 400.0).snow  # and one under it
    x, y = np.arange(0, 400, 2.0), np.arange(0, 300, 2.0)
    for z, state in ((-400.0, snow.BARE), (1100.0, snow.FULL)):
        assert (seasons.states(winter, x, y, np.full((150, 200), z), np.zeros((150, 200))) == state).all()
    assert not seasons.states(winter, x, y, np.full((150, 200), 1100.0), np.full((150, 200), 1.5)).any()  # none on a cliff


def test_the_snow_on_a_mesh_is_the_terrain_s_beside_it():
    look = seasons.look(seasons.Season.WINTER, LINE, 1000.0, 1600.0, 2200.0)
    x, y = np.meshgrid(np.arange(0, 1500, 25.0), np.arange(0, 1500, 25.0))
    n = x.shape[0]
    a = (np.arange(n - 1) * n + np.arange(n - 1)[:, None]).ravel()
    slope = formats.Part("m", np.column_stack([x.ravel(), y.ravel(), x.ravel() * 0.5]), np.tile([0.0, 0, 1], (n * n, 1)),
                         np.column_stack([x.ravel(), y.ravel()]), np.vstack([np.column_stack([a, a + 1, a + n + 1]), np.column_stack([a, a + n + 1, a + n])]))
    for far in (False, True):
        pieces = seasons.lying(look, slope, "terrain", far=far)
        assert {s for _, s in pieces} == {snow.BARE, snow.PATCHY, snow.BROKEN, snow.FULL}
        area = [np.linalg.norm(np.cross(*(p.pos[p.tri[:, k]] - p.pos[p.tri[:, 0]] for k in (1, 2))), axis=1).sum() / 2 for p, _ in pieces]
        assert sum(area) == pytest.approx(1475**2 * np.hypot(1, 0.5), rel=1e-4)
        assert all((np.cross(p.pos[p.tri[:, 1]] - p.pos[p.tri[:, 0]], p.pos[p.tri[:, 2]] - p.pos[p.tri[:, 0]])[:, 2] > 0).all() for p, _ in pieces)
    middle = {s: p.pos[p.tri].mean(axis=1) for p, s in seasons.lying(look, slope, "terrain")}
    for s, at in middle.items():
        there = [seasons.states(look, q[:1], q[1:2], np.array([[q[2]]]), np.zeros((1, 1)))[0, 0] for q in at[::40]]
        assert set(there) == {s}
    assert [s for _, s in seasons.lying(look, slope, "road")] == [snow.BARE]  # the road is cleared
    assert {s for _, s in seasons.lying(look, slope, "roof_red")} == {snow.BARE, snow.FULL}  # and a roof has all or none


def test_only_the_trees_that_turn_do_and_only_high_ones_are_snowy():
    at = np.array([[0.0, 0, 0], [0, 0, 1500]])
    looks = {s: seasons.look(s, LINE, 1000.0, 1600.0, 2600.0) for s in seasons.Season}
    assert {s: [*looks[s].leaves("deciduous", at)] for s in looks} == {
        "summer": ["", ""], "autumn": ["turned"] * 2, "winter": ["bare"] * 2, "spring": ["", ""]}
    assert [*looks["winter"].leaves("euc_tall", at)] == ["", "snowy"] and [*looks["summer"].leaves("euc_tall", at)] == ["", ""]


@pytest.mark.parametrize("name", ["leaves", "street"])
def test_leaves_turn_go_or_take_snow(name):
    green = plants.PICTURES[name]()
    was = np.asarray(green, float)
    solid = was[..., 3] > 200
    turned, bare, snowy = (np.asarray(seasons.leaves(name, green, how), float) for how in (seasons.TURNED, seasons.BARE, seasons.SNOWY))
    assert turned.shape == bare.shape == snowy.shape == was.shape
    assert (was[solid].mean(axis=0)[1] > was[solid].mean(axis=0)[0]) and turned[solid].mean(axis=0)[0] > 1.2 * turned[solid].mean(axis=0)[1]
    assert (turned[..., 3] == was[..., 3]).all() and snowy[solid][:, :3].mean() > was[solid][:, :3].mean() + 20
    for (x0, y0, x1, y1), _ in seasons._cells(name):  # every spray has twigs, and far less of them than of leaves
        assert 0.01 < (bare[y0:y1, x0:x1, 3] > 127).mean() < 0.25


PICTURES = beamng_pictures.Pictures(None, [], given=Image.new("RGB", (64, 64)))  # for what's made without a level


# -- a whole level -----------------------------------------------------------------------------------------------------------

def a_level(work, out, cells=ground.CELLS_M, snow_line=None, right=False, houses=(), fence=None, wall=None, **more):
    with pytest.MonkeyPatch.context() as m:
        if wall is not None:
            m.setattr(beamng_level.OneRoad, "read", with_a_wall(beamng_level.OneRoad.read, *wall))
        if fence is not None:
            m.setattr(beamng_level.OneRoad, "drawn", with_a_fence(beamng_level.OneRoad.drawn, fence, out))
        region = made_up_region(ROUTE.waypoints)
        region = dataclasses.replace(region, rules=dataclasses.replace(region.rules, right=right))
        m.setattr(ground, "CELLS_M", cells)
        m.setattr(drift_zones, "TURNS", np.radians(170))  # two of the block's corners
        m.setattr(beamng_level, "region_of", lambda w: dataclasses.replace(region, snow_line=snow_line) if snow_line else region)
        m.setattr(osm_roads, "for_bbox", lambda *a, **k: town())
        if houses:  # along the block's side road, as if the track's own scenery reached 60 m
            m.setattr(reach, "SCENERY_M", 60.0)
            m.setattr(scenery, "BUILDING_REACH_M", 60.0)
            region = dataclasses.replace(region, building_records=lambda box, settings: [
                buildings.Building(p) for p in houses if p.intersects(shapely.box(*box))])
        return beamng_level.build(work, dataclasses.replace(config.load(), meta_canopy=False), out, "the_block", **more)


def with_a_fence(drawn, line, folder):
    """`drawn` with a paddock's fence along a `line`, 100 m over the sea, among the mesh stage's own."""
    def its(self):
        (scene, meshes), *rest = drawn(self)
        fences.atlas().save(folder / "fence.png")
        scene.materials |= fences.materials()
        scene.textures[fences.TEXTURE] = str(folder / "fence.png")
        made = fences.build(fences.Plan([fences.Run(line, "L", np.zeros(len(line)))]), scene.frame, lambda x, y: np.full(np.shape(x), 100.0))
        return [(scene, [*meshes, *made.meshes]), *rest]

    return its


def with_a_wall(read, a, b):
    """What `read` gives, with a house's wall from `a` to `b` among the scenery stage's own, 90 to 120 m over the sea."""
    def its(work):
        road = read(work)
        pos = np.array([road.scene.frame.to_ac(*e, h) for h in (90.0, 120.0) for e in (a, b)], np.float32)
        road.far.materials["wall_brick_red"] = Material("wall_brick_red", texture="asphalt")
        road.far.meshes.append(Mesh("BUILDING_WALL_BRICK_RED_1", "wall_brick_red", pos, np.tile(np.float32([0, 0, 1]), (4, 1)), np.zeros((4, 2), np.float32),
                                    np.array([[0, 1, 2], [1, 3, 2]])))
        return road

    return its


@pytest.fixture(scope="module")
def level(built, tmp_path_factory):  # noqa: F811
    """The made-up block of `test_circuit`, as a level."""
    work, _ = built
    out = tmp_path_factory.mktemp("beamng")
    before = {p: p.stat().st_mtime_ns for p in work.root.rglob("*")}
    stats = a_level(work, out)
    assert {p: p.stat().st_mtime_ns for p in work.root.rglob("*")} == before  # it changes nothing it reads
    return out, stats, work


HOUSES = [shapely.box(E0 + x, N0 + y, E0 + x + 12, N0 + y + 9) for x, y in ((222, -100), (222, -130), (204, -140), (222, -40))]


@pytest.fixture(scope="module")
def coarse(built, tmp_path_factory):  # noqa: F811
    """The same with a height every 4 m, as a road that spans 10 km has."""
    out = tmp_path_factory.mktemp("beamng_coarse")
    return out, a_level(built[0], out, (4.0,), houses=HOUSES), built[0]


def land_of(root):
    """The terrain of a level: its grid, its heights and its layers."""
    block = next(o for o in check.objects(root) if o["class"] == "TerrainBlock")
    stored, layers, _ = formats.read_ter((root / "theTerrain.ter").read_bytes())
    z = stored * (block["maxHeight"] / formats.HEIGHT_STEPS) + block["position"][2]
    return ground.Grid(*block["position"][:2], block["squareSize"], len(stored)), z, layers


def shapes(root, kind):
    """The parts of a level's shapes of one kind, where they stand."""
    for o in check.objects(root):
        if o["class"] == "TSStatic" and o["name"].startswith(kind):
            for p in formats.read_dae((root / o["shapeName"].removeprefix("/levels/the_block/")).read_text(encoding="utf-8")).values():
                p.pos = p.pos + o["position"]
                yield o, p


def test_a_level_s_files_agree_with_each_other(level):
    out, stats, _ = level
    root = out / "levels" / "the_block"
    assert check.problems(root) == []
    assert sum(stats["trees"].values()) > 100 and stats["terrain"] == [1024, 1.0]
    with zipfile.ZipFile(out / "the_block.zip") as z:
        assert {n for n in z.namelist()} == {
            p.relative_to(out).as_posix() for folder in (root, *(out / n for n in ("gameplay", "ui", "vehicles"))) for p in folder.rglob("*") if p.is_file()}
    text = (root / "ATTRIBUTION.txt").read_text(encoding="utf-8")
    assert "OpenStreetMap" in text and "Assetto Corsa" not in text and "CSP" not in text
    assert f"{road_app.FILE} holds" in text and f"{road_app.FILE} holds" not in beamng_level._notes(level[2], "")


def test_posts_and_signs_stand_alone_to_fall_over(level):
    out, stats, work = level
    root = out / "levels" / "the_block"
    standing = [o for o in check.objects(root) if o["name"].startswith("loose_")]
    assert len(standing) == stats["fall_over"] > 5 and {o["collisionType"] for o in standing} == {"None"}
    turned = {o["name"]: np.array(o["rotationMatrix"]).reshape(3, 3) for o in standing}
    drawn = np.concatenate([(p.pos - o["position"]) @ turned[o["name"]] + o["position"] for o, p in shapes(root, "loose_")])
    drawn = np.concatenate([drawn, *(p.pos for _, p in shapes(root, "small"))])
    scene = Scene.load(work.root / "04_mesh")
    track = np.concatenate([from_ac(m.positions) for m in scene.meshes if beamng_level.LOOSE.match(m.name) and m.renderable])
    assert cKDTree(drawn).query(track)[0].max() < 0.003
    assert len({o["shapeName"] for o in standing}) == len(list((root / "art/shapes/loose").iterdir())) < len(standing)
    assert f"/levels/the_block/{loose.FILE}" in (root / loose.SCRIPT_FILE).read_text(encoding="utf-8")


def test_a_level_has_its_own_pictures_from_above(level):
    root = level[0] / "levels" / "the_block"
    info = json.loads((root / "info.json").read_text(encoding="utf-8"))
    sizes = {}
    for path in [*info["previews"], *(s["preview"] for s in info["spawnPoints"]), beamng_level.NAVIGATION]:
        with Image.open(root / path) as im:
            sizes[path] = im.size
    assert set(sizes.values()) == {beamng_pictures.LEVEL_PX, beamng_pictures.START_PX, (beamng_pictures.MAP_PX,) * 2}
    assert len({(root / s["preview"]).read_bytes() for s in info["spawnPoints"]}) == len(info["spawnPoints"]) > 1
    block, = (o for o in check.objects(root) if o["class"] == "TerrainBlock")
    assert block["minimapImage"] == f"/levels/the_block/{beamng_level.NAVIGATION}"
    # The road is where it's drawn: the ground under it is a road's in the navigation's picture, and it's dark, for the game's own lines.
    grid, _, _ = land_of(root)
    with Image.open(root / beamng_level.NAVIGATION) as im:
        seen = np.asarray(im.convert("RGB"), float)
    line = np.array(next(o for o in check.objects(root) if o["name"] == "route")["nodes"])[:, :2]
    x, y = ((line - (grid.x0, grid.y0)) / grid.side * beamng_pictures.MAP_PX).astype(int).T
    on = seen[beamng_pictures.MAP_PX - 1 - y, x]
    assert np.median(np.ptp(on, axis=1)) < 10 and 40 < np.median(on) < 80 and np.median(np.ptp(seen.reshape(-1, 3), axis=1)) > 7


def test_a_level_ships_the_data_its_notes_tell_of(level, tmp_path):
    work, folder = level[2], tmp_path / "05_track" / "here"
    folder.mkdir(parents=True)
    track_stage._write_attribution(folder, [], "Here", power_geojson=True, guided=True, mixes=["buildings", "footpaths"])
    text = beamng_level._notes(WorkDir(tmp_path), "Here")
    assert "combined_data.geojson holds the lists" in text and "power.geojson holds" in text and "centreline.geojson holds" in text
    assert "road_guide" not in text and "on-screen app" not in text and "\nalso under the ODbL 1.0.\ncombined_data" in text
    root = tmp_path / "out" / "levels" / "the_block"
    shutil.copytree(level[0], tmp_path / "out", ignore=shutil.ignore_patterns("*.zip"))
    track, = (work.root / "05_track").glob("*/centreline.geojson")
    assert {p.name for p in track.parent.glob("*.geojson")} | {"side_roads.geojson"} == {p.name for p in root.glob("*.geojson")}
    (root / "ATTRIBUTION.txt").write_text(text, encoding="utf-8")
    assert check.problems(root) == [f"ATTRIBUTION.txt tells of {n}, which isn't there" for n in ("power.geojson", "combined_data.geojson")]
    for n in ("power.geojson", "combined_data.geojson"):
        (root / n).write_text("{}")
    assert check.problems(root) == []


@pytest.mark.parametrize(("lon", "lat", "country", "cars", "on_red"), [
    (-106.4, 39.7, "levels.common.country.usa", "northAmerica", True), (10.0, 51.5, "levels.common.country.germany", "europe", False),
    (-1.8, 53.4, "United Kingdom", "europe", False), (147.3, -42.9, "Australia", "asiaPacific", False),
    (172.7, -43.6, "New Zealand", "asiaPacific", False)])
def test_the_game_is_told_which_country_a_road_is_in(lon, lat, country, cars, on_red):
    told = beamng_level._country(regions.job_region([Waypoint(lon=lon, lat=lat)] * 2))
    assert (told["country"], told["region"], told["roadRules"]["turnOnRed"]) == (country, cars, on_red)


def test_the_ground_never_comes_through_the_road(level):
    root = level[0] / "levels" / "the_block"
    grid, z, _ = land_of(root)
    seen, verges = 0, set()
    for o, p in shapes(root, "built"):
        assert o["collisionType"] == "Visible Mesh Final"
        if p.material.startswith("the_block_grass"):
            verges.add(p.material)
        if p.material == "the_block_road":
            middle = p.pos[p.tri].mean(axis=1)
            seen += len(middle)
            assert (middle[:, 2] - grid.height(z, middle)).min() > 0
    assert seen > 1000
    assert any("_by_terrain" in v for v in verges)  # its grass is coloured for the ground beside it


def test_the_ordinary_track_s_posts_stop_a_car_and_its_walls_don_t():
    solid = [f"1WALL_{p}" for p in (signs.MESH_PREFIX, "SIGN_BOARD", "SIGNAL", "BUSSTOP", parking.MESH_PREFIX, gates.PREFIX, "MARSHAL")]
    solid += [sports_grounds.COLLIDER_MESH, playgrounds.COLLIDER_MESH, car_parks.COLLIDER_MESH]
    assert all(f"{name}_000".startswith(beamng_level.POSTS) for name in solid)
    # A closed side road is open here, a tree has its own trunk, a guard rail a solid of its own, and the rest are felt as they're drawn.
    for name in ("CLOSURE", "POLICE", "END_START", "BANK", "TRUNK", "RAIL_L", "BRIDGE", "BUILDINGS", "FENCE", "TUNNEL"):
        assert not f"1WALL_{name}_000".startswith(beamng_level.POSTS)


def test_the_game_s_drivers_find_the_main_road_as_firm_as_the_side_roads(level):
    # They go by the ground model of the terrain under a road, which is out of sight there: over grass it's a longer way round.
    root = level[0] / "levels" / "the_block"
    _, layers, names = formats.read_ter((root / "theTerrain.ter").read_bytes())
    block = next(o for o in check.objects(root) if o["class"] == "TerrainBlock")
    route = np.array(next(o for o in check.objects(root) if o["name"] == "route")["nodes"])
    at = ((route[:, :2] - block["position"][:2]) / block["squareSize"]).astype(int)
    feels = {m["internalName"]: m["groundmodelName"] for m in check.materials(root) if m["class"] == "TerrainMaterial"}
    assert {feels[names[k]] for k in layers[at[:, 1], at[:, 0]]} == {"ASPHALT"}


def test_a_car_feels_a_side_road_and_no_grass_grows_in_it(level):
    root = level[0] / "levels" / "the_block"
    grid, _, layers = land_of(root)
    names = formats.read_ter((root / "theTerrain.ter").read_bytes())[2]
    feels = {m["internalName"]: m["groundmodelName"] for m in check.materials(root) if m["class"] == "TerrainMaterial"}
    grass_on = {t["layer"] for o in check.objects(root) if o["class"] == "GroundCover" for t in o["Types"]}
    roads = [o for o in check.objects(root) if o["class"] == "DecalRoad" and o["name"].startswith("road_")]
    assert roads
    for o in roads:
        nodes = np.array(o["nodes"])
        line = shapely.LineString(nodes[:, :2])
        middle = shapely.get_coordinates(shapely.segmentize(line, 1.0))
        x, y = np.floor((middle - (grid.x0, grid.y0)) / grid.cell).astype(int).T
        under = [names[k] for k in layers[y, x]]
        assert {feels[n] for n in under} <= {"GRAVEL" if o["material"].endswith("gravel") else "ASPHALT", "ASPHALT", "GRAVEL"}
        assert not grass_on & set(under)
        half = float(nodes[0, 3]) / 2
        edges = np.concatenate([shapely.get_coordinates(shapely.segmentize(shapely.offset_curve(line, side * (half - 0.05)), 0.5)) for side in (1, -1)])
        x, y = np.floor((edges - (grid.x0, grid.y0)) / grid.cell).astype(int).T
        assert not grass_on & {names[k] for k in layers[y, x]}
    clear = shapely.union_all([shapely.buffer(shapely.LineString(np.array(o["nodes"])[:, :2]), o["nodes"][0][3] / 2 + 1) for o in roads])
    trees = [json.loads(ln)["pos"][:2] for f in root.glob("forest/*.forest4.json") for ln in f.read_text().splitlines()]
    assert trees and not shapely.contains_xy(clear, np.array(trees)).any()


def test_a_strip_covers_the_squares_with_their_middle_in_it():
    grid = ground.Grid(-10.0, -10.0, 2.0, 16)
    found = ground.middles(grid, ground.strip(np.array([[-30.0, 0.5], [5, 0.5]]), 2.0))
    assert {*zip(*np.nonzero(found < 255))} == {(row, col) for row in (4, 5) for col in range(8)}
    assert (ground.middles(grid, ground.strip(np.array([[100.0, 0], [120, 0]]), 2.0)) == 255).all()
    grid, bend = ground.Grid(-40.0, -40.0, 0.5, 160), 30 * np.column_stack([f(np.arange(0, 6, 0.3)) for f in (np.cos, np.sin)])
    x, y = (v + grid.cell / 2 for v in grid.points())

    def within(line, metres):
        return shapely.contains_xy(shapely.buffer(shapely.LineString(line), metres, cap_style="flat"), x, y)

    found = ground.middles(grid, np.concatenate([ground.strip(bend, 3.0), ground.strip(bend[:4], 4.0, 1.0)]), np.repeat([7, 9], [
        len(ground.strip(bend, 3.0)), len(ground.strip(bend[:4], 4.0))]))
    assert (found[within(bend, 2.9)] < 255).all() and (found[~shapely.contains_xy(shapely.LineString(bend).buffer(4.6), x, y)] == 255).all()
    assert (found[within(bend[:4], 3.9)] == 9).all()  # the higher one


def test_a_square_is_under_water_where_most_of_it_is():
    wet = np.zeros((5, 5), bool)
    wet[1:3, 1:4] = True  # posts
    assert np.argwhere(ground.mostly(wet)).tolist() == [[0, 1], [0, 2], [1, 0], [1, 1], [1, 2], [1, 3], [2, 1], [2, 2]]


def test_a_name_that_two_objects_have_doesnt_stop_a_level(tmp_path, caplog):
    made = beamng_level.Level("l", tmp_path / "levels" / "l")
    made.objects("water", [{"class": "WaterBlock", "name": "water_0_0"}, {"class": "River", "name": "water_0_1"}])
    made.objects("far", [{"class": "TSStatic", "name": "water_0_0"}, {"class": "TSStatic", "name": "water_0_0"}])
    items = [json.loads(line) for g in ("water", "far") for line in (made.root / f"main/MissionGroup/{g}/items.level.json").read_text().splitlines()]
    assert [o["name"] for o in items] == ["water_0_0", "water_0_1", "water_0_0_no_2", "water_0_0_no_3"]
    assert len({o["persistentId"] for o in items}) == 4 and "two objects are called water_0_0" in caplog.text


def test_a_square_with_nothing_drawn_leaves_its_posts_to_the_nearest(tmp_path):
    def box(x, y):
        return formats.Part("m", np.array([[x, y, 0.0], [x + 1, y, 0], [x, y + 1, 0]]), np.tile([0.0, 0, 1], (3, 1)), np.zeros((3, 2)), np.array([[0, 1, 2]]))

    made = beamng_level.Level("l", tmp_path / "levels" / "l")
    near, far = beamng_level._statics(made, "small", [box(10, 10), box(2010, 10)], felt=False, px=150, posts=[box(20, 20), box(700, 20)])
    assert "collisionType" not in near and far["collisionType"] == "None"  # the game feels a `Colmesh-1` unless it's told not to
    parts = formats.read_dae((made.root / "art/shapes/world/small_0_0.dae").read_text(encoding="utf-8"))
    assert sorted((parts["Colmesh-1"].pos + near["position"])[:, 0].round(3)) == [20, 20, 21, 700, 700, 701]
    assert beamng_level._statics(made, "none", [], felt=False, px=150, posts=[box(0, 0)]) == []


def test_a_long_road_s_level_has_the_track_s_own_ground_over_the_coarse_one(coarse):
    out, stats, _ = coarse
    root = out / "levels" / "the_block"
    assert check.problems(root) == [] and stats["terrain"] == [1024, 4.0]
    grid, z, _ = land_of(root)
    over = {"the_block_road": 0, "the_block_terrain": 0}
    for o, p in shapes(root, ("built", "ground")):
        if p.material in over:
            assert o["collisionType"] == "Visible Mesh Final"
            # A side road shows on the ground, and none on the road.
            assert o["decalType"] == ("None" if p.material == "the_block_road" else "Visible Mesh Final")
            points = ground.along_edges(p.pos[p.tri], 1.0)
            above = points[:, 2] - grid.height(z, points)
            over[p.material] += len(points)
            if p.material == "the_block_road":
                assert above.min() > 0
            else:  # its own edge goes down under the terrain; all the rest of it lies over
                assert (above > 0).mean() > 0.8 and above.min() > -2
    assert min(over.values()) > 1000
    roads = [o for o in check.objects(root) if o["class"] == "DecalRoad" and o["name"].startswith("road_")]
    land = beamng_level.Land(grid, {}, z, [], z, z, {"1GRASS_T0": np.ones(1, bool)}, np.zeros(0), np.zeros(z.shape, bool), z)
    assert roads and all(o["overObjects"] for o in roads)  # drawn on the ground laid over the terrain too
    nodes = np.array(roads[0]["nodes"])
    land.covered[tuple(((nodes[0, :2] - (grid.x0, grid.y0)) // grid.cell).astype(int)[::-1])] = True
    assert beamng_level._over_a_mesh(land, nodes[:, :2], 6.0) and not beamng_level._over_a_mesh(land, nodes[:, :2] + 200, 6.0)


def test_houses_and_trees_go_on_along_a_side_road_past_the_track_s_own(coarse, level):
    out, _, work = coarse
    root = out / "levels" / "the_block"
    frame, grid, z = Scene.load(work.root / mesh_stage.STAGE).frame, *land_of(root)[:2]
    walls = np.concatenate([p.pos for o, p in shapes(root, "built") if "wall_" in p.material])
    here = shapely.MultiPoint(walls[:, :2] + (frame.e0, frame.n0))
    assert [here.intersects(h) for h in HOUSES] == [True, True, False, False]  # one stands on the road, and one is the track's to have
    assert walls[:, 2].min() == pytest.approx(grid.height(z, walls[[walls[:, 2].argmin()], :2])[0], abs=1.0)
    said = (root / check.NOTES).read_text(encoding="utf-8")
    assert "LIST 2D Building" in said and "are an estimate" in said


def test_height_data_coarser_than_the_ground_is_read_no_finer_than_it_is():
    class Dem:
        resolution_m, read = 5.0, 0

        def load_corridor(self, xy, reach_m):
            pass

        def sample(self, x, y):
            self.read += x.size
            return np.interp(x, [0, 40, 50, 90], [0, 4, 0, 1]) + 0.1 * y

    for metres, most in ((5.0, 0.3), (2.0, 1.0)):
        dem, grid = Dem(), ground.Grid(-32.0, -32.0, 1.0, 64)
        dem.resolution_m = metres
        x, y = grid.points()
        got = beamng_level._height_data(dem, np.array([[0.0, 0.0], [50.0, 0.0]]), LocalFrame(50.0, 10.0, 2.0), grid)
        assert got.shape == x.shape and dem.read <= most * x.size
        assert np.abs(got - (dem.sample(x + 50, y + 10) - 2)).max() < 0.15


def test_a_level_s_land_takes_its_road_s_heights_though_its_edges_have_none_of_them(tmp_path):
    """Leschenault Drive (WA) has the sea north of it: its land was 30 m heights, 3 m off the ground under its houses."""
    class Source:
        def __init__(self, name, metres, height, ends=np.inf):
            self.name, self.resolution_m, self.height, self.ends, self.attribution = name, metres, height, ends, None
            self.near = None

        def covers(self, *_):
            return True

        def load_corridor(self, xy, reach_m):
            self.near = np.asarray(xy)[0, 1]
            return 1

        def sample(self, x, y):
            return np.where(np.asarray(y) < self.ends, self.height, np.nan)

    fine = Source("fine", 5.0, 10.0, ends=700.0)
    road = np.column_stack([np.linspace(-100, 100, 50), np.zeros(50)])
    dem = NationalElevation(tmp_path, 28350, fines=[fine], coarse=Source("coarse", 30.0, 14.0))
    grid = ground.Grid(-1024.0, -1024.0, 8.0, 256)
    got = beamng_level._height_data(dem, road, LocalFrame(0.0, 0.0, 0.0), grid)
    _, y = grid.points()
    assert np.allclose(got[y < 690], 10.0) and dem.chosen is fine
    assert fine.near == 0.0  # and what a source knows of its road is still this road's


def test_a_level_does_without_height_data_past_the_track_s_own_ground(level):
    class Closed:
        def load_corridor(self, *a):
            raise OSError("not today")

    work = level[2]
    scene, far = Scene.load(work.root / "04_mesh"), Scene.load(work.root / "04b_scenery")
    grid, before, _ = land_of(level[0] / "levels" / "the_block")
    land = beamng_level._terrain(beamng_level.Level("other", level[0] / "other"), grid, Closed(), np.zeros((2, 2)), scene, far)
    assert np.isfinite(land.z).all() and np.ptp(land.z) < 2 * np.ptp(before)
    built_, _ = ground.rasterise(grid, beamng_level._corners(m for m in scene.meshes if beamng_level._own(m)))
    near = np.isfinite(built_)
    assert np.abs(land.z - before)[near].mean() < 0.5  # the same beside the road


def test_a_town_past_the_track_s_own_ground_is_yards_and_not_asphalt(level):
    """It was all one grey street between the houses, whose streets are drawn as side roads."""
    class Flat:
        resolution_m = 5.0

        def load_corridor(self, xy, reach_m):
            pass

        def sample(self, x, y):
            return np.zeros(np.shape(x))

    work = level[2]
    scene, grid = Scene.load(work.root / "04_mesh"), land_of(level[0] / "levels" / "the_block")[0]
    x0, y0, side = grid.x0, grid.y0, grid.side
    town = Mesh("FARGROUND_0", far_ground.TOWN, np.array([[x0, 0, -y0], [x0 + side, 0, -y0], [x0, 0, -y0 - side]], np.float32),
                np.tile([0, 1, 0], (3, 1)).astype(np.float32), np.zeros((3, 2)), np.array([[0, 1, 2]]))
    made = beamng_level.Level("town", level[0] / "town")
    land = beamng_level._terrain(made, grid, Flat(), np.zeros((2, 2)), scene, Scene(scene.frame, [town]))
    k = land.names.index(beamng_level.YARDS)
    own, there = (np.isfinite(ground.rasterise(grid, beamng_level._corners(some))[0]) for some in ([m for m in scene.meshes if beamng_level._own(m)], [town]))
    assert (land.beside[there & ~own] == k).all() and (land.beside[own] != k).all() and (there & ~own).any()
    assert beamng_level._feels(land.names[k]) == "GRASS"
    at = np.array([[x0 + 4, y0 + 4], [x0 + 4, y0 + side / 2], [x0 + side - 4, y0 + side / 2]])
    road = beamng_level._decal_road(made, "road_1_0", at, np.zeros(3), 6.0, "side_road", 1.0)
    beamng_level._under_side_roads(made, land, [road], grass.TASMANIA)
    assert len(set(land.names)) == len(land.names)  # where a street is beside a paddock too, there's one layer of short grass
    assert beamng_level._tufts(grass.TASMANIA, beamng_level.YARDS) is None is not beamng_level._tufts(grass.TASMANIA, "terrain")
    for name in (beamng_level.YARDS, "terrain_snow2_mown", "terrain_mown_snow2"):  # beside a side road, and under snow
        assert beamng_level._source(name)[0] == "terrain" and beamng_level._tufts(grass.TASMANIA, name) is None


def test_marks_on_the_road_are_drawn_and_never_felt(level):
    root, scene = level[0] / "levels" / "the_block", Scene.load(level[2].root / "04_mesh")
    assert any(m.name.startswith(beamng_level.MARKS) for m in scene.meshes)
    marks = [o for o in check.objects(root) if o["class"] == "TSStatic" and o["name"].startswith("marks")]
    assert marks and all(o["collisionType"] == "None" for o in marks)


def test_a_guard_rail_is_felt_as_one_smooth_face_from_the_ground_up():
    """Round a bend, on a road that climbs: a closed solid, thicker than the posts that stand out of the beam."""
    turn = np.linspace(0, 1.2, 25)
    line, base = np.column_stack([40 * np.sin(turn), 40 * np.cos(turn)]), 3 * turn
    frame = LocalFrame(0, 0, 0)
    wall, seen = roadside_core._collider("1WALL_RAIL_L000", line, base, frame), roadside_core._rail_visual("RAIL_L000", line, base, frame)
    solid = guard_rails.face(beamng_level._part(wall, ""))
    corner = solid.pos[solid.tri]
    assert len(np.unique(np.sort(solid.tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)) * 2 == 3 * len(solid.tri)  # no gap in it
    volume = np.einsum("ij,ij->i", corner[:, 0], np.cross(corner[:, 1], corner[:, 2])).sum() / 6  # more than none: it faces outwards
    assert volume == pytest.approx(shapely.LineString(line).length * 2 * guard_rails.HALF_M * guard_rails.HIGH_M, rel=0.02)
    posts, rail = from_ac(seen.positions), shapely.LineString(line)
    assert max(rail.distance(shapely.Point(p)) for p in posts[:, :2]) < guard_rails.HALF_M
    top = np.interp(np.arctan2(*solid.pos[:, :2].T), turn, base)
    assert (solid.pos[:, 2] - top).max() == pytest.approx(0.85, abs=0.02) and 0.75 < 0.85  # a little over the beam's top
    assert (solid.pos[:, 2] - top).min() == pytest.approx(-0.3, abs=0.02)


def test_what_s_laid_on_the_ground_is_known_by_its_name():
    class Named:
        renderable = True

        def __init__(self, name):
            self.name = name

    laid = ("1ROAD_001", "1GRASS_V001L", "1PITLANE_P0", "1SAND_P0", "KERB_000", "PATCH_0", "1GRASS_TUNNEL0")
    assert all(beamng_level._laid(Named(n)) for n in laid)
    assert not any(beamng_level._laid(Named(n)) for n in ("1GRASS_T0P", "1WALL_RAIL_L0", "FURNITURE_0", "WATER_000", "BRIDGE_0"))


def test_a_player_starts_on_the_road_and_the_traffic_knows_it(level):
    root = level[0] / "levels" / "the_block"
    objects = check.objects(root)
    route = next(o for o in objects if o["name"] == "route")
    line = np.array(route["nodes"])
    assert route["drivability"] == 1 and route["lanesLeft"] == route["lanesRight"] == 1
    assert route["looped"] is True and np.hypot(*(line[0] - line[-1])[:2]) > 3  # round the block, no place in it twice
    starts = {o["name"]: o for o in objects if o["class"] == "SpawnSphere"}
    info = json.loads((root / "info.json").read_text(encoding="utf-8"))
    assert info["defaultSpawnPointName"] in starts and {s["objectname"] for s in info["spawnPoints"]} == set(starts)
    assert info["roadRules"]["rightHandDrive"] is True  # cars keep left
    assert info["region"] == "asiaPacific"  # one the game knows
    for o in starts.values():
        near = np.hypot(*(line[:, :2] - o["position"][:2]).T)
        assert 1 < shapely.LineString(line[:, :2]).distance(shapely.Point(o["position"][:2])) < 2  # in its lane
        assert near.min() < 6 and abs(line[near.argmin(), 2] - o["position"][2]) < 1.5
    assert sum(o["class"] == "DecalRoad" for o in objects) > 1
    geo = json.loads((root / "side_roads.geojson").read_text(encoding="utf-8"))
    assert geo["features"] and all(f["properties"]["license"] == "ODbL-1.0" for f in geo["features"])
    # A side road's width is what its points say. Measured on ground that rises on both sides, it has no end.
    assert {o["useSubdivisions"] for o in objects if o["name"].startswith("road_")} == {False} and route["useSubdivisions"]
    sides = [o["nodes"][0][3] for o in objects if o["name"].startswith("road_")]
    assert sides == [f["properties"]["width_m"] for f in geo["features"]]


@pytest.fixture(scope="module")
def added(level, tmp_path_factory):
    """What the track stage added to the made-up block, and the ways it's driven."""
    work = level[2]
    scenes = [Scene.load(work.root / s) for s in ("04_mesh", "04b_scenery")]
    return beamng_track.read(work, scenes[0].frame, {m.name for s in scenes for m in s.meshes}, tmp_path_factory.mktemp("added"))


def test_what_only_the_finished_track_has_is_in_the_level_too(level, added):
    root, (scene, ways) = level[0] / "levels" / "the_block", added
    names = {m.name.rstrip("0123456789") for m in scene.meshes}
    assert "STARTLINE_" in names and all(n.startswith(beamng_track.ADDED) for n in names)
    for m in scene.meshes:
        m.validate()
    used = {p.material.removeprefix("the_block_") for kind in ("built", "marks", "small") for _, p in shapes(root, kind)}
    assert {m.material for m in scene.meshes} <= used
    line = next(p for _, p in shapes(root, "marks") if p.material == "the_block_startline")
    gate = next(w for w in ways if w.key == "forward").gates["line"].mean(axis=0)
    assert np.hypot(*(line.pos[:, :2] - gate[:2]).T).min() < 6


def test_a_circuit_starts_before_its_line_and_the_other_way_round_too(level, added):
    ways = added[1]
    assert [w.key for w in ways][:1] == ["forward"] and all(w.closed for w in ways)
    starts = {o["name"]: o for o in check.objects(level[0] / "levels" / "the_block") if o["class"] == "SpawnSphere"}
    for name, way in zip(("spawns_default", "spawns_end"), ways):
        o = starts[name]
        nose = -np.array(o["rotationMatrix"][3:5])  # a car's front is its own -y
        to_line = way.gates["line"].mean(axis=0)[:2] - o["position"][:2]
        assert 0 < to_line @ nose < 60
        left, right = way.gates["line"][:, :2]
        assert nose @ np.array([(left - right)[1], (right - left)[0]]) > 0  # the gate's left is the driver's


def test_a_race_track_s_other_layout_has_its_own_name_start_and_timed_run(level, tmp_path):
    """The made-up block both ways stands in for a race track's main layout, and the other way round once more for a layout with
    a road of its own."""
    work = WorkDir(tmp_path / "work")
    track = shutil.copytree(level[2].root / "05_track/block", work.root / "05_track/block")
    for old, key, name in (("forward", "main", "Long circuit"), ("reverse", "main_rev", "Long circuit (reverse)"), ("reverse", "a_link", "Link circuit")):
        shutil.copy(track / f"block_{old}.kn5", track / f"block_{key}.kn5")
        shutil.copytree(track / old, track / key)
        page = json.loads((track / "ui" / old / "ui_track.json").read_text(encoding="utf-8")) | {"name": f"The Block: {name}"}
        (track / "ui" / key).mkdir()
        (track / "ui" / key / "ui_track.json").write_text(json.dumps(page), encoding="utf-8")
    for old in ("forward", "reverse"):
        (track / f"block_{old}.kn5").unlink()
    work.write_json("04_mesh", "race.json", {"records": {"layouts": [{"layout": "main"}, {"layout": "a_link"}]}})
    frame = Scene.load(level[2].root / "04_mesh").frame
    _, ways = beamng_track.read(work, frame, set(), tmp_path)
    assert [(w.key, w.road is None) for w in ways] == [("forward", True), ("reverse", True), ("a_link", False)]

    sec, c = level[2].arrays("03_section", "section.npz"), level[2].arrays("02_profile", "centreline.npz")
    route = beamng_level.Route({k: c[k] for k in ("s", "xy", "z", "bridge", "tunnel")}, sec, frame)
    own = route.of(ways[2])
    assert route.of(ways[0]) is route and abs(own.s[-1] - route.s[-1]) < 5
    near = [route.nearest(p) for p in own.xy]
    assert np.hypot(*(own.xy - route.xy[near]).T).max() < 1 and np.abs(own.z - route.z[near]).max() < 0.6
    assert np.abs(own.sec["half_left"] - (route.sec["half_left"] + route.sec["half_right"])[near] / 2).max() < 0.5
    starts = beamng_level._spawns(route, "The Block", ways, True)
    assert [s[:2] for s in starts[:3]] == [("spawns_default", "The Block"), ("spawns_end", "The Block: the other way round"),
                                           ("spawns_a_link", "The Block: Link circuit")]
    assert [s[0] for s in beamng_level._spawns(route, "The Block", ways[:2], False, "_r2")] == ["spawns_r2", "spawns_end_r2"]
    made = beamng_level.Level("the_block", tmp_path / "levels" / "the_block")
    assert beamng_level._timed_runs(made, route, "The Block", ways, PICTURES) == 3
    assert beamng_level._races(made, route, "The Block", ways, PICTURES) == 2  # the game's cars know the lap one way, not the link circuit's
    missions = tmp_path / "gameplay/missions/the_block"
    assert {p.relative_to(missions).as_posix() for p in missions.glob("*/*")} == {
        "timeTrial/forward", "timeTrial/reverse", "timeTrial/a_link", "aiRace/forward", "aiRace/reverse"}
    race = json.loads((missions / "timeTrial/a_link/race.race.json").read_text())
    line = next(np.array(p["pos"]) for p in race["pathnodes"] if p["name"] == "Start and finish")
    assert np.hypot(*(line[:2] - ways[2].gates["line"].mean(axis=0)[:2])) < 2
    mid = int(np.hypot(*(ways[2].road[:, :2] - [0.0, 150.0]).T).argmin())  # on the block's north side
    ways[2].road[mid - 10:mid + 10, :2] += 30 * np.sin(np.arange(20) / 19 * np.pi)[:, None]  # a link
    gates = beamng_level._gates(route, ways[2])
    assert sorted(g.name for g in gates) == ["Its own road", "Split 1", "Split 2", "Start and finish"] and gates[0].name == "Start and finish"
    assert np.hypot(*(next(g for g in gates if g.name == "Its own road").at[:2] - ways[2].road[mid, :2])) < 3


def test_a_race_track_s_other_layout_has_a_race_on_a_road_of_its_own(tmp_path):
    """An oval lap 1 km round, and two layouts that cut its far end off by the same link, one of them after a chicane."""
    def way(key, xy, title=""):
        step = np.concatenate([[0], np.hypot(*np.diff(xy, axis=0).T).cumsum()])
        at = np.arange(0, step[-1], 1.0)
        xy = np.column_stack([np.interp(at, step, xy[:, k]) for k in (0, 1)])
        xy = np.concatenate([xy, xy[:1]])
        rows = np.column_stack([xy, np.zeros(len(xy)), np.full((len(xy), 2), 5.0)])
        line = np.array([[0, 5, 0], [0, -5, 0.0]])
        grid = [(np.array([-10.0 * k, 0, 0]), np.array([1.0, 0, 0])) for k in range(1, 4)]
        return beamng_track.Way(key, {"line": line}, grid[0], grid[0], title, 60.0, grid, rows)

    def bend(x, y, r, a, b):
        t = np.radians(np.linspace(a, b, 60))
        return np.column_stack([x + r * np.cos(t), y + r * np.sin(t)])

    start, rest = [[0, 0]], bend(-100, 50, 50, 90, 270)
    lap = way("forward", np.concatenate([start, bend(300, 50, 50, -90, 90), rest, start]))
    short = way("short", np.concatenate([start, bend(100, 50, 50, -90, 90), rest, start]), "Short circuit")
    chicane = np.array([[20, 0], [40, 6], [60, 0]])
    both = way("both", np.concatenate([start, chicane, bend(100, 50, 50, -90, 90), rest, start]), "Chicane circuit")
    other = way("other", np.concatenate([start, chicane, bend(100, 50, 50, -90, 90), rest, start])[::-1], "Backwards circuit")
    main = beamng_level.Route({"s": np.arange(len(lap.road), dtype=float), "xy": lap.road[:, :2], "z": lap.road[:, 2],
                               **dict.fromkeys(("bridge", "tunnel"), np.zeros(len(lap.road), bool))},
                              {"half_left": lap.road[:, 3], "half_right": lap.road[:, 4]}, LocalFrame(0, 0, 0))
    lap.road = None
    ways = [lap, short, both, other]
    made = beamng_level.Level("oval", tmp_path / "levels" / "oval")

    roads, joins = beamng_level._layout_roads(made, main, ways[:3], "unseen")
    assert [r["name"] for r in roads] == ["route_layout_1", "route_layout_2"]  # the link they share is there once
    link, bends = (np.array(r["nodes"]) for r in roads)
    assert np.abs(link[[0, -1], :2] - [(100, 0), (100, 100)]).max() < 12 and np.abs(link[[0, -1], 1] - (0, 100)).max() < 0.1  # both ends on the lap
    assert 135 < link[:, 0].max() < 151 and bends[:, 1].max() > 5.4 and len(joins) == 4
    assert {(r["lanesLeft"], r["lanesRight"], r["oneWay"]) for r in roads} == {(1, 0, True)}
    turned = beamng_level._layout_roads(made, main, ways, "unseen")[0]  # with one that drives both the other way
    assert len(turned) == 2 and {(r["lanesLeft"], r["lanesRight"], r["oneWay"]) for r in turned} == {(1, 1, False)}

    assert beamng_level._races(made, main, "Oval", ways, PICTURES) == 3  # none the wrong way round the lap
    missions = tmp_path / "gameplay/missions/oval/aiRace"
    assert {p.name for p in missions.iterdir()} == {"forward", "short", "both"}
    gates = np.array([p["pos"][:2] for p in json.loads((missions / "both/race.race.json").read_text())["pathnodes"]])
    assert ((gates[:, 0] > 110) & (gates[:, 0] < 151)).any() and ((gates[:, 1] > 1) & (gates[:, 1] < 8)).any()  # one on each stretch of its own


def lenses(*at, turned=0.0, key="main"):
    """A street light's lens at each x, turned about its corner."""
    lens = np.array([[0.0, 6.5, 0], [0.4, 6.5, 0], [0.4, 6.5, 0.2], [0, 6.5, 0.2]])
    c, s = np.cos(turned), np.sin(turned)
    lens = lens @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    pos = np.concatenate([lens + (x, 0, 0) for x in at]).astype(np.float32)
    tri = np.concatenate([np.array([[0, 1, 2], [0, 2, 3]]) + 4 * i for i in range(len(at))])
    return Mesh("STREETLIGHT_0", street_lights.LENS[key], pos, np.zeros_like(pos), pos[:, :2], tri)


def test_lenses_side_by_side_are_a_light_each():
    mesh = lenses(0, 5, 50, turned=0.5)
    got = beamng_track.lamps(Scene(None, [mesh]))
    assert [k.kind.key for k in got] == ["main"] * 3 and np.allclose([k.at[2] for k in got], 6.5)
    want = from_ac(mesh.positions)[mesh.triangles].reshape(3, 2, 3, 3)
    for lamp in got:
        c, s = np.cos(np.radians(lamp.degrees)), np.sin(np.radians(lamp.degrees))
        back = lamp.lens @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + lamp.at  # turned as its object is, and put there
        assert min(np.abs(back - w).max() for w in want) < 1e-3
        assert np.ptp(lamp.lens[..., 0]) == pytest.approx(0.4, abs=1e-3)  # its long side along x before that


def test_a_street_light_shines_down_at_night_and_only_then(tmp_path):
    level = beamng_level.Level("x", tmp_path)
    lamps = beamng_track.lamps(Scene(None, [lenses(0, 30), lenses(60, key="local")]))
    made = {o["name"]: o for o in beamng_level._street_lights(level, lamps)}
    lit = [made[f"street_light_{i}"] for i in range(3)]
    assert [o["intensity"] for o in lit] == [beamng_level.LAMP_CD[k] for k in ("main", "main", "local")]
    assert [o["range"] for o in lit] == [street_lights.MAIN.range_m] * 2 + [street_lights.LOCAL.range_m]
    for i, o in enumerate(lit):
        x, y, z = np.array(o["rotationMatrix"]).reshape(3, 3)
        assert np.allclose(np.cross(x, y), z) and y.tolist() == [0, 0, -1]  # it shines along its own y
        assert o["nightLight"] == "1" and o["isEnabled"] is False
        lens = made[f"lamp_{i}"]
        assert lens["child"] == o["name"] and lens["instanceColor"] == [0, 0, 0, 1] and lens["useInstanceRenderData"]  # dark by day
        assert 0 < lens["position"][2] - o["position"][2] < 0.5
    assert {p.split("/")[-1] for p in level.files} == {"lens_main.dae", "lens_local.dae"}  # one shape for all of a kind
    lens = level.materials["art/shapes/lamps"]["x_lamp"]["Stages"][0]
    assert lens["instanceEmissive"] and lens["emissiveIntensityNits"] > 0


# -- timed runs -------------------------------------------------------------------------

def test_a_lap_can_be_driven_against_the_clock(level):
    root = level[0] / "gameplay/missions/the_block/timeTrial"
    assert sorted(p.name for p in root.iterdir())[0] == "forward" and level[1]["timed_runs"] == len(list(root.iterdir()))
    info, race = (json.loads((root / "forward" / n).read_text(encoding="utf-8")) for n in ("info.json", "race.race.json"))
    assert race["classification"]["closed"] and race["endNode"] == -1 and race["segments"][-1]["to"] == race["startNode"]
    assert [n["name"] for n in race["pathnodes"]] == ["Start and finish", "Split 1", "Split 2"]
    told = info["missionTypeData"]
    assert info["missionType"] == "timeTrial" and told["closed"] and told["defaultLaps"] == race["defaultLaps"] == 3
    assert told["goldTime"] < told["silverTime"] < told["bronzeTime"] and len(told) == 50  # as many as the game's own have
    assert told["goldTime"] == pytest.approx(3 * told["goldDynamicLapTimePerLap"], abs=0.2)
    assert info["startTrigger"]["level"] == "the_block"
    line = np.array(next(o for o in check.objects(level[0] / "levels/the_block") if o["name"] == "route")["nodes"])
    for p, n in zip(race["startPositions"], race["pathnodes"]):
        assert 1 < shapely.LineString(line[:, :2]).distance(shapely.Point(p["pos"][:2])) < 2  # in the left lane
        a = 2 * np.arctan2(p["rot"][2], p["rot"][3])  # clockwise from north, as the game's own turn a car
        assert np.allclose((np.sin(a), np.cos(a)), n["normal"][:2], atol=1e-4)
    for name, size in (("preview.jpg", beamng_pictures.RUN_PX), ("thumbnail.jpg", beamng_pictures.SMALL_PX)):
        with Image.open(root / "forward" / name) as im:
            assert im.size == size
    with zipfile.ZipFile(level[0] / "the_block.zip") as z:
        assert "gameplay/missions/the_block/timeTrial/forward/info.json" in z.namelist()
        assert '"TASMANIA"' in z.read("vehicles/common/licenseplates/the_block/licensePlate-default.sktemplate.json").decode()


def straight(length=12_000.0, step=10.0):
    """A road 7 m wide that runs north."""
    s = np.arange(0, length + 1, step)

    class Frame:
        e0 = n0 = h0 = 0.0
    return beamng_level.Route({"s": s, "xy": np.column_stack([0 * s, s]), "z": s / 100, "bridge": s < 0, "tunnel": s < 0},
                              {"half_left": np.full(len(s), 3.5), "half_right": np.full(len(s), 3.5)}, Frame)


# -- what the game's traffic knows of the roads -----------------------------------------------

def a_route(tmp_path, runs, limits=(), names=(), length=1000):
    """The roads the traffic knows of a straight road to the north, one run of tags for each of its equal parts."""
    work = WorkDir(tmp_path / "road")
    work.write_json("01_route", "runs.json", [{"tags": t, **({"reversed": True} if back else {})} for t, back in runs])
    work.write_json("04_mesh", "road_guide.json", {"limits": limits, "roads": names})
    s = np.arange(length + 1.0)
    c = {"s": s, "xy": np.column_stack([0 * s, s]), "z": 0 * s, "heading": np.full(len(s), np.pi / 2),
         "run": np.minimum(s * len(runs) // length, len(runs) - 1).astype(int)}

    class Frame:
        e0 = n0 = h0 = 0.0
    return work, c, Frame


def test_a_railway_leaves_a_side_road_clear_but_for_its_rails():
    # A bed a quarter of a metre high along x, in pieces of 4 m, and a road of 6 m across it on ground that rises with x.
    grid = ground.Grid(-50.0, -50.0, 1.0, 100)
    x, _ = grid.points()
    land = beamng_level.Land(grid, {}, x * 0.1, [], None, x * 0.1, {}, None, None, None)
    streets = beamng_level._side_roads([{"name": "road_1_0", "nodes": [[1, -40, 0, 6.0], [1, 40, 0, 6.0]]},
                                        {"name": "route", "nodes": [[-40, -40, 0, 6.0], [-40, 40, 0, 6.0]]}], 0.3)
    at = np.arange(-48, 49, 4.0)
    pos = np.array([(a, side, a * 0.1 + 0.25) for a in at for side in (-1.5, 1.5)])
    tri = np.array([t for i in range(0, len(pos) - 2, 2) for t in ((i, i + 2, i + 3), (i, i + 3, i + 1))])
    bed = formats.Part("x", pos, np.tile([0.0, 0.0, 1.0], (len(pos), 1)), pos[:, :2], tri)

    def area(p):
        rings = shapely.linearrings(p.pos[p.tri][:, :, :2])
        assert shapely.is_ccw(rings).all()  # seen from above
        return shapely.area(shapely.polygons(rings)).sum()
    off, on = beamng_level._railway(bed, land, streets, steel=False)
    assert on is None and area(off) == pytest.approx(96 * 3 - 6.6 * 3, abs=1.5)
    left = off.pos[np.unique(off.tri)]
    assert np.abs(left[:, 0] - 1).min() > 2.8 and np.allclose(left[:, 2], left[:, 0] * 0.1 + 0.25) and np.allclose(off.uv, off.pos[:, :2])
    off, on = beamng_level._railway(bed, land, streets, steel=True)
    assert area(off) + area(on) == pytest.approx(96 * 3) and np.allclose(on.pos[:, 2], on.pos[:, 0] * 0.1 + 0.02)
    beside = dataclasses.replace(bed, pos=pos + [0, 60, 0])  # past the road's end
    assert beamng_level._railway(beside, land, streets, steel=True) == (beside, None)


def test_only_what_lies_across_an_edge_is_cut_small():
    """A track along a street was cut to half-metre pieces all the way: 90 km of it in Melbourne came to 5.7 million triangles."""
    pos = np.array([(0, 0, 0), (40, 0, 0), (40, 3, 0), (0, 3, 0), (60, 0, 0), (60, 3, 0), (90, 0, 0), (90, 3, 0)], float)
    strip = formats.Part("x", pos, np.tile([0.0, 0.0, 1.0], (8, 1)), pos[:, :2], np.array([(0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2), (4, 6, 7), (4, 7, 5)]))
    region = shapely.box(30, -5, 70, 8)
    shapely.prepare(region)
    off, on = ground.parted(strip, region)
    size = [shapely.area(shapely.polygons(p.pos[p.tri][:, :, :2])) for p in (off, on)]
    edge = np.minimum(*(np.abs(off.pos[off.tri][:, :, 0].mean(axis=1) - x) for x in (30, 70)))
    assert sum(size[0]) == pytest.approx(50 * 3, abs=1) and sum(size[1]) == pytest.approx(40 * 3, abs=1)
    assert size[1].max() == 30 and (size[1] == 30).sum() == 2  # the piece that's all inside is as it was
    assert size[0][edge < 0.1].max() < 0.13
    assert len(off.tri) < 250 and len(off.pos) < len(off.tri)  # neighbours share the points they're cut at
    whole, none = ground.parted(strip, shapely.box(200, 0, 210, 8))
    assert whole is strip and none is None
    none, whole = ground.parted(strip, shapely.box(-10, -10, 100, 10))
    assert none is None and np.array_equal(whole.tri, strip.tri)


def creek(xy, half=10.0, deep=4.0, slope=1.0):
    """Ground at 0 with a creek along y, whose banks go down from `half` m off x = 0."""
    return -np.clip((half - np.abs(np.asarray(xy, float)[:, 0])) * slope, 0, deep)


def a_way(points, nodes, width=6.0, bridge=False):
    return side_bridges.Way(np.array(points, float), tuple(nodes), width, bridge)


def test_a_side_road_s_bridge_goes_from_bank_to_bank():
    # The map has the bridge a little short: its ends are down the banks.
    ways = [a_way([(-60, 0), (-8, 0)], (1, 2)), a_way([(8, 0), (-8, 0)], (3, 2), bridge=True), a_way([(8, 0), (30, 0), (60, 5)], (3, 4, 5))]
    b, = side_bridges.find(ways, creek)
    assert b.ways == [1] and sorted(b.onto) == [0, 2] and b.width == 6
    assert 10 <= -b.line[:, 0].min() < 13 and 10 <= b.line[:, 0].max() < 13
    assert (b.top >= creek(b.line)).all() and np.ptp(b.top) < 0.3 and b.gap.max() == pytest.approx(4, abs=0.3)
    up = b.height(np.array([(0, 0), (-9, 0), (0, 4), (-40, 0)]))
    assert np.isfinite(up[:2]).all() and np.isnan(up[2:]).all()  # on its middle line alone
    # Its asphalt starts as low as the ground: 8 cm within 2 m was a bump at the start of each bridge.
    seal = np.concatenate([p.pos for p in side_bridges.pieces(b)[0]])
    out = np.minimum(seal[:, 0] - b.line[:, 0].min(), b.line[:, 0].max() - seal[:, 0])
    assert (seal[:, 2] <= 0.005 + 0.08 * out / side_bridges.UP_OVER_M).all() and seal[:, 2].max() > 0.05
    # A barrier all along both sides.
    rails = np.concatenate([p.pos for p in side_bridges.pieces(b)[2]])
    for side in (rails[rails[:, 1] > 3], rails[rails[:, 1] < -3]):
        assert np.ptp(side[:, 0]) > np.ptp(b.line[:, 0]) - 1.5 and side[:, 2].min() > 0
    # Height data with the bridge's own top in it needs none, and a road that goes through the water isn't one.
    assert not side_bridges.find(ways, lambda xy: np.zeros(len(xy)))
    assert not side_bridges.find([dataclasses.replace(w, bridge=False) for w in ways], creek)


def test_a_low_bridge_is_over_its_water():
    """The ramps of a road along Brisbane's river had 0.6 m of ground in the heights, and the river stands at 1.1."""
    ways = [a_way([(-60, 0), (-12, 0)], (1, 2)), a_way([(-12, 0), (0, 0)], (2, 3), bridge=True), a_way([(0, 0), (12, 0)], (3, 4), bridge=True),
            a_way([(12, 0), (60, 0)], (4, 5))]
    low = lambda xy: np.where(np.abs(np.asarray(xy, float)[:, 0]) < 10, -0.4, 0.2)  # noqa: E731
    assert not side_bridges.find(ways, low)
    b, = side_bridges.find(ways, low, least=lambda xy: np.where(np.abs(xy[:, 0]) < 10, 0.3, -np.inf))
    assert b.ways == [1, 2] and np.ptp(b.line[:, 0]) >= 24
    assert (b.top[np.abs(b.line[:, 0]) < 10] >= 0.3).all() and b.top[[0, -1]] == pytest.approx(0.2, abs=0.01)


def test_a_ramp_that_crosses_the_route_goes_over_it_or_under_it():
    """The heights are the ground's, 5 m under a motorway's ramps: three of Brisbane's crossed the route on its own height."""
    s = np.arange(0.0, 211)
    line = np.column_stack([s - 150, 0 * s])  # over the route at 150 m
    near = shapely.MultiLineString([[(0, -50), (0, 50)]])

    def crossing(top: float, road: float, layers=("2", "1"), at: float = 0.0):
        b = side_bridges.Bridge(line + (at, 0), np.full(211, top), 4.0, np.full(211, 3.0), [0], [], shapely.Point(), np.full(211, top - 3.0))
        ways = [a_way([(-150 + at, 0), (60 + at, 0)], (1, 2), bridge=True), a_way([(0, -50), (0, 50)], (3, 4))]
        drawn = [{"id": k, "tags": {"bridge": "yes"} | ({"layer": n} if n else {})} for k, n in enumerate(layers)]
        levels = [beamng_level._way_layer(way["tags"]) for way in drawn]
        return b, beamng_level.Mapped(drawn, ways, {3, 4})._clear_of(b, near, lambda xy: np.full(len(xy), road), levels, {1})
    b, clear = crossing(12.0, 12.5)
    over = np.abs(b.line[:, 0]) < 3
    assert (clear.top[over] >= 12.5 + side_bridges.DEPTH_M + 4.6 - 0.02).all() and clear.top[[0, -1]] == pytest.approx(12.0)
    assert np.abs(np.diff(clear.top)).max() <= side_bridges.STEEPEST and clear.gap == pytest.approx(clear.top - 9)
    for top, road, layers, at in ((20.0, 12.0, ("1", "1"), 0), (6.0, 12.5, ("1", "2"), 0), (6.0, 12.5, ("2", "1"), -55),  # room for it as it is
                                  (12.0, 12.5, ("2", "1"), 160)):  # and nowhere near the route
        b, clear = crossing(top, road, layers, at)
        assert clear is b
    assert crossing(12.0, 12.5, ("1", "2"))[1] is None and crossing(12.0, 12.5, ("", "x"))[1] is None  # it isn't the higher one
    assert crossing(12.0, 12.5, at=-55)[1] is None  # its end is 5 m past the route: too steep


def test_an_overpass_has_room_for_what_goes_under_it():
    """The heights have neither a cutting nor a viaduct: 61 of a hundred places in Brisbane where a side road's bridge crosses another
    road had no room for a car."""
    def bridge(k: int, line, z: float) -> side_bridges.Bridge:
        line = np.array(line, float)
        s = np.linspace(0, 1, int(np.hypot(*(line[-1] - line[0]))) + 1)[:, None]
        return side_bridges.Bridge(line[0] + s * (line[-1] - line[0]), np.full(len(s), z), 8.0, np.full(len(s), 0.9), [k], [], shapely.Point(), np.full(len(s), z - 0.9))
    ways = [a_way([(0, 0), (300, 0)], (1, 2), bridge=True), a_way([(150, -200), (150, 200)], (3, 4), bridge=True),
            a_way([(80, -20), (80, 20)], (5, 6)), a_way([(6, -20), (6, 20)], (7, 8)), a_way([(140, 60), (160, 60)], (9, 10)),
            a_way([(265, -20), (265, 20)], (11, 12)), a_way([(200, -20), (200, 20)], (2, 14))]
    found = [bridge(0, ways[0].line, 1.0), bridge(1, ways[1].line, 1.0)]
    level = lambda xy: np.zeros(len(xy))  # noqa: E731
    low, high = side_bridges.over_roads(found, ways, [1, 2, 0, 0, 0, 0, 0], level, set())
    at = lambda b, *xy: float(b.height(np.array([xy], float))[0]) - side_bridges.DEPTH_M  # noqa: E731
    assert at(low, 80, 0) >= 4.6 - 0.05 and at(high, 150, 60) >= 4.6 - 0.05
    assert at(high, 150, 0) - at(low, 150, 0) >= 4.6 + side_bridges.DEPTH_M - 0.05  # the higher layer's over the lower's deck
    assert at(low, 6, 0) < 0.5 and 3.0 - 0.05 <= at(low, 265, 0) < 4.5  # too near its end, and room for a car but not for a truck
    for b in (low, high):
        slope = np.diff(b.top) / np.diff(b.s)
        assert b.top[[0, -1]] == pytest.approx(1.0) and np.abs(slope).max() <= side_bridges.STEEPEST + 1e-6
        assert np.abs(np.diff(slope)).max() < 0.03 and b.gap == pytest.approx(b.top - 0.1)  # a curve at its foot and at its crest
    assert side_bridges.over_roads(found, ways, [1, 2, 0, 0, 0, 0, 0], level, {0, 1}) == found  # the route's own track has those
    low, high = side_bridges.over_roads(found, ways, [0, 0, *[3] * 5], level, set())  # which of two bridges is higher isn't known, but the rest is on the ground
    assert at(low, 80, 0) >= 4.6 - 0.05 and at(high, 150, 60) >= 4.6 - 0.05 and at(high, 150, 0) < 4.6 + side_bridges.DEPTH_M


def test_where_an_overpass_has_no_length_to_be_lifted_it_is_level_with_what_it_crosses():
    """Turbot Street came down from one crossing to 1.7 m over the next, and stood 1 m over a street that turns off it there."""
    line = np.column_stack([np.arange(241.0), np.zeros(241)])
    dip = lambda xy: 5 - 2.5 * np.sin(np.clip(xy[:, 0], 0, 160) / 160 * np.pi)  # noqa: E731
    ways = [a_way([(0, 0), (220, 0), (240, 0)], (1, 2, 3), bridge=True), a_way([(60, -30), (60, 30)], (4, 5)),
            a_way([(172, -30), (172, 30)], (6, 7)), a_way([(205, -30), (205, 30)], (8, 9)), a_way([(220, 0), (220, 30)], (2, 10))]
    top = np.full(241, 5.4)
    b = side_bridges.Bridge(line, top, 8.0, top - dip(line), [0], [], shapely.Point(), dip(line))
    up, = side_bridges.over_roads([b], ways, [2, 0, 0, 0, 0], dip, set())
    assert up.top[57:64].min() - dip(np.array([[60.0, 0]]))[0] >= 4.6 + side_bridges.DEPTH_M - 0.05  # there's length for this one
    for at in (172, 205, 220):
        assert up.top[at - 2:at + 3] == pytest.approx(5.0, abs=side_bridges.MEETS_M)
    assert (up.top >= dip(line)).all() and np.abs(np.diff(up.top)).max() <= side_bridges.STEEPEST + 1e-6
    rails = np.concatenate([p.pos for p in side_bridges.pieces(up)[2]])
    for way in ways[2:4]:  # and no barrier across them
        assert not shapely.contains_xy(shapely.LineString(way.line).buffer(way.width / 2), rails[:, 0], rails[:, 1]).any()
    assert up.needed and not dataclasses.replace(b, gap=np.full(241, 0.1), top=dip(line) + 0.1).needed
    flat, = side_bridges.over_roads([b], ways, [2, 0, 0, 0, 0], dip, set(), lift=False)  # as where a lift would take the route's own room
    assert flat.top[57:64] == pytest.approx(dip(line)[57:64], abs=side_bridges.MEETS_M) and (flat.top <= b.top + 1e-6).all()


def test_a_road_on_the_ground_lies_over_the_water_it_is_mapped_in():
    grid = ground.Grid(0.0, 0.0, 1.0, 101)
    x, y = grid.points()
    road = np.abs(y - 50) < 4
    z = np.select([x < 20, x < 40, x < 60, x < 80], [5.0, -0.2, 1.4, -9.0], 5.0).astype(np.float32)
    water_ = np.where((x >= 40) & (x < 80), 1.0, np.nan)  # a creek with a road over its culvert, and a lake that drowned a road
    on, up = ground.causeways(z, water_, 0.0, x != 50, lambda some: road[some])
    assert np.array_equal(on, road & (x >= 20) & (x < 60) & (x != 50))
    assert up[on & (x < 40)] == pytest.approx(0.3) and up[on & (x >= 40)] == pytest.approx(1.4) and np.array_equal(up[~on], z[~on])
    assert ground.under_water(z, water_, 0.0)[50, [0, 30, 50, 70, 90]] == pytest.approx([np.nan, 0, 1, 1, np.nan], nan_ok=True)
    assert np.array_equal(ground.under_water(z, water_, None), water_, equal_nan=True)


def test_no_barrier_of_a_side_road_s_bridge_stands_on_the_route_s_lanes():
    """A bridge that leaves a road along x at a flat angle, over a creek."""
    s = np.arange(-100.0, 101)
    route = beamng_level.Route({"s": s + 100, "xy": np.column_stack([s, 0 * s]), "z": 0 * s, "bridge": s > 0, "tunnel": s > 999},
                               {"half_left": np.where(s < 0, 3.5, 7.0), "half_right": np.full(len(s), 3.0)}, LocalFrame(0, 0, 0))
    lanes = route.lanes((0, 0), 30, 0.5)
    assert lanes.bounds == pytest.approx((-30, -3.5, 30, 7.5)) and lanes.area == pytest.approx(30 * 7.5 + 30 * 11, abs=4)
    ways = [a_way([(0, 0), (40, 14), (80, 50)], (1, 2, 3), bridge=True), a_way([(80, 50), (120, 90)], (3, 4))]
    b, = side_bridges.find(ways, lambda xy: np.where((xy[:, 0] > 5) & (xy[:, 0] < 75), -6.0, 0.0), {1: (0.0, 5.0)})

    def on_lanes() -> int:
        _, concrete, steel = side_bridges.pieces(b)
        up = np.concatenate([p.pos for p in (*concrete, *steel)])
        return int(shapely.contains_xy(route.lanes((0, 0), 60), *up[up[:, 2] > 0.3, :2].T).sum())
    assert on_lanes() > 0
    b.open_to = shapely.union(b.open_to, route.lanes((0, 0), 60, 0.5))
    assert on_lanes() == 0


def test_a_side_road_s_deck_doesn_t_burst_tyres():
    # In the game a tyre pressed 3 cm into the asphalt was pushed on down by its underside, and all four burst.
    ways = [a_way([(-60, 0), (-10, 0)], (1, 2)), a_way([(-10, 0), (10, 0)], (2, 3), bridge=True), a_way([(10, 0), (60, 0)], (3, 4))]
    b, = side_bridges.find(ways, creek)
    seal, concrete, _ = side_bridges.pieces(b)
    assert all((p.nrm[p.tri, 2] > 0.9).all() for p in seal)
    top = max(p.pos[:, 2].max() for p in seal)
    for p in concrete:
        z = p.pos[p.tri][..., 2][(p.nrm[p.tri[:, 0], 2] < -0.5) & (np.abs(p.pos[p.tri][..., 1]).max(axis=1) < b.width / 2)]
        assert not len(z) or z.max() < top - 0.3
    # It lies on the ground at both ends, and the concrete is under it all the way.
    ends = np.concatenate([p.pos[np.unique(p.tri)] for p in seal])
    ends = ends[np.isin(ends[:, 0], (ends[:, 0].min(), ends[:, 0].max()))]
    assert np.allclose(ends[:, 2], creek(ends), atol=0.01)
    assert concrete[0].pos[:, 2].max() < top - 0.04


@pytest.mark.parametrize("turn_deg, width", [(3, 14.0), (25, 6.0), (40, 14.0)])
def test_a_bridge_s_deck_doesn_t_fold_at_a_corner(turn_deg, width):
    on = np.array([np.cos(np.radians(turn_deg)), np.sin(np.radians(turn_deg))])
    corner = np.array([2.03, 0.0])  # close to one of the points along it
    ways = [a_way([(-60, 0), (-15, 0)], (1, 2), width), a_way([(-15, 0), corner, corner + 13 * on], (2, 3, 4), width, bridge=True),
            a_way([corner + 13 * on, corner + 60 * on], (4, 5), width)]
    b, = side_bridges.find(ways, lambda xy: creek(xy, 10.0, 3.0))
    seal, concrete, _ = side_bridges.pieces(b)
    for piece, looks_down in ((seal[0], False), (concrete[0], True)):
        p = piece.pos[piece.tri]
        up = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2] / 2
        assert (up[up > 0].sum() == pytest.approx(-up[up < 0].sum(), rel=0.01)) if looks_down else (up > 0).all()
    assert shapely.distance(shapely.LineString(b.line), shapely.Point(corner)) < 1.0


def test_a_bridge_ends_past_the_lip_of_its_bank():
    # The ground goes on up past the bridge's end: by 0.22 m within a metre on one side, and by 0.4 m over 4 m on the other.
    def bank(xy):
        x = np.asarray(xy, float)[:, 0]
        return creek(xy) + 0.22 * np.clip(-x - 11, 0, 1) + 0.1 * np.clip(x - 11, 0, 4)
    ways = [a_way([(-60, 0), (-10, 0)], (1, 2)), a_way([(-10, 0), (10, 0)], (2, 3), bridge=True), a_way([(10, 0), (60, 0)], (3, 4))]
    b, = side_bridges.find(ways, bank)
    assert -13 <= b.line[:, 0].min() <= -12 and 14 <= b.line[:, 0].max() <= 15.5
    assert b.top[[0, -1]] == pytest.approx(sorted([0.22, 0.4], reverse=b.line[0, 0] > 0), abs=0.03)
    # A road that climbs steadily from the water is met where the bank ends.
    b, = side_bridges.find(ways, lambda xy: creek(xy) + 0.08 * np.clip(np.abs(np.asarray(xy, float)[:, 0]) - 10, 0, None))
    assert np.abs(b.line[:, 0]).max() < 12


def test_a_bridge_that_the_map_ends_on_the_level_below_its_bank_goes_up_it():
    """Mayoral Drive's in Auckland ended by the road below, 4 m before a bank of 30 %, and the street ran down it."""
    ground = lambda xy: np.interp(xy[:, 0], [-32, -22, -14, 14, 15, 60], [0, -4, -4, -4, 0, 0])  # noqa: E731
    ways = [a_way([(-60, 0), (-18, 0)], (1, 2)), a_way([(-18, 0), (16, 0)], (2, 3), bridge=True), a_way([(16, 0), (60, 0)], (3, 4))]
    b, = side_bridges.find(ways, ground)
    assert -35 < b.line[:, 0].min() < -30 and b.top[b.line[:, 0].argmin()] == pytest.approx(0, abs=0.1)


def test_a_string_pulled_tight_lies_over_every_bump():
    s = np.arange(7.0)
    assert np.allclose(side_bridges.tight(s, np.array([0, -5, -5, 2, -5, -5, 1.0])), [0, 2 / 3, 4 / 3, 2, 5 / 3, 4 / 3, 1])
    assert np.allclose(side_bridges.tight(s, np.full(7, 3.0)), 3)


def test_bridges_that_meet_over_the_water_meet_at_one_height():
    high = lambda xy: np.where(xy[:, 0] < 0, 0, 6) + creek(xy, 50.0, 20.0)  # noqa: E731
    ways = [a_way([(-70, 0), (-52, 0)], (1, 2)), a_way([(-52, 0), (0, 0)], (2, 3), bridge=True), a_way([(0, 0), (52, 0)], (3, 4), 10, bridge=True),
            a_way([(52, 0), (70, 0)], (4, 5)), a_way([(-52, 40), (0, 0)], (6, 3), bridge=True), a_way([(-70, 40), (-52, 40)], (7, 6))]
    found = side_bridges.find(ways, high)
    assert len(found) == 3
    there = [float(b.height(np.array([[0.0, 0.0]]))[0]) for b in found]
    assert np.ptp(there) < 0.01 and 1.5 < there[0] < 4.5
    # Another's asphalt has no barrier across it.
    main = next(b for b in found if b.ways == [1])
    _, concrete, steel = side_bridges.pieces(main)
    other = shapely.LineString([(-52, 40), (0, 0)]).buffer(2.9)
    rails = np.concatenate([p.pos for p in steel])
    assert not shapely.contains_xy(other, rails[:, 0], rails[:, 1]).any()
    assert rails[:, 0].min() < -50


def test_bridges_that_meet_over_a_bank_do_too():
    """One went on over the next as far as the bank under both, and was as high there as it should have been where they meet. In Auckland
    that was 8 m further on, and a step of 0.4 m and of 1 m where two pairs of them met."""
    bank = lambda xy: np.interp(xy[:, 0], [-60, -59, -5, 8, 60], [0, -6, -6, 5, 6])  # noqa: E731
    ways = [a_way([(-70, 0), (-60, 0)], (1, 2)), a_way([(-60, 0), (0, 0)], (2, 3), bridge=True), a_way([(0, 0), (60, 0)], (3, 4), 10, bridge=True),
            a_way([(60, 0), (70, 0)], (4, 5)), a_way([(-60, 40), (0, 0)], (6, 3), bridge=True), a_way([(-70, 40), (-60, 40)], (7, 6))]
    found = side_bridges.find(ways, bank)
    assert len(found) == 3 and np.ptp([float(b.height(np.array([[0.0, 0.0]]))[0]) for b in found]) < 0.01


def test_a_bridge_goes_on_over_the_map_s_edge():
    """Auckland's motorway goes on to the Newmarket Viaduct 90 m before the map ends. On the ground it fell 3 m off the bank there, and
    9 km of motorway that lead to it had no traffic."""
    valley = lambda xy: np.interp(xy[:, 0], [0, 5, 12, 60], [0, 0, -9, -12])  # noqa: E731
    box = shapely.box(-100, -100, 60, 100)
    road, line = a_way([(-60, 0), (0, 0)], (1, 2), 12), np.array([(0, 0), (40, 0), (200, 0), (400, 0)], float)
    for way, nodes in ((line, (2, 3, 4, 5)), (line[::-1], (5, 4, 3, 2))):
        part = side_bridges.cut_off(a_way(way, nodes, 12), box, -7)
        assert part.bridge and part.cut == -7 and sorted(part.nodes) == [-7, 2, 3]
        assert dict(zip(part.nodes, part.line[:, 0].tolist())) == {2: 0, 3: 40, -7: 60}
        b, = side_bridges.find([road, part], valley)
        assert np.abs(b.top).max() < 0.1 and b.line[:, 0].max() == pytest.approx(60)  # level, as far as the map goes
        # It ends 12 m up, so there's a barrier across it, from one side of it to the other, and room for a car to stop at the road's end.
        for more in (None, np.tile([0.0, 2.0], (len(b.line), 1))):
            _, concrete, _ = side_bridges.pieces(b, more=more)
            across = [c.pos for c in concrete if np.ptp(c.pos[:, 0]) < 1 and np.ptp(c.pos[:, 1]) > 10]
            assert len(across) == 1 and 63.8 < across[0][:, 0].min() and across[0][:, 0].max() < 65.01 and across[0][:, 2].max() > 0.7
            sides = sorted(np.abs([across[0][:, 1].min(), across[0][:, 1].max()]) - np.abs(across[0][:, 1]).min())
            assert sides[1] - sides[0] == pytest.approx(0 if more is None else 2, abs=0.05)
    # Two in a row, and one with nothing but the ground to go by.
    first, second = a_way(line[:2], (2, 3), 12, bridge=True), side_bridges.cut_off(a_way(line[1:], (3, 4, 5), 12), box, -7)
    b, = side_bridges.find([road, first, second], valley)
    assert np.abs(b.top).max() < 0.1
    alone = [dataclasses.replace(second, line=np.array([(60.0, 50), (60, 0)]), nodes=(8, -7)), dataclasses.replace(second, line=np.array([(60.0, 50), (0, 90)]), nodes=(8, -9), cut=-9)]
    deep = lambda xy: valley(xy) - 40  # noqa: E731
    found = side_bridges.find(alone, deep)
    assert found and all(np.abs(b.top[[0, -1]] - deep(b.line[[0, -1]])).max() < 0.1 for b in found)
    # All of it inside, or none of its ends: it stays as it was.
    assert side_bridges.cut_off(a_way(line[:2], (2, 3)), box, -7) is None and side_bridges.cut_off(a_way(line[2:], (4, 5)), box, -7) is None


def test_a_motorway_s_bridge_begins_where_its_bank_does():
    """The heights fell from 51 to 46 m over the 40 m before the Newmarket Viaduct's mapped end, no steeper than a street can be."""
    drawn_out = lambda xy: np.interp(xy[:, 0], [-60, -40, -30, -8, 0, 1, 60, 61, 100], [51, 50.9, 50.2, 46.7, 46, 44, 44, 50, 50])  # noqa: E731
    road, bridge, on = a_way([(-90, 0), (0, 0)], (1, 2), 12), a_way([(0, 0), (61, 0)], (2, 3), 12, bridge=True), a_way([(61, 0), (90, 0)], (3, 4), 12)
    b, = side_bridges.find([dataclasses.replace(w, even=True) for w in (road, bridge, on)], drawn_out)
    assert -42 < b.line[:, 0].min() < -28 and b.top.min() > 49.5
    b, = side_bridges.find([road, bridge, on], drawn_out)
    assert b.line[:, 0].min() > -10  # a street that's as steep is a street


def test_two_bridges_with_a_little_ground_between_them_meet():
    """The way on from North Quay in Brisbane goes from one bridge to the next over 58 m of road, whose banks took all but 10 m of it."""
    two = lambda xy: np.interp(xy[:, 0], [-41, -40, -4, 14, 16, 40, 60, 61], [9, 0, 0, 6, 5.6, 0, 0, 3])  # noqa: E731
    ways = [a_way([(-60, 0), (-40.5, 0)], (1, 2)), a_way([(-40.5, 0), (0, 0)], (2, 3), bridge=True), a_way([(0, 0), (30, 0)], (3, 4)),
            a_way([(60.5, 0), (30, 0)], (5, 4), bridge=True), a_way([(60.5, 0), (80, 0)], (5, 6))]
    one, other = sorted(side_bridges.find(ways, two), key=lambda b: b.line[:, 0].min())
    ends = one.line[one.line[:, 0].argmax()], other.line[other.line[:, 0].argmin()]
    assert ends[0] == pytest.approx(ends[1]) and 13 <= ends[0][0] <= 16  # on the top of the bank
    assert np.ptp([float(b.height(ends[0][None])[0]) for b in (one, other)]) < 0.01 and set(one.onto) & set(other.onto) == {2}
    # Not over a street that meets the road there.
    apart = side_bridges.find([*ways[:2], a_way([(0, 0), (15, 0), (30, 0)], (3, 9, 4)), *ways[3:], a_way([(15, 0), (15, 50)], (9, 10))], two)
    assert np.diff(sorted(x for b in apart for x in (b.line[:, 0].min(), b.line[:, 0].max()))[1:3])[0] > 5


def test_a_road_that_goes_on_to_a_bridge_before_its_own_end_is_on_the_bridge():
    """A motorway's bridge begins at the top of its bank, 40 m before the map's. The ground under those 40 m is no step in the road."""
    drawn_out = lambda xy: np.interp(xy[:, 0], [-60, -40, -30, -8, 0, 1, 60, 61, 100], [51, 50.9, 50.2, 46.7, 46, 44, 44, 50, 50])  # noqa: E731
    ways = [dataclasses.replace(w, even=True) for w in (a_way([(-90, 0), (0, 0)], (1, 2), 12), a_way([(0, 0), (61, 0)], (2, 3), 10, bridge=True))]
    deck, = side_bridges.find(ways, drawn_out)
    bank = lambda xy: drawn_out(xy) - 3 * (np.abs(xy[:, 1]) > 4) * (xy[:, 0] > -30)  # noqa: E731
    x = np.arange(-90, 1, 5.0)
    nodes = np.column_stack([x, 0 * x, np.where(np.isfinite(up := deck.height(np.column_stack([x, 0 * x]))), up, drawn_out(np.column_stack([x, 0 * x]))), 0 * x + 12])
    road = {"name": "road_1_0", "material": "x_side_road", "nodes": nodes.tolist(), "drivability": 1.0, "lanesLeft": 0, "lanesRight": 3, "position": nodes[0, :3].tolist()}
    assert beamng_level._stepped([road], [bank]) == {"road_1_0"} and not beamng_level._stepped([road], [drawn_out], [deck])
    none = beamng_level.Walls(np.zeros((0, 3, 3)))
    narrow, wide = (min(n[3] for n in beamng_level._between_houses([road], none, set(), bank, decks)[0]["nodes"]) for decks in ((), [deck]))
    assert narrow < 7.9 < wide  # nearly as wide as the bridge
    # So it is where the bridge goes on over it by a few metres, with only the road's last node on it. A step before the bridge is one.
    x = np.array([-24.0, -16, -8, 0])
    road |= {"nodes": np.column_stack([x, 0 * x, 0 * x + 46, 0 * x + 8]).tolist()}
    down = lambda xy: np.where(xy[:, 0] > to, 43.0, 46.0)  # noqa: E731
    for over in (1.5, 5.0):
        at = np.arange(-over, 36)
        short = side_bridges.Bridge(np.column_stack([at, 0 * at]), 0 * at + 46, 8.0, 0 * at + 46, [1], [0], shapely.Point(), 0 * at)
        to = 0.1 - over
        assert beamng_level._stepped([road], [down]) == {"road_1_0"} and not beamng_level._stepped([road], [down], [short])
        to = -over - 2.0
        shelf = lambda xy: np.where(xy[:, 0] > to, 45.0, 46.0)  # noqa: E731
        assert beamng_level._stepped([road], [shelf], [short]) == {"road_1_0"}
        # A ramp in Brisbane ends on the route's own bridge, 16 m over the ground.
        assert not beamng_level._stepped([road], [lambda xy: np.full(len(xy), 30.0)], [dataclasses.replace(short, line=short.line - (20, 0))])
    # A street under it has the ground, not the deck.
    under = np.array([(-20.0, -40, 48, 6), (-20, 0, 48, 6), (-20, 40, 48, 6)])
    assert beamng_level._with_decks(under, [deck], bank) is bank


def test_two_bridges_that_a_road_forks_into_each_begin_on_its_ground():
    """As one, they were a deck from the one's far end to the other's: 5 m over the road that comes to them, by Turbot Street."""
    high = lambda xy: np.interp(xy[:, 0], [0, 10, 11, 49, 50], [2.0, 2.0, -4.0, -4.0, 7.0])  # noqa: E731
    ways = [a_way([(-40, 0), (0, 0)], (1, 2)), a_way([(0, 0), (60, 12)], (2, 3), bridge=True), a_way([(0, 0), (60, -12)], (2, 4), bridge=True),
            a_way([(60, 12), (90, 18)], (3, 5)), a_way([(60, -12), (90, -18)], (4, 6))]
    found = side_bridges.find(ways, high)
    assert sorted(b.ways for b in found) == [[1], [2]]
    for b in found:
        assert abs(float(b.height(np.array([[1.0, 0.0]]))[0]) - 2) < 0.3  # its road's height, and up from there
        assert float(b.height(np.array([[30.0, 6.0 if b.ways == [1] else -6.0]]))[0]) > 3.5
        other = shapely.LineString(ways[3 - b.ways[0]].line).buffer(2.9)
        rails = np.concatenate([p.pos for p in side_bridges.pieces(b)[2]])
        assert not shapely.contains_xy(other, rails[:, 0], rails[:, 1]).any()  # and no barrier across the other
    # Two that go straight on are one deck still, with another road at the place they meet.
    straight = [*ways[:2], a_way([(60, 12), (120, 24)], (3, 7), bridge=True), a_way([(60, 12), (60, 60)], (3, 5))]
    assert sorted(side_bridges.find(straight, lambda xy: np.where(np.abs(xy[:, 0] - 60) < 50, -4.0, 2.0))[0].ways) == [1, 2]


def test_a_way_is_on_its_own_deck_whichever_others_go_on_to_it():
    """In Brisbane a freeway was drawn on the ground under its own deck, as one that forks from it came later in the list: the game's
    cars had a step of 4 m at the fork."""
    def deck(ways: list, onto: list, x0: float, x1: float, z: float) -> side_bridges.Bridge:
        line, two = np.array([[x0, 0.0], [x1, 0.0]]), np.full(2, 9.0)
        return side_bridges.Bridge(line, np.full(2, z), 8.0, two, ways, onto, shapely.Point(), two)
    own, fork, far = deck([4, 5], [], 0, 100, 10.0), deck([6], [5, 7], 100, 160, 10.5), deck([8], [7], 200, 240, 12.0)
    for bridges in ([own, fork, far], [far, fork, own]):
        on = side_bridges.carrying(bridges)
        assert on[4] == [own] and on[5] == [own, fork] and on[6] == [fork] and set(map(id, on[7])) == {id(fork), id(far)}
        assert set(on) == {4, 5, 6, 7, 8}


def test_a_bridge_s_columns_stand_beside_the_road_below():
    ways = [a_way([(-90, 0), (-60, 0)], (1, 2)), a_way([(-60, 0), (60, 0)], (2, 3), bridge=True), a_way([(60, 0), (90, 0)], (3, 4))]
    b, = side_bridges.find(ways, lambda xy: creek(xy, 60.0, 8.0))
    feet = lambda below: sorted({round(float(p.pos[:, 0].mean())) for p in side_bridges.pieces(b, below)[1]  # noqa: E731
                                 if np.ptp(p.pos[:, 2]) > 5 and np.ptp(p.pos[:, 0]) < 3})
    assert len(feet(None)) == 5 and 0 in feet(None)
    assert feet(shapely.LineString([(0, -50), (0, 50)]).buffer(4)) == [x for x in feet(None) if x]


def test_a_bridge_is_a_road_on_the_ground_where_it_is_level_with_a_street():
    """As a deck it was flat across, and a street came up to its side 0.9 m lower."""
    line = np.column_stack([np.arange(201.0), np.zeros(201)])
    ways = [a_way([(0, 0), (90, 0)], (1, 2), bridge=True), a_way([(200, 0), (90, 0)], (3, 2), bridge=True), a_way([(120, -30), (120, 30)], (4, 5)),
            a_way([(100, -30), (100, 30)], (6, 7)), a_way([(190, -30), (190, 30)], (8, 9)), a_way([(200, 0), (240, 0)], (3, 10))]
    dip = lambda xy: 5 - 4.0 * np.exp(-((xy[:, 0] - 50) / 25) ** 2)  # noqa: E731
    b = side_bridges.Bridge(line, np.full(201, 5.4), 8.0, 5.4 - dip(line), [0, 1], [], shapely.Point(), dip(line))
    up, = side_bridges.over_roads([b], ways, [1, 1, 0, 0, 0, 0], dip, set(), lift=False)
    (a, z), (c, d) = up.level  # the first two are one, and the last goes on to the bridge's end
    assert 90 < a < 97 and 123 < z < 128 and 183 < c < 187 and d == 200
    drawn = [{"id": k, "tags": {"highway": "residential", **({"bridge": "yes", "layer": "1"} if w.bridge else {})}} for k, w in enumerate(ways)]
    mapped = beamng_level.Mapped(drawn, ways, set())
    assert mapped._cut([up]) and not mapped._cut([])
    assert [w.bridge for w in mapped.ways] == [True, False, True, False, True, False, False, False, False]
    assert [way["tags"].get("bridge", "no") == "yes" for way in mapped.drawn] == [w.bridge for w in mapped.ways]
    parts = mapped.ways[1:5]  # the second way, from its own first node to its last
    assert [p.line[0, 0] for p in parts] == pytest.approx([200, c, z, a], abs=0.1) and parts[-1].line[-1, 0] == 90
    assert parts[0].nodes[0] == 3 and parts[-1].nodes[-1] == 2 and all(p.nodes[-1] == q.nodes[0] < 0 for p, q in itertools.pairwise(parts))
    assert len({way.get("key", way["id"]) for way in mapped.drawn}) == 9 and [way["id"] for way in mapped.drawn] == [0, 1, 1, 1, 1, 2, 3, 4, 5]


def test_a_viaduct_keeps_the_start_it_climbs_over_the_route_from(monkeypatch):
    """Sydney's Western Distributor was a road on the ground for 40 m where a street goes across, and from there it was too steep to clear the
    route: 500 m of it had no deck, and a building stood across it."""
    ways = [a_way([(0, 0), (200, 0)], (1, 2), bridge=True), a_way([(0, 50), (200, 50)], (3, 4), bridge=True)]
    drawn = [{"id": k, "tags": {"highway": "motorway", "bridge": "yes", "layer": "1"}} for k in (70, 80)]
    mapped, seen = beamng_level.Mapped(drawn, ways, set()), []

    def bridges(self, *args):
        """Each is level with a street for its first 14 m. The first has room over the route only if it's whole."""
        out, self.no_room = [], set()
        for i, (way, one) in enumerate(zip(self.drawn, self.ways)):
            line, high = np.column_stack([np.linspace(*one.line[[0, -1], 0], 50), np.full(50, one.line[0, 1])]), np.full(50, 9.0)
            if not one.bridge:
                continue
            if way["id"] == 70 and np.ptp(line[:, 0]) < 199:
                self.no_room.add(i)
                continue
            out.append(side_bridges.Bridge(line, high, 8.0, high, [i], [], shapely.Point(), high, level=[(0, 14)] if np.ptp(line[:, 0]) > 199 else []))
        seen.append(len(self.ways))
        return out

    monkeypatch.setattr(beamng_level.Mapped, "bridges", bridges)
    mapped.beds(ground.Grid(-300.0, -300.0, 10.0, 60), np.zeros((60, 60)), [])
    assert seen == [2, 4, 2, 3] and not mapped.no_room and mapped.whole == {70}
    assert [(way["id"], w.bridge, round(float(np.ptp(w.line[:, 0])))) for way, w in zip(mapped.drawn, mapped.ways)] == [(70, True, 200), (80, False, 14), (80, True, 186)]


def test_the_traffic_keeps_off_a_street_that_a_house_stands_across():
    """In Brisbane the game's cars drove against the walls of the buildings that Parkland Crescent goes through."""
    def road(name: str, x: float, z: float, drivability: float = 1.0, width: float = 6.0, lanes=(1, 1)) -> dict:
        return {"name": name, "drivability": drivability, "nodes": [[x, y, z, width] for y in (-50.0, 0.0, 50.0)], "lanesLeft": lanes[0], "lanesRight": lanes[1]}
    wall = beamng_level.Walls(np.array([[[-10, 20, 0], [10, 20, 0], [10, 20, 6]], [[-10, 20, 0], [10, 20, 6], [-10, 20, 6]]], float))  # from x -10 to 10
    roads = [road("road_1_0", 0, 0), road("road_2_0", 11.3, 0), road("road_7_0", 12, 0), road("road_3_0", 12.7, 0), road("road_4_0", 5, 6.5), road("road_5_0", 5, -2.0),
             road("route_1", 0, 0), road("road_6_0", 0, 0, -1.0)]
    assert beamng_level._walled(roads, wall) == {"road_1_0": None, "road_2_0": None, "road_7_0": None}  # not beside it, nor over it or under it
    assert not beamng_level._walled(roads, beamng_level.Walls(np.zeros((0, 3, 3))))
    # A wide street with a house's corner in it keeps as many lanes as cars have room in. One car wide, it's driven past the house.
    wide = [road("road_1_0", 13.7, 0, 1, 9.6, (3, 0)), road("road_2_0", 15, 0, 1, 13.6, (4, 0)), road("road_3_0", 12, 0, 1, 9.6, (3, 0)),
            road("road_4_0", 10.5, 0, 1, 9.6, (3, 0)), road("road_5_0", 14.5, 0, 1, 12, (2, 2)), road("road_6_0", 11.2, 0, 1, 4, (1, 0)),
            road("road_7_0", 14.3, 0, 1, 9.6, (1, 1))]
    assert beamng_level._walled(wide, wall) == {"road_1_0": (2, 0), "road_2_0": (2, 0), "road_3_0": (1, 0), "road_4_0": None, "road_5_0": (1, 1)}


def test_a_side_road_goes_round_a_pylon_s_leg_and_a_platform_and_not_round_its_wires():
    """A leg stood 0.8 m and more into the lane of three side roads in Auckland and Edinburgh, and a tram stop's platform into ten in Melbourne."""
    def post(name, y, up=6):
        pos = np.array([[20, 0, -y], [20.4, 0, -y], [20.4, up, -y]], np.float32)
        return Mesh(name, "m", pos, np.zeros((3, 3)), np.zeros((3, 2)), np.array([[0, 1, 2]]))
    standing = beamng_level._standing([post("POWER_TOWERS_0", 1.5), post("POWER_WIRES_0", 0.0), post("1WALL_POWER", 0.0), post("POWER_POLES_0", 101.5),
                                       post("PLATFORM_CONCRETE", 301.5, 0.7), post("PLATFORM_CONCRETE", 401.5, 0.2)])
    roads = [{"name": f"road_{k}_0", "material": "x_side_road", "drivability": 1.0, "lanesLeft": 1, "lanesRight": 1, "position": [0, y, 0],
              "nodes": [[x, y, 0.0, 5.5] for x in np.linspace(0, 60, 7)]} for k, y in enumerate((0.0, 100.0, 200.0, 300.0, 400.0))]
    leg, pole, clear, platform, low = (np.array(o["nodes"]) for o in beamng_level._between_houses(roads, standing, set(), lambda xy: np.zeros(len(xy))))
    for made, y in ((leg, 1.5), (pole, 101.5), (platform, 301.5)):
        at = np.abs(made[:, 0] - 20.2).argmin()
        assert made[at, 1] + made[at, 3] / 2 < y and made[at, 3] > 2.6
    assert (clear[:, 1] == 200).all() and (low[:, 1] == 400).all()  # a car gets over a low one


def test_a_short_piece_of_street_is_drawn_where_it_joins_two_others():
    """Without them a road in London had a thousand gaps round it, and the traffic no way on."""
    way = a_way([(0, 0), (4, 0)], (1, 2))
    line, begun = shapely.LineString(way.line), shapely.LineString([(1, 0), (4, 0)])

    def joins(piece, meets, *others):
        return beamng_level._joins_two(piece, meets, way, collections.Counter([*way.nodes, *others]))

    assert joins(line, (False, False), 1, 2)
    assert not joins(line, (False, False), 1) and not joins(line, (False, False))  # it ends in nothing
    assert joins(begun, (True, False), 2) and not joins(begun, (False, False), 1, 2) and not joins(begun, (True, False), 1)  # on from the route


def test_what_is_left_of_a_street_off_the_end_of_the_route_meets_it_once():
    """Grasstree Hill Road starts 8 m along its street, whose other end is as near the route's as a side road's that meets it. Both ends went
    to the route's own, and the game could make no map of the roads."""
    route = shapely.LineString([(0, 0), (500, 0)])
    beside = shapely.buffer(route, beamng_level.JOINS_M / 2)
    for long in (6.5, 8.4, 11.5, 17):
        line = shapely.LineString([(-long, 0), (0, 0), (90, 0)])  # the street, the way the map has it and the other way round
        for street, at in ((line, 0), (line.reverse(), line.length)):
            (piece, *meets), = beamng_level._cut_where_met(street, np.array([0, long, line.length]) if at == 0 else np.array([0, 90, line.length]), beside, lambda part: False)
            assert all(meets) and beamng_level._meets_once(piece, meets, [route]) == [at > 0, at == 0]
    street = shapely.LineString([(100, 40), (100, 6)])  # one that meets it, a crescent off it, and a long way off its end
    assert beamng_level._meets_once(street, [False, True], [route]) == [False, True]
    assert beamng_level._meets_once(shapely.LineString([(100, 6), (100, 9), (112, 9), (112, 6)]), [True, True], [route]) == [True, True]
    assert beamng_level._meets_once(shapely.LineString([(-60, 0), (-6, 0)]), [True, True], [route]) == [True, True]
    assert beamng_level._meets_once(shapely.LineString(), [False, False], [route]) == [False, False]  # nothing of a road that's off the map


def test_a_ramp_joins_the_route_where_it_would_get_to_its_middle():
    """Taken square across to the middle, one that came in alongside turned by 80 degrees twice, in the traffic's way."""
    route = shapely.LineString([(0, 0), (500, 0)])

    def joins(at, *ahead) -> float:
        return beamng_level._merges(route, shapely.Point(at), np.array(ahead, float))
    assert joins((200, 6), 0, -5) == pytest.approx(200) and joins((200, 6), 3, -3) == pytest.approx(206)
    assert joins((200, -6), 5, 0.5) == 230 and joins((200, -6), -5, 1) == 170  # on to the route, and off it
    assert joins((490, 6), 5, -1) == 499 and joins((-8, 0), 5, 0) == 0  # by its end, and a street that goes on from there
    near = shapely.LineString([(100, 6), (100, 9), (102, 6)])  # out and back again at one place
    assert beamng_level._meets_once(near, [True, True], [route]) == [False, True]


def test_no_two_points_of_a_road_are_all_but_one():
    """The game said that something of a street in Brisbane was infinitely far off: two of its points were 38 cm apart."""
    road = {"name": "road_1_0", "nodes": [[float(x), 0.0, 5.0, 4.0] for x in (0, 0.3, 6, 6.004, 6.4, 12, 19.7, 20)]}
    assert [n[0] for n in beamng_level._spaced(road)["nodes"]] == [0, 6, 12, 20]
    short = road | {"nodes": road["nodes"][:2]}
    assert beamng_level._spaced(short) is short


def test_a_road_folded_over_itself_is_off_the_traffic_s_map():
    def road(name: str, *xy, drivability: float = 1.0) -> dict:
        return {"name": name, "drivability": drivability, "nodes": [[x, y, 0.0, 6.0] for x, y in xy]}
    roads = [road("road_1_0", (0, 0), (-3, -8), (-2, -5.6), (0, 0)), road("road_2_0", (0, 0), (9, 0), (0, 0)),
             road("road_3_0", (0, 0), (9, 0), (9, 9), (0, 9), (0, 0)), road("road_4_0", (0, 0), (9, 0), (5, 1)),  # round a block, and a hairpin
             road("road_5_0", (0, 0), (0.6, 0)), road("route_1", (0, 0), (9, 0), (0, 0)), road("road_6_0", (0, 0), (9, 0), (0, 0), drivability=-1.0)]
    assert beamng_level._folded(roads) == {"road_1_0", "road_2_0"} and not beamng_level._folded([])


def test_a_side_street_gives_way_to_the_houses():
    """In an old village the usual width of a street is often more than there is between its houses."""
    def wall(*line, z=(0, 6)):
        return [[[*p, z[0]], [*q, z[0]], [*q, z[1]]] for p, q in itertools.pairwise(line)]

    def level(xy):
        return np.zeros(len(xy))

    def road(name, y=0.0, **more):
        return {"name": name, "material": "x_side_road", "drivability": 1.0, "lanesLeft": 1, "lanesRight": 1, "position": [0, y, 0],
                "nodes": [[x, y, 0.0, 5.5] for x in np.linspace(0, 120, 12)]} | more  # its points aren't a whole number of metres apart

    walls = beamng_level.Walls(np.array([
        *wall((40, 2.2), (50, 2.2), (50, 9)),  # one side
        *wall((40, 101.9), (50, 101.9)), *wall((50, 97.6), (40, 97.6)),  # both sides, 4.3 m apart
        *wall((40, 198), (50, 198), (50, 202), (40, 202), (40, 198)),  # across it
        *wall((40, 301), (50, 301), z=(5, 9)),  # over it
        *wall((0, 401.6), (6, 401.6))], float))  # at its end
    roads = [road(f"road_{k}_0", y) for k, y in enumerate((0.0, 100.0, 200.0, 300.0, 400.0))]
    aside, narrow, through, under, end = (np.array(o["nodes"]) for o in beamng_level._between_houses(roads, walls, set(), level))
    for made, y in ((aside, 0), (narrow, 100), (through, 200), (end, 400)):
        assert made[0, :2].tolist() == [0, y] and made[-1].tolist() == [120, y, 0, 5.5] and np.diff(made[:, 0]).min() > 0.5
        assert np.abs(made[:, 1] - y).max() <= 1 and made[:, 3].min() >= 2.6
        assert (np.abs(np.diff(made[:, 3])) <= np.diff(made[:, 0]) / 3 + 0.02).all() and (np.abs(np.diff(made[:, 1])) <= np.diff(made[:, 0]) / 10 + 0.02).all()
    by = (aside[:, 0] > 39) & (aside[:, 0] < 51)
    assert (aside[:, 3] == 5.5).all() and aside[by, 1] == pytest.approx(2.2 - 0.3 - 2.75, abs=0.01)  # it only moves
    by = (narrow[:, 0] > 39) & (narrow[:, 0] < 51)
    assert narrow[by, 3] == pytest.approx(4.3 - 0.6, abs=0.02) and narrow[by, 1] == pytest.approx(99.75, abs=0.01)
    assert through[:, 3].min() == 2.6 and end[0, 3] == pytest.approx(2 * 1.3, abs=0.01)
    assert under.tolist() == roads[3]["nodes"]  # a car goes under it
    # A wide one with a house's corner by its middle keeps what's on the other side.
    corner = beamng_level.Walls(np.array(wall((40, 1.3), (50, 1.3), (50, 9)), float))
    wide, = beamng_level._between_houses([road("road_1_0") | {"nodes": [[float(x), 0.0, 0.0, 10.5] for x in range(0, 121, 12)]}], corner, set(), level)
    left, right = (np.array(wide["nodes"])[:, 1] + side * np.array(wide["nodes"])[:, 3] / 2 for side in (1, -1))
    x = np.array(wide["nodes"])[:, 0]
    assert left[(x > 39) & (x < 51)].max() == pytest.approx(1.0, abs=0.01) and -6.25 <= right.min() and right.max() < -4.4
    # The map's own width stays, and so does a road on a bridge or the route.
    kept = [roads[0], road("road_9_0", material="x_unseen"), road("route_1")]
    assert beamng_level._between_houses(kept, walls, {"road_0_0"}, level) == kept
    # Two ways need 3.4 m between two houses for a car in each lane, and one way less.
    made = beamng_level._between_houses(roads, walls, set(), level)
    assert beamng_level._walled(made, walls) == {"road_2_0": None, "road_4_0": None}


def test_a_side_street_keeps_clear_of_a_step_in_the_ground():
    """In Brisbane a ramp climbs close beside a street, and the side of its bank stood in the street's left lane."""
    def height(xy):
        x, y = xy.T
        return np.where((x > 90) & (x < 150), np.interp(y, [1.5, 2.5], [0.0, 1.5]), 0.0) + 0.05 * y  # with a fall across it

    def road(name, half, lanes):
        return {"name": name, "material": "x_side_road", "drivability": 1.0, "lanesLeft": lanes[0], "lanesRight": lanes[1], "position": [0, 0, 0],
                "nodes": [[float(x), 0.0, 0.0, 2 * half] for x in range(0, 241, 6)]}
    none = beamng_level.Walls(np.zeros((0, 3, 3)))
    street, wide, known = beamng_level._between_houses([road("road_1_0", 3.5, (2, 0)), road("road_2_0", 10.5, (3, 3)), road("road_3_0", 3.5, (2, 0))], none, {"road_3_0"}, height)
    for made, half in ((street, 3.5), (wide, 10.5)):
        nodes = np.array(made["nodes"])
        by = (nodes[:, 0] > 91) & (nodes[:, 0] < 149)
        assert (nodes[by, 1] + nodes[by, 3] / 2).max() < 1.5 and nodes[[0, -1], 3].tolist() == [2 * half] * 2
        assert not len(narrows.steps(nodes, height))
        # The game makes one point of two nearer than half the width of the wider, and the cars took the narrow place for a wide one.
        assert (np.diff(nodes[by, 0]) > nodes[by, 3].max() / 2).all()
    assert np.array(street["nodes"])[:, 3].min() >= 4.6 and (street["lanesLeft"], street["lanesRight"]) == (2, 0)
    assert (wide["lanesLeft"], wide["lanesRight"]) == (2, 2) and known["nodes"] == road("road_3_0", 3.5, (2, 0))["nodes"]
    assert not len(narrows.steps(np.array(street["nodes"]), lambda xy: 0.08 * xy[:, 1]))  # a road's own lean is no step
    both = beamng_level._between_houses([road("road_1_0", 3.5, (2, 0))], none, set(), lambda xy: np.where(np.abs(xy[:, 1]) > 2.0, 1.0, 0.0))[0]
    assert (both["lanesLeft"], both["lanesRight"]) == (1, 0) and 2.6 <= np.array(both["nodes"])[:, 3].min() < 4.6  # one lane between two


def test_a_wide_road_is_narrow_by_the_time_it_goes_on_beside_a_platform():
    """In Hoddle Street a road of four lanes became one of two 3 m before a tram stop: a car in its outer lane hit the platform's end at 47 km/h."""
    def road(name, line, half, each):
        return {"name": name, "material": "x_side_road", "drivability": 1.0, "lanesLeft": each, "lanesRight": each, "position": [*line[0], 0], "nodes": [[*p, 0.0, 2 * half] for p in line]}
    pos = np.array([[103, 0, 3.3], [130, 0, 3.3], [130, 0.6, 3.3]], np.float32)  # 3.3 m to one side
    walls = beamng_level._standing([Mesh("PLATFORM_CONCRETE", "m", pos, np.zeros((3, 3)), np.zeros((3, 2)), np.array([[0, 1, 2]]))])
    wide, narrow = [(x, 0) for x in range(0, 101, 10)], [(100, 0), (140, 0), (200, 0)]
    for on in (narrow, narrow[::-1]):
        for line in (wide, wide[::-1]):
            one, other = beamng_level._narrow_before([road("road_1_0", line, 6.8, 2), road("road_2_0", on, 3.0, 1)], walls, set())
            made = np.array(one["nodes"] if line is wide else one["nodes"][::-1])
            assert made[-1, :2].tolist() == [100, 0] and made[-1, 3] * 3 / 8 + 1.15 < 3.3 + 0.31 and other["nodes"] == road("", on, 3.0, 1)["nodes"]
            assert (made[made[:, 0] < 70, 3] == 13.6).all() and (np.diff(made[:, 3]) <= 0).all() and (np.diff(made[:, 0]) > 6.8).all()
            assert one["position"] == one["nodes"][0][:3]
    same = [road("road_1_0", wide, 6.8, 2), road("road_2_0", narrow, 3.0, 1)]
    assert beamng_level._narrow_before(same, walls, {"road_1_0"}) == same  # the map knows how wide it is
    away = [road("road_1_0", wide, 6.8, 2), road("road_2_0", [(100, 0), (100, 40)], 3.0, 1)]
    assert beamng_level._narrow_before(away, walls, set()) == away  # round a corner


def test_a_slip_road_that_ends_in_a_car_park_is_off_the_traffic_s_map():
    """On the A5 a car that took the exit to the car park Brühlgraben stopped at its end, and turned round on the motorway."""
    def way(key: int, nodes: tuple, xy: list, **tags) -> tuple[dict, SimpleNamespace]:
        return {"id": key, "tags": {"highway": "motorway_link", "oneway": "yes", **tags}}, SimpleNamespace(nodes=nodes, line=np.array(xy, float))
    found = [way(1, (1, 2), [(0, 0), (40, 10)]), way(2, (3, 4), [(300, 10), (340, 0)]),  # into the car park, and out of it
             way(3, (5, 6), [(500, 0), (600, 50)]), way(4, (6, 7), [(600, 50), (700, 90)], highway="secondary", oneway="no"),  # a real exit
             way(5, (8, 9), [(800, 0), (1200, 50)]), way(6, (10, 11), [(900, 0), (940, 9)], oneway="no"),  # past the map's edge; both ways
             way(7, (4, 1, 5, 8), [(340, 0), (0, 0), (500, 0), (800, 0)], highway="motorway")]
    mapped = SimpleNamespace(drawn=[w for w, _ in found], ways=[w for _, w in found])
    roads = [{"name": f"road_{k}_0", "drivability": 1.0} for k in range(1, 8)] + [{"name": "road_1_1", "drivability": -1.0}, {"name": "road_10_0", "drivability": 1.0}]
    assert beamng_level._to_a_car_park(roads, mapped, shapely.box(-10, -10, 1000, 1000)) == {"road_1_0"}
    assert not beamng_level._to_a_car_park(roads, SimpleNamespace(drawn=[], ways=[]), shapely.box(0, 0, 1, 1))


def test_a_short_road_that_leads_to_no_other_is_off_the_traffic_s_map():
    """At Parkland Crescent four cars stood still for as long as they were watched, on 17 m of street with no way out."""
    def road(name: str, line: list, z: float = 0.0, drivability: float = 1.0) -> dict:
        return {"name": name, "drivability": drivability, "nodes": [[*xy, z, 6.0] for xy in line]}
    roads = [road("road_1_0", [(0, 0), (300, 0)]), road("road_2_0", [(100, 40), (100, 2.5)]),  # ends in the other's lane
             road("road_3_0", [(200, 40), (200, 60)]), road("road_4_0", [(200, 60), (230, 60)]),  # 50 m of two
             road("road_5_0", [(50, -40), (50, 0), (50, 40)], 5.0), road("road_6_0", [(500, 0), (700.5, 0)]),  # a bridge over it, and a long one
             road("route_0", [(0, 500), (120, 500)]), road("road_7_0", [(60, 540), (60, 500)]), road("road_8_0", [(0, 900), (20, 900)], 0, -1.0)]
    assert beamng_level._cut_off(roads) == {"road_3_0", "road_4_0", "road_5_0"}
    assert not beamng_level._cut_off([]) and not beamng_level._cut_off(roads[-1:])


def test_a_side_road_with_a_step_in_it_is_off_the_traffic_s_map():
    """In Brisbane three cars left a street that ends at a deck 4 m over it, and were wrecked under it on the river's bank."""
    def road(name: str, z: list, every: float = 10.0, drivability: float = 1.0) -> dict:
        return {"name": name, "drivability": drivability, "nodes": [[0.0, every * k, up, 6.0] for k, up in enumerate(z)]}
    roads = [road("road_1_0", [6.2, 6.3, 6.4, 10.7]), road("road_2_0", [10.7, 6.4, 6.4]),  # up to a deck, from either end
             road("road_3_0", [0, 3.4, 6.9, 10.3]), road("road_4_0", [0, 0.9, 1.0], 2.0),  # as steep as a real one gets, and up a kerb
             road("route_1", [0, 5, 10]), road("road_5_0", [0, 5], drivability=-1.0)]
    assert beamng_level._stepped(roads) == {"road_1_0", "road_2_0"}
    assert not beamng_level._stepped([])


def test_the_traffic_keeps_off_a_road_whose_ground_drops_under_a_wheel():
    """A lane beside Ann Street in Brisbane went up its wall: the road was as smooth as any, and the ground under half of it wasn't."""
    grid = ground.Grid(-32, -32, 2.0, 32)
    y = np.arange(-32, 32, 2.0)[:, None]
    wall = np.broadcast_to(np.where(y > 0.5, 1.2, 0.0), (32, 32)).astype(np.float32)
    along = {"name": "road_1_0", "material": "l_side_road", "drivability": 1.0, "nodes": [[-20, 0.5, 0.4, 4], [20, 0.5, 0.4, 4]]}
    over = along | {"name": "road_2_0", "nodes": [[-5, -20, 0, 4], [5, 20, 0, 4]]}
    clear = along | {"name": "road_3_0", "nodes": [[-20, -10, 0, 4], [20, -10, 0, 4]]}
    on_a_deck = over | {"name": "road_4_0", "material": "l_unseen"}
    rough, kerb = (partial(grid.height, z) for z in (wall, 0.3 * wall))
    assert beamng_level._stepped([along, over, clear, on_a_deck], [rough]) == {"road_2_0"}
    assert not beamng_level._stepped([along, over, clear], [kerb]) and not beamng_level._stepped([over], [rough, kerb])
    # What's laid over the step counts, if it's near the ground, and a verge doesn't where it's cut away for the road.
    land = SimpleNamespace(grid=grid, z=wall, over={})

    def slope(name: str, up: float = 0.0) -> Mesh:  # from the foot of the step to its top, 18 m
        pos = np.array([[x, h + up, z] for z, h in ((9, 0), (0, 0.9), (-9, 1.2)) for x in (-9, 9)], float)
        return Mesh(name, "m", pos, np.tile([0, 1.0, 0], (6, 1)), np.zeros((6, 2)), np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]]))
    cut = shapely.box(-9, -9, 9, 9)
    for m, away, steps in ((slope("1ROAD_000"), None, False), (slope("1ROAD_000", 9), None, True), (slope("1ROAD_000"), cut, False),
                           (slope("1GRASS_V000"), None, False), (slope("1GRASS_V000"), cut, True)):
        assert beamng_level._stepped([over], [beamng_level._floor(land, [m], away)]) == ({"road_2_0"} if steps else set())


def test_a_street_is_narrower_beside_a_bank_that_only_the_track_s_own_ground_has():
    """At the end of North Quay in Brisbane its corner stood half a metre high in the edge of the left lane, between two posts of the
    terrain, and four cars in ten hit it."""
    grid = ground.Grid(-32, -32, 2.0, 32)
    flat = np.zeros((32, 32), np.float32)
    pos = np.array([[x, up, -y] for y, up in ((2.2, 0), (3.0, 0.8), (3.9, 0.9)) for x in (-9, 9)], float)
    bank = Mesh("1GRASS_T0", "m", pos, np.tile([0, 1.0, 0], (6, 1)), np.zeros((6, 2)), np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]]))
    over = {bank.name: np.ones(4, bool)}
    land = SimpleNamespace(grid=grid, top=flat, over=over, covered=ground.squares(grid, beamng_level._corners([bank])))
    at = beamng_level._seen_ground(land, [bank])
    assert at(np.array([[0, 2.6], [0, 3.0], [0, 5.0], [20.0, 3.0]])) == pytest.approx([0.4, 0.8, 0, 0])
    road = {"name": "road_1_0", "material": "l_side_road", "drivability": 1.0, "lanesLeft": 2, "lanesRight": 0,
            "nodes": [[-24, 0, 0, 7], [24, 0, 0, 7]]}
    none = beamng_level.Walls(np.zeros((0, 3, 3)))
    made, = beamng_level._between_houses([road], none, set(), at)
    x, y, _, wide = np.array(made["nodes"]).T
    assert (y + wide / 2)[np.abs(x) < 9].max() < 2.4 and wide.min() > 4.6
    land.over = {}
    assert beamng_level._between_houses([road], none, set(), beamng_level._seen_ground(land, [bank])) == [road]


def test_an_opening_is_as_high_at_its_rim_as_the_ground_that_is_drawn_there():
    """The track's own ground is down on the terrain at its edge. Past North Quay in Brisbane two openings lay on it as it was before that, and
    cars took a step of up to 17 cm at the end of each."""
    grid = ground.Grid(-32, -32, 1.0, 64)
    flat = np.zeros((64, 64), np.float32)

    def sheet(name: str, x0: float, x1: float, *across) -> Mesh:  # from x0 to x1, with these places across it and their heights
        pos = np.array([[x, up, -y] for y, up in across for x in (x0, x1)], float)
        tri = np.array([t for k in range(0, len(pos) - 2, 2) for t in ((k, k + 1, k + 2), (k + 1, k + 3, k + 2))])
        return Mesh(name, "m", pos, np.tile([0, 1.0, 0], (len(pos), 1)), np.zeros((len(pos), 2)), tri)
    own = sheet("1GRASS_T0", -21, 20, (1, 0.2), (5, 0.2), (12, 0.2))
    scene = Scene(None, [sheet("1ROAD_000", -30, -24, (-20, 0), (20, 0)), sheet("KERB_0", -24, -21, (-20, 0.15), (20, 0.15)), own], {})
    land = SimpleNamespace(grid=grid, z=flat, top=flat, over={own.name: np.ones(4, bool)}, ends=np.unique(ground.corners(beamng_level.from_ac(own.positions)[:2])))
    road = {"name": "road_1_0", "material": "l_side_road", "drivability": 1.0, "nodes": [[x, 0, 0, 6] for x in (-27, 0, 20)]}
    opened, *_ = beamng_level._openings(scene, [road], land)
    x, y, z = np.concatenate(beamng_level._corners(opened.meshes)).T
    on = (x > -20.5) & (y > 1.2)  # up its slope, from the terrain at y = 1 to 0.2 m at y = 5
    assert on.any() and (z - 0.2 * (y - 1) / 4)[on].max() < 0.04


def test_a_street_through_a_house_is_drawn_and_off_the_traffic_s_map(level, winter):
    on, off = ([o["drivability"] for o in check.objects(out / "levels" / "the_block") if o["class"] == "DecalRoad" and o["name"].startswith("road_")
                and "corner" not in o["name"]] for out in (level[0], winter[0]))
    assert min(on) > 0 and set(off) == {-1.0} and len(on) == len(off)


def test_a_ramp_rises_only_when_it_is_clear_of_the_road_it_forks_from():
    """Two cars of four ran into the side of a deck at the fork of two motorway ramps in Brisbane: it stood in the lower one's lane."""
    line = np.column_stack([np.arange(301.0), np.zeros(301)])
    flat = lambda xy: np.zeros(len(xy))  # noqa: E731
    beside = a_way([(0, 0), (100, -20)], (1, 5))  # 5.1 m from the bridge's middle at 26 m
    ways = [a_way([(0, 0), (300, 0)], (1, 2), bridge=True), beside, a_way([(200, -30), (200, 30)], (6, 7))]
    b = side_bridges.Bridge(line, np.full(301, 0.05), 8.0, np.full(301, 0.05), [0], [], shapely.Point(), np.zeros(301))
    clear = (b.width + beside.width) / 2 + 1.0  # as far as the middles are apart, and as far as that is along it
    up, = side_bridges.over_roads([b], ways, [1, 0, 0], flat, set())
    (a, z), = up.level
    assert a == 0 and z == pytest.approx(clear * np.hypot(100, 20) / 20, abs=1.5) and up.top[int(z) - 2] == pytest.approx(0.05, abs=0.05)
    assert up.top[200] > 5 and np.abs(np.diff(up.top)).max() <= side_bridges.STEEPEST + 1e-6
    over_water = dataclasses.replace(b, floor=np.full(301, 1.0), top=np.full(301, 1.05), gap=np.full(301, 1.05))
    assert not side_bridges.over_roads([over_water], ways, [1, 0, 0], flat, set())[0].level


def test_no_column_stands_on_a_lower_bridge(monkeypatch):
    """A ramp's stood in the only lane of the one below it."""
    line = np.column_stack([np.arange(121.0), np.zeros(121)])
    low, high = (side_bridges.Bridge(line, np.full(121, z), 5.0, np.full(121, z), [0], [], shapely.Point(), np.zeros(121)) for z in (5.0, 11.0))
    assert side_bridges.higher(high, low) and not side_bridges.higher(low, high)
    feet, was = {}, side_bridges.pieces

    def pieces(b, below=None, *more):
        made = was(b, below, *more)
        feet[b.top[0]] = [p for p in made[1] if np.ptp(p.pos[:, 0]) < 3 and np.ptp(p.pos[:, 2]) > 3]
        return made
    monkeypatch.setattr(side_bridges, "pieces", pieces)
    beamng_level._side_bridges(Scene(LocalFrame(0, 0, 0), [], {}, {}), [low, high], [], lambda xy: np.zeros(len(xy)))
    assert feet[5.0] and not feet[11.0]


def test_a_road_is_cut_where_it_meets_the_route_and_not_where_it_goes_over():
    line, beside = shapely.LineString([(0, -50), (0, 50)]), shapely.box(-100, -6, 100, 6)
    cut = lambda met, clear: [(round(p.length), *m) for p, *m in beamng_level._cut_where_met(line, np.array(met), beside, lambda part: clear)]  # noqa: E731
    assert cut([50.0], False) == cut([50.0], True) == [(44, False, True), (44, True, False)]
    assert cut([], True) == [(100, False, False)]  # over it
    assert cut([], False) == [(44, False, False), (44, False, False)]  # it ought to be, but there's no room


def test_a_side_road_along_a_hillside_is_level_across():
    """A hillside 40 % steep, with a road along it that climbs 5 %."""
    def hill(p):
        return 0.4 * p[:, 1] + 0.05 * p[:, 0]

    side = beds.Beds.of([(np.array([[0.0, 0], [100, 0]]), 6.0)]).standing(hill)
    at = np.array([[50.3, y] for y in np.arange(-16, 16.5)])
    before = hill(at)
    away = np.full(len(at), np.inf)
    after = side.levelled(np.column_stack([at, before]), away, 1.0)
    on, middle = np.abs(at[:, 1]) <= 3, 0.05 * 50.3
    assert np.abs(after[on] - middle).max() < 3 * beds.CAMBER + 0.01  # its middle stays where it was, and its edges come to it
    assert np.abs(np.diff(after)).max() <= beds.BANK + 0.01 and np.abs(after - before)[np.abs(at[:, 1]) > 14].max() == 0
    flat = np.column_stack([at, 0.05 * at[:, 1] + middle])
    assert (side.levelled(flat, away) == flat[:, 2]).all()  # level enough as it was
    assert (side.levelled(np.column_stack([at, before]), np.zeros(len(at))) == before).all()  # beside something laid
    past = np.array([[x, 2.5] for x in np.arange(95, 125.0)])  # its end is no step: the ground comes back to the hillside
    assert np.abs(np.diff(side.levelled(np.column_stack([past, hill(past)]), np.full(len(past), np.inf)))).max() <= beds.BANK + 0.01
    assert not len(beds.Beds.of([]).xy)


def test_a_side_road_meets_what_s_laid_without_a_hole_at_its_low_side():
    """A hillside 40 % steep: a level slab ends at x = 0, and a road 5 m wide goes on from it along the hill."""
    slab = np.array([[[-20.0, -2.5, 0], [0, -2.5, 0], [0, 2.5, 0]], [[-20, -2.5, 0], [0, 2.5, 0], [-20, 2.5, 0]]])
    laid = beds.Laid(slab)
    assert len(laid.ends) == 4  # not where its two triangles meet
    off, at = laid.nearest(np.array([[-10.0, 5.0], [3, 0], [90, 0]]), 6.0)
    assert off[:2] == pytest.approx([2.5, 3]) and at[0] == pytest.approx([-10, 2.5, 0]) and np.isinf(off[2]) and np.isnan(at[2]).all()
    side = beds.Beds.of([(np.array([[-20.0, 0], [100, 0]]), 5.0)]).standing(lambda p: np.zeros(len(p)), lambda p: np.maximum(p[:, 0], 0), laid)
    low = np.array([[x, -2.0] for x in (0, 1.0, 2.0, 4.0, 30.0)])
    after = side.levelled(np.column_stack([low, 0.4 * low[:, 1]]), low[:, 0], 0.0)
    assert after == pytest.approx([-0.8, *[-2 * beds.CAMBER] * 4], abs=0.01)  # the edge itself is the slab's own, and stays
    bank = np.array([[1.0, -8.0]])
    assert side.levelled(np.array([[1.0, -8.0, -3.2]]), bank[:, 0]) - -3.2 == pytest.approx([0], abs=0.15)  # its bank comes up over more


def test_a_side_road_beside_something_laid_lies_as_high_as_it():
    """A street's edge along y = 2, 1 m up at the top of a bank; a road leaves it at a narrow angle, and passes under a bridge."""
    def ground_(p):
        return np.where(p[:, 1] >= 2, 1.0, np.maximum(1.0 - 0.5 * (2 - p[:, 1]), 0))

    slab = lambda x0, y0, x1, y1, z: [[[x0, y0, z], [x1, y0, z], [x1, y1, z]], [[x0, y0, z], [x1, y1, z], [x0, y1, z]]]  # noqa: E731
    line = np.array([[0.0, 1.0], [40, -1.0], [100, -30]])
    side = beds.Beds.of([(line, 6.0)])
    alone = side.standing(ground_).z.copy()
    laid = beds.Laid(np.array(slab(-50, 2, 150, 9, 1.0) + slab(70, -40, 80, 0, 6.0)))
    z = side.standing(ground_, lambda p: np.maximum(2 - p[:, 1], 0), laid).z
    beside = side.xy[:, 0] < 38
    assert alone[beside].min() < 0.1 and z[beside].min() > 0.55  # its middle is 3 m from the edge at most, and it leans no more than 12 % to there
    assert np.abs(np.diff(z)).max() < 0.15 and np.abs(z[side.xy[:, 0] > 70]).max() < 0.1  # and it goes down to the ground from there


def test_a_side_road_s_humps_are_smoothed_across_its_joints():
    """A hump 1.5 m high and 16 m long, where one road goes on as another and a third turns off."""
    def ground_(p):
        return np.where(np.abs(p[:, 0]) < 8, 1.5 * np.cos(p[:, 0] * np.pi / 16) ** 2, 0) + 0.1 * p[:, 0]

    lines = [(np.array([[-100.0, 0], [0, 0]]), 6.0), (np.array([[0.0, 0], [100, 0]]), 6.0), (np.array([[50.0, 60], [50, 0]]), 5.0)]
    side = beds.Beds.of(lines).standing(ground_)
    way = np.concatenate([side.z[side.road == 0], side.z[side.road == 1][1:]])
    before = ground_(np.column_stack([np.linspace(-100, 100, len(way)), np.zeros(len(way))]))
    assert way[100] == pytest.approx(side.z[side.road == 1][0]) and way[150] == pytest.approx(side.z[side.road == 2][-1])  # they still meet
    assert np.abs(np.diff(way, 2)).max() < 0.4 * np.abs(np.diff(before, 2)).max()
    assert np.abs(way - before)[:60].max() < 0.02 and np.abs(way - before).max() < 1.0
    held = beds.Beds.of(lines).standing(ground_, lambda p: np.zeros(len(p)))
    assert np.abs(held.z - ground_(held.xy)).max() < 0.02  # beside something laid
    turn = np.linspace(0, 2 * np.pi, 60)
    loop = beds.Beds.of([(np.column_stack([20 * np.cos(turn), 20 * np.sin(turn)]), 6.0)]).standing(lambda p: 2.0 * np.arctan2(p[:, 1], p[:, 0]))
    assert loop.z[0] == pytest.approx(loop.z[-1]) and np.abs(np.diff(loop.z)).max() < 2  # a loop has no step where it begins


def test_the_ground_is_levelled_but_for_what_s_laid_and_a_fence_goes_down_with_it():
    grid = ground.Grid(-64.0, -64.0, 1.0, 128)
    x, y = grid.points()
    z, still = 0.4 * y, np.abs(x) < 3  # the route crosses it, north to south
    base = np.column_stack([np.full(3, 30.0), [5.0, 5.0, 40.0], 0.4 * np.array([5.0, 5.0, 40.0])]) + [[0, 0, 0], [0, 0, 1.5], [0, 0, 0]]
    fence = Mesh("FENCE_0", "fence", (base[:, [0, 2, 1]] * (1, 1, -1)).astype(np.float32), np.zeros((3, 3)), np.zeros((3, 2)), np.array([[0, 1, 2]]))
    side = beds.Beds.of([(np.array([[-60.0, 0], [60, 0]]), 6.0)])
    after = beamng_level._levelled(grid, z, side, still, [Scene(None, [fence], {})])
    assert (after[still] == z[still]).all() and (after[np.abs(y) > 20] == z[np.abs(y) > 20]).all()
    row = after[:, 94]  # at x = 30
    assert np.ptp(row[(y[:, 94] >= -3) & (y[:, 94] <= 3)]) < 0.4 < 2.4 == pytest.approx(np.ptp(z[61:68, 94]))
    down = after[69, 94] - z[69, 94]
    # The track's own ground is levelled as the terrain is, and stays where it meets the route.
    own = lambda: Mesh("1GRASS_T000", "grass", np.array([[3, 0.4 * 2.5, -2.5], [30, 0.4 * 2.5, -2.5], [30, 0, 0]], np.float32), np.zeros((3, 3)), np.zeros((3, 2)), np.array([[0, 1, 2]]))  # noqa: E731
    ours, laid = own(), np.array([[[3.0, 2.5, 1], [0, 2.5, 1], [0, 0, 0]]])
    beamng_level._levelled(grid, z, side, still, [], [ours], laid)
    assert ours.positions[0, 1] == own().positions[0, 1] and ours.positions[1, 1] == pytest.approx(0.06 * 2.5, abs=0.02)
    assert down < -0.5 and fence.positions[:, 1] == pytest.approx([2 + down, 3.5, 16], abs=0.01)  # its foot, not its top


def test_the_outside_of_a_bend_between_two_side_roads_is_filled(tmp_path):
    level_ = beamng_level.Level("x", tmp_path)
    road = lambda name, *nodes, material="seal": {"name": name, "material": material, "renderPriority": 11,  # noqa: E731
                                                  "nodes": [[*xy, 0.0, 6.0] for xy in nodes]}
    fill = lambda *roads: beamng_level._corners_filled(level_, list(roads), lambda xy: np.zeros(len(xy)))  # noqa: E731
    west, north = road("road_1_0", (-50, 0), (0, 0)), road("road_2_0", (0, 40), (0, 0))
    corner, = fill(west, north)
    square = shapely.union_all([shapely.LineString(np.array(r["nodes"])[:, :2]).buffer(3, cap_style="flat") for r in (west, north)])
    outside = shapely.Point(1.9, -1.9)  # nearer than the edge, and on neither
    assert not square.contains(outside) and shapely.LineString(np.array(corner["nodes"])[:, :2]).buffer(3, cap_style="flat").contains(outside)
    assert corner["drivability"] < 0 and corner["material"] == "seal" and corner["renderPriority"] == 11
    assert not fill(west, road("road_2_0", (0, 0), (50, 1)))  # as good as straight
    assert not fill(west, road("road_2_0", (0, 0), (50, 0)), north)  # a junction of three has no gap
    assert not fill(west, road("road_2_0", (0, 40), (0, 0), material="gravel"))


def test_the_roads_over_and_under_the_route_are_no_junctions(built, tmp_path):  # noqa: F811
    work, _ = built
    road, region = beamng_level.OneRoad.read(work), made_up_region(ROUTE.waypoints)
    scene, c = road.scene, road.c
    grid = ground.fitting(c["xy"] - (scene.frame.e0, scene.frame.n0))
    # The town's south street is in a cutting 9 m deep at x = 100, and in one of 4 m at x = 300: the first alone has room for a road
    # over it. A creek crosses the side road off its south side, and another the street itself, on a bridge that's the track's.
    x, y = (v + o for v, o in zip(grid.points(), (scene.frame.e0 - E0, scene.frame.n0 - N0)))
    c["z"], level_z = np.full(len(c["z"]), scene.frame.h0 + 20), 20.0
    off = np.clip((np.abs(y) - 9) / 2, 0, 1)
    top = level_z + off * (9 * (np.abs(x - 100) < 40) + 4 * (np.abs(x - 300) < 40)) - 3 * (np.abs(y + 100) < 6) - 3 * (np.abs(x - 180) < 6)
    land = beamng_level.Land(grid, {}, top, [], None, top, {}, None, None, None)
    over = {"highway": "tertiary", "bridge": "yes", "layer": "1"}
    street = block()
    data = osm((street[:25], STREET | {"bridge": "yes"}), (street[24:], STREET | {"bridge": "yes"}),
               ([(100, -60), (100, -15)], SIDE), ([(100, -15), (100, 15)], over), ([(100, 15), (100, 60)], SIDE),
               ([(300, -60), (300, -15)], SIDE), ([(300, -15), (300, 15)], over),
               ([(300, 15), (300, 60)], SIDE | {"surface": "gravel"}),
               ([(210, 0), (210, -90)], SIDE), ([(210, -90), (210, -110)], over), ([(210, -110), (210, -150)], SIDE))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(osm_roads, "for_bbox", lambda *a, **k: data)
        mapped = beamng_level.Mapped.read([road], config.load(), region, grid)
        roads, _, _, bridges = beamng_level._roads(beamng_level.Level("x", tmp_path / "x"), [road], mapped, region, land, "x",
                                                          beamng_level.Walls(np.zeros((0, 3, 3))))
    side = [r for r in roads if r["name"].startswith("road_")]
    by_place = lambda px, py: [r for r in side if shapely.LineString(np.array(r["nodes"])[:, :2]).distance(  # noqa: E731
        shapely.Point(px + E0 - scene.frame.e0, py + N0 - scene.frame.n0)) < 0.5]
    up, = by_place(100, 0)
    assert up["material"].endswith("_unseen") and up["overObjects"]
    assert min(n[2] for n in up["nodes"]) == pytest.approx(level_z + 9, abs=0.2)
    assert not by_place(300, 0) and by_place(300, -30)  # no room: it stops on both sides
    # Gravel ends under the asphalt of a road it comes to, which it hid as far as that one's middle.
    assert by_place(300, 40)[0]["renderPriority"] > by_place(300, -30)[0]["renderPriority"] > beamng_level.LINES_OVER
    creek_, = (r for r in by_place(210, -100) if r["material"].endswith("_unseen"))
    assert min(n[2] for n in creek_["nodes"]) == pytest.approx(level_z, abs=0.2)
    assert {m.material for m in bridges.meshes} == {"road_side_bridge", "bridge_concrete", "rail"} <= set(bridges.materials)
    tri = np.concatenate([np.asarray(m.positions)[np.asarray(m.triangles)] for m in bridges.meshes])
    assert len(tri) > 100
    drawn = from_ac(tri.reshape(-1, 3))[:, :2] - (E0 - scene.frame.e0, N0 - scene.frame.n0)
    assert all(np.hypot(*(drawn - at).T).min() < 5 for at in ((100, 0), (210, -100))) and np.hypot(*(drawn - (180, 0)).T).min() > 30
    z = land.top.copy()  # heights that have a bridge's own top in them: it's levelled as any road on the ground is
    lying = [mapped.beds(grid, z, [road])]
    assert [mapped.ways[i].bridge for i in mapped.no_room] == [True]  # to what it meets it's a bridge, drawn or not
    x, y = np.meshgrid(grid.x0 + np.arange(grid.size) * grid.cell, grid.y0 + np.arange(grid.size) * grid.cell)
    creek = np.abs(y - (N0 - scene.frame.n0 - 100)) < 9.5
    assert mapped.ways[-2].bridge
    z[creek] = level_z
    lying.append(mapped.beds(grid, z, [road]))
    at = np.array([210 + E0 - scene.frame.e0, N0 - scene.frame.n0 - 100])
    assert [np.hypot(*(b.xy - at).T).min() < 2 for b in lying] == [False, True] and not mapped.ways[-2].bridge


def test_the_end_of_a_road_under_a_deck_is_where_the_deck_is():
    """At Auckland's motorway the game set its cars down inside the bridge, up to 4.7 m under its road, and they were wrecked at once."""
    line, z = np.column_stack([np.arange(41.0), np.zeros(41)]), np.full(41, 10.0)
    deck = side_bridges.Bridge(line, z, 8.0, z, [0], [1], shapely.Point(), 0 * z)
    nodes, over = np.array([[30.0, 0], [60, 0], [90, 0]]), beamng_level._over_a_deck
    assert over([deck], nodes, np.array([6.0, 10, 10])) and not over([deck], nodes, np.array([9.9, 0, 0])) and not over([], nodes, np.zeros(3))


def test_the_ground_is_level_under_a_ramp_as_far_as_the_route_is_wide_there():
    """Sydney's freeway is 24 m wide at one place. Where it was 9, the ground a ramp came along lay as the heights had it: a bank a metre high
    across it, and no car got to the freeway."""
    s = np.arange(0.0, 400.0)
    half = np.where(s < 20, 12.0, 4.5)
    route = beamng_level.Route({"s": s, "xy": np.column_stack([s, 0 * s]), "z": 0 * s, "bridge": s < 0, "tunnel": s < 0}, {"half_left": half, "half_right": half},
                               LocalFrame(0, 0, 0))
    ramp, past = side_bridges.Way(np.array([[100.0, 30], [250, 0]]), (1, 2), 4.0, False), side_bridges.Way(np.array([[300.0, 60], [300, 0]]), (3, 4), 6.0, False)
    link = {"id": 1, "tags": {"highway": "motorway_link"}}
    mapped = beamng_level.Mapped([link, link], [ramp, past], {2})
    lying = mapped.beds(ground.Grid(-50.0, -250.0, 1.0, 501), np.zeros((501, 501)), [SimpleNamespace(route=route, sec=route.sec)])
    # The end of a street's bridge over the route, on the bank of its cutting, goes no nearer than it's wide anywhere.
    assert [lying.xy[lying.road == k, 1].min() for k in (0, 1)] == pytest.approx([4.5 + beamng_level.TRACK_OFF_M, 12 + beamng_level.TRACK_OFF_M], abs=0.1)


def test_the_ground_is_not_levelled_for_a_road_that_a_bridge_goes_on_over():
    """Dominion Road's bridge in Auckland began at the top of its bank. The road's own bed ran on under it, 17 % steep, and then there was
    no bank any more: the bridge ended where the map has it, 5 m further down."""
    grid = ground.Grid(-70.0, -70.0, 1.0, 141)
    x, y = np.meshgrid(*[grid.x0 + np.arange(grid.size)] * 2)
    z = creek(np.column_stack([x.ravel(), y.ravel()]), 24.0, 6.0, 0.4).reshape(x.shape)
    ways = [a_way([(-65, 0), (-14, 0)], (1, 2)), a_way([(-14, 0), (14, 0)], (2, 3), bridge=True), a_way([(14, 0), (65, 0)], (3, 4))]
    mapped = beamng_level.Mapped([{"id": i, "tags": {"highway": "primary"} | ({"bridge": "yes"} if i == 1 else {})} for i in range(3)], ways, set())
    s = np.arange(0.0, 100.0)
    route = beamng_level.Route({"s": s, "xy": np.column_stack([s - 50, 0 * s + 60]), "z": 0 * s, "bridge": s < 0, "tunnel": s < 0},
                               {"half_left": 0 * s + 4, "half_right": 0 * s + 4}, LocalFrame(0, 0, 0))
    roads = [SimpleNamespace(route=route, sec=route.sec, line=shapely.LineString(route.xy))]
    found, lying = mapped.bridges(grid, z, roads), mapped.beds(grid, z, roads)
    ends = found[0].line[:, 0].min(), found[0].line[:, 0].max()
    assert ends[0] < -23 and ends[1] > 23
    on = lying.xy[:, 0]
    assert ((on < ends[0] + 0.1) | (on > ends[1] - 0.1)).all() and on.min() < -60 and on.max() > 60


def test_a_side_road_the_track_has_no_opening_for_gets_one():
    """A road 8 m wide along x, with a kerb and a footpath 15 cm up along it to y = 7, and ground that climbs past them."""
    road = shapely.box(-60, -4, 60, 4)
    on_road = lambda xy: np.abs(xy[:, 1]) <= 4  # noqa: E731
    shut = lambda xy: (xy[:, 1] > 4) & (xy[:, 1] < 7)  # noqa: E731
    height = lambda xy: np.where(on_road(xy), 0.0, np.where(shut(xy), 0.15, 0.15 + 0.1 * (xy[:, 1] - 7)))  # noqa: E731
    line = np.array([[0.0, 0], [30, 60]])
    (a, b), = openings.runs(line, shut, on_road)
    assert line[1] / np.linalg.norm(line[1]) @ [0, 1] * np.array([a, b]) == pytest.approx([4, 7.5], abs=0.4)
    made = openings.opening(openings.outline(line, a, b, 6.0, road), road, height, lambda xy: height(xy) - 0.2)
    at = made.pos
    assert made.outline.contains(shapely.Point(2.5, 5)) and shapely.intersection(made.outline, road).area < 0.1
    assert made.outline.intersection(shapely.box(-60, 4, 60, 4.1)).area / 0.1 > 6 / 0.89 + 3  # wider at the road, with round corners
    rim = shapely.distance(made.outline.exterior, shapely.points(at[:, :2])) < 0.01
    beside = height(at[:, :2])
    assert np.abs(at[rim, 2] - beside[rim]).max() < 0.16 and at[rim][at[rim][:, 1] < 4.02][:, 2] == pytest.approx(0, abs=0.01)
    x, y, z = at[made.tri].transpose(2, 0, 1)
    up = np.cross(at[made.tri][:, 1] - at[made.tri][:, 0], at[made.tri][:, 2] - at[made.tri][:, 0])
    assert (up[:, 2] > 0).all()
    past = ~shapely.contains_xy(shapely.buffer(made.outline, 0.02), *at[:, :2].T)  # its hem, under what's round it
    assert up[~past[made.tri].any(axis=1), 2].sum() / 2 == pytest.approx(made.outline.area, rel=0.03)
    assert np.abs(shapely.distance(made.outline, shapely.points(at[past, :2])) - openings.HEM_M).max() < 0.04
    assert (at[past, 2] < beside[past]).all() and (at[past, 2] > beside[past] - 0.2).all()
    assert past.sum() == rim.sum() and shapely.union_all(shapely.polygons(at[made.tri][:, :, :2])).buffer(0.001).contains(shapely.LineString([(-2, 4), (6, 4)]))
    way = shapely.get_coordinates(shapely.line_interpolate_point(shapely.LineString(line), np.arange(a, b, 0.25)))
    along = validate._Cover(at[made.tri][:, :, [0, 2, 1]]).top(way)
    assert np.isfinite(along[1:-1]).all() and np.nanmax(np.abs(np.diff(along))) < 0.05  # no kerb in the middle of it
    assert openings.opening(made.outline, road, lambda xy: height(xy) * 4, lambda xy: height(xy) * 4 - 0.2) is not None
    assert openings.opening(made.outline, road, lambda xy: np.maximum(xy[:, 1] - 4, 0), lambda xy: xy[:, 1] - 5) is None  # up a bank
    assert made.cut.contains(shapely.Point(2.3, 4.05)) and not made.cut.intersects(shapely.Point(20, 5))
    assert not openings.runs(line, lambda xy: np.zeros(len(xy), bool), on_road) and not openings.runs(line, lambda xy: xy[:, 1] > 4, on_road)


def test_an_opening_goes_on_as_far_as_the_footpath_is_under_the_roads_edge():
    """Side roads 6 m wide that leave a road along x, 8 m wide, beside whose kerb a footpath runs to y = 7."""
    on_road = lambda xy: np.abs(xy[:, 1]) <= 4  # noqa: E731
    shut = lambda xy: (xy[:, 1] > 4) & (xy[:, 1] < 7)  # noqa: E731

    def clear(line: np.ndarray, part: float) -> float:  # how far along until what's at this part of its width is off the path
        way = (line[1] - line[0]) / np.linalg.norm(line[1] - line[0])
        return float((7 - part * 6 * way[0]) / way[1])
    square, flat = np.array([[0.0, 0], [0, 60]]), np.array([[0.0, 0], [60, 20]])
    for line in (square, flat):
        (a, b), = openings.runs(line, shut, on_road, 6.0)
        (_, middle), = openings.runs(line, shut, on_road)
        assert b == pytest.approx(clear(line, -0.45) + openings.PAST_M, abs=0.5)
        assert b >= middle - 0.3
        assert line is square or b > middle + 6
        back = openings.runs(line[::-1], shut, on_road, 6.0)  # drawn the other way, it's the same stretch
        assert back[0] == pytest.approx((shapely.LineString(line).length - b, shapely.LineString(line).length - a), abs=0.3)
    beside = np.array([[0.0, 0], [8, 4.5], [60, 10.5]])  # one that goes on beside the path, never quite clear of it
    (a, b), = openings.runs(beside, shut, on_road, 6.0)
    (_, middle), = openings.runs(beside, shut, on_road)
    assert middle + 6 < b < middle + openings.ALONG_M + 1


def test_a_long_side_road_is_drawn_in_pieces():
    """The game drew the first 11,000 m2 of one and then no more of it."""
    x = np.arange(0, 3001, 12.0)
    xy = np.column_stack([x, 40 * np.sin(x / 90)])
    road = beamng_level._decal_road(None, "road_7_0", xy, x / 50, 7.0, "level_side_road", 0.8, lanes=(1, 0))
    for cell, most in ((1.0, 4000), (2.0, 6000), (8.0, 6000)):
        got = beamng_level._in_pieces(road, cell)
        assert [o["name"] for o in got] == ["road_7_0", *(f"road_7_0_{k}" for k in range(1, len(got)))]
        assert got[0]["nodes"] + [n for o in got[1:] for n in o["nodes"][1:]] == road["nodes"]
        assert all(a["nodes"][-1] == b["nodes"][0] == [*b["position"], 7.0] for a, b in itertools.pairwise(got))
        area = [7 * shapely.LineString(np.array(o["nodes"])[:, :2]).length for o in got]
        assert max(area) <= most + 1 and len(got) < 2.2 * sum(area) / most + 1
        turns = [math.atan2(*(np.subtract(o["nodes"][1], o["nodes"][0])[1::-1])) - math.atan2(*(np.subtract(p["nodes"][-1], p["nodes"][-2])[1::-1]))
                 for p, o in itertools.pairwise(got)]
        assert np.abs(turns).max() < math.radians(3)  # where it's nearly straight
    assert beamng_level._in_pieces(road | {"material": "level_unseen"}, 1.0) == [road | {"material": "level_unseen"}]
    far = beamng_level._decal_road(None, "road_8_0", np.array([[0.0, 0], [900, 0], [1800, 0]]), np.zeros(3), 7.0, "level_side_road", 0.8)
    assert len(beamng_level._in_pieces(far, 1.0)) == 2


def test_a_city_s_side_roads_share_out_their_asphalt(tmp_path):
    """The game drew the first 2,000,000 m2 or so of one material in a level, and then no more of it."""
    level = beamng_level.Level("city", tmp_path, grass.TASMANIA)
    for name in ("city_side_road", "city_side_road_gravel", "city_unseen"):
        level.material("art/road", formats.material(name, "/levels/city/art/road/x.color.png", roughness=0.9) | formats.LAID)
    roads = [{"name": f"road_{k}_0", "material": name, "nodes": [[0.0, 9.0 * k, 0.0, 6.0], [1000.0, 9.0 * k, 0.0, 6.0]]}
             for k, name in enumerate(["city_side_road", "city_unseen"] * 450 + ["city_side_road_gravel"])]
    for cell, copies in ((1.0, 6), (2.0, 3)):
        got = beamng_level._shared_out(level, roads, cell)
        assert [o | {"material": ""} for o in got] == [o | {"material": ""} for o in roads]
        used = collections.Counter(o["material"] for o in got)
        assert set(used) == {"city_unseen", "city_side_road", "city_side_road_gravel", *(f"city_side_road_{k}" for k in range(2, copies + 1))}
        assert max(n for name, n in used.items() if name != "city_unseen") * 6000 <= 1.0e6 * cell / 2 + 6000
    made = level.materials["art/road"]
    assert made["city_side_road_2"]["mapTo"] == "city_side_road_2" and made["city_side_road_2"]["Stages"] == made["city_side_road"]["Stages"]
    assert len({m["persistentId"] for m in made.values()}) == len(made) == 3 + 5


def test_a_city_s_furthest_side_roads_are_left_out():
    route = np.array([[0.0, 0], [1000, 0]])
    lines = [np.array([[0.0, y], [500, y]]) for y in (900, 20, 300, -40, -2000)]
    assert beamng_level._nearest_roads(lines, [route], 5000) == [0, 1, 2, 3, 4]
    assert beamng_level._nearest_roads(lines, [route], 1600) == [1, 2, 3]
    assert beamng_level._nearest_roads(lines, [route, route + (0, 900)], 1600) == [0, 1, 3]
    assert beamng_level._nearest_roads([], [route], 1600) == []


def test_side_roads_lie_the_same_with_their_places_further_apart():
    """As on a coarser grid: a road over a hump 2 m high, 60 m long, with another that ends on it."""
    height = lambda xy: 0.05 * xy[:, 0] + 2 * np.exp(-((xy[:, 0] - 150) / 20) ** 2) + 0.2 * np.sin(xy[:, 0] / 2)  # noqa: E731
    lines = [(np.array([[0.0, 0], [300, 0]]), 6.0), (np.array([[150.0, 0], [150, 100]]), 5.0)]
    x, y = np.meshgrid(np.arange(10.0, 290, 2), np.arange(-12.0, 90, 2))
    points = np.column_stack([x.ravel(), y.ravel(), height(np.column_stack([x.ravel(), y.ravel()]))])
    made = [beds.Beds.of(lines, every).standing(height).levelled(points, np.full(len(points), 100.0)) for every in (1.0, 2.0, 4.0)]
    assert np.abs(made[0] - points[:, 2]).max() > 0.2
    assert np.abs(made[1] - made[0]).max() < 0.1 and np.abs(made[2] - made[0]).max() < 0.2


def test_only_the_signs_that_stand_in_an_opening_go():
    sign = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0, 2.0], [0.6, 0, 2.0]])
    pos = np.concatenate([sign, sign + [5.0, 0, 0]])
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    part = formats.Part("signs", pos, np.zeros_like(pos), np.arange(16.0).reshape(-1, 2), np.concatenate([tri, tri + 4]))
    left = openings.standing_clear(part, shapely.box(-1, -1, 0.5, 1))  # the first one's top reaches past it
    assert left.pos == pytest.approx(pos[4:]) and left.tri.tolist() == tri.tolist() and left.uv == pytest.approx(part.uv[4:])
    assert openings.standing_clear(part, shapely.box(5.5, -1, 9, 1)).tri.shape == (4, 3)  # only a top
    assert openings.standing_clear(part, shapely.box(-1, -1, 9, 1)) is None and openings.standing_clear(part, shapely.box(20, 0, 21, 1)) is part


def test_the_lines_on_a_side_road_stop_at_the_route_and_go_over_its_own_bridge(tmp_path):
    level = beamng_level.Level("t", tmp_path / "levels" / "t")
    route = SimpleNamespace(route=SimpleNamespace(xy=np.array([[-100.0, 0], [100, 0]])), sec={"half_left": np.array([4.0]), "half_right": np.array([4.0])})
    main, line = {"highway": "secondary", "maxspeed": "100"}, np.array([[0.0, 0], [0, 100], [0, 130], [0, 200]])
    mapped = beamng_level.Mapped([{"id": 7, "tags": main}], [side_bridges.Way(line, (1, 2, 3, 4), 6.4)], {1})
    make = lambda k, a, b, m: beamng_level._decal_road(level, f"road_7_{k}", line[a:b + 1], np.full(b + 1 - a, 5.0), 6.4, m, 1.0)  # noqa: E731
    pieces = [make(0, 0, 1, "t_side_road"), make(1, 1, 2, "t_unseen"), make(2, 2, 3, "t_side_road")]
    deck = formats.Part("x", np.array([[-4.0, 100, 6], [4, 100, 6], [4, 130, 6], [-4, 130, 6]]), np.zeros((4, 3)), np.zeros((4, 2)), np.array([[0, 1, 2], [0, 2, 3]]))
    bridges = Scene(None, decks.meshes("SIDE_BRIDGE_" + beamng_level.SIDE_BRIDGE.upper(), "x", [decks.Piece(deck.pos, deck.nrm, deck.uv, deck.tri)], LocalFrame(0, 0, 0)), {}, {})
    lines, (over,) = beamng_level._side_lines(level, [route], pieces, mapped, SimpleNamespace(rules=AUSTRALIA), bridges)
    at = [np.array(o["nodes"]) for o in lines]
    assert len(lines) == 6 and {round(n[0, 0], 2) for n in at} == {0, 3.05, -3.05}  # its middle and both edges, on both sides of the bridge
    assert min(n[:, 1].min() for n in at) == pytest.approx(4 + beamng_level.LINES_OFF_M)  # none in the route's own mouth
    assert all(o["drivability"] < 0 and o["renderPriority"] < pieces[0]["renderPriority"] for o in lines)
    assert {o["textureLength"] for o in lines} == {12, 1}
    parts = formats.read_dae((level.root / "art/shapes/world/side_bridge_lines.dae").read_text(encoding="utf-8")).values()
    pos = np.concatenate([p.pos for p in parts]) + over["position"]
    assert pos[:, 2] == pytest.approx(6 + beamng_level.LINE_UP_M, abs=1e-3) and (pos[:, 1].min(), pos[:, 1].max()) == pytest.approx((100, 130))
    for p in parts:
        a, b, c_ = p.pos[p.tri].transpose(1, 0, 2)
        assert (np.cross(b - a, c_ - a)[:, 2] > 0).all()  # seen from above
        assert {0.0, 1.0} == set(p.uv[:, 0].round(3)) and np.ptp(p.uv[:, 1]) >= 2.5  # its picture goes along it from top to bottom


def test_a_road_s_picture_goes_along_it_from_top_to_bottom(tmp_path):
    """In the game an edge line was dashes of half a metre, and the grass between a gravel road's wheel tracks lay across it."""
    level = beamng_level.Level("t", tmp_path / "levels" / "t")
    for mark, gap, share in ((1.0, 0.0, 1.0), (3.0, 9.0, 0.25)):
        name = beamng_level._line(level, side_lines.Paint(mark, gap)).removeprefix("t_")
        paint = np.asarray(Image.open(level.root / f"art/road/{name}_o.data.dds").convert("L"))
        assert paint.shape == (256, 16) and (paint[:round(256 * share), 5:11] > 200).all()
        assert not paint[:, [0, 1, 14, 15]].any() and not paint[round(256 * share) + 4:].any()
    assert all(m["translucent"] and m["translucentZWrite"] for m in level.materials["art/road"].values())  # or bumpy asphalt tears it


def test_a_gravel_side_road_s_wheel_tracks_go_along_it(level):
    root = level[0] / "levels/the_block"
    materials = json.loads((root / "art/road/main.materials.json").read_text(encoding="utf-8"))
    for kind in ("", "_gravel"):
        assert formats.LAID.items() <= materials[f"the_block_side_road{kind}"].items()
    picture = np.asarray(Image.open(root / "art/road/side_road_gravel.color.dds").convert("RGB"), float)
    assert picture.shape[0] > picture.shape[1]  # as long as the ordinary track's is, down the picture
    green = picture[..., 1] - picture[..., 0]
    assert green.mean(axis=0).std() > 3 * green.mean(axis=1).std()  # the grass is a stripe down it


def test_a_town_street_s_usual_limit_is_a_whole_number_on_its_country_s_signs():
    street = {"highway": "residential"}
    assert beamng_level._limit(street, False) == 50 and beamng_level._limit(street, True) == pytest.approx(30 * 1.609344)
    assert beamng_level._limit(street | {"maxspeed": "20 mph"}, True) == pytest.approx(20 * 1.609344) and not beamng_level._limit({"highway": "tertiary"}, True)


@pytest.mark.parametrize("tags, is_", [
    ({"highway": "residential"}, (5.8, False, (1, 1))),
    ({"highway": "tertiary", "width": "3.5", "lanes": "2"}, (3.5, False, (1, 1))),
    ({"highway": "unclassified", "surface": "gravel"}, (5.0, True, (1, 1))),
    ({"highway": "primary", "lanes": "4"}, (13.6, False, (2, 2))),
    ({"highway": "secondary", "lanes": "2", "oneway": "yes"}, (6.4, False, (2, 0))),
    ({"highway": "primary", "lanes": "5", "oneway": "-1"}, (17.0, False, (3, 0))),  # no more than obey its traffic lights
])
def test_a_side_road_is_as_wide_as_it_s_mapped(tags, is_):
    assert beamng_level._side_road(tags) == is_


def test_traffic_keeps_to_the_real_limits_and_lanes(tmp_path):
    two = {"highway": "secondary"}
    work, c, frame = a_route(tmp_path, [(two, False), (two | {"lanes:forward": "1", "lanes:backward": "2"}, True),
                                        (two | {"oneway": "yes", "lanes": "3"}, False), (two | {"lanes": "3"}, False)],
                             limits=[[0.0, 80, 80], [100.0, None, None], [250.0, 60, 60]])
    sec = {"half_left": np.where(c["run"] == 1, 7.0, 3.5), "half_right": np.full(len(c["s"]), 3.5)}
    roads = beamng_level._route_roads(beamng_level.Level("x", tmp_path), work, c, sec, frame, [133.0], "m")
    assert [round(float(o["speedLimit"]) * 3.6) for o in roads if isinstance(o["speedLimit"], str)] == [80, 0, 60, 60, 60]
    assert [(o["lanesLeft"], o["lanesRight"], o["oneWay"]) for o in roads] == [
        (1, 1, False), (1, 1, False), (2, 1, False), (2, 0, True), (1, 1, False)]  # no more than it's wide enough for
    nodes = [np.array(o["nodes"]) for o in roads]
    assert all(np.array_equal(a[-1], b[0]) for a, b in zip(nodes, nodes[1:]))  # each begins where the one before it ends
    assert 133.0 in nodes[1][:, 1]  # where another road meets it
    assert nodes[2][5, 0] == -1.75 and nodes[2][5, 3] == 10.5  # its points are in the middle of all its lanes
    assert [o["name"] for o in roads[:2]] == ["route", "route_2"]


@pytest.mark.parametrize("lanes, kept", [(3, 3), (4, 2), (5, 3), (6, 2)])
def test_traffic_has_the_middle_of_a_wide_one_way_street(tmp_path, lanes, kept):
    work, c, frame = a_route(tmp_path, [({"highway": "primary", "oneway": "yes", "lanes": str(lanes)}, False)])
    sec = {k: np.full(len(c["s"]), 1.6 * lanes) for k in ("half_left", "half_right")}
    (road,) = beamng_level._route_roads(beamng_level.Level("x", tmp_path), work, c, sec, frame, [], "m")
    assert (road["lanesLeft"], road["lanesRight"]) == (kept, 0) and road["nodes"][3][3] == pytest.approx(3.2 * kept, abs=0.05)


def test_the_small_map_knows_the_streets_names(tmp_path):
    work, c, frame = a_route(tmp_path, [({}, False)], names=[[0.0, "Long Road", "A1"], [600.0, "Short Street", ""]])
    sec = {"half_left": np.full(len(c["s"]), 3.5), "half_right": np.full(len(c["s"]), 3.5)}
    bent = shapely.LineString([(10 + 10 * k, 300 + 30 * (k % 2)) for k in range(25)])
    streets = beamng_level._named(work, c, sec, frame, "Long Road", [
        ("Far Lane", "residential", shapely.LineString([(900, 0), (900, 90)]), 7.0), ("Side Street", "tertiary", bent, 6.0)])
    zones = street_names.sites("x", streets)["zones"]
    assert [z["name"] for z in zones] == ["Short Street", *["Side Street"] * 3, "Far Lane"]  # the level's own title needs none
    assert len({z["oldId"] for z in zones}) == len(zones) and max(len(z["vertices"]) for z in zones) <= 28
    rank = {z["name"]: z["customFields"]["values"]["priority"] for z in zones}
    assert rank["Short Street"] > rank["Side Street"] > rank["Far Lane"]
    side = shapely.union_all([shapely.Polygon([v[:2] for v in z["vertices"]]) for z in zones if z["name"] == "Side Street"])
    assert side.buffer(0.1).covers(bent)


def crossroads(tmp_path):
    """A track's record of one crossroads with cycling lights, 500 m along a straight road to the north, and its lenses."""
    work = WorkDir(tmp_path / "lights")
    legs = [{"route": "before", "side": None, "heading": -np.pi / 2, "inbound": True, "outbound": True, "lanes": 1},
            {"route": "after", "side": None, "heading": np.pi / 2, "inbound": True, "outbound": True, "lanes": 1},
            {"route": None, "side": "L", "heading": np.pi, "inbound": True, "outbound": True, "lanes": 1, "stop_m": 9.0},
            {"route": None, "side": "R", "heading": 0.0, "inbound": False, "outbound": True, "lanes": 1}]
    work.write_json("01_route", "signals.json", {"sites": [{"id": 4, "node": 1, "kind": "junction", "legs": legs}]})
    work.write_json("04_mesh", "signal_lines.json", {"drawn": [{"site": 4, "before": {"stop_m": 490.0}, "after": {"stop_m": None}}]})
    work.write_json("04_mesh", "signals.json", {"drawn": [
        {"site": 4, "station_m": 500.0, "vehicle_faces": 9, "cycle": {"slot": 3, "groups": ["A", "A", "B", "B"]}}, {"station_m": 900.0}]})
    lens = np.array([[3.0, 3.4, -500.0], [3.2, 3.4, -500.0], [3.1, 3.6, -500.0]])  # our axes: up is y, and north is -z
    scene = Scene(None, [Mesh(f"SIGNAL_LENS_3{name}_0", signals.LENS_MATERIAL, lens + (0, i / 10, 0), np.zeros((3, 3)), np.zeros((3, 2)),
                              np.array([[0, 1, 2]])) for i, name in enumerate(("A_RED", "A_AMBER", "A_GREEN", "B_RED", "B_PED_GREEN"))])
    return beamng_track.junctions(work, scene, straight(1000.0))


def test_each_way_into_a_junction_stops_at_its_line_in_its_own_lane(tmp_path):
    (j,) = crossroads(tmp_path)
    back, ahead, side = j.ways_in  # the way out on the right has no lights
    assert (ahead.group, back.group, side.group) == ("A", "A", "B")
    assert ahead.stop[1] == pytest.approx(490) and ahead.stop[0] < 0 and ahead.along == pytest.approx([0, 1])
    assert back.stop[1] == pytest.approx(510) and back.stop[0] > 0 and back.along == pytest.approx([0, -1])
    assert side.stop[:2] == pytest.approx([-9, 500 + beamng_track.SIDE_LANE_M], abs=1) and side.along == pytest.approx([1, 0], abs=1e-9)
    assert set(j.lenses) == {("A", "RED"), ("A", "AMBER"), ("A", "GREEN"), ("B", "RED"), ("B", "PED_GREEN")}


def test_a_side_road_s_stop_line_follows_its_bend(tmp_path):
    level = beamng_level.Level("town", tmp_path / "levels" / "town")

    def road(name, *points, **more):
        xy = np.array(points, float)
        return beamng_level._decal_road(level, name, xy, np.zeros(len(xy)), 6.0, "seal", 0.8, **more)

    bent = road("road_1_0", (-30, 530), (-9, 505), (0, 500))  # from the north-west, where the lights' record has it from the west
    others = [road("route", (0, 0), (0, 1000)), road("road_2_0", (-9, 480), (-9, 520)), road("road_3_0", (0, 500), (-40, 500), lanes=(1, 0))]
    (j,) = beamng_level._on_the_roads(crossroads(tmp_path), [*others, bent])
    _, ahead, side = j.ways_in
    along = np.array([9, -5]) / np.hypot(9, 5)
    assert side.along == pytest.approx(along) and ahead.along == pytest.approx([0, 1])
    line = shapely.LineString([p[:2] for p in bent["nodes"]])
    assert line.distance(shapely.Point(side.stop[:2])) == pytest.approx(beamng_track.SIDE_LANE_M, abs=0.05)


def test_a_one_way_street_s_lights_are_obeyed_at_its_middle(tmp_path):
    level = beamng_level.Level("town", tmp_path / "levels" / "town")
    road = beamng_level._decal_road(level, "route", np.array([[1.0, 0.0], [1.0, 1000.0]]), np.zeros(2), 6.0, "seal", 0.8, lanes=(2, 0))
    _, ahead, side = beamng_level._on_the_roads(crossroads(tmp_path), [road])[0].ways_in
    assert ahead.stop[:2] == pytest.approx([1.0, 490.0]) and side.stop[0] == pytest.approx(-9, abs=0.1)


def test_traffic_lights_take_turns_and_cars_obey_no_walker_s(tmp_path):
    (j,) = crossroads(tmp_path)
    made, walkers = traffic_lights.files([j])
    assert traffic_lights.problems(made, []) == []
    states = {c["name"]: c for c in made["controllers"]}
    assert set(states) == {"cars_0_A", "cars_0_B", "walkers_0_B"}
    turn = [[states[n]["id"] for n in names] for names in (("cars_0_A",), ("cars_0_B", "walkers_0_B"))]
    assert [p["controllerIds"] for p in made["sequences"][0]["phases"]] == turn
    assert {sum(x["duration"] for x in c["states"]) for c in states.values()} == {signals.CYCLE_PHASE_S}  # all of a turn alike
    assert {s["action"] for s in walkers["states"].values()} == {"none"}
    assert [i["name"].split("_")[0] for i in made["instances"]] == ["cars"] * 3 + ["walkers"]  # a car obeys the first it finds
    assert made["sequences"][0]["startTime"] == 3 * signals.CYCLE_SLOT_S - signals.CYCLE_S  # it has already begun
    assert {s["state"] for s in states["walkers_0_B"]["states"]} == set(walkers["states"])


def test_a_level_s_traffic_lights_light_their_own_lenses(tmp_path):
    level = beamng_level.Level("town", tmp_path / "levels" / "town")
    objects = beamng_level._traffic_lights(level, crossroads(tmp_path))
    made = json.loads((level.root / traffic_lights.FILE).read_text(encoding="utf-8"))
    assert {o["signalInstance"] for o in objects} == {"cars_0_A_0", "cars_0_B_0", "walkers_0_B"}
    assert traffic_lights.problems(made, objects) == []
    folder = level.root / "art/shapes/traffic_lights"
    (part,) = formats.read_dae((folder / "cars_0_A.dae").read_text(encoding="utf-8")).values()
    stage = level.materials["art/shapes/traffic_lights"][part.material]["Stages"][0]
    assert stage["instanceEmissive"] and stage["instanceDiffuse"] and stage["emissiveIntensityNits"] > 0
    seen = {}
    for which in ("baseColorMap", "colorPaletteMap"):
        im = opened((folder / f"{stage[which].rsplit('/', 1)[-1].removesuffix('.png')}.dds").read_bytes())
        seen[which] = [np.array(im.getpixel((8, int(v * im.height)))[:3]) for v in np.unique(part.uv[:, 1].round(3))]
    assert [int(np.argmax(c)) for c in seen["colorPaletteMap"]] == [0, 1, 2]  # red's light is the object's first colour
    red, amber, green = seen["baseColorMap"]
    assert red[0] > 4 * red[1] and amber[0] > amber[1] > 4 * amber[2] and green[1] > green[2] > 4 * green[0]
    assert [round(z, 1) for z in np.sort(part.pos[:, 2])[[0, -1]]] == pytest.approx([3.4 - 5, 3.8 - 5])
    assert beamng_level._traffic_lights(level, []) == []
    made["controllers"].pop()
    found = " ".join(traffic_lights.problems(made, [*objects, {"name": "x", "signalInstance": "nobody"}]))
    assert "has no lights" in found and "in no phase" in found and "x is lit by no traffic light" in found


@pytest.mark.parametrize("back", (False, True))
def test_a_long_road_has_a_split_time_every_few_kilometres(back):
    route, ends = straight(), {"start": 100.0, "finish": 11_900.0}
    face = np.array([0.0, -1 if back else 1, 0])
    if back:
        ends = {"start": 11_900.0, "finish": 100.0}
    way = beamng_track.Way("forward", {k: np.array([[-4.0, y, 0], [4, y, 0]]) for k, y in ends.items()}, (np.array([0, ends["start"], 0.0]), face), None)
    gates = beamng_level._gates(route, way)
    assert [g.name for g in gates] == ["Start", "Split 1", "Split 2", "Split 3", "Split 4", "Finish"]
    along = np.array([g.at[1] for g in gates])
    assert along[0] == ends["start"] and along[-1] == ends["finish"]
    assert np.all((np.abs(np.diff(along)) > 2000) & (np.abs(np.diff(along)) < 3000))
    for g in gates:
        assert g.wait[0] == pytest.approx(1.575 if back else -1.575)  # the left of the way it's driven
    assert (gates[0].at - gates[0].wait) @ face == pytest.approx(timed_runs.BEHIND_M)
    race = timed_runs.race(gates, "there")
    assert not race["classification"]["closed"] and len(race["segments"]) == 5
    assert race["endNode"] == race["pathnodes"][-1]["oldId"] == race["segments"][-1]["to"]


def test_a_broken_timed_run_is_found(level, tmp_path):
    folder = tmp_path / "x"
    shutil.copytree(level[0] / "gameplay/missions/the_block", folder)
    start = [json.loads((folder / "timeTrial/forward/info.json").read_text(encoding="utf-8"))["startTrigger"]["pos"]]
    assert timed_runs.problems(folder, "the_block", start) == []
    path = folder / "timeTrial/forward/race.race.json"
    race = json.loads(path.read_text(encoding="utf-8"))
    race["pathnodes"][1]["oldId"] = race["pathnodes"][0]["oldId"]
    race["startPositions"][0]["pos"] = [2 * a - b for a, b in zip(race["pathnodes"][0]["pos"], race["startPositions"][0]["pos"])]
    path.write_text(json.dumps(race), encoding="utf-8")
    (folder / "timeTrial/forward/thumbnail.jpg").unlink()
    found = "\n".join(timed_runs.problems(folder, "another", [[9e4, 0, 0]]))
    for words in ("two things have the same number", "nothing has the number", "Start stands past", "has no thumbnail.jpg", "is for the level the_block",
                  "over 200 m from anywhere"):
        assert words in found


# -- speed cameras, petrol pumps and bays --------------------------------------------------------------------------------

def test_a_speed_camera_looks_at_the_cars_that_come_both_ways(tmp_path):
    work, level, route = WorkDir(tmp_path / "work"), beamng_level.Level("a_road", tmp_path / "levels" / "a_road"), straight(1000.0)
    work.write_json("04_mesh", "road_guide.json", {"limits": [[0.0, 60, 80], [600.0, 0, 0]], "cameras": [[400.0, 0], [5.0, 50], [700.0, 0]]})
    made = beamng_level._speed_cameras(level, [SimpleNamespace(work=work, route=route)])
    traps = {o["name"]: o for o in made if o["class"] == "BeamNGTrigger"}
    ahead, back, start = traps.values()  # none measures before the road starts, and none where nobody knows the limit
    assert [round(float(t["speedLimit"]) * 3.6) for t in (ahead, back, start)] == [60, 80, 50]
    for t, y, way in ((ahead, 370, 1), (back, 430, -1)):
        assert t["position"][1] == pytest.approx(y, abs=4) and np.allclose(t["rotationMatrix"][3:6], (0, way, 0), atol=1e-6)
        assert t["scale"][0] > 7 and t["position"][2] - t["scale"][2] / 2 < 4  # from side to side, and down to the road
        flash = next(o for o in made if o["name"] == t["speedTrapLightName"])
        to_car = np.subtract(t["position"], flash["position"])[:2]
        assert flash["class"] == "SpotLight" and np.allclose(flash["rotationMatrix"][3:5], to_car / np.linalg.norm(to_car), atol=0.02)
        assert flash["position"][0] < -3.5  # beside the road, on its left
    poles = [o for o in made if o["class"] == "TSStatic"]
    assert len(poles) == 2 and all(o["shapeName"] == level.path("art/shapes/speed_camera/speed_camera.dae") for o in poles)
    assert freeroam.problems(level.root, made) == []
    assert len(freeroam.problems(level.root, [ahead | {"speedLimit": "0"}])) == 2
    assert beamng_level._speed_cameras(level, [SimpleNamespace(work=WorkDir(tmp_path / "none"), route=route)]) == []


def test_petrol_pumps_fill_a_car_that_stops_beside_them(tmp_path):
    groups, frame = {}, LocalFrame(0, 0, 0)
    drawer = canopies.Drawer(lambda key, material: groups.setdefault(material, buildings._Builder()), None, lambda e, n: (np.full(len(e), 4.0),) * 2,
                             lambda e, n, z: (e, z, -n), lambda e, n, z: (e, z, -n))
    turned = shapely.affinity.rotate(shapely.box(0, 0, 24, 12), 30)
    for poly in (turned, shapely.box(200, 0, 212, 7)):
        drawer.pumps(poly, 9.0, 1)
    mesh = groups[canopies.MATERIAL].mesh("CANOPY_0", canopies.MATERIAL)
    level = beamng_level.Level("town", tmp_path / "levels" / "town")
    made = beamng_level._petrol_stations(level, beamng_track.pumps([Scene(frame, [mesh])]))
    listed = json.loads((level.root / freeroam.STATIONS_FILE).read_text())["gasStations"]
    islands = [canopies.islands(p) for p in (turned, shapely.box(200, 0, 212, 7))]
    assert sorted(len(s["pumps"]) for s in listed) == sorted(map(len, islands)) and freeroam.problems(level.root, made) == []
    boxes = [o for o in made if o["class"] == "BeamNGGameplayArea"]
    for middle, along, _ in islands[0]:
        box = min(boxes, key=lambda o: np.hypot(*np.subtract(o["position"][:2], middle)))
        assert np.hypot(*np.subtract(box["position"][:2], middle)) < 0.05 and 4 < box["position"][2] < 5
        assert abs(np.dot(box["rotationMatrix"][:2], along)) < 0.01  # it reaches out to both sides of the island
        assert box["scale"][0] == box["scale"][1] > 2  # and as far along it, whichever way the game turns it
    made.pop()
    assert freeroam.problems(level.root, made) != []
    assert beamng_level._petrol_stations(level, beamng_track.pumps([Scene(frame, [])])) == []


def test_the_game_parks_its_cars_in_the_empty_bays(tmp_path):
    work, grid = WorkDir(tmp_path / "work"), ground.Grid(0.0, 0.0, 1.0, 101)
    folder = work.stage("04b_scenery")
    xy = np.array([[20.0, 30], [22.6, 30], [25.2, 30], [500, 30]])
    np.savez(folder / "car_parks.npz", xy=xy + 1000, into=np.tile([0.0, -1], (4, 1)), car=[-1, 2, -1, -1])
    land = beamng_level.Land(grid, {}, np.zeros((101, 101)), [], None, np.full((101, 101), 7.0), {}, None, None, None)
    road = SimpleNamespace(work=work, scene=Scene(LocalFrame(1000, 1000, 0)), holds=lambda at: at[:, 0] < 400)
    bays = beamng_level._bays([road], land)
    assert [b["pos"] for b in bays] == [[20, 30, 7], [25.2, 30, 7]]  # not where one of our own stands, nor off the map
    assert all(np.allclose(np.abs(b["rot"]), (0, 0, 1, 0), atol=1e-6) for b in bays)  # facing south
    assert street_names.sites("x", [], bays)["parkingSpots"] == bays and len({b["oldId"] for b in bays}) == 2
    assert len(freeroam.bays(np.zeros((5000, 3)), np.ones((5000, 2)))) == freeroam.MOST_BAYS
    road.holds = lambda at: at[:, 0] < 22
    assert len(beamng_level._bays([road], land)) == 1  # the other is a joined road's to put there
    road.work = WorkDir(tmp_path / "none")
    assert beamng_level._bays([road], land) == []


# -- races against the computer's cars ------------------------------------------------------------------------------------

def test_a_lap_can_be_raced_from_the_track_s_own_grid(level):
    folder = level[0] / "gameplay/missions/the_block"
    assert level[1]["races"] == len(list((folder / "aiRace").iterdir()))
    assert level[1]["chases"] == len(list((folder / "evade").glob("*"))) and level[1]["runaways"] == len(list((folder / "chase").glob("*")))
    about, race = (json.loads((folder / "aiRace/forward" / n).read_text(encoding="utf-8")) for n in ("info.json", "race.race.json"))
    told = about["missionTypeData"]
    assert race["endNode"] == -1 and race["segments"][-1]["to"] == race["startNode"] and told["lapCount"] > 1
    assert {"vehicleGroupByClass", "vehicleFilters", "damageLimit", "stoppedLimit", "damageFailText"} <= set(told)  # the game warns without
    grid = [p for p in race["startPositions"] if p["name"].startswith(races.GRID)]
    assert [p["name"] for p in grid] == [f"{races.GRID} {k + 1}" for k in range(len(grid))] and len(grid) > told["maxRacerCount"] >= told["racerCount"] >= 1
    (folder / "aiRace/forward" / told["raceFile"].split("/")[-1]).resolve(strict=True)
    line, ahead = (np.array(race["pathnodes"][0][k][:2]) for k in ("pos", "normal"))
    before = [(line - p["pos"][:2]) @ ahead for p in grid[:4]]
    assert 0 < before[0] == min(before)  # the first is in front, and none past the line


@pytest.mark.parametrize("back", (False, True))
def test_a_road_can_be_raced_from_one_end_to_the_other(tmp_path, back):
    route, level = straight(3000.0), beamng_level.Level("a_road", tmp_path / "levels" / "a_road")
    y, on = {"start": 2900.0, "finish": 100.0} if back else {"start": 100.0, "finish": 2900.0}, -1 if back else 1
    face = np.array([0.0, on, 0.0])
    grid = [(np.array([-2.0 * on, y["start"] - on * (5 + 8 * k), 0.0]), face) for k in range(12)]
    way = beamng_track.Way("forward", {k: np.array([[-4.0, v, 0], [4, v, 0]]) for k, v in y.items()}, grid[0], None, seconds=100, grid=grid)
    assert beamng_level._races(level, route, "A road", [way], PICTURES) == 1
    folder = tmp_path / "gameplay/missions/a_road"
    road = np.column_stack([0 * route.s, route.s, route.z, 0 * route.s + 7])
    assert races.problems(folder, "a_road", [road]) == []
    path = folder / "aiRace/forward/race.race.json"
    race, told = json.loads(path.read_text()), json.loads((path.parent / "info.json").read_text())["missionTypeData"]
    at = np.array([n["pos"][1] for n in race["pathnodes"]])
    assert at[[0, -1]] == pytest.approx(list(y.values())) and np.abs(np.diff(at)) == pytest.approx(races.GATE_EVERY_M, abs=20)
    assert race["endNode"] == race["pathnodes"][-1]["oldId"] and told["lapCount"] == 1 and told["maxRacerCount"] == races.MOST_CARS
    race["startPositions"] = [p for p in race["startPositions"] if p["name"] != f"{races.GRID} 3"][:-3]
    race["startPositions"][-1]["pos"] = race["startPositions"][-2]["pos"]
    path.write_text(json.dumps(race))
    found = "\n".join(races.problems(folder, "another", [road[:200]]))
    for words in ("another level", "places for 9 cars", "0.0 m from each other", "no road leads to Gate"):
        assert words in found


@pytest.mark.parametrize("back", [False, True])
def test_the_police_can_chase_a_player_from_one_end_of_a_road_to_the_other(tmp_path, back):
    route, level = straight(3000.0, 1.0), beamng_level.Level("a_road", tmp_path / "levels" / "a_road")
    y, on = {"start": 2900.0, "finish": 100.0} if back else {"start": 100.0, "finish": 2900.0}, -1 if back else 1
    at = (np.array([-2.0 * on, y["start"], 0.0]), np.array([0.0, on, 0.0]))
    way = beamng_track.Way("forward", {k: np.array([[-4.0, v, 0], [4, v, 0]]) for k, v in y.items()}, at, None, seconds=100)
    short = dataclasses.replace(way, key="short", gates=way.gates | {"finish": way.gates["start"] + (0, on * 1500.0, 0)})
    lap = dataclasses.replace(way, key="lap", gates={"line": way.gates["start"]})
    assert beamng_level._chases(level, route, "A road", [way, short, lap], PICTURES) == 1
    folder = tmp_path / "gameplay/missions/a_road"
    road = np.array([[0.0, 0.0, 0.0, 7.0], [0.0, 3000.0, 0.0, 7.0]])
    assert escape.problems(folder, "a_road", [road]) == []
    path = folder / "evade/forward/info.json"
    about, race = json.loads(path.read_text()), json.loads((path.parent / escape.PLACES).read_text())
    told = about["missionTypeData"]
    police = [p for p in race["startPositions"] if p["name"].startswith("Police Start")]
    cars = np.array([told["playerTransformPos"], *(p["pos"] for p in police)])
    # The player is 50 m on from the start, the police one behind another after them, and all are in the lane on the left.
    assert (cars[:, 1] - y["start"]) * on == pytest.approx([escape.AHEAD_M - 1, 36, 25, 14], abs=0.1)
    assert (cars[:, 0] * on < -1).all() and len(police) == told["spawnAmount"] == escape.POLICE
    assert len(told["playerTransformScl"]) == 3  # the game writes an error at each start without it
    assert told["hideoutPos"][1] == y["finish"] and told["hideoutScl"] > route.sec["half_left"][0]
    assert told["timeGold"] < told["timeSilver"] < told["timeBronze"] and set(about["careerSetup"]["defaultStarKeys"]) < set(escape.STARS)
    # A mission puts the player's car down by its own front, which is its -y, and the police by the way they're to drive.
    (px, py, pz, pw), (qx, qy, qz, qw) = told["playerTransformRot"], police[0]["rot"]
    ahead = lambda z, w: np.array([2 * z * w, 1 - 2 * z * z])  # noqa: E731 (a turn's own +y, turned clockwise from north)
    assert ahead(qz, qw) == pytest.approx([0, on], abs=1e-5) and ahead(pz, pw) == pytest.approx([0, -on], abs=1e-5)

    # Where cars drive on the right it's all turned over.
    told["hideoutPos"], told["hideoutRot"] = [3.0, y["finish"], 0], [0, 0, 0.6, 0.8]
    over = json.loads(turn_over.turned("info.json", json.dumps(about)))["missionTypeData"]
    assert over["playerTransformPos"] == [-cars[0][0], *cars[0][1:]] and over["hideoutPos"][0] == -3 and over["hideoutRot"] == [0, 0, -0.6, 0.8]

    told |= {"playerTransformRot": police[0]["rot"], "hideoutPos": [500, 500, 0], "spawnAmount": 5}
    police[1]["pos"] = police[0]["pos"]
    path.write_text(json.dumps(about))
    (path.parent / escape.PLACES).write_text(json.dumps(race))
    found = "\n".join(escape.problems(folder, "another", [road]))
    for words in ("another level", "3 places for 5 police cars", "0.0 m from each other", "ends away from any road", "faces the police"):
        assert words in found
    (path.parent / "thumbnail.jpg").unlink()
    assert escape.problems(folder, "a_road", [road]) == ["the chase forward has no thumbnail.jpg"]


@pytest.mark.parametrize("back", [False, True])
def test_a_player_can_be_the_police_and_stop_a_runaway(tmp_path, back):
    route, level = straight(4000.0, 1.0), beamng_level.Level("a_road", tmp_path / "levels" / "a_road")
    y, on = {"start": 3900.0, "finish": 100.0} if back else {"start": 100.0, "finish": 3900.0}, -1 if back else 1
    at = (np.array([-2.0 * on, y["start"], 0.0]), np.array([0.0, on, 0.0]))
    way = beamng_track.Way("forward", {k: np.array([[-4.0, v, 0], [4, v, 0]]) for k, v in y.items()}, at, None, seconds=200)
    short = dataclasses.replace(way, key="short", gates=way.gates | {"finish": way.gates["start"] + (0, on * 2500.0, 0)})
    lap = dataclasses.replace(way, key="lap", gates={"line": way.gates["start"]})
    assert beamng_level._runaways(level, route, "A road", [way, short, lap], PICTURES) == 1
    folder, road = tmp_path / "gameplay/missions/a_road", np.array([[0.0, 0.0, 0.0, 7.0], [0.0, 4000.0, 0.0, 7.0]])
    assert runaway.problems(folder, "a_road", [road]) == []
    path = folder / "chase/forward/info.json"
    about = json.loads(path.read_text())
    told = about["missionTypeData"]
    player, other = (np.array(told[f"{who}TransformPos"]) for who in ("player", "suspect"))
    assert about["missionType"] == "chase" and (other - player)[1] * on == pytest.approx(runaway.AHEAD_M + timed_runs.BEHIND_M, abs=1)
    assert player[0] * on < -1 and other[0] * on < -1  # both in the lane on the left, facing the way they'll drive
    z, w = told["playerTransformRot"][2:]
    assert told["suspectTransformRot"] == told["playerTransformRot"] and 1 - 2 * z * z == pytest.approx(-on) and z * w == pytest.approx(0)
    assert told["hideoutPos"][1] == y["finish"] and told["hideoutFailActive"] and told["distanceLimit"] > np.linalg.norm(other - player) + 50
    assert told["timeGold"] < told["timeSilver"] < told["timeBronze"] < 200 and set(about["careerSetup"]["defaultStarKeys"]) < set(runaway.STARS)
    cars = about["setupModules"]["vehicles"]
    assert cars["vehicles"] == runaway.POLICE[False] and told["suspectConfigPath"] == "vehicles/covet/type_L_M.pc" and cars["includePlayerVehicle"] and not cars["prioritizePlayerVehicle"]
    assert mission_words(told) and "3.8 km" in told["startText"]

    level.mirrored = True  # where cars keep right, their wheels are on the left
    beamng_level._runaways(level, route, "A road", [dataclasses.replace(way, key="right", seconds=5000)], PICTURES)
    right = json.loads((folder / "chase/right/info.json").read_text())
    assert right["missionTypeData"]["timeBronze"] == 360  # however long the road
    assert right["missionTypeData"]["suspectModel"] == "midsize" and right["setupModules"]["vehicles"]["vehicles"] == runaway.POLICE[True]
    shutil.rmtree(folder / "chase/right")

    told["suspectTransformRot"] = [0, 0, 0.6, 0.8]
    over = json.loads(turn_over.turned("info.json", json.dumps(about)))["missionTypeData"]
    assert over["suspectTransformPos"] == [-other[0], *other[1:]] and over["suspectTransformRot"] == [0, 0, -0.6, 0.8]

    told |= {"suspectTransformPos": [player[0], player[1] + 5, player[2]], "hideoutPos": [500, 500, 0]}
    path.write_text(json.dumps(about))
    found = "\n".join(runaway.problems(folder, "another", [road]))
    for words in ("another level", "ends away from any road", "starts 5 m from the player"):
        assert words in found
    (path.parent / "preview.jpg").unlink()
    assert runaway.problems(folder, "a_road", [road]) == ["the runaway forward has no preview.jpg"]


def mission_words(told):
    """Each text of a chase is the game's own, or what's told before it starts."""
    return all(told[k] == f"missions.chase.general.{k[:-4]}" for k in told if k.endswith("Text") and k != "startText")


def test_a_long_road_has_more_places_to_start_before_the_roads_that_join_it(tmp_path):
    m = np.arange(12_001.0)
    route = beamng_level.Route({"s": m, "xy": np.column_stack([m, 0 * m]), "z": 0 * m, "bridge": m < 0, "tunnel": m < 0},
                               {"half_left": 0 * m + 3, "half_right": 0 * m + 3}, LocalFrame(0, 0, 0))
    guide = tmp_path / mesh_stage.STAGE / "road_guide.json"
    guide.parent.mkdir()
    guide.write_text(json.dumps({"roads": [[0, "Long Road", "C1"], [9000, "Other End Road", ""]], "limits": []}), encoding="utf-8")
    long = types.SimpleNamespace(route=route, title="Long Road", key="", pits=False, work=types.SimpleNamespace(root=tmp_path))
    joins = [("Mill Lane", "residential", 3000, 0), ("Main Road", "secondary", 4000, 0), ("Main Road", "secondary", 6000, 0),
             ("Creek Road", "tertiary", 6500, 0), ("Other End Road", "primary", 9000, 0), ("Hill Road", "tertiary", 9100, 30), ("", "primary", 9200, 0)]
    mapped = beamng_level.Mapped([{"id": k, "tags": {"name": name, "highway": kind}} for k, (name, kind, *_) in enumerate(joins)],
                                 [a_way([(x, y + 50), (x, y)], (100 + k, k)) for k, (*_, x, y) in enumerate(joins)], set(range(len(joins))))
    more = beamng_level._starts_on_the_way(long, mapped)
    assert [(n, words, at[0]) for n, words, at, _ in more] == [("spawns_at_1", "Long Road: at Main Road", 3960), ("spawns_at_2", "Long Road: at Creek Road", 6460)]
    assert all(at[1] > 1 and d[0] == 1 for *_, at, d in more)  # in its lane, facing the way the road goes
    long.pits = True
    assert not beamng_level._starts_on_the_way(long, mapped)


def test_a_road_with_no_top_to_speak_of_has_a_place_to_start_halfway():
    m = np.arange(2001.0)

    def between(z, closed=False, along=False, others=(0, 2000)):
        route = beamng_level.Route({"s": m, "xy": np.column_stack([m, 0 * m]), "z": z, "bridge": m < 0, "tunnel": m < 0},
                                   {"half_left": 0 * m + 3, "half_right": 0 * m + 3}, LocalFrame(0, 0, 0))
        return [(n, words, at[0]) for n, words, at, _ in beamng_level._start_between(route, "A road", closed, [np.array([x, 0.0]) for x in others], along)]

    def hill(at, high):
        return np.maximum(high - np.abs(m - at) / 50, 0)

    top, halfway = [("spawns_top", "A road: the highest point", 600)], [("spawns_halfway", "A road: halfway along", 1000)]
    assert between(hill(600, 6)) == top == between(hill(600, 6), along=True)
    assert between(hill(600, 4)) == between(hill(200, 30)) == between(m / 20) == halfway  # flat, or its top is by an end
    assert between(hill(600, 4), along=True) == []
    assert between(hill(1900, 30), True, others=[0]) == [("spawns_halfway", "A road: halfway round", 1000)]  # a lap's end is its start
    assert between(hill(1600, 30), True, others=[0])[0][0] == "spawns_top"


def test_the_fullest_rectangle_is_found_among_all_there_are():
    rng = np.random.default_rng(1)
    for _ in range(40):
        rows, cols = rng.integers(1, 8, 2)
        mask, value = rng.random((rows, cols)) < 0.75, rng.integers(0, 4, (rows, cols))
        every = [int(value[a:b, c:d].sum()) for a in range(rows) for b in range(a + 1, rows + 1)
                 for c in range(cols) for d in range(c + 1, cols + 1) if mask[a:b, c:d].all()]
        most, a, b, c, d = water._fullest(mask, value)
        assert most == max(every, default=0)
        assert not most or mask[a:b, c:d].all() and value[a:b, c:d].sum() == most


def test_a_narrow_road_s_cars_start_clear_of_its_edges():
    """The ordinary track's grid has cars 2.3 m from the middle, which is over the edge line where half the road is 3.2 m."""
    route = straight(300.0)
    half = float(route.sec["half_left"][0])
    for x in (-half, -half + 0.5, half - 0.5):
        at = route.on_road(np.array([x, 100.0, 0.0]))
        assert abs(at[0]) == pytest.approx(half - beamng_level.CAR_M) and at[0] * x > 0 and list(at[1:]) == [100.0, 0.0]
    assert list(route.on_road(np.array([-1.5, 100.0, 0.0]))) == [-1.5, 100.0, 0.0]
    way = beamng_track.Way("forward", {}, (np.array([0.6 - half, 100.0, 0.0]), np.array([0.0, 1.0, 0.0])), None)
    _, _, at, _ = beamng_level._spawns(route, "A road", [way], False)[0]
    assert at[:2] == pytest.approx([-0.45 * half, 100.0])  # the middle of its lane
    assert beamng_level._spawns(route, "A road", [dataclasses.replace(way, pits=way.start)], True)[0][2] is way.start[0]  # a grid is one


def test_white_paint_isn_t_a_glare():
    out = np.asarray(beamng_level._in_the_sun(Image.fromarray(np.uint8([[[255, 240, 90, 255], [20, 190, 200, 0]]]), "RGBA")))
    assert out[0, 0].tolist() == [226, 218, 90, 255] and out[0, 1].tolist() == [20, 190, 196, 0]


# -- rally stages --------------------------------------------------------------------------------------------------------

def driven(pieces, z=lambda s: 0 * s, **where):
    """A road of `pieces`, each a length and a radius (0 for a straight, over 0 to the left), as a stage sees it."""
    turn = np.concatenate([np.full(int(length), 1 / radius if radius else 0.0) for length, radius in pieces])
    heading = np.concatenate([[0], np.cumsum(turn)])
    at = np.concatenate([[[0, 0]], np.cumsum(np.column_stack([np.cos(heading), np.sin(heading)]), axis=0)])[:-1]
    s = np.arange(len(at), dtype=float)
    kinds = {k: (s >= where.get(k, (0, 0))[0]) & (s < where.get(k, (0, 0))[1]) for k in ("unsealed", "bridge", "tunnel")}
    return rally.road(s, np.column_stack([at, z(s)]), *kinds.values(), 0.0, s[-1])


def test_a_co_driver_calls_each_bend_by_its_size():
    around = {"2 left": (40, 25), "5 right": (120, -110), "4 left": (110, 70), "6 right": (100, -200), "1 left": (18, 12)}
    way = driven([p for piece in around.values() for p in ((150, 0), piece)] + [(150, 0)])
    found = rally.bends(way)
    assert [f"{rally.called(b.across)} {'left' if b.turn > 0 else 'right'}" for b in found] == list(around)
    starts = np.cumsum([150 + length for length, _ in around.values()])
    assert [b.b for b in found] == pytest.approx(starts, abs=8)  # each ends where its arc does


def test_a_co_driver_says_what_the_game_can_t_measure():
    way = driven([(300, 0), (48, 15), (200, 0), (80, -130), (45, -28), (200, 0), (20, 12), (400, 0)], unsealed=(700, 2000),
                 z=lambda s: 12 * np.exp(-((s - 1050) / 40) ** 2))
    said = rally.notes(way, way.s[-1] - 40)
    corners = [n.items["4"] for n in said if "4" in n.items]
    assert corners[0]["descriptor"] == "hairpin" and said[0].slow and said[0].items["1"]["type"] == "caution"
    assert corners[1]["shape"] == "tightens" and corners[2]["descriptor"] == "square"
    others = [n.items["2"]["type"] for n in said if "2" in n.items]
    assert others.index("ontoGravel") < others.index("bigCrest") < others.index("finish") == len(others) - 1
    assert all(p.b < n.a for p, n in zip(said, said[1:]))


def test_a_bend_the_same_way_as_the_last_is_part_of_it():
    assert len(rally.bends(driven([(200, 0), (50, 60), (6, 0), (50, 60), (200, 0)]))) == 1
    assert len(rally.bends(driven([(200, 0), (50, 60), (60, 0), (50, 60), (200, 0)]))) == 2
    # Macquarie Pass at 4,004 m: a tight bend that eases, and never straightens, before a gentle one. As one, it was a 4.
    eased = rally.bends(driven([(200, 0), (32, 25), (25, 140), (45, 95), (200, 0)]))
    assert [rally.called(b.across) for b in eased] == [2, 5] and rally.called(rally.circle(*driven([(1, 0), (32, 25), (25, 140), (45, 95)]).at[[0, 51, -1]])) == 4
    assert len(rally.bends(driven([(200, 0), (40, 60), (25, 90), (40, 60), (200, 0)]))) == 1
    # The same at 2,808 m, where the two turn a car right round: then it's one hairpin, whatever it does on the way.
    (round_it,) = rally.bends(driven([(200, 0), (30, 50), (15, 110), (42, 25), (200, 0)]))
    assert round_it.turn > rally.HAIRPIN_DEG and rally._describe(None, round_it) == {"descriptor": "openHairpin"}


def test_a_road_has_a_rally_stage_each_way_and_its_files_agree(tmp_path):
    s = np.arange(0, 3001.0)
    xy = np.column_stack([s, 60 * np.sin(s / 90)])
    c = {"s": s, "xy": xy, "z": 5 + s / 100, "bridge": s < 0, "tunnel": s < 0}
    sec = {k: np.full(len(s), 3.5) for k in ("half_left", "half_right")} | {"unsealed": s < 0}
    route = beamng_level.Route(c, sec, LocalFrame(0, 0, 0))
    ends = {"start": np.array([[30, 0, 5], [30, 8, 5.0]]), "finish": np.array([[2970, 0, 5], [2970, 8, 5.0]])}
    ways = [beamng_track.Way("forward", ends, (np.array([30, 0, 5.0]), np.array([1, 0.6])), None, seconds=120),
            beamng_track.Way("reverse", {"start": ends["finish"], "finish": ends["start"]}, (np.array([2970, 0, 5.0]), np.array([-1, -0.6])), None, seconds=120)]
    level = beamng_level.Level("a_road", tmp_path / "levels" / "a_road")
    assert beamng_level._rally_stages(level, route, "A road", ways, PICTURES) == 2
    folder = tmp_path / "gameplay" / "missions" / "a_road"
    assert not rally.problems(folder, "a_road")
    race = json.loads((folder / "rallyStage/reverse/race.race.json").read_text())
    finish, stop = (np.array(p["pos"]) for p in (race["pathnodes"][-1], race["startPositions"][-1]))
    assert finish[0] < 400 and stop[0] > 0 and race["startPositions"][-1]["name"] == rally.STOP  # the finish comes earlier, for room to stop
    assert [p["name"] for p in race["startPositions"]] == [rally.START, rally.STOP]
    about, spline = (json.loads((folder / "rallyStage/forward" / f).read_text()) for f in ("info.json", rally.LINE_FILE))
    run = about["missionTypeData"]
    assert about["missionType"] == "rallyStage" and about["date"] > 1.7e9
    assert run["baselineTime"] < run["goldTime"] < run["silverTime"] < run["bronzeTime"]
    assert len(spline["nodes"]) == len(spline["widths"]) == len(spline["nmls"]) and spline["nodes"][0][0] < 10  # from before the start
    notes = folder / "rallyStage/forward" / rally.NOTES_FILE
    book = json.loads(notes.read_text())
    assert [n["triggerType"] for n in book["pacenotes"][:3]] == [rally.AT_ONCE, rally.IN_TIME, rally.IN_TIME]
    end, stop = (np.array(p["pos"]) for p in (book["pacenotes"][-1]["pacenoteWaypoints"][-1], json.loads(
        (folder / "rallyStage/forward/race.race.json").read_text())["startPositions"][-1]))
    assert 3 < stop[0] - end[0] < 6  # the last note ends before the stop control: the game sees no road past it
    book["pacenotes"].reverse()
    notes.write_text(json.dumps(book))
    (folder / "rallyStage/reverse/info.json").unlink()
    assert len(rally.problems(folder, "a_road")) == 2
    short = beamng_level.Route({k: v[:1200] for k, v in c.items()}, {k: v[:1200] for k, v in sec.items()}, LocalFrame(0, 0, 0))
    assert beamng_level._rally_stages(level, short, "A road", ways, PICTURES) == 0


# -- water ----------------------------------------------------------------------------------------------------------------

GRID = ground.Grid(0.0, 0.0, 1.0, 120)


def pond(land, top=0.0):
    """The water of a hollow: its surface where the land in the grid's middle is under it."""
    names, _ = ndimage.label(land < top)
    return np.where(names == names[60, 60], top, np.nan)


def spilt(line, land, top):
    """The share of a ribbon's edges with the ground lower than the water."""
    return (GRID.height(land, water.outline(line).reshape(-1, 2)) < top - water.BESIDE_OVER_M).mean()


def test_a_pond_is_one_box_with_its_edge_under_the_ground():
    x, y = GRID.points()
    land = (np.hypot((x - 60) / 2, y - 60) - 15.0) / 5  # a hollow twice as long as it's wide
    (box,), lines, held = water.ponds(GRID, pond(land), land.astype(np.float32))
    assert not lines and held == 1
    assert (box.x, box.y, box.top) == pytest.approx((60, 60, 0), abs=1)
    assert sorted((box.wide, box.long)) == pytest.approx([30, 60], abs=4)
    assert box.deep > 3  # past its bed


def test_a_pond_behind_a_dam_has_a_box_turned_along_its_wall():
    x, y = GRID.points()
    along, off = (x + y - 120) / np.sqrt(2), (y - x) / np.sqrt(2)
    land = (np.hypot(along, off) - 25.0) / 5
    land = np.where(along > 12, np.where(along < 16, 1.0, -6.0), land).astype(np.float32)  # its wall, and the valley past it
    (box,), lines, held = water.ponds(GRID, pond(land), land)
    assert not lines and held == 1 and box.turn == 45
    assert (box.x + box.y - 120) / np.sqrt(2) + box.wide / 2 < 16  # not past the wall


def test_a_pond_with_a_bank_all_round_has_its_own_outline():
    x, y = GRID.points()
    out = np.hypot((x - 60) / 1.5, y - 60)
    land = np.where(out < 25, (out - 25) / 5, np.where(out < 28, 1.0, -6.0)).astype(np.float32)  # lower land on every side
    boxes, (line,), held = water.ponds(GRID, pond(land), land)
    assert not boxes and held > water.SWEPT[0]
    assert (line[:, 2] == 0).all() and not water._folds(line) and spilt(line, land, 0) < 0.05


def test_no_ribbon_goes_over_a_road_that_s_lower_than_the_water():
    """A road in a cutting 160 m behind the Swan's shore in Perth was under two metres of it: so little ground doesn't count beside
    a lake of kilometres."""
    grid = ground.Grid(0.0, 0.0, 10.0, 300)
    x, y = grid.points()
    shore = 1500 + 300 * np.sin(x / 130)  # with bays that a ribbon cuts across
    lake = (y < shore) & (y > 300) & (x > 200) & (x < 2800)
    land = np.where(lake, -3.0, np.where((x < 240) | (x > 2760), -1.0, 1.0)).astype(np.float32)  # lower at both ends, so that no box will do
    cutting = (np.abs(x - 1430) < 12) & (y > 1290) & (y < 1500)
    land[cutting] = -2.0

    def over(roads):
        _, lines, held = water.ponds(grid, np.where(lake, 0.0, np.nan), land, roads)
        return held, sum((water._covered(grid, line[:, [0, 1, 3]]) & cutting).sum() for line in lines)
    assert over(None)[1] > 0
    held, flooded = over(lambda xy: (np.abs(xy[:, 0] - 1430) < 12) & (xy[:, 1] > 1290))
    assert held > 0.8 and not flooded
    # Nor does one leave the ground that was looked at, as this one did by 160 m: nobody knows what's under it there.
    x, y = (grid := ground.Grid(-20.0, -20.0, 10.0, 156)).points()
    lake = shapely.contains_xy(shapely.Polygon([(13, 0), (22, 587), (181, 652), (248, 870), (393, 998), (587, 864), (1499, 514), (1499, 0)]), x, y)
    low = (np.hypot(x - 1000, y - 780) < 40) | (np.hypot(x - 80, y - 680) < 40)  # so that one box won't do
    boxes, lines, held = water.ponds(grid, np.where(lake, 0.0, np.nan), np.where(lake, -3.0, np.where(low, -2.0, 2.0)).astype(np.float32))
    assert held > 0.98 and 1 < len(boxes) <= water.LAKE_EACH and all(grid.inside(water.outline(line)).all() for line in lines)


def test_a_lake_s_boxes_go_on_under_its_shore():
    """Great Lake's stopped up to 200 m short of it, and the bed lay dry behind a straight edge of water."""
    grid = ground.Grid(0.0, 0.0, 10.0, 300)
    x, y = grid.points()
    lake = (x > 1000 + 400 * np.sin(y / 200)) & (x < 2800) & (y > 200) & (y < 2700)  # a shore with headlands
    valley = (x < 400) & (y > 1400)
    land = np.where(lake, -3.0, np.where(valley, -2.0, 1.0)).astype(np.float32)
    boxes, lines, held = water.ponds(grid, np.where(lake, 0.0, np.nan), land)
    assert held > 0.998 and not lines and len(boxes) <= 12
    over = np.zeros((2, *lake.shape), int)
    for b in boxes:
        u, v = (water._turned(np.stack([x, y], axis=-1).reshape(-1, 2) - (b.x, b.y), b.turn)).T.reshape(2, *lake.shape)
        over += [(np.abs(u) <= b.wide / 2 - k) & (np.abs(v) <= b.long / 2 - k) for k in (0, 5)]
    assert (over[0][lake] > 0).mean() > 0.998 and not over[0][valley].any() and over[1][lake].max() == 1  # none twice
    assert (over[0][~lake & ~valley] > 0).any()


def test_a_river_goes_down_and_round_its_island():
    around = shapely.LineString([(0, 0), (150, 0)]).buffer(6).union(shapely.Point(75, 0).buffer(35)).difference(shapely.Point(75, 0).buffer(25))
    flat = np.array([np.array(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(around).geoms])
    river = np.concatenate([flat, 10 - flat[..., :1] / 50], axis=2)
    lines = water.ribbons(river)
    assert len(lines) == 4  # to the island, past it on both sides, and on
    assert all((np.diff(p[:, 2]) < 0.05).all() for p in lines)
    assert min(p[0, 0] for p in lines) < 3 and max(p[-1, 0] for p in lines) > 147
    assert max(p[:, 1].max() for p in lines) > 25 and min(p[:, 1].min() for p in lines) < -25


def test_a_long_river_s_pieces_meet():
    line = np.column_stack([np.arange(0, 1000, 10.0), np.zeros(100), np.linspace(20, 0, 100), np.full(100, 5.0)])
    pieces = water.river("creek", line, water.RIVER)
    assert len(pieces) == 3 and all(2 <= len(p["nodes"]) <= water.MOST_NODES for p in pieces)
    assert all(a["nodes"][-1] == b["nodes"][0] for a, b in zip(pieces, pieces[1:]))
    assert all(p["flowMagnitudePhysics"] > 0 and p["nodes"][0][2] > p["nodes"][-1][2] for p in pieces)  # it pushes a car downstream
    assert "flowMagnitudePhysics" not in water.river("lake", line, water.POND)[0]
    assert not water.problems(pieces)
    assert water.problems([pieces[0] | {"nodes": pieces[0]["nodes"][:1]}]) and water.problems([pieces[0] | {"foamTex": "/levels/x/foam.dds"}])


def test_a_lake_is_whole_past_where_the_track_s_water_ends():
    x, y = GRID.points()
    data = np.where(np.hypot(x - 60, y - 60) < 40, 5.0, 9.0).astype(np.float32)  # the height data has the lake's surface
    data[:, 114:] = 5.0  # and a paddock as high, somewhere else
    seen = np.where((data == 5) & (x < 70), 5.1, np.nan)
    lake = np.isfinite(ground.whole_lakes(GRID, data, seen, np.isfinite(seen)))
    assert lake[60, 95] and not lake[60, 105] and not lake[60, 116]
    assert np.isnan(ground.whole_lakes(GRID, data, seen, np.zeros_like(lake))[60, 95])  # a river isn't level


def test_a_fords_water_is_dark_enough_for_the_shade(tmp_path):
    """The game gives what's see-through no shadow: in a wood a ford was as white as snow."""
    level = beamng_level.Level("wood", tmp_path / "levels" / "wood")
    (water_s,) = gates.water_materials().values()
    beamng_level._mesh_material(level, Scene(None, [], {water_s.name: water_s}), water_s)
    drawn = opened((level.root / "art/textures/ford_water.color.dds").read_bytes()).convert("RGB")
    sent = [((np.asarray(im.convert("RGB"), float) / 255) ** 2.2).mean() for im in (drawn, textures.ford_water())]
    assert 0.2 < sent[0] / sent[1] < 0.3


def test_flat_land_as_low_as_the_water_isnt_its_bed_where_the_track_has_its_own_ground():
    """At Inskip Point a wood no higher than the sea beside it was drawn as the sea's bed."""
    x, y = GRID.points()
    data, seen = np.full_like(x, 5.0, dtype=np.float32), np.where(x < 40, 5.1, np.nan)
    before = np.isfinite(ground.whole_lakes(GRID, data, seen, np.isfinite(seen)))
    now = np.isfinite(ground.whole_lakes(GRID, data, seen, np.isfinite(seen), own=x < 90))
    assert before[60, 75] and now[60, 45] and not now[60, 75]  # an arm of a lake that the track's water misses is a few metres wide


def test_the_far_ground_s_lakes_are_water_too():
    """Lake Burbury was water as far as the ordinary track's goes, and from there to its far shore a paddock."""
    grid = ground.Grid(0.0, 0.0, 10.0, 160)
    x, y = grid.points()
    off = np.hypot(x - 700, y - 700)
    data = np.where(off < 500, 8.0, 8.0 + (off - 500) / 50).astype(np.float32)  # a lake at 8 m in the far heights
    own = x < 500
    seen = np.where((off < 500) & own, 5.0, np.nan)  # and at 5 m in the track's
    data[20:30, 130:150] = np.where(np.arange(20) < 18, 30.0, 31.0)  # one up a hill, by itself, on a shore that's as low
    data[130:150, 20:24], data[3, 100:] = np.linspace(20, 40, 20)[:, None], 12.0  # a river that falls, and a creek
    far = (off < 505) | (data >= 30) & (y < 310) | np.isin(np.arange(160), range(20, 24)) & (y >= 1300) & (y < 1500) | (y == 30) & (x >= 1000)
    kept = lambda on: True  # noqa: E731 (a road on the near part's bank, so it stays as low as it is)
    water_, land, lakes = ground.far_lakes(grid, data, seen, np.isfinite(seen), far, own, road_on=kept)
    assert set(np.unique(lakes)) == {0, 1, 2}
    big, small = (lakes == lakes[at] for at in ((70, 100), (25, 135)))
    assert (water_[big] == 5).all() and big.sum() == pytest.approx(((off < 505) & ~own).sum(), abs=20)  # all of it, as high as the near part
    assert (water_[small] == 30).all() and np.isnan(water_[140, 21]) and np.isnan(water_[3, 120]) and np.array_equal(water_[own], seen[own], equal_nan=True)
    beside = ndimage.binary_dilation(small, iterations=4) & ~small
    assert (land[beside] >= 30 + ground.SHORE_UP_M - 1e-3).all() and data[beside].min() < 20 and np.array_equal(land[own], data[own])
    # A causeway stays land, as high as the shore, and parts the lake in two as high as each other.
    road = np.abs(y - 700) < 15
    water_, land, lakes = ground.far_lakes(grid, data - 6, seen, np.isfinite(seen), far, own, dry=road)
    assert np.isnan(water_[road & ~own]).all() and (land[road & ~own & (off < 500)] >= 5 + ground.SHORE_UP_M - 1e-3).all()
    assert (water_[(off < 495) & ~own & ~road] == 5).all() and len({lakes[60, 100], lakes[80, 100]} - {0}) == 2
    # At another level altogether it's another lake, and the sea's own water has what's as high as that.
    assert ground.far_lakes(grid, data, seen - 20, np.isfinite(seen), far, own)[0][70, 100] == pytest.approx(8)
    water_, _, lakes = ground.far_lakes(grid, data, seen, np.isfinite(seen), far, own, sea=7.5)
    assert lakes.max() == 1 and np.isfinite(water_[there := (off < 495) & ~own]).all() and (water_[there] == 7.5).all()


def test_the_sea_s_bed_does_not_stand_out_of_it():
    """Round Leschenault Drive (WA) the bed that was filled in where the survey saw water made sandbanks 600 m out."""
    grid = ground.Grid(0.0, 0.0, 10.0, 160)
    x, y = grid.points()
    far, own = x > 400, np.zeros(x.shape, bool)
    data = np.where(far, np.where(np.hypot(x - 900, y - 800) < 150, 0.9, -1.0), 5.0).astype(np.float32)
    data[:, 100:] = np.where(y[:, 100:] > 1400, 9.0, data[:, 100:])  # a river's mouth, and the river up a hill
    water_, _, lakes = ground.far_lakes(grid, data, np.full_like(data, np.nan), own, far, own, sea=0.0)
    assert (water_[far & (y < 1390)] == 0).all() and np.isnan(water_[~far]).all() and lakes.max() == 0
    assert np.isnan(water_[(x > 1000) & (y > 1400)]).all()  # which stays as high as it is


def test_a_reservoir_s_bay_is_filled_up_to_the_lake():
    """Great Lake was 8 m down when the land near the road was surveyed: its bays were ponds in pits, with a dry bed round them."""
    grid = ground.Grid(0.0, 0.0, 10.0, 200)
    x, y = grid.points()
    own = x < 800
    off = np.hypot(x - 800, y - 1000)  # from the middle of the bay, whose bed climbs from its water to the land round it
    bed = np.where(off < 150, -15.0, np.minimum(-15 + (off - 150) / 20, 5))
    data = np.where(own, bed, np.where(np.abs(y - 1000) < 700, -7.0, 5.0)).astype(np.float32)
    seen, far = np.where(own & (off < 150), -15.0, np.nan), ~own & (np.abs(y - 1000) < 700)
    asked = []
    water_, land, lakes = ground.far_lakes(grid, data, seen, np.isfinite(seen), far, own, road_on=lambda on: asked.append(on) or False)
    bay = own & (off < 309)
    assert np.array_equal(np.isfinite(water_), bay | far) and (water_[bay | far] == -7).all() and (lakes[bay | far] == 1).all()
    assert np.array_equal(land[own], data[own]) and np.array_equal(asked[0], bay)
    # Not over a road, nor up a valley that goes on: then the lake's as low as its bay.
    data[99, :80] = -12.0
    for land_, road_on in ((data, None), (np.where(own, bed, data).astype(np.float32), lambda on: True)):
        water_ = ground.far_lakes(grid, land_, seen, np.isfinite(seen), far, own, road_on=road_on)[0]
        assert np.array_equal(water_[own], seen[own], equal_nan=True) and water_[100, 120] == -15


def test_a_slow_river_goes_on_past_the_track_s_as_a_lake_does():
    """Round Kangaroo Point in Brisbane, and at Burswood in Perth, the river was grass: its heights there differ by 3 to 4 m."""
    grid = ground.Grid(0.0, 0.0, 10.0, 160)
    x, y = grid.points()
    river = np.abs(y - 800) < 60
    data = np.where(river, 3.0 - x / 400, 8.0).astype(np.float32)  # falls 3 m from x = 400 on
    data[river & (np.abs(x - 1000) < 15)] = 9.0  # and a bridge that's in the heights
    own = x < 400
    seen = np.where(river & own, 3.0 - x / 400, np.nan)  # the track's own part falls too, to 2 m
    water_, _, lakes = ground.far_lakes(grid, data, seen, np.zeros(own.shape, bool), river, own)
    there = river & ~own
    assert lakes.max() == 1 and np.isfinite(water_[there & (np.abs(y - 800) < 30)]).all()  # under the bridge too
    assert np.nanmax(water_[there]) == np.nanmin(water_[there]) == pytest.approx(2, abs=0.1)
    steep = np.where(river, 9.0 - x / 160, 12.0).astype(np.float32)  # one that falls 7 m isn't level
    assert ground.far_lakes(grid, steep, np.full_like(seen, np.nan), np.zeros(own.shape, bool), river, own)[2].max() == 0


def test_a_lake_leaves_the_roads_on_the_ground_dry():
    across, bridge = (side_bridges.Way(np.array([[0.0, y], [100.0, y]]), (1, 2), 6.0, up) for y, up in ((0.0, False), (50.0, True)))
    dry = beamng_level.Mapped([], [across, bridge], set()).on_land(5.0)
    assert shapely.contains_xy(dry, [50, 50, 50], [7.9, 8.1, 50.0]).tolist() == [True, False, False]
    assert beamng_level.Mapped([{"tags": {"ford": "yes"}}, {"tags": {}}], [across, bridge], set()).on_land(5.0).is_empty


def test_a_lake_wider_than_the_game_makes_a_ribbon_is_several():
    line = np.column_stack([np.linspace(0, 6000, 30), 40 * np.sin(np.arange(30) / 5), np.zeros(30), 200 + 2300 * np.sin(np.linspace(0, np.pi, 30))])
    pieces = water.river("lake", line, water.LAKE)
    assert len(pieces) == 3 and not water.problems(pieces) and max(p["segmentLength"] for p in pieces) == pytest.approx(42, abs=1)
    assert len({p["name"] for p in pieces}) == 3
    rings = [shapely.Polygon(np.vstack([(e := water.outline(np.array(p["nodes"])[:, :4]))[0], e[1][::-1]])) for p in pieces]
    whole = shapely.Polygon(np.vstack([(e := water.outline(line))[0], e[1][::-1]]))
    assert shapely.union_all(rings).symmetric_difference(whole).area < 0.03 * whole.area  # out to both shores, without a gap
    assert sum(r.area for r in rings) < 1.03 * whole.area
    assert water.problems([pieces[0] | {"nodes": [[0, 0, 0, 1200, 5, 0, 0, 1]] * 2}])


def sheet(name, x0, x1, z, material="m"):  # AC's axes: east, up, south
    pos = np.array([[x0, z, 0], [x1, z, 0], [x1, z, -300], [x0, z, -300]], np.float32)
    return Mesh(name, material, pos, np.tile([0, 1, 0], (4, 1)).astype(np.float32), pos[:, [0, 2]], np.array([[0, 1, 2], [0, 2, 3]]))


def test_the_track_s_own_ground_rises_with_a_side_road_out_of_the_water(tmp_path):
    """On a coarse terrain it lies over that beside the route: a street under Brisbane's expressway had its bed dry and the river's
    bank over it, which was not."""
    grid, x, y = ground.Grid(0.0, 0.0, 2.0, 256), *(v.ravel() for v in np.meshgrid(np.arange(0.0, 301, 5), np.arange(0.0, 301, 5)))
    at = np.arange(len(x)).reshape(61, 61)
    a, b, c, d = (at[i:i + 60, j:j + 60].ravel() for i, j in ((0, 0), (0, 1), (1, 1), (1, 0)))
    pos = np.column_stack([x, np.zeros(len(x)), -y]).astype(np.float32)
    bank = Mesh("1GRASS_T0", "terrain", pos, np.tile([0, 1, 0], (len(pos), 1)).astype(np.float32), pos[:, [0, 2]],
                np.concatenate([np.column_stack([a, b, c]), np.column_stack([a, c, d])]))
    scene = Scene(LocalFrame(0, 0, 0), [sheet("WATER_0", 0, 198, 0.5), sheet("1ROAD_0", 200, 210, 0.02), bank])
    land = beamng_level._terrain(beamng_level.Level("x", tmp_path), grid, None, None, scene, Scene(scene.frame, []),
                                 on_land=lambda m: shapely.box(0, 150 - 3 - m, 300, 150 + 3 + m))
    up = bank.positions[:, 1].reshape(61, 61)
    assert up[30, 30:39] == pytest.approx(0.8, abs=0.01) and not up[:28].any() and not up[33:].any()
    assert not up[:, 40:].any() and land.top[75, 80] == pytest.approx(0.8, abs=0.01)  # the road and what's beside it stay
    assert np.isnan(land.water[75, 80]) and land.water[60, 80] == pytest.approx(0.5) and land.top[60, 80] < 0.1


@pytest.mark.parametrize("road, past, stands", [(3.0, -1.0, 0.4), (3.0, 0.5, 0.65), (0.5, -1.0, None)])
def test_the_sea_has_no_end_unless_the_road_is_under_it(road, past, stands, tmp_path):
    """`past`: how high the far country has it. The game's own has to lie over that, or it ends where the track's does."""
    grid = ground.Grid(0.0, 0.0, 1.0, 301)
    scene = Scene(LocalFrame(0, 0, 0), [sheet("WATER_0", 0, 150, 0.4), sheet("1GRASS_T0", 150, 300, 5.0), sheet("1ROAD_0", 200, 210, road)])
    far = Scene(LocalFrame(0, 0, 0), [sheet("FARGROUND_0", 0, 100, past, far_ground.WATER)])
    own, laid, ponds = (ground.rasterise(grid, beamng_level._corners([m]))[0] for m in (scene.meshes[1], scene.meshes[2], scene.meshes[0]))
    sea, mine = beamng_level._sea(scene, far, beamng_level._corners([scene.meshes[2]]), own, ponds)
    assert sea == (stands and pytest.approx(stands)) and mine == ({"WATER_0"} if stands else set())
    z = np.where(np.isfinite(own), 5.0, -1.0).astype(np.float32)
    made, meshes = beamng_level._waters(scene, beamng_level.Land(grid, {}, z, [], None, z, {}, None, None, ponds, sea, mine))
    assert meshes == {"WATER_0"} and not water.problems(made)
    assert [o["class"] for o in made] == ["WaterPlane" if stands else "WaterBlock"]
    drawn = beamng_level._drawn_water(beamng_level.Level("x", tmp_path), [beamng_level._part(sheet("WATER_1", 10, 20, 9.0), "m")])
    assert len(drawn) == 1 and not {o["name"] for o in drawn} & {o["name"] for o in made}  # `water_0_0`, both of them
    if stands:  # a river's mouth that's as high as the sea is under the same plane, and not in a water of its own as well
        lakes = (np.isfinite(ponds) & (np.arange(301) < 40)).astype(np.int32)
        surface = np.where(lakes > 0, sea, ponds)
        assert beamng_level._waters(scene, beamng_level.Land(grid, {}, z, [], None, z, {}, None, None, surface, sea, mine, lakes))[0] == made


def test_a_large_lake_leaves_a_narrow_cutting_beside_it_dry():
    """It's looked at in squares of several posts, and the lowest dry post in each counts."""
    grid = ground.Grid(0.0, 0.0, 1.0, 1601)
    x, y = grid.points()
    lake = (x > 400 + 100 * np.sin(y / 60)) & (x < 1580) & (y > 20) & (y < 1580)
    z = np.where(lake, -4.0, 2.0).astype(np.float32)
    cutting = (x == 201) & (y > 300) & (y < 1300)  # as wide as the ground can have it
    z[cutting] = -3.0
    z[y > 1590] = -3.0
    land = beamng_level.Land(grid, {}, z, [], None, z, {}, None, None, np.where(lake, 0.0, np.nan), None, frozenset(), lake.astype(np.int32))
    boxes, _ = beamng_level._waters(Scene(LocalFrame(0, 0, 0), []), land)
    assert boxes and {b["class"] for b in boxes} == {"WaterBlock"} and all(5 < b["scale"][2] < 6 for b in boxes)
    assert all(b["rotationMatrix"][0] == 1 and b["position"][0] - b["scale"][0] / 2 > 201 for b in boxes)


# -- grip, and what shines back ---------------------------------------------------------

def test_a_damp_stretch_of_road_has_less_grip(tmp_path):
    level = beamng_level.Level("x", tmp_path)
    road = damp.material("road_damp")
    scene = Scene(None, [], {"road_damp": road})
    names = {step: beamng_level._mesh_material(level, scene, road, f"1{step}_000") for step, _ in damp.STEPS["ROAD"]}
    made = level.materials["art/shapes/world"]
    assert [made[n]["groundType"] for n in names.values()] == ["ASPHALT_OLD", "ASPHALT_WET", "ASPHALT_WET"]
    assert set(beamng_level.DAMP_MODELS) == set(damp.KEYS)
    assert made[beamng_level._mesh_material(level, scene, road, "1ROAD_000")]["groundType"] == "ASPHALT"


def test_signs_shine_back_and_walls_don_t(tmp_path):
    level = beamng_level.Level("x", tmp_path)
    mats = {n: Material(n, "asphalt") for n in ("sign_retro", "furniture_reflector", "sign")}
    names = [beamng_level._mesh_material(level, Scene(None, [], mats), m) for m in mats.values()]
    assert ["retroreflectivity" in level.materials["art/shapes/world"][n]["Stages"][0] for n in names] == [True, True, False]


def test_wear_on_a_road_is_only_as_shiny_as_it_can_be_seen(tmp_path):
    level, clear = beamng_level.Level("x", tmp_path), Scene(None, [], {n: Material(n, "road_wear", kind="alpha_blend") for n in ("road_wear", "water")})
    names = [beamng_level._mesh_material(level, clear, m) for m in clear.materials.values()]
    assert [level.materials["art/shapes/world"][n]["translucentBlendOp"] for n in names] == ["LerpAlpha", "PreMulAlpha"]


# -- pictures ---------------------------------------------------------------------------

def opened(data):
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


@pytest.mark.parametrize("kind, mode, dxgi, block, most", [("color", "RGB", 99, 16, 3.0), ("normal", "RGB", 83, 16, 2.0), ("data", "L", 80, 8, 3.0)])
def test_a_picture_is_coded_as_the_game_would(kind, mode, dxgi, block, most):
    im = textures.LIBRARY["asphalt"]().resize((256, 64)).convert(mode)
    data = dds.dds([im], kind)
    head = struct.unpack("<4s7I", data[:32])
    assert head[0] == b"DDS " and head[3:5] == (64, 256) and head[7] == 9  # 256 px down to 1
    assert data[84:88] == b"DX10" and struct.unpack("<5I", data[128:148]) == (dxgi, 3, 0, 1, 0)
    blocks = sum(-(-max(1, 256 >> k) // 4) * -(-max(1, 64 >> k) // 4) for k in range(9))
    assert len(data) == 148 + blocks * block
    got, want = np.asarray(opened(data).convert(mode), float), np.asarray(im, float)
    if kind == "normal":  # x and y alone: the game works out z
        got, want = got[..., :2], want[..., :2]
    assert np.sqrt(((got - want) ** 2).mean()) < most


def test_colours_come_back_as_they_were():
    """Paint beside asphalt, a slow fade and plain colours: what a block of BC7 holds without a visible loss."""
    a = np.zeros((64, 64, 3), np.uint8)
    a[:32] = (90, 88, 85)
    a[:32, 30:41] = (225, 225, 218)
    a[32:, :, 0] = np.arange(64) * 4
    a[32:, :, 1:] = 120
    a[48:, 32:] = (255, 0, 0)
    got = np.asarray(opened(dds.dds([Image.fromarray(a)], "color")).convert("RGB"), int)
    assert np.abs(got - a).max() <= 3
    steps = np.tile(np.linspace(0, 255, 8).round().astype(np.uint8), (32, 4))
    got = np.asarray(opened(dds.dds([Image.fromarray(steps)], "data")), int)
    assert np.abs(got - steps).max() <= 8  # half of one of its eight steps
    assert got.min() == 0 and got.max() == 255


def test_a_cut_out_keeps_its_colour_at_every_size(tmp_path):
    """A leaf's clear pixels are black in the picture. Made smaller with them, its edges would go dark."""
    a = np.zeros((64, 64, 4), np.uint8)
    a[:, ::4] = (60, 120, 50, 255)
    level = beamng_level.Level("x", tmp_path)
    colour, opacity = level.cut_out("leaf", Image.fromarray(a, "RGBA"))
    assert (colour, opacity) == ("/levels/x/art/textures/leaf.color.png", "/levels/x/art/textures/leaf_o.data.png")
    assert level.files == {"art/textures/leaf.color.dds", "art/textures/leaf_o.data.dds"}
    data = (tmp_path / "art/textures/leaf.color.dds").read_bytes()
    last = np.frombuffer(data[-16:], "<u8")  # its smallest size, one pixel: both ends of its block are that colour
    ends = [int(last[0]) >> (7 + 14 * k) & 127 for k in range(3)]
    assert np.allclose(np.array(ends) * 2 + 1, (60, 120, 50), atol=4)


def test_it_s_a_summer_morning_however_the_level_is_started(level):
    day = next(o for o in check.objects(level[0] / "levels" / "the_block") if o["class"] == "TimeOfDay")
    info = json.loads((level[0] / "levels" / "the_block" / "info.json").read_text())
    assert info["defaultDate"] == {k: day[k] for k in ("year", "month", "day")} == {"year": 2026, "month": 1, "day": 15}
    assert day["enableStartTimeFallBack"] is False and day["startTime"] == day["time"] == 0.9


def a_twisty_road(*bends):
    """A road's stations and headings: 300 m straight, each bend (degrees, radius) with 40 m after it, and 300 m straight."""
    turns = [np.zeros(300)]
    for degrees, radius in bends:
        turns += [np.full(round(abs(np.radians(degrees)) * radius), np.sign(degrees) / radius), np.zeros(40)]
    heading = np.cumsum(np.concatenate([*turns, np.zeros(260)]))
    return np.arange(len(heading), dtype=float), heading


def test_a_drift_zone_is_from_the_first_tight_bend_to_the_last():
    s, heading = a_twisty_road((30, 140), (180, 15), (-120, 25), (-40, 30))
    (a, b), = drift_zones.find(s, heading)
    first = 300 + round(np.radians(30) * 140) + 40  # where the hairpin begins
    last = first + round(np.pi * 15) + 40 + round(np.radians(120) * 25) + 40 + round(np.radians(40) * 30)
    assert first < a < first + 20 and last - 20 < b < last
    for straight in (a_twisty_road((60, 100), (-60, 100)), a_twisty_road((170, 15)), (s[:400], heading[:400])):
        assert drift_zones.find(*straight) == []
    assert 1 < len(drift_zones.find(*a_twisty_road(*[(170, 20), (-170, 20)] * 40))) <= drift_zones.MOST


def test_a_level_names_its_roads_for_the_app_on_the_screen(level):
    out, *_ = level
    doc = json.loads((out / "levels" / "the_block" / road_app.FILE).read_text())
    assert doc["unit"] == "km/h" and {r["name"] for r in doc["roads"]} >= {STREET["name"], SIDE["name"]}
    with zipfile.ZipFile(out / "the_block.zip") as z:
        assert {n for n in z.namelist() if n.startswith("ui/")} == set(road_app.FILES)


def test_a_level_s_drift_zones_have_paint_at_both_ends(level):
    out, stats, _ = level
    root = out / "levels" / "the_block"
    zones = sorted(p.name for p in (root / drift_zones.FOLDER).glob("*"))
    assert len(zones) == stats["drift_zones"] >= 1
    paint = [o for o in check.objects(root) if o.get("__parent") == drift_zones.FOLDER]
    assert len(paint) == 2 * len(zones) and all(o["class"] == "TSStatic" and o["collisionType"] == "None" for o in paint)
    route = np.array(next(o for o in check.objects(root) if o["name"] == "route")["nodes"])
    for o in paint:
        part, = formats.read_dae((root / o["shapeName"].split("/the_block/")[1]).read_text(encoding="utf-8")).values()
        at = part.pos + o["position"]
        width = route[np.hypot(*(route[:, :2] - o["position"][:2]).T).argmin(), 3]
        assert width - 1 < np.hypot(*np.ptp(at[:, :2], axis=0)) < width + 1  # right across it
        near = np.hypot(*(at[:, None, :2] - route[None, :, :2]).transpose(2, 0, 1)).argmin(axis=1)
        assert np.abs(at[:, 2] - route[near, 2]).max() < 0.35 and np.ptp(at[:, 2]) > 0.02  # and on it, with its camber
        a, b, c = part.pos[part.tri].transpose(1, 0, 2)
        assert (np.cross(b - a, c - a)[:, 2] > 0).all()


def test_a_drift_zone_s_files_agree_with_each_other(tmp_path):
    line = np.column_stack([np.concatenate([np.arange(0, 80), 80 + 15 * np.sin(np.linspace(0, np.pi, 47)), np.arange(80, -1, -1)]),
                            np.concatenate([np.zeros(80), 15 - 15 * np.cos(np.linspace(0, np.pi, 47)), np.full(81, 30)]), np.linspace(50, 60, 208)])
    ahead = np.gradient(line, axis=0)
    ahead /= np.linalg.norm(ahead, axis=1, keepdims=True)
    gates = [timed_runs.Gate(f"Gate {i}", line[i], ahead[i], 3.0, line[i] + (0, 1, 0)) for i in range(20, 190, 20)]
    marks = [["a", "b"], ["c", "d"]]
    files = drift_zones.files("The bend", gates, gates[0], line[5:200], marks, "/levels/it/driftSpots/one")
    zone = tmp_path / drift_zones.FOLDER / "one"
    zone.mkdir(parents=True)
    (zone / "preview.jpg").write_bytes(b"")
    for name, doc in files.items():
        (zone / name).write_text(json.dumps(doc))
    assert drift_zones.problems(tmp_path, ["a", "b", "c", "d"]) == []
    one, two = files[drift_zones.SPOT]["spatialInfo"]["lines"].values()
    assert one["scl"][0] == one["scl"][1] == 4 and one["startDir"][0] > 0.9 and two["startDir"][0] > 0.9  # in from either end
    race = files["race.race.json"]
    assert race["startPositions"] == [] and race["startNode"] == race["pathnodes"][0]["oldId"] and {p["recovery"] for p in race["pathnodes"]} == {-1}
    scores = [o["score"] for o in files["info.json"]["objectives"]]
    assert scores == [1000, 2000, 4000]
    files[drift_zones.SPOT]["spatialInfo"]["lines"]["lineTwo"]["startDir"] = [-1, 0, 0]
    files["bounds.sites.json"]["zones"][0]["vertices"] = [[0, -5, 0], [60, -5, 0], [60, 40, 0], [0, 40, 0]]
    for name, doc in files.items():
        (zone / name).write_text(json.dumps(doc))
    said = " ".join(drift_zones.problems(tmp_path, ["a", "b", "c"]))
    for words in ("no object d", "isn't all inside", "leads out of it"):
        assert words in said
    (zone / "info.json").unlink()
    assert drift_zones.problems(tmp_path, []) == ["the drift zone one has no info.json"]


def test_a_bus_calls_at_stops_a_way_apart():
    assert bus_routes.picked([100, 160, 260, 300, 420]) == [0, 2, 4]
    assert bus_routes.picked([900, 700, 640, 500]) == [0, 1, 3]  # and the other way
    assert bus_routes.picked([100, 160, 260]) == []
    many = bus_routes.picked([200.0 * k for k in range(40)])
    assert len(many) == bus_routes.MOST and many[0] == 0 and many[-1] == 39


def with_bus_stops(work, to, one_way=False):
    """The block's work with four bus stops on its left and three on its right."""
    copy = WorkDir(to / work.root.name)
    shutil.copytree(work.root, copy.root)
    places = [("L", 100, "Hill St"), ("L", 300, None), ("L", 320, "Too near"), ("L", 700, "Town Hall, Stand B"),
              ("R", 900, "Town Hall, Stand A"), ("R", 500, "Mill Rd"), ("R", 200, "Hill St")]
    (copy.root / "01_route" / "bus_stops.json").write_text(json.dumps({"stops": [{"node": k, "name": n} if n else {"node": k} for k, (*_, n) in enumerate(places)]}))
    (copy.root / "04_mesh" / "bus_stops.json").write_text(json.dumps({"drawn": [{"node": k, "side": s, "station_m": at} for k, (s, at, _) in enumerate(places)]}))
    if one_way:
        runs = copy.read_json("01_route", "runs.json")
        for run in runs:
            run["tags"]["oneway"] = "yes"
        (copy.root / "01_route" / "runs.json").write_text(json.dumps(runs))
    return copy


def test_a_bus_route_each_way_calls_at_the_road_s_own_stops(built, tmp_path):  # noqa: F811
    work = with_bus_stops(built[0], tmp_path / "work")
    assert a_level(work, tmp_path)["bus_routes"] == 2
    root = tmp_path / "levels" / "the_block"
    assert check.problems(root) == []
    there, back = json.loads((root / bus_routes.FILE).read_text())["routes"]
    assert (there["direction"], back["direction"], there["variance"], back["variance"]) == ("Town Hall", "Hill St", "a", "b")
    objects = {o["name"]: o for o in check.objects(root)}
    assert [objects[n]["stopName"] for n in there["tasklist"]] == ["Hill St", "Stop 2", "Town Hall, Stand B"]
    centre, frame = built[0].arrays("02_profile", "centreline.npz"), Scene.load(built[0].root / "04_mesh").frame
    xy = centre["xy"] - (frame.e0, frame.n0)
    for route, onward in ((there, 1), (back, -1)):
        for name in route["tasklist"]:
            stop = objects[name]
            i = np.hypot(*(xy - stop["position"][:2]).T).argmin()
            ahead = onward * np.array([np.cos(centre["heading"][i]), np.sin(centre["heading"][i])])
            aside = np.array(stop["position"][:2]) - xy[i]
            assert np.dot(stop["rotationMatrix"][3:5], ahead) > 0.98  # its length is along the road
            assert ahead[0] * aside[1] - ahead[1] * aside[0] > 0.5  # and it's on the left as the bus goes
        start = route["spawnLocation"]
        turn = np.radians(start["rotAngAxisF"]["w"])
        first = np.array(objects[route["tasklist"][0]]["position"][:2]) - (start["pos"]["x"], start["pos"]["y"])
        assert -np.dot((np.sin(turn), np.cos(turn)), first) > 0.9 * np.hypot(*first)  # it faces its first stop

    (root / bus_routes.TEMPLATE).unlink()
    lines = json.loads((root / bus_routes.FILE).read_text())
    lines["routes"][0]["tasklist"] = lines["routes"][0]["tasklist"][:1] + ["nowhere"]
    (root / bus_routes.FILE).write_text(json.dumps(lines))
    said = " ".join(check.problems(root))
    for words in ("so the game shows none", "has no stop nowhere", "bus route 1a has 2 stops", "no bus calls at bus_1a_stop_3"):
        assert words in said


def test_no_bus_goes_back_along_a_one_way_street(built, tmp_path):  # noqa: F811
    assert a_level(with_bus_stops(built[0], tmp_path / "work", one_way=True), tmp_path)["bus_routes"] == 1


def test_a_country_that_drives_on_the_right_gets_the_level_turned_over(level, built, tmp_path):  # noqa: F811
    out, stats, work = level
    there = tmp_path / "work"
    shutil.copytree(work.root, there / work.root.name)
    track, = (p.parent for p in there.rglob("ATTRIBUTION.txt") if p.parent.parent.name == "05_track")
    turn_track_over(track)  # as the build leaves such a country's
    assert a_level(WorkDir(there / work.root.name), tmp_path, right=True) | {"zip_mb": 0} == stats | {"zip_mb": 0}
    was, now = out / "levels" / "the_block", tmp_path / "levels" / "the_block"
    assert check.problems(now) == []

    size = len(formats.read_ter((was / "theTerrain.ter").read_bytes())[0])
    block, = (o for o in check.objects(was) if o["class"] == "TerrainBlock")
    across = (size - 1) * block["squareSize"]
    names = {p.relative_to(out / "levels") for p in was.rglob("*") if p.is_file()}
    assert names == {p.relative_to(tmp_path / "levels") for p in now.rglob("*") if p.is_file()}
    for path in (f"levels/{n}" for n in sorted(names)):
        local = path.removeprefix("levels/the_block/")
        before, after = (out / path).read_bytes(), (tmp_path / path).read_bytes()
        if local.endswith(".dae"):
            a, b = (formats.read_dae(t.decode()) for t in (before, after))
            trees = local.startswith("art/shapes/trees/")
            for name in a:
                assert np.allclose(b[name].pos, a[name].pos if trees else a[name].pos * (-1, 1, 1), atol=0.002), local
                assert np.allclose(np.cross(*(b[name].pos[b[name].tri][:, k] - b[name].pos[b[name].tri][:, 0] for k in (1, 2)))[:, 2],
                                   np.cross(*(a[name].pos[a[name].tri][:, k] - a[name].pos[a[name].tri][:, 0] for k in (1, 2)))[:, 2], atol=0.05), local
        elif local.endswith((".json", ".ter")):
            before, after = (d if local.endswith(".ter") else d.decode() for d in (before, after))
            assert turn_over.turned(local, before, across) == after, local
    # The first post is where the last one was, and the driver sits on the other side of the road.
    (h, _, _), (g, _, _) = (formats.read_ter((r / "theTerrain.ter").read_bytes()) for r in (was, now))
    turned, = (o for o in check.objects(now) if o["class"] == "TerrainBlock")
    assert (g == h[:, ::-1]).all() and turned["position"][0] == pytest.approx(-(block["position"][0] + across))
    assert json.loads((now / "info.json").read_text())["roadRules"]["rightHandDrive"] is False


def test_a_level_knows_a_country_that_only_a_job_file_can_ask_for(tmp_path):
    (tmp_path / "01_route").mkdir()
    line = [[8.4958, 46.5936, 1600.0], [8.415, 46.5722, 2430.0]]
    (tmp_path / "01_route" / "route.geojson").write_text(json.dumps({"features": [{"geometry": {"coordinates": line}}]}))
    region = beamng_level.region_of(WorkDir(tmp_path))
    assert region.key == "ch" and region.mirrored


def test_a_place_and_a_turn_by_name_are_turned_over_too():
    route = {"pos": {"x": 3.5, "y": 2, "z": 1}, "rotAngAxisF": {"x": 0, "y": 0, "z": 1, "w": 60.5}}
    over = json.loads(turn_over.turned("buslines/routes.buslines.json", json.dumps(route)))
    assert over == {"pos": {"x": -3.5, "y": 2, "z": 1}, "rotAngAxisF": {"x": 0, "y": 0, "z": 1, "w": 299.5}}
    route["rotAngAxisF"] = {"x": 1, "y": 0, "z": 0, "w": 60.5}
    with pytest.raises(ValueError, match="vertical"):
        turn_over.turned("buslines/routes.buslines.json", json.dumps(route))


def test_an_unknown_list_of_numbers_isn_t_turned_over_in_silence():
    with pytest.raises(ValueError, match="whereabouts"):
        turn_over.turned("main/items.level.json", '{"class": "Thing", "whereabouts": [1, 2, 3]}')


@pytest.fixture(scope="module")
def winter(built, tmp_path_factory):  # noqa: F811
    """The same in a winter whose snow line runs through the block, with the lighter trees."""
    out, h0 = tmp_path_factory.mktemp("beamng_winter"), Scene.load(built[0].root / "04_mesh").frame.h0
    line = snow.Line((None,) * 4 + (h0,) * 4 + (None,) * 4, 40.0)
    fence = np.array([(E0 + 60, N0 - 60), (E0 + 60, N0)], float)
    return out, a_level(built[0], out, season=seasons.Season.WINTER, snow_line=lambda xy: line, lighter=True, fence=fence,
                        wall=((E0 + 200, N0 - 120), (E0 + 220, N0 - 120)))


def test_every_group_of_objects_is_one_the_game_finds(level, tmp_path):
    """On a road with paddock fences and not one post or sign, the fences' group wasn't listed: Fascadale Road wasn't built."""
    root = tmp_path / "levels" / "a_road"
    made = beamng_level.Level("a_road", root)
    for group in (loose.GROUP, "water", "terrain"):
        made.objects(group, [{"class": "TSStatic", "name": f"fence_{len(made.named)}"}])
    made.list_groups()
    assert [o["name"] for o in check.objects(root)] == ["MissionGroup", "terrain", "fence_2", "water", "fence_1", "loose", "fence_0"]
    told = level[0] / "levels" / "the_block" / "main" / "MissionGroup"
    groups = [json.loads(line)["name"] for line in (told / "items.level.json").read_text(encoding="utf-8").splitlines()]
    assert groups == [g for g in beamng_level.GROUPS if (told / g).is_dir()] and {p.name for p in told.iterdir() if p.is_dir()} == set(groups)


def test_a_paddock_s_fence_is_in_pieces_that_go_down(level, winter):
    root = winter[0] / "levels" / "the_block"
    told = json.loads((root / loose.FILE).read_text(encoding="utf-8"))["fences"]
    pieces = [o for o in check.objects(root) if re.match(r"fence_\d+$", o["name"])]
    assert winter[1]["fence_bays"] == len(told["bays"]) == 12 and len(pieces) == told["pieces"] == 2 and level[1]["fence_bays"] == 0
    for path in [*told["shapes"], told["wire"]]:
        assert (root / path.removeprefix("/levels/the_block/")).exists()
    drawn = np.concatenate([p.pos for _, p in shapes(root, "fence_")])
    assert np.ptp(drawn[drawn[:, 2] > 0], axis=0)[1] == pytest.approx(60, abs=11)
    assert "fences" not in json.loads((level[0] / "levels" / "the_block" / loose.FILE).read_text(encoding="utf-8"))


def test_a_winter_level_has_snow_on_the_ground_the_verges_and_the_roofs(level, winter):
    out, stats = winter
    root = out / "levels" / "the_block"
    assert check.problems(root) == []
    _, layers, names = formats.read_ter((root / "theTerrain.ter").read_bytes())
    snowy = {n for n in names if snow.base(n) != n}
    share = np.isin(layers, [names.index(n) for n in snowy]).mean()
    assert snowy and 0.1 < share
    grounds = {m["internalName"]: m for m in check.materials(root) if m["class"] == "TerrainMaterial"}
    assert all((grounds[n]["groundmodelName"] == "SNOW") == n.endswith(("_snow2", "_snow3")) for n in snowy)
    used = {p.material for _, p in shapes(root, "built")}
    assert any("grass_by" in m and "_snow" in m for m in used) and not any(m.startswith("the_block_road") and "_snow" in m for m in used)
    objects = check.objects(root)
    assert not any(t["layer"].endswith("_snow3") for o in objects if o["class"] == "GroundCover" for t in o["Types"])
    day, info = next(o for o in objects if o["class"] == "TimeOfDay"), json.loads((root / "info.json").read_text())
    assert (day["month"], info["defaultDate"]["month"]) == (7, 7) and re.search(r" in winter, \d+\.\d km$", info["title"])
    summer = level[0] / "levels" / "the_block"
    assert not any("snow" in str(p.name) for p in summer.rglob("*"))
    for name in ("shapes", "roads", "timed_runs"):
        assert (stats[name] >= level[1][name]) if name == "shapes" else stats[name] == level[1][name]


def test_lighter_trees_leave_out_some_away_from_the_road(level, winter, built):  # noqa: F811
    centre = shapely.LineString(built[0].arrays("02_profile", "centreline.npz")["xy"])
    frame = Scene.load(built[0].root / "04_mesh").frame

    def trees(out):
        at = np.array([json.loads(t)["pos"] for p in (out / "levels" / "the_block" / "forest").glob("*.json") for t in p.read_text().splitlines()])
        return shapely.distance(centre, shapely.points(at[:, :2] + (frame.e0, frame.n0))) < treefx.LIGHTER_KEEP_M

    all_of_them, fewer = trees(level[0]), trees(winter[0])
    assert len(fewer) == sum(winter[1]["trees"].values()) < len(all_of_them) and fewer.sum() == all_of_them.sum()


def test_a_build_s_last_stage_leaves_the_checked_zip_and_nothing_unpacked(level, tmp_path, monkeypatch):
    out, _, work = level
    copy = WorkDir(tmp_path / "the_block")

    def made(work, settings, to, name, season, waypoints, lighter, joined):
        assert not lighter and joined == () and season is seasons.Season.WINTER and waypoints == ROUTE.waypoints
        for folder in {n.split("/")[0] for n in zipfile.ZipFile(out / f"{name}.zip").namelist()}:  # and not what other tests put there
            shutil.copytree(out / folder, to / folder)
        shutil.copy(out / f"{name}.zip", to)
        return {"zip_mb": 1.0}

    monkeypatch.setattr(beamng_level, "build", made)
    job = ROUTE.model_copy(update={"track_id": "the_block", "beamng": True, "season": Season.WINTER})
    got = beamng_level.run(job, None, copy)
    assert (copy.root / got["zip"]).is_file() and got["zip_mb"] == 1.0
    assert [p.name for p in (copy.root / beamng_level.STAGE).iterdir()] == ["the_block.zip"]
    monkeypatch.setattr(check, "problems", lambda root: ["there's no road"])
    with pytest.raises(ValueError, match="no road"):
        beamng_level.run(job, None, copy)


def test_letters_beyond_english_are_written_themselves():
    # The game drops the stroke of "\\u00df" and shows "Strau00dfe".
    streets = [("Schermcker Straße", 1, shapely.LineString([(0, 0), (90, 0)]), 6.0), ("Ōtaki Road", 2, shapely.LineString([(0, 50), (90, 50)]), 6.0)]
    flat = formats.as_json({"description": [name for name, *_ in streets]})
    for text in (flat, turn_over.turned("info.json", flat), turn_over.turned("info.json", json.dumps(json.loads(flat))), formats.lines([json.loads(flat)])):
        assert "Straße" in text and "Ōtaki" in text and not check.ESCAPED.search(text)


def test_the_check_finds_what_s_wrong(level, tmp_path):
    root = tmp_path / "the_block"
    shutil.copytree(level[0] / "levels" / "the_block", root)
    (root / "art/shapes/world/spare.color.dds").write_bytes(b"")
    (root / "art/terrains/white.data.png").unlink()
    Image.new("RGB", (512, 512)).save(root / "art/terrains/grey_macro.color.png")
    (root / "art/road/side_road.color.dds").write_bytes(b"")
    first, other = sorted((root / "art/shapes/trees").glob("*.dae"))[:2]
    os.utime(f"{first}.imposter.dds", (0, 0))
    Path(f"{other}.asset.json").unlink()
    path = root / "main/MissionGroup/roads/items.level.json"
    road = json.loads(path.read_text(encoding="utf-8").splitlines()[0]) | {"name": "theTerrain", "material": "gone", "speedLimit": 13.9, "oneWay": True, "lanesRight": 1}
    path.write_text(path.read_text(encoding="utf-8") + json.dumps(road) + "\n" + json.dumps(road | {"name": "road_1_0"}) + "\n", encoding="utf-8")
    path = root / "art/road/main.materials.json"
    path.write_text(path.read_text(encoding="utf-8").replace("the_block_side_road_gravel", "the_block_texture_set"), encoding="utf-8")
    (root / "art/broken.json").write_text(json.dumps({"scale": [1.0, float("nan")]}), encoding="utf-8")
    (root / "art/spelt.json").write_text(json.dumps({"description": "Straße"}), encoding="utf-8")
    found = "\n".join(check.problems(root))
    for words in ("broken.json has a number that isn't one (NaN)", "spelt.json has a letter the game would misspell (\\u00df)", "nothing uses art/shapes/world/spare.color.dds", "white.data.png, which isn't there", f"{first.name}.imposter.dds is older than its tree",
                  f"{other.name}.asset.json, which isn't there", "ground's texture set says", "side_road.color.dds, which can't be read",
                  "two objects are called theTerrain", "has no material gone", "its speed limit as a number", "one way, against its own points", "DecalRoad road_1_0 has its width measured", "two materials are called the_block_texture_set"):
        assert words in found
