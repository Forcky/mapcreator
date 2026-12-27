"""How the tracks' materials take rain (`core.rain`): the [RAIN_FX] lists, and the tunnels kept dry."""
from __future__ import annotations

import dataclasses
import importlib
import pkgutil

import numpy as np
import pytest

from mapcreator import core
from mapcreator.core import (buildings, far_ground, grass, kn5, landmarks, package, police_car, race, railways, rain,
                             street_lights, tunnels, validate)
from mapcreator.core.mesh import RACE_ROAD, ROAD_TEXTURE
from mapcreator.core.race import (barriers, footbridges, paddock, pit_buildings, pit_lane, ripple_strips, rubber, stands,
                                       start_lights)
from mapcreator.core.rail_and_paths import TEXTURES as PATHS
from mapcreator.core.scene import Mesh
from mapcreator.core.sprites import POWER_COLOURS
from mapcreator.core.stone_arches import MATERIAL_TABLE
from mapcreator.core.timber_bridges import MATERIAL_TABLE as TIMBER
from mapcreator.pipeline import track_stage


def every_material() -> set[str]:
    """The names of the materials our modules make, from their own constants."""
    out = {*railways.SLEEPER_KINDS.values(), railways.RUST, railways.FLUSH, railways.FLUSH_OLD, railways.BED,
           RACE_ROAD, "grass", "water", "walls", "soffit", "parapet", "footpath_asphalt", "footpath_concrete",
           *ROAD_TEXTURE, *(f"{r}_fade" for r in ROAD_TEXTURE), *PATHS, *POWER_COLOURS, *MATERIAL_TABLE, *TIMBER,
           *(c.material for c in grass.CLASSES), *(f"wall_{k}" for k in buildings.BAY_M), "roof_membrane",
           *street_lights.LENS.values(), *barriers.KN5, ripple_strips._look({"colours": ["red", "white"]}),
           *(footbridges.STEEL + c for c in footbridges.COLOURS), *(f"{start_lights.LENS}_{k}" for k in range(3)),
           start_lights.STEEL, start_lights.BLACK, start_lights.GREEN, "kerb_lip", "racepaint", "brakeboard",
           pit_lane.ASPHALT, pit_lane.CONCRETE, pit_lane.WALLS, pit_lane.BOARDS,
           pit_buildings.DOORS, pit_buildings.PANEL, pit_buildings.GLASS, pit_buildings.ROOF,
           far_ground.OPEN, far_ground.TREES, far_ground.WATER, landmarks.WHITE, landmarks.STEEL, landmarks.CONCRETE,
           landmarks.BRICK, landmarks.DARK,
           "gravel_trap", "run_off", "race_link", "race_cone", "marshal_post", rubber.ITEM, stands.FRAME, stands.BENCH,
           paddock.SEAL, paddock.CONCRETE, paddock.GRAVEL, paddock.GRAVEL_ROAD, paddock.DIRT_ROAD}
    for code in police_car.JURISDICTIONS:
        out |= set(police_car.material_names(code).values())
    for m in pkgutil.iter_modules(core.__path__):
        if m.name == "treefx":  # Tree FX's own files, not the KN5's
            continue
        found = vars(importlib.import_module(f"mapcreator.core.{m.name}"))
        out |= {v for k, v in found.items() if k.endswith("MATERIAL") and isinstance(v, str)}
    return out


def lists(**kw) -> dict[str, list[str]]:
    return {k: v.split(", ") for k, v in rain.section(**kw).items()}


def test_every_material_we_make_has_been_sorted():
    assert race and [n for n in sorted(every_material()) if rain.kind(n) is None] == []


def test_only_road_surfaces_hold_puddles_and_nothing_loose_or_growing_shines():
    got = lists(others=sorted(every_material()))
    puddles = set(got["PUDDLES_MATERIALS"])
    assert {"road", "road_plain", RACE_ROAD, "race_link", "pit_asphalt", "run_off", "kerb", "lane_paint"} <= puddles
    assert not any(n.startswith(("grass", "terrain", "wall", "roof", "bridge", "bus_stop", "fence")) for n in puddles)
    rough = set(got["ROUGH_MATERIALS"])
    assert {"gravel", "gravel_narrow", "dirt", "dirt_narrow", "dirt_track", "gravel_trap", "gravel_fade", "grass"} <= rough
    streets = {"terrain_street"}  # asphalt, which darkens as a footpath's does
    assert {c.material for c in grass.CLASSES} - streets <= rough and streets <= set(got["SOAKING_MATERIALS"]) - rough
    # Kerbs and paint puddle as the road under them does, and get no darker than anything else.
    assert {"kerb", "kerb_lip", "lane_paint", "racepaint", "startline"}.isdisjoint(got["SOAKING_MATERIALS"])
    assert {"road", RACE_ROAD, "road_fade"} <= set(got["SOAKING_MATERIALS"])


def test_what_stands_under_cover_is_smooth_and_rough_so_rain_leaves_it_alone():
    got = lists(others=sorted(every_material() | {"road_tunnel", "kerb_tunnel", "gravel_tunnel"}))
    for name in ("road_tunnel", "kerb_tunnel", "gravel_tunnel", "bridge_soffit", "bridge_brick_under", "bus_stop"):
        assert [k for k in rain.KEYS if name in got[k]] == ["SMOOTH_MATERIALS", "ROUGH_MATERIALS"], name


def test_materials_nobody_has_sorted_take_the_kind_they_are_passed_as():
    got = lists(road=["road", "road_new"], loose=["gravel_new"], ground=["soil"], others=["road_new", "silo"])
    assert got == {"PUDDLES_MATERIALS": ["road", "road_new", "gravel_new"], "SOAKING_MATERIALS": ["road", "road_new"],
                   "ROUGH_MATERIALS": ["soil", "gravel_new"]}
    assert rain.section() == {}


def test_the_other_materials_change_nothing_but_the_rain_section():
    plain = dict(grass_materials=["grass"], road_materials=["road", "kerb"], version="t")
    a, b = (dict(validate.ini_sections(package.ext_config_ini(**plain, other_materials=o)))
            for o in ((), ("rail", "gravel_trap", "bus_stop")))
    assert a.pop("RAIN_FX") != b.pop("RAIN_FX") and a == b


def _mesh(name: str, material: str) -> Mesh:
    return Mesh(name, material, np.zeros((3, 3), np.float32), np.zeros((3, 3), np.float32), np.zeros((3, 2), np.float32),
                np.array([[0, 1, 2]]))


@pytest.mark.parametrize("tunnel", [True, False])
def test_the_meshes_in_a_tunnel_get_copies_of_their_materials_the_same_but_for_the_name(tunnel):
    names = ("road", "kerb", tunnels.WALL_MATERIAL, tunnels.ROOF_MATERIAL)
    mats = [kn5.Kn5Material(n, properties={"ksAmbient": 0.1 * k}, textures={"txDiffuse": f"{n}.dds"})
            for k, n in enumerate(names)]
    index = {n: k for k, n in enumerate(names)}
    meshes = [_mesh("1ROAD_000", "road"), _mesh("TUNNEL_0_PORTALS", tunnels.WALL_MATERIAL)]
    inside = [_mesh("1ROAD_TN001", "road"), _mesh("1ROAD_TN002", "road"), _mesh("1ROAD_TK0L", "kerb"),
              _mesh("TUNNEL_0", tunnels.WALL_MATERIAL), _mesh("TUNNEL_0_U", tunnels.ROOF_MATERIAL)]
    meshes += inside if tunnel else []
    track_stage._tunnel_materials(meshes, mats, index)
    assert [m.material for m in meshes[:2]] == ["road", tunnels.WALL_MATERIAL]  # the open road, and the portals' outside
    if not tunnel:
        assert len(mats) == len(index) == 4
        return
    assert [m.material for m in inside] == ["road_tunnel", "road_tunnel", "kerb_tunnel",
                                            tunnels.WALL_MATERIAL + "_tunnel", tunnels.ROOF_MATERIAL]
    assert all(mats[k].name == n for n, k in index.items()) and len(mats) == 7
    for n in ("road", "kerb"):
        assert dataclasses.replace(mats[index[n + "_tunnel"]], name=n) == mats[index[n]]
    assert all(rain.kind(m.material) == rain.DRY for m in inside)
