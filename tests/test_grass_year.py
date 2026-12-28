"""Grass by the game's date (`core.grass_year`): which months change, to which textures, and the script run as CSP would."""

import json
import re
from types import SimpleNamespace

import lupa.luajit21 as lupa
import numpy as np
import pytest
from pyproj import Transformer

from mapcreator import regions
from mapcreator.core import grass, grass_year, textures
from mapcreator.pipeline import mesh_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.silo import dry_country

G, F, S = grass.GREEN, grass.FADING, grass.STRAW
ADELAIDE = (S, S, S, S, F, G, G, G, G, G, F, S)
STRAW_TRACK = {"grass": "verge_savanna", "terrain_pasture_dry": "ground_straw", "terrain": "ground_fading",
               "terrain_rough": "ground_rough_dry", "terrain_woodland": "ground_woodland",
               "terrain_tussock": "ground_tussock", "terrain_forest": "ground_forest", "far_open": "ground_straw",
               "gravel_narrow": "gravel_road_narrow_dry", "gravel_narrow_fade": "gravel_road_narrow_dry_fade",
               "road": "road_marked"}


def test_the_year_is_right_in_every_state():
    def year(lon, lat):
        return "".join("gfs"[k] for k in dry_country.year_grass(lon, lat))

    assert year(138.60, -34.93) == "ssssfgggggfs"  # Adelaide
    assert year(115.86, -31.95) == "ssssfgggggfs"  # Perth
    assert year(144.96, -37.81)[:3] == "sss" and year(144.96, -37.81)[5:10] == "ggggg"  # Melbourne
    assert year(146.80, -19.30)[:4] == "gggg" and year(146.80, -19.30)[6:10] == "ssss"  # Townsville
    for wet in ((145.62, -37.59), (145.55, -42.08), (146.03, -17.52)):  # Black Spur, Queenstown, Innisfail
        assert year(*wet) == "g" * 12
    assert year(144.25, -23.44) == year(133.88, -23.70) == "s" * 12  # Longreach, Alice Springs
    assert year(100.0, -30.0) == "g" * 12  # off the map


def test_a_road_has_the_middle_of_its_months_and_a_race_track_none():
    x, y = Transformer.from_crs(4326, 28354, always_xy=True).transform([138.60, 138.61], [-34.93, -34.93])
    assert regions._grass_dryness(np.c_[x, y], 28354, False) == (S, ADELAIDE)
    assert regions._grass_dryness(np.c_[x, y], 28354, True) == (G, None)


def test_only_months_that_differ_from_the_built_look_change_and_never_midsummer():
    straw, dry = grass.LOOKS["temperate_straw"], grass.TEMPERATE_DRY
    assert grass_year.states(straw, ADELAIDE) == (None,) * 4 + (F, G, G, G, G, G, F, None)
    assert grass_year.states(dry, ADELAIDE) == grass_year.states(straw, ADELAIDE)  # its straw is its own
    assert grass_year.states(grass.TEMPERATE, (F, F) + (G,) * 5 + (S,) * 5) == (None,) * 7 + (S,) * 5
    for look in (grass.ARID, grass.SAVANNA_LOOK):
        assert grass_year.states(look, ADELAIDE) == (None,) * 12
    assert grass_year.states(straw, None) == (None,) * 12  # a race track


def test_a_straw_tracks_ground_greens_up_with_its_far_country_and_road_strips():
    straw = grass.LOOKS["temperate_straw"]
    assert grass_year.textures(straw, G, STRAW_TRACK) == {
        "grass": "grass", "terrain_pasture_dry": "ground", "terrain": "ground", "terrain_rough": "ground_rough",
        "terrain_woodland": "ground_woodland_green", "terrain_tussock": "ground_tussock_green",
        "far_open": "ground", "gravel_narrow": "gravel_road_narrow", "gravel_narrow_fade": "gravel_road_narrow_fade"}
    fading = grass_year.textures(straw, F, STRAW_TRACK)
    assert fading["grass"] == "verge_fading" and fading["terrain_pasture_dry"] == fading["far_open"] == "ground_fading"
    assert not {"terrain", "terrain_woodland", "terrain_tussock"} & set(fading)  # the towns are as they were, and the bush
    assert fading["gravel_narrow"] == "gravel_road_narrow_fading"


def test_far_hills_of_native_grass_green_up_as_the_near_ones_do():
    straw = grass.LOOKS["temperate_straw"]
    was = {**STRAW_TRACK, "far_open": "ground_tussock"}
    assert grass_year.textures(straw, G, was)["far_open"] == "ground_tussock_green"


def test_ground_under_winter_snow_changes_as_its_own_ground_does():
    straw = grass.LOOKS["temperate_straw"]
    was = STRAW_TRACK | {"grass_snow1460": "verge_savanna", "terrain_tussock_snow1460": "ground_tussock",
                         "terrain_forest_snow1460": "ground_forest"}
    green = grass_year.textures(straw, G, was)
    assert green["grass_snow1460"] == "grass" and green["terrain_tussock_snow1460"] == "ground_tussock_green"
    assert "terrain_forest_snow1460" not in green
    year = grass_year.by_month(straw, ADELAIDE, STRAW_TRACK)
    assert year["grass"] == ("verge_savanna",) * 4 + ("verge_fading",) + ("grass",) * 5 + ("verge_fading", "verge_savanna")
    assert not {"terrain_forest", "road"} & set(year) and grass_year.by_month(straw, None, STRAW_TRACK) == {}


@pytest.mark.parametrize("name", ["ground_tussock", "ground_woodland"])
def test_native_ground_is_greener_in_a_green_month(name):
    def green(texture):
        r, g, b = np.asarray(textures.LIBRARY[texture](), float).reshape(-1, 3).T
        return g.mean() / r.mean(), (r + g + b).mean()

    (was, light), (now, light_now) = green(name), green(f"{name}_green")
    assert was < 1 and now > 1.08 and 0.75 * light < light_now < 1.1 * light  # at 1.02 it still read as brown in game


def test_a_green_tracks_ground_cures():
    was = {"grass": "grass", "terrain": "ground", "terrain_rough": "ground_rough", "far_open": "ground"}
    assert grass_year.textures(grass.TEMPERATE, S, was) == {
        "grass": "verge_savanna", "terrain": "ground_straw", "terrain_rough": "ground_rough_dry", "far_open": "ground_straw"}
    town = grass.LOOKS["temperate_straw_town"]
    assert grass.in_month(town, S) is town and grass.in_month(town, G) is grass.TEMPERATE


def test_every_texture_it_can_ask_for_is_in_the_library():
    for look in grass.LOOKS.values():
        roads = {n: look.road(n) for n in ("gravel_road", "dirt_road_narrow_fade", "gravel_road_damp_ends")}
        was = {"grass": look.verge, **roads, **{c.material: look.texture(c) for c in grass.CLASSES}}
        for state in (G, F, S):
            if grass.in_month(look, state) is not None:
                assert set(grass_year.textures(look, state, was).values()) <= set(textures.LIBRARY)


def _run(script, day, weather_fx=True, module=True):
    """What the script sets on a day of the year: material to (slot, file), after two updates. `weather_fx`, `module`:
    whether the session has Weather FX, and whether CSP has it switched on."""
    lua, found, looks = lupa.LuaRuntime(), {}, []

    def meshes(query):
        looks.append(query)
        return lua.table_from({"setMaterialTexture": lambda _, slot, file: found.__setitem__(query, (slot, file))})

    lua.globals().ac = lua.table_from({
        "getSim": lambda: lua.table_from({"dayOfYear": day, "isWeatherFXActive": weather_fx}), "findMeshes": meshes,
        "CSPModuleID": lua.table_from({"WeatherFX": "weather_fx"}), "getTrackID": lambda: "hills",
        "isModuleActive": lambda name: module and name == "weather_fx"})
    lua.globals().script = lua.table()
    lua.execute(script)
    lua.globals().script.update(0.01)
    before = len(looks)
    lua.globals().script.update(0.01)
    assert len(looks) == before  # once a session
    return found


# CSP counts the day from 0: 15 August is 226 (read in game on 0.2.11).
@pytest.mark.parametrize("day, state", [(0, None), (58, None), (119, None), (120, F), (150, F), (151, G), (226, G), (303, G),
                                        (304, F), (333, F), (334, None), (364, None), (365, None)])
def test_the_script_gives_the_ground_its_months_textures(day, state):
    straw = grass.LOOKS["temperate_straw"]
    sets = {k: grass_year.textures(straw, k, STRAW_TRACK) for k in (G, F)}
    found = _run(grass_year.script(grass_year.states(straw, ADELAIDE), sets), day)
    assert found == {f"material:{name}": ("txDiffuse", f"content/tracks/hills/extension/grass_year/{texture}.dds")
                     for name, texture in sets.get(state, {}).items()}


@pytest.mark.parametrize("weather_fx, module", [(False, True), (True, False), (None, False)])
def test_the_track_stays_as_built_without_weather_fx(weather_fx, module):
    # CSP then gives scripts 160, a day in June, whatever the session's date.
    straw = grass.LOOKS["temperate_straw"]
    script = grass_year.script(grass_year.states(straw, ADELAIDE), {k: grass_year.textures(straw, k, STRAW_TRACK) for k in (G, F)})
    assert _run(script, 160) and not _run(script, 160, weather_fx, module)


def test_no_script_where_the_grass_is_the_same_all_year():
    assert grass_year.script((None,) * 12, {}) is None
    assert grass_year.script((None,) * 11 + (F,), {F: {}}) is None


def test_the_track_carries_the_script_and_the_textures_it_names(tmp_path):
    def write(months, folder):
        work = WorkDir(tmp_path / folder)
        (work.stage(mesh_stage.STAGE) / "grass.json").write_text(json.dumps({"months": months}), encoding="utf-8")
        ext = tmp_path / folder / "extension"
        ext.mkdir()
        mats = [SimpleNamespace(name=n, textures={"txDiffuse": f"{t}.dds"}, alpha_tested=False, blend=0)
                for n, t in STRAW_TRACK.items() if n != "gravel_narrow_fade"]
        return track_stage._write_grass_year(None, work, ext, grass.LOOKS["temperate_straw"], mats), ext

    year, ext = write(ADELAIDE, "a")
    assert year == "----fgggggf-"
    named = set(re.findall(r"= '(\w+\.dds)'", (ext / grass_year.SCRIPT_FILE).read_text("ascii")))
    assert {p.name for p in (ext / grass_year.FOLDER).iterdir()} == named and "ground.dds" in named
    assert (ext / grass_year.FOLDER / "ground.dds").read_bytes()[84:88] == b"DXT1"
    year, ext = write([S] * 12, "b")
    assert year == "" and not list(ext.iterdir())
