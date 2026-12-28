"""Winter snow by the game's date (`core.snow`): how high it lies, how the ground is split, and what the script changes."""

import re

import numpy as np
import pyproj
import pytest
from PIL import Image

from mapcreator.core import far_ground, grass, package, rain, snow, treefx, validate
from mapcreator.core.scene import LocalFrame, Material, Mesh, Scene
from mapcreator.pipeline import winter
from mapcreator.pipeline.track_stage import MATERIAL_PROPS
from mapcreator.providers.base import LONLAT_CRS
from mapcreator.providers.copernicus import snow_line
from mapcreator.regions import region_for

HOTHAM = snow_line.near(147.13, -36.985)
JANUARY, JULY = 0, 6


def ground(name="1GRASS_T000Z", material="terrain_alpine", foot=900.0, rise=0.3, size=60, cell=50.0) -> Mesh:
    """A hillside `size` x `size` cells, climbing `rise` a metre to the south from `foot`."""
    x, z = np.meshgrid(np.arange(size + 1) * cell, np.arange(size + 1) * cell)
    p = np.column_stack([x.ravel(), foot + rise * z.ravel(), z.ravel()]).astype(np.float32)
    k = np.arange(size * (size + 1)).reshape(size, size + 1)[:, :-1].ravel()
    tri = np.concatenate([np.column_stack([k, k + size + 1, k + 1]), np.column_stack([k + 1, k + size + 1, k + size + 2])])
    normal = np.tile(np.array([0.0, 1.0, -rise]) / np.hypot(1, rise), (len(p), 1)).astype(np.float32)
    return Mesh(name, material, p, normal, (p[:, [0, 2]] / 16).astype(np.float32), tri)


def faces(meshes) -> set[bytes]:
    return {m.positions[t].tobytes() for m in meshes for t in m.triangles}


def scene(*meshes, h0=0.0) -> Scene:
    textures = {c.material: c.texture for c in grass.CLASSES} | {"grass": "grass", far_ground.OPEN: "ground_alpine",
                                                               far_ground.TREES: "ground_canopy", "roof_red": "roof_red"}
    return Scene(LocalFrame(0, 0, h0), list(meshes),
                 {m.material: Material(m.material, textures[m.material]) for m in meshes})


# -- how high ------------------------------------------------------------------------------------------------------

def test_the_line_is_where_the_satellite_pictures_have_it():
    assert 1450 < HOTHAM.heights[JULY] < 1520  # Hotham's and Bogong's own, both within 30 km
    assert HOTHAM.heights[JULY] == min(h for h in HOTHAM.heights if h is not None)
    assert [m for m, h in enumerate(HOTHAM.heights) if h is None] == [0, 1, 2, 3, 11]  # December to April: none
    kunanyi, mainland = snow_line.near(147.237, -42.896), snow_line.near(145.35, -37.85)
    assert 1340 < kunanyi.heights[JULY] < 1390
    assert kunanyi.heights[8] - kunanyi.heights[JULY] < mainland.heights[8] - mainland.heights[JULY]  # Tasmania's lasts


@pytest.mark.parametrize("place", [(145.6, -17.3), (138.7, -34.9), (117.9, -34.4), (133.9, -23.7)])
def test_no_height_has_snow_far_from_where_any_was_measured(place):
    assert snow_line.near(*place) is None  # Cairns, Adelaide, the Stirling Range, Alice Springs


@pytest.mark.parametrize("place", [(147.237, -42.896), (147.13, -36.985)])
def test_a_region_gives_the_line_at_the_middle_of_a_track(place):
    region = region_for(*place)
    e, n = pyproj.Transformer.from_crs(LONLAT_CRS, region.epsg, always_xy=True).transform(*place)
    found = region.snow_line([(e - 300, n), (e + 300, n)])
    assert found.heights[JULY] == pytest.approx(snow_line.near(*place).heights[JULY], abs=2)
    assert found.credits == (snow_line.ATTRIBUTION,)


def test_the_ground_gets_whiter_as_it_rises_and_as_winter_comes():
    bands = HOTHAM.bands(2300)
    assert list(bands) == sorted(bands) and min(bands) > 1200
    for month in range(12):
        states = [bands[k][month] for k in bands]
        assert states == sorted(states)
    july = [states[JULY] for states in bands.values()]
    assert july[:3] == [snow.PATCHY, snow.BROKEN, snow.FULL] and set(july[3:]) <= {snow.FULL}
    assert all(states[JANUARY] == snow.BARE for states in bands.values())
    assert not HOTHAM.bands(1200) and not snow.Line((None,) * 12, 143.0).bands(3000)


def test_the_share_drawn_white_follows_the_curve():
    """Over a wide slope, wander and all, as much is drawn white at each height as was measured there."""
    rng = np.random.default_rng(3)
    x, z = rng.uniform(-6000, 6000, (2, 60_000))
    bands = HOTHAM.bands(2600)
    feet = np.array(sorted(bands))
    white = np.array([0.0, *(snow.SHARE.get(bands[k][JULY], 1.0) for k in feet)])
    for height in (1100, 1300, 1500, 1700, 1900):
        drawn = white[np.searchsorted(feet, height + snow.wander(x, z), side="right")].mean()
        assert drawn == pytest.approx(float(HOTHAM.share(height, JULY)), abs=0.07)


# -- the ground ----------------------------------------------------------------------------------------------------

def test_the_ground_a_car_drives_on_stays_the_same():
    slope = ground()
    parts = snow.split_ground(slope, 0.0, HOTHAM.bands(2300))
    assert len(parts) > 3
    assert faces(parts) == faces([slope]) and sum(len(m.triangles) for m in parts) == len(slope.triangles)
    for m in parts:
        m.validate()
        assert m.name.startswith("1GRASS_T000Z") and snow.base(m.material) == "terrain_alpine"
        assert not any(key in m.name.removeprefix("1GRASS") for key in ("ROAD", "GRASS", "GRAVEL", "SAND", "KERB", "PIT"))
    bare = next(m for m in parts if m.material == "terrain_alpine")
    assert bare.positions[:, 1].min() == 900 and bare.positions[:, 1].max() < 1700


def test_heights_are_above_the_datum_not_the_track_s_own_origin():
    low = ground(foot=0.0, rise=0.02)
    assert snow.split_ground(low, 0.0, HOTHAM.bands(2300)) == [low]
    assert all(m is not low for m in snow.split_ground(low, 1800.0, HOTHAM.bands(2300)))


def test_a_steep_face_sheds_its_snow_and_a_small_piece_stays_whole():
    bands = HOTHAM.bands(2300)
    cliff = ground(foot=1900.0, rise=2.0, size=10, cell=40.0)
    assert snow.split_ground(cliff, 0.0, bands) == [cliff]
    verge = ground("1GRASS_V003L", "grass", foot=1600.0, rise=1.0, size=4)  # 200 m, over two bands
    assert [len(m.triangles) for m in snow.split_ground(verge, 0.0, bands)] == [len(verge.triangles)]


def test_far_hills_are_cut_along_the_line_without_a_gap():
    hill = ground("FARGROUND_FAR_OPEN_0", far_ground.OPEN, foot=600.0, rise=0.2, size=8, cell=900.0)
    parts = snow.split_far(hill, 0.0, HOTHAM.bands(2300))
    assert len(parts) > 3

    def area(meshes):
        return sum(float(snow._facing(m)[2].sum()) for m in meshes)

    assert area(parts) == pytest.approx(area([hill]), rel=1e-5)
    # Every edge but the outline's is shared by two triangles, across the parts too: no crack along a cut.
    ends: dict[frozenset, int] = {}
    for m in parts:
        p = np.round(m.positions.astype(float), 2)
        for t in m.triangles:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                edge = frozenset((tuple(p[t[a]]), tuple(p[t[b]])))
                ends[edge] = ends.get(edge, 0) + 1
    outline = [e for e, n in ends.items() if n == 1]
    side = 8 * 900.0
    assert max(ends.values()) == 2
    assert all(any(all(q[k] == v for q in e) for k, v in ((0, 0.0), (0, side), (2, 0.0), (2, side))) for e in outline)
    for m in parts:  # and each keeps the hill's way up
        q = m.positions[m.triangles].astype(float)
        assert (np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])[:, 1] > 0).all()
        assert np.allclose(np.linalg.norm(m.normals, axis=1), 1, atol=1e-5)


def test_what_is_cleared_and_what_never_takes_snow():
    for material in ("terrain_street", "terrain_paved", "terrain_court", "road", "kerb", "footpath_concrete", "gravel",
                     far_ground.WATER, "wall_render_white"):
        assert snow.shares(material) is None
    assert snow.shares("grass") is snow.shares("terrain_forest") is snow.shares("terrain_gravel") is snow.SHARE
    roof = snow.Look("roof_red", (0, 1, 2, 3), snow.shares("roof_red"))
    assert [roof.file(s) for s in roof.states] == [None, None, None, snow.FULL_FILE]


# -- the look and the script ----------------------------------------------------------------------------------------

def test_a_snowy_texture_is_as_white_as_it_says_and_its_ground_as_bright_as_before():
    green = Image.new("RGB", (1024, 1024), (80, 120, 60))
    for share in snow.SHARE.values():
        a = np.asarray(snow.over(green, share), float)
        white = a.min(axis=2) > 180
        assert a.shape == (512, 512, 3) and white.mean() == pytest.approx(share, abs=0.04)
        shown = np.median(a[a[..., 1] < 125], axis=0)
        # Drawn with the snow's stronger light, it's within a tenth of what grass is without it, in sun or shade.
        for snowy, plain in ((snow.AMBIENT, 0.36), (snow.DIFFUSE, 0.44)):
            assert shown * snowy == pytest.approx(np.array([80, 120, 60]) * plain, rel=0.13)
    assert np.asarray(snow.full()).min() > 200


def _laid(tmp_path):
    s = scene(ground(), ground("1GRASS_V000L", "grass", foot=1900.0, size=4), ground("1ROAD_000", "terrain_street", foot=1900.0),
              ground("BUILDING_ROOF_RED", "roof_red", foot=1900.0, size=4),
              ground("FARGROUND_FAR_TREES_0", far_ground.TREES, foot=600.0, rise=0.2, size=8, cell=900.0))
    laid = winter.lay(HOTHAM, [s], MATERIAL_PROPS | {"far": far_ground.PROPERTIES[far_ground.TREES]})
    return s, laid, laid.write(None, tmp_path)


def test_the_script_names_materials_and_files_that_are_there(tmp_path):
    s, laid, name = _laid(tmp_path)
    text = (tmp_path / name).read_bytes().decode("ascii")
    assert "\r\n" in text and "\n" not in text.replace("\r\n", "")
    files = re.findall(r"^  '(\S+\.dds)',\r$", text, re.M)
    assert files and {p.name for p in (tmp_path / snow.FOLDER).iterdir()} == set(files)
    rows = {m: [int(k) for k in v.split(", ")] for m, v in re.findall(r"\['(\w+)'\] = \{ ([\d, ]+) \}", text)}
    copies = {m for m in s.materials if snow.base(m) != m}
    assert set(rows) == copies == {m.material for m in s.meshes if snow.base(m.material) != m.material}
    assert all(len(row) == 12 and not any(row[m] for m in (0, 1, 2, 3, 11)) and max(row) <= len(files) for row in rows.values())
    assert any(files[row[JULY] - 1] == "snow.dds" for name, row in rows.items() if name.startswith("roof_red"))
    assert {snow.base(m) for m in rows} == {"terrain_alpine", "grass", "roof_red", far_ground.TREES}  # not the street
    # CSP gives a day of the year without Weather FX too, but not the session's: it's asked for first.
    update = text[text.index("function script.update"):]
    assert "if not sim.isWeatherFXActive or not ac.isModuleActive(ac.CSPModuleID.WeatherFX) then return end" in update
    assert update.index("isWeatherFXActive") < update.index("dayOfYear")
    assert "day >= ENDS[month]" in update  # CSP's days start from 0
    for copy in copies:  # built as the ground they're copies of
        assert s.materials[copy].texture == s.materials[snow.base(copy)].texture


def test_patches_of_snow_lie_on_the_months_own_ground(tmp_path):
    straw, winter_green = "ground_tussock", "ground_tussock_green"
    months = (straw,) * 5 + (winter_green,) * 5 + (straw,) * 2
    s = scene(ground())
    laid = winter.lay(HOTHAM, [s], MATERIAL_PROPS, {"terrain_alpine": months})
    text = (tmp_path / laid.write(None, tmp_path)).read_text("ascii")
    files = re.findall(r"^  '(\S+)\.dds',$", text, re.M)
    assert {p.stem for p in (tmp_path / snow.FOLDER).iterdir()} == set(files)
    shown = {m: [files[int(k) - 1] if int(k) else None for k in v.split(", ")]
             for m, v in re.findall(r"\['(\w+)'\] = \{ ([\d, ]+) \}", text)}
    patchy = {f for row in shown.values() for f in row} - {None, snow.FULL_FILE}
    assert patchy and all(f == f"{months[m]}_{f[-1]}" for row in shown.values() for m, f in enumerate(row)
                          if f in patchy)
    assert any(f.startswith(winter_green) for f in patchy)


def test_low_country_is_left_as_it_was():
    s = scene(ground(foot=100.0), ground("1GRASS_V000L", "grass", foot=100.0, size=4))
    before, materials = list(s.meshes), dict(s.materials)
    assert winter.lay(HOTHAM, [s], MATERIAL_PROPS) is None and winter.lay(None, [s], MATERIAL_PROPS) is None
    assert all(a is b for a, b in zip(s.meshes, before, strict=True)) and s.materials == materials
    hut = scene(ground(foot=100.0), ground("1GRASS_K0", "terrain", foot=2000.0, size=2))  # a hectare isn't worth it
    assert winter.lay(HOTHAM, [hut], MATERIAL_PROPS) is None and len(hut.meshes) == 2


# -- what goes by a material's name ---------------------------------------------------------------------------------

def test_a_copy_is_treated_as_its_own_ground():
    names = ["grass", "grass_snow1460", "terrain", "terrain_moor", "terrain_moor_snow1260", "terrain_moor_snow1460",
             "terrain_street"]
    assert snow.with_copies(["terrain_moor", "grass"], names) == [
        "terrain_moor", "terrain_moor_snow1260", "terrain_moor_snow1460", "grass", "grass_snow1460"]
    assert snow.base("terrain_snow1460_tunnel") == "terrain_tunnel" and snow.base("terrain_snowy") == "terrain_snowy"
    for name in names:
        assert rain.kind(name) == rain.kind(snow.base(name)) is not None
    keys, sections = snow.grass_fx(grass.grass_fx(names), names)
    listed = {m for _, v in sections for m in v.get("MATERIALS", "").split(", ")}
    assert {"grass_snow1460", "terrain_moor_snow1260", "terrain_moor_snow1460"} <= listed
    assert snow.grass_fx(None, names) is None
    low = ["grass", "terrain", "terrain_moor"]
    assert snow.grass_fx(grass.grass_fx(low), low) == grass.grass_fx(low)


# -- trees ----------------------------------------------------------------------------------------------------------

def test_the_trees_up_high_are_whiter_in_winter():
    foot, months = snow.tree_line(HOTHAM)
    assert HOTHAM.heights[JULY] < foot < HOTHAM.heights[JULY] + 250 and [m for m, on in enumerate(months) if on] == [5, 6, 7]
    names = ["euc_young", "myrtle", "deciduous"]
    model = np.array([0] * 10 + [1] * 10)
    pos = np.zeros((20, 3))
    pos[:, 1] = [*np.linspace(foot - 60, foot + 200, 10), *np.linspace(foot - 200, foot + 60, 10)]
    snowy = snow.snowy_trees(HOTHAM, names, model, pos - [0, 500, 0], 500.0)
    assert snowy == ["euc_young"]
    lut = snow.tree_lut(months)
    x, y = zip(*lut)
    assert list(x) == sorted(set(x)) and x[0] == -1 and y[0] == 0
    by_day = [float(np.interp(d / 366, x, y)) for d in (1, 100, 140, 160, 200, 235, 250, 366)]
    assert by_day == [0, 0, 0, snow.TREE_WINTER, snow.TREE_WINTER, snow.TREE_WINTER, 0, 0]
    text = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t",
                                  tree_list="trees/trees.txt", tree_seasons=treefx.seasons(names, snowy, lut))
    trees = dict(validate.ini_sections(text))["TREES"]
    assert trees["SEASON_WINTER_0"] == treefx.WINTER and trees["SEASON_AUTUMN_0"] == treefx.AUTUMN
    assert [trees[f"SEASON_WINTER_{i}"] for i in (1, 2)] == ["myrtle.bin, 0", "deciduous.bin, 0"]
    assert text.index(f"NAME={treefx.WINTER}") < text.index("[TREES]")
    assert treefx.seasons(names, [], ()) == treefx.seasons(names)
