"""Queensland's and the ACT's 1 m LiDAR surveys: which roads take them, how they meet, their credits, and ELVIS's zips."""

import importlib.util
import os
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from mapcreator import config
from mapcreator.providers import cache, lidar_surveys
from mapcreator.providers.base import Attribution
from mapcreator.providers.ga.dem_5m import NationalElevation, fine_sources

EPSG = 28356
EAST, NORTH = 530000, 6890000  # the Gold Coast's hinterland


class Everywhere:
    """A coarser DEM at one height, as GA's 5 m or DEM-S would stand in for."""

    def __init__(self, z, name="five", resolution_m=5.0):
        self.z, self.name, self.resolution_m = z, name, resolution_m
        self.attribution = Attribution(dataset=name, holder="h", licence="l", licence_url="u")

    def covers(self, *box):
        return True

    def load_corridor(self, line_xy, buffer_m):
        return 1

    def sample(self, x, y):
        return np.full(np.shape(x), float(self.z))


def tile(folder: Path, east: int, z: float, *, epsg=EPSG, north=NORTH, hole=None):
    """300 m of ground at one height, `hole` columns of it with no data."""
    a = np.full((300, 300), z, dtype="float32")
    if hole:
        a[:, hole] = -9999.0
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{folder.name}_SW_{east}_{north}_1K_DEM_1m.tif"
    with rasterio.open(path, "w", driver="GTiff", width=300, height=300, count=1, dtype="float32",
                       crs=f"EPSG:{epsg}", transform=from_origin(east, north + 300, 1, 1), nodata=-9999.0) as ds:
        ds.write(a, 1)
    return path


@pytest.fixture
def root(tmp_path):
    """The Gold Coast's survey over the first 300 m, Scenic Rim's from 200 m to 500 m, half a metre higher."""
    tile(tmp_path / "s" / "GoldCoast_2014_LGA", EAST, 100.0)
    tile(tmp_path / "s" / "ScenicRim_2011_LGA", EAST + 200, 100.5)
    return tmp_path / "s"


def line(e0, e1, n=NORTH + 150):
    return np.column_stack([np.linspace(e0, e1, 200), np.full(200, float(n))])


def national(root, tmp_path):
    five = Everywhere(90)
    return NationalElevation(tmp_path / "cache", EPSG, coarse=Everywhere(80, "thirty", 30.0), fines=[
        *lidar_surveys.sources(str(root), tmp_path / "cache", EPSG, beyond={"qld": five, "act": five}), five])


def test_a_road_across_two_surveys_is_built_on_both_with_no_step_between_them(root, tmp_path):
    dem, xy = national(root, tmp_path), line(EAST + 50, EAST + 450)
    dem.load_corridor(xy, 60)
    z = dem.sample(*xy.T)
    assert dem.resolution_m == 1.0
    assert z[0] == pytest.approx(100.0) and z[-1] == pytest.approx(100.5)
    assert np.abs(np.diff(z)).max() < 0.05  # half a metre over 40 m, at 2 m a point
    assert dem.sample(np.array([EAST + 900.0]), np.array([NORTH + 150.0])) == pytest.approx(90)  # not DEM-S's 80
    assert [a.dataset for a in dem.attributions][:3] == [
        "Queensland LiDAR Data, South East Queensland 2014 (1 m DEM)",
        "Queensland LiDAR Data, Scenic Rim 2011 (1 m DEM)", "five"]
    assert dem.attributions[0].holder == "© The State of Queensland 2025"


def test_a_road_the_surveys_dont_hold_stays_on_the_5_m_dem_even_inside_their_tiles(root, tmp_path):
    out = line(EAST + 50, EAST + 700)
    dem = national(root, tmp_path)
    dem.load_corridor(out, 60)
    assert dem.resolution_m == 5.0 and dem.sample(*out.T) == pytest.approx(90)
    tile(root / "Cairns_2010_Prj", 350000, 20.0, epsg=28355, north=8100000, hole=slice(100, 200))
    five = Everywhere(9)
    north = NationalElevation(tmp_path / "cache", 28355, coarse=Everywhere(8, "thirty", 30.0), fines=[
        *lidar_surveys.sources(str(root), tmp_path / "cache", 28355, beyond={"qld": five, "act": five}), five])
    xy = line(350010, 350290, 8100150)
    north.load_corridor(xy, 60)
    assert north.resolution_m == 5.0 and north.sample(*xy.T) == pytest.approx(9)


def test_a_survey_ordered_later_makes_a_road_decide_again(root, tmp_path):
    xy = line(EAST + 50, EAST + 700)
    national(root, tmp_path).load_corridor(xy, 60)
    tile(root / "ScenicRim_2011_LGA", EAST + 500, 100.5)
    dem = national(root, tmp_path)
    dem.load_corridor(xy, 60)
    assert dem.resolution_m == 1.0


def test_a_survey_on_the_newer_datum_is_put_on_the_builds_grid(tmp_path):
    tile(tmp_path / "s" / "ACT2020_DEM", 680000, 600.0, epsg=7855, north=6085000)
    src, = lidar_surveys.sources(str(tmp_path / "s"), tmp_path / "c", 28355, beyond={"act": Everywhere(90)})
    x, y = Transformer.from_crs(7855, 28355, always_xy=True).transform(np.linspace(680100, 680200, 50),
                                                                      np.full(50, 6085150.0))
    src.load_corridor(np.column_stack([x, y]), 30)
    assert src.sample(x, y) == pytest.approx(600)
    assert src.attributions[0].holder == "© Australian Capital Territory and Aerometrex Limited"


def test_only_the_surveys_listed_are_read(tmp_path):
    names = [s.folder for s in lidar_surveys.SURVEYS]
    closed = ("Moreton_Bay_2023_LGA", "Somerset_2023_LGA", "Toowoomba_2023_LGA", "Scenic_Rim_2023_LGA",
              "Toowoomba_Cooby_2020_Prj", "Townsville_2025")
    assert len(set(names)) == len(names) and not any(c.startswith(n) for c in closed for n in names)
    tile(tmp_path / "t" / "Toowoomba_2023_LGA", EAST, 1.0)
    assert lidar_surveys.sources(str(tmp_path / "t"), tmp_path / "c", EPSG, beyond={"qld": None}) == []
    assert lidar_surveys.sources("", tmp_path / "c", EPSG, beyond={"qld": None}) == []


@pytest.mark.parametrize("wrong", ["nowhere", "empty", "a_file"])
def test_a_wrong_folder_is_a_warning_and_the_road_is_built_as_without_it(wrong, tmp_path, caplog):
    (tmp_path / "empty").mkdir()  # what Docker makes of a mount whose folder isn't there
    (tmp_path / "a_file").write_text("x")
    dem, xy = national(tmp_path / wrong, tmp_path), line(EAST + 50, EAST + 450)
    dem.load_corridor(xy, 60)
    assert dem.resolution_m == 5.0 and dem.sample(*xy.T) == pytest.approx(90)
    assert "building without it" in caplog.text and wrong in caplog.text


def test_a_survey_that_cant_be_read_leaves_the_others(root, tmp_path, caplog):
    (root / "Ipswich_2019_LGA").mkdir()  # no tiles
    bad = root / "Brisbane_2019_Prj"
    bad.mkdir()
    (bad / "Brisbane_2019_Prj_SW_1_1_1K_DEM_1m.tif").write_bytes(b"not a tile")
    dem, xy = national(root, tmp_path), line(EAST + 50, EAST + 450)
    dem.load_corridor(xy, 60)
    assert dem.resolution_m == 1.0
    assert "Ipswich_2019_LGA can't be read" in caplog.text and "Brisbane_2019_Prj can't be read" in caplog.text


def test_a_tile_cut_short_leaves_the_road_on_the_5_m_dem(root, tmp_path):
    for path in root.rglob("*.tif"):
        path.write_bytes(path.read_bytes()[:20_000])  # it still opens
    dem, xy = national(root, tmp_path), line(EAST + 50, EAST + 450)
    dem.load_corridor(xy, 60)
    assert dem.resolution_m == 5.0 and dem.sample(*xy.T) == pytest.approx(90)


def test_what_is_kept_of_the_tiles_is_capped_and_read_again(root, tmp_path, monkeypatch):
    kept, xy = tmp_path / "cache" / lidar_surveys.CACHE, line(EAST + 50, EAST + 450)
    dem = national(root, tmp_path)
    dem.load_corridor(xy, 60)
    before, blocks = dem.sample(*xy.T), list(kept.rglob("*.npy"))
    one = blocks[0].stat().st_size
    assert len(blocks) > 2
    monkeypatch.setattr(lidar_surveys, "MOST_KEPT", 2 * one)
    again = national(root, tmp_path)
    again.load_corridor(xy, 60)
    assert len(list(kept.rglob("*.npy"))) == 2 and np.array_equal(again.sample(*xy.T), before)
    monkeypatch.setattr(lidar_surveys, "LEAVE_FREE", 10**18)  # a disk with no room to spare
    last = national(root, tmp_path)
    last.load_corridor(xy, 60)
    assert not list(kept.rglob("*.npy")) and np.array_equal(last.sample(*xy.T), before)


def test_trimming_takes_the_oldest_and_leaves_a_file_being_written(tmp_path):
    for i, name in enumerate(("a.npy", "b.npy", "c.npy", ".d.npy")):
        (tmp_path / name).write_bytes(b"x" * 100)
        if name[0] != ".":
            os.utime(tmp_path / name, (1000 + i, 1000 + i))
    (tmp_path / "scan.json").write_text("{}")
    assert cache.trim(tmp_path, most=200, leave_free=0) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == [".d.npy", "b.npy", "c.npy", "scan.json"]


def test_the_setting_puts_them_first_and_empty_leaves_them_out(root, tmp_path, monkeypatch):
    names = [f.name for f in fine_sources(tmp_path, EPSG, lidar_surveys=str(root))]
    assert names[0].startswith("lidar_surveys_qld_") and names[1] == "ga_dem_5m"
    assert [f.name for f in fine_sources(tmp_path, EPSG)] == names[1:]
    monkeypatch.setattr(config, "_file_settings", lambda: {})
    monkeypatch.setenv("MAPCREATOR_LIDAR_SURVEYS", str(root))
    settings = replace(config.load(), cache_dir=tmp_path)
    from mapcreator.providers.ga import dem_s
    from mapcreator.regions import australia

    monkeypatch.setattr(dem_s, "GaDemS", lambda *a: Everywhere(80))
    assert australia(56).elevation(settings).fines[0].name == names[0]


def test_elvis_s_zips_are_laid_out_by_survey(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "mirror_lidar_surveys", Path(__file__).parent.parent / "scripts" / "mirror_lidar_surveys.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    dem = "QLD Government/DEM/1 Metre/"
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        for n in ("GoldCoast_2014_LGA_SW_530000_6890000_1K_DEM_1m.tif", "Toowoomba_2023_LGA_SW_1_1_1K_DEM_1m.tif",
                  "../../ACT2020_DEM_6776080_55_01_001.tif", "GoldCoast_2014_LGA_1K_DEM_1m.xml"):
            z.writestr(dem + n, b"tile")
    assert script.lay_out(tmp_path / "out", [tmp_path / "a.zip"]) == {"GoldCoast_2014_LGA": 1, "ACT2020_DEM": 1}
    assert sorted(p.relative_to(tmp_path / "out").as_posix() for p in (tmp_path / "out").rglob("*.*")) == [
        "ACT2020_DEM/ACT2020_DEM_6776080_55_01_001.tif",
        "GoldCoast_2014_LGA/GoldCoast_2014_LGA_SW_530000_6890000_1K_DEM_1m.tif"]
