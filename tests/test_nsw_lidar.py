"""NSW's 1 m LiDAR for Mount Panorama: which roads it answers, what fills around it, its credit, and laying out ELVIS's zips."""

import importlib.util
import json
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pyproj import Transformer
from rasterio.transform import from_origin

from mapcreator import config
from mapcreator.providers.base import Attribution
from mapcreator.providers.ga.dem_5m import NationalElevation, fine_sources
from mapcreator.providers.nsw import lidar_1m

EPSG = 28355
CREDIT = "© Spatial Services, a business unit of the Department of Customer Service, NSW, 15/04/2026"


class Everywhere:
    """A coarser DEM at one height, as NSW's 5 m or DEM-S would stand in for."""

    def __init__(self, z, name="five", resolution_m=5.0):
        self.z, self.name, self.resolution_m = z, name, resolution_m
        self.attribution = Attribution(dataset=name, holder="h", licence="l", licence_url="u")

    def covers(self, *box):
        return True

    def load_corridor(self, line_xy, buffer_m):
        return 1

    def sample(self, x, y):
        return np.full(np.shape(x), float(self.z))


def tile(path: Path, *, hole=False):
    """300 m of ground at 700 m, on NSW's own grid (GDA2020 / MGA zone 55)."""
    z = np.full((300, 300), 700.0, dtype="float32")
    if hole:
        z[140:160, 140:160] = -999999.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=300, height=300, count=1, dtype="float32", crs="EPSG:7855",
                       transform=from_origin(737000, 6296300, 1, 1), nodata=-999999.0) as ds:
        ds.write(z, 1)
    return path


@pytest.fixture
def root(tmp_path):
    tile(tmp_path / "nsw" / "Bathurst_202302" / "Bathurst_202302_LID1_AHD_1m_1km_55_7376296.tif", hole=True)
    (tmp_path / "nsw" / "Bathurst_202302" / "source.json").write_text('{"extracted": "2026-12-26"}')
    return tmp_path / "nsw"


def line(e0, e1, n=6296100.0):
    """A road given on the tiles' own grid, in the region's."""
    x, y = Transformer.from_crs(7855, EPSG, always_xy=True).transform(np.linspace(e0, e1, 100), np.full(100, n))
    return np.column_stack([x, y])


def national(root, tmp_path):
    five = Everywhere(650)
    return NationalElevation(tmp_path / "cache", EPSG, coarse=Everywhere(600, "thirty", 30.0),
                             fines=[*lidar_1m.sources(str(root), tmp_path / "cache", EPSG, beyond=five), five])


def test_a_road_inside_the_tiles_is_built_on_them_and_the_5_m_dem_is_the_ground_beyond(root, tmp_path):
    dem, xy = national(root, tmp_path), line(737050, 737250)
    dem.load_corridor(xy, 800)
    assert dem.resolution_m == 1.0
    assert dem.sample(*xy.T) == pytest.approx(700)
    assert dem.sample(*line(737400, 737500).T) == pytest.approx(650)  # beyond the tiles: not DEM-S's 600
    assert dem.sample(*line(737148, 737152, 6296150).T) == pytest.approx(650)  # in the hole
    lidar, five, coarse = dem.attributions
    assert lidar.holder == f"{CREDIT}, data extracted 2026-12-26" and lidar.licence == "CC BY 4.0"
    assert (five.dataset, coarse.dataset[:8]) == ("five", "1 second")


def test_the_road_is_looked_for_in_the_tiles_own_heights_alone(root, tmp_path):
    dem, xy = national(root, tmp_path), line(737050, 737250)
    assert not dem.lidar_mask(xy).any()  # nothing chosen yet
    dem.load_corridor(xy, 800)
    hole = line(737148, 737152, 6296150)
    assert dem.lidar_mask(xy).all() and not dem.lidar_mask(hole).any()
    assert dem.sample_own(*xy.T) == pytest.approx(700) and np.isnan(dem.sample_own(*hole.T)).all()
    assert dem.sample_own(hole[:, :1], hole[:, 1:]).shape == (100, 1)


def test_a_road_that_leaves_the_tiles_never_takes_them(root, tmp_path):
    dem, xy = national(root, tmp_path), line(737050, 737301)
    dem.load_corridor(xy, 50)
    assert dem.resolution_m == 5.0 and dem.sample(*xy.T) == pytest.approx(650)
    assert [a.dataset for a in dem.attributions][0] == "five"


def test_only_the_surveys_listed_are_read(root):
    tile(root / "Oberon_202401" / "Oberon_202401_LID1_AHD_1m_1km_55_7376296.tif")
    assert [s.name for s in lidar_1m.sources(str(root), root / "c", EPSG, beyond=None)] == ["nsw_lidar_bathurst_202302"]


@pytest.mark.parametrize("fault, says", [
    ("no date", "when the tiles were extracted"), ("no tiles", "no GeoTIFF"), ("empty", "isn't there"),
    ("nowhere", "isn't there")])
def test_a_folder_that_cant_be_used_is_a_warning_and_the_circuit_is_built_as_without_it(
        fault, says, root, tmp_path, caplog):
    survey = root / "Bathurst_202302"
    if fault == "no date":  # the licence wants it in the credit
        (survey / "source.json").write_text("{}")
    elif fault == "no tiles":
        next(survey.glob("*.tif")).unlink()
    else:
        root = tmp_path / fault
        if fault == "empty":  # what Docker makes of a mount whose folder isn't there
            root.mkdir()
    dem, xy = national(root, tmp_path), line(737050, 737130)
    dem.load_corridor(xy, 50)
    assert dem.resolution_m == 5.0 and dem.sample(*xy.T) == pytest.approx(650)
    assert says in caplog.text and "building without it" in caplog.text


def test_the_setting_puts_them_first_and_empty_leaves_them_out(root, tmp_path, monkeypatch):
    names = [f.name for f in fine_sources(tmp_path, EPSG, nsw_lidar=str(root))]
    assert names[:2] == ["nsw_lidar_bathurst_202302", "ga_dem_5m"]
    assert [f.name for f in fine_sources(tmp_path, EPSG)] == names[1:]
    monkeypatch.setattr(config, "_file_settings", lambda: {})
    monkeypatch.setenv("MAPCREATOR_NSW_LIDAR", str(root))
    settings = replace(config.load(), cache_dir=tmp_path)
    assert settings.nsw_lidar == str(root)
    from mapcreator.providers.ga import dem_s
    from mapcreator.regions import australia

    monkeypatch.setattr(dem_s, "GaDemS", lambda *a: Everywhere(600))
    assert australia(55).elevation(settings).fines[0].name == "nsw_lidar_bathurst_202302"


def test_elvis_s_zips_are_laid_out_with_the_day_they_were_packed(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "mirror_nsw_lidar", Path(__file__).parent.parent / "scripts" / "mirror_nsw_lidar.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    source = tile(tmp_path / "t.tif").read_bytes()
    dem = "NSW Government - Spatial Services/DEM/1 Metre/"
    zips = []
    for day, names in ((27, ["Bathurst_202302_LID1_AHD_1m_1km_55_7376296.tif", "Oberon_202401_LID1_AHD_1m_1km_55_1.tif"]),
                       (26, ["../../Bathurst_202302_LID1_AHD_1m_1km_55_7386296.tif", "Bathurst_202302_55_Elevation_Metadata.html"])):
        zips.append(tmp_path / f"{day}.zip")
        with zipfile.ZipFile(zips[-1], "w") as z:
            for n in names:
                z.writestr(zipfile.ZipInfo(dem + n, (2026, 12, day, 9, 20, 0)), source)
    assert script.lay_out(tmp_path / "out", zips) == {"Bathurst_202302": 2}
    folder = tmp_path / "out" / "Bathurst_202302"
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["Bathurst_202302"]
    assert sorted(p.name for p in folder.iterdir()) == [
        "Bathurst_202302_55_Elevation_Metadata.html", "Bathurst_202302_LID1_AHD_1m_1km_55_7376296.tif",
        "Bathurst_202302_LID1_AHD_1m_1km_55_7386296.tif", "source.json"]
    assert (folder / "Bathurst_202302_LID1_AHD_1m_1km_55_7376296.tif").read_bytes() == source
    assert json.loads((folder / "source.json").read_text()) == {"extracted": "2026-12-26"}
