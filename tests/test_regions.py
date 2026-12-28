"""Which region, and which MGA zone, a route is built in."""

import pytest

from mapcreator.job import Waypoint
from mapcreator.regions import TASMANIA, OutOfArea, australia, job_region, mga_zone, region_for, same_region
from mapcreator.service.routing import check_region

HOBART = (147.33, -42.88)
TORQUAY = (144.33, -38.33)  # Great Ocean Road, MGA zone 55
LORNE = (143.98, -38.54)
APOLLO_BAY = (143.67, -38.76)  # zone 54
PERTH = (115.86, -31.95)


def wps(*points):
    return [Waypoint(lon=lon, lat=lat) for lon, lat in points]


@pytest.mark.parametrize(("lon", "zone"), [(113.0, 49), (115.86, 50), (138.6, 54), (144.0, 55), (147.3, 55),
                                           (151.2, 56), (153.6, 56)])
def test_mga_zone(lon, zone):
    assert mga_zone(lon) == zone


def test_tasmania_has_its_own_region_and_the_mainland_falls_back_by_zone():
    assert region_for(*HOBART) is TASMANIA
    assert region_for(*PERTH) is australia(50) and australia(50).epsg == 28350
    with pytest.raises(OutOfArea):
        region_for(166.45, -22.27)  # Nouméa


def test_a_route_can_cross_a_zone_boundary_and_takes_the_zone_of_its_mean_longitude():
    assert mga_zone(TORQUAY[0]) == 55 and mga_zone(APOLLO_BAY[0]) == 54
    assert same_region([TORQUAY, LORNE]) is australia(55)  # mean 144.16
    assert same_region([LORNE, APOLLO_BAY]) is australia(54)  # mean 143.83
    assert same_region([TORQUAY, LORNE, APOLLO_BAY]) is australia(54)  # mean 143.99


def test_tasmania_and_the_mainland_never_mix():
    with pytest.raises(OutOfArea, match="same region"):
        same_region([HOBART, TORQUAY])
    with pytest.raises(OutOfArea):
        same_region([])


def test_every_stage_and_the_router_agree_on_the_region():
    points = wps(TORQUAY, LORNE, APOLLO_BAY)
    assert job_region(points) is check_region(points) is australia(54)
    assert check_region(wps(HOBART, (147.42, -42.74))) is TASMANIA
    with pytest.raises(OutOfArea, match="same region"):
        check_region(wps(HOBART, TORQUAY))
    with pytest.raises(OutOfArea, match="Point 2 is outside"):
        check_region(wps(HOBART, (166.45, -22.27)))
    with pytest.raises(OutOfArea, match="same region"):
        check_region(wps(HOBART, (174.78, -41.29)))  # Wellington


def test_the_national_fallback_stops_where_its_elevation_data_does():
    with pytest.raises(OutOfArea):
        region_for(142.2, -9.4)  # Torres Strait, north of DEM-S
    with pytest.raises(OutOfArea):
        region_for(112.5, -25.0)  # west of DEM-S


def test_no_elevation_under_a_road_is_explained_to_the_user():
    from mapcreator.core.profile import NoElevation
    from mapcreator.service.worker import public_error

    assert public_error(NoElevation("there's no elevation data along this road")).startswith("There's no elevation")


def test_lonlat_is_put_on_the_gda94_grid_with_the_datum_shift():
    # GDA2020 (≈ WGS84 today) to GDA94 moves points about 1.5 m north-east-ish in Tasmania; a null
    # shift (EPSG:4326 straight to MGA) would leave the road that far off the DEM and theLIST layers.
    from pyproj import Transformer

    e, n = TASMANIA.to_xy().transform(147.33, -42.88)
    e0, n0 = Transformer.from_crs(4326, 28355, always_xy=True).transform(147.33, -42.88)
    assert 1.3 < ((e - e0) ** 2 + (n - n0) ** 2) ** 0.5 < 1.7
    lon, lat = TASMANIA.to_lonlat().transform(e, n)
    assert abs(lon - 147.33) < 1e-9 and abs(lat + 42.88) < 1e-9


def test_a_wgs84_raster_is_reached_with_the_same_datum_shift(tmp_path):
    import numpy as np
    import rasterio
    from pyproj import Transformer
    from rasterio.transform import from_origin

    from mapcreator.providers.base import LONLAT_CRS
    from mapcreator.providers.raster import BlockRaster

    path = tmp_path / "wgs84.tif"
    with rasterio.open(path, "w", driver="GTiff", width=16, height=16, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(147.0, -42.0, 0.01, 0.01)) as ds:
        ds.write(np.zeros((1, 16, 16), dtype="float32"))
    r = BlockRaster(str(path), tmp_path / "cache", region_epsg=28355)
    e, n = 526950.0, 5252458.0
    assert r.to_raster.transform(e, n) == pytest.approx(
        Transformer.from_crs(28355, LONLAT_CRS, always_xy=True).transform(e, n), abs=1e-9)


def test_tasmania_s_elevation_is_the_statewide_dem_unless_a_lidar_projects_folder_is_set(tmp_path):
    """`tas_lidar_projects` empty (the default, and production's until the 1 m mirror is in place): the statewide DEM,
    as before. Set: the most accurate source per place over it (`providers.tas_list.elevation`)."""
    from dataclasses import replace

    import numpy as np
    import rasterio
    from rasterio.transform import from_origin

    from mapcreator import config
    from mapcreator.providers.tas_list.dem import TasDem
    from mapcreator.providers.tas_list.elevation import TasElevation

    statewide = tmp_path / "dem.tif"
    with rasterio.open(statewide, "w", driver="GTiff", width=16, height=16, count=1, dtype="float32",
                       crs="EPSG:28355", transform=from_origin(500000.0, 5251000.0, 2.0, 2.0)) as ds:
        ds.write(np.zeros((1, 16, 16), dtype="float32"))
    folder = tmp_path / "lidar" / "Kingborough 2022"
    folder.mkdir(parents=True)
    with rasterio.open(folder / "t.tif", "w", driver="GTiff", width=8, height=8, count=1, dtype="float32",
                       crs="EPSG:28355", transform=from_origin(500000.0, 5251000.0, 1.0, 1.0)) as ds:
        ds.write(np.ones((1, 8, 8), dtype="float32"))
    settings = replace(config.load(), cache_dir=tmp_path / "cache", tas_dem_source=str(statewide),
                       tas_lidar_projects="")
    plain = TASMANIA.elevation(settings)
    assert type(plain) is TasDem
    wrapped = TASMANIA.elevation(replace(settings, tas_lidar_projects=str(tmp_path / "lidar")))
    assert isinstance(wrapped, TasElevation) and isinstance(wrapped.base, TasDem)
    assert [p.name for p in wrapped.projects] == ["Kingborough 2022"]
    with pytest.raises(FileNotFoundError):  # set but wrong: the build fails, it doesn't quietly drop the setting
        TASMANIA.elevation(replace(settings, tas_lidar_projects=str(tmp_path / "nowhere")))


def test_the_lidar_projects_setting_reads_its_environment_variable(monkeypatch):
    from mapcreator import config

    monkeypatch.setattr(config, "_file_settings", lambda: {})
    monkeypatch.setenv("MAPCREATOR_TAS_LIDAR", " D:/mirror/tas-lidar ")
    assert config.load().tas_lidar_projects == "D:/mirror/tas-lidar"
    monkeypatch.delenv("MAPCREATOR_TAS_LIDAR")
    assert config.load().tas_lidar_projects == ""


def test_a_remote_rasters_header_is_kept_with_its_tiles(tmp_path):
    """The second build asks nobody. A file on this machine is opened each time: it's quick, and it may be replaced."""
    import numpy as np
    import rasterio
    from rasterio.shutil import delete
    from rasterio.transform import from_origin

    from mapcreator.providers.raster import BlockRaster

    def write(path):
        with rasterio.open(path, "w", driver="GTiff", width=40, height=30, count=1, dtype="float32", crs="EPSG:28355",
                           nodata=-9999, transform=from_origin(500000.1, 5251000.7, 2.5, 2.5)) as ds:
            ds.write(np.arange(1200, dtype="float32").reshape(1, 30, 40))
        return str(path)

    line, at = [(500020, 5250940), (500080, 5250990)], ([500033.3, 500061.0], [5250951.0, 5250972.2])
    remote = write("/vsimem/remote.tif")
    first = BlockRaster(remote, tmp_path / "cache", region_epsg=28355)
    first.load_corridor(line, 30.0)
    delete(remote)
    again = BlockRaster(remote, tmp_path / "cache", region_epsg=28355)
    again.load_corridor(line, 30.0)
    assert np.isfinite(first.sample(*at)).all() and np.array_equal(again.sample(*at), first.sample(*at))
    assert again.nodata == first.nodata == -9999
    local = tmp_path / "local.tif"
    BlockRaster(write(local), tmp_path / "cache", region_epsg=28355)
    local.unlink()
    with pytest.raises(rasterio.errors.RasterioIOError):
        BlockRaster(str(local), tmp_path / "cache", region_epsg=28355)
