"""GA's 5 m LiDAR DEM over WCS, and the national fallback's choice between it and DEM-S."""

import os
import time

import numpy as np
import pytest
from pyproj import Transformer

from mapcreator.providers import tiled
from mapcreator.providers.ga import dem_5m
from mapcreator.providers.ga.dem_5m import Ga5mDem, NationalElevation

EPSG = 28355


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(tiled, "RETRY_WAIT_S", 0.0)


TO_LL = Transformer.from_crs(EPSG, dem_5m.CRS, always_xy=True)
TO_XY = Transformer.from_crs(dem_5m.CRS, EPSG, always_xy=True)


def plane(lon, lat):
    return 100.0 + 1000.0 * (lon - 147.0) + 500.0 * (lat + 42.0)


def cells(bbox, size):
    """The middles of a box's cells, rows north to south."""
    w, s, e, n = bbox
    at = (np.arange(size) + 0.5) / size
    return np.meshgrid(w + at * (e - w), n - at * (n - s))


def fake_service(no_lidar_east_of: float | None = None, calls: list | None = None):
    """Tiles of a plane (exact under bilinear sampling), with NaN where there's 'no LiDAR'."""

    def fetch(bbox, size):
        if calls is not None:
            calls.append(bbox)
        lo, la = cells(bbox, size)
        a = plane(lo, la).astype(np.float32)
        if no_lidar_east_of is not None:
            a[lo > no_lidar_east_of] = np.nan
        return a

    return fetch


def road(lon0, lat0, lon1, lat1, n=400):
    x0, y0 = TO_XY.transform(lon0, lat0)
    x1, y1 = TO_XY.transform(lon1, lat1)
    return np.column_stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)])


def test_tiles_are_stitched_and_sampled_exactly(tmp_path):
    calls = []
    dem = Ga5mDem(tmp_path, EPSG, fetch=fake_service(calls=calls))
    xy = road(147.015, -42.815, 147.065, -42.785)  # crosses several tiles both ways
    loaded = dem.load_corridor(xy, 300.0)
    assert loaded == len(calls) > 4
    lon, lat = TO_LL.transform(xy[:, 0], xy[:, 1])
    assert dem.sample(xy[:, 0], xy[:, 1]) == pytest.approx(plane(lon, lat), abs=1e-3)
    # Any array shape, as the track stage samples a grid for its preview image.
    grid_x, grid_y = np.meshgrid(xy[::40, 0], xy[::40, 1])
    glon, glat = TO_LL.transform(grid_x, grid_y)
    got = dem.sample(grid_x, grid_y)
    assert got.shape == grid_x.shape
    assert got[np.isfinite(got)] == pytest.approx(plane(glon, glat)[np.isfinite(got)], abs=1e-3)
    # A second build reads the cached tiles without asking the service.
    again = Ga5mDem(tmp_path, EPSG, fetch=lambda *a: pytest.fail("fetched a cached tile"))
    again.load_corridor(xy, 300.0)
    assert again.sample(xy[:, 0], xy[:, 1]) == pytest.approx(plane(lon, lat), abs=1e-3)


def test_the_service_is_asked_for_whole_cells_of_its_own(tmp_path):
    """It gives the nearest cell's height: on a grid of our own a hillside came back in steps, some cells twice."""
    left, top = dem_5m.CORNER
    wide, high = dem_5m.CELL_DEG

    def service(bbox, size):
        lo, la = cells(bbox, size)
        i, j = np.floor((lo - left) / wide), np.floor((top - la) / high)  # the cell that holds each middle
        return plane(left + (i + 0.5) * wide, top - (j + 0.5) * high).astype(np.float32)

    dem = Ga5mDem(tmp_path, EPSG, fetch=service)
    xy = road(147.015, -42.815, 147.065, -42.785)
    dem.load_corridor(xy, 50.0)
    assert dem.sample(*xy.T) == pytest.approx(plane(*TO_LL.transform(*xy.T)), abs=1e-3)


@pytest.mark.parametrize("lon, lat, shift", [
    (150.3, -33.7, dem_5m.SHIFT_SOUTH_EAST),  # the Blue Mountains
    (143.6, -38.7, dem_5m.SHIFT_SOUTH_EAST),  # the Great Ocean Road
    (138.7, -35.0, dem_5m.SHIFT_SOUTH_EAST),  # the Adelaide Hills
    (152.9, -27.4, dem_5m.SHIFT_QUEENSLAND),
    (145.7, -16.9, dem_5m.SHIFT_NORTH_QUEENSLAND),  # Cairns
    (150.4, -23.3, (0.15, 1.4)),  # Rockhampton, half way between
    (116.0, -32.0, (0.0, 0.0)),  # Perth
    (130.9, -12.5, (0.0, 0.0)),  # Darwin, not measured
    (147.3, -42.9, (0.0, 0.0)),  # Hobart, which doesn't use it
])
def test_the_service_s_ground_is_put_back_where_it_is_by_state(tmp_path, lon, lat, shift):
    """The service shows a hill `shift` metres from where it stands: a road there reads the hill's own height."""
    epsg = 28300 + int((lon + 180) // 6 + 1)
    to_xy = Transformer.from_crs(dem_5m.CRS, epsg, always_xy=True)
    x0, y0 = to_xy.transform(lon, lat)

    def hill(x, y):
        return 300.0 + 0.4 * (x - x0) - 0.3 * (y - y0)

    def service(bbox, size):
        x, y = to_xy.transform(*cells(bbox, size))
        return hill(np.asarray(x) - shift[0], np.asarray(y) - shift[1]).astype(np.float32)

    dem = Ga5mDem(tmp_path, epsg, fetch=service)
    xy = np.column_stack([np.linspace(x0 - 200, x0 + 200, 50), np.full(50, y0)])
    dem.load_corridor(xy, 50.0)
    assert dem.sample(*xy.T) == pytest.approx(hill(*xy.T), abs=0.01)
    assert dem.sample(*(xy + [0.0, 50.0]).T) == pytest.approx(hill(*(xy + [0.0, 50.0]).T), abs=0.01)


def test_a_road_over_a_border_takes_one_shift_throughout():
    lat = np.linspace(-28.6, -27.9, 100)  # the Pacific Motorway, mostly in NSW, then mostly in Queensland
    assert dem_5m.shift_at(np.full(100, 153.4), lat) == dem_5m.SHIFT_SOUTH_EAST
    assert dem_5m.shift_at(np.full(100, 153.4), lat + 0.4) == dem_5m.SHIFT_QUEENSLAND


class FakeCoarse:
    resolution_m = 30.0

    def load_corridor(self, line_xy, buffer_m):
        return 1

    def sample(self, x, y):
        return np.full(np.shape(x), 50.0)


def national(tmp_path, fetch):
    return NationalElevation(tmp_path, EPSG, fine=Ga5mDem(tmp_path, EPSG, fetch=fetch), coarse=FakeCoarse())


def test_a_road_fully_under_lidar_uses_the_5m_dem(tmp_path):
    dem = national(tmp_path, fake_service())
    xy = road(147.015, -42.815, 147.035, -42.805)
    dem.load_corridor(xy, 300.0)
    assert dem.use_fine and dem.resolution_m == 5.0 and dem.coverage == 1.0
    assert dem_5m.ATTRIBUTION in dem.attributions
    lon, lat = TO_LL.transform(xy[:, 0], xy[:, 1])
    assert dem.sample(xy[:, 0], xy[:, 1]) == pytest.approx(plane(lon, lat), abs=1e-3)


def test_a_road_leaving_the_lidar_uses_dem_s_throughout(tmp_path):
    dem = national(tmp_path, fake_service(no_lidar_east_of=147.025))
    xy = road(147.015, -42.815, 147.035, -42.805)
    dem.load_corridor(xy, 300.0)
    assert not dem.use_fine and dem.resolution_m == 30.0 and 0.3 < dem.coverage < 0.7
    assert dem_5m.ATTRIBUTION not in dem.attributions
    assert (dem.sample(xy[:, 0], xy[:, 1]) == 50.0).all()  # no step where the LiDAR ends


def test_every_stage_of_a_build_makes_the_same_choice(tmp_path):
    xy = road(147.015, -42.815, 147.035, -42.805)
    national(tmp_path, fake_service()).load_corridor(xy, 300.0)  # the profile stage decides
    # A later stage, with the service now down and a wider corridor needing new tiles: it must not
    # quietly switch to DEM-S for the rest of the build.
    def down(*a):
        raise OSError("service unavailable")

    with pytest.raises(OSError):
        national(tmp_path, down).load_corridor(xy, 2000.0)
    later = national(tmp_path, down)
    later.load_corridor(xy, 300.0)  # the same corridor is all cached: fine
    assert later.use_fine


def test_the_service_being_down_means_dem_s_not_a_failed_build(tmp_path):
    def down(*a):
        raise OSError("service unavailable")

    dem = national(tmp_path, down)
    xy = road(147.015, -42.815, 147.035, -42.805)
    dem.load_corridor(xy, 300.0)
    assert not dem.use_fine and (dem.sample(xy[:, 0], xy[:, 1]) == 50.0).all()


def test_a_road_built_while_the_service_was_down_gets_its_lidar_when_built_again(tmp_path):
    def down(*a):
        raise OSError("service unavailable")

    xy = road(147.015, -42.815, 147.035, -42.805)
    national(tmp_path, down).load_corridor(xy, 300.0)
    same_build = national(tmp_path, fake_service())
    same_build.load_corridor(xy, 300.0)
    assert not same_build.use_fine  # the service is back, but this build began on DEM-S and ends on it

    (decision,) = (tmp_path / "ga_dem_5m" / "decisions").glob("*.json")
    nearly = time.time() - dem_5m.OUTAGE_S + 60
    os.utime(decision, (nearly, nearly))
    national(tmp_path, fake_service()).load_corridor(xy, 300.0)
    assert decision.stat().st_mtime > nearly + 60  # read by a build, which must find it to its end

    earlier = time.time() - dem_5m.OUTAGE_S - 60
    os.utime(decision, (earlier, earlier))
    again = national(tmp_path, fake_service())
    again.load_corridor(xy, 300.0)
    assert again.use_fine
    os.utime(decision, (earlier, earlier))
    later_stage = national(tmp_path, fake_service(no_lidar_east_of=146.0))
    later_stage.load_corridor(xy, 300.0)
    assert later_stage.use_fine  # a choice made with every source answering is kept however old it is


def test_a_choice_made_during_an_outage_outlives_the_longest_build():
    from mapcreator.service.worker import BUILD_TIMEOUT_S

    assert dem_5m.OUTAGE_S > BUILD_TIMEOUT_S


# -- several fine sources, ranked ------------------------------------------------------

def metric_service(no_data_east_of: float | None = None):
    """A 1 m source on an MGA grid (metres, not degrees): a plane in easting and northing."""

    def fetch(bbox, size):
        w, s, e, n = bbox
        res = (e - w) / size
        x = w + (np.arange(size) + 0.5) * res
        y = n - (np.arange(size) + 0.5) * res
        gx, gy = np.meshgrid(x, y)
        a = (200.0 + 0.01 * (gx - 500000) + 0.02 * (gy - 5250000)).astype(np.float32)
        if no_data_east_of is not None:
            a[gx > no_data_east_of] = np.nan
        return a

    return fetch


def state_1m(tmp_path, fetch):
    from mapcreator.providers.base import Attribution
    from mapcreator.providers.tiled import TiledDem

    return TiledDem(tmp_path, EPSG, name="state_1m", crs=EPSG, cell=1.0, tile=500.0, fetch=fetch, resolution_m=1.0,
                    attribution=Attribution("State 1 m DEM", "© A State", "CC BY 4.0", "https://example.org/"))


def test_a_metre_grid_is_stitched_and_sampled_exactly(tmp_path):
    dem = state_1m(tmp_path, metric_service())
    xy = np.column_stack([np.linspace(500100, 501900, 300), np.linspace(5250100, 5251300, 300)])
    dem.load_corridor(xy, 50.0)
    want = 200.0 + 0.01 * (xy[:, 0] - 500000) + 0.02 * (xy[:, 1] - 5250000)
    assert dem.sample(xy[:, 0], xy[:, 1]) == pytest.approx(want, abs=1e-3)


def test_the_finest_source_that_covers_the_road_wins(tmp_path):
    xy = road(147.015, -42.815, 147.035, -42.805)
    full = NationalElevation(tmp_path / "a", EPSG, coarse=FakeCoarse(),
                             fines=[state_1m(tmp_path / "a", metric_service()), Ga5mDem(tmp_path / "a", EPSG, fetch=fake_service())])
    full.load_corridor(xy, 300.0)
    assert full.chosen.name == "state_1m" and full.resolution_m == 1.0
    assert full.attributions[0].dataset == "State 1 m DEM"
    assert full.lidar_mask(xy).all()

    east_of = float(np.median(xy[:, 0]))  # the state survey covers only the western half of the road
    partial = NationalElevation(tmp_path / "b", EPSG, coarse=FakeCoarse(),
                                fines=[state_1m(tmp_path / "b", metric_service(east_of)),
                                       Ga5mDem(tmp_path / "b", EPSG, fetch=fake_service())])
    partial.load_corridor(xy, 300.0)
    assert partial.chosen.name == "ga_dem_5m" and partial.resolution_m == 5.0


def test_adding_a_source_makes_a_road_decide_again(tmp_path):
    xy = road(147.015, -42.815, 147.035, -42.805)
    alone = NationalElevation(tmp_path, EPSG, coarse=FakeCoarse(),
                              fines=[Ga5mDem(tmp_path, EPSG, fetch=fake_service(no_lidar_east_of=146.0))])
    alone.load_corridor(xy, 300.0)
    assert not alone.use_fine  # GA has nothing here, and that's remembered...
    more = NationalElevation(tmp_path, EPSG, coarse=FakeCoarse(),
                             fines=[Ga5mDem(tmp_path, EPSG, fetch=fake_service(no_lidar_east_of=146.0)),
                                    state_1m(tmp_path, metric_service())])
    more.load_corridor(xy, 300.0)
    assert more.chosen.name == "state_1m"  # ...but not for a list with a new source in it


# -- services that fail, and awkward roads (21 Dec 2026, in production) -----------------

def test_a_tile_the_service_refuses_once_is_asked_for_again(tmp_path):
    good, asked = fake_service(), []

    def flaky(bbox, size):
        asked.append(bbox)
        if len(asked) == 1:
            raise OSError("400")
        return good(bbox, size)

    dem = Ga5mDem(tmp_path, EPSG, fetch=flaky)
    xy = road(147.015, -42.815, 147.035, -42.805)
    assert dem.load_corridor(xy, 300.0) == len(asked) - 1
    assert np.isfinite(dem.sample(xy[:, 0], xy[:, 1])).all()


def test_a_corridor_in_several_parts_loads_every_part(tmp_path, monkeypatch):
    import shapely

    a, b = road(147.015, -42.815, 147.017, -42.815), road(147.075, -42.815, 147.077, -42.815)

    class Line:
        def __init__(self, xy):
            pass

        def buffer(self, r, **kw):
            return shapely.MultiPolygon([shapely.LineString(a).buffer(r), shapely.LineString(b).buffer(r)])

    monkeypatch.setattr(tiled, "LineString", Line)
    dem = Ga5mDem(tmp_path, EPSG, fetch=fake_service())
    dem.load_corridor(a, 100.0)
    for part in (a, b):
        assert np.isfinite(dem.sample(part[:, 0], part[:, 1])).all()


def test_the_previews_wider_ground_never_costs_a_track_its_build(tmp_path):
    from mapcreator.pipeline import profile_stage, track_stage

    xy = road(147.015, -42.815, 147.035, -42.805)
    national(tmp_path, fake_service()).load_corridor(xy, profile_stage.CORRIDOR_M)

    def down(*a):
        raise OSError("400")

    dem = national(tmp_path, down)
    track_stage._load_preview_ground(dem, xy)
    assert dem.use_fine and np.isfinite(dem.sample(xy[:, 0], xy[:, 1])).all()


def test_a_lake_the_lidar_missed_lies_at_the_height_round_it(tmp_path):
    ground = fake_service()

    def lake(bbox, size):
        a = ground(bbox, size).copy()
        west, south, east, north = bbox
        lon = west + (np.arange(size) + 0.5) * (east - west) / size
        lat = north - (np.arange(size) + 0.5) * (north - south) / size
        a[np.ix_((lat > -42.8125) & (lat < -42.8105), (lon > 147.024) & (lon < 147.027))] = np.nan
        return a

    dem = national(tmp_path, lake)
    dem.load_corridor(road(147.015, -42.815, 147.035, -42.815), 1500.0)
    assert dem.use_fine
    xy = road(147.020, -42.8115, 147.031, -42.8115)
    lon, lat = TO_LL.transform(xy[:, 0], xy[:, 1])
    got, want = dem.sample(xy[:, 0], xy[:, 1]), plane(lon, lat)
    assert np.isnan(dem.chosen.sample(xy[:, 0], xy[:, 1])).any()
    assert np.abs(got - want).max() < 0.02 * np.abs(want - 50.0).min()  # of how far DEM-S alone is off
    grid = np.stack([xy[:4], xy[4:8]])  # any shape
    assert dem.sample(grid[..., 0], grid[..., 1]).shape == (2, 4)
    # A whole map's points at once: the same outside the lake, and next to the same in it.
    x, y = (v.reshape(40, -1) for v in np.meshgrid(np.linspace(*xy[[0, -1], 0], 200), xy[0, 1] + np.linspace(-300, 300, 40)))
    each, at_once, own = dem.sample(x, y), dem.sample_map(x, y), np.isfinite(dem.chosen.sample(x, y))
    assert at_once.shape == x.shape and (at_once[own] == each[own]).all() and 0.05 < (~own).mean() < 0.9
    assert np.abs(at_once - each).max() < 0.01 * np.abs(want - 50.0).min()
