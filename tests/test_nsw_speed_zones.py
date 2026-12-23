"""New South Wales' speed zones (`providers.nsw.speed_zones`): the posted zones kept and the rest left to OSM, the file
read a piece at a time, and the regions that share NSW and Victoria."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.nsw import speed_zones as nsz
from mapcreator.providers.vic import speed_zones as vsz
from mapcreator.regions import australia

LINE = [[151.2, -33.88], [151.2, -33.87]]


def feature(kind="Ordinary Permanent", speed="60 km/h", direction="Both Directions", coords=LINE, status="Existing"):
    many = isinstance(coords[0][0], list)
    return {"type": "Feature", "geometry": {"type": "MultiLineString" if many else "LineString", "coordinates": coords},
            "properties": {"Type": kind, "Status": status, "Direction": direction, "Speed": speed}}


@pytest.mark.parametrize("kind", ["Ordinary Permanent", "Local Traffic", "High Pedestrian", "Shared"])
@pytest.mark.parametrize("direction", ["Both Directions", "One Way", ""])
def test_a_posted_zone_applies_both_ways(kind, direction):
    (z,) = nsz.zones_from(feature(kind, "40 km/h", direction), 7)
    assert (z.id, z.forward, z.backward) == (7, 40, 40) and list(z.line.coords) == [tuple(p) for p in LINE]


@pytest.mark.parametrize("kind", ["Default", "School", "School Bus", "Variable", "Wet Weather", "Toll Plaza", "", None])
def test_default_and_part_time_zones_are_left_to_osm(kind):
    assert nsz.zones_from(feature(kind, "100 km/h"), 1) == []


def test_a_zone_needs_a_limit_a_line_and_to_exist():
    assert nsz.zones_from(feature(speed=""), 1) == [] and nsz.zones_from(feature(speed="0 km/h"), 1) == []
    assert nsz.zones_from(feature(status="Proposed"), 1) == []
    assert nsz.zones_from({"properties": feature()["properties"], "geometry": None}, 1) == []


def test_an_area_s_streets_are_a_line_each_with_ids_of_their_own():
    # Two pieces of one street join; the street across the way doesn't.
    area = [[[151.2, -33.88], [151.2, -33.87]], [[151.2, -33.87], [151.2, -33.86]], [[151.3, -33.88], [151.3, -33.87]]]
    got = nsz.zones_from(feature("Local Traffic", "40 km/h", coords=area), 5)
    assert [z.id for z in got] == [5, 6] and sorted(len(z.line.coords) for z in got) == [2, 3]
    assert {z.label for z in got} == {"local traffic area"}


@pytest.mark.parametrize("size", [1, 7, 64, 10_000])
def test_the_file_is_read_a_piece_at_a_time(size):
    made = [feature(speed=f"{k}0 km/h") for k in range(1, 6)]
    made[2]["properties"]["Road"] = "Café, [Rue] {x}"
    data = "\ufeff" + json.dumps({"type": "FeatureCollection", "name": "Speed_Zones", "features": made}, indent=1,
                                 ensure_ascii=False)
    raw = data.encode()
    assert list(nsz.features(raw[i:i + size] for i in range(0, len(raw), size))) == made


def test_a_download_cut_short_is_an_error_not_a_smaller_mirror():
    raw = json.dumps({"features": [feature(), feature()]}).encode()
    for cut in (raw[:-10], raw[:-2], b'{"error": "busy"}'):
        with pytest.raises(ValueError, match="ends before"):
            list(nsz.features([cut]))


def test_the_file_s_address_comes_from_the_dataset_s_record():
    files = [{"name": "Speed Zones - CSV Format", "url": nsz.HUB + "a.csv"},
             {"name": "Speed Zones - GeoJSON Format", "url": "https://example.org/a.geojson"},
             {"name": "Speed Zones - GeoJSON Format", "url": nsz.HUB + "a.geojson",
              "last_modified": "2026-12-22T18:15:18.144949"}]
    assert nsz.file_address({"result": {"resources": files}}) == (nsz.HUB + "a.geojson", "2026-12-22")
    with pytest.raises(ValueError, match="no GeoJSON"):
        nsz.file_address({"result": {"resources": files[:2]}})


def settings(tmp_path, **mirrors):
    s = config.Settings(cache_dir=tmp_path, work_dir=tmp_path, tas_dem_source="", tas_chm_source="",
                        overpass_url="", user_agent="", osm_index="")
    return SimpleNamespace(**{**vars(s), "vic_speed_limits": "", "nsw_speed_limits": "", **mirrors})


def road(epsg, lon, lat, n=401):
    """400 m due north from a point, in the zone's CRS."""
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    s = np.arange(n, dtype=float)
    return {"s": s, "xy": np.column_stack([np.full(n, x), y + s]), "heading": np.full(n, np.pi / 2),
            "run": np.zeros(n, int)}


def mirror(path, module, zones):
    module.write_mirror(path, [vsz.Zone(1, "", "", "", limit, limit, shapely.LineString(xy)) for limit, xy in zones], {})
    return str(path)


RUNS = [{"tags": {"highway": "secondary", "maxspeed": "50"}}]


def test_a_sydney_road_takes_its_zone_and_credits_transport_for_nsw(tmp_path):
    path = mirror(tmp_path / "nsw.sqlite", nsz, [(40, [(151.2, -33.881), (151.2, -33.87)])])
    fwd, back, summary, credits = mesh_stage.speed_limits(australia(56), settings(tmp_path, nsw_speed_limits=path),
                                                          road(28356, 151.2, -33.88), RUNS)
    assert (fwd[50:350] == 40).all() and (back[50:350] == 40).all() and summary["state"] == "ok"
    assert credits == [nsz.ATTRIBUTION] and "Transport for NSW" in credits[0].line()
    fwd, _, summary, credits = mesh_stage.speed_limits(australia(56), settings(tmp_path), road(28356, 151.2, -33.88), RUNS)
    assert (fwd == 50).all() and summary == {"state": "not_configured"} and credits == []


def test_brisbane_shares_sydney_s_mga_zone_and_expects_no_mirror(tmp_path, caplog):
    fwd, _, summary, credits = mesh_stage.speed_limits(australia(56), settings(tmp_path), road(28356, 153.02, -27.47), RUNS)
    assert (fwd == 50).all() and summary["state"] == "ok" and credits == [] and not caplog.text


def test_a_road_near_the_murray_takes_each_state_s_zones_and_credits_both(tmp_path):
    # Albury and Wodonga: both outlines hold the road. The two mirrors' zones have the same id, and both are kept.
    lon, lat = 146.92, -36.10
    vic = mirror(tmp_path / "vic.sqlite", vsz, [(60, [(lon, lat - 0.001), (lon, lat + 0.0018)])])
    nsw = mirror(tmp_path / "nsw.sqlite", nsz, [(80, [(lon, lat + 0.0018), (lon, lat + 0.005)])])
    c = road(28355, lon, lat)
    both = settings(tmp_path, vic_speed_limits=vic, nsw_speed_limits=nsw)
    fwd, _, _, credits = mesh_stage.speed_limits(australia(55), both, c, RUNS)
    assert fwd[50] == 60 and fwd[350] == 80 and credits == [nsz.ATTRIBUTION, vsz.ATTRIBUTION]
    fwd, _, summary, credits = mesh_stage.speed_limits(australia(55), settings(tmp_path, nsw_speed_limits=nsw), c, RUNS)
    assert fwd[50] == 50 and fwd[350] == 80 and summary["state"] == "ok" and credits == [nsz.ATTRIBUTION]
