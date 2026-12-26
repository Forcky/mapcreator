"""Western Australia's legal speed limits (`providers.wa.speed_zones`): the limits kept, the layer read page by page,
and the region that uses them. Nothing here asks the live service."""

from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator import config
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.speed_zones import Zone
from mapcreator.providers.wa import main_roads
from mapcreator.providers.wa import speed_zones as wsz
from mapcreator.regions import australia

PATH = [[115.86, -31.95], [115.86, -31.94]]


def feature(limit="60km/h", paths=(PATH,), oid=1):
    return {"attributes": {"OBJECTID": oid, "ROAD": "H005", "ROAD_NAME": "Albany Hwy", "CWY": "Left",
                           "SPEED_LIMIT": limit}, "geometry": {"paths": list(paths)}}


@pytest.mark.parametrize("text, limit", [("60km/h", 60), ("110 km/h", 110), ("80", 80), (70, 70), (40.0, 40)])
def test_a_limit_given_as_a_number_is_kept(text, limit):
    assert wsz.limit_of(text) == limit


@pytest.mark.parametrize("text", ["50km/h applies in built up areas or 110km/h outside built up areas", "", None, "0",
                                  "Variable", "60 - 100"])
def test_a_default_limit_is_left_to_osm(text):
    assert wsz.limit_of(text) is None and wsz.zones_from(feature(text), 1) == []


def test_a_zone_applies_both_ways_and_pieces_apart_have_ids_of_their_own():
    far = [[115.9, -31.95], [115.9, -31.94]]
    got = wsz.zones_from(feature(paths=(PATH, far)), 5)
    assert [(z.id, z.forward, z.backward) for z in got] == [(5, 60, 60), (6, 60, 60)]
    assert got[0].label == "Albany Hwy (H005)" and wsz.zones_from({"attributes": feature()["attributes"]}, 1) == []


def client(pages):
    asked = []

    def answer(request):
        asked.append(request)
        return httpx.Response(200, json=pages[len(asked) - 1])

    return httpx.Client(transport=httpx.MockTransport(answer)), asked


def test_the_layer_is_read_to_its_last_page():
    c, asked = client([{"features": [feature(oid=1), feature(oid=2)], "exceededTransferLimit": True},
                       {"features": [feature(oid=3)]}])
    got = list(main_roads.features(8, wsz.FIELDS, bbox=(115.0, -32.0, 116.0, -31.0), client=c))
    assert [f["attributes"]["OBJECTID"] for f in got] == [1, 2, 3]
    assert [r.url.params["resultOffset"] for r in asked] == ["0", "2"]
    assert asked[0].url.path.endswith("/MapServer/8/query") and '"xmin": 115.0' in asked[0].url.params["geometry"]


def test_an_error_sent_as_a_good_answer_is_an_error(monkeypatch):
    monkeypatch.setattr(main_roads.time, "sleep", lambda _: None)
    c, _ = client([{"error": {"code": 400}}] * main_roads.RETRIES)
    with pytest.raises(RuntimeError, match="answered"):
        list(main_roads.features(8, wsz.FIELDS, client=c))


def settings(tmp_path, **mirrors):
    s = config.Settings(cache_dir=tmp_path, work_dir=tmp_path, tas_dem_source="", tas_chm_source="",
                        overpass_url="", user_agent="", osm_index="")
    return SimpleNamespace(**{**vars(s), **mirrors})


def road(epsg, lon, lat, n=401):
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    s = np.arange(n, dtype=float)
    return {"s": s, "xy": np.column_stack([np.full(n, x), y + s]), "heading": np.full(n, np.pi / 2),
            "run": np.zeros(n, int)}


RUNS = [{"tags": {"highway": "secondary", "maxspeed": "50"}}]


@pytest.mark.parametrize("zone, lon, lat", [(50, 115.86, -31.95), (51, 121.47, -30.75), (49, 113.66, -24.88),
                                            (52, 128.74, -15.77)])
def test_a_road_in_any_of_its_mga_zones_takes_the_limit_and_credits_main_roads(tmp_path, zone, lon, lat):
    path = tmp_path / "wa.sqlite"
    line = shapely.LineString([(lon, lat - 0.001), (lon, lat + 0.01)])
    wsz.write_mirror(path, [Zone(1, "H005", "Single", "Albany Hwy", 70, 70, line)], {})
    c = road(28300 + zone, lon, lat)
    fwd, back, summary, credits = mesh_stage.speed_limits(australia(zone), settings(tmp_path, wa_speed_limits=str(path)),
                                                          c, RUNS)
    assert (fwd[50:350] == 70).all() and (back[50:350] == 70).all() and summary["state"] == "ok"
    assert credits == [wsz.ATTRIBUTION] and "Main Roads Western Australia" in credits[0].line()
    fwd, _, summary, credits = mesh_stage.speed_limits(australia(zone), settings(tmp_path), c, RUNS)
    assert (fwd == 50).all() and summary == {"state": "not_configured"} and credits == []


def test_a_mirror_that_cannot_be_read_leaves_osm_s_limits(tmp_path):
    fwd, _, summary, credits = mesh_stage.speed_limits(
        australia(50), settings(tmp_path, wa_speed_limits=str(tmp_path / "gone.sqlite")), road(28350, 115.86, -31.95), RUNS)
    assert (fwd == 50).all() and summary == {"state": "unavailable"} and credits == []
