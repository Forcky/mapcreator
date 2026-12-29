"""New Zealand's government records in one local file (`providers.nz_records`)."""

import importlib.util
import json
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import shapely

from mapcreator import config
from mapcreator.providers import nz_records, parcels
from mapcreator.providers.landcare import lcdb
from mapcreator.providers.linz import buildings, cadastre
from mapcreator.providers.nzta import speed_limits

E, N = 1250000.0, 5010000.0  # in Otago
EPSG = nz_records.EPSG


def ring(x, y, w, h=None):
    """A clockwise ring, as Esri draws a polygon's outside."""
    h = w if h is None else h
    return [[x, y], [x, y + h], [x + w, y + h], [x + w, y], [x, y]]


def feature(oid, *rings, **attributes):
    return {"attributes": {"OBJECTID": oid, **attributes}, "geometry": {"rings": list(rings)}}


def write(path, **layers):
    file = nz_records.Writer(path)
    for layer in (buildings.LAYER, cadastre.LAYER, speed_limits.LAYER, lcdb.LAYER):
        if layer.name in layers:
            file.add(nz_records.blocks(layers[layer.name]))
            file.finish(layer, "2026-12-29", "2026-12-28")
    file.close()
    return path


def plain(features):
    return [{"attributes": f["attributes"], "geometry": {"rings": [np.asarray(r).tolist() for r in f["geometry"]["rings"]]}}
            for f in features]


# -- the file ----------------------------------------------------------------------------------------------------------

def test_a_feature_comes_back_as_it_went_in():
    hole = [[E + 2, N + 2], [E + 4, N + 2], [E + 4, N + 4], [E + 2, N + 4], [E + 2, N + 2]]
    far = [[1250000.07, 5009999.29], [1250003.14, 5010011.83], [1250020.99, 5010000.58], [1250000.07, 5009999.29]]
    some = [feature(1, ring(E, N, 9.37, 11.02), hole, use_="School"), feature(3, far, use_="Hut"),
            feature(7, ring(E - 812.55, N + 3.01, 4), ring(E + 60.5, N, 5), use_=None),
            feature(9, ring(-0.01, -5.5, 2), use_="Hāwera’s hall")]
    assert plain(nz_records.unpack(nz_records.pack(some))) == plain(some)
    assert nz_records.unpack(nz_records.pack([])) == []


@pytest.mark.parametrize("width, k", [(0.0, 0), (1000.0, 0), (1000.1, 1), (2000.0, 1), (5000.0, 3), (1.5e6, 11), (9e6, 11)])
def test_a_feature_s_square_is_no_smaller_than_it_is(width, k):
    assert nz_records.level(width) == k


def test_a_box_gets_what_meets_it_and_nothing_else(tmp_path):
    """Whatever its size and wherever its square is: checked against every feature, one by one."""
    rng = np.random.default_rng(3)
    some = []
    for i in range(600):
        size = float(10 ** rng.uniform(0.7, 4.6))
        x, y = rng.uniform(-20000, 20000, 2)
        corners = shapely.Point(E + x, N + y).buffer(size / 2, quad_segs=2)
        some.append(feature(i + 1, np.round(np.asarray(corners.exterior.coords), 2).tolist()))
    path = write(tmp_path / "nz.sqlite", buildings=some)
    shapes = {f["attributes"]["OBJECTID"]: shapely.Polygon(f["geometry"]["rings"][0]) for f in some}
    for w in (50.0, 900.0, 7000.0):
        for x, y in rng.uniform(-15000, 15000, (12, 2)):
            box = (E + x, N + y, E + x + w, N + y + w / 2)  # some all inside a big one
            got = [f["attributes"]["OBJECTID"] for f in nz_records.features(path, "buildings", box)]
            assert got == [i for i, p in shapes.items() if p.intersects(shapely.box(*box))]


def test_a_layer_the_file_hasn_t_got_isn_t_an_empty_one(tmp_path):
    path = write(tmp_path / "nz.sqlite", buildings=[feature(1, ring(E, N, 9))])
    assert nz_records.features(path, "buildings", (E + 500, N, E + 600, N + 100)) == []
    with pytest.raises(ValueError, match="no parcels"):
        nz_records.features(path, "parcels", (E, N, E + 100, N + 100))
    with sqlite3.connect(path) as con:
        con.execute("UPDATE meta SET value = '0' WHERE key = 'format_version'")
    with pytest.raises(ValueError, match="make the file again"):
        nz_records.features(path, "buildings", (E, N, E + 100, N + 100))


# -- what a build reads ------------------------------------------------------------------------------------------------

LIMIT = dict(rcaZoneReferenceName="A", speedLimitZoneName="Main Road", speedLimitZoneStartDate=1, whenEffective=1,
             speedLimitZoneEndDate=None, whenIneffective=None)
RECORDS = {
    "buildings": [feature(1, ring(E + 10, N + 10, 12), use_="School"), feature(2, ring(E + 60, N + 10, 8), use_="Unknown")],
    "parcels": [feature(1, ring(E, N, 40), parcel_intent="DCDB"), feature(2, ring(E + 40, N, 900, 20), parcel_intent=None)],
    "speed_limits": [feature(1, ring(E - 3000, N - 3000, 9000), speedLimitZoneValue="50", **LIMIT),
                     feature(2, ring(E, N, 90), speedLimitZoneValue="100", **{**LIMIT, "whenEffective": 9e15})],
    "land_cover": [feature(1, ring(E - 200, N - 200, 700), Class_2018=43), feature(2, ring(E + 500, N, 700), Class_2018=69)],
}
BOX = (E - 100, N - 100, E + 1000, N + 1000)


def read(settings):
    return {
        "buildings": [(b.kind, b.poly.wkt) for b in buildings.records(BOX, EPSG, settings)],
        "parcels": [p.wkt for p in cadastre.lots(BOX, EPSG, settings)],
        "speed_limits": [(a.name, a.limit, a.area.wkt) for a in speed_limits.areas([BOX, BOX], EPSG, settings, 1e12).zones],
        "land_cover": [(s.wkt, code) for s, code in lcdb.areas([BOX, BOX], settings)],
    }


def test_the_file_and_the_services_give_the_same_road(tmp_path, monkeypatch):
    """Each provider reads the file, asks no service then, and gets what the service would give it. Without the setting
    none is asked either."""
    asked = []

    def service(url, bbox, epsg, fields, settings, **kw):
        layer = next(x for x in (buildings.LAYER, cadastre.LAYER, speed_limits.LAYER, lcdb.LAYER) if x.url == url)
        asked.append(layer.name)
        assert fields.startswith("OBJECTID,") and kw["order_by"] == "OBJECTID"
        return RECORDS[layer.name]

    monkeypatch.setattr(parcels, "arcgis_features", service)
    settings = replace(config.load(), cache_dir=tmp_path, nz_records="live")
    live = read(settings)
    assert set(asked) == set(RECORDS) and all(live.values())
    asked.clear()
    assert read(replace(settings, nz_records=str(write(tmp_path / "nz.sqlite", **RECORDS)))) == live
    with pytest.raises(ValueError, match="no copy"):
        read(replace(settings, nz_records=""))
    assert not asked
    assert [limit for _, limit, _ in live["speed_limits"]] == [50]  # the one to come waits for its day


def test_the_setting_is_read_from_the_environment(monkeypatch):
    monkeypatch.setenv("MAPCREATOR_NZ_RECORDS", " /data/nz.sqlite ")
    assert config.load().nz_records == "/data/nz.sqlite"


# -- the mirror job ----------------------------------------------------------------------------------------------------

def script():
    path = Path(__file__).parents[1] / "scripts" / "mirror_new_zealand.py"
    spec = importlib.util.spec_from_file_location("mirror_new_zealand", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Service:
    """The four services, each holding RECORDS over and over, `most` features an answer; `lost` drops one's last. Each says
    it has `there` in all, old ones too, and was last edited at `edited` (seconds)."""

    def __init__(self, most=7, lost=None, there=92_433, edited=1782600000):
        self.most, self.lost, self.there, self.edited, self.layers = most, lost, there, edited, {}
        for layer in (buildings.LAYER, cadastre.LAYER, speed_limits.LAYER, lcdb.LAYER):
            base = RECORDS[layer.name]
            self.layers[layer.url] = [{"attributes": {**base[i % 2]["attributes"], "OBJECTID": 3 * i + 5},
                                       "geometry": base[i % 2]["geometry"]} for i in range(40)]

    def __call__(self, url, params):
        some = self.layers[url.removesuffix("/query")]
        if not url.endswith("/query"):
            return {"editingInfo": {"dataLastEditDate": int(self.edited * 1000)}}
        if params.get("returnCountOnly"):
            return {"count": self.there if speed_limits.URL in url and params["where"] == "1=1" else len(some)}
        if "outStatistics" in params:
            ids = [f["attributes"]["OBJECTID"] for f in some]
            how = {"min": min(ids), "max": max(ids)}
            return {"features": [{"attributes": {s["outStatisticFieldName"]: how[s["statisticType"]]
                                                 for s in json.loads(params["outStatistics"])}}]}
        a, b = (int(v.split()[0]) for v in (params["where"].split("OBJECTID >= ")[1], params["where"].split("<= ")[-1]))
        got = [f for f in some if a <= f["attributes"]["OBJECTID"] <= b]
        if self.lost and self.lost in url:
            got = [f for f in got if f is not some[-1]]
        return {"features": got[:self.most], "exceededTransferLimit": len(got) > self.most}


def test_the_mirror_holds_every_feature_once(tmp_path, capsys):
    out = tmp_path / "nz.sqlite"
    assert script().main([str(out)], Service()) == 0
    assert "160 features" in capsys.readouterr().out
    everywhere = (E - 9000, N - 9000, E + 9000, N + 9000)
    for name in RECORDS:
        ids = [f["attributes"]["OBJECTID"] for f in nz_records.features(out, name, everywhere)]
        assert ids == [3 * i + 5 for i in range(40)]
    assert not list(tmp_path.glob("*.part"))


def test_a_short_answer_leaves_the_old_file(tmp_path, capsys):
    out = tmp_path / "nz.sqlite"
    out.write_text("old")
    assert script().main([str(out)], Service(lost="Primary_Parcels")) == 1
    assert "39 features of 40" in capsys.readouterr().err
    assert out.read_text() == "old" and not list(tmp_path.glob("*.part"))


def test_a_night_when_the_register_is_short_leaves_the_old_file(tmp_path, capsys):
    """29 December 2026's stopped at 70,071 areas."""
    out = tmp_path / "nz.sqlite"
    assert script().main([str(out)], Service()) == 0
    before = out.read_bytes()
    assert script().main(["--only", "speed_limits", str(out)], Service(there=70_071)) == 1
    assert "try again tomorrow" in capsys.readouterr().err
    assert out.read_bytes() == before


def test_a_register_still_loading_leaves_the_old_file(tmp_path, capsys):
    """NZTA empties its register every evening and fills it again over some hours, and it answers all the while."""
    out = tmp_path / "nz.sqlite"
    assert script().main([str(out)], Service()) == 0
    before = out.read_bytes()
    assert script().main(["--only", "speed_limits", str(out)], Service(edited=time.time() - 120)) == 1
    assert "may still be loading" in capsys.readouterr().err
    assert out.read_bytes() == before
    assert script().main(["--only", "speed_limits", str(out)], Service(edited=time.time() - 3600)) == 0


def test_one_layer_is_made_again_and_the_rest_kept(tmp_path):
    out, everywhere = tmp_path / "nz.sqlite", (E - 9000, N - 9000, E + 9000, N + 9000)
    others = [x for x in RECORDS if x != "speed_limits"]
    assert script().main([str(out), *(f"--only={x}" for x in others)], Service(there=0)) == 0  # the first file, on a short day
    with pytest.raises(ValueError, match="no speed_limits"):
        nz_records.features(out, "speed_limits", everywhere)
    kept = {x: plain(nz_records.features(out, x, everywhere)) for x in others}
    service = Service()
    for url in list(service.layers):
        if url != speed_limits.URL:
            del service.layers[url]  # nobody asks
    assert script().main(["--only", "speed_limits", str(out)], service) == 0
    assert len(nz_records.features(out, "speed_limits", everywhere)) == 40
    assert {x: plain(nz_records.features(out, x, everywhere)) for x in others} == kept
