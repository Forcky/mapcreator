"""The mainland states' parcels for the footpaths (`providers.parcels`): which state a box asks, what each state's
cadastre counts as land beside a road reserve, the paging, and the credits the section stage writes."""

import threading
import time
from types import SimpleNamespace

import httpx
import pytest
import shapely

from mapcreator import config
from mapcreator.pipeline import section_stage
from mapcreator.providers import parcels as par
from mapcreator.providers import patience
from mapcreator.providers.nsw import cadastre as nsw
from mapcreator.providers.qld import cadastre as qld
from mapcreator.providers.vic import cadastre as vic
from mapcreator.regions import australia, region_for

BRUNSWICK = (144.9605, -37.7670)  # Sydney Road, MGA 55
PADDINGTON = (153.0000, -27.4600)  # Given Terrace, MGA 56
SURRY_HILLS = (151.2140, -33.8850)  # Crown Street, MGA 56
ADELAIDE = (138.6000, -34.9285)  # MGA 54


def box_round(lon, lat, half=150.0):
    region = region_for(lon, lat)
    x, y = region.to_xy().transform(lon, lat)
    return region, (x - half, y - half, x + half, y + half)


def square_ring(x0, y0, x1, y1):
    return [[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]]  # clockwise: an Esri outer ring


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("MAPCREATOR_CACHE_DIR", str(tmp_path / "cache"))
    return config.load()


def fake_cadastre(name, area, polys, calls):
    def lots(bbox, epsg, settings):
        calls.append((name, epsg))
        return polys

    return par.Cadastre(name, area, lots, par.Attribution(name, "holder", "CC BY 4.0", "https://example.org"))


def test_a_box_asks_the_state_it_is_in_and_credits_only_a_state_that_gave_parcels(settings):
    calls = []
    lot = shapely.box(0, 0, 10, 10)
    cads = (fake_cadastre("vic", "VICTORIA", [lot], calls), fake_cadastre("qld", "QUEENSLAND", [], calls),
            fake_cadastre("nsw", "NSW", [lot], calls))
    region, box = box_round(*BRUNSWICK)
    got = par.lots(box, region.epsg, settings, cads)
    assert calls == [("vic", 28355)] and list(got) == [lot] and [a.dataset for a in got.attributions] == ["vic"]
    calls.clear()
    region, box = box_round(*PADDINGTON)
    got = par.lots(box, region.epsg, settings, cads)
    assert calls == [("qld", 28356)] and list(got) == [] and got.attributions == ()
    calls.clear()
    region, box = box_round(*ADELAIDE)
    assert par.lots(box, region.epsg, settings, cads) is None and calls == []


def test_a_box_on_the_murray_asks_both_states():
    region = region_for(146.91, -36.08)  # Albury-Wodonga
    x, y = region.to_xy().transform(146.91, -36.08)
    calls = []
    cads = (fake_cadastre("vic", "VICTORIA", [], calls), fake_cadastre("nsw", "NSW", [], calls))
    par.lots((x - 300, y - 300, x + 300, y + 300), region.epsg, None, cads)
    assert sorted(n for n, _ in calls) == ["nsw", "vic"]


def test_the_mainland_regions_have_parcels_from_victoria_queensland_and_nsw():
    from mapcreator.regions import _mainland_cadastres

    assert australia(55).parcels is not None and australia(56).parcels is not None
    assert [c.area for c in _mainland_cadastres()] == ["VICTORIA", "QUEENSLAND", "NSW"]
    for c in (vic.CADASTRE, qld.CADASTRE, nsw.CADASTRE):
        assert c.attribution.licence == "CC BY 4.0" and c.attribution.redistributable


def test_queensland_keeps_only_base_lots():
    assert qld.is_lot({"parcel_typ": "Lot Type Parcel", "cover_typ": "Base", "tenure": "Freehold"})
    for a in ({"parcel_typ": "Road Type Parcel", "cover_typ": "Base"},
              {"parcel_typ": "Unlinked parcel or inter", "cover_typ": "Base"},
              {"parcel_typ": "Easement", "cover_typ": "Easement"},
              {"parcel_typ": "Lot Type Parcel", "cover_typ": "Strata"}, {}):
        assert not qld.is_lot(a)


class _Responses:
    """Stands in for `patience.get`: each call takes the next JSON body, and the params are kept."""

    def __init__(self, *bodies):
        self.bodies, self.params = list(bodies), []

    def __call__(self, url, params=None, **kw):
        self.params.append(dict(params))
        return httpx.Response(200, json=self.bodies.pop(0), request=httpx.Request("GET", url))


def test_queensland_pages_on_the_transfer_limit_not_the_page_length_and_caches_the_whole_answer(settings, monkeypatch):
    lot = {"attributes": {"parcel_typ": "Lot Type Parcel", "cover_typ": "Base"},
           "geometry": {"rings": [square_ring(0, 0, 10, 10)]}}
    road = {"attributes": {"parcel_typ": "Road Type Parcel", "cover_typ": "Base"},
            "geometry": {"rings": [square_ring(10, 0, 20, 10)]}}
    fake = _Responses({"features": [lot], "exceededTransferLimit": True},  # a short page with more to come
                      {"features": [road, lot]})
    monkeypatch.setattr(patience, "get", fake)
    got = qld.lots((0, 0, 100, 100), 28356, settings)
    assert len(got) == 2 and all(p.area == pytest.approx(100) for p in got)
    assert [p["resultOffset"] for p in fake.params] == [0, 1]
    assert fake.params[0]["inSR"] == fake.params[0]["outSR"] == 28356
    assert fake.params[0]["outFields"] == "parcel_typ,cover_typ" and fake.params[0]["orderByFields"] == "objectid"
    assert len(qld.lots((0, 0, 100, 100), 28356, settings)) == 2  # from the cache: no third call
    assert not fake.bodies


def test_an_arcgis_error_is_not_cached_and_raises(settings, monkeypatch):
    monkeypatch.setattr(par.time, "sleep", lambda s: None)
    fake = _Responses(*[{"error": {"code": 500}}] * 4)
    monkeypatch.setattr(patience, "get", fake)
    with pytest.raises(par.ServiceError):
        qld.lots((0, 0, 100, 100), 28356, settings)
    assert not list(settings.cache_dir.glob("qld_parcels/*.json"))


def test_victoria_takes_every_parcel_and_pages_on_number_matched(settings, monkeypatch):
    def feat(x):
        return {"type": "Feature", "properties": {"pfi": str(x)},
                "geometry": {"type": "MultiPolygon", "coordinates": [[square_ring(x, 0, x + 5, 5)]]}}

    fake = _Responses({"type": "FeatureCollection", "numberMatched": 3, "features": [feat(0), feat(10)]},
                      {"type": "FeatureCollection", "numberMatched": 3, "features": [feat(20)]})
    monkeypatch.setattr(patience, "get", fake)
    monkeypatch.setattr(vic, "PAGE", 2)
    got = vic.lots((0, 0, 100, 100), 28355, settings)
    assert len(got) == 3 and [p["startIndex"] for p in fake.params] == [0, 2]
    assert fake.params[0]["srsName"] == "EPSG:28355" and fake.params[0]["bbox"].endswith("urn:ogc:def:crs:EPSG::28355")
    assert fake.params[0]["typeNames"] == "open-data-platform:parcel_view"


def test_nsw_asks_for_standard_lots_only(settings, monkeypatch):
    lot = {"attributes": {"classsubtype": 1}, "geometry": {"rings": [square_ring(0, 0, 10, 10)]}}
    fake = _Responses({"features": [lot] * 2, "exceededTransferLimit": True},  # its pages are shorter than asked for
                      {"features": [lot]})
    monkeypatch.setattr(patience, "get", fake)
    assert len(nsw.lots((0, 0, 100, 100), 28356, settings)) == 3
    assert [p["resultOffset"] for p in fake.params] == [0, 2]
    assert fake.params[0]["where"] == "classsubtype IN (1, 2)"


def test_the_section_stage_credits_the_states_that_gave_parcels_and_none_outside_them(tmp_path):
    import numpy as np
    from test_kerbs import _Region, _section_kerbs

    houses = [shapely.box(x, 15, x + 8, 25) for x in np.arange(300, 700, 12)]
    credit = par.Attribution("Vicmap", "holder", "CC BY 4.0", "https://example.org")

    def lots(bbox, settings):
        return par.Parcels([shapely.box(bbox[0], 9.6, bbox[2], 40)], (credit,))

    p = _section_kerbs(tmp_path, _Region(buildings=lambda b, st: houses, parcels=lots))
    assert p.summary["parcels"] == "ok" and p.summary["footpath_source_m"]["parcels"] > 0
    from mapcreator.pipeline import section_stage
    from mapcreator.pipeline.workdir import WorkDir

    credits = WorkDir(tmp_path).read_json(section_stage.STAGE, section_stage.ATTRIBUTIONS)
    assert [c["dataset"] for c in credits].count("Vicmap") == 1
    p = _section_kerbs(tmp_path / "b", _Region(buildings=lambda b, st: houses, parcels=lambda b, st: None))
    assert p.summary["parcels"] == "none" and p.summary["footpath_source_m"]["parcels"] == 0


def test_a_road_s_boxes_are_asked_for_side_by_side_and_answered_in_order():
    asked, together = [], threading.Barrier(2, timeout=5)

    def slowest_first(box, settings):
        asked.append(box)
        if box[0] < 2:
            together.wait()  # the first two are out at the same time, or this fails
        time.sleep(0.02 * (6 - box[0]))
        return None if box[0] == 3 else par.Parcels([shapely.Point(box[0], 0)], ("a" if box[0] % 2 else "b",))

    lots, sources = section_stage.read_parcels(SimpleNamespace(parcels=slowest_first), None,
                                               [(i, 0, i + 1, 1) for i in range(6)])
    assert [p.x for p in lots] == [0, 1, 2, 4, 5] and sources == ["b", "a"] and len(asked) == 6


def test_a_source_that_is_down_is_not_asked_for_the_rest():
    asked = []

    def down(box, settings):
        asked.append(box)
        time.sleep(0.02)
        raise ConnectionError("unreachable")

    with pytest.raises(ConnectionError):
        section_stage.read_parcels(SimpleNamespace(parcels=down), None, [(i, 0, i + 1, 1) for i in range(40)])
    assert len(asked) < 40
