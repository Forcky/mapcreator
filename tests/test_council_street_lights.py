"""Moreton Bay's street lights (`providers.councils.street_lights`): what's taken from the layer, the mirror, and the
region's hook. Nothing here goes online."""

import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest

from mapcreator import regions
from mapcreator.core.street_lights import LOCAL, MAIN
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import street_lights as sl

AT = (504000.0, 6985000.0)  # Kallangur, in the layer's CRS
BOX = (503900.0, 6984900.0, 504100.0, 6985100.0)


def feature(x=AT[0], y=AT[1], **kw):
    a = {"SHORT_DESCR": "Light Pole", "SUBTYPEDESCRIPTION": "To be Completed", "HEIGHT_M": 8,
         "MATERIALDESCRIPTION": "Wood"} | kw
    return a, {"x": x, "y": y}


def test_a_light_is_moved_as_osm_s_roads_are():
    ((x, y, *rest),) = sl.moreton_bay_rows([feature()])
    # GDA94's grid coordinates of the place are about 0.6 m west and 1.4 m south of GDA2020's; so are they moved again.
    assert (x - AT[0], y - AT[1]) == (pytest.approx(-1.2, abs=0.1), pytest.approx(-2.8, abs=0.1))
    assert rest == [8.0, LOCAL.arm_m, 1]


@pytest.mark.parametrize("height, material, arm", [
    (4.5, "Steel - Surface Trea", 0.0), (5.5, "Aluminium", 0.0), (6.0, "Steel - Surface Trea", LOCAL.arm_m),
    (5.0, "Wood", LOCAL.arm_m), (10.0, "Galvanised Steel", MAIN.arm_m), (9.0, "Concrete", MAIN.arm_m)])
def test_the_arm_is_estimated_from_the_pole(height, material, arm):
    assert sl.moreton_bay_arm_m(height, material) == arm


@pytest.mark.parametrize("height", [None, 0, 1.1])
def test_a_height_nobody_filled_in_is_the_usual_one(height):
    assert sl.moreton_bay_rows([feature(HEIGHT_M=height)])[0][2] == sl.UNKNOWN_HEIGHT_M


@pytest.mark.parametrize("kw", [{"SHORT_DESCR": "Electrical Pit"}, {"SHORT_DESCR": "CCTV Pole"}, {"x": None},
                                {"SUBTYPEDESCRIPTION": "Carpark Lighting"}, {"SUBTYPEDESCRIPTION": "Floodlighting"}])
def test_what_isn_t_a_light_beside_a_road_isn_t_taken(kw):
    assert sl.moreton_bay_rows([feature(**kw)]) == []


def mirror(path, lights=True):
    rows = {sl.MORETON_BAY_LIGHTS: sl.moreton_bay_rows([feature(), feature(x=AT[0] + 40, MATERIALDESCRIPTION="Aluminium"),
                                                   feature(x=AT[0] + 5000)])}
    kl.write_mirror(path, {}, {}, lights=rows if lights else None)
    return SimpleNamespace(kerb_lines=str(path))


def test_the_region_reads_the_mirror_s_lights_in_its_boxes_each_once(tmp_path):
    settings = mirror(tmp_path / "m.sqlite")
    region = regions.australia(56)
    got = region.street_lights([BOX, BOX], settings)
    assert got.shape == (2, 5) and got[:, 4].tolist() == [1.0, 0.0]
    assert region.street_lights_attribution.licence == "CC BY 4.0"
    assert region.street_lights([(500000.0, 6880000.0, 500100.0, 6880100.0)], settings) is None  # the Gold Coast


def test_without_the_mirror_or_with_an_older_one_the_rule_lights_the_road(tmp_path):
    region = regions.australia(56)
    assert region.street_lights([BOX], SimpleNamespace(kerb_lines="")) is None
    assert region.street_lights([BOX], mirror(tmp_path / "old.sqlite", lights=False)) is None


def test_a_mirror_from_before_timber_poles_is_read_as_it_is(tmp_path):
    settings = mirror(tmp_path / "m.sqlite")
    with sqlite3.connect(settings.kerb_lines) as con:
        con.execute("ALTER TABLE street_lights DROP COLUMN timber")
        con.execute("UPDATE meta SET value = '1' WHERE key = 'street_lights_format_version'")
    con.close()
    got = regions.australia(56).street_lights([BOX], settings)
    assert got.shape == (2, 5) and not got[:, 4].any()


def test_the_whole_layer_is_fetched_page_by_page(monkeypatch):
    pages = [[feature(), feature(x=AT[0] + 40)], [feature(x=AT[0] + 80)]]
    asked = []

    def get(url, params, user_agent):
        asked.append(params)
        page = pages[len(asked) - 1]
        return SimpleNamespace(json=lambda: {"features": [{"attributes": a, "geometry": g} for a, g in page],
                                             "exceededTransferLimit": len(asked) < len(pages)})

    monkeypatch.setattr(kl, "_get", get)
    assert len(sl.moreton_bay_lights(BOX)) == 3
    assert [p["resultOffset"] for p in asked] == [0, 2] and asked[0]["outSR"] == sl.MORETON_BAY_EPSG


def test_development_reads_a_box_once(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sl, "moreton_bay_lights", lambda *a: calls.append(a) or sl.moreton_bay_rows([feature()]))
    for _ in range(2):
        assert np.shape(sl.live(BOX, tmp_path, "test", 28356)) == (1, 5)
    assert len(calls) == 1
