"""Three Victorian councils' street trees (`providers.councils.victoria_trees`): the City of Greater Geelong's, Latrobe
City's and the City of Wodonga's lists as the mirror's rows, and where each applies."""

from dataclasses import replace

import numpy as np
import pytest

from mapcreator import config, regions
from mapcreator.core import species
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import street_trees as stp
from mapcreator.providers.councils import victoria_trees as vt

GEELONG, TRARALGON, WODONGA = (267800.0, 5773000.0), (459500.0, 5772500.0), (488600.0, 6002300.0)


def geelong(lon=144.3500, lat=-38.1500, **p):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
            "properties": {"tree_id": 7, "unittype": "STREET", "genus": "PLATANUS", "species": "X ACERIFOLIA",
                           "common": "LONDON PLANE", "height": 12.0, "crown_width": 8.0} | p}


def point(at, **attributes):
    return {"attributes": attributes, "geometry": {"x": at[0], "y": at[1]}}


def latrobe(at=TRARALGON, **a):
    return point(at, **({"asset_id": "ST_1", "status": "Tree", "park_tree": "False", "genus": "Fraxinus",
                         "species": "angustifolia", "common_name": "Desert Ash", "height_m": 10, "canopy_m": 8} | a))


def wodonga(at=WODONGA, **a):
    return point(at, **({"assetid": "41", "genus": "Eucalyptus", "species": "Sideroxylon", "commonname": "Red ironbark",
                         "height": 14.2, "canopy_cover": 7.5,
                         "treenotes": "Height imported from 2023 Lidar survey."} | a))


def test_geelong_s_street_trees_are_taken_with_their_species_and_size():
    rows = vt.geelong_rows({"features": [
        geelong(), geelong(unittype="PARK"), geelong(unittype="NOTREE"),
        geelong(tree_id=8, genus="UNKNOWN", species="UNKNOWN", common="UNKNOWN", height=0.0, crown_width=None),
        geelong(tree_id=9, height=121.0, crown_width=1.0),
        {"type": "Feature", "geometry": None, "properties": {"tree_id": 10, "unittype": "STREET"}}]})
    assert [r[0] for r in rows] == ["7", "8", "9"]
    assert rows[0][3:] == ("PLATANUS X ACERIFOLIA", 12.0, 8.0)
    assert rows[1][3:] == (None, None, None)
    assert rows[2][4:] == (None, 1.0)  # a height that must be a slip
    assert species.street_family(rows[0][3]) == species.DECIDUOUS
    assert stp.areas_for((rows[0][1], rows[0][2], rows[0][1], rows[0][2])) == [stp.GEELONG_TREES]


def test_geelong_s_points_are_read_as_gda94():
    """The same place as the region's own MGA zone 55, with no shift between datums: 0.5 m from evenly either side of
    OSM's roads, against 0.8 m read as GDA2020."""
    from pyproj import Transformer

    x, y = Transformer.from_crs(4283, 28355, always_xy=True).transform(144.35, -38.15)
    row = vt.geelong_rows({"features": [geelong()]})[0]
    assert row[1:3] == pytest.approx((x, y), abs=0.01)


def test_geelong_is_asked_for_its_street_trees_in_the_box_only():
    assert vt.geelong_where(None) == "unittype = 'STREET'"
    where = vt.geelong_where((267000.0, 5772000.0, 268000.0, 5773000.0))
    assert where.startswith("unittype = 'STREET' AND in_bbox(geo_point_2d, -38.1")
    south, west, north, east = (float(v) for v in where.split("geo_point_2d,")[1].rstrip(")").split(","))
    assert south < north and west < east and 144.0 < west < 145.0


def test_latrobe_s_trees_outside_parks_are_taken():
    rows = vt.latrobe_rows([
        latrobe(), latrobe(park_tree="True"), latrobe(status="Removed"),
        latrobe(asset_id="ST_2", genus="Not specified", species=None, common_name="Not specified", height_m=0, canopy_m=0),
        {"attributes": {"asset_id": "ST_3", "status": "Tree", "park_tree": "False"}, "geometry": None}])
    assert [(r[0], *r[3:]) for r in rows] == [("ST_1", "Fraxinus angustifolia", 10.0, 8.0), ("ST_2", None, None, None)]


def test_a_wodonga_size_its_own_notes_call_a_sample_value_is_not_taken():
    rows = vt.wodonga_rows([
        wodonga(),
        wodonga(height=1.3, canopy_cover=None, treenotes="canopy and height are sample value for this tree."),
        wodonga(height=1.0, treenotes="Height is sample value."),
        wodonga(treenotes="Resident pruned ; canopy is sample value"),
        wodonga(genus=None, species=None, commonname="Capital Pear", treenotes=None)])
    assert [r[4] for r in rows] == [14.2, None, None, 14.2, 14.2]
    assert [r[5] for r in rows] == [7.5, None, 7.5, None, 7.5]
    assert rows[4][3] == "Capital Pear" and species.street_family(rows[4][3]) == species.DECIDUOUS


@pytest.mark.parametrize("fetch, council, feature, first", [
    (vt.latrobe_trees, "Latrobe", latrobe, "park_tree = 'False' AND OBJECTID > 0"),
    (vt.wodonga_trees, "Wodonga", wodonga, "1=1 AND tree_OBJECTID > 0")])
def test_an_arcgis_layer_is_read_by_its_object_id(monkeypatch, fetch, council, feature, first):
    layer, oid, _, _ = vt.LAYERS[council]
    asked = []

    class Reply:
        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    def get(url, params=None, **kwargs):
        if url == layer:
            return Reply({"editingInfo": {"dataLastEditDate": 1798194068336}})
        asked.append(params)
        k = len(asked)
        return Reply({"features": [feature(**{oid: 10 * k})], "exceededTransferLimit": k < 3})

    monkeypatch.setattr(kl, "_get", get)
    rows, modified = fetch((1.0, 2.0, 3.0, 4.0))
    assert len(rows) == 3 and modified == "2026-12-25"
    assert asked[0]["where"] == first and asked[2]["where"].endswith(f"{oid} > 20")
    assert asked[0]["geometry"] == "1.0,2.0,3.0,4.0" and asked[0]["outSR"] == 28355


def test_a_failed_page_stops_the_mirror_rather_than_leaving_trees_out(monkeypatch):
    class Reply:
        def json(self):
            return {"error": {"code": 500}}

    monkeypatch.setattr(kl, "_get", lambda *a, **k: Reply())
    with pytest.raises(RuntimeError, match="Latrobe's street trees"):
        vt.latrobe_trees()


@pytest.mark.parametrize("at, source, holder", [
    (GEELONG, stp.GEELONG_TREES, "© City of Greater Geelong"),
    (TRARALGON, stp.LATROBE_TREES, "© Latrobe City Council"),
    (WODONGA, stp.WODONGA_TREES, "© City of Wodonga")])
def test_a_road_there_reads_its_own_council_s_trees_from_the_mirror(tmp_path, at, source, holder):
    path = tmp_path / "kerb_lines.sqlite"
    kl.write_mirror(path, {}, {}, trees={
        s: [(1, *p, "Platanus x acerifolia", 12.0, 8.0)]
        for s, p in ((stp.GEELONG_TREES, GEELONG), (stp.LATROBE_TREES, TRARALGON), (stp.WODONGA_TREES, WODONGA))})
    box = (at[0] - 100, at[1] - 100, at[0] + 100, at[1] + 100)
    got = regions.australia(55).street_trees([box], replace(config.load(), kerb_lines=str(path)))
    assert len(got) == 1 and got.sources == {source}
    assert np.allclose(got.xy[0], at)
    assert [a.holder for a in got.attributions()] == [holder]
    assert source not in stp.OWN_KERBS  # no kerb lines of its own: its trees say which roads are its own
    assert source in stp.VERGES_M  # and they stand out on its nature strips, behind the footpath as drawn


@pytest.mark.parametrize("name, family", [
    ("HESPEROCYPARIS MACROCARPA", species.CONIFER), ("Arbutus unedo", species.BROADLEAF),
    ("LIGUSTRUM VULGARE", species.BROADLEAF), ("CORYMBIA FICIFOLIA", species.DRY_SMOOTH),
    ("ALLOCASUARINA VERTICILLATA", species.SHE_OAK), ("PYRUS CALLERYANA", species.DECIDUOUS)])
def test_the_councils_common_trees_have_a_family(name, family):
    assert species.street_family(name) == family
