"""South Australian councils' kerbs and street trees (`providers.councils.south_australia`), from made-up files in the
councils' own formats: nothing here reads their servers."""

import io
import struct
import zipfile
from types import SimpleNamespace

import pytest
import shapely
from pyproj import Transformer

from mapcreator import regions
from mapcreator.core.species import street_family
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import south_australia as sa
from mapcreator.providers.councils import street_trees as stp

ADELAIDE = (280500.0, 6132500.0)  # in the City of Adelaide, EPSG:28354
CSV_HEAD = ("Asset ID (Identifier),Species Name (Inspection),Height (Inspection),"
            "Easting (Location/Map Coordinates),Northing (Location/Map Coordinates)\n")


def shapefile(records, column="Kerb_Type", kind=3) -> bytes:
    """A zipped polyline shapefile: `records` of (type, [parts of points]); no parts is a null shape."""
    shp, rows = b"", b""
    for n, (name, parts) in enumerate(records, 1):
        if parts:
            points = [p for part in parts for p in part]
            starts = [sum(len(q) for q in parts[:i]) for i in range(len(parts))]
            body = struct.pack("<i4d2i", kind, 0, 0, 0, 0, len(parts), len(points))
            body += struct.pack(f"<{len(starts)}i", *starts) + b"".join(struct.pack("<2d", *p) for p in points)
        else:
            body = struct.pack("<i", 0)
        shp += struct.pack(">2i", n, len(body) // 2) + body
        rows += b" " + b"%-5d" % n + name.encode().ljust(10)
    fields = b"".join(f.encode().ljust(11, b"\0") + b"C" + bytes(4) + bytes([w]) + bytes(15)
                      for f, w in (("OBJECTID", 5), (column, 10)))
    header = 32 + len(fields) + 1
    dbf = b"\x03" + bytes(3) + struct.pack("<IHH", len(records), header, 16) + bytes(20) + fields + b"\r" + rows
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("Kerbs.shp", bytes(100) + shp)
        z.writestr("Kerbs.dbf", dbf + b"\x1a")
    return out.getvalue()


def test_adelaide_s_kerbs_are_read_from_its_shapefile_by_type():
    a, b, c = [(0.0, 0.0), (10.0, 0.0)], [(20.0, 0.0), (30.0, 0.0), (40.0, 5.0)], [(0.0, 9.0), (10.0, 9.0)]
    got = sa.adelaide_kerbs(shapefile([("KWTUPR", [a, b]), ("WTABLE", [a]), ("KWTROV", []), ("K-UPR", [c]), ("", [a]),
                                       ("DRVWAY", [c])]))
    assert [(k, list(line.coords)) for k, line in got] == [
        (kl.KERB, a), (kl.KERB, b), (kl.ISLAND, c), (kl.KERB, c)]


def test_a_shapefile_of_another_kind_or_without_the_type_is_refused():
    line = [("KWTUPR", [[(0.0, 0.0), (1.0, 0.0)]])]
    with pytest.raises(ValueError, match="not lines"):
        sa.adelaide_kerbs(shapefile(line, kind=5))
    with pytest.raises(ValueError, match="no Kerb_Type"):
        sa.adelaide_kerbs(shapefile(line, column="Type"))


def test_the_kinds_are_the_kerb_lines_own():
    kinds = {*sa.ADELAIDE_TYPES.values(), *sa.PORT_ADELAIDE_TYPES.values()}
    assert kinds == {kl.KERB, kl.EDGE, kl.ISLAND}


def test_port_adelaide_s_closed_kerbs_are_islands(monkeypatch):
    def feature(kind, *points):
        return {"CurbTypeDesc": kind}, shapely.LineString(points)

    features = [feature("KERB AND GUTTER", (0, 0), (10, 0)), feature("EDGE BEAM", (0, 5), (10, 5)),
                feature("SPOON DRAIN", (0, 6), (10, 6)),
                feature("KERB ONLY - UPRIGHT", (0, 0), (5, 0), (5, 5), (0, 0))]
    monkeypatch.setattr(kl, "layer_features", lambda *a, **k: features)
    assert [k for k, _ in sa.port_adelaide_lines()] == [kl.KERB, kl.EDGE, kl.ISLAND]


def test_adelaide_s_trees_keep_their_height_and_drop_slips():
    rows = sa.adelaide_rows(CSV_HEAD + "T1,Platanus x acerifolia,12,280500.5,6132500\n"
                                       "T2,Not Identified,900,280501,6132500\nT3,Ficus,5,,\n")
    assert rows == [("T1", 280500.5, 6132500.0, "Platanus x acerifolia", 12.0, None),
                    ("T2", 280501.0, 6132500.0, None, None, None)]


def test_burnside_s_trees_spread_through_their_height_band_the_same_way_every_time():
    def tree(n, band, name="Jacaranda mimosifolia", at=(138.64, -34.94)):
        return {"properties": {"TreeID": n, "BotanicalN": name, "TreeHeight": band},
                "geometry": {"coordinates": list(at)} if at else None}

    trees = [tree(n, "5-10m") for n in range(200)]
    heights = [r[4] for r in sa.burnside_rows({"features": trees})]
    assert heights == [r[4] for r in sa.burnside_rows({"features": trees[::-1]})][::-1]
    assert 5.0 <= min(heights) < 5.5 and 9.5 < max(heights) <= 10.0
    odd = sa.burnside_rows({"features": [tree(1, None), tree(2, "5-10m", "Vacant"), tree(3, "5-10m", at=None)]})
    assert [(r[0], r[4]) for r in odd] == [("1", None)]


def test_prospect_s_trees_get_a_botanical_name_and_its_blank_rows_are_dropped():
    rows = sa.prospect_rows("Species Name,Longitude,Latitude\nQueensland  Box,138.6,-34.88\n,,\n"
                            "Jacaranda,138.6,-34.88\nJacaranda,38.6,-34.88\n")
    assert [r[3] for r in rows] == ["Lophostemon confertus", "Jacaranda"]
    x, y = Transformer.from_crs(7844, sa.EPSG, always_xy=True).transform(138.6, -34.88)
    assert rows[0][1:3] == pytest.approx((x, y))


def test_data_sa_s_newest_file_in_a_format_is_the_one_read(monkeypatch):
    def listed(form, name, changed, host=sa.DATA_SA):
        return {"format": form, "url": f"{host}/dataset/{name}", "last_modified": changed}

    files = [listed("CSV", "old.csv", "2016-06-30"), listed("CSV", "new.csv", "2020-01-01"),
             listed("SHP", "new.zip", "2021-01-01"), listed("CSV", "else.csv", "2022-01-01", "https://example.org")]
    monkeypatch.setattr(kl, "_get", lambda *a, **k: SimpleNamespace(json=lambda: {"result": {"resources": files}}))
    assert sa.data_sa_url("trees", "csv", "test") == f"{sa.DATA_SA}/dataset/new.csv"
    with pytest.raises(RuntimeError, match="no GeoJSON"):
        sa.data_sa_url("trees", "GeoJSON", "test")


def test_every_name_given_to_prospect_s_trees_has_a_family():
    unknown = street_family("no such tree")
    assert [n for n in sa.PROSPECT_NAMES.values() if street_family(n) == unknown] == []


def test_the_adelaide_region_reads_the_councils_from_the_mirror(tmp_path):
    (x, y), path = ADELAIDE, tmp_path / "kerbs.sqlite"
    line = shapely.LineString([(x, y), (x + 10, y)])
    kl.write_mirror(path, {kl.ADELAIDE: [(kl.KERB, line)]}, {},
                    trees={stp.ADELAIDE_TREES: [("T1", x, y + 2, "Platanus", 9.0, None)]})
    box, region = (x - 50, y - 50, x + 50, y + 50), regions.australia(54)
    settings = SimpleNamespace(kerb_lines=str(path))
    assert region.kerb_lines([box], settings).sources == {kl.ADELAIDE}
    assert len(region.street_trees([box], settings)) == 1
    far = (x + 90000, y, x + 90100, y + 100)
    assert not region.kerb_lines([far], settings).sources


def test_each_council_is_credited_and_its_area_is_in_zone_54():
    for source in (kl.ADELAIDE, kl.PORT_ADELAIDE):
        assert kl.SOURCE_EPSG[source] == sa.EPSG and "4.0" in kl.ATTRIBUTIONS[source].licence
    for source in (stp.ADELAIDE_TREES, stp.BURNSIDE_TREES, stp.PROSPECT_TREES):
        assert stp.AREAS[source][0] == sa.EPSG and "4.0" in stp.ATTRIBUTIONS[source].licence
