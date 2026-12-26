"""Waverley Council's kerbs and parking (`providers.councils.waverley`): its shapefile read, the signs' words to a
restriction, and both mirrored in MGA56 beside the other councils' lines."""

import io
import struct
import zipfile
from dataclasses import replace

import pytest
import shapely

from mapcreator import config
from mapcreator.core import parking
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import waverley as wv
from mapcreator.regions import australia
from tests.test_melbourne_bays import FACE, project

X, Y = 340000.0, 6248000.0  # Bondi, MGA56
BOX = (X - 10.0, Y - 20.0, X + 210.0, Y + 20.0)
PRJ = 'PROJCS["GDA_1994_MGA_Zone_56",GEOGCS["GCS_GDA_1994"]]'


def line(x0=0.0, x1=60.0, y=5.0, x=X, y0=Y):
    return shapely.LineString([(x + x0, y0 + y), (x + x1, y0 + y)])


def bay(rules, spaces=0, paid=0, ln=None):
    return wv.restriction(1, rules, spaces, paid, ln or line())


# -- the signs' words --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rules,want", [
    ("P120 8am-10pm, allowed permit holders area 4", ("roaptl", "120", None, "8am", None, "10pm")),
    ("P15 8am-4pm mon-fri, P15 8.30am-6pm sat-sun, no stopping 4pm-6.30pm mon-fri",
     ("roaptl", "15", "mon", "8am", "fri", "4pm")),
    ("P30 8am-12pm, P60 12pm-8pm, allowed permit holders area 22", ("roaptl", "60", None, "12pm", None, "8pm")),
    ("bondi beach parking area P240 7am-7pm, allowed beach permit holders", ("roaptl", "240", None, "7am", None, "7pm")),
    ("loading zone 8.30am-6pm mon-fri, loading zone, P60 8.30am-12.30pm sat",
     ("roaldzn", None, "mon", "8.30am", "fri", "6pm")),  # the second is what's left of the first
    ("P30 8am-4pm, no stopping, allowed at other times police vehicles", ("roaptl", "30", None, "8am", None, "4pm")),
    ("no stopping", ("roanostd", None, None, None, None, None)), ("bus zone", ("roabuszon", None, None, None, None, None)),
    ("mobility parking", ("roadis", None, None, None, None, None)),
    ("P motor bikes only", ("roamp", None, None, None, None, None))])
def test_the_panel_that_holds_longest_on_weekdays_is_the_one_shown(rules, want):
    r = bay(rules)
    assert (r.type, r.park_time, r.day_from, r.time_from, r.day_to, r.time_to) == want
    assert r.signed and not r.yellow


@pytest.mark.parametrize("rules", ["", None, "unrestricted", "mail zone", "tourist coach parking", "allowed car share"])
def test_words_that_say_no_restriction_give_nothing(rules):
    assert bay(rules) is None


def test_only_meters_accessible_and_angle_bays_are_marked():
    assert not bay("P60 8am-6pm", spaces=10).lined
    metered = bay("P60 8am-6pm", spaces=10, paid=10)
    assert metered.type == "roameter" and metered.lined and metered.angle is None
    assert bay("mobility parking", spaces=1).lined
    angled = bay("P60 8am-6pm", spaces=23)  # 60 m: 2.6 m apart
    assert angled.angle == 90.0 and angled.lined
    assert bay("bus zone", spaces=23).angle is None


# -- the shapefile -----------------------------------------------------------------------------------------------------

def _zip(rows, prj=PRJ, kind=3):
    """A zipped shapefile of (attributes, parts) rows."""
    fields = [("Side", 10), ("Rules", 80), ("ParkData", 30), ("Paid", 8), ("Time", 8)]
    size = 1 + sum(w for _, w in fields)
    dbf = struct.pack("<4BIHH20x", 3, 121, 5, 21, len(rows), 32 + 32 * len(fields) + 1, size)
    dbf += b"".join(n.encode().ljust(11, b"\0") + b"C" + bytes(4) + bytes([w]) + bytes(15) for n, w in fields) + b"\r"
    shp = bytes(100)
    for k, (attrs, parts) in enumerate(rows, 1):
        dbf += b" " + b"".join(str(attrs.get(n, "")).encode().ljust(w) for n, w in fields)
        pts = [p for part in parts for p in part]
        starts = [sum(len(q) for q in parts[:j]) for j in range(len(parts))]
        body = (struct.pack("<i4dii", kind, 0, 0, 0, 0, len(parts), len(pts)) + struct.pack(f"<{len(parts)}i", *starts)
                + b"".join(struct.pack("<2d", *p) for p in pts)) if parts else struct.pack("<i", 0)
        shp += struct.pack(">ii", k, len(body) // 2) + body
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for suffix, data in ((".shp", shp), (".dbf", dbf), (".prj", prj)):
            z.writestr("bays" + suffix, data)
    return out.getvalue()


def test_the_shapefile_gives_kerbs_and_the_lengths_with_parking():
    a, b = [(X, Y), (X + 30.0, Y)], [(X + 40.0, Y), (X + 50.0, Y)]
    rows = wv.read_zip(_zip([
        ({"Side": "North", "Rules": "P60  8am-6pm", "ParkData": "available parking data", "Paid": 4, "Time": 4}, [a, b]),
        ({"Side": "North", "Rules": "No parking", "ParkData": "in or outside of an intersection"}, [a]),
        ({"Side": "North", "Rules": "Unrestricted", "ParkData": "available parking data", "Time": "*****"}, [b]),
        ({"Side": "CENTRE", "Rules": "P60 8am-6pm", "ParkData": "available parking data"}, [a]), ({}, [])]))
    kerbs, parked = wv.split(rows)
    assert [(k, ln.length) for k, ln in kerbs] == [(kl.KERB, 30.0), (kl.KERB, 10.0), (kl.KERB, 30.0), (kl.KERB, 10.0)]
    assert [(rules, spaces, paid, ln.length) for rules, spaces, paid, ln in parked] == [
        ("P60 8am-6pm", 6, 3, 30.0), ("P60 8am-6pm", 2, 1, 10.0)]


def test_a_shapefile_in_another_projection_or_of_another_shape_is_refused():
    row = [({"Side": "North"}, [[(X, Y), (X + 1.0, Y)]])]
    with pytest.raises(ValueError, match="zone 56"):
        wv.read_zip(_zip(row, prj='PROJCS["GDA_1994_MGA_Zone_55"]'))
    with pytest.raises(ValueError, match="type 5"):
        wv.read_zip(_zip(row, kind=5))


def test_the_zip_is_found_by_name_in_the_hub_s_catalogue():
    def package(*resources):
        return {"result": {"resources": [{"name": n, "url": u} for n, u in resources]}}

    url = "https://opendata.transport.nsw.gov.au/data/x/bays.zip"
    assert wv.zip_url(package(("Seats", "https://opendata.transport.nsw.gov.au/s.zip"), (wv.RESOURCE, url))) == url
    for wrong in (package(), package((wv.RESOURCE, "http://elsewhere.example/bays.zip"))):
        with pytest.raises(RuntimeError, match="catalogue"):
            wv.zip_url(wrong)


# -- the mirror and the region -----------------------------------------------------------------------------------------

def test_mga_zone_56_reads_waverley_s_kerbs_and_parking_and_zone_55_never_does(tmp_path):
    path = tmp_path / "m.sqlite"
    # Hobart's zone-55 line lies where the box is, by its numbers alone.
    kl.write_mirror(path, {kl.WAVERLEY: [(kl.KERB, line())], kl.HOBART: [(kl.KERB, line(y=-5.0))]},
                    {kl.WAVERLEY: {"url": wv.PAGE}}, waverley_bays=[("P60 8am-6pm", 10, 0, line())])
    settings = replace(config.load(), cache_dir=tmp_path, work_dir=tmp_path, kerb_lines=str(path))
    region = australia(56)
    got = region.kerb_lines([BOX], settings)
    assert [(s, ln.bounds) for s, _, ln in got.lines] == [(kl.WAVERLEY, line().bounds)] and got.sources == {kl.WAVERLEY}
    assert [a.holder for a in got.attributions()] == ["© Waverley Council"]
    use = region.kerb_use([BOX], settings)
    assert [(r.type, r.spaces) for r in use.restrictions] == [("roaptl", 10)]
    assert [a.holder for a in use.attributions()] == ["© Waverley Council"]
    assert kl.areas_for(BOX, 56 + 28300) == [kl.WAVERLEY] and kl.areas_for(BOX) == []
    assert not kl.read(path, BOX, 28350).lines
    assert region.kerb_lines([BOX], replace(settings, kerb_lines="")) is None
    assert region.kerb_lines([(330000.0, 6250000.0, 330100.0, 6250100.0)], settings) is None  # another council's


def test_a_mirror_without_waverley_leaves_its_kerbs_to_the_rule(tmp_path):
    path = tmp_path / "old.sqlite"
    kl.write_mirror(path, {kl.HOBART: [(kl.KERB, line())]}, {})
    settings = replace(config.load(), kerb_lines=str(path))
    assert not australia(56).kerb_lines([BOX], settings).lines
    assert wv.read(path, BOX) is None and australia(56).kerb_use([BOX], settings) is None


# -- through core.parking ----------------------------------------------------------------------------------------------

def test_a_time_limit_is_signed_on_its_own_kerb_and_not_marked():
    (z,) = project([bay("P120 8am-6pm mon-sat", 10, 0, line(100.0, 160.0, FACE - 0.5, 0.0, 0.0))])
    assert (z["side"], z["type"], z["signed"], z["lined"]) == ("L", "roaptl", True, False)
    assert parking.panel_lines(z) == ("2P", "8AM-6PM", "MON-SAT")
