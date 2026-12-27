"""The ACT Government's road and street data (`providers.act.assets`): its layers into the mirror and out of it, the
regions that read it, and what its kerbs and street trees change beside a road."""

import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from mapcreator.core import kerbs
from mapcreator.core import street_trees as st
from mapcreator.core.road_survey import CONCRETE, RAIL, WIRE
from mapcreator.providers import parcels
from mapcreator.providers.act import assets
from mapcreator.providers.act import speed_zones as act_zones
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import street_trees as stp
from mapcreator.providers.speed_zones import Zone
from mapcreator.regions import australia, region_for
from tests.test_kerbs import plan_of, straight

X, Y = 693000.0, 6090000.0  # Canberra, in EPSG:7855 (and to a metre or two in 28355)
CIVIC = (149.13, -35.28)


def zone(oid, speed, way="ASCENDING", path=((0, 0), (100, 0)), name="DUFFY STREET"):
    return {"attributes": {"OBJECTID": oid, "ROAD_NAME": name, "SPEED_ZONE": speed, "CARRIAGEWAY": way},
            "geometry": {"paths": [[[X + x, Y + y] for x, y in path]]}}


def kerb(kind="KERB AND GUTTER", path=((0, 0), (100, 0)), state="ACTIVE"):
    return {"attributes": {"ASSET_SUB_TYPE": kind, "OPERATIONAL_STATE": state},
            "geometry": {"paths": [[[X + x, Y + y] for x, y in path]]}}


# -- the layers' features ----------------------------------------------------------------------------------------------

def test_the_data_moves_with_osm_s_roads():
    """A place's GDA94 longitude and latitude, read as OSM's are, lands where the layer's own point is put."""
    (got,) = assets.to_road_frame([(X, Y)])
    lon, lat = Transformer.from_crs(7855, 4283, always_xy=True).transform(X, Y)
    assert got == pytest.approx(region_for(*CIVIC).to_xy().transform(lon, lat), abs=1e-3)
    true = Transformer.from_crs(7855, 28355, always_xy=True).transform(X, Y)
    assert 1.0 < np.hypot(*(got - true)) < 2.0


def test_a_road_s_two_directions_are_one_zone_with_a_limit_each_way():
    (z,) = assets.zones_from([zone(1, "60"), zone(2, "80", "DESCENDING", ((100, 0), (0, 0)))])
    assert (z.forward, z.backward, z.name) == (60, 80, "Duffy Street")
    assert z.line.coords[0][0] < z.line.coords[-1][0]
    # A few descending lines are drawn the ascending way: still the other direction's.
    (z,) = assets.zones_from([zone(1, "60"), zone(2, "80", "DESCENDING")])
    assert (z.forward, z.backward) == (60, 80)


@pytest.mark.parametrize("speed", ["SCHOOL ZONE", "15", "", None])
def test_school_zones_and_unsigned_limits_are_left_to_osm(speed):
    assert assets.zones_from([zone(1, speed)]) == []


def test_a_line_with_two_limits_one_way_is_left_out():
    got = assets.zones_from([zone(1, "60"), zone(2, "80"), zone(3, "50", path=((0, 50), (100, 50)))])
    assert [z.forward for z in got] == [50]


def test_kerbs_are_told_from_bare_edges_and_from_islands():
    ring = [(40, 2), (60, 2), (60, 4), (40, 4), (40, 2)]
    island = {"geometry": {"rings": [[[X + x, Y + y] for x, y in ring]]}}
    got = assets.kerbs_from([kerb(), kerb("EDGE OF BITUMEN"), kerb(path=ring), kerb("KERB AND GUTTER", state="REMOVED"),
                             kerb("A TYPE NOT KNOWN YET")], [island])
    assert [kind for kind, _ in got] == [kl.OUTER, kl.EDGE, kl.ISLAND]
    assert [kind for kind, _ in assets.kerbs_from([kerb(path=ring)])] == [kl.OUTER]  # no islands' outlines to tell by


def test_trees_have_the_best_name_given():
    def tree(asset, botanical, genus, geometry=True):
        return {"attributes": {"ASSET_ID": asset, "BOTANICAL_NAME": botanical, "GENUS": genus},
                "geometry": {"x": X, "y": Y} if geometry else None}

    got = assets.trees_from([tree(1, "Quercus palustris", "Quercus"), tree(2, None, "Eucalyptus"),
                             tree(3, "Unknown", " "), tree(4, "Ulmus parvifolia", "Ulmus", geometry=False)])
    assert [(r[0], r[3]) for r in got] == [(1, "Quercus palustris"), (2, "Eucalyptus"), (3, None)]
    assert assets.trees_from([]) == []


def test_lights_are_columns_with_a_height():
    def light(height, arm=1.5, count=1, kind="RIGID COLUMN"):
        return {"attributes": {"COLUMN_TYPE": kind, "COLUMN_HEIGHT": height, "OUTREACH_ARM_COUNT": count,
                               "OUTREACH_ARM_LENGTH": arm}, "geometry": {"x": X, "y": Y}}

    got = assets.lights_from([light(12, 4.5), light(6.5, 1.5, 0), light(3.5, None, None), light(None),
                              light(6.5, kind="UNDERPASS")])
    assert [r[2:] for r in got] == [(12.0, 4.5), (6.5, 0.0), (3.5, 0.0)]


def test_barriers_are_read_from_web_mercator_too():
    """Their layer says it's in MGA like the others, but its coordinates are Web Mercator's, over GDA94."""
    def barrier(kind, path):
        return {"attributes": {"ASSET_SUB_TYPE": kind}, "geometry": {"paths": [path]}}

    ends = [(X, Y), (X + 100, Y)]
    lon, lat = Transformer.from_crs(7855, 4283, always_xy=True).transform(*zip(*ends))
    mercator = [list(p) for p in zip(*Transformer.from_crs(4326, 3857, always_xy=True).transform(lon, lat))]
    assert mercator[0][0] > assets.MGA_MOST_M
    got = assets.barriers_from([barrier("CORRUGATED METAL GUARDRAIL", mercator), barrier("CONCRETE BARRIER", ends),
                                barrier("CABLE GUARDRAIL", ends), barrier("GATE", ends), barrier(None, ends)])
    assert [kind for kind, _ in got] == [RAIL, CONCRETE, WIRE]
    a, b = (shapely.get_coordinates(line) for _, line in got[:2])
    assert a == pytest.approx(b, abs=0.01) and got[0][1].length == pytest.approx(100, abs=0.1)


# -- the mirror --------------------------------------------------------------------------------------------------------

@pytest.fixture
def mirror(tmp_path):
    path = tmp_path / "act.sqlite"
    line = shapely.LineString([(X, Y), (X + 100, Y)])
    far = shapely.LineString([(X + 5000, Y), (X + 5100, Y)])
    assets.write_mirror(
        path, zones=[Zone(1, "", "", "Duffy Street", 60, 50, line), Zone(2, "", "", "Far", 80, None, far)],
        kerbs=[(kl.OUTER, line), (kl.ISLAND, line), (kl.EDGE, far)],
        trees=[(7, X, Y, "Quercus palustris"), (None, X + 1, Y, None), (9, X + 5000, Y, None)],
        lights=[(X, Y + 6, 10.5, 3.0), (X + 5000, Y, 6.5, 1.5)], barriers=[(WIRE, line), (RAIL, far)],
        parcels=[shapely.box(X, Y, X + 20, Y + 30)], meta={"zones": {"fetched": "2026-12-26", "modified": "2026-12-01"}})
    return path


BOX = (X - 10, Y - 10, X + 110, Y + 40)


def test_the_mirror_is_read_by_box(mirror):
    (z,) = assets.speed_zones(mirror, BOX).zones
    assert (z.name, z.forward, z.backward, z.line.length) == ("Duffy Street", 60, 50, 100.0)
    got = assets.kerb_lines(mirror, BOX)
    assert [(c, kind) for c, kind, _ in got.lines] == [(kl.ACT, kl.OUTER), (kl.ACT, kl.ISLAND)] and got.sources == {kl.ACT}
    trees = assets.street_trees(mirror, BOX)
    assert trees.species.tolist() == ["Quercus palustris", None] and trees.sources == {stp.ACT_TREES}
    assert assets.street_lights(mirror, BOX).tolist() == [[X, Y + 6, 10.5, 3.0]]
    assert [(kind, line.length) for kind, line in assets.barriers(mirror, BOX)] == [(WIRE, 100.0)]
    (lot,) = assets.lots(BOX, 28355, SimpleNamespace(act_assets=str(mirror)))
    assert lot.area == 600
    nowhere = (0, 0, 1, 1)
    assert not assets.kerb_lines(mirror, nowhere).sources and not assets.street_trees(mirror, nowhere).sources
    con = sqlite3.connect(mirror)
    assert con.execute("SELECT licence, modified, features FROM sources WHERE name = 'zones'").fetchone() == (
        "CC BY 4.0", "2026-12-01", 2)
    con.close()


def test_zones_are_given_in_the_build_s_own_zone(mirror):
    """A road planned in zone 56 (its middle beyond 150 E) still reads the ACT's zones, in its own coordinates."""
    to56 = Transformer.from_crs(28355, 28356, always_xy=True)
    (x0, x1), (y0, y1) = to56.transform([X - 10, X + 110], [Y - 10, Y + 40])
    (z,) = act_zones.read(mirror, (min(x0, x1) - 20, min(y0, y1) - 20, max(x0, x1) + 20, max(y0, y1) + 20), 28356).zones
    assert z.line.coords[0] == pytest.approx(to56.transform(X, Y), abs=0.01)


def test_a_mirror_of_another_format_is_refused(mirror):
    con = sqlite3.connect(mirror)
    con.execute("UPDATE meta SET value = '99' WHERE key = 'format_version'")
    con.commit()
    con.close()
    with pytest.raises(ValueError, match="build it again"):
        assets.kerb_lines(mirror, BOX)


def test_a_layer_is_paged_and_a_short_answer_refused():
    def get(url, params):
        if "resultOffset" in params:
            asked.append(params["resultOffset"])
            return {"features": [{"id": k} for k in range(params["resultOffset"], min(params["resultOffset"] + 1000, have))]}
        return {"count": 2500} if "returnCountOnly" in params else {"editingInfo": {"dataLastEditDate": 1766707200000}}

    asked, have = [], 2500
    features, modified = assets.fetch("zones", get)
    assert [f["id"] for f in features] == list(range(2500)) and sorted(asked) == [0, 1000, 2000]
    assert modified == "2025-12-26"
    have = 2100
    with pytest.raises(RuntimeError, match="2100 features of 2500"):
        assets.fetch("zones", get)


# -- the regions -------------------------------------------------------------------------------------------------------

@pytest.fixture
def no_nsw_lots(monkeypatch):
    """New South Wales's lots are asked for too, as Canberra is near its border: from its server, which can be down."""
    monkeypatch.setattr(parcels, "arcgis_features", lambda *a, **k: [])


def _settings(**kw):
    from dataclasses import replace

    from mapcreator import config

    return replace(config.load(), act_assets="", nsw_speed_limits="", vic_speed_limits="", kerb_lines="", **kw)


def test_the_region_reads_and_credits_the_act_s_data(mirror, no_nsw_lots):
    region = australia(55)
    from dataclasses import replace

    s = replace(_settings(), act_assets=str(mirror))
    zones = region.speed_limits([BOX], s)
    assert [(z.source, z.forward) for z in zones.zones] == [("ACT", 60)]
    assert region.speed_limits_attributions["ACT"].holder == "© Australian Capital Territory"
    assert len(region.kerb_lines([BOX], s).lines) == 2 and len(region.street_trees([BOX], s)) == 2
    assert region.street_lights([BOX, BOX], s).shape == (1, 4)  # a column in two boxes is one
    survey = region.road_survey([BOX], s)
    assert [(b.kind, b.source) for b in survey.barriers] == [(WIRE, "ACT")] and not survey.stretches
    assert not survey.complete  # other agencies' barriers may be missing from it
    assert region.road_survey_attributions["ACT"] is assets.BARRIERS_ATTRIBUTION
    lots = region.parcels(BOX, s)
    assert len(lots) == 1 and [a.dataset for a in lots.attributions] == [assets.PARCELS_ATTRIBUTION.dataset]
    for a in (region.street_lights_attribution, assets.ZONES_ATTRIBUTION, assets.PARCELS_ATTRIBUTION,
              assets.BARRIERS_ATTRIBUTION, kl.ATTRIBUTIONS[kl.ACT],
              stp.ATTRIBUTIONS[stp.ACT_TREES]):
        assert a.licence == "CC BY 4.0" and a.redistributable and a.holder == "© Australian Capital Territory"


def test_without_the_mirror_the_act_is_built_as_before(no_nsw_lots):
    region, s = australia(55), _settings()
    assert region.speed_limits([BOX], s) is None and region.street_trees([BOX], s) is None
    assert region.street_lights([BOX], s) is None and region.kerb_lines([BOX], s) is None and not region.parcels(BOX, s)
    assert region.road_survey([BOX], s) is None


def test_the_act_s_outline_holds_canberra_and_not_its_neighbours():
    from mapcreator.regions.states import ACT, NSW

    for lon, lat in (CIVIC, (149.07, -35.42), (149.09, -35.18), (149.0, -35.75)):  # Tuggeranong, Gungahlin, Namadgi
        assert ACT.contains(shapely.Point(lon, lat))
    for lon, lat in ((148.91, -34.84), (149.35, -35.55), (149.2, -36.23), (148.22, -35.3)):  # Yass, Cooma, Tumut
        assert not ACT.contains(shapely.Point(lon, lat))
    assert NSW.contains(ACT)


# -- its kerbs beside a road -------------------------------------------------------------------------------------------

def lines(*kinds_and_offsets, x0=0.0, x1=1000.0):
    return kl.KerbLines([(kl.ACT, kind, shapely.LineString([(x0, y), (x1, y)])) for kind, y in kinds_and_offsets],
                        {kl.ACT})


def faces(p, i=500):
    return tuple(float(p.half[side][i]) + kerbs.CHANNEL_M for side in "LR")


def test_a_road_off_the_middle_of_its_own_kerbs_is_centred_between_them():
    p = plan_of(council=lambda boxes: lines((kl.OUTER, 5.0), (kl.OUTER, -2.8)))
    assert faces(p) == pytest.approx((3.9, 3.9), abs=0.05)
    # Further off than the map's line can be: the rest is the road's own (a parking lane).
    p = plan_of(council=lambda boxes: lines((kl.OUTER, 8.0), (kl.OUTER, -3.0)))
    assert faces(p) == pytest.approx((8.0 - kerbs.COUNCIL_CENTRE_M, 3.0 + kerbs.COUNCIL_CENTRE_M), abs=0.05)
    # So is one whose source doesn't tell a road's own kerbs from its islands'.
    p = plan_of(council=lambda boxes: lines((kl.KERB, 5.0), (kl.KERB, -2.8)))
    assert faces(p) == pytest.approx((3.9, 3.9), abs=0.05)


def test_a_road_with_one_kerb_missing_for_a_while_moves_as_beside_it():
    s, xy, heading = straight()
    idx = np.arange(0, 1001, 10)
    one = lines((kl.OUTER, 5.0)).kind(kl.OUTER)
    other = lines((kl.OUTER, -3.0), x1=500).kind(kl.OUTER)
    got = kerbs._centred(kerbs.council_sides(xy, heading, idx, [], [], one + other), idx.astype(float))
    assert got["L"][0][10] == pytest.approx(4.0) and got["R"][0][10] == pytest.approx(4.0)
    assert got["L"][0][60] == pytest.approx(4.0)  # 100 m past the other kerb's end
    assert got["L"][0][70] == pytest.approx(5.0)  # 200 m past it: nothing to go by
    assert np.isnan(got["R"][0][60])


def test_a_known_outer_kerb_counts_nearer_than_one_that_may_be_an_island_s():
    s, xy, heading = straight(11)
    at = np.arange(11)
    near = lines((kl.OUTER, 1.8)).kind(kl.OUTER)
    assert np.isnan(kerbs.council_sides(xy, heading, at, near, [])["L"][0]).all()
    assert kerbs.council_sides(xy, heading, at, [], [], near)["L"][0] == pytest.approx(1.8)


def test_an_island_s_kerb_is_the_edge_of_a_one_way_road_only():
    council = lines((kl.OUTER, 5.0), (kl.ISLAND, -3.0), (kl.OUTER, -12.0))
    two_way = plan_of({"highway": "secondary"}, council=lambda boxes: council)
    assert faces(two_way)[1] > 10
    one_way = plan_of({"highway": "secondary", "oneway": "yes"}, council=lambda boxes: council)
    assert faces(one_way) == pytest.approx((4.0, 4.0), abs=0.05)


# -- its trees ---------------------------------------------------------------------------------------------------------

def test_trees_on_a_wide_verge_are_the_road_s_and_replace_the_generic_ones_there():
    p = plan_of(council=lambda boxes: lines((kl.OUTER, 4.0), (kl.OUTER, -4.0)))
    s, xy, heading = straight()
    kb = kerbs.Kerbs.from_section(kerbs.arrays(p))
    for side in "LR":  # the reserve's edge is 7 m back; the paved path is 1.5 m of it
        kb.path[side] = np.full(len(s), 7.0)
        kb.paved[side] = np.full(len(s), kerbs.PATH_DEFAULT_M)
    kb.path["R"] = np.full(len(s), kerbs.PATH_DEFAULT_M)
    sides = {side: kb.k[side] > 0.5 for side in "LR"}
    points = np.array([[400, 4.0 + 5.0], [420, -4.0 - 5.0], [440, 4.0 + 9.0]])
    halves, h = (p.half["L"], p.half["R"]), np.full(3, 8.0)
    verge_m = stp.VERGES_M[stp.ACT_TREES]
    plain = st.place(points, h, xy, heading, *halves, kb, sides)
    assert 1 not in plain.index  # past a footpath's width behind the kerb
    grass = st.on_verges(kb)
    assert grass.path["L"][500] == kerbs.PATH_DEFAULT_M and kb.path["L"][500] == 7.0
    got = st.place(points, h, xy, heading, *halves, grass, sides, None, verge_m)
    assert got.index.tolist() == [0, 1] and got.behind_m == pytest.approx([5.0, 5.0], abs=0.05)
    # One at the kerb goes behind the paved path, trunk and all, where grass is; in wide paving it stays at the kerb.
    at_kerb, tall = np.array([[460, 4.0 + 0.9], [480, 4.0 - 0.6]]), np.array([20.0, 8.0])
    got = st.place(at_kerb, tall, xy, heading, *halves, grass, sides, None, verge_m)
    assert got.index.tolist() == [0, 1]
    assert (got.behind_m - tall * st.TRUNK_PER_M > kerbs.PATH_DEFAULT_M).all() and got.behind_m.max() < 2.3
    paved = kerbs.Kerbs(kb.k, {side: np.full(len(s), 4.0) for side in "LR"}, kb.paved, kb.concrete)
    got = st.place(at_kerb, tall, xy, heading, *halves, paved, sides, None, verge_m)
    assert (got.behind_m <= kerbs.TREE_INTO_PATH_M).all()
    off = st.paving(xy, heading, *halves, grass)  # and no generic tree stands on the paving
    assert shapely.contains_xy(off, [460, 460], [4.9, -4.9]).all() and not shapely.contains_xy(off, 460, 6.3)
    assert not shapely.contains_xy(st.paving(xy, heading, *halves, paved), 460, 4.9)
    band = st.zone(xy, heading, *halves, grass, sides, verge_m)
    assert shapely.contains_xy(band, [400, 420], [9.0, -9.0]).all() and not shapely.contains_xy(band, 440, 13.0)
    assert not shapely.contains_xy(st.zone(xy, heading, *halves, grass, sides), 420, -9.0)
