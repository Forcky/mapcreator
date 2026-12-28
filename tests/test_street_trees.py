"""A council's street trees (`core.street_trees`, `providers.councils.street_trees`, the scenery stage's
`_street_trees`): the mirror's tables, where the trees apply and stand against the kerb and footpath, the generic trees
they replace, their species, and building on without them."""

import logging
import sqlite3

import numpy as np
import pytest
import shapely

from mapcreator.core import kerbs, scenery, species, treefx
from mapcreator.core import street_trees as st
from mapcreator.providers.councils import kerb_lines as kl
from mapcreator.providers.councils import street_trees as stp
from tests.test_kerb_lines import lines
from tests.test_kerbs import plan_of, straight

FACE = 5.0  # the council's kerb lines in `lines()`, 5 m either side of the centreline


def kerbed_road(x1=1000.0):
    """A straight town road kerbed from the council's lines at +-5 m (to x1), as section.npz would hold it."""
    p = plan_of(council=lambda boxes: lines(kerb_y=(FACE, -FACE), x1=x1))
    s, xy, heading = straight(len(p.half["L"]))
    return p, s, xy, heading, kerbs.Kerbs.from_section(kerbs.arrays(p))


def council_kerbs(x1=1000.0):
    return [ln for _, kind, ln in lines(kerb_y=(FACE, -FACE), x1=x1).lines if kind == kl.KERB]


# -- the mirror --------------------------------------------------------------------------------------------------------

def test_the_trees_go_into_the_kerb_lines_mirror_and_are_read_by_box(tmp_path):
    path = tmp_path / "kerb_lines.sqlite"
    kl.write_mirror(path, {kl.HOBART: [(kl.KERB, shapely.LineString([(0, 0), (10, 0)]))]},
                    {stp.HOBART_TREES: {"url": stp.HOBART_TREES_LAYER, "licence": "CC BY 4.0", "modified": "2018-10-11"}},
                    trees={stp.HOBART_TREES: [(74671, 1.0, 2.0, None, None, None),
                                              (74670, 5.0, 6.0, "Platanus x acerifolia", 14.0, 9.0),
                                              (1, 900.0, 900.0, None, None, None)]})
    got = stp.read(path, (0, 0, 10, 10))
    assert len(got) == 2 and got.sources == {stp.HOBART_TREES}
    order = np.argsort(got.xy[:, 0])
    assert got.xy[order].tolist() == [[1.0, 2.0], [5.0, 6.0]]
    assert got.species[order].tolist() == [None, "Platanus x acerifolia"]
    assert np.isnan(got.height[order][0]) and got.height[order][1] == 14.0 and got.crown[order][1] == 9.0
    assert [a.licence for a in got.attributions()] == ["CC BY 4.0"]
    assert len(stp.read(path, (800, 800, 1000, 1000))) == 1
    assert len(kl.read(path, (-1, -1, 20, 20)).lines) == 1  # the kerb lines read as before
    con = sqlite3.connect(path)
    row = con.execute("SELECT url, licence, modified, features FROM sources WHERE name = ?",
                      (stp.HOBART_TREES,)).fetchone()
    con.close()
    assert row == (stp.HOBART_TREES_LAYER, "CC BY 4.0", "2018-10-11", 3)


def test_a_mirror_written_before_the_trees_reads_as_none_and_another_format_is_refused(tmp_path):
    old = tmp_path / "old.sqlite"
    kl.write_mirror(old, {kl.HOBART: [(kl.KERB, shapely.LineString([(0, 0), (10, 0)]))]}, {})
    assert stp.read(old, (0, 0, 10, 10)) is None
    assert len(kl.read(old, (0, 0, 10, 10)).lines) == 1
    con = sqlite3.connect(old)
    con.execute("INSERT INTO meta VALUES ('trees_format_version', '0')")
    con.commit()
    con.close()
    with pytest.raises(ValueError):
        stp.read(old, (0, 0, 10, 10))


def test_trees_from_two_overlapping_boxes_are_each_one_tree():
    a = stp.StreetTrees.of([(1, 0.0, 0.0, None, None, None), (2, 5.0, 0.0, None, None, None)], {stp.HOBART_TREES})
    b = stp.StreetTrees.of([(2, 5.0, 0.0, None, None, None), (3, 9.0, 0.0, None, None, None)], {stp.HOBART_TREES})
    assert sorted(a.merged(b).ids.tolist()) == [1, 2, 3]


def test_the_layer_is_the_road_trees_on_the_same_arcgis_organisation_as_the_kerb_lines():
    org = kl.HOBART_LAYER.split("/rest/")[0]
    assert stp.HOBART_TREES_LAYER.startswith(org + "/rest/services/TreesWithAssetID/FeatureServer/0")
    assert stp.ROAD_TREE == "roatree"


# -- where they apply, stand and replace -------------------------------------------------------------------------------

def test_only_kerbs_of_the_council_s_own_lines_are_covered():
    p, s, xy, heading, kb = kerbed_road()
    both = st.covered(s, xy, heading, kb, council_kerbs())
    assert both["L"][200:800].all() and both["R"][200:800].all()
    half = st.covered(s, xy, heading, kb, council_kerbs(x1=500.0))  # its lines stop at x = 500 (another council's on)
    assert half["L"][300:480].all() and not half["L"][530:].any()
    none = st.covered(s, xy, heading, kb, [])  # the kerbs are another council's, or the rule's
    assert not none["L"].any() and not none["R"].any()


def test_a_tree_stands_where_it_is_or_moves_square_to_the_road_into_its_band():
    p, s, xy, heading, kb = kerbed_road()
    sides = st.covered(s, xy, heading, kb, council_kerbs())
    path = float(kb.path["L"][500])
    pts = np.array([[500, FACE + 0.9],  # in the band: stays
                    [510, FACE + 0.3],  # too near the kerb: back to 0.8 m
                    [520, FACE + 1.3],  # in the footpath: forward to 1.0 m
                    [530, FACE + path + 0.7],  # past the footpath's back edge: stays
                    [540, FACE - 0.5],  # half a metre inside our kerb (a build-out): out to 0.8 m
                    [550, FACE - 0.9],  # too far inside: left out
                    [560, FACE - 2.0],  # on the road: not the reserve's
                    [570, FACE + 3.5 + path],  # beyond the reserve: another lot's
                    [580, -(FACE + 0.9)],  # the right side
                    [1100, FACE + 0.9]])  # past the route's end
    h = np.full(len(pts), 8.0)
    got = st.place(pts, h, xy, heading, p.half["L"], p.half["R"], kb, sides)
    assert got.index.tolist() == [0, 1, 2, 3, 4, 8]
    e = st.EDGE_M  # moved into the band, a tree stands just inside it
    assert got.behind_m == pytest.approx([0.9, 0.8 + e, 1.0 - e, path + 0.7, 0.8 + e, 0.9], abs=0.02)
    assert got.xy[:, 0] == pytest.approx(pts[got.index, 0], abs=1e-6)  # moved square to the road only
    assert got.xy[-1, 1] == pytest.approx(-(FACE + 0.9), abs=0.02)
    assert got.left_out == {"too_far_to_move": 1, "on_the_road": 1}
    trees, _ = kerbs.clear_zones(xy, heading, p.half["L"], p.half["R"], kb, 4.0, 2.0)
    assert not shapely.contains_xy(trees, got.xy[:, 0], got.xy[:, 1]).any()  # every one outside the #45 clear zones


def test_beside_a_rule_s_kerb_and_a_standard_footpath_every_tree_stands_at_the_kerb():
    p, s, xy, heading, kb = kerbed_road()
    kb.path["L"][:] = kerbs.PATH_DEFAULT_M
    sides = {side: kb.k[side] > 0.5 for side in "LR"}
    pts = np.array([[500, FACE + 1.4], [510, FACE + 2.0], [520, FACE + 2.9], [530, FACE - 0.9], [540, FACE - 1.5],
                    [550, FACE + 3.5]])
    h = np.full(len(pts), 8.0)
    halves = p.half["L"], p.half["R"]
    before = st.place(pts, h, xy, heading, *halves, kb, sides)
    assert (before.behind_m > kerbs.PATH_DEFAULT_M).sum() == 3  # on the grass behind the footpath
    got = st.place(pts, h, xy, heading, *halves, kb, sides, sides)
    assert got.index.tolist() == [0, 1, 2, 3] and (got.behind_m <= kerbs.TREE_INTO_PATH_M).all()
    assert got.left_out == {"too_far_to_move": 0, "on_the_road": 1}
    trees, _ = kerbs.clear_zones(xy, heading, *halves, kb, 4.0, 2.0)
    assert not shapely.contains_xy(trees, got.xy[:, 0], got.xy[:, 1]).any()


def test_a_tall_tree_stands_far_enough_back_that_its_trunk_clears_the_kerb_s_ramp():
    p, s, xy, heading, kb = kerbed_road()
    sides = st.covered(s, xy, heading, kb, council_kerbs())
    h = np.array([5.0, 15.0, 22.0, st.MAX_HEIGHT_M])
    pts = np.column_stack([500 + 10 * np.arange(4), np.full(4, FACE + 0.8)])
    got = st.place(pts, h, xy, heading, p.half["L"], p.half["R"], kb, sides)
    trunk = st.TRUNK_PER_M * h
    assert (got.behind_m - trunk >= st.KERB_BACK_M + st.TRUNK_SLACK_M - 1e-9).all()
    assert (got.behind_m <= kerbs.TREE_INTO_PATH_M + 1e-9).all()
    assert got.behind_m[-1] > got.behind_m[0]


def test_the_street_models_trunks_fit_the_allowance():
    names = sorted({m for fam in (species.STREET, species.BROADLEAF, species.DECIDUOUS) for _, shares in treefx.FAMILY_BANDS[fam]
                    for m in shares})
    lib = treefx.library(names=names)
    for name, model in lib.items():
        assert treefx.trunk_radius(model) / model.box[0] * 1.15 <= st.TRUNK_PER_M, name
    # Every height a street tree may have is drawn by its band's models within Tree FX's size clip.
    for fam in (species.STREET, species.BROADLEAF, species.DECIDUOUS):
        lower = st.MIN_HEIGHT_M
        for upper, shares in treefx.FAMILY_BANDS[fam]:
            top = min(upper, st.MAX_HEIGHT_M)
            for m in shares:
                assert treefx.SIZE_CLIP[0] <= lower / lib[m].box[0] and top / lib[m].box[0] <= treefx.SIZE_CLIP[1], m
            lower = top


def test_a_generic_tree_beside_a_kerb_is_kept_only_where_its_trunk_clears_the_ramp():
    # Great Alpine Road's kerbed stretch: a big gum 0.85 m behind the kerb face, as the clear zones allow, had its
    # trunk's collider over the kerb's hidden ramp, and the safety net dropped it (1 Dec 2026).
    p, s, xy, heading, kb = kerbed_road(x1=600.0)  # kerbed to about 740 m
    path = float(kb.path["L"][500])
    plain = int(np.flatnonzero((kb.k["L"] < 0.5) & (kb.k["R"] < 0.5))[-50])
    pts = np.array([[500, FACE + 0.85],  # in the band, a 30 m tree: too near
                    [510, FACE + 0.85],  # in the band, an 8 m one: clear
                    [520, FACE + path + 1.0],  # past the footpath: clear
                    [530, -(FACE + 0.85)],  # the right side's band, a 30 m tree: too near
                    [plain, FACE + 0.85]])  # beside no kerb: its own clearance, as before
    h = np.array([30.0, 8.0, 30.0, 30.0, 30.0])
    got = st.clear_of_ramps(pts, h, xy, heading, p.half["L"], p.half["R"], kb)
    assert got.tolist() == [False, True, True, False, True]
    kept = got[:4]  # the kerbed ones kept
    behind = np.abs(pts[:4, 1]) - FACE
    assert (behind[kept] - st.TRUNK_PER_M * h[:4][kept] >= st.KERB_BACK_M + st.TRUNK_SLACK_M).all()
    # Every model such a tree may be drawn by has a trunk within the allowance, and a tree drawn at the smallest size Tree FX allows has a
    # trunk that clears the ramp from the nearest place the clear zones let a tree stand.
    lib = treefx.library(names=[*treefx.KINDS, *treefx.VARIANTS])
    for name, model in lib.items():
        assert treefx.trunk_radius(model) / model.box[0] * 1.15 <= st.TRUNK_PER_M, name
    floor = max(treefx.trunk_radius(m) for m in lib.values()) * treefx.SIZE_CLIP[0] * 1.15
    assert kerbs.TREE_BEHIND_M - floor >= st.KERB_BACK_M + st.TRUNK_SLACK_M


def test_the_council_s_trees_replace_generic_ones_in_the_reserve_and_at_their_own_points():
    p, s, xy, heading, kb = kerbed_road(x1=600.0)
    sides = st.covered(s, xy, heading, kb, council_kerbs(x1=600.0))
    where = st.zone(xy, heading, p.half["L"], p.half["R"], kb, sides)
    back = FACE + float(kb.path["L"][300])
    outer = max(back, FACE + st.REPLACE_M)
    generic = np.array([[300, outer - 0.2],  # in the reserve: replaced
                        [300, outer + 0.5],  # a garden behind it: kept
                        [300, -(outer - 0.2)],  # the right side's reserve
                        [400, outer + 1.5],  # 2.5 m from a council tree: the same tree
                        [400, outer + 4.0],  # further: kept
                        [800, FACE + 2.0]])  # beyond the council's kerbs: kept
    council = np.array([[400, outer - 1.0]])
    gone = st.replaced(generic, where, council)
    assert gone.tolist() == [True, False, True, True, False, False]


def test_a_crown_at_a_council_tree_gives_it_its_height():
    h = st.crown_heights([[0, 0], [10, 0]], np.array([[1.0, 1.0], [30.0, 0.0]]), np.array([12.0, 20.0]))
    assert h[0] == 12.0 and np.isnan(h[1])


# -- species -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, family", [
    ("Platanus x acerifolia", species.DECIDUOUS), ("London plane", species.DECIDUOUS),
    ("Pyrus calleryana 'Chanticleer'", species.DECIDUOUS), ("Manchurian pear", species.DECIDUOUS),
    ("Ulmus parvifolia", species.BROADLEAF), ("Eucalyptus viminalis", species.DRY_SMOOTH),
    ("Spotted gum", species.DRY_SMOOTH), ("Acacia melanoxylon", species.WATTLE), ("Blackwood", species.BLACKWOOD),
    ("Callistemon viminalis", species.TEA_TREE), ("Allocasuarina verticillata", species.SHE_OAK),
    ("Pinus radiata", species.PINE), ("Weeping willow", species.WILLOW), (None, species.STREET), ("", species.STREET),
    ("Xylomelum occidentale", species.STREET),
    # Evergreen species of deciduous genera, evergreen broadleaves, and names that only look like an oak or an ash.
    ("Quercus ilex", species.BROADLEAF), ("Quercus robur", species.DECIDUOUS), ("Silky oak", species.BROADLEAF),
    ("Lophostemon confertus", species.BROADLEAF), ("Jacaranda mimosifolia", species.BROADLEAF),
    ("Fraxinus griffithii", species.BROADLEAF), ("Magnolia", species.BROADLEAF), ("English elm", species.DECIDUOUS)])
def test_a_council_species_maps_to_a_family_and_an_unknown_one_to_the_street_default(name, family):
    assert species.street_family(name) == family


def test_street_trees_draw_broadleaf_crowns_and_young_ones_small():
    names = list(treefx.MODEL_NAMES)
    rng = np.random.default_rng(1)
    fam = np.array([species.STREET] * 300 + [species.BROADLEAF] * 300, dtype=object)
    height = np.r_[np.full(150, 6.0), np.full(150, 15.0), np.full(150, 6.0), np.full(150, 15.0)]
    model = np.array(names)[treefx.assign_families(height, fam, names, rng)]
    assert set(model[:150]) == {"deciduous_small", "wattle"} and set(model[150:300]) == {"deciduous", "euc_spread"}
    assert set(model[300:450]) == {"wattle"} and set(model[450:]) == {"myrtle"}


# -- the scenery stage: placing, and building on without them -----------------------------------------------------------

def _stage_inputs(x0=526000.0, y0=5251000.0):
    """A kerbed road in Hobart's area (or wherever x0, y0 put it), its generic trees and its clear zones."""
    p, s, xy, heading, kb = kerbed_road()
    xy = xy + [x0, y0]
    c = {"s": s, "xy": xy, "heading": heading}
    sec = {"half_left": p.half["L"], "half_right": p.half["R"]}
    road_clear, _ = kerbs.clear_zones(xy, heading, p.half["L"], p.half["R"], kb, 4.0, 2.0)
    generic = scenery.Trees(np.array([[x0 + 300, y0 + FACE + 0.9], [x0 + 300, y0 + 40.0]]), np.array([14.0, 18.0]))
    return np.random.default_rng(7), c, sec, kb, road_clear, generic


class _Region:
    def __init__(self, data, kerb_lines=None):
        self.street_trees = lambda boxes, settings: data
        self.kerb_lines = lambda boxes, settings: kerb_lines


def test_without_the_trees_nothing_changes_and_only_a_log_line_says_so(caplog):
    from mapcreator import config
    from mapcreator.pipeline import scenery_stage

    rng, c, sec, kb, clear, generic = _stage_inputs()
    with caplog.at_level(logging.INFO):
        got, fam, gone, summary = scenery_stage._street_trees(_Region(None), config.load(), generic, c, sec, kb, clear,
                                                              [], False, [], rng)
    assert got is generic and fam is None and gone is None and summary == {"source": "not_configured"}
    assert "street trees: none" in caplog.text and not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_outside_the_council_s_area_nothing_is_read_or_logged(caplog):
    from mapcreator import config
    from mapcreator.pipeline import scenery_stage

    rng, c, sec, kb, clear, generic = _stage_inputs(x0=410000.0, y0=5420000.0)  # far from Hobart

    def never(boxes, settings):
        raise AssertionError("read outside the council's area")

    region = _Region(None)
    region.street_trees = never
    with caplog.at_level(logging.INFO):
        got, fam, gone, summary = scenery_stage._street_trees(region, config.load(), generic, c, sec, kb, clear, [],
                                                              False, [], rng)
    assert got is generic and fam is None and gone is None and summary is None and "street trees" not in caplog.text
    no_attr = type("R", (), {})()  # a region with no street trees at all
    assert scenery_stage._street_trees(no_attr, config.load(), generic, c, sec, kb, clear, [], False, [], rng) == (
        generic, None, None, None)


def test_the_council_s_trees_replace_the_generic_ones_beside_its_kerbs():
    from mapcreator import config
    from mapcreator.pipeline import scenery_stage

    x0, y0 = 526000.0, 5251000.0
    rng, c, sec, kb, clear, generic = _stage_inputs(x0, y0)
    data = stp.StreetTrees.of([(1, x0 + 301.0, y0 + FACE + 1.2, None, None, None),
                               (2, x0 + 320.0, y0 - FACE - 0.9, "Platanus x acerifolia", 16.0, None),
                               (3, x0 + 330.0, y0 + 60.0, None, None, None)], {stp.HOBART_TREES})
    shifted = [shapely.affinity.translate(ln, x0, y0) for ln in council_kerbs()]
    kerb = kl.KerbLines([(kl.HOBART, kl.KERB, ln) for ln in shifted], {kl.HOBART})
    attributions = []
    got, fam, gone, summary = scenery_stage._street_trees(_Region(data, kerb), config.load(), generic, c, sec, kb,
                                                          clear, [], True, attributions, rng)
    assert summary["placed"] == 2 and summary["replaced"] == 1  # the generic tree in the reserve, near tree 1
    # The generic trees stay first, as they were, and the one replaced is marked to leave out after its draws.
    assert len(got) == 4 and np.array_equal(got.xy[:2], generic.xy) and gone.tolist() == [True, False, False, False]
    assert fam[:2].tolist() == [None, None] and fam[2:].tolist() == [species.STREET, species.PLANE]
    assert got.height[2] == 14.0  # the crown it replaced (canopy model)
    assert got.height[3] == 16.0  # the layer's own
    assert summary["height_from"] == {"layer": 1, "canopy model": 1, "species default": 0}
    assert summary["by_species"] == {"unknown": 1, "Platanus x acerifolia": 1}
    assert [a.dataset for a in attributions] == [stp.ATTRIBUTIONS[stp.HOBART_TREES].dataset]
    # Beside another council's kerbs (or the rule's) the same trees are not placed and nothing is replaced.
    got2, fam2, gone2, summary2 = scenery_stage._street_trees(_Region(data, kl.KerbLines()), config.load(), generic,
                                                              c, sec, kb, clear, [], True, [], rng)
    assert got2 is generic and fam2 is None and gone2 is None and summary2["covered_m"] == {"L": 0.0, "R": 0.0}


def test_the_generic_trees_keep_their_models_angles_and_widths_with_street_trees_added(tmp_path):
    from mapcreator.core.scene import LocalFrame
    from mapcreator.pipeline import scenery_stage

    frame = LocalFrame(0.0, 0.0, 0.0)
    rng = np.random.default_rng(3)
    n = 400
    generic = scenery.Trees(rng.uniform(0, 500, (n, 2)), rng.uniform(5, 30, n))
    ground = np.zeros(n)
    fam = np.array([species.DRY_SMOOTH] * n, dtype=object)
    for families in (None, fam):  # without a vegetation map, and with one
        (tmp_path / "a").mkdir(exist_ok=True)
        (tmp_path / "b").mkdir(exist_ok=True)
        scenery_stage._tree_fx(generic, ground, frame, np.random.default_rng(9), tmp_path / "a", families)
        with np.load(tmp_path / "a" / "treefx" / "placement.npz") as f:
            a = dict(f)
        street = scenery.Trees(np.vstack([generic.xy, [[10, 10], [20, 20]]]), np.r_[generic.height, 6.0, 15.0])
        sfam = np.empty(n + 2, dtype=object)
        sfam[n:] = species.STREET
        both_fam = None if families is None else np.r_[families, sfam[n:]]
        scenery_stage._tree_fx(street, np.zeros(n + 2), frame, np.random.default_rng(9), tmp_path / "b", both_fam,
                               street_families=sfam, street_rng=np.random.default_rng(1))
        with np.load(tmp_path / "b" / "treefx" / "placement.npz") as f:
            b = dict(f)
        assert (a["names"][a["model"]] == b["names"][b["model"]][:n]).all()
        assert np.array_equal(a["angle"], b["angle"][:n]) and np.array_equal(a["width"], b["width"][:n])
        assert b["names"][b["model"]][n:].tolist()[0] in ("deciduous_small", "wattle")  # a young street tree


# -- the City of Melbourne's trees: no kerb lines of its own -------------------------------------------------------------

MELBOURNE = (319000.0, 5813000.0)  # the CBD, MGA55


def test_melbourne_s_export_keeps_its_street_trees_with_their_species_in_mga55():
    feats = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [144.9631, -37.8136]},
              "properties": {"com_id": 1049512, "scientific_name": "Platanus x acerifolia", "genus": "Platanus",
                             "located_in": "Street"}},
             {"type": "Feature", "geometry": {"type": "Point", "coordinates": [144.9632, -37.8137]},
              "properties": {"com_id": 2, "scientific_name": None, "genus": "Ulmus", "located_in": "Street"}},
             {"type": "Feature", "geometry": {"type": "Point", "coordinates": [144.97, -37.82]},
              "properties": {"com_id": 3, "scientific_name": "Eucalyptus camaldulensis", "genus": "Eucalyptus",
                             "located_in": "Park"}},
             {"type": "Feature", "geometry": None, "properties": {"located_in": "Street"}}]
    rows = stp.melbourne_rows_from_geojson({"features": feats})
    assert [(r[0], r[3]) for r in rows] == [("1049512", "Platanus x acerifolia"), ("2", "Ulmus")]
    x, y = rows[0][1], rows[0][2]
    assert 320000 < x < 321000 and 5812000 < y < 5813500  # Swanston and Collins, MGA55
    assert rows[0][4:] == (None, None)
    assert stp.areas_for((x - 50, y - 50, x + 50, y + 50), 28355) == [stp.MELBOURNE_TREES]
    assert stp.areas_for((x - 50, y - 50, x + 50, y + 50), 28356) == []  # Brisbane's zone: none
    assert [species.street_family(r[3]) for r in rows] == [species.DECIDUOUS, species.DECIDUOUS]


def test_the_mirror_reads_each_region_s_own_sources(tmp_path):
    path = tmp_path / "kerb_lines.sqlite"
    kl.write_mirror(path, {kl.HOBART: [(kl.KERB, shapely.LineString([(0, 0), (10, 0)]))]}, {},
                    trees={stp.HOBART_TREES: [(1, 1.0, 2.0, None, None, None)],
                           stp.MELBOURNE_TREES: [("9", 3.0, 4.0, "Ulmus procera", None, None)]})
    assert len(stp.read(path, (0, 0, 10, 10))) == 2
    got = stp.read(path, (0, 0, 10, 10), [stp.MELBOURNE_TREES])
    assert len(got) == 1 and got.sources == {stp.MELBOURNE_TREES} and got.species.tolist() == ["Ulmus procera"]
    assert [a.holder for a in got.attributions()] == ["© City of Melbourne"]


def test_without_kerb_lines_a_kerbed_side_is_the_council_s_near_its_trees():
    p, s, xy, heading, kb = kerbed_road()
    near = st.covered_near(xy, kb, np.array([[300.0, FACE + 1.0]]))
    reach = int(st.AREA_REACH_M)
    assert near["L"][300 - reach + 5:300 + reach - 5].all() and near["R"][300 - reach + 5:300 + reach - 5].all()
    assert not near["L"][:300 - reach - 5].any() and not near["L"][300 + reach + 5:].any()
    none = st.covered_near(xy, kb, np.zeros((0, 2)))
    assert not none["L"].any() and not none["R"].any()


def test_melbourne_s_trees_replace_the_generic_ones_beside_the_rule_s_kerbs():
    from mapcreator import config
    from mapcreator.pipeline import scenery_stage

    x0, y0 = MELBOURNE
    rng, c, sec, kb, clear, generic = _stage_inputs(x0, y0)
    data = stp.StreetTrees.of([(1, x0 + 301.0, y0 + FACE + 1.2, "Ulmus procera", None, None),
                               (2, x0 + 320.0, y0 - FACE - 0.9, "Platanus x acerifolia", None, None)],
                              {stp.MELBOURNE_TREES})

    class _Melbourne:
        epsg = 28355
        street_trees = staticmethod(lambda boxes, settings: data)

        @staticmethod
        def kerb_lines(boxes, settings):
            raise AssertionError("Melbourne has no kerb lines to read")

    attributions = []
    got, fam, gone, summary = scenery_stage._street_trees(_Melbourne(), config.load(), generic, c, sec, kb, clear,
                                                          [], False, attributions, rng)
    assert summary["placed"] == 2 and summary["replaced"] == 1 and gone.tolist() == [True, False, False, False]
    assert fam[2:].tolist() == [species.SHADE_TREE, species.PLANE]
    assert summary["height_from"] == {"layer": 0, "canopy model": 0, "species default": 2}
    assert [a.holder for a in attributions] == ["© City of Melbourne"]
    # Without a parcel to measure the footpath by, tree 1 stands at the kerb however wide the reserve is.
    data.xy[0, 1] = y0 + FACE + 2.8
    got, *_ = scenery_stage._street_trees(_Melbourne(), config.load(), generic, c, sec, kb, clear, [], False, [], rng,
                                          standard_paths=True)
    assert got.xy[2, 1] - y0 - FACE <= kerbs.TREE_INTO_PATH_M


def test_the_regions_read_their_own_council_s_trees():
    from mapcreator import regions

    assert regions.australia(55).street_trees is not None and regions.australia(56).street_trees is not None
    assert regions.australia(50).street_trees is not None and regions.australia(51).street_trees is None
    assert regions.TASMANIA.street_trees is not None


# -- the City of Sydney's trees: heights of their own ------------------------------------------------------------------

def sydney_tree(x=334000.0, y=6250000.0, **attrs):
    return {"attributes": {"asset_id": "TS1", "TreeType": "Street Tree", "SpeciesName": "Platanus acerifolia",
                           "CommonName": "London Plane", "TreeHeight": 12, "TreeCanopyNS": 8} | attrs,
            "geometry": {"x": x, "y": y}}


def test_sydney_s_street_trees_keep_their_height_and_move_to_the_region_s_datum():
    feats = [sydney_tree(), sydney_tree(TreeType="Park Tree"), sydney_tree(SpeciesName=None, TreeHeight=0),
             sydney_tree(TreeHeight=812), {"attributes": {"TreeType": "Street Tree"}, "geometry": None}]
    rows = stp.sydney_rows(feats)
    assert [(r[0], r[3], r[4], r[5]) for r in rows] == [
        ("TS1", "Platanus acerifolia", 12.0, 8.0), ("TS1", "London Plane", None, 8.0),
        ("TS1", "Platanus acerifolia", None, 8.0)]
    dx, dy = rows[0][1] - 334000.0, rows[0][2] - 6250000.0
    assert 1.3 < np.hypot(dx, dy) < 1.7 and dx < 0 and dy < 0  # GDA2020 to GDA94: about 1.5 m south-west
    x, y = rows[0][1], rows[0][2]
    assert stp.areas_for((x - 50, y - 50, x + 50, y + 50), 28356) == [stp.SYDNEY_TREES]
    assert stp.areas_for((500000, 6960000, 500100, 6960100), 28356) == []  # Brisbane, in the same zone
    assert stp.sydney_rows([]) == []


def test_sydney_s_layer_is_read_page_by_page(monkeypatch):
    from types import SimpleNamespace

    asked = []

    def get(url, params=None, **kw):
        if not url.endswith("/query"):
            return SimpleNamespace(json=lambda: {"editingInfo": {"dataLastEditDate": 1797955945898}})
        asked.append(params["resultOffset"])
        page = {"features": [sydney_tree()] * 2, "exceededTransferLimit": len(asked) < 3}
        return SimpleNamespace(json=lambda: page)

    monkeypatch.setattr(kl, "_get", get)
    rows, modified = stp.sydney_trees()
    assert asked == [0, 2, 4] and len(rows) == 6 and modified == "2026-12-22"


@pytest.mark.parametrize("name,family", [
    ("Lophostemon confertus", species.BROADLEAF), ("Corymbia maculata", species.DRY_SMOOTH),
    ("Melaleuca quinquenervia", species.TEA_TREE), ("Sapium sebiferum", species.DECIDUOUS),
    ("Agathis robusta", species.CONIFER), ("Livistona australis", species.STREET)])
def test_sydney_s_common_street_trees_have_a_family(name, family):
    assert species.street_family(name) == family


def gold_coast_tree(**attrs):
    return {"attributes": {"OBJECTID_1": 7, "GENUS": "Araucaria", "SPECIES": "heterophylla", "COMMON_NAME": None,
                           "TREE_HEIGHT": 25, "CANOPY_SPREAD_NORTH_TO_SOUTH": 8, "LOCATION": "STREET"} | attrs,
            "geometry": {"x": 540000.0, "y": 6900000.0}}


def test_the_gold_coast_s_trees_but_the_park_ones_are_taken():
    rows = stp.gold_coast_rows([
        gold_coast_tree(), gold_coast_tree(LOCATION="PARK"), gold_coast_tree(LOCATION="PA"),
        gold_coast_tree(GENUS="NOT_TREE"),
        gold_coast_tree(LOCATION=None, GENUS=" ", SPECIES=" ", TREE_HEIGHT=0, CANOPY_SPREAD_NORTH_TO_SOUTH=1212),
        gold_coast_tree(LOCATION="17", GENUS="Unknown", SPECIES="unknown", COMMON_NAME="White Bottlebrush")])
    assert [r[3:] for r in rows] == [("Araucaria heterophylla", 25.0, 8.0), (stp.GOLD_COAST_UNNAMED, None, None),
                                     ("White Bottlebrush", 25.0, 8.0)]
    assert [species.street_family(r[3]) for r in rows] == [species.CONIFER, species.BROADLEAF, species.TEA_TREE]
    # Placed beside the council's own kerbs, which cover the same ground.
    source = stp.OWN_KERBS[stp.GOLD_COAST_TREES]
    assert stp.AREAS[stp.GOLD_COAST_TREES] == (kl.EPSGS[source], kl.AREAS[source])


def test_the_gold_coast_s_layer_is_read_by_its_object_id(monkeypatch):
    from types import SimpleNamespace

    asked = []

    def get(url, params=None, **kw):
        if not url.endswith("/query"):
            return SimpleNamespace(json=lambda: {"editingInfo": {"dataLastEditDate": 1629260287083}})
        asked.append(params["where"].split()[-1])
        k = len(asked)
        page = {"features": [gold_coast_tree(OBJECTID_1=10 * k)], "exceededTransferLimit": k < 3}
        return SimpleNamespace(json=lambda: page)

    monkeypatch.setattr(kl, "_get", get)
    rows, modified = stp.gold_coast_trees()
    assert asked == ["0", "10", "20"] and [r[0] for r in rows] == ["10", "20", "30"] and modified == "2021-08-18"


def test_perth_s_trees_are_taken_without_planting_heights_or_what_isn_t_a_tree():
    def f(name, height, x=391000.0):
        return {"TREE_ID": 5, "BOTANICAL_NAME": name, "COMMON_NAME": "Sea box", "TREE_HEIGHT": height}, {"x": x, "y": 1.0}

    rows = stp.perth_rows([f("Platanus x acerifolia", 2), f("Erythrina x sykesii", "12"), f(None, None),
                           f("Xanthorrhoea preissii", 6), f("Olea europaea", 6, x="NaN")])
    assert [(r[0], *r[3:]) for r in rows] == [("5", "Platanus x acerifolia", None, None),
                                              ("5", "Erythrina x sykesii", 12.0, None), ("5", "Sea box", None, None)]
    assert species.street_family("Erythrina x sykesii") == species.BROADLEAF
    source = stp.OWN_KERBS[stp.PERTH_TREES]
    assert stp.AREAS[stp.PERTH_TREES] == (kl.EPSGS[source], kl.AREAS[source])


# -- clear of signs -----------------------------------------------------------------------------------------------------

def test_a_street_tree_crowding_a_sign_or_hiding_a_speed_sign_is_left_out_with_its_trunk(tmp_path):
    from mapcreator.core import furniture, scenery
    from mapcreator.core.scene import LocalFrame, Mesh, Scene
    from mapcreator.pipeline import scenery_stage, track_stage
    from mapcreator.pipeline.workdir import WorkDir

    frame = LocalFrame(0.0, 0.0, 0.0)

    def board(name, material, x, y, facing):  # a face 0.6 m wide at (x, y), seen by traffic coming from `facing`
        ac = frame.to_ac(np.full(4, x), y + np.array([-0.3, 0.3, 0.3, -0.3]), np.array([2.0, 2.0, 2.8, 2.8]))
        return Mesh(name, material, ac.astype(np.float32), np.tile([facing, 0.0, 0.0], (4, 1)).astype(np.float32),
                    np.zeros((4, 2), np.float32), np.array([[0, 1, 2], [0, 2, 3]]))

    signs = [board("FURNITURE_0", furniture.RETRO_MATERIAL, 100.0, 5.0, -1.0),  # seen from the west
             board("SIGNAL_0", "signal_metal", 200.0, 5.0, 1.0)]
    xy = np.array([[92.0, 5.5],  # 8 m before the speed sign: its leaves hide it
                   [108.0, 5.5],  # 8 m past it: stays
                   [92.0, 8.0],  # off to its side: stays
                   [80.0, 5.5],  # 20 m before it: stays
                   [200.6, 5.0],  # at the name blade
                   [192.0, 5.5],  # 8 m from it: stays, as only a speed sign needs the view
                   [100.5, 5.0]])  # at the speed sign, but no council tree
    street = np.array([True] * 6 + [False])
    trunks = scenery.trunk_colliders(xy, np.zeros(7), np.full(7, 0.2), np.zeros(7), np.zeros(7), frame)
    work = WorkDir(tmp_path)
    fx = work.stage(scenery_stage.STAGE) / "treefx"
    fx.mkdir(parents=True)
    pos = frame.to_ac(xy[:, 0], xy[:, 1], np.zeros(7))
    np.savez(fx / "placement.npz", pos=pos, street=street)
    scenes = [Scene(frame=frame, meshes=signs), Scene(frame=frame, meshes=trunks)]
    got = track_stage._trees_crowding_signs(work, scenes)
    assert np.array(sorted(got)) == pytest.approx(np.array([[92.0, -5.5], [200.6, -5.0]]), abs=1e-3)
    assert len(scenes[0].meshes) == 2
    prisms = np.concatenate([m.positions for m in scenes[1].meshes]).reshape(-1, 2 * scenery.TRUNK_SIDES, 3)
    left = sorted(np.round(prisms.mean(axis=1)[:, 0], 1).tolist())
    assert left == pytest.approx([80.0, 92.0, 100.5, 108.0, 192.0])
    np.savez(fx / "placement.npz", pos=pos)  # a placement written before this
    assert track_stage._trees_crowding_signs(work, scenes) == []


def test_a_tree_on_a_nature_strip_stands_where_it_does():
    """The strip is grass from the kerb to the footpath drawn behind it: only the kerb and that footpath are kept clear."""
    n = 1001
    s, xy, heading = straight(n)
    half = np.full(n, 4.0)
    face = 4.0 + kerbs.CHANNEL_M
    kb = kerbs.Kerbs({side: np.ones(n) for side in "LR"}, {"L": np.full(n, 3.2), "R": np.full(n, 1.5)},
                     {"L": np.zeros(n), "R": np.full(n, 1.5)}, {side: np.ones(n, bool) for side in "LR"})
    on = {side: np.ones(n, bool) for side in "LR"}
    behind = np.array([1.9, 0.3, 3.1])
    points = np.column_stack([[200.0, 300.0, 400.0], face + behind])
    for assumed in (None, on):
        got = st.place(points, np.full(3, 8.0), xy, heading, half, half, kb, on, assumed)
        assert got.index.tolist() == [0, 1, 2]
        assert np.allclose(got.behind_m, [1.9, st.min_behind(8.0) + st.EDGE_M, 3.2 - st.STRIP_EDGE_M])
    right = st.place(points * [1, -1], np.full(3, 8.0), xy, heading, half, half, kb, on, None)
    assert right.behind_m[0] >= 1.5 + st.PAST_BACK_M - 1e-9 or right.behind_m[0] <= kerbs.TREE_INTO_PATH_M
    # A council with wide verges has trees past the footpath too.
    far = st.place([[500.0, face + 3.9], [600.0, face + 7.0]], np.full(2, 8.0), xy, heading, half, half, st.on_verges(kb), on,
                   None, 10.0)
    assert np.allclose(far.behind_m, [3.2 + kerbs.USUAL_PATH_M + st.STRIP_EDGE_M, 7.0])
