"""Councils' footpaths as areas (`providers.councils.footpaths`, `core.kerbs.council_paths`): the paved width and
surface they set, a side they have none on, and the mirror."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator import regions
from mapcreator.core import combined, kerbs, streets
from mapcreator.pipeline import section_stage
from mapcreator.providers.base import OSM
from mapcreator.providers.councils import footpaths as fp
from mapcreator.providers.councils import kerb_lines as kl
from tests.test_kerbs import council_at, plan_of

FACE = plan_of().half["L"][500] + kerbs.CHANNEL_M


def strip(near, far, side=1, x0=0.0, x1=1000.0, made=True):
    y = sorted((side * (FACE + near), side * (FACE + far)))
    return shapely.box(x0, y[0], x1, y[1]), made


def planned(*areas, **kw):
    return plan_of(footways=lambda boxes: kerbs.Footways(list(areas), {fp.HOBART_FOOTPATHS}), **kw)


def test_the_council_s_area_sets_the_paved_width_and_surface():
    p = planned(strip(0, 2.7), strip(0, 3.4, side=-1, made=False))
    assert p.paved["L"][500] == pytest.approx(2.7, abs=0.05) and p.paved["R"][500] == pytest.approx(3.4, abs=0.05)
    assert p.concrete["L"][500] and not p.concrete["R"][500]
    assert p.path["R"][500] >= p.paved["R"][500]
    assert min(p.summary["council_footpath_m"].values()) > 300 and "footpath sides from the council" in (
        kerbs.summary_line(p.summary))


def test_its_width_stands_where_the_reserve_is_wide_and_grass_is_behind_it():
    reserve = [shapely.box(0, FACE + 5, 1000, 40), shapely.box(0, -40, 1000, -FACE - 5)]
    rule, p = plan_of(parcels=reserve), planned(strip(0, 2.2), parcels=reserve)
    assert rule.paved["L"][500] == pytest.approx(kerbs.PATH_DEFAULT_M)
    assert p.paved["L"][500] == pytest.approx(2.2, abs=0.05) and p.path["L"][500] == pytest.approx(5, abs=0.05)


def test_bands_that_touch_are_one_footpath_and_a_path_far_behind_isn_t_the_street_s():
    p = planned(strip(0, 0.8), strip(0.8, 3.0, made=False), strip(4.6, 6.0, side=-1))
    assert p.paved["L"][500] == pytest.approx(3.0, abs=0.05) and not p.concrete["L"][500]
    assert p.summary["council_footpath_m"]["R"] == 0


def test_a_path_behind_grass_is_drawn_as_wide_at_the_kerb():
    assert planned(strip(1.5, 3.3)).paved["L"][500] == pytest.approx(1.8, abs=0.05)


def test_a_side_with_none_has_none_unless_osm_says_so_or_it_is_only_a_mouth():
    p = planned(strip(0, 2.5))
    assert p.paved["R"][500] == 0 and p.path["R"][500] > 0 and p.kerb["R"][500] == 1  # grass behind the kerb
    assert p.summary["council_no_footpath_m"]["R"] > 300
    tagged = planned(strip(0, 2.5), tags={"highway": "residential", "sidewalk": "both"})
    assert tagged.paved["R"][500] == pytest.approx(plan_of().paved["R"][500])
    gap = planned(strip(0, 2.5), strip(0, 2.5, side=-1, x1=485), strip(0, 2.5, side=-1, x0=515))
    assert gap.paved["R"][500] > 0


def test_a_footpath_osm_has_behind_a_nature_strip_stays_there():
    mapped = [streets.Street(shapely.LineString([(0, FACE + 3), (1000, FACE + 3)]), 1.5, streets.PATH, streets.SEALED)]
    p = planned(strip(2.2, 3.8), strip(0, 2.5, side=-1), footpaths=lambda boxes: mapped)
    assert p.strip["L"][500] and p.paved["L"][500] == 0 and p.path_by["L"][500] == 0
    assert p.paved["R"][500] == pytest.approx(2.5, abs=0.05) and p.path_by["R"][500] == kerbs.PATH_COUNCIL
    assert p.summary["no_footpath_m"]["L"] == 0
    surveyed = planned(strip(0, 2.4), footpaths=lambda boxes: mapped)  # the council has it at the kerb
    assert not surveyed.strip["L"].any() and surveyed.paved["L"][500] == pytest.approx(2.4, abs=0.05)


def test_footpaths_are_measured_from_the_council_s_kerb_where_the_road_is_centred_between_them():
    def at(near, far, side):
        y = sorted((side * near, side * far))
        return shapely.box(0, y[0], 1000, y[1]), True

    p = planned(at(5.0, 7.4, 1), at(2.8, 5.3, -1), council=council_at(5.0, 2.8), footpaths=lambda boxes: [
        streets.Street(shapely.LineString([(0, 7.5), (1000, 7.5)]), 1.5, streets.PATH, streets.SEALED)])
    assert p.half["L"][500] == pytest.approx(3.9 - kerbs.CHANNEL_M, abs=0.05)  # 1.1 m in from the council's line
    assert not p.strip["L"].any() and p.paved["L"][500] == pytest.approx(2.4, abs=0.05)
    assert p.paved["R"][500] == pytest.approx(2.5, abs=0.05)


def test_without_areas_the_plan_is_as_it_was():
    rule = plan_of()
    for footways in (None, lambda boxes: None, lambda boxes: kerbs.Footways()):
        p = plan_of(footways=footways)
        assert all(np.array_equal(getattr(p, k)[side], getattr(rule, k)[side])
                   for k in ("path", "paved", "concrete") for side in "LR") and p.summary == rule.summary


def test_only_footpaths_in_use_are_mirrored_and_read_in_the_council_s_area(tmp_path):
    x, y = 526000.0, 5251000.0

    def f(made, status="Existing", dx=0.0):
        ring = [[x + dx, y], [x + dx, y + 2], [x + dx + 9, y + 2], [x + dx + 9, y], [x + dx, y]]
        return {"TypeDescription": made, "Status": status}, {"rings": [ring]}

    rows = fp.rows([f("Concrete Footpath"), f("Hotmix Footpath", dx=20), f("Gravel Footpath Surface", dx=40),
                    f("Paved Footpath Hotmix Base", dx=60), f("Concrete Footpath", "Disposed"),
                    ({"Status": "Existing"}, {})])
    assert [c for _, c in rows] == [True, False, None, True]
    path, old = tmp_path / "kerbs.sqlite", tmp_path / "old.sqlite"
    kl.write_mirror(path, {}, {}, footpaths={fp.HOBART_FOOTPATHS: rows})
    kl.write_mirror(old, {}, {})
    box = (x - 5, y - 5, x + 45, y + 5)

    def read(boxes, mirror):
        return regions.TASMANIA.footpaths(boxes, SimpleNamespace(kerb_lines=str(mirror)))

    got = read([box, box], path)  # in both boxes, once
    assert [c for _, c in got.areas] == [True, False, None] and got.sources == {fp.HOBART_FOOTPATHS}
    assert got.areas[0][0].area == pytest.approx(18)
    assert read([box], old) is None and read([(511000, 5411000, 512000, 5412000)], path) is None


def test_the_track_lists_which_footpaths_are_the_council_s_and_which_are_osm_s():
    p = planned(strip(0, 2.5), tags={"highway": "residential", "sidewalk": "both"})
    assert p.path_by["L"][500] == kerbs.PATH_COUNCIL and p.path_by["R"][500] == kerbs.PATH_TAGS
    assert planned(strip(0, 2.5)).path_by["R"][500] == kerbs.PATH_COUNCIL  # it has none there
    assert plan_of().path_by == {}
    n = len(p.cbd)
    c = {"s": np.arange(n, dtype=float), "xy": np.column_stack([np.arange(n, dtype=float), np.zeros(n)]),
         "heading": np.zeros(n)}
    council = [fp.ATTRIBUTIONS[fp.HOBART_FOOTPATHS]]
    items = section_stage._combined_paving(p, c, council)
    assert combined.mixed(items)
    left = next(i for i in items if i.properties["side"] == "left" and i.properties["from_m"] <= 500 <= i.properties["to_m"])
    right = next(i for i in items if i.properties["side"] == "right" and i.properties["from_m"] <= 500 <= i.properties["to_m"])
    assert left.credits == council and left.properties["width_m"] == pytest.approx(2.5, abs=0.1)
    assert right.credits == [OSM] and left.geometry.centroid.y > 0 > right.geometry.centroid.y
    assert not combined.mixed(section_stage._combined_paving(planned(strip(0, 2.5)), c, council))
