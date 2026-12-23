"""The route survey's sample (`scripts/route_survey.py`): plausible clicks, and the points the page would send."""

import importlib.util
import random
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("route_survey", ROOT / "scripts" / "route_survey.py")
survey = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(survey)

AREA = ("Test Town", "tas", "town", 147.0, -43.0, 147.1, -42.9)


def town():
    """A grid of main roads, the only roads at whole hundredths of a degree, with dead-end streets between them."""
    elements, nid = [], 0

    def way(cls, pts, name):
        nonlocal nid
        ids = []
        for lon, lat in pts:
            nid += 1
            ids.append(nid)
            elements.append({"type": "node", "id": nid, "lon": lon, "lat": lat})
        elements.append({"type": "way", "id": 10_000 + nid, "nodes": ids, "tags": {"highway": cls, "name": name}})

    for k in range(1, 10):
        way("secondary", [(147.0 + k / 100, -43.0 + j / 100 + d) for j in range(1, 10) for d in (0.0, 0.0004)],
            f"Main {k}")
        way("tertiary", [(147.0 + j / 100, -43.0 + k / 100) for j in range(1, 10)], f"Cross {k}")
        way("residential", [(147.005 + k / 100 - 0.01, -42.995 + j / 1000) for j in range(3)], f"Court {k}")
    return {"elements": elements}


def on_main(p):
    return all(min(v * 100 % 1, 1 - v * 100 % 1) < 0.08 for v in p)  # by a grid corner, for a click a few metres off


@pytest.mark.parametrize("style", ["points", "loop", "circuit"])
def test_points_that_shape_a_route_are_on_through_roads(style):
    rows = survey.sample_area(AREA, town(), 20, random.Random(1), style)
    assert len(rows) == 20
    assert all(on_main(p) for r in rows for p in r["points"][1:-1])
    if style == "loop":
        assert all(survey.metres(r["points"][0], r["points"][-1]) < survey.LOOP_CLOSE_M + 60 for r in rows)
    if style == "circuit":
        assert all(r["points"][0] == r["points"][-1] and len(r["points"]) >= 4 for r in rows)


def test_the_sample_is_the_same_for_the_same_seed():
    assert (survey.sample_area(AREA, town(), 9, random.Random("1:a"))
            == survey.sample_area(AREA, town(), 9, random.Random("1:a")))


def test_waypoints_are_spaced_as_the_page_spaces_them():
    js = (ROOT / "src/mapcreator/service/static/app.js").read_text(encoding="utf-8")
    for name in ("SHAPE_SPACING_M", "LOOP_SPACING_M"):
        assert float(re.search(rf"{name} = ([\d.]+)", js).group(1)) == getattr(survey, name)
    a, b = [147.0, -42.0], [147.05, -42.0]
    line = [a, b, a]
    length = 2 * survey.metres(a, b)
    assert len(survey.job_waypoints([a, b], line)) == 2 + int(length // survey.SHAPE_SPACING_M)
    lap = survey.job_waypoints([a, b, a], line, circuit=True)
    assert len(lap) == 2 + min(survey.MAX_WAYPOINTS - 2, int(length // survey.LOOP_SPACING_M)) and lap[0] == lap[-1]
