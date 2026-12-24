"""The route survey's sample (`scripts/route_survey.py`): plausible clicks, and the points the page would send."""

import importlib.util
import random
import re
import subprocess
import sys
from pathlib import Path

import pytest

from mapcreator.job import Job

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
    if style == "points":  # none far out of the way
        for r in rows:
            first, *between, last = r["points"]
            most = survey.DETOUR * survey.metres(first, last) + 100  # clicks land a few metres off
            assert all(survey.metres(first, p) + survey.metres(p, last) <= most for p in between)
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


def test_a_build_past_its_time_is_stopped_and_one_within_it_gives_its_exit_code(tmp_path):
    with (tmp_path / "log.txt").open("w") as log:
        code, ran = survey._wait([sys.executable, "-c", "raise SystemExit(3)"], log, 30.0)
        assert code == 3 and ran < 30.0
        with pytest.raises(subprocess.TimeoutExpired):
            survey._wait([sys.executable, "-c", "import time; time.sleep(60)"], log, 0.5)


def test_kept_reports_leave_out_the_big_files(tmp_path):
    work = tmp_path / "work" / "track"
    for name in ("01_route/route.npz", "02_profile/profile.npz", "05_track/gates.json", "05_track/track.kn5"):
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_text("{}")
    survey._keep(tmp_path / "work", {"id": "a_01"}, tmp_path / "kept")
    kept = {f.relative_to(tmp_path / "kept" / "a_01").as_posix() for f in (tmp_path / "kept").rglob("*") if f.is_file()}
    assert kept == {"01_route/route.npz", "02_profile/profile.npz", "05_track/gates.json"}


def test_a_route_over_the_limit_is_never_sent_as_the_page_never_sends_it():
    class Router:
        def preview(self, waypoints, circuit=False):
            return {"coordinates": [[147.0, -42.0], [147.5, -42.5]], "length_m": 71_200.0}

    job, info = survey.prepare({"id": "a_01", "style": "a_to_b", "points": [[147.0, -42.0], [147.5, -42.5]]}, Router())
    assert job is None and (info["outcome"], info["kind"]) == ("preview_refused", "too_long")
    assert survey.MAX_LENGTH_M == Job.model_fields["max_length_km"].default * 1000
