"""A bend too tight to drive is a route failure (the person who drew the road can fix or accept it), not a
build failure; with `allow_tight_bends` it's a warning, down to a floor."""

import numpy as np
import pytest

from mapcreator.core import ai_line, validate
from mapcreator.core import centreline
from mapcreator.job import Job
from mapcreator.pipeline.validate_stage import TightBend, ValidationFailed, refuse_tight_bend
from mapcreator.regions import job_region


def line(min_radius: float) -> ai_line.AiLine:
    n = 200
    extra = np.zeros((n, ai_line.EXTRA_FIELDS))
    radius = np.full(n, 300.0)
    radius[120] = min_radius
    extra[:, 4] = radius
    extra[:, 0] = np.minimum(np.sqrt(ai_line.MU * ai_line.G * radius), ai_line.V_MAX)
    pos = np.column_stack([np.arange(n, dtype=float), np.zeros(n), np.zeros(n)])
    return ai_line.AiLine(pos=pos, length=np.arange(n, dtype=float), extra=extra)


def test_a_gentle_road_passes():
    rep = validate.Report()
    validate.bend_checks(rep, "main", line(40.0))
    assert rep.ok and not rep.bends and not rep.warnings


def test_a_tight_bend_is_a_route_failure_and_says_where():
    rep = validate.Report()
    validate.bend_checks(rep, "main", line(3.2))
    assert rep.failed == [] and len(rep.route_failed) == 1 and not rep.ok
    assert rep.bends == [validate.TightBend("main", 3.2, 120.0, 0.0)]


def test_asked_for_it_is_a_warning():
    rep = validate.Report()
    validate.bend_checks(rep, "main", line(3.2), allow_tight_bends=True)
    assert rep.ok and rep.route_failed == [] and len(rep.warnings) == 1


def test_below_the_floor_not_even_on_request_and_the_slow_ai_is_put_down_to_the_bend():
    rep = validate.Report()
    validate.bend_checks(rep, "main", line(2.0), allow_tight_bends=True)  # 4.5 m/s at the bend
    assert not rep.ok and rep.failed == [] and len(rep.route_failed) == 1


def test_the_floor_keeps_the_ai_speed_check_passing():
    assert np.sqrt(ai_line.MU * ai_line.G * validate.FLOOR_RADIUS_M) > validate.MIN_AI_SPEED


def test_tight_bend_messages_are_for_people():
    can = TightBend(3.2, 442.0, 147.4389, -42.7337, True)
    assert isinstance(can, ValidationFailed)
    assert "3.2 m radius, about 0.4 km from the start" in str(can) and "generate it anyway" in str(can)
    assert can.detail() == {"radius_m": 3.2, "along_m": 442.0, "lon": 147.4389, "lat": -42.7337, "overridable": True}
    cannot = TightBend(1.1, 2500.0, 147.0, -42.0, False)
    assert "no car can drive" in str(cannot) and "anyway" not in str(cannot)


JOB = {"track_id": "t", "waypoints": [{"lon": 147.33, "lat": -42.81}, {"lon": 147.35, "lat": -42.80}]}


def corner(turn_deg: float, out_m: float) -> centreline.Centreline:
    """A smoothed line that turns once by `turn_deg`, `out_m` from its start and 600 m from its end."""
    x, y = job_region(Job(**JOB).waypoints).to_xy().transform(147.33, -42.81)
    a = np.radians(turn_deg)
    return centreline.smooth(np.array([(x, y), (x + out_m, y), (x + out_m + 600 * np.cos(a), y + 600 * np.sin(a))]))


def test_a_bend_the_finished_track_would_fail_for_is_refused_as_soon_as_the_line_is_known():
    tight, gentle = corner(165, 700), corner(60, 700)
    refuse_tight_bend(Job(**JOB), gentle.s, gentle.xy, gentle.curvature)
    with pytest.raises(TightBend) as e:
        refuse_tight_bend(Job(**JOB), tight.s, tight.xy, tight.curvature)
    at = np.arange(ai_line.END_INSET_M, tight.s[-1] - ai_line.END_INSET_M)
    r = ai_line.radius_of(np.interp(at, tight.s, tight.curvature)).min()
    assert e.value.radius_m == pytest.approx(r) and r < validate.MIN_RADIUS_M
    assert e.value.along_m == pytest.approx(700, abs=15)
    assert (e.value.lon, e.value.lat) == pytest.approx((147.3386, -42.81), abs=1e-3)
    near = corner(165, 200)  # by an end, where it may block a gate: the finished track's check says which
    refuse_tight_bend(Job(**JOB), near.s, near.xy, near.curvature)


def test_a_bend_that_was_asked_for_goes_on_down_to_the_floor():
    asked = Job(**JOB, allow_tight_bends=True)
    tight, too_tight = corner(165, 700), corner(172, 700)
    with pytest.raises(TightBend) as e:
        refuse_tight_bend(Job(**JOB), tight.s, tight.xy, tight.curvature)
    assert e.value.overridable
    refuse_tight_bend(asked, tight.s, tight.xy, tight.curvature)
    with pytest.raises(TightBend) as e:
        refuse_tight_bend(asked, too_tight.s, too_tight.xy, too_tight.curvature)
    assert not e.value.overridable and e.value.radius_m < validate.FLOOR_RADIUS_M
