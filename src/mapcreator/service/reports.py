"""Faults people report on a finished track: a spot on the map and one choice from a list.

Off unless `MAPCREATOR_REPORTS_TOKEN` is set, which is also the key to the page that lists them (`reports.html`). A
report is what `db.JobStore.add_report` stores: the choice, the spot, how far along the road it is, which code built the
track and when. Nothing typed, no name and no address: the keyed hash that holds each visitor to `PER_CLIENT_PER_DAY`
is blanked with the jobs' own.

A report outlives the track's job, which is deleted after 30 days with the road the person drew, so a fault can still be
found and fixed. What's left then is a spot on a road and what was wrong there.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

# What can be wrong, in the order the page offers it: the name stored, and the words people choose from. Add freely, and
# reword freely; a name in use stays, or old reports lose their words.
KINDS: dict[str, str] = {
    "ground_hole": "Hole or gap in the ground",
    "floating": "Something floating, or sunk in the ground",
    "in_the_way": "Something in the way on the road",
    "bump": "Bump or step in the road",
    "too_wide": "Road too wide",
    "too_narrow": "Road too narrow",
    "shape": "Bend, hill or slope not like the real road",
    "surface": "Wrong surface: sealed or gravel",
    "junction": "Side road or junction wrong or missing",
    "sign": "Wrong speed limit or other sign",
    "scenery": "Trees, fences or buildings wrong or missing",
    "ai_cars": "AI cars crash, stop or leave the road here",
    "other": "Something else looks wrong here",
}

# Limits. A person who drives a whole road and marks every fault on it stays well under the first; the second keeps a
# script that gets past the anti-robot check from filling the disk (90 days of it is under 10 MB).
PER_CLIENT_PER_DAY = 20
PER_DAY = 500
# The same visitor marking the same thing on the same track this close to a report of theirs has pressed Send twice.
SAME_SPOT_M = 25.0
KEEP_S = 90 * 86400.0
WEEK_S = 7 * 86400.0
# The most the list page is sent at once, newest first.
LISTED = 1000

# How far from the road a spot may be: past this it isn't about this track. The terrain reaches 700 m either side.
NEAR_M = 700.0
EARTH_RADIUS_M = 6_371_008.8


def metres_between(lon1: float, lat1: float, lon2: float, lat2: float) -> float:
    """Between two places a few kilometres apart at most, on a flat map."""
    k = math.pi / 180
    return EARTH_RADIUS_M * k * math.hypot((lon2 - lon1) * math.cos((lat1 + lat2) / 2 * k), lat2 - lat1)


def road_points(job: Mapping[str, Any]) -> list[tuple[float, float]]:
    """The road a job builds, as (lon, lat): its points, with the path between them where it carries one (`Job.guide`)."""
    points = [(w["lon"], w["lat"]) for w in job["waypoints"]]
    guide = job.get("guide")
    if not guide:
        return points
    out = [points[0]]
    for leg, end in zip(guide, points[1:]):
        out += [(p["lon"], p["lat"]) for p in leg]
        out.append(end)
    return out


def place_on_road(job: Mapping[str, Any], lon: float, lat: float) -> tuple[bool, float | None]:
    """(whether a spot is on this job's track, metres from the start to the nearest part of the road).

    The road between two points can leave the straight line between them by up to about half its length, so a spot may
    too: next to nothing along a path, a long way between the few points of a job without one. Only a path says how far
    along the spot is. Of several joined roads (`Job.joined`) it's near any one, and how far along isn't said: that would
    need to say of which.
    """
    if job.get("joined"):
        return any(place_on_road(road, lon, lat)[0] for road in ({**job, "joined": None}, *job["joined"])), None
    points = road_points(job)
    k = math.pi / 180 * EARTH_RADIUS_M
    kx = k * math.cos(lat * math.pi / 180)
    near, best, best_along, before = False, math.inf, 0.0, 0.0
    for (lon1, lat1), (lon2, lat2) in zip(points, points[1:]):
        ax, ay = (lon1 - lon) * kx, (lat1 - lat) * k
        dx, dy = (lon2 - lon1) * kx, (lat2 - lat1) * k
        length = math.hypot(dx, dy)
        t = min(1.0, max(0.0, -(ax * dx + ay * dy) / (length * length))) if length else 0.0
        off = math.hypot(ax + t * dx, ay + t * dy)
        near = near or off <= NEAR_M + length / 2
        if off < best:
            best, best_along = off, before + t * length
        before += length
    return near, best_along if near and job.get("guide") else None


def week_line(new: int, open_: int, kinds: Mapping[str, int]) -> str:
    """The week's reports in one line for the service's log: how many of what, and never where."""
    what = ", ".join(f"{KINDS.get(kind, kind)} ({n})" for kind, n in kinds.items())
    return f"fault reports: {new} in the last 7 days, {open_} waiting in all" + (f". New: {what}" if what else "")
