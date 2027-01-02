"""The preview of a road that joins others already drawn, for one track of several (`Job.joined`).

Each road after the first starts or finishes, or both, where a side road leaves one drawn before it. Nobody clicks that
junction to the metre, so a road may be drawn from anywhere along an earlier one, or from a little way up the side
street: `preview` puts its end on the earlier road, asks the router, and cuts off what runs along roads already drawn.
What's left starts at the junction. The build does the same on its own map (`pipeline.network.joined_job`), and only it
knows whether the junction can be drawn, so it may still refuse one that passes here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import shapely

from mapcreator.core import road_joints
from mapcreator.core.centreline import cumulative
from mapcreator.job import Waypoint
from mapcreator.pipeline.joins import JOIN_M, USUAL_JOIN_M, long_enough
from mapcreator.pipeline.route_stage import MIN_LENGTH_M
from mapcreator.regions import job_region
from mapcreator.service.routing import RoutePreview, line_ends

AT_ROAD_M = 3.0  # an end this near a road's line is on it
ON_LINE_M = 0.5  # closer than this it needn't be moved onto it
SHARED_M = 0.3  # and a point of both roads' lines, this near
KEEP_M = 10.0  # the person's points this much past the junction are kept
ANGLE_AT_M = 15.0  # two roads' directions at a junction are to their points this far out (`junctions.ANGLE_AT_M`)
MIN_ANGLE_DEG = 15.0  # and one that leaves at less than this gets no corner (`junctions.gore_only`)
NOT_ROADS = {"track", "service"}  # what leaves a road by one of these isn't built as a junction (`junctions.DRIVABLE`)
ROAD_END_M = 25.0  # a junction this near the start or finish of the road it's on has no room for the start or finish line

REFUSED = {"too_short", "turns_back"}

NO_JOIN = ("This road doesn't start or finish on a road you've already drawn. Put its first or last point on one of them, "
           "where a side street leaves it.")
SAME_ROAD = "This road runs along the ones you've already drawn all the way. Put its other end up a side street."


def _not_joined(preview: RoutePreview, message: str, at: Sequence[float] | None = None) -> RoutePreview:
    out = {**preview, "not_joined": {"message": message}}
    if at is not None:
        out["not_joined"] |= {"lon": round(float(at[0]), 6), "lat": round(float(at[1]), 6)}
    return out


def preview(route: Callable[[list[Waypoint]], RoutePreview], waypoints: Sequence[Waypoint],
            roads: Sequence[RoutePreview]) -> RoutePreview:
    """`route`'s preview of a road through `waypoints` that joins `roads` (their previews, in the order drawn), from the
    junction. It has `joins`, where it joins which, and the `waypoints` to build it from; or
    `not_joined`, with why it doesn't, and where."""
    region = job_region([*waypoints, *(Waypoint(lon=p[0], lat=p[1]) for r in roads
                                       for p in (r["coordinates"][0], r["coordinates"][-1]))])
    to_xy, to_lonlat = region.to_xy(), region.to_lonlat()

    def metres(points) -> np.ndarray:
        a = np.asarray(points, float)
        return np.column_stack(to_xy.transform(a[:, 0], a[:, 1]))

    def place(xy) -> Waypoint:
        lon, lat = to_lonlat.transform(float(xy[0]), float(xy[1]))
        return Waypoint(lon=round(lon, 7), lat=round(lat, 7))

    lines = [metres(r["coordinates"]) for r in roads]
    drawn = shapely.MultiLineString(lines)
    points = list(waypoints)
    for i in (0, -1):
        p = shapely.Point(metres([(points[i].lon, points[i].lat)])[0])
        if ON_LINE_M < drawn.distance(p) <= road_joints.NEAR_END_M:
            points[i] = place(shapely.shortest_line(drawn, p).coords[0])
    found = route(points)
    if found.keys() & REFUSED and points != list(waypoints):
        points = list(waypoints)  # as they were, then: the way from that road may not be up this street
        found = route(points)
    if found.keys() & REFUSED:
        return found
    if "waypoints" in found:  # moved to put the route right (`easing`)
        points = [Waypoint(**w) for w in found["waypoints"]]

    xy = metres(found["coordinates"])
    line, s = shapely.LineString(xy), cumulative(xy)
    start, finish = road_joints.leaves(xy, lines), line.length - road_joints.leaves(xy[::-1], lines)
    if finish - start < 1.0:
        return _not_joined(found, SAME_ROAD)
    # The junction is a point of both roads' lines, where the map has one.
    shared = s[shapely.distance(drawn, shapely.points(xy)) <= SHARED_M]
    if start > 0.0 and (near := shared[(shared <= start + SHARED_M) & (shared >= start - KEEP_M)]).size:
        start = float(near[-1])
    if finish < line.length and (near := shared[(shared >= finish - SHARED_M) & (shared <= finish + KEEP_M)]).size:
        finish = float(near[0])
    if start > 1.0 or finish < line.length - 1.0:
        along = [line.project(shapely.Point(q)) for q in metres([(w.lon, w.lat) for w in points])]
        between = [w for w, d in zip(points[1:-1], along[1:-1]) if start + KEEP_M < d < finish - KEEP_M]
        ends = [place(line.interpolate(d).coords[0]) if moved else w for d, moved, w in (
            (start, start > 1.0, points[0]), (finish, finish < line.length - 1.0, points[-1]))]
        points = [ends[0], *between, ends[1]]
        notes = found.get("eased")
        found = route(points)
        if found.keys() & REFUSED:
            return found
        points = [Waypoint(**w) for w in found["waypoints"]] if "waypoints" in found else points
        if notes or "eased" in found:
            found["eased"] = list(dict.fromkeys([*(notes or []), *found.get("eased", [])]))
        xy = metres(found["coordinates"])
    # Its ends are where the line has them, as a job's are (`routing.line_ends`).
    found["waypoints"] = [w.model_dump() for w in line_ends(found, points)]
    return _judged(found, xy, lines, [r.get("rings") or [] for r in roads])


def _too_short(length_m: float, joins: list[dict]) -> str | None:
    """Why a road has no room between the corners it's joined at, or None where it may have. Each takes at least the
    first of JOIN_M, and the build knows whether it takes more, so one that passes here may still be too short."""
    ends = len(joins)
    if length_m >= MIN_LENGTH_M + ends * JOIN_M[0]:
        return None
    where = (f"Where it joins road {joins[0]['road'] + 1}, about {USUAL_JOIN_M:.0f} m of it becomes part of the junction"
             if ends == 1 else f"About {USUAL_JOIN_M:.0f} m at each end becomes part of the junction there")
    return (f"This road is {length_m:.0f} m long. {where}, and at least {MIN_LENGTH_M:.0f} m has to be left for its start "
            f"and finish lines. Make it {long_enough(MIN_LENGTH_M + ends * USUAL_JOIN_M)} or longer.")


def _angle(road: shapely.LineString, at: float, mine: shapely.LineString) -> float:
    """The angle (degrees, up to 90) between a road and one that leaves it, `at` metres along."""
    def way(line, a, b):
        d = np.subtract(line.interpolate(b).coords[0], line.interpolate(a).coords[0])
        return np.arctan2(d[1], d[0])

    off = [way(mine, 0.0, ANGLE_AT_M) - way(road, at, at + d) for d in (ANGLE_AT_M, -ANGLE_AT_M)]
    return float(np.degrees(np.abs(np.angle(np.exp(1j * np.array(off))))).min())


def _judged(found: RoutePreview, xy: np.ndarray, lines: list[np.ndarray],
            rings: list[list[list[float]]]) -> RoutePreview:
    """`found`, whose line is `xy`, with where it joins the roads drawn before it (their `lines`, and the stretches of
    each on a roundabout), or why it doesn't."""
    coords = found["coordinates"]
    joins = []
    for end, i in (("start", 0), ("finish", -1)):
        p = shapely.Point(xy[i])
        off = [shapely.LineString(line).distance(p) for line in lines]
        k = int(np.argmin(off))
        if off[k] <= AT_ROAD_M:
            joins.append({"end": end, "road": k, "lon": coords[i][0], "lat": coords[i][1]})
    if not joins:
        return _not_joined(found, NO_JOIN)
    for j in joins:
        n, place = j["road"] + 1, (j["lon"], j["lat"])
        road, mine = shapely.LineString(lines[j["road"]]), shapely.LineString(xy if j["end"] == "start" else xy[::-1])
        at = road.project(shapely.Point(mine.coords[0]))
        if min(at, road.length - at) < ROAD_END_M:
            return _not_joined(found, f"This road meets road {n} right at its end. Join it part way along, or go back and "
                                      f"make road {n} longer.", place)
        here = 0.0 if j["end"] == "start" else mine.length
        if any(a - AT_ROAD_M <= at <= b + AT_ROAD_M for a, b in rings[j["road"]]) or any(
                a - AT_ROAD_M <= here <= b + AT_ROAD_M for a, b in found.get("rings", ())):
            return _not_joined(found, f"This road meets road {n} at a roundabout, and roads can't be joined there yet. Join "
                                      "it at a side street instead.", place)
        if (found.get("ends") or [None, None])[0 if j["end"] == "start" else 1] in NOT_ROADS:
            return _not_joined(found, f"This road leaves road {n} along a track, a driveway or a service road, and those "
                                      "can't be joined yet. Join it at a street instead.", place)
        if _angle(road, at, mine) < MIN_ANGLE_DEG:
            return _not_joined(found, f"This road leaves road {n} at too shallow an angle to make a corner of. Join it "
                                      "somewhere else.", place)
    met = road_joints.meets(xy, {j["end"] for j in joins}, lines)
    if met is not None:
        k, spot, _ = met
        at = int(np.argmin(np.hypot(*(xy - spot).T)))
        return _not_joined(found, f"This road crosses or runs along road {k + 1} at the marked spot, and two roads can only "
                                  f"meet where one of them ends. Finish it at road {k + 1}, then draw the rest as another "
                                  "road.", coords[at])
    short = _too_short(found["length_m"], joins)
    if short is not None:
        return _not_joined(found, short)
    found["joins"] = joins
    return found
