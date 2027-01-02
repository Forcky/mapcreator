"""Why a build failed, in words for the person who drew the road: what went wrong, where, and how to fix it.

About half of the public's builds are refused as drawn (17-21 Dec 2026): a point in
a side street, on a driveway, across a divided road. The build's own message says
what it found, but not always what to do, and the points it numbers are the job's,
which include the points the page adds along the previewed line, so "point 5" may
be a point the person never placed. One road was sent five times in three minutes,
refused in the same words each time.

So each failure the page shows gets a `kind` and, from it, a short `title` and a
`fix`, and the spot to mark on the map where there is one. A worker that reports
failure codes sends the kind and the spot (`worker.failure_detail`); for a failure
stored without one (an older worker), the kind is read from the message's fixed
words and the spot from the waypoint it names. Tests check the patterns against the
build's real messages.

The words are ours, fixed per kind; nothing from the request goes into them.
"""

from __future__ import annotations

import re
from typing import Any

from mapcreator.regions import supported

# The route stage's refusals of the route as drawn (`osm_graph.RouteError` and the route stage's own), as
# `worker.public_error` words them, in the order they're tried. The store keeps a failed job's message, so the
# message is what tells them apart when there's no code (`db.is_route_refusal`).
ROUTE_PATTERNS: list[tuple[str, re.Pattern]] = [(kind, re.compile(p)) for kind, p in [
    ("too_short", r"The route is \S+ \S+ long; a track needs at least "),  # route_stage.too_short_message
    ("circuit_too_short", r"The circuit is \S+ \S+ round; a lap needs at least "),  # the same, for a circuit
    ("crosses_itself", r"The circuit meets or crosses its own road\."),  # route_stage.meets_itself_message
    ("no_start_straight", r"There's nowhere on this circuit for a start line"),  # route_stage.NO_SEAM_MESSAGE
    ("too_long", r"The route is \S+ km; the limit is \S+ km\.$"),  # route_stage.RouteTooLong
    ("turns_back", r"The (route|circuit) turns back on itself "),  # route_stage.turns_back_message
    ("side_road", r"Point \d+ is in a side road or track\b"),  # route_stage.turns_back_message, side_street
    ("u_turn", r"The route makes a U-turn "),  # route_stage.u_turn_message
    ("alongside", r"The route comes back alongside itself "),  # route_stage.alongside_message
    ("private_road", r"Point \d+ is on a (private road|private track|private service road)\b"),
    ("rough_track", r"Point \d+ is on a (soft )?track\b[^.]* tagged tracktype="),
    ("four_wd_track", r"Point \d+ is on a four-wheel-drive track\b"),
    ("track_unroutable", r"Point \d+ is on a track\b"),  # osm_graph.refusal_message, tracks not indexed
    ("service_road", r"Point \d+ is on an? [^,]*, tagged service="),  # a driveway, car park aisle, lane or the like
    ("far_from_road", r"Waypoint \d+ is \d+ m from the nearest drivable road\.$"),
    ("no_connection", r"No drivable connection from waypoint \d+ to \d+\.$"),
    ("no_roads", r"No drivable roads in the area\.$"),
    # Several roads in one track (`pipeline.network`).
    ("no_join", r"(Road \d+\b.* doesn't start or finish at a junction of a road before it|The roads are in different map "
                r"zones)\.$"),
    ("crosses_joined", r"Road \d+\b.* crosses or runs along Road \d+\b.* away from where they join\.$"),
    ("join_blocked", r"(Road \d+\b.* can't join Road \d+\b|Road \d+\b.*'s (start|finish) is on Road \d+\b|"
                     r"The road (is too short to join|runs \S+ m from where))"),
    ("joined_too_short", r"Road \d+\b.* is too short: "),
    ("joined_too_long", r"The roads are \S+ km long together; the limit is \S+ km\.$"),
]]
# Refusals of the route as drawn: the same road sent again soon after gets the same answer (`db.REFUSAL_REUSE_S`).
ROUTE_KINDS = frozenset(kind for kind, _ in ROUTE_PATTERNS)
# Other failures the build explains to the person (`worker.user_facing`), by their fixed words.
OTHER_PATTERNS: list[tuple[str, re.Pattern]] = [(kind, re.compile(p)) for kind, p in [
    ("tight_bend", r"This route (has a bend tighter than any real hairpin|turns almost on the spot)"),
    ("gate_blocked", r"The route doubles back on itself in a \S+ m hairpin"),
    ("no_elevation", r"There's no elevation data along this road"),
    ("out_of_area", r"(\(\S+, \S+\) is outside the supported area|All waypoints must be in the same region)"),
]]

# What the worker says of a failure on our side, not the road's (`worker.public_error`).
INTERNAL_ERROR = "The build failed with an internal error. It has been logged for the maintainers."

# What each kind is, in a few words, and what to do about it. "The marked point" is the one the page marks.
TEXT: dict[str, tuple[str, str]] = {
    "too_short": ("The route is too short",
                  "Move the start and finish further apart: a track needs room for its start and finish lines."),
    "circuit_too_short": ("The circuit is too short",
                          "Make the loop bigger: a lap needs room for both starting grids and three timing lines."),
    "crosses_itself": ("The circuit crosses its own road",
                       "A lap can only use each place once, with no crossover. Move the points near the mark so the "
                       "loop goes round without meeting itself."),
    "no_start_straight": ("There's no straight for the start line",
                          "The start line needs about 50 m of straight road with no side road, corner or bridge. Make "
                          "the loop bigger, or take it along a straighter road."),
    "too_long": ("The route is longer than the limit",
                 "Move the points closer together, or build the road as two shorter tracks."),
    "turns_back": ("The route goes back the way it came",
                   "A track can't drive the same road twice. Drag the point near the mark onto the road you mean, "
                   "or remove it."),
    "side_road": ("A point is in a side street",
                  "The route drives into the side street and straight back out. Drag the marked point back onto "
                  "the road you mean, or remove it."),
    "u_turn": ("The route makes a U-turn",
               "A point near the mark is probably on the far side of a divided road. Drag it onto the side the "
               "route is driving on, or finish the track before the turn."),
    "alongside": ("The route comes back beside itself",
                  "It goes round and back up the other side of a divided road. Move the point near the mark, or "
                  "finish the track before it turns."),
    "private_road": ("A point is on a private road",
                     "Private roads and tracks can't be built. Drag the marked point onto a public road or track."),
    "service_road": ("A point is on a driveway, car park or lane",
                     "These can't be built. Drag the marked point onto the road beside it."),
    "rough_track": ("A point is on a track too rough to build",
                    "Drag the marked point onto a road or a firmer track."),
    "four_wd_track": ("A point is on a four-wheel-drive track",
                      "These can't be built yet. Drag the marked point onto a road or another track."),
    "track_unroutable": ("A point is on a track the builder can't use yet",
                         "Drag the marked point onto a road."),
    "far_from_road": ("A point isn't on a road",
                      "Drag the marked point onto the road you mean. Zoom in to place it on the road itself."),
    "no_connection": ("No road connects the marked point to the one before it",
                      "There may be a gate, a one-way street or a gap in the map data between them. Drag the marked "
                      "point onto a road that connects, or add a point on the road between them."),
    "no_roads": ("There are no drivable roads here",
                 "Put the points on a public road or track."),
    "no_join": ("One of the roads doesn't join the others",
                "Each road after the first has to start or finish at a side street of a road before it. Draw this one again, "
                "from a street that leaves one of the others."),
    "crosses_joined": ("Two of the roads cross",
                       "Two roads can only meet where one of them ends. Finish the road at the marked spot, and draw the rest "
                       "as another road."),
    "join_blocked": ("Two of the roads can't be joined there",
                     "The builder can't make a drivable corner at the marked spot. Join the road somewhere else, or leave "
                     "it out."),
    "joined_too_short": ("One of the roads is too short to join",
                         "Each junction takes some of a road's length, and what's left needs room for its start and finish "
                         "lines. Make the road at the marked spot longer, or leave it out."),
    "joined_too_long": ("The roads are longer than the limit together",
                        "Leave one out, or make them shorter."),
    "out_of_area": ("This area isn't supported",
                    f"Put {supported('or', each='every point in ')}. In Australia, all of them must be either in Tasmania "
                    "or on the mainland."),
    "no_elevation": ("There's no height data for this road",
                     "The road may be over water or past the edge of the elevation data. Try a road on land nearby."),
    "gate_blocked": ("A hairpin is too close to the start or finish",
                     "The start or finish line would reach across the road's other leg. Move the end of the route "
                     "near the mark so the track starts or ends on a straighter stretch."),
    "tight_bend": ("A bend is tighter than any real hairpin",
                   "If the point near the mark is off the road, drag it onto the road. If the road really is this "
                   "tight, you can generate it anyway."),
    "tight_bend_floor": ("The route turns almost on the spot",
                         "No car can drive this. It usually means the route turns back at a junction, or a point is "
                         "just off the road: drag the point near the mark onto the road you mean."),
    "internal": ("Something went wrong on our side",
                 "This isn't a problem with your road. It has been logged for the maintainers; try again later."),
}
# The kinds a worker may send as a "route" failure's detail (`api.RouteRefusalDetail`).
DETAIL_KINDS = frozenset(TEXT) - {"tight_bend", "tight_bend_floor", "internal"}
CIRCUIT_TURNS_BACK_FIX = ("Between two points the loop may be taking a short cut and coming back. Add a point on each road of "
                          "the loop, or drag the point near the mark onto the road you mean.")
GATE_BLOCKED_FIX = {
    "start": "The start line would reach across the road's other leg. Drag the start point so the track starts on "
             "a straighter stretch, well clear of the hairpin.",
    "finish": "The finish line would reach across the road's other leg. Drag the finish point so the track ends on "
              "a straighter stretch, well clear of the hairpin.",
    "both": "The start and finish lines would both reach across the road's other leg. Make the route longer, so it "
            "starts and ends well clear of the hairpin.",
}

_POINT = re.compile(r"\b(?:[Pp]oint|[Ww]aypoint) (\d+)\b")
_LEG = re.compile(r"\bwaypoint \d+ to (\d+)\b")
# The job's point numbers in the build's words, which needn't be the person's (module notes).
_NUMBERED = [(re.compile(r"\bfrom waypoint \d+ to \d+\b"), "between the marked point and the one before it"),
             (re.compile(r"\b(?:Point|Waypoint) \d+\b"), "The marked point"),
             (re.compile(r"\b(?:point|waypoint) \d+\b"), "the marked point")]


def kind_of(error: str | None) -> str | None:
    """The kind of failure a stored message is, read from its fixed words, or None where it isn't one we explain."""
    if not error:
        return None
    for kind, pattern in ROUTE_PATTERNS + OTHER_PATTERNS:
        if pattern.match(error):
            return kind
    return None


def _point_of(kind: str, error: str) -> int | None:
    """The waypoint (0-based) a message names: the far end of a leg with no connection, else the point it names."""
    m = _LEG.search(error) if kind == "no_connection" else _POINT.search(error)
    return int(m.group(1)) - 1 if m else None


def unnumbered(error: str) -> str:
    """The build's message with the job's point numbers put as "the marked point"."""
    for pattern, words in _NUMBERED:
        error = pattern.sub(words, error)
    return error


def explain(error: str, failure: dict | None, job: dict, *, internal_error: str | None = None) -> dict[str, Any]:
    """The page's account of a failed job: `kind`, `title`, `fix`, and `lon`/`lat` (and `km` along, where known) of
    the spot to mark. `failure` is the code and detail the worker sent, if any; `job` the job as stored."""
    failure = failure or {}
    code = failure.get("code")
    if code == "route" and failure.get("kind") in TEXT:
        kind = failure["kind"]
    elif code == "tight_bend":
        kind = "tight_bend"
    else:
        kind = kind_of(error) or ("internal" if internal_error is not None and error == internal_error else None)
    out: dict[str, Any] = {"kind": kind}
    if kind is None:
        return out
    if kind == "tight_bend" and code == "tight_bend" and not failure.get("overridable"):
        kind = "tight_bend_floor"
    title, fix = TEXT[kind]
    if kind == "gate_blocked" and failure.get("point_end") in GATE_BLOCKED_FIX:
        fix = GATE_BLOCKED_FIX[failure["point_end"]]
        title = ("A hairpin is too close to both ends" if failure["point_end"] == "both"
                 else f"A hairpin is too close to the {failure['point_end']}")
    if kind == "tight_bend" and job.get("allow_tight_bends"):
        fix = "It was already generated anyway once and still failed. Drag the point near the mark onto the road."
    if kind == "turns_back" and job.get("circuit"):
        fix = CIRCUIT_TURNS_BACK_FIX
    out.update(title=title, fix=fix)
    lon, lat = failure.get("lon"), failure.get("lat")
    point = failure.get("point") if code == "route" else None
    if point is None and code != "tight_bend" and kind in ROUTE_KINDS:
        point = _point_of(kind, error)
    wps = job.get("waypoints") or []
    if (lon is None or lat is None) and isinstance(point, int) and 0 <= point < len(wps):
        lon, lat = wps[point].get("lon"), wps[point].get("lat")
    if isinstance(lon, (int, float)) and isinstance(lat, (int, float)):
        out["lon"], out["lat"] = float(lon), float(lat)
        out["message"] = unnumbered(error)
    else:
        out["message"] = error
    if isinstance(failure.get("along_m"), (int, float)):
        out["km"] = round(failure["along_m"] / 1000, 1)
    return out
