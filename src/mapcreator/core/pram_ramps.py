"""Pram ramps on kerbed town roads: phase 3a of the kerbs and footpaths research (answered 2 Dec 2026, Q8 and Q9).

**Where** (`plan`, the section stage, so the mesh and scenery stages, which run side by side, both read it):
- **Across the route at its mapped crossings:** every OpenStreetMap crossing node on the route itself (`find`, the
  route stage: `highway=crossing`, or any `crossing=*` but `no`), a ramp on each kerbed side at its station.
- **Across the route at the traffic signals' crosswalks** (`core.signals`): a mid-block site's crosswalk at its node;
  a junction's across each of the route's legs that gets pedestrian lanterns, beside that leg's corner posts, unless
  a mapped crossing on that leg (within LEG_REACH_M of the junction) has one already.
- **Across each kerbed side road's mouth** (Q9's rule, which also covers the signals' crosswalks across side roads and
  the crossings mapped near a mouth): a ramp on each of its kerb returns (`core.stubs`), RETURN_CLEAR_M plus a wing in
  from where the return leaves the route's kerb, so the footpath carries on round the return to it and across the mouth.
Each route ramp keeps to full-height kerb, out of every side road's mouth, driveway crossing (`core.kerbs.crossovers`)
and other ramp (PRAM_KERB_GAP_M of kerb between two, TSD-R18), and clear of the signals' corner posts; one that can't
moves along by at most MAX_SHIFT_M. Where it still can't, within RETURN_NEAR_M of a kerbed side road's mouth (a CBD
crossing at the corner, as most are), the return's ramp is that crosswalk's (`served_by_returns`); elsewhere it's left
out (`skipped`). A return too short for a ramp and its wings gets none.

**What** (`core.kerbs`): TSD-R18 type A, cut into the KC kerb as a third weight beside the driveways' crossovers, with
warning TGSIs across it. The ramp's level foot is drawn and physical road at once; nothing stands on it or its wings
(`zone`: trees, and the posts of signs and blades, keep off).
"""

from __future__ import annotations

import numpy as np
import shapely

from mapcreator.core import junctions as jn
from mapcreator.core import kerbs as kc
from mapcreator.core import signals

FORMAT_VERSION = 1
ON_ROUTE_M = 1.0  # a crossing node this near the route's line is on it
LEG_REACH_M = 30.0  # a mapped crossing this far along a signalised junction's leg is that leg's crosswalk
MAX_SHIFT_M = 4.0  # a route ramp moves at most this far from where it's wanted
POST_CLEAR_M = 0.1  # and keeps this clear of a signal corner post's station, beyond its wings
# A crosswalk wanted on the route's kerb within this of a kerbed side road's mouth, where no ramp fits, is the
# return's: a CBD corner's crossing sits at the corner, and the return's own ramp stands there (`served_by_returns`).
RETURN_NEAR_M = MAX_SHIFT_M + 3.0
RETURN_CLEAR_M = 0.3  # a return's ramp leaves this much full kerb where the return leaves the route's kerb
ZONE_BEHIND_M = 0.4  # `zone`: this far behind a ramp's back and round its wings
RETURN_ZONE_M = kc.CHANNEL_M + kc.PRAM_RAMP_M + ZONE_BEHIND_M


# -- the route stage: crossing nodes on the route -----------------------------------------------------------------------

def find(route_xy: np.ndarray, nodes, *, to_lonlat=None) -> dict:
    """The OpenStreetMap crossing nodes on the route (`signals.is_crossing`, within ON_ROUTE_M of its line), each
    {"node", "xy", "at_m", "crossing"} with its station along the routed line, for pedestrian_crossings.json."""
    route_xy = np.asarray(route_xy, float)
    out = {"version": FORMAT_VERSION, "on_route_m": ON_ROUTE_M, "crossings": []}
    if len(route_xy) < 2:
        return out
    line = shapely.LineString(route_xy)
    for n in nodes or ():
        tags = n.get("tags") or {}
        if not signals.is_crossing(tags):
            continue
        p = shapely.Point(n["xy"])
        if line.distance(p) > ON_ROUTE_M:
            continue
        rec = {"node": int(n["id"]), "xy": [round(float(v), 2) for v in n["xy"]],
               "at_m": round(float(line.project(p)), 2),
               "crossing": str(tags.get("crossing") or tags.get("highway") or "")}
        if to_lonlat is not None:
            lon, lat = to_lonlat.transform(*n["xy"])
            rec["lonlat"] = [round(float(lon), 7), round(float(lat), 7)]
        out["crossings"].append(rec)
    out["crossings"].sort(key=lambda r: r["at_m"])
    return out


# -- the kerbs as the mesh stage builds them ------------------------------------------------------------------------------

def built_kerbs(kerbs: kc.Kerbs, s: np.ndarray, ramp_plan: list, rings: list) -> kc.Kerbs:
    """The section's kerbs less any along a slip ramp's or a fork's taper, gore and nose, or a roundabout's arc, whose
    own pieces take the road's edge there (as the mesh stage builds them). A kerbed ring (`roundabouts.kerb_fill`)
    takes only its island side's, strictly inside its mouth: its kerb returns round the outer flares from the mouth's
    first and last rows, and the road's outer side keeps its kerb along the arc."""
    from mapcreator.core import ramps as ramps_core
    from mapcreator.core import roundabouts as rb_core

    s = np.asarray(s, float)
    blocked = {"L": np.zeros(len(s), bool), "R": np.zeros(len(s), bool)}
    if ramp_plan:
        rm = ramps_core.masks(ramp_plan, s)
        blocked = {k: blocked[k] | rm[k] for k in "LR"}
    plain = [r for r in rings or () if not rb_core.kerbed(r)]
    if plain:
        arc = rb_core.cam_mask(plain, s)
        blocked = {k: blocked[k] | arc for k in "LR"}
    out = kerbs.without(blocked, s)
    town = [r for r in rings or () if rb_core.kerbed(r)]
    if town:
        k = {side: np.asarray(out.k[side], float).copy() for side in "LR"}
        for r in town:
            a, b = (int(v) for v in r["mouth"]["rows"])
            k["L" if r["island_side"] == "left" else "R"][a + 1:b] = 0.0
        out = kc.Kerbs(k, out.path, out.paved, out.concrete, out.placed)
    return out


def driveway_crossings(kerbs: kc.Kerbs, found: list, stub_plan: list, driveways: list, s, xy, heading, half_l,
                       half_r, extra=()) -> tuple[dict, list]:
    """The KC vehicular crossings at the driveways' mouths (`kerbs.crossovers`), clear of the side roads' mouths, as
    the mesh stage draws them: each station's crossover weight per side, and a record of each. `extra`: more mouths,
    a council's own driveways (`core.parking.driveways`)."""
    from mapcreator.core import stubs

    drive = jn.mouths(driveways, s, xy, heading, half_l, half_r, band_m=1.0, margin_m=0.0) + list(extra)
    clear = None
    if found:
        side_mouths = jn.mouths(found, s, xy, heading, half_l, half_r, stubs=stubs.by_junction(stub_plan),
                                margin_m=kc.CROSSOVER_CLEAR_M)
        clear = jn.masks(side_mouths, s)
    return kc.crossovers(s, drive, kerbs, clear)


# -- the plan ----------------------------------------------------------------------------------------------------------

class _Side:
    """One side's kerb along the route, and the ramps placed on it so far."""

    def __init__(self, s, k, x, cut, posts):
        self.s, self.k, self.x, self.cut, self.posts = s, k, x, cut, posts
        self.spans: list[tuple[float, float]] = []

    def fits(self, c: int) -> tuple[float, float] | None:
        s = self.s
        if c < 3 or c > len(s) - 4:
            return None
        lo, hi = kc.pram_span(s, c)
        rows = (s >= lo - 1e-6) & (s <= hi + 1e-6)
        if (self.k[rows] < 0.99).any() or (self.x[rows] > 0).any() or self.cut[rows].any():
            return None
        if any(lo - b < kc.PRAM_KERB_GAP_M and a - hi < kc.PRAM_KERB_GAP_M for a, b in self.spans):
            return None
        if any(lo - POST_CLEAR_M < q < hi + POST_CLEAR_M for q in self.posts):
            return None
        return lo, hi

    def place(self, want: float, order: tuple[int, ...] = (1, -1)) -> tuple[int, float, float] | None:
        """The row nearest `want` a ramp fits, by at most MAX_SHIFT_M, trying each way in `order` at each step."""
        s = self.s
        c0 = int(np.clip(np.searchsorted(s, want), 0, len(s) - 1))
        if c0 > 0 and abs(s[c0 - 1] - want) < abs(s[c0] - want):
            c0 -= 1
        step = float(s[1] - s[0]) if len(s) > 1 else 1.0
        for k in range(int(MAX_SHIFT_M / step) + 1):
            for sign in (order if k else (1,)):
                c = c0 + sign * k
                if 0 <= c < len(s):
                    got = self.fits(c)
                    if got is not None:
                        self.spans.append(got)
                        return c, got[0], got[1]
        return None

    def near(self, a: float, b: float) -> bool:
        """Whether a ramp placed already reaches into [a, b]."""
        return any(lo <= b and hi >= a for lo, hi in self.spans)


def plan(s, xy, heading, half_l, half_r, kerbs: kc.Kerbs, x: dict, *, found=(), stub_plan=(), sites=(),
         crossings=(), rings=()) -> dict:
    """Where the pram ramps go (module notes): `kerbs` and the crossovers' weights `x` as the mesh stage builds them
    (`built_kerbs`, `driveway_crossings`), `found` the side roads (junctions.json), `stub_plan` their stubs, `sites` the
    signal sites (signals.json) and `crossings` the crossing nodes on the route (`find`). Returns {"version", "route":
    each ramp on the route's kerb by side, centre row and station and the stretch its wings reach, "returns": each kerb
    return's ramp by its junction and flare, its centre's distance along the flare, "skipped": each wanted and left
    out, and why}. `rings`: the roundabouts (roundabouts.json's): a kerbed one's crossing of each of the route's legs
    gets a ramp on the road's outer side, opposite its outer kerb return's (`roundabouts.crossing_stations`)."""
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float), np.asarray(heading, float)
    out = {"version": FORMAT_VERSION, "route": [], "returns": [], "served_by_returns": [], "skipped": []}
    from mapcreator.core import stubs

    by_id = stubs.by_junction(list(stub_plan))
    tight = jn.mouths(list(found), s, xy, heading, half_l, half_r, stubs=by_id, margin_m=0.0) if found else []
    cut = jn.masks(tight, s)
    # The signals' corners, set by the mouths as `core.signals` sets them (its margins).
    mouth_list = jn.mouths(list(found), s, xy, heading, half_l, half_r, stubs=by_id) if found and sites else []
    spans = signals.junction_spans(mouth_list)

    def station(rec) -> float:
        return jn._station(xy, s, np.asarray(rec["xy"], float), float(rec["at_m"]))

    corners, posts = {}, {"L": [], "R": []}
    for site in sites:
        at = station(site)
        half = signals.CROSSWALK_HALF_M if site["kind"] == "mid_block" else signals.JUNCTION_HALF_M
        corners[site["id"]] = (at, signals.corner_stations(at, spans.get(int(site["node"]), {}), half))
        for (side, _), st in corners[site["id"]][1].items():
            posts[side].append(st)
    sides = {side: _Side(s, kerbs.k[side], np.asarray(x[side], float), cut[side], posts[side]) for side in "LR"}
    # The kerbed side roads' mouths, whose returns get ramps of their own.
    kerbed_mouths = [(jn.SIDE_CODE[st["side"]], float(st["mouth"]["from_m"]), float(st["mouth"]["to_m"]))
                     for st in stub_plan if st.get("kerb")]

    def add(side: str, wants: list, source: str, ref) -> None:
        """A ramp on `side` at the first of `wants` ((station, search order) each) it fits near."""
        if kerbs.k[side][int(np.clip(np.searchsorted(s, wants[0][0]), 0, len(s) - 1))] < 0.99:
            return  # not a kerbed station: nothing wanted
        for want, order in wants:
            got = sides[side].place(want, order)
            if got is not None:
                c, lo, hi = got
                out["route"].append({"side": side, "row": c, "station_m": round(float(s[c]), 2),
                                     "from_m": round(lo, 2), "to_m": round(hi, 2), "source": source, "ref": ref})
                return
        at = wants[0][0]
        near = RETURN_NEAR_M
        served = any(sd == side and a - near <= at <= b + near for sd, a, b in kerbed_mouths)
        out["served_by_returns" if served else "skipped"].append(
            {"side": side, "station_m": round(at, 1), "source": source, "ref": ref,
             **({} if served else {"reason": "no_clear_kerb"})})

    # Mapped crossings on the route, where they are.
    for cr in crossings:
        at = station(cr)
        for side in "LR":
            add(side, [(at, (1, -1))], "crossing", cr["node"])
    # The signals' crosswalks across the route.
    step = float(s[1] - s[0]) if len(s) > 1 else 1.0
    half_span = 3 * step + POST_CLEAR_M  # a ramp's wings reach 3 rows either side of its centre (`kerbs.pram_span`)
    for site in sites:
        at, st = corners[site["id"]]
        if site["kind"] == "mid_block":
            for side in "LR":
                if not sides[side].near(at - signals.CROSSWALK_HALF_M, at + signals.CROSSWALK_HALF_M):
                    add(side, [(at, (1, -1))], "signals", site["id"])
            continue
        for leg in signals.pedestrian_legs(site):
            end = leg.get("route")
            if end not in ("before", "after"):
                continue
            toward = 1 if end == "before" else -1  # the junction's way along the stations
            reach = (at - LEG_REACH_M, at) if end == "before" else (at, at + LEG_REACH_M)
            for side in "LR":
                if sides[side].near(*reach):
                    continue  # a mapped crossing on this leg has its ramp
                corner = st[(side, end)]
                # Between the corner post and the junction; where the mouth leaves no room, beyond the post.
                add(side, [(corner + toward * half_span, (toward, -toward)),
                           (corner - toward * half_span, (-toward, toward))], "signals", site["id"])
    # The kerbed roundabouts' crossings of the route's own legs, opposite their kerb returns' ramps.
    from mapcreator.core import roundabouts as rb_core

    for side, at in rb_core.crossing_stations(list(rings), s, xy):
        if not sides[side].near(at - 1.0, at + 1.0):
            add(side, [(at, (1, -1))], "roundabout", None)
    out["route"].sort(key=lambda r: (r["station_m"], r["side"]))
    # A ramp on each kerbed return.
    for st in stub_plan:
        if not st.get("kerb"):
            continue
        for name in ("upstream", "downstream"):
            pts = np.asarray(st["flares"][name]["points"], float)[:, :2]
            centre = return_centre(pts)
            if centre is None:
                out["skipped"].append({"junction": st["junction"], "flare": name, "reason": "return_too_short"})
                continue
            out["returns"].append({"junction": st["junction"], "flare": name, "side": jn.SIDE_CODE[st["side"]],
                                   "centre_m": round(centre, 2)})
    return out


def along(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, float)
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts[:, :2], axis=0).T))])


def return_row(d: np.ndarray, want: float | None = None) -> int | None:
    """The flare point a return's ramp is centred on (`d`: each point's distance along the flare): the first whose
    ramp leaves RETURN_CLEAR_M of full kerb from the route's kerb, or the nearest to `want`; None where its wings would
    reach either end of the flare (the route's kerb or the stub's)."""
    d = np.asarray(d, float)
    n = len(d)

    def ok(c: int) -> bool:
        if not 1 <= c <= n - 2:
            return False
        p = kc.pram_weights(d, [c])
        lo, _ = kc.pram_span(d, c)
        return p[0] == 0 and p[-1] == 0 and lo - d[0] >= RETURN_CLEAR_M - 1e-9

    if want is not None:
        c = int(np.argmin(np.abs(d - want)))
        return c if ok(c) else None
    return next((c for c in range(1, n - 1) if ok(c)), None)


def return_centre(pts: np.ndarray) -> float | None:
    """Where a return's ramp is centred, in metres along its flare's points (`return_row`), or None."""
    d = along(pts)
    c = return_row(d)
    return None if c is None else float(d[c])


def return_paved(d: np.ndarray, c: int, paved_main: float) -> np.ndarray:
    """The footpath carried round a return to its ramp (Q9): the route's footpath width from where the return leaves
    the route's kerb to a metre past the ramp's wing, then none (ending across one quad, never a few millimetres
    wide, which would leave a sliver between it and the grass behind); nothing at the stub's end."""
    d = np.asarray(d, float)
    lo, hi = kc.pram_span(d, c)
    out = np.where(d <= hi + 1.0, float(paved_main), 0.0)
    out[-1] = 0.0
    return out


# -- what keeps off them ------------------------------------------------------------------------------------------------

def station_masks(doc: dict | None, s: np.ndarray) -> dict[str, np.ndarray] | None:
    """The stations each side's route ramps change, their wings included: no post stands there."""
    if not doc or not doc.get("route"):
        return None
    s = np.asarray(s, float)
    out = {"L": np.zeros(len(s), bool), "R": np.zeros(len(s), bool)}
    for r in doc["route"]:
        out[r["side"]] |= (s >= r["from_m"] - POST_CLEAR_M) & (s <= r["to_m"] + POST_CLEAR_M)
    return out


def layout_intervals(route: list[dict], s: np.ndarray, reverse: bool) -> list[tuple[float, float]]:
    """The route's ramps as drawn (`plan`'s "route"), wings included, as (from, to) metres from a layout's start, on
    either side: no timing gate stands beside one (`layout.gate_distances`). A ramp's foot is drivable road out to
    PRAM_RAMP_M behind the kerb's face, and its wings' hidden ramp nearly as far, past where a gate's end stands on a
    kerbed road (`kerbs.GATE_BEHIND_M`), so a gate there would end on the road."""
    s0, total = float(s[0]), float(s[-1] - s[0])
    spans = [(float(r["from_m"]) - s0, float(r["to_m"]) - s0) for r in route]
    if reverse:
        spans = [(total - b, total - a) for a, b in spans]
    return sorted(spans)


def zone(doc: dict | None, s, xy, heading, half_l, half_r, stub_plan=()) -> shapely.Geometry | None:
    """The ground each ramp takes, wings included, from the road's edge to ZONE_BEHIND_M behind its back: no tree
    stands there, and no sign's post. Route ramps from the plan's stations; a return's round its flare's points."""
    if not doc or not (doc.get("route") or doc.get("returns")):
        return None
    s, xy, heading = np.asarray(s, float), np.asarray(xy, float), np.asarray(heading, float)
    half = {"L": np.asarray(half_l, float), "R": np.asarray(half_r, float)}
    parts = []
    for r in doc.get("route", []):
        rows = (s >= r["from_m"] - 0.5) & (s <= r["to_m"] + 0.5)
        h = half[r["side"]]
        parts.append(kc.band(xy, heading, rows, r["side"], h, h + RETURN_ZONE_M))
    flares = {(st["junction"], name): st["flares"][name]["points"] for st in stub_plan for name in st["flares"]}
    for r in doc.get("returns", []):
        pts = flares.get((r["junction"], r["flare"]))
        if pts is None:
            continue
        pts = np.asarray(pts, float)[:, :2]
        d = along(pts)
        c = return_row(d, r["centre_m"])
        if c is None:
            continue
        lo, hi = kc.pram_span(d, c)
        keep = (d >= lo - 0.5) & (d <= hi + 0.5)
        if keep.sum() >= 2:
            parts.append(shapely.LineString(pts[keep]).buffer(RETURN_ZONE_M))
    return shapely.union_all(parts) if parts else None


def summary(doc: dict | None) -> dict:
    if not doc:
        return {"route": 0, "returns": 0}
    by = {}
    for r in doc.get("route", []):
        by[r["source"]] = by.get(r["source"], 0) + 1
    return {"route": len(doc.get("route", [])), "returns": len(doc.get("returns", [])), "by_source": by,
            "served_by_returns": len(doc.get("served_by_returns", [])), "skipped": len(doc.get("skipped", []))}
