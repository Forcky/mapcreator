"""Stage 2: smooth the centreline, drape it on the DEM, and smooth the elevation profile."""

from __future__ import annotations

import logging
from dataclasses import asdict

import numpy as np

from mapcreator.config import Settings
from mapcreator.core import ai_line, banking, bridges, dem_age, layout, reach
from mapcreator.core import centreline as cl
from mapcreator.core import circuit as circuit_core
from mapcreator.core import crossings as crossings_core
from mapcreator.core import gates as gates_core
from mapcreator.core import kerbs as kerbs_core
from mapcreator.core import profile as pf
from mapcreator.core import section as sec
from mapcreator.job import Job
from mapcreator.pipeline import joins, race_track, route_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.regions import FINE_DEM_M, job_region

log = logging.getLogger(__name__)

STAGE = "02_profile"
# DEM tiles are fetched this far either side of the road: the terrain corridor and a margin (`core.reach`).
CORRIDOR_M = reach.DEM_M
FILL_TAGS = {"bridge", "tunnel"}
# A crossing (route distance) is matched to the nearest smoothed-centreline station within this of where it falls.
CROSSING_MATCH_M = 50.0
# A race track's bridge over its own lap is at least this high, road to road: 1.8 m for a car, under a deck 1.2 m deep
# (estimates).
OWN_GAP_M = 3.0
DEM_SOURCES = "dem_sources.json"  # which elevation source each stretch took, where the DEM picks per place


def _fill_mask(run_idx: np.ndarray, runs: list[dict]) -> np.ndarray:
    flagged = np.array(
        [any(r["tags"].get(t, "no") not in ("no", "") for t in FILL_TAGS) for r in runs], dtype=bool
    )
    return flagged[run_idx]


def _tagged(run_idx: np.ndarray, runs: list[dict], test) -> np.ndarray:
    """Per station: is its run's way a bridge (`crossings.is_bridge`) or a tunnel (`crossings.is_tunnel`)?"""
    return np.array([test(r["tags"]) for r in runs], dtype=bool)[run_idx]


def _fit_speeds(run_idx: np.ndarray, runs: list[dict]) -> np.ndarray:
    """Per station: the speed (m/s) its road is surely fit for, from its class and posted limit (`profile.mend_speed`)."""
    tags = [r["tags"] for r in runs]
    return np.array([pf.mend_speed(t.get("highway"), kerbs_core.maxspeed_kmh(t)) for t in tags])[run_idx]


def _fit_limits(run_idx: np.ndarray, runs: list[dict]) -> np.ndarray:
    """Per station: the most (g) its road may really pull at that speed (`profile.mend_limit`)."""
    return np.array([pf.mend_limit(r["tags"].get("highway")) for r in runs])[run_idx]


def crossing_stations(line: cl.Centreline, route_xy: np.ndarray, found: list[dict]) -> np.ndarray:
    """Each crossing's station along the smoothed centreline: the nearest to its point among those within
    CROSSING_MATCH_M of its distance along the route, scaled to the centreline's length."""
    if not found:
        return np.zeros(0)
    scale = float(line.s[-1]) / max(float(cl.cumulative(route_xy)[-1]), 1e-9)
    out = []
    for c in found:
        near = np.flatnonzero(np.abs(line.s - c["at_m"] * scale) <= CROSSING_MATCH_M)
        if not len(near):
            continue
        d = np.hypot(*(line.xy[near] - np.asarray(c["xy"], dtype=float)).T)
        out.append(float(line.s[near[int(np.argmin(d))]]))
    return np.array(out)


def run(job: Job, settings: Settings, work: WorkDir) -> dict:
    region = job_region(job.waypoints)
    route = np.load(work.root / route_stage.STAGE / "route.npz")
    runs = work.read_json(route_stage.STAGE, "runs.json")

    line = cl.smooth(route["xy"], closed=job.circuit, ease=True)
    joined = joins.load(work)
    if joined is not None:
        line = joined.line(line)
    if job.circuit:
        line.xy = circuit_core.unringed(line.xy)
    if not job.circuit and line.s[-1] < layout.MIN_LENGTH_M:
        # Long enough as mapped (`route_stage.refusal`), but smoothing took too much off its bends: 137 m of a winding
        # street came out at 107 m, and only the track stage said so, as an internal error.
        raise route_stage.RouteTooShort(route_stage.too_short_message(float(line.s[-1])), kind="too_short")
    if race_track.venue(work) is None:  # a race track's layouts may each leave part of the line out
        from mapcreator.pipeline import validate_stage  # it reads this stage's output

        validate_stage.refuse_tight_bend(job, line.s, line.xy, line.curvature)
    # A circuit's filters run on past the join, so the road meets itself there as it does anywhere (`core.circuit`).
    wrap = circuit_core.Wrap(line.s, job.circuit)
    run_idx = route["seg_run"][np.clip(line.source_index, 0, len(route["seg_run"]) - 1)]

    dem = region.elevation(settings)
    tiles = dem.load_corridor(line.xy, CORRIDOR_M)
    z_raw = dem.sample(line.xy[:, 0], line.xy[:, 1])
    # Sources that pick their data per road (the national fallback) say which they used, for ATTRIBUTION.txt.
    if hasattr(dem, "attributions"):
        work.write_json(STAGE, "attributions.json", [asdict(a) for a in dem.attributions])

    # A coarse DEM samples the hillside as much as the road: filter far above its cell size
    # and cap the grade at what a sealed road plausibly has.
    resolution = getattr(dem, "resolution_m", 2.0)
    coarse = resolution > FINE_DEM_M
    cutoff = pf.coarse_cutoff(resolution) if coarse else pf.DEFAULT_CUTOFF_M
    # Where the DEM really has the detail its grid suggests. A fine DEM made of mixed sources is checked
    # along the road; the section and mesh stages read this too (camber, guard rails).
    fine_source = "resolution"
    if coarse:
        fine = np.zeros(len(line.s), dtype=bool)
    elif getattr(dem, "mixed_detail", False):
        try:
            fine, fine_source = dem.lidar_mask(line.xy), "LiDAR index"
        except Exception as e:  # noqa: BLE001 - the index only sharpens the profile; fall back to the ground
            log.warning("LiDAR index unavailable (%s: %s); judging the DEM by its texture", type(e).__name__, e)
            fine, fine_source = pf.fine_stations(line.s, line.xy, line.heading, dem.sample), "texture"
    else:
        fine = np.ones(len(line.s), dtype=bool)
    in_tunnel = _tagged(run_idx, runs, crossings_core.is_tunnel)
    on_bridge = _tagged(run_idx, runs, crossings_core.is_bridge)
    # Where the mapped line runs up a cutting beside the road, profile the road's own strip instead: a strip as
    # wide as the road is mapped (its width tags, or the class default for its surface; core/section.py).
    width = sec.mapped_width([r["tags"] for r in runs], line.s, run_idx)
    strip = pf.road_strip_heights(wrap.s, wrap.out(line.xy), wrap.out(line.heading), dem.sample, wrap.out(z_raw),
                                  wrap.out(fine), width=wrap.out(width),
                                  roofed=wrap.out(in_tunnel), bridge=wrap.out(on_bridge)) if not coarse else None
    place = race_track.venue(work)
    if strip is not None and place is not None and "steep_banks" in place.facts:  # a speedway's road is the bank
        strip = pf.RoadStrip.own(wrap.out(z_raw))
    # Where a road, a railway or a path crosses over the route, a hump the DEM shows there is bridged like the route's
    # own bridges.
    crossed = route_stage.crossings(work) + route_stage.crossing_lines(work)
    over = crossings_core.over(crossed)
    over_at = crossing_stations(line, route["xy"], over)
    if place is not None:  # and a race track's own bridge, where the lap passes under itself
        own = bridges.own_meetings(line.s, line.xy, on_bridge)
        over_at = np.append(over_at, line.s[[low for _, low, _ in own]])
    under = pf.humps_under(wrap.s, wrap.out(z_raw) if coarse else strip.z, wrap.at(over_at))
    # So is an old lap's road where the ground has been built up since it was raced on.
    raised = race_track.raised_since(place, line.xy)
    fill = wrap.out(_fill_mask(run_idx, runs) | raised) | under
    mended, roof = np.zeros((2, len(wrap.s)), dtype=bool)
    if not coarse:  # the batter in front of a bridge's abutment isn't road either
        ends = pf.abutments(wrap.s, strip.z, wrap.out(on_bridge), wrap.out(fine) & ~strip.coarse)
        # Nor is a cutting whose roof the route is, over a railway, road or path in a tunnel.
        # The strip beside the line may already have carried the road over it, from part-way down its batters: so the
        # ground along the line is asked too.
        below = wrap.at(crossing_stations(line, route["xy"], crossings_core.tunnelled_under(crossed)))
        solid = wrap.out(fine) & ~strip.coarse
        roof = pf.dips_over(wrap.s, strip.z, below, solid) | pf.dips_over(wrap.s, wrap.out(z_raw), below, solid)
        fill |= ends | roof
    if coarse:
        prof = pf.smooth_profile(wrap.s, wrap.out(z_raw), fill, cutoff_m=cutoff)
    else:
        detail = wrap.out(fine) & ~strip.coarse
        ground = strip.z if job.circuit else pf.level_ends(wrap.s, strip.z, detail & ~fill)
        # On coarse cells a road along a bank has the stairs of its edge in its heights. A race track of its own is wide
        # enough to be read as it is (`section.coarse_camber`).
        harder = None
        if resolution > sec.COARSE_CELL_M and (place is None or race_track.on_public_roads(place)):
            harder = pf.along_a_bank(wrap.s, wrap.out(line.xy), wrap.out(line.heading), dem.sample, wrap.out(width),
                                     np.nan_to_num(strip.strip_offset))
        prof = pf.mixed_profile(wrap.s, ground, fill, detail, harder=harder)
        # Ground no road could follow at its posted speed (half-built earthworks, ground older than the road), rebuilt.
        # A coarse DEM's profile is smoothed and capped too hard to hold any.
        fit, limits = _fit_speeds(run_idx, runs), _fit_limits(run_idx, runs)
        if race_track.planned(place):
            fit, limits = np.full(len(fit), pf.MEND_PLANNED_KMH / 3.6), np.full(len(limits), pf.MEND_MOTORWAY_G)
        speed = ai_line.speed_profile(wrap.s, wrap.out(line.curvature), prof.grade, wrap.out(fit))
        # First the jolts that only the line has, where it keeps to the road's edge: the road beside it is even.
        evened = pf.even_beside(wrap.s, wrap.out(line.xy), wrap.out(line.heading), dem.sample, ground, prof, speed,
                                detail & ~fill, wrap.out(width))
        if not np.array_equal(evened, ground, equal_nan=True):
            prof = pf.mixed_profile(wrap.s, evened, fill, detail, harder=harder)
        # A motorway's smaller limit finds places at good bridges too: those keep at least their height.
        prof, moved = pf.mend(wrap.s, prof, evened, speed, detail, wrap.out(limits),
                              hold=wrap.out(on_bridge & (limits < pf.MEND_G)))
        mended = (np.abs(moved) > pf.MEND_MIN_M) | (np.abs(evened - strip.z) > pf.MEND_MIN_M) | roof
    if coarse:
        first = prof
        capped = pf.cap_grade(wrap.s, first.z)
        prof = pf.smooth_profile(wrap.s, capped, np.zeros(len(wrap.s), bool), cutoff_m=pf.DEFAULT_CUTOFF_M)
        prof.filled = first.filled
    under, mended = wrap.back(under), wrap.back(mended) | raised
    prof = pf.Profile(z_raw=z_raw, z=wrap.back(prof.z), grade=wrap.back(prof.grade),
                      vertical_curvature=wrap.back(prof.vertical_curvature), filled=wrap.back(prof.filled))
    if strip is not None:
        strip = pf.RoadStrip(*(wrap.back(a) for a in (strip.z, strip.off_road, strip.coarse, strip.strip_offset)))
    prof = _oval(job, place, line, wrap, width * job.width.factor / 2, dem, prof)
    if joined is not None:
        prof.z, prof.grade, prof.vertical_curvature = joined.height(line.s, prof.z, prof.grade,
                                                                    prof.vertical_curvature)
    if place is not None:
        for p, low, top in own:
            if prof.z[top] - prof.z[low] < OWN_GAP_M:  # as on heights too coarse to show the bridge
                raise route_stage.RouteTurnsBack(route_stage.meets_itself_message(), kind="crosses_itself",
                                                 xy=(float(p[0]), float(p[1])), along_m=float(line.s[top]))
        dug = bridges.UnderOwnDecks.of(dem, {"s": line.s, "xy": line.xy, "z": prof.z, "bridge": on_bridge, "under": under},
                                       width * job.width.factor / 2)
        if dug is not dem:  # the ground under the bridge as the mesh stage has it
            z_raw = np.where(on_bridge, dug.sample(line.xy[:, 0], line.xy[:, 1]), z_raw)
    fords = _fords(work, line, prof, on_bridge | in_tunnel)
    st = pf.stats(line.s, prof)

    np.savez_compressed(
        work.stage(STAGE) / "centreline.npz",
        s=line.s, xy=line.xy, heading=line.heading, curvature=line.curvature, run=run_idx,
        z_raw=z_raw, z=prof.z, grade=prof.grade, vc=prof.vertical_curvature, filled=prof.filled,
        # Off-road stretches with no road strip are profiled as coarse, so camber and rails treat them so too.
        fine=fine & ~strip.coarse if strip is not None else fine,
        # Where the profile isn't the ground's: the route's own bridges and tunnels (by their tags), and the humps
        # bridged under a road crossing over (`under`), and ground no road could follow, or the road has a tunnel's roof
        # over (`mended`). The section stage gives them crown only, and the mesh stage puts rails along the bridges.
        bridge=on_bridge,
        tunnel=in_tunnel,
        under=under,
        mended=mended,
    )
    summary = st.as_dict() | {
        "dem_tiles": tiles,
        "dem_resolution_m": getattr(dem, "resolution_m", None),
        "dem_lidar_coverage": getattr(dem, "coverage", None),
        "profile_cutoff_m": cutoff,
        "grade_capped": coarse or not fine.all(),
        "dem_fine_share": round(float(fine.mean()), 3),
        "dem_fine_source": fine_source,
        "centreline_max_deviation_m": round(line.max_deviation_m, 2),
        "min_radius_m": round(float(1 / max(np.abs(line.curvature).max(), 1e-9)), 1),
        "off_road_m": round(float(strip.off_road.sum() * (line.s[1] - line.s[0])), 1) if strip is not None else 0.0,
        "off_road_strip_m": round(float(np.isfinite(strip.strip_offset).sum() * (line.s[1] - line.s[0])), 1)
        if strip is not None else 0.0,
        "off_road_coarse_m": round(float(strip.coarse.sum() * (line.s[1] - line.s[0])), 1) if strip is not None else 0.0,
        "humps_under_crossings_m": round(float(under.sum() * (line.s[1] - line.s[0])), 1),
        "mended_m": round(float(mended.sum() * (line.s[1] - line.s[0])), 1),
    }
    if fords:
        summary["fords"] = {"dipped": sum(f.get("added_m", 0) > 0 for f in fords),
                            "left_out": sum("left_out" in f for f in fords)}
    summary |= _dem_age(work, line, route["xy"], z_raw, prof.z, fine & ~strip.coarse if strip is not None else fine,
                        dem)
    # Sources that pick their data per place (Tasmania's LiDAR projects over the statewide DEM) say which each stretch
    # took, and where the seams between them are.
    if hasattr(dem, "along"):
        along = dem.along(line.xy)
        work.write_json(STAGE, DEM_SOURCES, along | {"ranking": dem.ranking(),
                                                     "skipped": (dem.decision or {}).get("skipped", {})})
        summary["dem_sources_m"] = along["share_m"]
        summary["dem_seams"] = len(along["seams"])
    work.write_json(STAGE, "stats.json", summary)
    _plot(work, line, prof, summary, getattr(region, "height_datum", "AHD").split(" ")[0])
    return summary


def _oval(job: Job, place, line: cl.Centreline, wrap: circuit_core.Wrap, half: np.ndarray, dem,
          prof: pf.Profile) -> pf.Profile:
    """The profile of an oval whose banking its venue's facts give (`core.banking`): the flat inside it, smoothed,
    and the rise from there to the road's middle. Any other track's as it is."""
    if place is None or not job.circuit or "banking" not in place.facts:
        return prof
    slope = banking.camber(line.s, line.xy, place.facts["banking"]["stretches"])
    flat = banking.level_beside(line.xy, line.heading, slope, half, dem.sample)
    level = pf.smooth_profile(wrap.s, wrap.out(flat), np.zeros(len(wrap.s), dtype=bool))
    z = level.z + wrap.out(np.abs(slope) * half)
    grade = np.gradient(z, wrap.s)
    return pf.Profile(z_raw=prof.z_raw, z=wrap.back(z), grade=wrap.back(grade),
                      vertical_curvature=wrap.back(np.gradient(grade, wrap.s)), filled=prof.filled)


def _fords(work: WorkDir, line: cl.Centreline, prof: pf.Profile, skip: np.ndarray) -> list[dict]:
    """Each ford on the route (gates.json's `fords`, `core.gates`) made the bottom of a shallow dip in the profile
    (`gates.dip`), in place; written to fords.json with the water's level in each, for the mesh stage. None on a
    bridge or in a tunnel. A route stage from before gates were found has none."""
    found = route_stage.gates(work)
    (work.stage(STAGE) / gates_core.FORDS_FILE).unlink(missing_ok=True)
    if not found or not found.get("fords"):
        return []
    records = found["fords"]
    length = found.get("length_m") or float(line.s[-1])
    scale = float(line.s[-1]) / max(float(length), 1e-9)
    mid = gates_core.stations(records, line.s, line.xy, length)
    spans = []
    for r, m in zip(records, mid):
        half = (r["to_m"] - r["from_m"]) * scale / 2
        spans.append((m - half, m + half) if np.isfinite(m) else (np.nan, np.nan))
    ok = [k for k, (a, _) in enumerate(spans) if np.isfinite(a)]
    d = gates_core.dip(line.s, prof.z, [spans[k] for k in ok], skip=skip)
    prof.z = prof.z + d.dz
    prof.grade = prof.grade + d.dgrade
    prof.vertical_curvature = prof.vertical_curvature + d.dvc
    out = []
    for k, r in enumerate(records):
        base = {key: r[key] for key in ("node", "way", "record", "source", "at_m", "from_m", "to_m") if key in r and r[key] is not None}
        out.append(base | (d.records[ok.index(k)] if k in ok else {"left_out": "off_the_centreline"}))
    work.write_json(STAGE, gates_core.FORDS_FILE, {"version": gates_core.FORMAT_VERSION, "fords": out})
    return out


def _dem_age(work: WorkDir, line: cl.Centreline, route_xy: np.ndarray, z_raw: np.ndarray, z: np.ndarray,
             fine: np.ndarray, dem) -> dict:
    """The bridges over or under the route that the DEM doesn't hold (`core.dem_age`): written to dem_age.json, with
    their warnings in the summary (the validate stage repeats them in its report)."""
    found = route_stage.crossings(work)
    stations = [next(iter(crossing_stations(line, route_xy, [c])), None) for c in found]
    surveys = None
    if found and hasattr(dem, "surveys"):  # theLIST's LiDAR index names the surveys over each crossing
        try:
            surveys = dem.surveys(np.array([c["xy"] for c in found], dtype=float), around=line.xy)
        except Exception as e:  # noqa: BLE001 - the survey names only add to the warning's detail
            log.warning("LiDAR index unavailable for the bridges (%s: %s)", type(e).__name__, e)
    report = dem_age.judge(found, stations, line.s, z_raw, z, fine, dem.sample, surveys=surveys,
                           dem_release=getattr(dem, "dem_date", None))
    work.write_json(STAGE, dem_age.FILE, report.as_dict())
    return report.summary()


def _plot(work: WorkDir, line: cl.Centreline, prof: pf.Profile, summary: dict, datum: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:  # plots are optional
        return
    km = line.s / 1000
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 9), sharex=True, height_ratios=[3, 1.4, 1.4])
    ax1.plot(km, prof.z_raw, lw=0.6, color="0.6", label="DEM (raw)")
    ax1.plot(km, prof.z, lw=1.4, color="C0", label="smoothed")
    if prof.filled.any():
        ax1.fill_between(km, prof.z.min(), prof.z.max(), where=prof.filled, color="C1", alpha=0.15,
                         label="bridged / no data")
    ax1.set_ylabel(f"m {datum}")
    ax1.legend(loc="upper left")
    ax1.set_title(
        f"{work.root.name}: {summary['length_m'] / 1000:.2f} km, +{summary['ascent_m']:.0f} m / "
        f"-{summary['descent_m']:.0f} m, max grade {summary['max_grade_50m'] * 100:.1f}% (50 m)"
    )
    ax2.plot(km, prof.grade * 100, lw=0.9, color="C2")
    ax2.axhline(0, color="0.5", lw=0.5)
    ax2.set_ylabel("grade %")
    ax3.plot(km, np.clip(np.abs(line.curvature), 0, 0.05), lw=0.8, color="C3")
    ax3.set_ylabel("|curvature| 1/m")
    ax3.set_xlabel("km")
    fig.tight_layout()
    fig.savefig(work.stage(STAGE) / "profile.png", dpi=110)
    plt.close(fig)
