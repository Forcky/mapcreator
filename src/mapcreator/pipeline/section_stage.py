"""Stage 3: surface, carriageway width and camber at every centreline station; the side roads' stubs; and the
roundabouts the route drives.

The stubs' plan (`core.stubs`, `stubs.json`) and the roundabouts' (`core.roundabouts`, `roundabouts.json`) are worked
out here, before the mesh and scenery stages, because those two run side by side and both need them: the mesh stage
builds the stubs and rings from them, and the scenery stage keeps trees, buildings and power-line supports off them.
The roundabouts are planned first: a side road's stub keeps off a ring the route drives.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np

from mapcreator.config import Settings
from mapcreator.core import ai_line, banking
from mapcreator.core import circuit as circuit_core
from mapcreator.core import centreline as cl
from mapcreator.core import coarse_ground, cobbles, combined
from mapcreator.core import crossing_roads as crossing_roads_core
from mapcreator.core import dem_age
from mapcreator.core import forks as forks_core
from mapcreator.core import house_drives as drives_core
from mapcreator.core import letterboxes as boxes_core
from mapcreator.core import yard_fences as yards_core
from mapcreator.core import junctions as jn
from mapcreator.core import kerbs as kerbs_core
from mapcreator.core import bus_stops as bus_core
from mapcreator.core import lane_marks, motorways
from mapcreator.core import own_legs
from mapcreator.core import parking as parking_core
from mapcreator.core import retaining_walls as retaining_walls_core
from mapcreator.core import passing_places as passing_core
from mapcreator.core import pram_ramps as pram_core
from mapcreator.core import profile as pf
from mapcreator.core import ramps as ramps_core
from mapcreator.core import road_survey as survey_core
from mapcreator.core import roundabouts as rb_core
from mapcreator.core import section as sec
from mapcreator.core import signals
from mapcreator.core import stubs as stubs_core
from mapcreator.core import tram_wires, usual_roads
from mapcreator.core.layout import layouts_for
from mapcreator.job import Job, Junctions, Kerbs
from mapcreator.pipeline import joins, profile_stage, race_track, route_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.providers.base import OSM, OSM_ROAD_BARRIERS, OSM_STREETS
from mapcreator.regions import FINE_DEM_M, job_region

STAGE = "03_section"
# The side roads' stubs (`core.stubs`; the format is in docs/ac-format.md).
STUBS = "stubs.json"
# The roundabouts the route drives: the rest of each ring, its island and its closed exits (`core.roundabouts`).
ROUNDABOUTS = "roundabouts.json"
# The roads crossing the route drawn: under its bridges, and over it on their own (`core.crossing_roads`).
CROSSING_ROADS = "crossing_roads.json"
# The slip ramps: their tapers, gores, nose islands and stubs (`core.ramps`); and the shallow forks' gore stubs, drawn
# the same way (`core.forks`, `fork: true`).
RAMPS = "ramps.json"
# The pram ramps on the kerbed town stretches: on the route's kerb and on the side roads' kerb returns
# (`core.pram_ramps`; the format is in docs/ac-format.md).
PRAM_RAMPS = "pram_ramps.json"
# The parking restrictions along the kerbed stretches: a council's (Road Kerb Use) and OSM's parking bays
# (`core.parking`; the format is in docs/ac-format.md).
KERB_USE = "kerb_use.json"
RETAINING_WALLS = "retaining_walls.json"
# The driveways made up for the houses along the kerbed stretches that have none mapped (`core.house_drives`).
HOUSE_DRIVES = "house_drives.json"
# The fences made up between neighbouring houses and behind them (`core.yard_fences`).
YARD_FENCES = "yard_fences.json"
# The letterboxes of the houses facing the route and the farms along it (`core.letterboxes`).
LETTERBOXES = "letterboxes.json"
# The stretches whose lanes are mapped one by one, for the painted lane arrows (`core.lane_marks`).
LANES = "lanes.json"
# The mapped bus stops, and where each one's shelter or bench may stand (`core.bus_stops`).
BUS_STOPS = "bus_stops.json"
# The poles and overhead wires along the tram tracks (`core.tram_wires`).
TRAM_WIRES = tram_wires.FILE
DECK_HALF_M = 3.0  # of a footbridge or a single track's bridge over the route, and its railings
# A road authority's survey along the route (`core.road_survey`): its barriers for the mesh stage, its lane widths.
ROAD_SURVEY = "road_survey.npz"


def run(job: Job, settings: Settings, work: WorkDir) -> dict:
    region = job_region(job.waypoints)
    combined.clear(work.stage(STAGE))
    c = work.arrays(profile_stage.STAGE, "centreline.npz")
    runs = work.read_json(route_stage.STAGE, "runs.json")

    # A circuit's widths, crown and camber are eased round past the join (`core.circuit`).
    wrap = circuit_core.Wrap(c["s"], job.circuit)
    lengths = sec.run_lengths(c["s"], c["run"], len(runs))
    per_run = sec.run_sections([r["tags"] for r in runs], lengths.tolist())
    raw_width = np.array([r.width_m for r in per_run])[c["run"]] * job.width.factor
    width = wrap.back(sec.eased(wrap.s, wrap.out(raw_width)))
    half = width / 2
    # A road authority's own survey, where the region has one: how wide a lane is. The number of lanes, and a width that's
    # tagged, stay OSM's. The width without it is kept for centreline.geojson, which is OSM's alone.
    survey, survey_credits = _road_survey(settings, region, work, c, half)
    unsurveyed = None
    if survey is not None:
        lane_m = np.array([sec.lane_width(r["tags"], p.width_source, sec.loose(p.surface))
                           for r, p in zip(runs, per_run)])[c["run"]]
        lanes_wide = raw_width * survey_core.lane_factor(survey, lane_m)
        least = np.minimum(raw_width, sec.MIN_LANES_WIDTH_M * job.width.factor)
        lanes_wide = np.maximum(lanes_wide, least)
        surveyed = wrap.back(sec.eased(wrap.s, wrap.out(lanes_wide)))
        _combined_widths(work, region, c, lanes_wide, np.isfinite(survey.lane[0]) & np.isfinite(lane_m), survey_credits)
        if not np.allclose(surveyed, width):
            unsurveyed, width = width, surveyed
            half = width / 2
    style = np.array([r.style for r in per_run], dtype=np.int8)[c["run"]]
    bare = np.array([r.bare for r in per_run], dtype=bool)[c["run"]]
    paving = np.array([cobbles.KINDS.index(r.paving) for r in per_run], dtype=np.int8)[c["run"]]
    own_lines = np.array([usual_roads.KINDS.index(r.lines) for r in per_run], dtype=np.int8)[c["run"]]
    unsealed = sec.is_unsealed(style)
    crown = wrap.back(sec.eased(wrap.s, wrap.out(np.where(unsealed, sec.CROWN_UNSEALED, sec.CROWN))))
    # Kerbs and footpaths on town roads (`core.kerbs`): the road kerb to kerb there. Elsewhere nothing changes.
    # Where the route comes back beside itself, neither leg reaches the other (`core.own_legs`).
    legs = own_legs.half_way(c["s"], c["xy"], c["heading"], c["z"], float(half.max()) + LEGS_BESIDE_M,
                             closed=job.circuit, grounded=_grounded(c))
    beside = any(np.isfinite(d).any() for d in legs.values())
    met = own_legs.met(c["s"], c["xy"], c["heading"], c["z"], _to_kerb(half), closed=job.circuit)
    kerb_plan = _kerbs(job, settings, region, work, c, runs, half, unsealed, legs if beside else None, met,
                       survey)
    traced = survey is not None and any(survey.traced[k].any() for k in "LR")
    barrier_credits = [*survey_credits, *([OSM_ROAD_BARRIERS] if traced else [])]
    if barrier_credits:  # beside the kerbs' (`_plan_kerbs` writes the file afresh)
        have = work.read_json(STAGE, ATTRIBUTIONS) if (work.stage(STAGE) / ATTRIBUTIONS).exists() else []
        work.write_json(STAGE, ATTRIBUTIONS, have + [asdict(a) for a in barrier_credits])
    if unsurveyed is None:  # the width without the councils' road widths, for centreline.geojson
        unsurveyed = kerb_plan.unsurveyed_width
    if beside:
        step = float(np.median(np.diff(c["s"])))
        for side, d in legs.items():
            kerb_plan.half[side] = wrap.back(own_legs.narrowed(wrap.out(kerb_plan.half[side]), wrap.out(d), step))
    half_l, half_r = kerb_plan.half["L"], kerb_plan.half["R"]
    half = (half_l + half_r) / 2  # the halves stay equal: the DEM's camber is read as before, inside each edge
    width = half_l + half_r

    # Superelevation from the DEM just inside each edge (2 m cells, so not right at the edge).
    dem = region.elevation(settings)
    dem.load_corridor(c["xy"], profile_stage.CORRIDOR_M)
    dem = coarse_ground.to_road(dem, c)
    n = cl.normals(c["heading"])
    probe = np.maximum(half - 0.5, 1.0)
    zl = dem.sample(*(c["xy"] + n * probe[:, None]).T)
    zr = dem.sample(*(c["xy"] - n * probe[:, None]).T)
    fine = c["fine"] if "fine" in c else np.full(len(c["s"]), getattr(dem, "resolution_m", 2.0) <= FINE_DEM_M)
    most, unread = sec.MAX_SUPERELEVATION, np.zeros(len(c["s"]), dtype=bool)
    place = race_track.venue(work)
    racing = place is not None
    if racing:
        most = sec.RACE_SUPERELEVATION
    # A race track's banking is read as the ground shows it, but only off a DEM that can see the road: in 5 m cells the
    # bank beside it is under both edges, and a fifth of Mount Panorama's lap leant 5 points or more the wrong amount.
    cell_m = getattr(dem, "resolution_m", 2.0)
    as_it_is = racing and cell_m <= sec.RACE_READ_AS_IS_M
    read_across = racing and cell_m <= sec.RACE_READ_ACROSS_M
    # A speedway's banking is steeper than any other track's, and 1 m heights show it as it is. It comes and goes as
    # quickly as it was built to: Daytona's 28 degrees in 200 m.
    steep = read_across and "steep_banks" in place.facts
    if steep:
        most = max(most, float(np.tan(np.radians(place.facts["steep_banks"]["most_deg"]))))

    xy = c["xy"]  # once: every look in the file unpacks the array again

    def sample_across(rows, offsets):
        p = xy[rows, None] + n[rows, None] * offsets[..., None]
        return np.asarray(dem.sample(p[..., 0].ravel(), p[..., 1].ravel()), float).reshape(offsets.shape)

    if read_across:
        across = probe[:, None] * np.linspace(-1.0, 1.0, sec.RACE_ACROSS)
        heights = sample_across(np.arange(len(c["s"])), across)
        fall = sec.middle_fall(across, heights)
        zl, zr = fall * probe, -fall * probe
        crown = wrap.back(sec.eased(wrap.s, wrap.out(sec.middle_crown(across, heights, fall))))
    elif not as_it_is:
        # Where the mapped line is on the bank beside a bend, the banking is the road's beside it, if that's found.
        across = probe[:, None] * np.linspace(-1.0, 1.0, sec.ROAD_READ_ACROSS)
        heights = sample_across(np.arange(len(c["s"])), across)
        bank = wrap.back(sec.not_the_road(wrap.s, wrap.out(across), wrap.out(heights),
                                          wrap.out(c["curvature"]))) & fine
        bend = wrap.back(sec.eased(wrap.s, wrap.out(c["curvature"])))
        found_z = sec.road_beside(c["s"], bank, probe, bend, sample_across) * probe
        unread = bank & np.isnan(found_z)
        zl, zr = np.where(bank, found_z, zl), np.where(bank, -found_z, zr)
        # Nor is a coarse stretch read: smoothing would carry its hillside back into the fine one beside it.
        zl, zr = np.where(fine, zl, np.nan), np.where(fine, zr, np.nan)
    e = wrap.back(pf.cross_slope(wrap.s, wrap.out(zl), wrap.out(zr), wrap.out(probe), clamp=most))
    # A coarse DEM (or a coarse stretch of a fine one) can't see a road's camber: crown only there, eased.
    if not fine.all():
        e = e * wrap.back(sec.eased(wrap.s, wrap.out(fine.astype(float))))
    # On the route's own bridges and tunnels, and the humps the profile stage bridged under a crossing road, the DEM
    # beside the road is the ground under the deck, the hill over the tunnel or the embankment: crown only there.
    off_ground = sec.longer_than(c["s"], unread, sec.ROAD_READ_GAP_M)
    for key in ("bridge", "tunnel", "under", "mended"):
        if key in c:  # a profile stage from before these were saved: as it was built then
            off_ground |= c[key]
    if racing and "straight_over" in place.facts:  # it leans there as it does either side: Dover's bends lean 24 degrees
        over = race_track.raised_since(place, xy, ("straight_over",))
        off_ground &= ~over
        e = sec.leaning_on(c["s"], e, over, job.circuit)
    e = e * wrap.back(sec.off_ground_factor(wrap.s, wrap.out(off_ground)))
    if unread.any():
        e = wrap.back(sec.no_outward_guess(wrap.s, wrap.out(e), wrap.out(unread), wrap.out(bend)))
    if cell_m > sec.COARSE_CELL_M:
        e = wrap.back(sec.coarse_camber(wrap.s, wrap.out(e), wrap.out(c["curvature"]), wrap.out(width),
                                        racing and not race_track.on_public_roads(place)))
    # Less camber on a narrow road, and always a little crown (core/section.py).
    limit = sec.camber_limit(width, most)
    e = np.clip(e, -limit, limit)
    if race_track.planned(place):
        e = wrap.back(sec.planned_camber(wrap.s, wrap.out(e), wrap.out(c["curvature"])))
    speed = None  # where the tilt is kept steady
    if (read_across or not as_it_is) and not steep:
        speed = ai_line.speed_profile(wrap.s, wrap.out(c["curvature"]), wrap.out(c["grade"]),
                                      wrap.out(profile_stage._fit_speeds(c["run"], runs)))
        e = np.clip(wrap.back(sec.steady_camber(wrap.s, wrap.out(e), speed)), -limit, limit)
    # An oval leans as its venue's facts say (`core.banking`).
    if racing and job.circuit and "banking" in place.facts:
        e = banking.camber(c["s"], c["xy"], place.facts["banking"]["stretches"])
        most = max(most, float(np.abs(e).max()))
        limit = np.full(len(e), most)
    # A motorway's camber as it's built, not as the DEM's noise has it.
    motorway = np.array([r["tags"].get("highway") == "motorway" for r in runs], dtype=bool)[c["run"]]
    e = wrap.back(sec.motorway_camber(wrap.s, wrap.out(e), wrap.out(c["curvature"]), wrap.out(motorway)))
    kept = crown if read_across else sec.crown_kept(width)  # a crown that was read is the road's at any camber
    folding = crown if speed is None else wrap.back(sec.steady_crown(wrap.s, wrap.out(e), wrap.out(crown), speed))
    slope_l, slope_r = sec.half_slopes(e, folding, keep=kept, most=most)
    aside_l, aside_r = _passing_places(region, settings, work, job, c, runs, half_l, half_r,
                                       (kerb_plan.kerb["L"] > 0) | (kerb_plan.kerb["R"] > 0), dem.sample, fine)
    half_l, half_r = half_l + aside_l, half_r + aside_r
    # A motorway as its country builds one: its hard shoulder, and where the mapped line runs in it (`core.motorways`).
    motorway_plan = motorways.plan(c["run"], runs, raw_width / 2, getattr(getattr(region, "rules", None), "motorway", None),
                                   lambda a: wrap.back(sec.eased(wrap.s, wrap.out(a))), unsealed) if place is None else None
    if motorway_plan is not None:
        half_l, half_r = half_l + motorway_plan.more_left, half_r + motorway_plan.more_right
        aside_l = aside_l + motorway_plan.shoulder
    joined = joins.load(work)
    if joined is not None:
        half_l, half_r, slope_l, slope_r = joined.across(c["s"], half_l, half_r, slope_l, slope_r)
        kerb_plan = joined.kerbed(c["s"], kerb_plan)

    (work.stage(STAGE) / LANES).unlink(missing_ok=True)
    marked = (lane_marks.plan(c["s"], c["run"], runs, half_l, half_r, unsealed,
                              [jn._station(c["xy"], c["s"], np.asarray(j["xy"], float), float(j["at_m"]))
                               for j in route_stage.junctions(work, job)],
                              motorway=motorway_plan)
              if job.junctions == Junctions.CLOSED else {"stretches": [], "skipped": []})
    if marked["stretches"] or marked["skipped"]:
        work.write_json(STAGE, LANES, marked)

    np.savez_compressed(work.stage(STAGE) / "section.npz", s=c["s"], half_left=half_l, half_right=half_r,
                        slope_left=slope_l, slope_right=slope_r, superelevation=e, crown=crown, style=style,
                        unsealed=unsealed, camber_limit=limit,
                        **({"leg_left": legs["L"], "leg_right": legs["R"]} if beside else {}),
                        **({"unsurveyed_width": unsurveyed} if unsurveyed is not None else {}),
                        **({"lane_marked": lane_marks.rows(marked, c["s"])} if marked["stretches"] else {}),
                        # Where a motorway's own edge lines are painted too (`core.lane_marks`).
                        **({"own_edges": motorway_plan.on & lane_marks.rows(marked, c["s"], edged=True)}
                           if motorway_plan is not None else {}),
                        **({"bare": bare} if bare.any() else {}),
                        **({"paving": paving} if paving.any() else {}),  # `cobbles.KINDS`
                        **({"aside_left": aside_l, "aside_right": aside_r} if (aside_l + aside_r).any() else {}),
                        # The country's own lines, by `usual_roads.KINDS`: the mesh stage paints them.
                        **({"own_lines": own_lines} if own_lines.any() else {}),
                        **(kerbs_core.arrays(kerb_plan) if kerb_plan.any() else {}))
    found = route_stage.junctions(work, job)
    if joined is not None:
        found = joined.shortened(found)
    rings = route_stage.roundabouts(work, job)
    section = {"half_left": half_l, "half_right": half_r, "slope_left": slope_l, "slope_right": slope_r,
               "style": style}
    kerbed = kerbs_core.Kerbs.from_section(kerbs_core.arrays(kerb_plan)) if kerb_plan.any() else None
    if kerbed is not None and found:
        # A side road leaving a kerbed stretch: its stub's flares follow the kerb return (Q8).
        found = [_with_return(j, c, runs, kerbed) for j in found]
    layouts = tuple(lay.reverse for lay in layouts_for(job.layouts.value))
    ring_summary, avoid = None, None
    if rings:
        ring_plan = rb_core.plan(rings, c, section, dem.sample, width_factor=job.width.factor, layouts=layouts)
        # A town roundabout's kerb and footpath round its outer edge, joined to the route's kerb (`kerb_fill`): the
        # route's kerb carried on to its mouths, and along the arc on the road's outer side.
        filled = rb_core.kerb_fill(ring_plan["roundabouts"], kerbed, c["s"])
        # Along the arc of a ring that isn't drawn, the route's kerbs are carried straight on.
        arcs = _ring_arcs(work, job, c)
        filled = rb_core.kerb_through([arcs[sk["roundabout"]] for sk in ring_plan["skipped"]
                                       if sk["roundabout"] in arcs], filled, c["s"])
        if filled is not kerbed:
            kerbed = filled
            _save_kerbs(work, kerbed)
            kerb_plan.summary["roundabouts_kerbed"] = sum(rb_core.kerbed(r) for r in ring_plan["roundabouts"])
        work.write_json(STAGE, ROUNDABOUTS, {"version": ring_plan.pop("version"), "crs": f"EPSG:{region.epsg}",
                                             **ring_plan})
        avoid = rb_core.avoid(ring_plan["roundabouts"])
        ring_summary = {"drawn": len(ring_plan["roundabouts"]),
                        "exits": len(rb_core.exit_stubs(ring_plan["roundabouts"])),
                        "skipped": {s["reason"]: sum(k["reason"] == s["reason"] for k in ring_plan["skipped"])
                                    for s in ring_plan["skipped"]}}
    else:
        (work.stage(STAGE) / ROUNDABOUTS).unlink(missing_ok=True)
    stub_summary = None
    if found:
        if avoid is None:
            plan = stubs_core.plan(found, c, section, dem.sample, width_factor=job.width.factor, layouts=layouts)
        else:
            plan = stubs_core.plan(found, c, section, dem.sample, width_factor=job.width.factor, layouts=layouts,
                                   avoid=avoid)
        if kerbed is not None:  # its kerb runs round its returns and up its edges (`core.kerbs`)
            for st in plan["stubs"]:
                a, b = st["mouth"]["rows"]
                side = "L" if st["side"] == "left" else "R"
                if min(kerbed.k[side][a], kerbed.k[side][b]) >= 0.99:
                    st["kerb"] = True
        work.write_json(STAGE, STUBS, {"version": plan.pop("version"), "crs": f"EPSG:{region.epsg}", **plan})
        stub_summary = {"stubs": len(plan["stubs"]), "skipped": {}}
        for sk in plan["skipped"]:
            stub_summary["skipped"][sk["reason"]] = stub_summary["skipped"].get(sk["reason"], 0) + 1
        in_clusters = sum(st.get("cluster") is not None for st in plan["stubs"])
        if in_clusters:  # drawn with others as one patch (`stubs._merge`)
            stub_summary["in_clusters"] = in_clusters
    else:
        (work.stage(STAGE) / STUBS).unlink(missing_ok=True)  # no junctions, or built without them
    # Slip ramps (`core.ramps`), planned after the stubs and rings: each keeps off them, so none of those changes.
    ramp_summary, ramp_plan, fork_summary = None, None, None
    ramp_list = route_stage.ramps(work, job)
    if ramp_list:
        ramp_plan = ramps_core.plan(ramp_list, c, section, dem.sample, width_factor=job.width.factor, layouts=layouts,
                                    junctions=found, stubs_plan=plan["stubs"] if found else [],
                                    rings=ring_plan["roundabouts"] if rings else [])
        ramp_summary = {"ramps": len(ramp_plan["ramps"]), "skipped": {}}
        for sk in ramp_plan["skipped"]:
            ramp_summary["skipped"][sk["reason"]] = ramp_summary["skipped"].get(sk["reason"], 0) + 1
    # Shallow forks (`core.forks`): a gore stub, drawn as a slip ramp is, for each side road under 15 degrees and each
    # whose stub was too skewed to flare; keeping off everything above, so none of it changes.
    fork_plan = forks_core.plan(found, plan if found else None, c, section, dem.sample, width_factor=job.width.factor,
                                layouts=layouts, rings=ring_plan["roundabouts"] if rings else [],
                                ramps_planned=ramp_plan["ramps"] if ramp_plan is not None else [])
    doc = forks_core.merged(ramp_plan, fork_plan)
    if doc is not None:
        work.write_json(STAGE, RAMPS, {"version": doc.pop("version"), "crs": f"EPSG:{region.epsg}", **doc})
        if fork_plan is not None:
            fork_summary = forks_core.summary(doc)
    else:
        (work.stage(STAGE) / RAMPS).unlink(missing_ok=True)
    # The roads crossing the route, planned last (19 Nov 2026): the bridges' piers and abutments keep off everything
    # above, so a slip ramp or a gore under a deck is drawn, and the deck stands clear of it.
    cross_summary = _crossing_roads(work, job, region, c, section, dem,
                                    ramps_planned=doc["ramps"] if doc is not None else [])
    zones, parking_summary = _kerb_use(work, job, settings, region, c, runs, half_l, half_r, kerbed, found)
    wall_summary = _retaining_walls(work, settings, region, c, half_l, half_r)
    bus_summary = _bus_stops(work, job, settings, region, c)
    built_on = (plan["stubs"] if found else [], doc["ramps"] if doc is not None else [],
                ring_plan["roundabouts"] if rings else [])
    # The driveways made up for the houses (`core.house_drives`), and the pram ramps (`core.pram_ramps`), planned once
    # everything that takes the kerb's edge is: the mesh stage cuts both into the kerbs, and the scenery stage keeps trees
    # off them.
    drive_summary = _house_drives(work, job, settings, region, c, half_l, half_r, kerbed, found, *built_on, zones)
    pram_summary = _pram_ramps(work, job, region, c, half_l, half_r, kerbed, found, *built_on,
                               parking_core.driveways(zones) + house_drives(work))
    yard_summary = _yard_fences(work, settings, region, c, half_l, half_r)
    box_summary = _letterboxes(work, job, settings, region, c, half_l, half_r, kerbed, *built_on[1:])
    wire_summary = _tram_wires(work, job, settings, region, c, half_l, half_r, kerbed, found, *built_on[1:])
    sources: dict[str, float] = {}
    inherited: dict[str, float] = {}
    for r, run, m in zip(per_run, runs, lengths):
        sources[r.width_source] = round(sources.get(r.width_source, 0.0) + float(m), 1)
        if not r.tagged:
            value = str(run["tags"].get("surface") or "none")
            inherited[value] = round(inherited.get(value, 0.0) + float(m), 1)
    ds = np.diff(c["s"])
    return {
        "width_min": round(float(width.min()), 2), "width_max": round(float(width.max()), 2),
        "width_source_m": sources, "max_superelevation": round(float(np.abs(e).max()), 3),
        "banked_share": round(float(np.mean(np.abs(e) > crown)), 3),
        "camber_limit": [round(float(limit.min()), 3), round(float(limit.max()), 3)],
        "at_camber_limit_share": round(float(np.mean(np.abs(e) >= limit - 1e-4)), 3),
        "camber_not_read_m": round(float(unread.sum() * np.median(ds)), 1),
        # Where the two halves form one tilted plane, with no crown left.
        "plane_share": round(float(np.mean(slope_l + slope_r < 1e-6)), 3),
        "surface_m": {sec.SEALED: round(float(ds[~unsealed[:-1]].sum()), 1),
                      sec.UNSEALED: round(float(ds[unsealed[:-1]].sum()), 1)}
        | ({sec.DIRT: round(float(ds[sec.is_dirt(style[:-1])].sum()), 1)} if sec.is_dirt(style).any() else {}),
        # Runs whose own `surface` gave no class (no tag, or a value outside both lists), by that value.
        "surface_inherited_m": inherited,
        "surface_changes": int(np.count_nonzero(np.diff(unsealed.astype(np.int8)))),
        "styles_m": {name: round(float(ds[style[:-1] == k].sum()), 1) for k, name in enumerate(sec.STYLES)
                     if (style[:-1] == k).any()},
    } | ({"junction_stubs": stub_summary} if stub_summary is not None else {})       | ({"roundabouts": ring_summary} if ring_summary is not None else {}) | (
        {"crossing_roads": cross_summary} if cross_summary is not None else {}) | (
        {"ramps": ramp_summary} if ramp_summary is not None else {}) | (
        {"forks": fork_summary} if fork_summary is not None else {}) | {"kerbs": kerb_plan.summary} | (
        {"house_drives": drive_summary} if drive_summary is not None else {}) | (
        {"yard_fences": yard_summary} if yard_summary is not None else {}) | (
        {"letterboxes": box_summary} if box_summary is not None else {}) | (
        {"pram_ramps": pram_summary} if pram_summary is not None else {}) | (
        {"parking": parking_summary} if parking_summary is not None else {}) | (
        {"bus_stops": bus_summary} if bus_summary is not None else {}) | (
        {"tram_wires": wire_summary} if wire_summary is not None else {}) | (
        {"retaining_walls": wall_summary} if wall_summary is not None else {})


def _road_survey(settings: Settings, region, work: WorkDir, c, half) -> tuple[survey_core.Along | None, list]:
    """The region's road authorities' surveys along the route (`core.road_survey`), and the credits of those used; saved
    as road_survey.npz for the mesh stage. Where none of them says anything of its barriers, OSM's are in it
    (`Along.traced`), so a track's barriers are never some an authority's and some OSM's. None on a race track, where there's
    neither, and where they can't be read: barriers then come from the ground's slope and widths from OSM, as without."""
    import logging

    from mapcreator.core import speed_zones

    log = logging.getLogger(__name__)
    path = work.stage(STAGE) / ROAD_SURVEY
    path.unlink(missing_ok=True)
    if race_track.venue(work) is not None:
        return None, []

    def read(source, but: str):
        if source is None:
            return None
        try:
            return source(speed_zones.boxes(c["xy"], pad=SURVEY_PAD_M), settings)
        except Exception as e:  # noqa: BLE001 - the road is built as without it
            log.warning("%s (%s: %s)", but, type(e).__name__, e)
            return None

    def along(got):
        return survey_core.project(c["s"], c["xy"], c["heading"], half, half, got) if got else None

    try:
        survey = read(getattr(region, "road_survey", None),
                      "road survey unavailable; barriers and lane widths as on a road without one")
        found = along(survey)
        if found is None or not found.knows_barriers():
            mapped = read(getattr(region, "road_barriers", None), "OSM's safety barriers unavailable")
            if mapped:
                found = along(survey.merged(mapped) if survey else mapped)
    except Exception as e:  # noqa: BLE001 - the road is built as without a survey
        log.warning("road survey couldn't be matched to the route (%s: %s)", type(e).__name__, e)
        return None, []
    if found is None or not (found.sources or any(found.traced[k].any() for k in "LR")):
        return None, []
    np.savez_compressed(path, **found.arrays())
    return found, [region.road_survey_attributions[k] for k in sorted(found.sources)]


def road_survey(work: WorkDir) -> survey_core.Along | None:
    """The road authorities' surveys along the route, as the section stage found them, or None."""
    path = work.root / STAGE / ROAD_SURVEY
    if not path.exists():
        return None
    with np.load(path) as f:
        return survey_core.Along.from_arrays({k: f[k] for k in f.files})


def _passing_places(region, settings: Settings, work: WorkDir, job: Job, c, runs: list[dict], half_l, half_r, kerbed,
                    sample, fine) -> tuple[np.ndarray, np.ndarray]:
    """How much wider the road is on each side at the passing places mapped along it (`core.passing_places`)."""
    import shapely

    source, places = getattr(region, "passing_places", None), []
    (work.stage(STAGE) / PASSING).unlink(missing_ok=True)
    if source is not None:
        x0, y0, x1, y1 = shapely.LineString(c["xy"]).bounds
        out = passing_core.NEAR_M
        places = source((x0 - out, y0 - out, x1 + out, y1 + out), settings)
    blocked = np.array(kerbed, bool)
    for key in ("bridge", "tunnel"):
        if key in c:
            blocked |= c[key]
    aside_l, aside_r, records = passing_core.plan(
        places, c["s"], c["xy"], c["heading"], half_l, half_r,
        backwards=np.array([bool(r.get("reversed")) for r in runs])[c["run"]], blocked=blocked,
        junctions_m=[jn._station(c["xy"], c["s"], np.asarray(j["xy"], float), float(j["at_m"]))
                     for j in route_stage.junctions(work, job)] if places else (),
        sample=sample, fine=fine)
    if records:
        work.write_json(STAGE, PASSING, {"version": 1, "places": records})
    return aside_l, aside_r


def verge_road(c, section, kerbs: kerbs_core.Kerbs | None = None,
               clear: dict[str, np.ndarray] | None = None) -> signals._Road:
    """The road as whatever stands beside it needs it (`signals._Road`, `clear` its own), from the centreline and
    section.npz, with the section's own kerbs or `kerbs`."""
    return signals._Road(c["s"], c["xy"], c["z"], c["heading"], section["half_left"], section["half_right"],
                         section["slope_left"], section["slope_right"],
                         kerbs if kerbs is not None else kerbs_core.Kerbs.from_section(section), clear)


def _bus_stops(work: WorkDir, job: Job, settings: Settings, region, c) -> dict | None:
    """Plan the mapped bus stops on the road as built (`core.bus_stops.plan`) and write bus_stops.json; None with none.
    The buildings come from the region's footprints, read only where a stop has a shelter or bench. Without them it
    has none: a shelter could stand in a wall."""
    import logging

    path = work.stage(STAGE) / BUS_STOPS
    path.unlink(missing_ok=True)
    found = route_stage.bus_stops(work, job)
    if not found["stops"]:
        return None
    footprints, source = [], getattr(region, "buildings", None)
    if any(r["shelter"] or r["bench"] for r in found["stops"]):
        from mapcreator.core import reach

        try:  # the scenery stage's own box, so its read of the same footprints is a cache hit
            if source is not None:
                footprints = source(reach.scenery_box(c["xy"]), settings)
        except Exception as e:  # noqa: BLE001 - any source failure costs the shelters, not the track
            logging.getLogger(__name__).warning("no bus shelters: building footprints unavailable (%s: %s)",
                                                type(e).__name__, e)
            found = {**found, "stops": [{**r, "shelter": False, "bench": False} for r in found["stops"]]}
    with np.load(work.stage(STAGE) / "section.npz") as section:
        road = verge_road(c, section)
    planned = bus_core.plan(found, road, footprints, station_of=lambda r: jn._station(
        c["xy"], c["s"], np.asarray(r["xy"], float), float(r["at_m"])))
    work.write_json(STAGE, BUS_STOPS, {**planned, "crs": f"EPSG:{region.epsg}"})
    return {"stops": len(planned["stops"]), "with_shelter": sum(r["shelter"] for r in planned["stops"]),
            "no_room_for_shelter": sum(bool("spots" in r and not r["spots"]) for r in planned["stops"])}


def _tram_wires(work: WorkDir, job: Job, settings: Settings, region, c, half_l, half_r, kerbed, found: list, ramp_plan: list,
                rings: list) -> dict | None:
    """Plan the poles and wires along the tram tracks by the route (`core.tram_wires`) and write tram_wires.json, or remove a
    stale one; None without any. The streets and buildings beside the route keep the poles off them; where they can't be read
    there are none."""
    import logging

    import shapely

    from mapcreator.core import reach
    from mapcreator.core import streets as streets_core

    path = work.stage(STAGE) / TRAM_WIRES
    path.unlink(missing_ok=True)
    lines = route_stage.rail_lines(work)
    if lines is None or not tram_wires.wired(lines) or race_track.venue(work) is not None:
        return None
    xy, s = np.asarray(c["xy"], float), np.asarray(c["s"], float)
    try:  # the scenery stage's own boxes, so one read serves both
        source = getattr(region, "buildings", None)
        footprints = source(reach.scenery_box(xy), settings) if source is not None else []
        source = getattr(region, "streets", None)
        beside = source(shapely.LineString(xy).buffer(streets_core.REACH_M).bounds, settings) if source is not None else []
    except Exception as e:  # noqa: BLE001 - any source failure costs the wires, not the track
        logging.getLogger(__name__).warning("no tram wires: what's beside the road is unavailable (%s: %s)", type(e).__name__, e)
        return None
    kerbs = pram_core.built_kerbs(kerbed, s, ramp_plan, rings) if kerbed is not None else None
    mouths = jn.masks(jn.mouths(found, s, xy, c["heading"], half_l, half_r), s)
    with np.load(work.stage(STAGE) / "section.npz") as section:
        kept = [bus_core.zone(bus_stops(work, job), verge_road(c, section)),
                pram_core.zone(pram_ramps(work, job), s, xy, c["heading"], half_l, half_r, stubs(work, job))]
    kept = [z for z in kept if z is not None] + [d.shape.buffer(tram_wires.WALL_CLEAR_M) for d in house_drives(work)]
    half = np.maximum(half_l, half_r) + 2.0
    shut = []
    for key in ("bridge", "tunnel"):
        if key in c and np.asarray(c[key], bool).any():
            on = np.asarray(c[key], bool)
            shut += streets_core.bands(xy, c["heading"], -half, half, on)
    shut += decks_over(work)
    supports, wires = tram_wires.plan(lines, s, xy, c["heading"], half_l, half_r, kerbs, beside or [], footprints or [],
                                      {k: ~mouths[k] for k in "LR"}, shapely.union_all(shut) if shut else None,
                                      shapely.union_all(kept) if kept else None)
    if not supports:
        return None
    work.write_json(STAGE, TRAM_WIRES, {**tram_wires.record(supports, wires), "crs": f"EPSG:{region.epsg}"})
    return tram_wires.summary(supports, wires)


def tram_poles(work: WorkDir) -> dict | None:
    """tram_wires.json as planned; None without any."""
    return work.read_json(STAGE, TRAM_WIRES) if (work.root / STAGE / TRAM_WIRES).exists() else None


def bus_stops(work: WorkDir, job: Job) -> dict | None:
    """The bus stops as planned (`core.bus_stops.plan`), or None for a build without any."""
    path = work.root / STAGE / BUS_STOPS
    return work.read_json(STAGE, BUS_STOPS) if job.junctions == Junctions.CLOSED and path.exists() else None


def _save_kerbs(work: WorkDir, kerbed: kerbs_core.Kerbs) -> None:
    """section.npz again, with its kerb arrays (`kerbs.KEYS`) from `kerbed`: the kerb plan's with the gaps round the
    kerbed roundabouts filled (`roundabouts.kerb_fill`). The road's widths don't change."""
    path = work.stage(STAGE) / "section.npz"
    with np.load(path) as f:
        arrays = {k: f[k] for k in f.files}
    for side, name in (("L", "left"), ("R", "right")):
        arrays[f"kerb_{name}"] = kerbed.k[side]
        arrays[f"path_{name}"] = kerbed.path[side]
        arrays[f"paved_{name}"] = kerbed.paved[side]
        arrays[f"concrete_{name}"] = kerbed.concrete[side]
    np.savez_compressed(path, **arrays)


def _kerb_use(work: WorkDir, job: Job, settings: Settings, region, c, runs: list[dict], half_l, half_r, kerbed,
              found: list) -> tuple[list[dict], dict | None]:
    """The parking restrictions along the kerbed stretches (`core.parking`): a council's, from its kerb restrictions
    (`providers.councils.kerb_use`, read from the kerb lines' mirror), projected onto the kerb as built, and OSM's
    parking bays where it gives an orientation. Writes kerb_use.json and credits the council's data; removes a stale
    one where nothing is kerbed. Without the council's data (no mirror, or one without it) only OSM's, with one quiet
    line in the log."""
    import logging
    from dataclasses import asdict

    log = logging.getLogger(__name__)
    path = work.stage(STAGE) / KERB_USE
    if kerbed is None:
        path.unlink(missing_ok=True)
        return [], None
    s = np.asarray(c["s"], float)
    on = (kerbed.k["L"] > 0.5) | (kerbed.k["R"] > 0.5)
    source = getattr(region, "kerb_use", None)
    got, state = None, "none"
    if source is not None:
        try:
            got = source(kerbs_core.stretch_boxes(c["xy"], on), settings)
            state = "ok" if got is not None else "none"
        except Exception as e:  # noqa: BLE001 - the restrictions are paint and signs, not the road
            log.warning("kerb restrictions unavailable (%s: %s); no parking bays or signs from them",
                        type(e).__name__, e)
            state = "unavailable"
        if got is None and state == "none":
            log.info("parking: no kerb restrictions (no kerb lines mirror, or it holds none); none drawn")
    council = []
    if got is not None and len(got):
        council = parking_core.project(s, c["xy"], c["heading"], half_l, half_r, kerbed.k, got.restrictions)
    # OSM's bays keep clear of the side roads' mouths, as the road rules keep the kerb clear (ARR r 170).
    keep = {"L": np.zeros(len(s), bool), "R": np.zeros(len(s), bool)}
    if found:
        signalled = {int(st["node"]) for st in route_stage.signals(work, job)}
        for near, lit in ((parking_core.OSM_JUNCTION_CLEAR_M, False), (parking_core.OSM_SIGNALS_CLEAR_M, True)):
            js = [j for j in found if (int(j.get("node", -1)) in signalled) == lit]
            if js:
                m = jn.masks(jn.mouths(js, s, c["xy"], c["heading"], half_l, half_r, margin_m=near), s)
                keep = {k: keep[k] | m[k] for k in "LR"}
    osm = parking_core.osm_zones(s, c["run"], [r["tags"] for r in runs], [bool(r.get("reversed")) for r in runs],
                                 kerbed.k, council, keep)
    zones = sorted(council + osm, key=lambda z: (z["side"], z["from_m"]))
    summary = {"council": state, "council_zones": len(council), "osm_zones": len(osm), **parking_core.summary(zones)}
    work.write_json(STAGE, KERB_USE, {"version": parking_core.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}",
                                      "summary": summary, "zones": zones})
    if council:
        _combined_parking(work, job, region, c, half_l, half_r, kerbed, council, osm, got.attributions())
    if council:  # the council's data used: its credit beside the kerb lines' (`_plan_kerbs`)
        credits_path = work.stage(STAGE) / ATTRIBUTIONS
        credits = work.read_json(STAGE, ATTRIBUTIONS) if credits_path.exists() else []
        for a in got.attributions():
            if asdict(a) not in credits:
                credits.append(asdict(a))
        work.write_json(STAGE, ATTRIBUTIONS, credits)
    return zones, summary


def _combined_widths(work: WorkDir, region, c, width, surveyed, credits) -> None:
    """The road's width along the route, for the track's combined data (`core.combined`): OSM's lanes and tagged widths,
    with a road authority's lane width where it gave one (`surveyed`)."""
    s = np.asarray(c["s"], float)
    items = []
    for a, b in combined.runs(np.round(width, 2), surveyed):
        from_m, to_m = float(s[a]), float(s[min(b + 1, len(s) - 1)])  # up to the next stretch's first station
        items.append(combined.Item(combined.along(c["xy"], s, from_m, to_m),
                                   [OSM, *credits] if surveyed[a] else [OSM],
                                   {"from_m": round(from_m, 1), "to_m": round(to_m, 1),
                                    "width_m": round(float(width[a]), 2)}))
    combined.write(work.stage(STAGE), "road_widths", items, region.to_lonlat())


def _retaining_walls(work: WorkDir, settings: Settings, region, c, half_l, half_r) -> dict | None:
    """The retaining walls along the road (`core.retaining_walls.plan`), from a council's record of them
    (`Region.retaining_walls`): writes retaining_walls.json and credits it, or removes a stale one where there are none.
    None for a region without them; a source that can't be read costs only the walls."""
    import logging
    from dataclasses import asdict

    path = work.stage(STAGE) / RETAINING_WALLS
    path.unlink(missing_ok=True)
    source = getattr(region, "retaining_walls", None)
    if source is None:
        return None
    try:
        got = source(retaining_walls_core.stretch_boxes(c["xy"]), settings)
    except Exception as e:  # noqa: BLE001 - the ground stays a bank, as without them
        logging.getLogger(__name__).warning("retaining walls unavailable (%s: %s); banks instead", type(e).__name__, e)
        return {"source": "unavailable"}
    if got is None:
        return {"source": "not_configured"}
    walls, credits = got
    planned = retaining_walls_core.plan(c["s"], c["xy"], c["heading"], half_l, half_r, walls)
    if planned:
        work.write_json(STAGE, RETAINING_WALLS, {"version": retaining_walls_core.FORMAT_VERSION,
                                                 "crs": f"EPSG:{region.epsg}", "walls": planned})
        have = work.read_json(STAGE, ATTRIBUTIONS) if (work.stage(STAGE) / ATTRIBUTIONS).exists() else []
        work.write_json(STAGE, ATTRIBUTIONS, have + [asdict(a) for a in credits if asdict(a) not in have])
    return {"source": "ok", "near": len(walls), "stretches": len(planned),
            "m": round(sum(p["to_m"] - p["from_m"] for p in planned), 1)}


def retaining_walls(work: WorkDir) -> list[dict]:
    """The walled stretches the section stage planned (`core.retaining_walls`), as retaining_walls.json lists them."""
    path = work.root / STAGE / RETAINING_WALLS
    return work.read_json(STAGE, RETAINING_WALLS)["walls"] if path.exists() else []


def _combined_paving(p: kerbs_core.Plan, c, council: list) -> list[combined.Item]:
    """Each side's footpaths as a council's areas and OSM's `sidewalk` tags have them (`Plan.path_by`), for the track's
    combined data (`core.combined`): along the kerb, a new item wherever the source, the surface or the half metre of
    the width changes. Where neither says, the rules decide, and there's nothing to list."""
    s = np.asarray(c["s"], float)
    items = []
    for side, by in p.path_by.items():
        wide = p.paved[side]
        offset = np.asarray(p.half[side], float) * (1 if side == "L" else -1)
        for a, b in combined.runs(by, p.concrete[side], np.round(wide * 2)):
            if not by[a] or b <= a:
                continue
            m = float(wide[a:b + 1].mean())
            credits = council * bool(by[a] & kerbs_core.PATH_COUNCIL) + [OSM] * bool(by[a] & kerbs_core.PATH_TAGS)
            items.append(combined.Item(
                combined.along(c["xy"], s, s[a], s[b], c["heading"], offset), credits,
                {"side": {"L": "left", "R": "right"}[side], "from_m": round(float(s[a]), 1),
                 "to_m": round(float(s[b]), 1), "footpath": "yes" if m > 0 else "no",
                 "width_m": round(m, 1) if m > 0 else None,
                 "surface": ("concrete" if p.concrete[side][a] else "asphalt") if m > 0 else None}))
    return items


def _combined_parking(work: WorkDir, job: Job, region, c, half_l, half_r, kerbed, council: list[dict],
                      osm: list[dict], credits) -> None:
    """A council's kerb restrictions and driveways with OSM's parking bays and driveways, for the track's combined data
    (`core.combined`): each along the kerb it's on."""
    s = np.asarray(c["s"], float)
    items = []

    def add(side: str, from_m: float, to_m: float, by, properties: dict) -> None:
        offset = np.asarray(half_l if side == "L" else half_r, float) * (1 if side == "L" else -1)
        items.append(combined.Item(combined.along(c["xy"], s, from_m, to_m, c["heading"], offset), by,
                                   {"side": {"L": "left", "R": "right"}[side], "from_m": round(float(from_m), 1),
                                    "to_m": round(float(to_m), 1), **properties}))

    for zones, by in ((council, list(credits)), (osm, [OSM])):
        for z in zones:
            add(z["side"], z["from_m"], z["to_m"], by,
                {k: v for k, v in z.items() if k not in ("side", "from_m", "to_m") and isinstance(v, (str, int, float))})
    if any(z["type"] == parking_core.DRIVEWAY for z in council):  # both sources' are drawn (`pram_ramps`)
        ways = route_stage.driveways(work, job)
        for m in jn.mouths(ways, s, c["xy"], c["heading"], half_l, half_r, band_m=1.0, margin_m=0.0):
            if kerbed.k[m.side][int(np.clip(np.searchsorted(s, (m.s0 + m.s1) / 2), 0, len(s) - 1))] > 0.5:
                add(m.side, m.s0, m.s1, [OSM], {"type": parking_core.DRIVEWAY})
    combined.write(work.stage(STAGE), "parking", items, region.to_lonlat())


def kerb_use(work: WorkDir) -> list[dict]:
    """The parking zones the section stage found (`core.parking`), as kerb_use.json lists them: none for a section
    stage run before them, or with nothing kerbed."""
    path = work.root / STAGE / KERB_USE
    return work.read_json(STAGE, KERB_USE)["zones"] if path.exists() else []


def lanes(work: WorkDir) -> dict:
    """The stretches with lanes to paint (`core.lane_marks.plan`), as lanes.json has them: none for a section stage
    run before them, or with none mapped."""
    path = work.root / STAGE / LANES
    return work.read_json(STAGE, LANES) if path.exists() else {"stretches": [], "skipped": []}


def _house_drives(work: WorkDir, job: Job, settings: Settings, region, c, half_l, half_r, kerbed, found: list,
                  stub_plan: list, ramp_plan: list, rings: list, zones: list[dict]) -> dict | None:
    """Make up the driveways of the houses along the kerbed stretches that have none mapped (`core.house_drives`) and
    write house_drives.json, or remove a stale one. None where the region wants none, and where a council's own record of
    its kerbs has the driveways. Clear of the side roads' mouths, the mapped crossings, the bus stops, the walls, the
    listed trees and the power poles."""
    import shapely

    from mapcreator.core import scenery

    path = work.stage(STAGE) / HOUSE_DRIVES
    path.unlink(missing_ok=True)
    if kerbed is None or not getattr(region, "house_drives", False) or parking_core.driveways(zones):
        return None

    def read(what: str, get, box) -> list:
        return _read_beside(region, settings, what, get, box, "houses' driveways")

    s, line = np.asarray(c["s"], float), shapely.LineString(c["xy"])
    near = line.buffer(drives_core.REACH_M)
    shapely.prepare(near)
    footprints = [b for b in read("buildings", "buildings", line.buffer(scenery.BUILDING_REACH_M).bounds) if near.intersects(b)]
    if not footprints:
        return None
    kerbs = pram_core.built_kerbs(kerbed, s, ramp_plan, rings)
    trees = [t.shape.coords[0] for t in read("mapped trees", "mapped_trees", near.bounds) if t.shape.geom_type == "Point"]
    listed = read("council's trees", "street_trees", kerbs_core.stretch_boxes(c["xy"], (kerbs.k["L"] > 0.5) | (kerbs.k["R"] > 0.5)))
    poles = [line.xy for line in read("power lines", "power", near.bounds)]
    trees = np.vstack([np.reshape(trees, (-1, 2)), listed.xy if len(listed) else np.zeros((0, 2)), *poles])
    clear = {side: np.zeros(len(s), bool) for side in "LR"}
    if found:
        from mapcreator.core import stubs

        mouths = jn.mouths(found, s, c["xy"], c["heading"], half_l, half_r, stubs=stubs.by_junction(stub_plan),
                           margin_m=kerbs_core.CROSSOVER_CLEAR_M)
        clear = jn.masks(mouths, s)
    places = [(jn._station(c["xy"], s, np.asarray(r["xy"], float), float(r["at_m"])), drives_core.CROSSING_M)
              for r in route_stage.pedestrian_crossings(work, job)]
    places += [(r["station_m"], drives_core.STOP_M) for r in (bus_stops(work, job) or {"stops": []})["stops"]]
    for at, room in places:
        clear = {side: clear[side] | (np.abs(s - at) < room) for side in "LR"}
    for w in retaining_walls(work):
        clear[w["side"]] = clear[w["side"]] | ((s >= w["from_m"] - 1) & (s <= w["to_m"] + 1))
    made, stats = drives_core.plan(
        s, c["xy"], c["heading"], half_l, half_r, kerbs, footprints, read("streets", "streets", near.bounds),
        [f.line for f in read("fences", "fences", near.bounds)], trees, clear)
    if made:
        work.write_json(STAGE, HOUSE_DRIVES, {"version": drives_core.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}", **stats,
                                              "drives": [d.record() for d in made]})
    return stats


def _read_beside(region, settings: Settings, what: str, get: str, box, wants: str) -> list:
    """What the region has of a kind beside the road, in a box (or boxes): [] where it has no source of it, and where it
    can't be read, which costs what `wants` it, not the road."""
    import logging

    source = getattr(region, get, None)
    if source is None:
        return []
    try:
        return source(box, settings) or []
    except Exception as e:  # noqa: BLE001 - scenery, not the road
        logging.getLogger(__name__).warning("%s without the %s (%s: %s)", wants, what, type(e).__name__, e)
        return []


def _yard_fences(work: WorkDir, settings: Settings, region, c, half_l, half_r) -> dict | None:
    """Make up the fences between the neighbouring houses along the route that have none mapped (`core.yard_fences`) and
    write yard_fences.json, or remove a stale one. None where the region wants none, and on a race track."""
    import shapely

    from mapcreator.core import scenery, sports_grounds

    path = work.stage(STAGE) / YARD_FENCES
    path.unlink(missing_ok=True)
    if not getattr(region, "yard_fences", False) or race_track.venue(work) is not None:
        return None

    def read(what: str, get: str, box) -> list:
        return _read_beside(region, settings, what, get, box, "fences between houses")

    line = shapely.LineString(c["xy"])
    near = line.buffer(yards_core.REACH_M + yards_core.BEHIND_M)
    shapely.prepare(near)
    # The scenery stage's own box, so one read serves both.
    footprints = [b for b in read("buildings", "buildings", line.buffer(scenery.BUILDING_REACH_M).bounds) if near.intersects(b)]
    if not footprints:
        return None
    open_ground = [sports_grounds.to_the_fence(p) or p.shape
                   for p in sports_grounds.settled(read("sports grounds", "sports_grounds", near.bounds), c["xy"])]
    open_ground += [p.shape for what, get in (("car parks", "car_parks"), ("playgrounds", "playgrounds"))
                    for p in read(what, get, near.bounds) if p.shape.area > 0]
    lines, stats = yards_core.plan(
        c["s"], c["xy"], c["heading"], half_l, half_r, footprints, read("streets", "streets", near.bounds),
        [f.line for f in read("fences", "fences", near.bounds)], [d.shape for d in house_drives(work)], open_ground)
    if lines:
        work.write_json(STAGE, YARD_FENCES, {"version": yards_core.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}", **stats,
                                             "lines": [np.round(shapely.get_coordinates(f), 2).tolist() for f in lines]})
    return stats


def _letterboxes(work: WorkDir, job: Job, settings: Settings, region, c, half_l, half_r, kerbed, ramp_plan: list,
                 rings: list) -> dict | None:
    """Plan the letterboxes of the houses facing the route, and of the driveways leaving it in the country
    (`core.letterboxes`), and write letterboxes.json, or remove a stale one. None where the region wants none, and on a race
    track."""
    import shapely

    from mapcreator.core import scenery

    path = work.stage(STAGE) / LETTERBOXES
    path.unlink(missing_ok=True)
    if not getattr(region, "letterboxes", False) or race_track.venue(work) is not None:
        return None

    def read(what: str, get: str, box) -> list:
        return _read_beside(region, settings, what, get, box, "letterboxes")

    line = shapely.LineString(c["xy"])
    near = line.buffer(yards_core.REACH_M)
    shapely.prepare(near)
    kerbs = pram_core.built_kerbs(kerbed, np.asarray(c["s"], float), ramp_plan, rings) if kerbed is not None else None
    # The scenery stage's own box, so one read serves both.
    footprints = [b for b in read("buildings", "buildings", line.buffer(scenery.BUILDING_REACH_M).bounds) if near.intersects(b)]
    off_ground = np.zeros(len(c["s"]), bool)
    for key in ("bridge", "tunnel"):
        off_ground |= np.asarray(c[key], bool) if key in c else False
    boxes, stats = boxes_core.plan(
        c["s"], c["xy"], c["heading"], half_l, half_r, kerbs, footprints,
        read("streets", "streets", near.bounds) if kerbs is not None else [], [d.shape for d in house_drives(work)],
        route_stage.driveways(work, job), off_ground)
    if boxes:
        work.write_json(STAGE, LETTERBOXES, {"version": boxes_core.FORMAT_VERSION, "crs": f"EPSG:{region.epsg}", **stats,
                                             "letterboxes": [b.record() for b in boxes]})
    return stats


def letterboxes(work: WorkDir) -> list:
    """The letterboxes the section stage planned (`core.letterboxes.Box`es), as letterboxes.json has them."""
    path = work.root / STAGE / LETTERBOXES
    return [boxes_core.from_record(r) for r in work.read_json(STAGE, LETTERBOXES)["letterboxes"]] if path.exists() else []


def yard_fences(work: WorkDir) -> list:
    """The lines of the fences the section stage made up (`core.yard_fences`), as yard_fences.json has them."""
    import shapely

    path = work.root / STAGE / YARD_FENCES
    return [shapely.LineString(f) for f in work.read_json(STAGE, YARD_FENCES)["lines"]] if path.exists() else []


def house_drives(work: WorkDir) -> list:
    """The driveways the section stage made up (`core.house_drives.Drive`s), as house_drives.json has them."""
    path = work.root / STAGE / HOUSE_DRIVES
    return [drives_core.from_record(r) for r in work.read_json(STAGE, HOUSE_DRIVES)["drives"]] if path.exists() else []


def _pram_ramps(work: WorkDir, job: Job, region, c, half_l, half_r, kerbed, found: list, stub_plan: list,
                ramp_plan: list, rings: list, council_driveways=()) -> dict | None:
    """Plan the pram ramps (`core.pram_ramps.plan`) on the kerbs as the mesh stage builds them, and write
    pram_ramps.json; or remove a stale one where nothing is kerbed."""
    path = work.stage(STAGE) / PRAM_RAMPS
    if kerbed is None:
        path.unlink(missing_ok=True)
        return None
    s = np.asarray(c["s"], float)
    built = pram_core.built_kerbs(kerbed, s, ramp_plan, rings)
    x, _ = pram_core.driveway_crossings(built, found, stub_plan, route_stage.driveways(work, job), s, c["xy"],
                                       c["heading"], half_l, half_r, council_driveways)
    doc = pram_core.plan(s, c["xy"], c["heading"], half_l, half_r, built, x, found=found, stub_plan=stub_plan,
                         sites=route_stage.signals(work, job), crossings=route_stage.pedestrian_crossings(work, job),
                         rings=rings)
    work.write_json(STAGE, PRAM_RAMPS, {"version": doc.pop("version"), "crs": f"EPSG:{region.epsg}", **doc})
    return pram_core.summary(doc)


def pram_ramps(work: WorkDir, job: Job) -> dict | None:
    """The pram ramps the section stage planned (`core.pram_ramps`), as pram_ramps.json has them: None for a section
    stage run before them, or with nothing kerbed."""
    path = work.root / STAGE / PRAM_RAMPS
    return work.read_json(STAGE, PRAM_RAMPS) if path.exists() else None


def _crossing_roads(work: WorkDir, job: Job, region, c, section: dict, dem,
                    ramps_planned: list[dict] = ()) -> dict | None:
    """Plan the roads crossing the route to draw (`core.crossing_roads`), whatever the job's junctions option: they
    aren't side roads. Writes crossing_roads.json, or removes a stale one when there's nothing to draw or say.
    `ramps_planned`: the slip ramps and forks' gores (ramps.json's), which the bridges' structures keep off."""
    path = work.stage(STAGE) / CROSSING_ROADS
    found = route_stage.crossings(work)
    if not found:
        path.unlink(missing_ok=True)
        return None
    route_xy = np.load(work.root / route_stage.STAGE / "route.npz")["xy"]
    # The profile stage's verdicts on the bridges (`core.dem_age`): one the elevation data doesn't hold isn't drawn.
    ages = work.root / profile_stage.STAGE / dem_age.FILE
    # Piers and abutments keep off the side roads' stubs, the roundabouts' rings, the slip ramps and the forks' gores
    # (with their nose islands), planned before them.
    keep_off = [np.asarray(x["outline"], float) for x in stubs(work, job) + roundabouts(work, job) if x.get("outline")]
    keep_off += [np.asarray(o, float) for r in ramps_planned
                 for o in (r.get("outline"), (r.get("island") or {}).get("outline")) if o]
    verdicts = work.read_json(profile_stage.STAGE, dem_age.FILE) if ages.exists() else None
    doc = crossing_roads_core.plan(found, c, section, dem.sample, width_factor=job.width.factor,
                                   route_length_m=float(cl.cumulative(route_xy)[-1]), dem_ages=verdicts,
                                   keep_off=keep_off)
    if not (doc["roads"] or doc["decks"] or doc["skipped"]):
        path.unlink(missing_ok=True)
        return None
    work.write_json(STAGE, CROSSING_ROADS, {"version": doc.pop("version"), "crs": f"EPSG:{region.epsg}", **doc})
    return crossing_roads_core.summary(doc)


def decks_over(work: WorkDir, railways: bool = True) -> list:
    """The bridges over the route in plan, as no overhead wire may cross them: the roads', the paths' and, unless told not to,
    the railways'."""
    import shapely

    out = [shapely.Polygon(d["outline"]).buffer(0) for d in (crossing_roads(work) or {}).get("decks", [])]
    for r in route_stage.crossing_lines(work):
        deck = (r.get("structure") or {}).get("deck")
        if r["relation"] == "over" and deck and len(deck) >= 2 and (railways or r["kind"] == "path"):
            out.append(shapely.LineString(deck).buffer(DECK_HALF_M, cap_style="flat"))
    return out


def crossing_roads(work: WorkDir) -> dict | None:
    """The roads crossing the route the section stage planned to draw, and those left out (`core.crossing_roads`), as
    crossing_roads.json holds them: None where there are none."""
    path = work.root / STAGE / CROSSING_ROADS
    return work.read_json(STAGE, CROSSING_ROADS) if path.exists() else None


def roundabouts(work: WorkDir, job: Job) -> list[dict]:
    """The roundabouts the section stage planned to draw (`core.roundabouts`), as roundabouts.json lists them: none for
    a job built without junctions, or with no roundabout on its route."""
    path = work.root / STAGE / ROUNDABOUTS
    if not route_stage.roundabouts(work, job) or not path.exists():
        return []
    return work.read_json(STAGE, ROUNDABOUTS)["roundabouts"]


def ramps(work: WorkDir, job: Job) -> list[dict]:
    """The slip ramps the section stage planned (`core.ramps`), and the shallow forks' gore stubs (`core.forks`), as
    ramps.json lists them: none for a job built without junctions, or with none on its route."""
    path = work.root / STAGE / RAMPS
    if not (route_stage.ramps(work, job) or route_stage.junctions(work, job)) or not path.exists():
        return []
    return work.read_json(STAGE, RAMPS)["ramps"]


def stubs(work: WorkDir, job: Job) -> list[dict]:
    """The side roads' stubs the section stage planned (`core.stubs`), as stubs.json lists them: none for a job built
    without junctions, or a section stage run before stubs."""
    path = work.root / STAGE / STUBS
    if not route_stage.junctions(work, job) or not path.exists():
        return []
    return work.read_json(STAGE, STUBS)["stubs"]


# Another leg of the route is looked for this far past the road's own half width (`core.own_legs`), twice over: past
# that, both have room for a kerb, a footpath and the ground behind it.
LEGS_BESIDE_M = 6.0
SURVEY_PAD_M = survey_core.DRIFT_M + 50.0  # the surveys are read this far round the route
# The kerb plan's summary and its sources' credits (`core.kerbs`), for the later stages.
KERBS = "kerbs.json"
ATTRIBUTIONS = "attributions.json"
PASSING = "passing_places.json"


def _grounded(c) -> np.ndarray:
    """The stations on no bridge and in no tunnel."""
    no = np.zeros(len(c["s"]), bool)
    return ~(np.asarray(c["bridge"] if "bridge" in c else no, bool) | np.asarray(c["tunnel"] if "tunnel" in c else no, bool))


def _to_kerb(half: np.ndarray) -> np.ndarray:
    """How far out a kerb would stand at least, for keeping it off another leg of the route."""
    return np.maximum(half, kerbs_core.DIVIDED_KERB_TO_KERB_M / 2 - kerbs_core.CHANNEL_M)


def _kerbs(job: Job, settings: Settings, region, work: WorkDir, c, runs: list[dict], half: np.ndarray,
           unsealed: np.ndarray, legs: dict | None = None, met: np.ndarray | None = None,
           survey=None) -> kerbs_core.Plan:
    """`_plan_kerbs`, and its summary in one INFO line of the build's log (`core.kerbs.summary_line`): the work folder
    holding kerbs.json is deleted when a production job ends, and its log is kept."""
    import logging

    p = _plan_kerbs(job, settings, region, work, c, runs, half, unsealed, legs, met, survey)
    logging.getLogger(__name__).info("%s", kerbs_core.summary_line(p.summary))
    return p


PARCEL_READERS = 4  # boxes asked for at a time: each takes a server a second or so, and a town has twenty


def read_parcels(region, settings: Settings, boxes) -> tuple[list | None, list]:
    """The region's land parcels in some boxes, and the sources to credit: for the footpaths' back edges here, and the
    mesh stage's fences (`core.fences`). None where the region has no parcels, or no box is in a state with a cadastre.
    Raises what the source raises."""
    source = getattr(region, "parcels", None)
    if source is None:
        return None, []
    out, got_any, sources = [], False, []
    with ThreadPoolExecutor(PARCEL_READERS) as pool:
        try:
            answers = list(pool.map(lambda box: source(box, settings), boxes))
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)  # the source is down: don't ask for the rest
            raise
    for got in answers:
        if got is None:  # a box outside any cadastre (`providers.parcels`)
            continue
        got_any = True
        out.extend(got)
        sources += [a for a in getattr(got, "attributions", ()) if a not in sources]
    if not got_any:
        return None, []
    # The states that gave parcels (the mainland's `providers.parcels.Parcels`), else the region's one source.
    if not sources and getattr(region, "parcels_attribution", None) is not None:
        sources = [region.parcels_attribution]
    return out, sources


def _plan_kerbs(job: Job, settings: Settings, region, work: WorkDir, c, runs: list[dict], half: np.ndarray,
                unsealed: np.ndarray, legs: dict | None = None, met: np.ndarray | None = None,
                survey=None) -> kerbs_core.Plan:
    """The town stretches' kerbs and footpaths (`core.kerbs.plan`), from the region's building footprints and land
    parcels. Writes kerbs.json and the sources' credits (attributions.json). Without footprints (none for the region, or
    they can't be read) there's no telling a town, so nothing is kerbed; without parcels, footpaths take the standard
    widths. Either is logged as a warning, and the build goes on. `legs`: how far half way to another leg of the route
    is (`own_legs.half_way`), or None where it's nowhere beside itself; `met`: where another leg crosses or meets the road
    (`own_legs.met`). `survey`: the road authority's (`road_survey.Along`), or None."""
    import logging
    from dataclasses import asdict

    log = logging.getLogger(__name__)
    (work.stage(STAGE) / ATTRIBUTIONS).unlink(missing_ok=True)
    (work.stage(STAGE) / KERBS).unlink(missing_ok=True)
    if job.kerbs == Kerbs.NONE:
        return kerbs_core.none_plan(half, half, {"kerbed_m": 0.0, "off": "job"})
    buildings = getattr(region, "buildings", None)
    if buildings is None:
        return kerbs_core.none_plan(half, half, {"kerbed_m": 0.0, "off": "no_buildings"})
    import shapely

    from mapcreator.core import buildings as buildings_core
    from mapcreator.core import reach

    centre = shapely.LineString(c["xy"])
    try:  # the scenery stage's own box, so its later read of the same footprints is a cache hit
        footprints = buildings(reach.scenery_box(c["xy"]), settings)
    except Exception as e:  # noqa: BLE001 - any source failure costs the kerbs, not the track
        log.warning("no kerbs: building footprints unavailable (%s: %s)", type(e).__name__, e)
        return kerbs_core.none_plan(half, half, {"kerbed_m": 0.0, "off": "buildings_unavailable"})
    building_sources = getattr(footprints, "sources", {""})
    near = centre.buffer(kerbs_core.TOWN_RADIUS_M + kerbs_core.RAY_REACH_M)
    shapely.prepare(near)
    footprints = [p for p in footprints if near.intersects(p)]
    centroids = np.array([(p.centroid.x, p.centroid.y) for p in footprints]).reshape(-1, 2)
    blocked = np.zeros(len(c["s"]), bool)
    for key in ("bridge", "tunnel", "under"):
        if key in c:
            blocked |= np.asarray(c[key], bool)
    rings, gores = _ring_and_ramp_stations(work, job, c)
    blocked |= rings
    credits = []
    state = {"parcels": "none"}

    def parcels(boxes):
        try:
            out, sources = read_parcels(region, settings, boxes)
        except Exception as e:  # noqa: BLE001 - the footpaths take the standard widths
            log.warning("land parcels unavailable (%s: %s); footpaths at the standard widths", type(e).__name__, e)
            state["parcels"] = "unavailable"
            return None
        if out is None:
            return None
        state["parcels"], state["parcel_credits"] = "ok", list(sources)
        credits.extend(a for a in sources if a not in credits)
        return out

    def footways(boxes):
        """A council's footpaths as areas in the boxes (`providers.councils.footpaths`). Without them (no mirror, one
        without them, or it can't be read) the parcels and the rules decide."""
        source = getattr(region, "footpaths", None)
        if source is None:
            return None
        try:
            got = source(boxes, settings)
        except Exception as e:  # noqa: BLE001 - the parcels and the rules decide
            log.warning("council footpaths unavailable (%s: %s)", type(e).__name__, e)
            return None
        state["footpaths"] = got.sources if got is not None else set()
        return got

    council_source = getattr(region, "kerb_lines", None)

    def council(boxes):
        """The councils' kerb lines round the candidate stretches (`providers.councils.kerb_lines`). Without them (no
        mirror configured, or it can't be read) the rule decides, with a warning where a council has lines to give."""
        from mapcreator.providers.councils import kerb_lines as kl

        if council_source is None:
            return None
        expected = sorted({a for box in boxes for a in kl.areas_for(box, getattr(region, "epsg", kl.EPSG))})
        try:
            got = council_source(boxes, settings)
        except Exception as e:  # noqa: BLE001 - the rule decides instead
            log.warning("councils' kerb lines unavailable (%s: %s); kerbs from the town-road rule",
                        type(e).__name__, e)
            state["council"] = "unavailable"
            return None
        if got is None:
            if expected:
                log.warning("no councils' kerb lines configured (kerb_lines), though the road is in %s's area; kerbs "
                            "from the town-road rule", " and ".join(expected))
            state["council"] = "not_configured" if expected else "none"
            return None
        state["council"] = "ok" if got.lines else "none_here"
        return got

    width_source = getattr(region, "road_widths", None)

    def widths(boxes):
        """The councils' own road widths round the kerbed stretches (`providers.councils.road_widths`). Without them the
        streets take the rule's."""
        if width_source is None:
            return None
        try:
            return width_source(boxes, settings)
        except Exception as e:  # noqa: BLE001 - the rule's widths instead
            log.warning("councils' road widths unavailable (%s: %s); widths from the town-road rule", type(e).__name__, e)
            return None

    path_source, path_credits, paths_read = getattr(region, "paths", None), [], []

    def footpaths(boxes):
        """The footpaths mapped beside the kerbed stretches (`core.streets`); none where they can't be read."""
        if path_source is None:
            return []
        try:
            found = [p for box in boxes for p in path_source(box, settings)]
        except Exception as e:  # noqa: BLE001 - the standard footpaths instead
            log.warning("mapped footpaths unavailable (%s: %s); standard ones", type(e).__name__, e)
            return []
        for source in sorted({p.source for p in found}):
            path_credits.extend(path_credits_of(region, source))
        credits.extend(path_credits)
        paths_read.append(True)
        return found

    def all_mapped() -> np.ndarray | None:
        """The stations where every footpath there is is mapped (`Region.whole_paths`); None without any, or where the mapped
        ones couldn't be read."""
        source = getattr(region, "whole_paths", None)
        area = source(shapely.LineString(c["xy"]).bounds, settings) if source is not None and paths_read else None
        if area is None or area.is_empty:
            return None
        return wrap.out(shapely.contains_xy(area, *np.asarray(c["xy"], float).T))

    at_kerb = getattr(region, "asphalt_footpaths", False)  # Tasmania's and Britain's: asphalt, and hard against the kerb
    wrap = circuit_core.Wrap(c["s"], job.circuit)
    no_kerb = None
    if met is not None:
        blocked |= met
    if legs is not None:
        no_kerb = {side: wrap.out(own_legs.no_kerb(_to_kerb(half), d)) for side, d in legs.items()}
    surveyed = None
    if survey is not None and any(np.isfinite(v).any() for v in survey.kerb.values()):
        surveyed = {side: wrap.out(v) for side, v in survey.kerb.items()}
    # A town stretch runs on past a circuit's join, so its kerbs are planned on the line wrapped past both ends.
    p = kerbs_core.plan(wrap.s, wrap.out(c["xy"]), wrap.out(c["heading"]), wrap.out(c["run"]),
                        [r["tags"] for r in runs], wrap.out(half), wrap.out(half),
                        unsealed=wrap.out(unsealed), blocked=wrap.out(blocked), centroids=centroids, buildings=footprints,
                        parcels=parcels, reversed_runs=[bool(r.get("reversed")) for r in runs], council=council,
                        divided_runs=[bool(r.get("divided")) for r in runs], widths=widths, no_kerb=no_kerb,
                        gores={side: wrap.out(on) for side, on in gores.items()}, footpaths=footpaths, footways=footways,
                        concrete_paths=not at_kerb, strips=not at_kerb, surveyed=surveyed,
                        whole=all_mapped)
    if job.circuit:
        p = kerbs_core.unwrapped(p, wrap)
    p.summary["parcels"] = state["parcels"]
    p.summary["council_lines"] = state.get("council", "none")
    credits += _council_credits(p)
    paved_by = []
    if any((p.summary.get("council_footpath_m") or {}).values()):
        from mapcreator.providers.councils import footpaths as fp

        paved_by = [fp.ATTRIBUTIONS[name] for name in sorted(state["footpaths"]) if name in fp.ATTRIBUTIONS]
        credits += paved_by
    if p.any():
        credits[:0] = buildings_core.credits(building_sources, region)
        work.write_json(STAGE, KERBS, {"version": kerbs_core.FORMAT_VERSION, **p.summary})
        if p.council_kerb or p.survey_kerb:
            by = [region.road_survey_attributions[k] for k in sorted(survey.sources)] if p.survey_kerb else []
            combined.write(work.stage(STAGE), "kerbs", _combined_kerbs(p, c, by), region.to_lonlat())
        edges = []
        if state["parcels"] == "ok":
            edges += _combined_footpaths(p, c, state["parcel_credits"], path_credits or [OSM_STREETS])
        if paved_by:
            edges += _combined_paving(p, c, paved_by)
        if edges:
            combined.write(work.stage(STAGE), "footpaths", edges, region.to_lonlat())
    if credits:
        work.write_json(STAGE, ATTRIBUTIONS, [asdict(a) for a in credits])
    return p


def _council_credits(p: kerbs_core.Plan) -> list:
    """The attributions of the councils a kerb plan took kerb lines or road widths from."""
    from mapcreator.providers.councils import kerb_lines as kl
    from mapcreator.providers.councils import road_widths as rw

    known = kl.ATTRIBUTIONS | rw.ATTRIBUTIONS
    return [known[name] for name in sorted(p.council) if name in known]


def _combined_kerbs(p: kerbs_core.Plan, c, survey_credits: list = ()) -> list[combined.Item]:
    """The kerbs planned, for the track's combined data (`core.combined`): a council's (its kerb lines, or its road's
    width), and the town-road rule's where it has none, which stand by OSM's `width` or the kind of road OSM says it is.
    They're one thing, how wide the road is between its kerbs, from two sources. A kerb a road authority's survey says
    is there (`survey_credits`) stands by the rule too, so it's both's."""
    councils = _council_credits(p)
    s, items = np.asarray(c["s"], float), []
    no = np.zeros(len(s), bool)
    for side, sign, name in (("L", 1, "left"), ("R", -1, "right")):
        on = p.kerb[side] > 0
        of_council = p.council_kerb.get(side, no)
        surveyed = p.survey_kerb.get(side, no) & ~of_council
        offset = sign * (p.half[side] + kerbs_core.CHANNEL_M)
        for a, b in combined.runs(on, of_council, surveyed):
            line = combined.along(c["xy"], s, s[a], s[min(b + 1, len(s) - 1)], c["heading"], offset) if on[a] else None
            if line is not None:
                credits = councils if of_council[a] else [OSM, *survey_credits] if surveyed[a] else [OSM]
                items.append(combined.Item(line.simplify(0.05), credits,
                                           {"side": name, "from_m": round(float(s[a]), 1),
                                            "to_m": round(float(s[min(b + 1, len(s) - 1)]), 1)}))
    return items


def path_credits_of(region, source: str) -> list:
    """The credits of one source of the mapped footpaths (`core.streets.Street.source`)."""
    return region.paths_attributions[source] if source else [OSM_STREETS]


def _combined_footpaths(p: kerbs_core.Plan, c, parcels: list, mapped_by: list) -> list[combined.Item]:
    """The back edges of the ground at the kerb, for the track's combined data (`core.combined`): a footpath's, which the
    land parcels give, or a nature strip's, no wider than the mapped footpath behind it leaves room for (`mapped_by`: the
    credits of those: OSM's, and a council's). A strip made up where no footpath is mapped is as wide as the mapped ones'
    on its side, where there are any."""
    s, items = np.asarray(c["s"], float), []
    for side, sign, name in (("L", 1, "left"), ("R", -1, "right")):
        on, mapped = p.path[side] > 0, p.strip.get(side, np.zeros(len(s), bool))
        strip = mapped | (p.walk[side] > 0) if p.walk else mapped
        offset = sign * (p.half[side] + kerbs_core.CHANNEL_M + p.path[side])
        for a, b in combined.runs(on, strip, mapped):
            end = s[min(b + 1, len(s) - 1)]
            line = combined.along(c["xy"], s, s[a], end, c["heading"], offset) if on[a] else None
            if line is not None:
                items.append(combined.Item(line.simplify(0.05), [*mapped_by, *parcels] if strip[a] and mapped.any()
                                           else parcels, {
                    "side": name, "from_m": round(float(s[a]), 1), "to_m": round(float(end), 1),
                    "edge_of": "nature strip" if strip[a] else "footpath" if p.paved[side][a] > 0 else "verge"}))
    return items


def _station_of(work: WorkDir, c):
    """A distance along the route as the route stage recorded it, as a station of the centreline."""
    s, xy = np.asarray(c["s"], float), np.asarray(c["xy"], float)
    route_xy = np.load(work.root / route_stage.STAGE / "route.npz")["xy"]
    route_s = cl.cumulative(route_xy)

    def station(m: float) -> float:
        p = np.array([np.interp(m, route_s, route_xy[:, 0]), np.interp(m, route_s, route_xy[:, 1])])
        return jn._station(xy, s, p, m)

    return station


def _ring_arcs(work: WorkDir, job: Job, c) -> dict[int, tuple[int, int]]:
    """The route's arc of each roundabout it drives, by the ring's id: its first and last rows."""
    s, station = np.asarray(c["s"], float), _station_of(work, c)
    out = {}
    for r in route_stage.roundabouts(work, job):
        if r.get("route_from_m") is None:
            continue
        a, b = sorted((station(float(r["route_from_m"])), station(float(r["route_to_m"]))))
        rows = np.flatnonzero((s >= a) & (s <= b))
        if len(rows):
            out[r["id"]] = int(rows[0]), int(rows[-1])
    return out


def _ring_and_ramp_stations(work: WorkDir, job: Job, c) -> tuple[np.ndarray, dict]:
    """The stations no kerb is drawn on for a roundabout or a slip ramp (`core.kerbs`): each roundabout's arc the route
    drives; and per side ("L", "R"), where each slip ramp and each shallow side road (a fork's gore) runs beside the
    road on its way off, RAMP_BLOCK_M the way it goes. The other side of the street keeps its kerb. Found from the route
    stage's records, before any stub, ring or ramp is planned (they're planned on the widths the kerbs set)."""
    s, xy = np.asarray(c["s"], float), np.asarray(c["xy"], float)
    out = np.zeros(len(s), bool)
    for a, b in _ring_arcs(work, job, c).values():
        out[a:b + 1] = True
    beside = []
    for r in route_stage.ramps(work, job) + [j for j in route_stage.junctions(work, job) if jn.gore_only(j)]:
        at = jn._station(xy, s, np.asarray(r["xy"], float), float(r["at_m"]))
        beside.append((at, r["side"], r.get("along") or (r.get("fork") or {}).get("along")))
    return out, kerbs_core.gores(s, beside)


def _with_return(j: dict, c, runs: list[dict], kerbed: kerbs_core.Kerbs) -> dict:
    """A junction with its stub's flare radius (`flare_radius_m`, read by `core.stubs`) set to the kerb return where it
    leaves a kerbed stretch: RETURN_M, or RETURN_MAJOR_M where either road is secondary or above."""
    side = jn.SIDE_CODE[j["side"]]
    at = jn._station(c["xy"], c["s"], np.asarray(j["xy"], float), float(j["at_m"]))
    i = int(np.clip(np.searchsorted(c["s"], at), 0, len(c["s"]) - 1))
    if kerbed.k[side][i] < 0.99:
        return j
    main = runs[int(c["run"][i])]["tags"]
    return {**j, "flare_radius_m": kerbs_core.return_radius(main, {"highway": j.get("highway")})}
