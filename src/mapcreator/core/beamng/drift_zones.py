"""Drift zones in a BeamNG.drive level: the stretches of a road that turn the most, for the game to score a slide through them.

The game's own have a folder each, `driftSpots/<name>/` in the level, and it finds them there by itself. A zone lies between two
lines across the road and works from either end: it starts when a car crosses one sideways, on its way in, and ends at the other.
So the lines are where a slide is under way, in the first bend and the last.

Format: documentation.beamng.com, "Drift Spots", read December 2026. What it leaves out comes from reading the game's own
fourteen (version 0.41): a line's `scl` is half the size of a box, which has to be as long as it's wide, as the game skews any
other that's turned; `startDir` is the way in; and gold is about 25 points a metre, twice silver.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import shapely

from mapcreator.core.beamng import formats, timed_runs

FOLDER, SPOT = "driftSpots", "spot.driftSpot.json"
FILES = (SPOT, "info.json", "race.race.json", "bounds.sites.json", "preview.jpg")
STEP_M = 5.0
LONG_M = 350.0  # a zone is about this long at most, and this at least
SHORT_M = 120.0
TURNS = np.radians(200.0)  # and turns at least this much, left and right together: a hairpin and a bend, or four corners of a block
BEND_M = 150.0  # by its bends tighter than this
TIGHT_M = 60.0  # it begins and ends in one this tight, if it has two
APART_M = 250.0
MOST = 4
CLEAR_M = 100.0  # from the road's ends, where cars start and finish
IN_BEND_M = 10.0  # its lines are this far inside its first bend and its last
GATE_EVERY_M = 20.0  # along its path
AROUND_M, PAST_M = 8.0, 15.0  # how much further than the road it reaches, to the sides and past its lines
LINE_UP_M, LINE_HALF_M = 1.6, 2.0  # half a line's box, up, and at least how much along the road and across it
APPROACH_M = 70.0  # the game's map puts a car this far before the first line
GOLD_A_M = 25.0  # points
MEDALS = (("bronze", 0.25, 10, 100), ("silver", 0.5, 20, 250), ("gold", 1.0, 40, 500))  # the share of gold's, and what it earns
EDGE_M = 0.5  # its outline, simplified, stays this near


def find(s: np.ndarray, heading: np.ndarray) -> list[tuple[float, float]]:
    """Where a road's zones are, from line to line (m along it). `heading`: which way it runs at each of `s`, in radians."""
    at = np.arange(s[0], s[-1], STEP_M)
    turned = np.abs(np.diff(np.interp(at, s, np.unwrap(heading)), append=heading[-1]))
    turned[-1:] = 0
    sharp = np.convolve(turned, np.ones(5) / 5, "same")
    sharp[sharp < STEP_M / BEND_M] = 0
    n, apart, clear = (round(m / STEP_M) for m in (LONG_M, LONG_M + APART_M, CLEAR_M))
    if len(at) < n + 2 * clear:
        return []
    total = np.concatenate([[0], sharp.cumsum()])
    of = total[n:] - total[:-n]
    of[:clear], of[len(of) - clear:] = 0, 0
    found = []
    while len(found) < MOST and of.max() >= TURNS:
        i = int(of.argmax())
        for least in (STEP_M / TIGHT_M, 1e-9):
            bends = i + np.flatnonzero(sharp[i:i + n] >= least)
            if len(bends) and at[bends[-1]] - at[bends[0]] >= SHORT_M + 2 * IN_BEND_M:
                found.append((float(at[bends[0]] + IN_BEND_M), float(at[bends[-1]] - IN_BEND_M)))
                break
        of[max(0, i - apart):i + apart] = 0
    return sorted(found)


def outline(line: np.ndarray, half: float) -> np.ndarray:
    """What a car mustn't leave: the corners round the road's middle `line`, `half` as wide as the road is."""
    shape = shapely.buffer(shapely.LineString(line[:, :2]), half + AROUND_M, quad_segs=2)
    return shapely.get_coordinates(shapely.simplify(shapely.get_exterior_ring(shape), EDGE_M))[:-1]


def files(name: str, gates: Sequence[timed_runs.Gate], approach: timed_runs.Gate, line: np.ndarray, marks: Sequence[Sequence[str]],
          where: str) -> dict[str, dict]:
    """A zone's files. `gates`: along its path, the first and the last at its lines. `approach`: where the game's map puts a car,
    facing the first. `line`: the road's middle from a little before it to a little past it. `marks`: the level's objects at
    either line. `where`: its folder, in full."""
    length = float(np.hypot(*np.diff([g.at[:2] for g in gates], axis=0).T).sum())
    gold = GOLD_A_M * length

    def box(gate: timed_runs.Gate, into, names) -> dict:
        across = max(gate.half + 1, LINE_HALF_M)
        return {"pos": formats.rounded(gate.at + (0, 0, LINE_UP_M / 2)), "rot": [0, 0, 0, 1], "scl": formats.rounded((across, across, LINE_UP_M)),
                "startDir": formats.rounded((*into[:2], 0), 5), "markerObjects": list(names)}

    race = timed_runs.race(gates, name)
    race |= {"startPositions": [], "defaultStartPosition": -1, "endNode": -1}
    for node in race["pathnodes"]:
        node |= {"recovery": -1, "sidePadding": [1, 3]}
    return {
        "info.json": {"name": name, "objectives": [
            {"id": medal, "score": int(max(round(gold * share / 250), 1) * 250), "rewards": {"beamXP": xp, "money": money}}
            for medal, share, xp, money in MEDALS], "unlock": {}},
        SPOT: {"spatialInfo": {
            "bigMapTp": {"pos": formats.rounded(approach.wait), "rot": timed_runs.turn(approach.along), "scl": [1, 1, 1]},
            "lines": {"lineOne": box(gates[0], gates[0].along, marks[0]), "lineTwo": box(gates[-1], -gates[-1].along, marks[1])}}},
        "race.race.json": race,
        "bounds.sites.json": {"name": "bounds", "description": "", "dir": f"{where}/", "filename": "bounds.sites.json", "locations": {}, "parkingSpots": {}, "zones": [{
            "name": "bounds", "oldId": 1, "color": [1, 1, 1], "customFields": {"names": {}, "tags": {}, "types": {}, "values": {}},
            "vertices": [[*formats.rounded(p), 0] for p in outline(line, max(g.half for g in gates))],
            "top": {"active": False, "pos": [0, 0, 10], "normal": [0, 0, 1]}, "bot": {"active": False, "pos": [0, 0, -10], "normal": [0, 0, -1]}}]}}


def problems(root: Path, names: Sequence[str]) -> list[str]:
    """What's wrong with the zones of the level in `root`, in plain words. `names`: what its objects are called."""
    found = []
    for zone in sorted((root / FOLDER).glob("*")):
        missing = [n for n in FILES if not (zone / n).is_file()]
        found += [f"the drift zone {zone.name} has no {n}" for n in missing]
        if missing:
            continue
        spot, info, race, bounds = (json.loads((zone / n).read_text(encoding="utf-8")) for n in FILES[:4])
        lines = spot["spatialInfo"]["lines"]
        found += [f"the drift zone {zone.name} has no object {n}" for at in lines.values() for n in at["markerObjects"] if n not in names]
        shape = shapely.Polygon([p[:2] for p in bounds["zones"][0]["vertices"]])
        if not shape.is_valid:
            found.append(f"the drift zone {zone.name} has an outline that crosses itself")
        elif not all(shape.contains(shapely.Point(p["pos"][:2])) for p in (*race["pathnodes"], *lines.values())):
            found.append(f"the drift zone {zone.name} isn't all inside its outline")
        a, b = (lines[k] for k in ("lineOne", "lineTwo"))
        first, second = (np.subtract(race["pathnodes"][i]["pos"], race["pathnodes"][j]["pos"]) for i, j in ((1, 0), (-2, -1)))
        if np.dot(first, a["startDir"]) <= 0 or np.dot(second, b["startDir"]) <= 0:
            found.append(f"the drift zone {zone.name} has a line that leads out of it")
        scores = [o["score"] for o in info["objectives"]]
        if scores != sorted(set(scores)):
            found.append(f"the drift zone {zone.name} has medals out of order")
    return found
