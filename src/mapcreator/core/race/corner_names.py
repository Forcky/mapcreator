"""The corners' names, as the game shows them: `data/sections.ini`.

Only names the venue's facts give (`corner_names`: [{"name", "at"}]) are written: a track with none has no file. Each
covers the corner nearest its point, or REACH_M each way from the point where no corner is within NEAR_M of it.

The format is the one the game's own tracks have (read from 26 of them): `[SECTION_<k>]` from 0, each with `IN` and
`OUT`, fractions of the lap from 0 to 1, and `TEXT`. Whether the game takes one that runs over the start line isn't
known, so here one is cut there and keeps its longer part.
"""

from __future__ import annotations

from mapcreator.core.package import ini
from mapcreator.core.race import Built, Context, Venue, cameras

ITEM = "corner_names"
FILE = "sections.ini"
NEAR_M = 60.0
REACH_M = 40.0


def plan(venue: Venue, ctx: Context) -> list[dict]:
    out = []
    for f in venue.facts.get("corner_names") or []:
        if not (f["name"].isascii() and f["name"].isprintable()):
            raise ValueError(f"{f['name']!r}: the game's data files are plain ASCII")
        out.append({"name": f["name"], "xy": f["xy"], **{k: f[k] for k in ("source", "licence", "estimated")}})
    return out


def _stretch(ctx: Context, xy) -> tuple[float, float]:
    """The stations a name at `xy` covers, the second past the lap's length where it runs over the join."""
    d, _ = ctx.station(*xy)
    lap = ctx.length

    def away(c) -> float:
        if (d - c.from_m) % lap <= c.to_m - c.from_m:
            return 0.0
        return min((c.from_m - d) % lap, (d - c.to_m) % lap)

    near = min(ctx.corners, key=away, default=None)
    return (near.from_m, near.to_m) if near is not None and away(near) <= NEAR_M else (d - REACH_M, d + REACH_M)


def layout(ctx: Context, lay) -> Built:
    records = ctx.records.get(ITEM, [])
    if not records or ctx.line is None:
        return Built()
    along, lap = cameras.line_fraction(ctx, lay.reverse), ctx.length
    found = []
    for r in records:
        a, b = _stretch(ctx, r["xy"])
        if ctx.closed:
            first = ((ctx.start_m - b) if lay.reverse else (a - ctx.start_m)) % lap
        else:  # from the end the layout starts at
            first = max(lap - b if lay.reverse else a, 0.0)
        last = first + b - a
        if last > lap and not ctx.closed:
            last = lap
        elif last > lap:  # over the start line
            first, last = (first, lap) if lap - first >= last - lap else (0.0, last - lap)
        found.append((*max(cameras.on_line(along(first), along(last)), key=lambda part: part[1] - part[0]), r["name"]))
    return Built(data={FILE: ini([(f"SECTION_{k}", {"IN": f"{a:.4f}", "OUT": f"{b:.4f}", "TEXT": name})
                                  for k, (a, b, name) in enumerate(sorted(found))])})
