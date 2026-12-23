"""Australia's old masonry arch road bridges whose arches are published: facts typed in from the sources each entry
names, no dataset and no drawing copied. `core.stone_arches` draws the route's own bridge as one where it's one of these.

An entry is here only if a published source gives the number of its arches, their spans and what it's built of, and the
bridge still carries a road. What no source gives (piers, rise, heights) isn't here: `core.stone_arches` estimates it.
Checked 23 Dec 2026.
"""

from __future__ import annotations

import math

from mapcreator.providers.base import Attribution

MATCH_M = 40.0  # a bridge within this of an entry's point is that bridge: the points are published to a second of arc

BRIDGES = (
    # Tasmania's Richmond Bridge Conservation Management Plan (Department of State Growth, 2017; 2010 before it): "41 m
    # long and 7.2 m wide between the parapets", four main semicircular arches and a smaller one on each bank, "six
    # spans of 4.3, 8.1, 8.3, 8.5 and 4.1 m respectively". That lists five; Wikipedia's article has the sixth, 8.3. Six
    # such arches come to 41.6 m before their piers, so the plan's 41 m can't be the whole row; the bridge is 56 m long
    # in theLIST's road data, which holds them at 99% of their size, and 53 m in OpenStreetMap's, at 92%. No source says
    # which end is 4.3 m.
    {"name": "Richmond Bridge", "lon": 147.43944, "lat": -42.73361, "stone": "sandstone",
     "spans_m": (4.3, 8.1, 8.3, 8.5, 8.3, 4.1), "semicircular": True,
     "source": "Richmond Bridge Conservation Management Plan 2017 (Department of State Growth, Tasmania); "
               "Wikipedia, Richmond Bridge, Tasmania"},
    # Engineers Australia: three spans of 8.8 m, 8.0 m between the parapets, two piers with cutwaters, brown sandstone.
    {"name": "Ross Bridge", "lon": 147.489653, "lat": -42.030727, "stone": "sandstone",
     "spans_m": (8.8, 8.8, 8.8), "semicircular": False,
     "source": "Engineering Heritage Australia, Ross Bridge, Macquarie River"},
    # Three spans of 7.6 m (25 ft), of brick.
    {"name": "Red Bridge, Campbell Town", "lon": 147.49269, "lat": -41.93289, "stone": "brick",
     "spans_m": (7.6, 7.6, 7.6), "semicircular": False, "source": "Wikipedia, Red Bridge (Tasmania)"},
    # One span of 33.5 m (110 ft) in Sydney sandstone. It carries the Hume Highway's northbound carriageway; the
    # southbound one beside it is a concrete bridge of 1958.
    {"name": "Lansdowne Bridge", "lon": 150.96722, "lat": -33.89028, "stone": "sandstone",
     "spans_m": (33.5,), "semicircular": False, "bound_deg": 90.0,
     "source": "Wikipedia, Lansdowne Bridge and List of bridges in Australia"},
    # One span of 6 m (20 ft).
    {"name": "Lennox Bridge, Glenbrook", "lon": 150.63222, "lat": -33.75417, "stone": "sandstone",
     "spans_m": (6.0,), "semicircular": False, "source": "Wikipedia, Lennox Bridge, Glenbrook"},
)


def near(to_xy, xy) -> list[dict]:
    """The listed bridges by a route (`xy`, its centreline in the CRS `to_xy` transforms to), as
    `core.stone_arches.styles` takes them."""
    x0, y0 = xy.min(axis=0) - MATCH_M
    x1, y1 = xy.max(axis=0) + MATCH_M
    out = []
    for b in BRIDGES:
        x, y = to_xy.transform(b["lon"], b["lat"])
        if x0 <= x <= x1 and y0 <= y <= y1:
            out.append({**{k: b[k] for k in ("name", "stone", "spans_m", "semicircular", "source")}, "xy": (x, y),
                        "within_m": MATCH_M,
                        "heading": math.radians(b["bound_deg"]) if "bound_deg" in b else None})
    return out


def attribution(names: list[str]) -> Attribution:
    """The credit for the listed bridges a track draws: published measurements, not a licensed dataset."""
    used = [b for b in BRIDGES if b["name"] in names]
    return Attribution(
        dataset="Published arch spans of " + ", ".join(b["name"] for b in used),
        holder="; ".join(dict.fromkeys(b["source"] for b in used)),
        licence="facts only, no content copied",
        licence_url="https://github.com/Forcky/mapcreator/blob/main/docs/data-sources.md",
    )
