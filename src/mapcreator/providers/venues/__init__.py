"""Facts about particular race tracks that OpenStreetMap doesn't hold: where the start line is painted, how wide the
road is, which side pole starts from.

One module per track, `w<id>.py`, named for the OSM way of its circuit (`highway=raceway`), with a `FACTS` dict. They are
modules rather than data files so an installed copy has them. Each fact is a dict, or a list of them, that says where it
came from:

    "start_line": {"line": [[lon, lat], [lon, lat]], "width_m": 0.3,
                   "source": "...", "licence": "CC BY 3.0 AU", "estimated": False}

Coordinates are longitude and latitude, under `line` (a line), `outline` (an area's ring), `lonlat` (either) or `at` (one
point). `load` gives each beside them in the region's metres, as `xy`. Only sources whose licence lets a track be
shipped are used, and nothing is measured from another person's game track. An `estimated` fact is our own judgement, or
a rule's, and says so.

A few circuits are public roads the rest of the year, which OpenStreetMap rightly maps as roads. `ROAD_CIRCUITS` lists
them: a circuit driven round one is built as a race track (`pipeline.race_track.as_raceways`).
"""

from __future__ import annotations

import importlib
import importlib.util

import numpy as np

from mapcreator.providers.base import Attribution

COORDINATES = ("lonlat", "line", "outline", "at")

# The ways of each circuit on public roads, by the one its module is named for.
ROAD_CIRCUITS = {
    # Mount Panorama, Bathurst, NSW: the seventeen ways of the 6.2 km lap (OSM relation 6942508).
    30111085: frozenset({306192512, 1115461019, 414156370, 30111085, 30111102, 306192500, 306192503, 414156376,
                         306192504, 414156366, 306192501, 306192502, 30111107, 306192513, 306192514, 306192511,
                         414156373}),
}

# Tasmania's 2024 aerial photo mosaic, which facts are measured from by eye: no pixels of it are in a track. The 2020 and
# 2022 mosaics are under the same terms; theLIST's other imagery isn't, and is never measured (docs/data-sources.md).
THELIST_PHOTOS = Attribution(
    dataset="Track details measured from theLIST aerial photographs (AerialPhoto2020, 2022 and 2024)",
    holder="© State of Tasmania",
    licence="CC BY 3.0 AU",
    licence_url="https://creativecommons.org/licenses/by/3.0/au/",
)


def circuit(way_id: int) -> int:
    """The way the track's module is named for, from any way of a circuit on public roads; any other way as it is."""
    return next((key for key, ways in ROAD_CIRCUITS.items() if way_id in ways), way_id)


def load(way_id: int, to_xy=None) -> dict:
    """The facts kept for the track whose circuit is OSM way `way_id`, by name; none for most. `to_xy`: a transformer from
    lon/lat to the region's metres, for each fact's `xy`."""
    name = f"{__name__}.w{int(way_id)}"
    if importlib.util.find_spec(name) is None:
        return {}
    facts = importlib.import_module(name).FACTS
    return {k: _placed(v, to_xy) for k, v in facts.items()}


def _placed(v, to_xy):
    if isinstance(v, dict):
        out = {k: _placed(x, to_xy) for k, x in v.items() if k not in COORDINATES}
        for k in COORDINATES:
            if k in v:
                out[k] = v[k]
                if to_xy is not None:
                    p = np.asarray(v[k], dtype=float).reshape(-1, 2)
                    xy = np.round(np.column_stack(to_xy.transform(p[:, 0], p[:, 1])), 3).tolist()
                    out["xy"] = xy[0] if k == "at" else xy
        return out
    return [_placed(x, to_xy) for x in v] if isinstance(v, (list, tuple)) else v


def attributions(facts: dict) -> list[Attribution]:
    """The credits the facts' sources ask for."""
    def sources(v):
        if isinstance(v, dict):
            yield str(v.get("source") or "")
            v = v.values()
        elif not isinstance(v, (list, tuple)):
            return
        for x in v:
            yield from sources(x)

    return [THELIST_PHOTOS] if any("AerialPhoto" in s for s in sources(facts)) else []
