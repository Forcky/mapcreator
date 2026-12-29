"""OpenStreetMap's fences, walls and hedges (ODbL), from the local index, for `core.mapped_fences`.

92 in 100 fences say nothing of their kind (14 Dec 2026), so the look is left open there and worked out from what's about
them. The rest say it in whatever words the mapper chose: `KINDS` has those seen a few times or more.
"""

from __future__ import annotations

import re
from dataclasses import replace

import shapely

from mapcreator.core import mapped_fences as mf
from mapcreator.providers.osm import features

GONE = ("disused", "abandoned", "proposed", "construction")
KINDS = {
    mf.TIMBER: ("wood", "wooden", "timber", "paling", "slatted", "slat", "slats", "panel", "bamboo"),
    mf.METAL: ("metal", "steel", "aluminium", "iron", "wrought_iron"),
    mf.SHEET: ("corrugated_metal", "metal_sheet", "sheet_metal", "colorbond", "corrugated_iron", "corrugated"),
    mf.MESH: ("chain_link", "chain_wire", "chainlink", "cyclone", "wire_mesh", "mesh", "net", "netting", "temporary",
              "construction", "security"),
    mf.BARS: ("bars", "metal_bars", "railing", "railings", "metal_railing", "pool", "steel_bars"),
    mf.PICKET: ("picket", "pickets"),
    mf.RAILS: ("pole", "post_and_rail", "split_rail", "wood_rail", "rail", "rails", "log", "knee_rail"),
    mf.WIRE: ("wire", "barbed_wire", "electric", "electric_fence", "post_and_wire", "farm", "stock", "vermin", "dog",
              "rabbit-proof"),
    mf.BRICK: ("brick", "bricks", "block", "concrete_block"),
    mf.STONE: ("stone", "dry_stone", "bluestone", "sandstone", "rock", "rocks", "gabion", "flintstone", "stone_bank"),
    mf.RENDER: ("concrete", "reinforced_concrete", "cement", "render", "rendered", "plaster", "castle_wall"),
    mf.NOISE: ("noise_barrier", "sound_barrier", "acoustic"),
    mf.HEDGE: ("hedge",),
}
LOOKS = {word: look for look, words in KINDS.items() for word in words}
# A concrete safety barrier is the road's own, not something beside it; the others don't stand up.
NOT_THESE = frozenset({"jersey_barrier", "retaining_wall", "seawall", "sea_wall", "training", "wood_bollard", "bollard",
                       "chain", "rope", "tree", "guard_rail"})
ROUND = {("leisure", v): mf.MESH for v in ("pitch", "track", "dog_park", "sports_centre", "stadium", "golf_course")}
ROUND |= {("leisure", v): mf.BARS for v in ("playground", "swimming_pool")}
ROUND |= {("amenity", v): mf.BARS for v in ("school", "kindergarten", "childcare", "college", "university", "hospital")}
ROUND |= {("landuse", v): mf.MESH for v in ("industrial", "railway", "construction", "military", "commercial", "depot")}
ROUND |= {("amenity", "prison"): mf.MESH, ("power", "substation"): mf.MESH, ("man_made", "works"): mf.MESH}


def height_m(text: str | None) -> float | None:
    """A `height` in metres; None where it isn't one."""
    m = re.fullmatch(r"\s*(\d*\.?\d+)\s*(m|metres?|meters?)?\s*", text or "")
    return float(m.group(1)) if m else None


def fence(line: shapely.LineString, tags: dict) -> mf.Mapped | None:
    """One mapped line, its look "" where the map doesn't say; None for one that isn't there to be seen."""
    if (any(tags.get(k, "no") not in ("no", "0", "surface", "outdoor", "+0") for k in ("layer", "location", "tunnel",
                                                                                      "bridge", "indoor"))
            or any(tags.get(k, "no") != "no" for k in GONE)):
        return None
    kind = tags["barrier"]
    words = [tags[k].split(";")[0].strip().lower().replace(" ", "_")
             for k in ("fence_type", "fence:type", "wall", "wall:type", "material") if k in tags]
    if any(w in NOT_THESE for w in words):
        return None
    look = next((LOOKS[w] for w in words if w in LOOKS), "")
    if kind == "hedge":
        look = mf.HEDGE
    elif not look and tags.get("noise_barrier") == "yes":
        look = mf.NOISE
    elif not look:
        look = next((v for (k, w), v in ROUND.items() if tags.get(k) == w), "") if kind == "fence" else mf.WALL
    if kind == "wall":
        look = {mf.TIMBER: mf.NOISE, mf.METAL: mf.SHEET}.get(look, look)
    return mf.Mapped(line, look, height_m(tags.get("height")))


def fences(settings, bbox: tuple[float, float, float, float], epsg: int, *, drystone: str = "",
           stone_towns: bool = False) -> list[mf.Mapped]:
    """The fences, walls and hedges crossing `bbox` (EPSG:`epsg`). An index from before they were kept raises
    `index.IndexUnavailable` (`features.query`). `drystone`: in a country whose fields have dry stone walls, which look
    those have; a wall of stone, or nobody has said what of, is one out of town, and in town too where the houses are of stone (`stone_towns`).
    """
    found = _fences(settings, bbox, epsg)
    looks = {mf.WALL: drystone if stone_towns else mf.FIELD_WALL, mf.STONE: drystone}
    return found if not drystone else [replace(f, look=looks.get(f.look, f.look)) for f in found]


def _fences(settings, bbox, epsg: int) -> list[mf.Mapped]:
    return [f for r in features.query(settings.osm_index, "barrier", bbox, epsg)
            if r.shape.geom_type == "LineString" and (f := fence(r.shape, r.tags)) is not None]
