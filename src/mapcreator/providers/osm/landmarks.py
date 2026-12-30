"""OpenStreetMap's silos, tanks, water towers, wind turbines, masts, lighthouses, windmills, chimneys and headframes,
from the local index (`osm.features`' "landmark" kind), as `core.landmarks.Landmark`s.

What OSM says of one's size is used as it stands; the rest is a typical size for its kind (`core.landmarks.complete`).
A turbine's rotor can come from its model's name, which carries it ("V90-3.0": 90 m).

**Small turbines.** A school's or a farm's own turbine on a pole is tagged as a wind farm's are, and mostly with no size.
One tagged a small installation, or one with neither a size nor an output and no other turbine within WIND_FARM_M, is
taken for a small one (SMALL_ROTOR_M across): drawn at a wind farm's typical size it stood 145 m tall over inner Sydney
(27 Dec 2026). Of Australia's 206 wind generators mapped without any size, those further than that from the next were
schools', councils' and farms'; the rest stood in wind farms, a kilometre and a half apart at most.

**City towers.** A tower of 60 m or more for communication that's concrete, or mapped as a building, is one of concrete with a
mast on top, and so is a look-out of 120 m or more: Auckland's Sky Tower was drawn as a steel mast with guy wires down into
six streets (31 Dec 2026). One with rooms round its shaft has them drawn (`KNOWN`; as mapped, or in the middle, where it's
not listed there), and one that's a plain column hasn't.

Left out: whatever is tagged disused, abandoned, in ruins, underground or indoors (a silo's walls stand long after its
last harvest, so a disused silo, tank, chimney, lighthouse or headframe stays); a `man_made=tower` that isn't a
communication, observation, cooling or water tower (bell towers, lighting, sirens: `core.landmarks` has no model of
them); and roof-top masts.
"""

from __future__ import annotations

import re

import shapely

from mapcreator.core import landmarks as lm
from mapcreator.providers.osm import features

SOURCE = "OpenStreetMap"
MAX_HEIGHT_M = 350.0  # taller than anything in Australia that this has a model of, or shorter than MIN: a mistake
MIN_HEIGHT_M = 2.0
STAYS_STANDING = {lm.SILO, lm.TANK, lm.WATER_TOWER, lm.CHIMNEY, lm.LIGHTHOUSE, lm.HEADFRAME, lm.WINDMILL, lm.COOLING_TOWER}
SIMPLE = {"silo": lm.SILO, "storage_tank": lm.TANK, "water_tank": lm.TANK, "gasometer": lm.TANK,
          "water_tower": lm.WATER_TOWER, "mast": lm.MAST, "communications_tower": lm.MAST, "lighthouse": lm.LIGHTHOUSE,
          "windpump": lm.WINDPUMP, "chimney": lm.CHIMNEY, "headframe": lm.HEADFRAME}
TOWERS = {"communication": lm.MAST, "observation": lm.FIRE_TOWER, "watchtower": lm.FIRE_TOWER,
          "cooling": lm.COOLING_TOWER, "minaret": None}
NOT_A_MAST = {"lighting", "bell_tower", "siren", "flagpole", "monitoring", "anchor", "minaret", "defensive", "climbing",
              "diving", "pagoda", "tomb", "bridge"}
MIN_TANK_M = 3.0
MIN_LANDMARK_AREA_M2 = 2.0
WIND_FARM_M = 2000.0  # a wind farm's turbines have another within this
SMALL_ROTOR_M = 4.0  # a turbine of a few kilowatts on a pole: an estimate
SMALL_OUTPUT = "small_installation"  # OSM's `generator:output:electricity` for one of unknown output


CITY_TOWER_M, LOOKOUT_M = 60.0, 120.0
STEEL = ("lattice", "guyed", "metal", "steel", "mast", "monopole", "pole", "tube")
COLUMN = 1 / 9  # a round outline no wider than this times the height is the column's own: London's BT Tower, 13 m of 188
PART_M2 = 100.0  # a part of a building this wide is a tower's turret, and a smaller one a spire
# What OSM doesn't say of some, by its id: its whole height, its shaft's width, how high that goes, and its drums, each from
# this height to that and how wide, where it's known. All in metres.
KNOWN = {
    # Sky Tower, Auckland: decks at 186 and 220 m, restaurant at 190 m, top floor at 222 m, roof at 237 m, a shaft 12 m wide
    # (en.wikipedia.org/wiki/Sky_Tower_(Auckland)). Where each drum begins and ends is an estimate.
    "relation/19745928": dict(height=328.0, diameter=12.0, shaft=237.0, drums=((180.0, 200.0, None), (214.0, 226.0, 20.0))),
    # Sydney Tower: 309 m, a turret about 31 m wide on a shaft of 6.7 m (the tower's own fact sheet), from 240 m up as mapped
    "way/197801072": dict(height=309.0, diameter=6.7, shaft=240.0, drums=((240.0, 270.0, 31.0),), style="gold"),
    # Telstra Tower, Canberra: floors from 30.5 to 42.7 m, restaurant at 54 m, open decks at 62 and 66.1 m, platforms at 74.6 and
    # 80.8 m, a shaft to 132.3 m (structurae.net/en/structures/telstra-tower); 34 m wide as mapped. The other widths are estimates.
    "way/37693613": dict(height=195.2, diameter=9.0, shaft=132.3,
                         drums=((30.5, 45.0, 24.0), (54.0, 66.1, 34.0), (74.6, 76.0, 20.0), (80.8, 82.2, 20.0))),
}
KNOWN_ESTIMATED = {"relation/19745928": {"drums"}, "way/37693613": {"diameter", "drums"}}


def query(index_path, bbox, epsg: int) -> list[lm.Landmark]:
    """Every landmark of the index crossing the box, in EPSG:`epsg`. An index built without them raises
    `index.IndexUnavailable`."""
    west, south, east, north = bbox
    m = WIND_FARM_M  # the turbines past the box that tell whether one inside it stands alone
    found = features.query(index_path, "landmark", (west - m, south - m, east + m, north + m), epsg)
    box = shapely.box(*bbox)
    return from_features([f for f in found if f.shape.intersects(box)], among=found)


def _city_tower(tags: dict[str, str]) -> bool:
    height, made_of = lm.metres(tags.get("height")) or 0.0, f'{tags.get("tower:construction", "")} {tags.get("building:material", "")}'
    if tags.get("man_made") not in ("tower", "communications_tower") or height > MAX_HEIGHT_M or any(k in made_of for k in STEEL):
        return False
    kind, building = tags.get("tower:type", ""), tags.get("building", "no") != "no"
    if "observation" in kind and height >= LOOKOUT_M:
        return building or tags.get("building:part", "no") != "no"
    return "communication" in kind and height >= CITY_TOWER_M and (building or "concrete" in made_of)


def kind_of(tags: dict[str, str]) -> str | None:
    if _city_tower(tags):
        return lm.CITY_TOWER
    made, building = tags.get("man_made", ""), tags.get("building", "")
    if tags.get("generator:source") == "wind":
        return lm.TURBINE
    if made == "tower":
        kind = tags.get("tower:type", "")
        if kind in TOWERS:
            return TOWERS[kind]
        return lm.MAST if not kind and any(k.startswith("communication:") and v != "no" for k, v in tags.items()) else None
    if made == "mast" and tags.get("tower:type") in NOT_A_MAST:
        return None
    if made == "windmill" or (not made and building == "windmill"):
        # On an Australian farm, the wheel over a bore; a tower mill where it's a building or a monument.
        return lm.WINDMILL if building or tags.get("historic") else lm.WINDPUMP
    return SIMPLE.get(made) or SIMPLE.get(building)


def _gone(kind: str, tags: dict[str, str]) -> bool:
    if tags.get("ruins", "no") != "no" or tags.get("location") in ("underground", "indoor", "roof", "rooftop"):
        return True
    if tags.get("indoor", "no") != "no" or (tags.get("building:part", "no") != "no" and kind != lm.CITY_TOWER):
        return True
    try:
        if float(tags.get("layer", 0)) < 0:
            return True
    except ValueError:
        pass
    idle = any(tags.get(k, "no") != "no" for k in ("disused", "abandoned"))
    return idle and kind not in STAYS_STANDING


def _size(tags: dict[str, str], *keys: str, lo: float, hi: float) -> float | None:
    for k in keys:
        v = lm.metres(tags.get(k))
        if v is not None and lo <= v <= hi:
            return v
    return None


# A model's name carries its rotor: the first number of two or three digits after the maker's letters, or after the
# megawatts where the maker puts those first (SWT-3.6-107, GE 3.8-130, SG 5.0-145).
_MW_FIRST = re.compile(r"\b(?:SWT|SG|GE)[\s-]*\d+(?:[.,]\d+)?[\s-]+(\d{2,3})\b", re.IGNORECASE)
_LETTERS = re.compile(r"\b(?:V|E|N|GW|MM|M|AW|S|G)[\s-]?(\d{2,3})\b", re.IGNORECASE)


def rotor_from_model(tags: dict[str, str]) -> float | None:
    for key in ("manufacturer:type", "model", "generator:type"):
        text = tags.get(key, "")
        m = _MW_FIRST.search(text) or _LETTERS.search(text)
        if m and 10 <= int(m[1]) <= 200:
            return float(m[1])
    return None


def rotor_from_output(tags: dict[str, str]) -> float | None:
    """A rotor for the output tagged, at about 400 W for each square metre it sweeps: an estimate."""
    m = re.match(r"\s*(\d+(?:[.,]\d+)?)\s*(kW|MW)\b", tags.get("generator:output:electricity", ""), re.IGNORECASE)
    if not m:
        return None
    watts = float(m[1].replace(",", ".")) * (1e6 if m[2].lower() == "mw" else 1e3)
    d = (4 * watts / (400.0 * 3.14159)) ** 0.5
    return round(d, 0 if d >= 10 else 1) if 1 <= d <= 200 else None


def _small(f: features.Feature, turbines: list[features.Feature]) -> bool:
    """A small turbine by its tags, or for standing alone with nothing said of its size or output."""
    output = f.tags.get("generator:output:electricity", "yes")
    if output != "yes" or any(k in f.tags for k in ("manufacturer", "manufacturer:type", "model")):
        return output == SMALL_OUTPUT
    return not any(g is not f and g.shape.distance(f.shape) <= WIND_FARM_M for g in turbines)


def _towers_shape(a: lm.Landmark, f: features.Feature) -> None:
    """A city tower's shaft and drums, by its outline (`f`) or what's known of it."""
    outline = shapely.convex_hull(f.shape) if f.shape.area > 0.5 else None  # some have legs, like a star's points
    wide = 2.0 * (outline.area / 3.14159) ** 0.5 if outline is not None else 0.0
    lo = lm.metres(f.tags.get("min_height")) or 0.0  # a turret's, where its lower side is
    column = outline is not None and not lo and wide <= COLUMN * a.height and max(map(lm.roundness, shapely.get_parts(f.shape))) >= lm.ROUND
    a.footprint = outline
    a.diameter = None
    if a.ref in KNOWN:
        a.estimated |= KNOWN_ESTIMATED.get(a.ref, set())
        a.published = {k for k, v in KNOWN[a.ref].items() if v != getattr(a, k)} - a.estimated
        for key, value in KNOWN[a.ref].items():
            setattr(a, key, value)
    elif column:
        a.diameter = max(wide, 3.0)
    elif f.tags.get("building", "no") != "no" or f.tags.get("building:part", "no") != "no":
        a.drums = ((lo, a.height, wide) if 0 < lo < a.height else (lm.DRUM_FROM * a.height, lm.DRUM_TO * a.height, None),)


def from_features(found: list[features.Feature], among: list[features.Feature] | None = None) -> list[lm.Landmark]:
    """`among`: every feature round about, those of `found` with them, to tell a turbine on its own from a wind farm's
    (`found` alone without it)."""
    turbines = [f for f in (found if among is None else among) if kind_of(f.tags) == lm.TURBINE]
    out = []
    for f in found:
        t = f.tags
        kind = kind_of(t)
        if kind is None or _gone(kind, t):
            continue
        c = f.shape.centroid
        a = lm.Landmark(kind, (c.x, c.y), name=t.get("name", ""), ref=f"{f.osm_type}/{f.osm_id}", source=SOURCE)
        a.height = _size(t, "height", lo=MIN_HEIGHT_M, hi=MAX_HEIGHT_M)
        if a.height is None and (guess := _size(t, "est_height", lo=MIN_HEIGHT_M, hi=MAX_HEIGHT_M)):
            a.height = guess
            a.estimated.add("height")
        a.diameter = _size(t, "diameter", "width", lo=0.3, hi=150.0) if kind not in (lm.TURBINE, lm.WINDPUMP) else None
        if kind == lm.TURBINE:
            a.rotor = _size(t, "rotor:diameter", lo=5.0, hi=200.0) or rotor_from_model(t)
            if a.rotor is None and (guess := rotor_from_output(t)):
                a.rotor = guess
                a.estimated.add("rotor")
            a.hub = _size(t, "height:hub", "hub_height", lo=8.0, hi=200.0)
            if not (a.rotor or a.hub or a.height) and _small(f, turbines):
                a.rotor = SMALL_ROTOR_M
                a.estimated.add("rotor")
            if a.height and a.rotor and a.height < 1.05 * a.rotor:
                # Too low for the blades' tip to clear the ground: it's the hub's height.
                a.hub, a.height = a.hub or a.height, None
        elif kind == lm.MAST:
            built = t.get("tower:construction", "")
            a.style = {"guyed_tube": "guyed", "guyed_lattice": "guyed", "guyed": "guyed", "lattice": "lattice",
                       "freestanding": "pole" if t.get("man_made") == "mast" else "lattice", "monopole": "pole",
                       "tube": "pole", "pole": "pole", "concrete": "pole", "dish": "pole"}.get(built, "")
            a.diameter = None
        elif kind in (lm.SILO, lm.TANK, lm.WATER_TOWER, lm.CHIMNEY, lm.FIRE_TOWER):
            made_of = t.get("material") or t.get("building:material") or ""
            a.style = {"concrete": "concrete", "reinforced_concrete": "concrete", "metal": "steel", "steel": "steel",
                       "corrugated_iron": "steel", "metal_plates": "steel", "wood": "timber"}.get(made_of, "")
        elif kind == lm.CITY_TOWER:
            if t.get("building:part", "no") != "no" and f.shape.area < PART_M2:
                continue
            _towers_shape(a, f)
            out.append(a)
            continue
        parts = [p for p in shapely.get_parts(f.shape) if p.geom_type == "Polygon" and p.area >= MIN_LANDMARK_AREA_M2]
        if parts and kind in (lm.SILO, lm.TANK, lm.WATER_TOWER, lm.LIGHTHOUSE, lm.WINDMILL, lm.CHIMNEY, lm.COOLING_TOWER):
            got = [b for p in parts for b in lm.from_footprint(a, p)]
        else:
            got = [a]
        out += [b for b in got if kind != lm.TANK or b.diameter is None or b.diameter >= MIN_TANK_M]
    return out
