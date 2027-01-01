"""What can be found wrong with a level without the game: files that are missing, spare, or don't agree."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from PIL import Image

from mapcreator.core.beamng import billboards, bus_routes, dds, deliveries, drift_zones, escape, formats, freeroam, loose, races, rally, road_app, runaway, sounds, street_names, timed_runs, traffic_lights, water

NOTES = "ATTRIBUTION.txt"
SPARE_IS_FINE = (NOTES, "centreline.geojson", "side_roads.geojson", "combined_data.geojson", "power.geojson")  # the data's licences ask for these
PICTURE = re.compile(rf"\.({'|'.join(dds.KINDS)})\.png$")  # what a material calls a picture. Its file is the `.dds` of that name, but for the ground's
USED_MATERIAL = re.compile(r'<instance_material symbol="[^"]*" target="#([^"]+)"')
NO_NUMBER = re.compile(r"[:\[,]\s*-?(NaN|Infinity)\b")  # Python writes these, and no reader of JSON has to know them
ESCAPED = re.compile(r"\\u(?!00[01])[0-9a-f]{4}")  # the game drops the stroke and shows the rest (`formats.as_json`)


def _strings(value) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from _strings(v)


def objects(root: Path) -> list[dict]:
    """Every object of the level, following its groups from the top as the game does."""
    out = []

    def read(folder: Path) -> None:
        for line in (folder / "items.level.json").read_text(encoding="utf-8").splitlines():
            o = json.loads(line)
            out.append(o)
            if o["class"] == "SimGroup":
                read(folder / o["name"])

    read(root / "main")
    return out


def materials(root: Path) -> list[dict]:
    """Every material of the level. The game keeps them all in one list, by name, whatever file they came from."""
    return [m for path in sorted(root.rglob("*.materials.json")) for m in json.loads(path.read_text(encoding="utf-8")).values()]


def problems(root: Path) -> list[str]:
    """Everything wrong with the level in the folder `root` (`levels/<name>`), in plain words; empty when nothing is."""
    found, used, prefix = [], set(), f"/levels/{root.name}/"

    def file(path: str, by: str) -> Path | None:
        if not path.startswith(prefix):
            found.append(f"{by} uses {path}, which isn't this level's")
            return None
        local = path.removeprefix(prefix)
        used.add(local)
        if not (root / local).is_file():
            found.append(f"{by} uses {local}, which isn't there")
            return None
        return root / local

    everything = objects(root)
    for p in sorted(root.rglob("*.json")):
        text = p.read_text(encoding="utf-8")
        if m := NO_NUMBER.search(text):
            found.append(f"{p.relative_to(root).as_posix()} has a number that isn't one ({m[1]})")
        if m := ESCAPED.search(text):
            found.append(f"{p.relative_to(root).as_posix()} has a letter the game would misspell ({m[0]})")
    names = [o["name"] for o in everything]
    found += [f"two objects are called {n}" for n in sorted({n for n in names if names.count(n) > 1})]
    listed = materials(root)
    called = Counter(n for m in listed for n in {m["name"], m.get("internalName", m["name"])})
    found += [f"two materials are called {n}" for n in sorted(n for n, k in called.items() if k > 1)]
    made = {m["name"]: m for m in listed}
    by_name = {m["mapTo"]: m for m in listed if m["class"] == "Material"}
    terrain = {m["internalName"]: m for m in listed if m["class"] == "TerrainMaterial"}

    sizes = {}
    for m in made.values():
        for path in _strings({k: v for k, v in m.items() if k not in ("name", "mapTo", "internalName")}):
            if not path.startswith("/"):
                continue
            by = f"material {m['name']}"
            if not PICTURE.search(path):
                found.append(f"{by} uses {path}, which isn't named as the game knows its pictures")
            elif (at := file(path if m["class"] == "TerrainMaterial" else path.removesuffix(".png") + ".dds", by)) and path not in sizes:
                try:
                    with Image.open(at) as im:
                        sizes[path] = im.size
                except (OSError, SyntaxError):
                    found.append(f"{by} uses {path.removeprefix(prefix).removesuffix('.png')}{at.suffix}, which can't be read")
                    continue
                if any(s < 16 or s & (s - 1) for s in sizes[path]):
                    found.append(f"{path} is {sizes[path]}, not a power of two")

    def shape(path: str, by: str) -> None:
        if at := file(path, by):
            for name in set(USED_MATERIAL.findall(at.read_text(encoding="utf-8"))):
                if name not in by_name:
                    found.append(f"{path} has no material {name}")

    for o in everything:
        by = f"{o['class']} {o['name']}"
        if o["class"] == "TSStatic":
            shape(o["shapeName"], by)
        if "material" in o and o["material"] not in by_name:
            found.append(f"{by} has no material {o['material']}")
        if o["class"] == "GroundCover":
            found += [f"{by} grows on {n}, which isn't in the ground" for n in {t["layer"] for t in o["Types"]} - set(terrain)]
        if o["class"] == "TerrainBlock":
            file(o["minimapImage"], by)
            found += _terrain(root, file(o["terrainFile"], by), o, terrain, made, sizes)
            used.add(o["terrainFile"].removeprefix(prefix).removesuffix(".ter") + ".terrain.json")

    kinds = root / "art/forest/managedItemData.json"
    kinds = json.loads(kinds.read_text(encoding="utf-8")) if kinds.exists() else {}
    for k in kinds.values():
        shape(k["shapeFile"], f"tree {k['name']}")
        beside = [file(k["shapeFile"] + ending, f"the game, from afar, for tree {k['name']}") for ending in billboards.ENDINGS]
        at = root / k["shapeFile"].removeprefix(prefix)
        found += [f"{b.name} is older than its tree, so the game would draw its own" for b in beside
                  if b and at.exists() and b.stat().st_mtime < at.stat().st_mtime]
    for path in root.glob("forest/*.forest4.json"):
        with path.open(encoding="utf-8") as f:
            found += [f"{path.name} has no kind of tree {n}" for n in {json.loads(ln)["type"] for ln in f} - set(kinds)]

    info = json.loads((root / "info.json").read_text(encoding="utf-8"))
    left = info["roadRules"]["rightHandDrive"]  # cars keep left there, and the lanes on that side go the road's own way
    for o in everything:
        if o["class"] == "DecalRoad" and not isinstance(o["speedLimit"], str):
            found.append(f"DecalRoad {o['name']} has its speed limit as a number, which the game passes over")
        if o["class"] == "DecalRoad" and o["oneWay"] and o["lanesRight" if left else "lanesLeft"]:
            found.append(f"DecalRoad {o['name']} is one way, against its own points")
        if o["class"] == "DecalRoad" and o["useSubdivisions"] and o["name"].startswith("road_"):
            found.append(f"DecalRoad {o['name']} has its width measured on the ground, which loses every road where both sides rise")
    for p in info["previews"] + [s["preview"] for s in info["spawnPoints"]]:
        file(prefix + p, "info.json")
    starts = {s["objectname"] for s in info["spawnPoints"]} | {info["defaultSpawnPointName"]}
    found += [f"info.json starts at {n}, which isn't there" for n in sorted(starts - set(names))]

    found += water.problems(everything)
    lights = root / traffic_lights.FILE
    used |= {traffic_lights.FILE, traffic_lights.DEFINITIONS_FILE, street_names.FILE, freeroam.STATIONS_FILE}
    found += freeroam.problems(root, everything)
    found += traffic_lights.problems(json.loads(lights.read_text(encoding="utf-8")) if lights.exists() else {}, everything)

    missions = root.parent.parent / "gameplay" / "missions" / root.name
    found += timed_runs.problems(missions, root.name, [o["position"] for o in everything if o["class"] == "SpawnSphere"])
    found += rally.problems(missions, root.name)
    ways = [o["nodes"] for o in everything if o["class"] == "DecalRoad"]
    found += races.problems(missions, root.name, ways) + escape.problems(missions, root.name, ways) + runaway.problems(missions, root.name, ways)
    found += deliveries.problems(missions, root.name, ways)

    found += drift_zones.problems(root, names)
    used |= {p.relative_to(root).as_posix() for p in root.glob(f"{drift_zones.FOLDER}/*/*") if p.name in drift_zones.FILES}

    found += bus_routes.problems(root, everything) + loose.problems(root, everything)
    if (root / road_app.FILE).exists():
        found += [f"the zip has no {n}" for n in road_app.FILES if not (root.parent.parent / n).is_file()]
    used |= {road_app.FILE, bus_routes.FILE, bus_routes.TEMPLATE, bus_routes.PICTURE, sounds.FOREST, sounds.RIVERS, loose.FILE, loose.SCRIPT_FILE}

    if (root / NOTES).exists():
        found += [f"{NOTES} tells of {n}, which isn't there" for n in
                  re.findall(r"^(\S+\.(?:geo)?json) holds", (root / NOTES).read_text(encoding="utf-8"), re.MULTILINE) if not (root / n).is_file()]

    known = ("info.json", "art/forest/managedItemData.json", *SPARE_IS_FINE)
    for path in sorted(root.rglob("*")):
        local = path.relative_to(root).as_posix()
        if path.is_file() and local not in used and local not in known and not local.endswith(
                (".materials.json", "items.level.json", ".forest4.json")):
            found.append(f"nothing uses {local}")
    return found


def _terrain(root: Path, path: Path | None, block: dict, terrain: dict, made: dict, sizes: dict) -> list[str]:
    if path is None:
        return []
    found = []
    heights, layers, names = formats.read_ter(path.read_bytes())
    beside = json.loads(path.with_suffix(".terrain.json").read_text(encoding="utf-8"))
    if beside["size"] != len(heights) or beside["materials"] != names:
        found.append("the terrain file and the one beside it don't agree")
    found += [f"the ground has no material {n}" for n in names if n not in terrain]
    if layers[layers != formats.HOLE].max() >= len(names):
        found.append("the ground has squares of a material it doesn't list")
    picked = made.get(block["materialTextureSet"])
    if picked is None:
        return [*found, f"the ground has no texture set {block['materialTextureSet']}"]
    for m in terrain.values():
        slots = [k for k in m if k.endswith("Tex")]
        if len(slots) != 15:
            found.append(f"ground material {m['internalName']} has {len(slots)} textures, not 15")
        for k in slots:
            want = tuple(picked[next(f"{s.lower()}TexSize" for s in ("Base", "Macro", "Detail") if k.endswith(s + "Tex"))])
            if sizes.get(m[k], want) != want:
                found.append(f"{m[k]} is {sizes[m[k]]}, and the ground's texture set says {want}")
    return found
