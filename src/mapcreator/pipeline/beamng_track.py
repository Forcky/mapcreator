"""What the track stage adds to a road, for a BeamNG.drive level (`pipeline.beamng_level`): the start and finish, stage boards,
painted lines, spectators, start lights and street lights.

The stage builds these for its KN5s and leaves no scene of them in the work folder, so they're read back from the KN5s it
wrote. What the mesh and scenery stages saved comes from their own scenes.
"""

from __future__ import annotations

import io
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from mapcreator.core import ai_line, canopies, damp, kn5, signals, street_lights, turn_over
from mapcreator.core.beamng import from_ac, traffic_lights
from mapcreator.core.race import layouts as race_layouts
from mapcreator.core.scene import LocalFrame, Material, Mesh, Scene
from mapcreator.pipeline import mesh_stage, race_track, track_stage
from mapcreator.pipeline.workdir import WorkDir

ADDED = ("STAGEBOARD", "STARTLINE", "SPECTATORS", "MARSHAL", "STARTLIGHT", "KS_START_LIGHT", "RACEPAINT", "RUBBER", "BRAKEBOARD",
         street_lights.MESH_PREFIX)
# A timing gate's two ends in a KN5, by which gate it is: a road's with two ends, then a circuit's.
GATES = {"start": "AC_AB_START", "finish": "AC_AB_FINISH", "line": "AC_TIME_0", "sector_1": "AC_TIME_1", "sector_2": "AC_TIME_2"}
OTHER_ROADS = ("_shared", "_road_dry", "_road_damp", "_dry")  # how the names of KN5s end, after the track's, that aren't a way to drive the road


@dataclass
class Way:
    """One way the road is driven, as a layout of the ordinary track."""
    key: str  # "forward" or "reverse", or the name in the files of a race track's second layout and those after it
    gates: dict[str, np.ndarray]  # each gate's two ends, left and right (level axes)
    start: tuple[np.ndarray, np.ndarray]  # where a car waits for the start, in its lane or its grid box, and which way it faces
    pits: tuple[np.ndarray, np.ndarray]  # the first pit box; on an ordinary road, only where another car waits
    title: str = ""  # the layout's name
    seconds: float = 0.0  # how long the ordinary track's fastest driver plans to take from its start to its end
    grid: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # where each car of a race stands and which way it faces
    road: np.ndarray | None = None  # of such a layout, its own road the way it's driven, a row a metre: x, y, z and its width each side

    @property
    def closed(self) -> bool:
        return "line" in self.gates


@dataclass
class Lamp:
    kind: street_lights.Kind
    at: np.ndarray  # the middle of its lens (level axes)
    degrees: float  # how far its lens is turned from east, counter-clockwise
    lens: np.ndarray  # the lens's triangles about its middle, before that turn


def _folder(work: WorkDir) -> Path:
    return next(p.parent for p in sorted((work.root / track_stage.STAGE).glob("*/ATTRIBUTION.txt")))


def _layouts(work: WorkDir) -> list[str]:
    """A race track's layouts by their names in the files, the main one first. Only where it has several."""
    path = work.root / mesh_stage.STAGE / race_track.RECORDS
    return [r["layout"] for r in json.loads(path.read_text(encoding="utf-8"))["records"].get("layouts", [])] if path.exists() else []


def _own_road(line: ai_line.AiLine) -> np.ndarray:
    """The road a layout's fastest line runs on (`Way.road`): the line knows how far off each edge is."""
    ahead, left, right = from_ac(line.extra[:, 13:16]), line.extra[:, 5], line.extra[:, 6]
    ahead = ahead[:, :2] / np.linalg.norm(ahead[:, :2], axis=1, keepdims=True)
    at = from_ac(line.pos)
    at[:, :2] += np.column_stack([-ahead[:, 1], ahead[:, 0]]) * ((left - right) / 2)[:, None]
    rows = np.column_stack([at, (left + right) / 2, (left + right) / 2])
    rows = np.concatenate([rows, rows[:1]])  # a lap ends where it began
    s = np.concatenate([[0], np.hypot(*np.diff(rows[:, :2], axis=0).T).cumsum()])
    return CubicSpline(s, rows, bc_type="periodic")(np.linspace(0, s[-1], round(s[-1]) + 1))


def read(work: WorkDir, frame: LocalFrame, known: set[str], out: Path, right: bool = False) -> tuple[Scene, list[Way]]:
    """What the track stage added, its pictures in the folder `out`, and each way the road is driven: the main layout forward,
    then the other way round, then a race track's other layouts. Not the meshes in `known`, and where the ways have boards of
    their own, only the first's. `right`: the finished track was turned over, and is read as it was built."""
    with turn_over.as_built(_folder(work), right) as folder:
        return _read(folder, _layouts(work), frame, known, out)


def _read(folder: Path, several: list, frame: LocalFrame, known: set[str], out: Path) -> tuple[Scene, list[Way]]:
    backwards = ("_reverse", race_layouts.REVERSE)

    def which(path: Path) -> tuple[str, bool, int]:
        """A KN5's layout by its name in the files, if that's driven the other way round, and its place among them."""
        layout = path.stem.removeprefix(folder.name).strip("_")
        way = next((f"_{layout}".removesuffix(b) for b in backwards if f"_{layout}".endswith(b)), f"_{layout}")[1:]
        return layout, way != layout, several.index(way) if way in several else 0

    ways_in = sorted((p for p in folder.glob("*.kn5") if not p.stem.removeprefix(folder.name).endswith(OTHER_ROADS)),
                     key=lambda p: (which(p)[2], which(p)[1], p.stem))
    scene, ways = Scene(frame), []
    for i, path in enumerate([*ways_in, *folder.glob("*_shared.kn5")]):
        data = kn5.read(path)
        # Each place the game knows by name, and the way it faces: a dummy's own z.
        at = {n["name"]: (from_ac(n["matrix"][3, :3]), from_ac(n["matrix"][2, :3])) for n in data["nodes"]
              if n["class"] == 1 and n["name"].startswith("AC_")}
        gates = {which: np.array([at[f"{name}_L"][0], at[f"{name}_R"][0]]) for which, name in GATES.items() if f"{name}_L" in at}
        if gates:
            layout, back, place = which(path)
            line = ai_line.read(folder / layout / "ai" / "fast_lane.ai")
            speed = np.maximum((line.extra[1:, 0] + line.extra[:-1, 0]) / 2, 1.0)
            title = json.loads((folder / "ui" / layout / "ui_track.json").read_text(encoding="utf-8"))["name"]
            ways.append(Way(layout if place else "reverse" if back else "forward", gates, at["AC_START_0"], at["AC_PIT_0"],
                            title.replace(f", {damp.DAMP})", ")").replace(f" ({damp.DAMP})", ""), float((np.diff(line.length) / speed).sum()),
                            [at[f"AC_START_{k}"] for k in itertools.takewhile(lambda k: f"AC_START_{k}" in at, itertools.count())],
                            _own_road(line) if place else None))
        if 0 < i < len(ways_in):
            continue
        for n in data["nodes"]:
            if n["class"] != 2 or not n["visible"] or not n["renderable"] or n["name"] in known or not n["name"].startswith(ADDED):
                continue
            m = data["materials"][n["material"]]
            texture = f"track_{Path(m['textures']['txDiffuse']).stem}"
            if texture not in scene.textures:
                with Image.open(io.BytesIO(data["textures"][m["textures"]["txDiffuse"]])) as im:
                    im.convert("RGBA").save(out / f"{texture}.png")
                scene.textures[texture] = str(out / f"{texture}.png")
            kind = "alpha_blend" if m["blend"] else "alpha_test" if m["alpha_tested"] else "opaque"
            scene.materials[m["name"]] = Material(m["name"], texture, kind=kind)
            v = n["vertices"]
            scene.meshes.append(Mesh(n["name"], m["name"], v["pos"], v["normal"], v["uv"], n["indices"].astype(np.int64).reshape(-1, 3)))
    return scene, ways


def lamps(scene: Scene) -> list[Lamp]:
    """The street lights, by their lenses: those meshes have nothing else in them."""
    out = []
    for key, kind in street_lights.KINDS.items():
        found = [from_ac(np.asarray(m.positions, float))[np.asarray(m.triangles)] for m in scene.meshes
                 if m.material == street_lights.LENS[key]]
        if not found:
            continue
        tri = np.concatenate(found)
        pairs = cKDTree(tri.mean(axis=1)).query_pairs(max(kind.lantern), output_type="ndarray")
        count, lamp = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(tri), len(tri))), directed=False)
        for i in range(count):
            mine = tri[lamp == i]
            corners = np.unique(mine.reshape(-1, 3).round(3), axis=0)
            at = (corners.min(axis=0) + corners.max(axis=0)) / 2
            flat = (corners - at)[:, :2]
            along = np.linalg.eigh(flat.T @ flat)[1][:, -1]  # the way it's longest
            c, s = along
            out.append(Lamp(kind, at, float(np.degrees(np.arctan2(s, c))), (mine - at) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])))
    return out


def pumps(scenes: list[Scene]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Every petrol pump: where it stands, at the height of its island, and the way that runs. A pump is drawn as a box, and its
    two long sides alone have a pump's part of the picture (`canopies.PATCHES`)."""
    boxes = [box for name, box in canopies.PATCHES.items() if name.startswith("pump_")]
    low, high = min(b[1] for b in boxes), max(b[3] for b in boxes)
    sides = []
    for m in (m for s in scenes for m in s.meshes if m.material == canopies.MATERIAL):
        uv, tri = np.asarray(m.uvs, float), np.asarray(m.triangles)
        v = uv[tri][..., 1]
        sides.append(from_ac(np.asarray(m.positions, float))[tri[(v > low - 1e-4).all(axis=1) & (v < high + 1e-4).all(axis=1)]])
    tri = np.concatenate([np.zeros((0, 3, 3)), *sides])
    if not len(tri):
        return []
    near = cKDTree(tri.mean(axis=1)).query_pairs(canopies.PUMP[0], output_type="ndarray")
    count, which = connected_components(coo_matrix((np.ones(len(near)), near.T), shape=(len(tri),) * 2), directed=False)
    out = []
    for k in range(count):
        corners = np.unique(tri[which == k].reshape(-1, 3).round(2), axis=0)
        middle = (corners.min(axis=0) + corners.max(axis=0)) / 2
        along = np.linalg.eigh(np.cov((corners - middle)[:, :2].T))[1][:, -1]
        out.append((np.array([*middle[:2], corners[:, 2].min()]), along))
    return out


SIDE_STOP_M = 12.0  # from a junction's middle to the stop line of a side road that has none painted
SIDE_LANE_M = 1.7  # from the middle of a two-way side road to the middle of its lane


def junctions(work: WorkDir, scene: Scene, route) -> list[traffic_lights.Junction]:
    """The junctions with traffic lights on a track built with cycling ones: each way in, with its stop line, and its lenses.
    `route`: the road's middle and lanes (`beamng_level.Route`)."""
    lenses = []  # each mesh's slot, group and colour, and its triangles' corners: where they are, then their place in its picture
    for m in scene.meshes:
        if parts := signals._lens_parts(m.name):
            uv = np.asarray(m.uvs, float)
            uv = (uv - uv.min(axis=0)) / np.maximum(np.ptp(uv, axis=0), 1e-9)
            lenses.append((*parts, np.column_stack([from_ac(np.asarray(m.positions, float)), uv])[np.asarray(m.triangles)]))
    if not lenses:
        return []
    sites = {s["id"]: s for s in work.read_json("01_route", "signals.json")["sites"]}
    painted = {r["site"]: r for r in work.read_json("04_mesh", "signal_lines.json")["drawn"]}
    out = []
    for drawn in work.read_json("04_mesh", "signals.json")["drawn"]:
        site = sites.get(drawn.get("site"))
        if site is None or not drawn.get("vehicle_faces"):
            continue
        i = route.at_station(drawn["station_m"])
        j = traffic_lights.Junction(len(out), np.array([*route.xy[i], route.z[i]]), drawn["cycle"]["slot"])
        lines = painted.get(site["id"], {})
        group_of = {id(leg): g for leg, g in zip(site["legs"], drawn["cycle"]["groups"], strict=True)}
        for (kind, which), leg in signals.approaches(site):
            if kind == "route":
                back = which == "after"
                stop = (lines.get(which) or {}).get("stop_m") or drawn["station_m"] + (SIDE_STOP_M if back else -SIDE_STOP_M)
                place, along = route.in_lane(route.at_station(stop), back)
            else:
                out_from = np.array([np.cos(leg["heading"]), np.sin(leg["heading"])])
                along, left = -out_from, np.array([out_from[1], -out_from[0]])
                place = np.array([*(j.at[:2] + (leg.get("stop_m") or SIDE_STOP_M) * out_from
                                    + (SIDE_LANE_M if leg.get("outbound") else 0.0) * left), j.at[2]])
            j.ways_in.append(traffic_lights.WayIn(group_of[id(leg)], place, along, kind != "route"))
        out.append(j)
    for slot, group, colour, tri in lenses:
        mine = [j for j in out if j.slot == slot]
        nearest = cKDTree([j.at[:2] for j in mine]).query(tri[..., :2].mean(axis=1))[1]
        for k in np.unique(nearest):
            seen = mine[k].lenses.get((group, colour))
            mine[k].lenses[group, colour] = tri[nearest == k] if seen is None else np.concatenate([seen, tri[nearest == k]])
    return out
