"""One track folder from the finished tracks of a network's roads (`pipeline.network`), and its zip.

Every road's meshes are in it, each drawn only where that road is the nearest (`core.network`), in KN5s that all of its
layouts load. A layout is one of the roads, driven its own way: its start and finish, its timing gates, its cars' places,
its stage boards and its AI line. The other roads are there to drive on, whichever layout is chosen.

    <track_id>_roads.kn5         everything that's the same in every layout
    <track_id>_damp.kn5, _dry    the road where its grip differs, if any road has damp stretches (`core.damp`)
    <track_id>_<layout>.kn5      a layout's own dummies and stage boards
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely

from mapcreator.core import combined, damp, kn5, online, package, road_guide, turn_over, validate
from mapcreator.core import network as net
from mapcreator.core.scene import LocalFrame
from mapcreator.core.stage_boards import MESH_PREFIX as BOARDS
from mapcreator.pipeline import joins, mesh_stage, profile_stage, section_stage, validate_stage
from mapcreator.pipeline.network import Network, Road
from mapcreator.regions import job_region

log = logging.getLogger(__name__)

STAGE = "05_track"
SHARED = "roads"
EDGE_M = 100.0  # past everything the roads have


@dataclass
class Built:
    """A road's finished track, read back."""
    road: Road
    folder: Path
    title: str
    layouts: dict[str, Path]  # by condition ("damp", "dry", or "" where the road is the same in both): its folder
    models: dict[str, list[str]]
    shape: net.Road
    joints: list[np.ndarray]
    meshes: dict[str, list[net.Piece]] = field(default_factory=dict)  # by the KN5 they go in: SHARED, damp, dry
    boards: dict[str, list[net.Piece]] = field(default_factory=dict)  # by condition
    dummies: dict[str, list[kn5.Kn5Dummy]] = field(default_factory=dict)
    material_names: dict[str, str] = field(default_factory=dict)  # in its own files: in the joined track's
    node_names: dict[str, str] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return self.road.job.track_id


class Materials:
    """The joined track's materials and textures. Two roads' materials of one name are one where they're alike, down to
    their textures and the scripts that change them; else the later one's is given the road's name too."""

    def __init__(self) -> None:
        self.textures: dict[str, bytes] = {}
        self.materials: dict[str, kn5.Kn5Material] = {}
        self._alike: dict[str, tuple] = {}

    def texture(self, name: str, data: bytes, road: str) -> str:
        if self.textures.setdefault(name, data) == data:
            return name
        own = _with(name, road)
        if self.textures.setdefault(own, data) != data:
            raise ValueError(f"two textures called {own}")
        return own

    def add(self, mat: dict, textures: dict[str, bytes], road: str, scripted: str) -> str:
        held = {sampler: self.texture(t, textures[t], road) for sampler, t in mat["textures"].items()}
        alike = (mat["shader"], mat["blend"], mat["alpha_tested"], mat["depth"], tuple(mat["properties"].items()),
                 tuple(held.items()), scripted)
        for name in (mat["name"], f"{mat['name']}_{road}"):
            if self._alike.setdefault(name, alike) == alike:
                self.materials.setdefault(name, kn5.Kn5Material(name, mat["shader"], dict(mat["properties"]), held,
                                                                mat["blend"], bool(mat["alpha_tested"]), mat["depth"]))
                return name
        raise ValueError(f"two materials called {mat['name']} on {road}")

    def write(self, path: Path, pieces: list[net.Piece], dummies: list[kn5.Kn5Dummy]) -> None:
        used = list(dict.fromkeys(p.material for p in pieces))
        mats = [self.materials[n] for n in used]
        number = {n: i for i, n in enumerate(used)}
        names = {t for m in mats for t in m.textures.values()}
        kn5.write(path, root=path.name, textures={n: d for n, d in self.textures.items() if n in names}, materials=mats,
                  meshes=[_kn5_mesh(p, number[p.material]) for p in pieces], dummies=dummies)


def _with(name: str, road: str) -> str:
    stem, dot, suffix = name.rpartition(".")
    return f"{stem}_{road}{dot}{suffix}" if dot else f"{name}_{road}"


def _kn5_mesh(p: net.Piece, material: int) -> kn5.Kn5Mesh:
    return kn5.Kn5Mesh(p.name, material, p.pos, p.extra[:, :3], p.extra[:, 3:5], p.tri, tangents=p.extra[:, 5:8], **p.about)


def _pieces(doc: dict, material_names: dict[str, str]) -> list[net.Piece]:
    mats, pivots = doc["materials"], {n["name"]: n["matrix"][3, :3] for n in doc["nodes"] if n["class"] == 1}
    out = []
    for nd in doc["nodes"]:
        if nd["class"] != 2:
            continue
        v = nd["vertices"]
        about = {"cast_shadows": bool(nd["cast_shadows"]), "renderable": bool(nd["renderable"]), "lod_out_m": nd["lod"][1],
                 "transparent": bool(nd["transparent"]), "visible": bool(nd["visible"])}
        if nd.get("parent"):
            about["pivot"] = tuple(map(float, pivots[nd["parent"]]))
        out.append(net.Piece(nd.get("parent") or nd["name"], material_names[mats[nd["material"]]["name"]],
                             v["pos"].astype(float), np.hstack([v["normal"], v["uv"], v["tangent"]]).astype(float),
                             nd["indices"].reshape(-1, 3).astype(np.int64), about))
    return out


def shape(road: Road, frame: LocalFrame) -> tuple[net.Road, list[np.ndarray]]:
    """A road and its open side roads seen from above, and the places where it's joined to others."""
    c = road.work.arrays(profile_stage.STAGE, "centreline.npz")
    sec = road.work.arrays(section_stage.STAGE, "section.npz")

    def seen(xy) -> np.ndarray:
        xy = np.asarray(xy, float)
        return frame.to_ac(xy[:, 0], xy[:, 1], np.zeros(len(xy)))[:, [0, 2]]

    stubs = [seen(s["rows"]["xy"]) for s in mesh_stage.built_stubs(road.work, road.job) if s.get("open")]
    j = joins.load(road.work)
    joints = [s[-1] for s in stubs] + [seen([r.xy])[0] for r in (j.start, j.finish) if r is not None]
    return net.Road(seen(c["xy"]), float(max(sec["half_left"].max(), sec["half_right"].max())), stubs), joints


def _read(road: Road, frame: LocalFrame, materials: Materials) -> Built:
    folder = road.work.root / STAGE / road.job.track_id
    lists = {m.stem.removeprefix("models_"): re.findall(r"^FILE=(.+?)\s*$", m.read_text(encoding="ascii"), re.M)
             for m in sorted(folder.glob("models_*.ini"))} or {"": [f"{road.job.track_id}.kn5"]}
    ui = json.loads(next(iter(sorted((folder / "ui").rglob("ui_track.json")))).read_text(encoding="utf-8"))["name"]
    b = Built(road, folder, re.sub(r" \([^)]*\)$", "", ui), {k: folder / k if k else folder for k in lists}, lists,
              *shape(road, frame))
    scripts = {p: p.read_text(encoding="utf-8") for p in sorted((folder / "extension").glob("*.lua"))}
    docs = {f: kn5.read(folder / f) for f in dict.fromkeys(f for files in lists.values() for f in files)}
    for doc in docs.values():
        for m in doc["materials"]:
            if m["name"] not in b.material_names:
                b.material_names[m["name"]] = materials.add(m, doc["textures"], b.key, _scripted(m["name"], scripts))
    for cond, files in lists.items():
        for f in files:
            if f in docs:
                doc = docs.pop(f)
                for p in _pieces(doc, b.material_names):
                    into = (b.boards.setdefault(cond, []) if p.name.startswith(BOARDS)
                            else b.meshes.setdefault(cond if cond and len(files) > 1 and f == files[0] else SHARED, []))
                    into.append(p)
                b.dummies.setdefault(cond, []).extend(
                    kn5.Kn5Dummy(n["name"], n["matrix"]) for n in doc["nodes"][1:] if n["class"] == 1 and not n["children"])
    return b


def _scripted(material: str, scripts: dict[Path, str]) -> str:
    """What the road's track scripts do to a material: their text and their textures, where they name it."""
    told = []
    for path, text in scripts.items():
        if f"'{material}'" in text:
            folder = path.with_suffix("")
            told += [text, *(hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(folder.glob("*")))]
    return hashlib.sha256("\n".join(told).encode()).hexdigest() if told else ""


def share_out(roads: list[Built]) -> None:
    """Leaves each road's meshes only where it's the nearest road, its ground meeting the others' (`core.network`)."""
    every = [p for b in roads for ps in b.meshes.values() for p in ps]
    lo = np.min([p.xz.min(axis=0) for p in every], axis=0) - EDGE_M
    hi = np.max([p.xz.max(axis=0) for p in every], axis=0) + EDGE_M
    lands = net.territories([b.shape for b in roads], (*lo, *hi))
    road = net.paved(every, np.vstack([b.joints for b in roads]))
    ground: list[list[net.Piece]] = []  # each road's, before it's cut to its own country
    for k, b in enumerate(roads):
        line = net.border(lands[k], [g for i, g in enumerate(lands) if i != k])
        country = net.Country(lands[k], line, b.joints)
        flat = {into: [net.cut(p, country) for p in ps if p.name.startswith(net.FLAT)] for into, ps in b.meshes.items()}
        flat = {into: [(q, country.holds(q.centres()) & ~hidden) for p, _ in ps for q, hidden in (net.under(p, road),)]
                for into, ps in flat.items()}
        standing = {into: [p for p in ps if not p.name.startswith(net.FLAT)] for into, ps in b.meshes.items()}
        moved = None
        meets = net.border(lands[k], lands[:k]) if k else shapely.MultiLineString()
        whole = {into: [p for p, _ in ps] for into, ps in flat.items()}
        both = whole.get(SHARED, []) + next((ps for into, ps in whole.items() if into != SHARED), [])
        if k and not meets.is_empty:
            near = shapely.buffer(meets, 2.0, quad_segs=2)
            moved = net.Settled(b.shape, meets, net.Heights(both, near),
                                net.Heights([p for g in ground[:k] for p in g], near))
            for ps in whole.values():
                for p in ps:
                    p.pos[:, 1] += moved(p.xz)
        ground.append(both)
        out: dict[str, list[net.Piece]] = {}
        for into, ps in flat.items():
            out[into] = [q for p, keep in ps if (q := p.only(keep)) is not None]
        strips = []
        for q in out.get(SHARED, []):
            if q.name.startswith(net.GROUND) and (h := net.hems(q, country)) is not None:
                h.name = f"SEAM_{len(strips)}"
                strips.append(h)
        for into, ps in standing.items():
            out[into] = out.get(into, []) + _standing(ps, country, moved)
        out[SHARED] = out.get(SHARED, []) + strips
        b.meshes = {into: ps for into, ps in out.items() if ps}
        b.country, b.moved = country, moved
        gap = float(np.abs(moved.gap).max()) if moved is not None and len(moved.gap) else 0.0
        log.info("%s: %d meshes kept, its ground moved up to %.2f m to meet the others'", b.key,
                 sum(map(len, b.meshes.values())), gap)


def _standing(pieces: list[net.Piece], country: net.Country, moved: net.Settled | None) -> list[net.Piece]:
    long = [p for p in pieces if p.name.startswith(net.LONG)]
    whole = [p for p in pieces if not p.name.startswith(net.LONG)]
    out = []
    for p, at in [(p, p.xz) for p in long] + list(zip(whole, net.things(whole), strict=True)):
        up = moved(at) if moved is not None else np.zeros(len(at))
        keep = country.holds(at[p.tri].mean(axis=1) if p.name.startswith(net.LONG) else at[p.tri[:, 0]])
        about = dict(p.about)
        if about.get("pivot"):
            about["pivot"] = (about["pivot"][0], about["pivot"][1] + float(up[0]), about["pivot"][2])
        q = net.Piece(p.name, p.material, p.pos + np.column_stack([0 * up, up, 0 * up]), p.extra, p.tri, about).only(keep)
        if q is not None:
            out.append(q)
    return out


def _name_apart(roads: list[Built]) -> None:
    """Every road's meshes after the first's with its number, so no two in a layout share a name."""
    for k, b in enumerate(roads):
        for ps in [*b.meshes.values(), *b.boards.values()]:
            for p in ps:
                old = p.name
                p.name = old if k == 0 else f"{old}_R{k + 1}"
                b.node_names[old] = p.name


# -- the extension folder ----------------------------------------------------------------------------------------------

Section = tuple[str, list[tuple[str, str]]]


def _sections(text: str) -> list[Section]:
    out: list[Section] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("["):
            out.append((line, []))
        elif line:
            key, _, value = line.partition("=")
            out[-1][1].append((key, value))
    return out


LISTS = re.compile(r"^(\w*MATERIALS|Materials|MESHES)$")


def _merged_config(configs: list[tuple[list[Section], Built]], used: set[str]) -> list[Section]:
    """The roads' ext_config.ini as one. A section that several have in the same words is there once, for all of their
    materials; the numbered ones are numbered again; and one there can only be one of has every road's materials. `used`
    is every material and mesh name the joined track has: what was only in another road's country is left out."""
    out: list[Section] = []
    at: dict[tuple, int] = {}
    seasons: list[tuple[str, str]] = []
    lists: list[str] = []
    for sections, b in configs:
        for name, items in sections:
            names = b.node_names if name.startswith("[SHADER") else b.material_names
            items = [(k, ", ".join(n for n in dict.fromkeys(names.get(v.strip(), v.strip()) for v in val.split(","))
                                   if n in used)) if LISTS.match(k) else (k, val) for k, val in items]
            if any(LISTS.match(k) and not val for k, val in items) and re.search(r"_(\d+|\.\.\.)\]$", name):
                continue  # nothing left of what it's for
            if name == "[TREES]":
                lists.append(f"trees/{b.key}.txt")
                seasons += [(k, v) for k, v in items if k.startswith("SEASON")]
                items = [(k, v) for k, v in items if not k.startswith(("SEASON", "LIST"))]
            many = re.fullmatch(r"\[(.+)_(\d+|\.\.\.)\]", name)
            single = not many or name.startswith("[GRASS_FX_TEXTURE_GROUP")
            told = tuple(kv for kv in items if not LISTS.match(kv[0]))
            key = (name,) if single else (many[1], told)
            if key not in at:
                at[key] = len(out)
                out.append((name, list(items)))
                continue
            have = out[at[key]][1]
            held = dict(have)
            for k, v in items:
                if k not in held:
                    have.append((k, v))
                elif LISTS.match(k):
                    i = next(i for i, (n, _) in enumerate(have) if n == k)
                    have[i] = (k, ", ".join(dict.fromkeys([*have[i][1].split(", "), *v.split(", ")])))
    counts: dict[str, int] = {}
    for i, (name, items) in enumerate(out):
        many = re.fullmatch(r"\[(.+)_(\d+)\]", name)
        if many and not name.startswith("[GRASS_FX_TEXTURE_GROUP"):
            n = counts[many[1]] = counts.get(many[1], -1) + 1
            out[i] = (f"[{many[1]}_{n}]", items)
        elif name == "[TREES]":
            out[i] = (name, [(f"LIST_{n}", f) for n, f in enumerate(lists)] + items + _seasons(seasons))
    return out


def _seasons(rows: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """The trees' seasons, each kind (SEASON_AUTUMN_...) numbered again: which condition it goes by, then every tree's."""
    kinds: dict[str, list[str]] = {}
    for k, v in rows:
        have = kinds.setdefault(k.rpartition("_")[0], [])
        if v not in have:
            have.append(v)
    return [(f"{kind}_{n}", v) for kind, values in kinds.items() for n, v in enumerate(values)]


def _write_extension(roads: list[Built], ext: Path) -> None:
    pieces = [p for b in roads for ps in [*b.meshes.values(), *b.boards.values()] for p in ps]
    used = {p.material for p in pieces} | {p.name for p in pieces}
    ext.mkdir()
    configs = []
    for b in roads:
        own = b.folder / "extension"
        scripts = {}
        for path in sorted(own.glob("*.lua")):
            scripts[path.name] = _copy_script(path, ext, b)
        for folder in ("grass_fx", "trees"):
            for f in sorted((own / folder).glob("*")):
                if f.name == "trees.txt":
                    continue
                to = ext / folder / f.name
                to.parent.mkdir(exist_ok=True)
                if to.exists() and to.read_bytes() != f.read_bytes():
                    if folder == "trees":
                        raise ValueError(f"the roads' trees called {f.name} differ")
                    continue  # the grass atlas: one a track
                shutil.copyfile(f, to)
        if (own / "trees" / "trees.txt").exists():
            text = _trees((own / "trees" / "trees.txt").read_text(encoding="ascii"), b)
            package_text(ext / "trees" / f"{b.key}.txt", text)
        sections = _sections((own / "ext_config.ini").read_text(encoding="ascii"))
        configs.append(([(n, [(k, scripts.get(v, v)) if k == "SCRIPT" else (k, v) for k, v in items])
                         for n, items in sections], b))
    merged = _merged_config(configs, used)
    text = "\n\n".join("\n".join([name, *(f"{k}={v}" for k, v in items)]) for name, items in merged) + "\n"
    package_text(ext / "ext_config.ini", text)


def package_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="ascii", newline="")


def _copy_script(path: Path, ext: Path, b: Built) -> str:
    """A road's track script, with its materials' and meshes' names in the joined track and its textures' folder. Returns
    the name it's given: its own, or with the road's where another road's differs."""
    text = path.read_text(encoding="utf-8")
    names = b.material_names | b.node_names
    text = re.sub(r"'([^'\n]+)'", lambda m: f"'{names.get(m[1], m[1])}'", text)
    files = {f.name: f.read_bytes() for f in sorted(path.with_suffix("").glob("*"))}
    for name in (path.name, _with(path.name, b.key)):
        folder = ext / Path(name).stem
        own = text.replace(f"/extension/{path.stem}/", f"/extension/{folder.name}/")
        to = ext / name
        if to.exists():
            if to.read_text(encoding="utf-8") == own and files == {f.name: f.read_bytes() for f in folder.glob("*")}:
                return name
            continue
        to.write_text(own, encoding="utf-8", newline="")
        if files:
            folder.mkdir()
            for f, data in files.items():
                (folder / f).write_bytes(data)
        return name
    raise ValueError(f"two scripts called {path.name} on {b.key}")


TREE = re.compile(r"^(tree: .*?pos=)([-\d.]+), ([-\d.]+), ([-\d.]+)(;.*)$")


def _trees(text: str, b: Built) -> str:
    """A road's trees that stand in its own country, on its ground as it's been moved."""
    lines = text.splitlines()
    found = [TREE.match(line) for line in lines]
    at = [i for i, m in enumerate(found) if m]
    if not at:
        return text
    p = np.array([[float(found[i][k]) for k in (2, 3, 4)] for i in at])
    keep = b.country.holds(p[:, [0, 2]])
    y = p[:, 1] + (b.moved(p[:, [0, 2]]) if b.moved is not None else 0.0)
    drop = {i for i, ok in zip(at, keep) if not ok}
    for i, h in zip(at, y):
        m = found[i]
        lines[i] = f"{m[1]}{m[2]}, {h:.2f}, {m[4]}{m[5]}"
    return "\n".join(line for i, line in enumerate(lines) if i not in drop) + "\n"


# -- the folder --------------------------------------------------------------------------------------------------------

def _surfaces(texts: Iterable[str]) -> str:
    """The roads' surfaces.ini as one, each surface once."""
    out: dict[str, list[tuple[str, str]]] = {}
    for text in texts:
        for _, items in _sections(text):
            out.setdefault(dict(items)["KEY"], items)
    return package.ini([(f"SURFACE_{i}", dict(items)) for i, items in enumerate(out.values())])


def _attribution(roads: list[Built], title: str) -> str:
    """Each road's ATTRIBUTION.txt in one: every source once, then the notes, a later road's only where they're new."""
    sources, notes, seen = [], [], set()
    for b in roads:
        text = (b.folder / "ATTRIBUTION.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
        blocks = [block.split("\n") for block in text.strip().split("\n\n")][1:]  # less its title
        first = True
        for block in blocks:
            sources += [x for x in block if x.startswith("- ") and x not in sources]
            block = [x for x in block if not x.startswith("- ") and x != "Data sources:"]
            i = next((i for i, x in enumerate(block) if x.startswith(road_guide.FILE)), None)
            if i is not None:  # there's none of the joined track yet
                block = block[:i] + block[i + 2:]
            if all(x in seen for x in block):
                continue
            if first and notes:
                notes.append(f"For {b.title}:")
            first = False
            notes.append("\n".join(block))
            seen.update(block)
    return "\n\n".join([f"{title}: Assetto Corsa track generated by mapcreator.", "Data sources:\n" + "\n".join(sources),
                        *notes]) + "\n"


def _geojson(roads: list[Built], name: str) -> dict | None:
    out: dict | None = None
    for b in roads:
        path = b.folder / name
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        if out is None:
            out = doc
            have = {json.dumps(f, sort_keys=True) for f in doc["features"]}
            continue
        for k, v in doc.items():
            if isinstance(v, dict):
                out[k] = v | out.get(k, {})
        for f in doc["features"]:
            key = json.dumps(f, sort_keys=True)
            if key not in have:
                have.add(key)
                out["features"].append(f)
    return out


def join(network: Network, roads: list[Road], out: Path) -> dict:
    """The joined track in `out`/<track_id>, and its zip beside it."""
    frame = joins.load(roads[0].work).frame
    right = job_region(roads[0].job.waypoints).mirrored
    materials = Materials()
    built = [_read(r, frame, materials) for r in roads]
    share_out(built)
    _name_apart(built)
    tid = network.track_id
    folder = out / tid
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    title = f"{built[0].title} and {len(built) - 1} joined road{'s' if len(built) > 2 else ''}"
    conditions = [c for c in (damp.DAMP, damp.DRY_ROAD) if any(c in b.layouts for b in built)] or [""]
    shared = [p for b in built for p in b.meshes.get(SHARED, [])]
    files = {}
    materials.write(folder / f"{tid}_{SHARED}.kn5", shared, [])
    for cond in conditions:
        own = [p for b in built for p in b.meshes.get(cond, [])]
        files[cond] = [f"{tid}_{SHARED}.kn5"]
        if own:
            files[cond].append(f"{tid}_{cond}.kn5")
            materials.write(folder / files[cond][-1], own, [])
    hosts, summary = [], {"title": title, "layouts": {}}
    lines = [b.shape.line for b in built]
    names = [b.title for b in built]
    for cond in conditions:
        for b in built:
            mine = cond if cond in b.layouts else next(iter(b.layouts))
            key = b.key if cond != damp.DRY_ROAD else f"{b.key}_{damp.DRY_ROAD}"
            own = folder / key
            for sub in ("data", "ai"):
                shutil.copytree(b.layouts[mine] / sub, own / sub)
            package_text(own / "data" / "surfaces.ini", _surfaces(
                ((o.layouts[cond if cond in o.layouts else next(iter(o.layouts))] / "data" / "surfaces.ini")
                 .read_text(encoding="ascii") for o in (b, *(o for o in built if o is not b)))))
            image, text = package.map_files(b.shape.line, others=[x for x in lines if x is not b.shape.line])
            image.save(own / "map.png")
            package_text(own / "data" / "map.ini", text)
            file = f"{tid}_{key}.kn5"
            materials.write(folder / file, b.boards.get(mine) or [_speck(b)], b.dummies[mine])
            package_text(folder / f"models_{key}.ini", package.models_ini([file, *files[cond]]))
            ui, to = b.folder / "ui" / mine if mine else b.folder / "ui", folder / "ui" / key
            shutil.copytree(ui, to)
            meta = json.loads((ui / "ui_track.json").read_text(encoding="utf-8"))
            others = ", ".join(n for o, n in zip(built, names) if o is not b)
            meta["name"] = f"{title}: {b.title}" + (f" ({cond})" if cond else "")
            meta["description"] = (f"One of {len(built)} joined roads, all of them open to drive on, with {others}. "
                                   f"Timing and AI cars keep to {b.title}. " + meta["description"])
            meta.pop("priority", None)
            if not hosts:
                meta["priority"] = 1
            (to / "ui_track.json").write_text(json.dumps(meta, indent=2), encoding="ascii")
            hosts.append(online.Host(meta["name"], key, int(meta["pitboxes"])))
            summary["layouts"][key] = {"name": b.title + (f" ({cond})" if cond else ""), "length_m": _length_m(b.shape.line)}
    _write_extension(built, folder / "extension")
    (folder / online.FILE).write_text(online.notes(title, tid, hosts, right=right), encoding="utf-8", newline="")
    (folder / "ATTRIBUTION.txt").write_text(_attribution(built, title), encoding="utf-8")
    for name in ("centreline.geojson", combined.FILE, "power.geojson"):
        doc = _geojson(built, name)
        if doc is not None:
            (folder / name).write_text(json.dumps(doc), encoding="utf-8")
    if right:
        turn_over.track(folder)
    path = out / f"{tid}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out).as_posix())
    summary["length_m"] = round(sum(_length_m(x) for x in lines), 1)
    summary["zip_mb"] = round(path.stat().st_size / 1e6, 1)
    summary["kn5_mb"] = round(sum(p.stat().st_size for p in folder.glob("*.kn5")) / 1e6, 1)
    return summary


def _length_m(line: np.ndarray) -> float:
    return round(float(np.hypot(*np.diff(line, axis=0).T).sum()), 1)


def check(network: Network, roads: list[Road], out: Path) -> int:
    """The validator's checks of the joined track, with every road's junctions, rings and bridges as they were planned.
    Returns how many passed; one that fails is raised, as a single road's is. Writes report.json beside the track."""
    of = [(r.job, r.work) for r in roads]
    rings = [validate_stage.roundabout_checks(*a) for a in of]
    radius = {r.job.track_id: found.get("main") or found.get("forward") for r in roads
              if (found := validate_stage.road_radius(r.job, r.work))}
    with turn_over.as_built(out / network.track_id, job_region(roads[0].job.waypoints).mirrored) as folder:
        rep = validate.track_folder(
            folder, allow_tight_bends=any(r.job.allow_tight_bends for r in roads),
            road_radius={k: v for k, v in radius.items() if v is not None},
            junctions=[j for a in of for j in validate_stage.junction_checks(*a) + validate_stage.ramp_checks(*a)]
            + [e for _, exits in rings for e in exits],
            roundabouts=[c for found, _ in rings for c in found],
            bridges=[b for r in roads for b in validate_stage.bridge_checks(r.work) or []])
    (out / "report.json").write_text(json.dumps({"ok": rep.ok, "passed": rep.passed, "failed": rep.failed,
                                                 "route_failed": rep.route_failed, "warnings": rep.warnings}, indent=2),
                                     encoding="utf-8")
    if rep.failed or rep.route_failed:
        raise validate_stage.ValidationFailed("; ".join(rep.failed + rep.route_failed))
    return len(rep.passed)


def _speck(b: Built) -> net.Piece:
    """A triangle under the road, for a layout with no stage board: a KN5 with no mesh has never been tried in the game."""
    p = next(p for p in b.meshes[SHARED] if p.name.startswith("1GRASS"))
    q = p.only(np.arange(len(p.tri)) == 0)
    return net.Piece("LAYOUT_SPECK", q.material, q.pos - [0.0, 5.0, 0.0], q.extra, q.tri, {**q.about})
