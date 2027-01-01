"""The files of a BeamNG.drive level, written from its public documentation (documentation.beamng.com, read December
2026): the terrain block (`.ter`, version 9), Collada shapes, one-object-a-line item files and materials.

What the documentation leaves open is marked "not confirmed in the game" (`docs/beamng.md` lists them).
"""

from __future__ import annotations

import io
import itertools
import json
import struct
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from PIL import Image

from mapcreator.core.beamng import persistent_id

TER_VERSION = 9
HOLE = 255  # a terrain square with no ground
HEIGHT_STEPS = 65536  # a stored height is this many parts of the terrain's `maxHeight`
MAX_MESH_VERTICES = 60_000
COLLADA = "http://www.collada.org/2005/11/COLLADASchema"


# -- terrain -------------------------------------------------------------------------

def ter(heights: np.ndarray, layers: np.ndarray, materials: Sequence[str]) -> bytes:
    """The terrain file. `heights` (u16) and `layers` (u8, an index into `materials`) are square, a power of two a side,
    their first row the south edge and first column the west. Each name goes after its length in one byte."""
    size = len(heights)
    if heights.shape != (size, size) or layers.shape != heights.shape or size & (size - 1) or not size:
        raise ValueError(f"terrain must be a power of two square, not {heights.shape} and {layers.shape}")
    if layers.max(initial=0, where=layers != HOLE) >= len(materials):
        raise ValueError("terrain layer without a material")
    names = [m.encode("ascii") for m in materials]
    if any(not 0 < len(n) < 255 for n in names):
        raise ValueError("terrain material name too long")
    return b"".join([struct.pack("<BI", TER_VERSION, size), heights.astype("<u2").tobytes(), layers.astype("u1").tobytes(),
                     struct.pack("<I", len(names)), *(bytes([len(n)]) + n for n in names)])


def read_ter(data: bytes) -> tuple[np.ndarray, np.ndarray, list[str]]:
    version, size = struct.unpack_from("<BI", data)
    if version != TER_VERSION:
        raise ValueError(f"terrain version {version}")
    n, at = size * size, 5
    heights = np.frombuffer(data, "<u2", n, at).reshape(size, size)
    layers = np.frombuffer(data, "u1", n, at + 2 * n).reshape(size, size)
    at += 3 * n
    count, = struct.unpack_from("<I", data, at)
    at += 4
    names = []
    for _ in range(count):
        names.append(data[at + 1:at + 1 + data[at]].decode("ascii"))
        at += 1 + data[at]
    if at != len(data):
        raise ValueError(f"{len(data) - at} bytes left over in the terrain file")
    return heights, layers, names


def ter_json(level: str, datafile: str, size: int, materials: Sequence[str]) -> dict:
    """What goes beside the terrain file, and says how to read it."""
    return {"version": TER_VERSION, "datafile": f"/levels/{level}/{datafile}", "size": size,
            "binaryFormat": "version(char), size(unsigned int), heightMap(heightMapSize * heightMapItemSize), "
                            "layerMap(layerMapSize * layerMapItemSize), materialNames",
            "heightMapSize": size * size, "heightMapItemSize": 2, "layerMapSize": size * size, "layerMapItemSize": 1,
            "materials": list(materials)}


# -- shapes --------------------------------------------------------------------------

@dataclass
class Part:
    """One material's triangles, in level axes round the shape's own origin, wound counter-clockwise seen from the side
    their normals face. `uv` as ours are, v down from the top of the picture."""
    material: str
    pos: np.ndarray
    nrm: np.ndarray
    uv: np.ndarray
    tri: np.ndarray
    rgb: np.ndarray | None = None  # a colour a point, 0 to 1: how the game's wind moves a tree (`plants.sway`)


def _rows(a: np.ndarray, fmt: str) -> str:
    a = (np.asarray(a, float) + 0.0).ravel()  # no "-0.000"
    out = []
    for at in range(0, len(a), 30_000):  # one format for many numbers is five times as fast as one each
        some = a[at:at + 30_000].tolist()
        out.append(" ".join([fmt] * len(some)) % tuple(some))
    return " ".join(out)


def _source(name: str, a: np.ndarray, params: str, fmt: str) -> str:
    n, w = a.shape
    return (f'<source id="{name}"><float_array id="{name}-a" count="{n * w}">{_rows(a, fmt)}</float_array><technique_common>'
            f'<accessor source="#{name}-a" count="{n}" stride="{w}">'
            + "".join(f'<param name="{p}" type="float"/>' for p in params) + "</accessor></technique_common></source>")


def boxes(material: str, sizes: Sequence[tuple[Sequence[float], Sequence[float]]]) -> Part:
    """Plain boxes as one part, each by its middle and its size."""
    pos, nrm, tri = [], [], []
    for middle, size in sizes:
        for axis, sign in itertools.product(range(3), (1, -1)):
            n, u = np.eye(3)[axis] * sign, np.eye(3)[(axis + 1) % 3]
            v = np.cross(n, u)
            tri += [np.array([[0, 1, 2], [0, 2, 3]]) + 4 * len(pos)]
            pos.append(np.asarray(middle, float) + np.array([n - u - v, n + u - v, n + u + v, n - u + v]) * np.asarray(size, float) / 2)
            nrm.append(np.tile(n, (4, 1)))
    return Part(material, np.concatenate(pos), np.concatenate(nrm), np.tile([[0.0, 0], [1, 0], [1, 1], [0, 1]], (len(pos), 1)), np.concatenate(tri))


def split(part: Part, most: int = MAX_MESH_VERTICES) -> list[Part]:
    """The part in pieces of at most `most` vertices, each with only the vertices it uses."""
    out, rest = [], np.asarray(part.tri)
    while len(rest):
        take = len(rest)
        while True:
            used, tri = np.unique(rest[:take], return_inverse=True)
            if len(used) <= most:
                break
            take = max(1, int(take * most / len(used) * 0.98))
        out.append(Part(part.material, part.pos[used], part.nrm[used], part.uv[used], tri.reshape(-1, 3),
                        part.rgb[used] if part.rgb is not None else None))
        rest = rest[take:]
    return out


def dae(details: Sequence[tuple[int, Sequence[Part]]], collision: Part | None = None, billboard_px: int = 0) -> str:
    """A Collada shape. `details`: its levels of detail as (the least height in pixels on screen it's drawn at, parts),
    densest first. `collision`: a mesh that's felt and not seen. `billboard_px`: below the last detail, the game draws a
    picture it takes of the shape itself, down to this many pixels."""
    geometry, nodes, materials = [], [], {}
    pieces = [(f"d{i}_{j}_a{px}", p) for i, (px, parts) in enumerate(details)
              for j, p in enumerate(q for part in parts for q in split(part))]
    if collision is not None:
        pieces.append(("Colmesh-1", collision))
    for i, (name, p) in enumerate(pieces):
        m = materials.setdefault(p.material, f"m{len(materials)}")
        uv = np.column_stack([p.uv[:, 0], 1.0 - p.uv[:, 1]])  # Collada's v goes up
        index = " ".join(map(str, np.asarray(p.tri).ravel().tolist()))
        geometry.append(
            f'<geometry id="g{i}" name="{name}"><mesh>' + _source(f"g{i}-p", p.pos, "XYZ", "%.3f")
            + _source(f"g{i}-n", p.nrm, "XYZ", "%.3f") + _source(f"g{i}-t", uv, "ST", "%.4f")
            + (_source(f"g{i}-c", p.rgb, "RGB", "%.2f") if p.rgb is not None else "")
            + f'<vertices id="g{i}-v"><input semantic="POSITION" source="#g{i}-p"/></vertices>'
            f'<triangles material="{m}" count="{len(p.tri)}"><input semantic="VERTEX" source="#g{i}-v" offset="0"/>'
            f'<input semantic="NORMAL" source="#g{i}-n" offset="0"/>'
            f'<input semantic="TEXCOORD" source="#g{i}-t" offset="0" set="0"/>'
            + (f'<input semantic="COLOR" source="#g{i}-c" offset="0" set="0"/>' if p.rgb is not None else "")
            + f"<p>{index}</p></triangles></mesh></geometry>")
        nodes.append(f'<node id="{name}" name="{name}" type="NODE"><instance_geometry url="#g{i}"><bind_material>'
                     f'<technique_common><instance_material symbol="{m}" target="#{p.material}"/></technique_common>'
                     "</bind_material></instance_geometry></node>")
    picture = f"bb_autobillboard{billboard_px}"
    picture = f'<node id="{picture}" name="{picture}" type="NODE"/>' if billboard_px else ""
    effects = "".join(f'<effect id="{n}-e"><profile_COMMON><technique sid="common"><lambert/></technique></profile_COMMON></effect>'
                      for n in materials)
    mats = "".join(f'<material id="{n}" name="{n}"><instance_effect url="#{n}-e"/></material>' for n in materials)
    return (f'<?xml version="1.0" encoding="utf-8"?>\n<COLLADA xmlns="{COLLADA}" version="1.4.1"><asset>'
            '<created>2026-01-01T00:00:00Z</created><modified>2026-01-01T00:00:00Z</modified>'
            '<unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>'
            f"<library_effects>{effects}</library_effects><library_materials>{mats}</library_materials>"
            f'<library_geometries>{"\n".join(geometry)}</library_geometries>'
            '<library_visual_scenes><visual_scene id="scene" name="scene"><node id="base00" name="base00" type="NODE">'
            f'{picture}<node id="start01" name="start01" type="NODE">{"".join(nodes)}</node></node></visual_scene>'
            '</library_visual_scenes><scene><instance_visual_scene url="#scene"/></scene></COLLADA>\n')


def read_dae(text: str) -> dict[str, Part]:
    """The meshes of a shape this module wrote, by node name, `uv` turned back to ours."""
    root = ElementTree.fromstring(text)
    at = f"{{{COLLADA}}}"
    out = {}
    meshes = {g.get("id"): g.find(f"{at}mesh") for g in root.iter(f"{at}geometry")}
    for node in root.iter(f"{at}node"):
        use = node.find(f"{at}instance_geometry")
        if use is None:
            continue
        mesh = meshes[use.get("url")[1:]]
        pos, nrm, uv, *rgb = (np.array(a.text.split(), float) for a in mesh.iter(f"{at}float_array"))
        uv = uv.reshape(-1, 2)
        tri = np.array(mesh.find(f"{at}triangles/{at}p").text.split(), int).reshape(-1, 3)
        out[node.get("name")] = Part(next(use.iter(f"{at}instance_material")).get("target")[1:], pos.reshape(-1, 3),
                                     nrm.reshape(-1, 3), np.column_stack([uv[:, 0], 1.0 - uv[:, 1]]), tri,
                                     rgb[0].reshape(-1, 3) if rgb else None)
    return out


# -- items and materials ---------------------------------------------------------------

def as_json(doc, **how) -> str:
    """`doc` as the game can read it: a letter such as ß is written itself. Python would write \\u00df, and the game drops
    the stroke and shows "Strau00dfe"."""
    return json.dumps(doc, ensure_ascii=False, **how)


def lines(objects: Iterable[dict]) -> str:
    """An item file: one JSON object a line."""
    return "".join(as_json(o, separators=(",", ":")) + "\n" for o in objects)


def rounded(values, digits: int = 3) -> list[float]:
    return [round(float(v), digits) + 0.0 for v in np.asarray(values, float).ravel()]


def _matrix(x_to, y_to) -> list[float]:
    """A `rotationMatrix`: where an object's own x, y and z axes point, one after the other (column by column)."""
    return rounded([*x_to, 0, *y_to, 0, 0, 0, 1], 6)


DOWN = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0]  # the `rotationMatrix` of a spot light shining straight down, its own +y


def facing(direction) -> list[float]:
    """The `rotationMatrix` of a start whose car faces `direction`, level: a car's front is its own -y."""
    x, y = np.asarray(direction, float)[:2] / np.hypot(*np.asarray(direction, float)[:2])
    return _matrix((-y, x), (-x, -y))


def turned(degrees: float) -> list[float]:
    """The `rotationMatrix` of a turn about the vertical, counter-clockwise seen from above."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return _matrix((c, s), (-s, c))


# What a `DecalRoad` is made of, as in the game's own levels. A solid one covers bits of the lines on it where the ground is bumpy.
LAID = {"translucent": True, "translucentBlendOp": "LerpAlpha", "translucentZWrite": True}


def material(name: str, colour: str, *, opacity: str = "", normal: str = "", roughness: float = 0.9,
             alpha_ref: int = 0, blend: bool = False, both_sides: bool = False, ground: str = "",
             leaf: bool = False, retro: bool = False, shiny: bool = False) -> dict:
    """A mesh or decal material. `colour`, `opacity` and `normal` are texture paths; `alpha_ref` (1 to 255) cuts the
    opacity out there, `blend` fades by it, and its shine too unless it's `shiny`, as water and glass are, which shine however
    clear they are. `ground`: how it feels under a tyre, one of the game's own ground models.
    `leaf`: light comes through it. Without that, grass seen against the sun is nearly black. `retro`: it sends headlights
    back to where they came from, as a road sign does."""
    stage = {"baseColorMap": colour, "roughnessFactor": roughness, "metallicFactor": 0.0}
    if opacity:
        stage["opacityMap"] = opacity
    if normal:
        stage["normalMap"] = normal
    if retro:
        stage["retroreflectivity"] = 1.0
    out = {"name": name, "mapTo": name, "class": "Material", "persistentId": persistent_id("material", name),
           "version": 1.5, "Stages": [stage, {}, {}, {}]}
    if alpha_ref:
        out |= {"alphaTest": True, "alphaRef": alpha_ref}
    if blend:
        out |= {"translucent": True, "translucentBlendOp": "PreMulAlpha" if shiny else "LerpAlpha", "translucentZWrite": False}
    if both_sides:
        out |= {"doubleSided": True, "invertBackFaceNormals": True}  # or its back is lit as its front is
    if leaf:
        out |= {"subSurface": True, "subSurfaceIntensity": 1.0}
    if ground:
        out["groundType"] = ground
    return out


def lamp_material(name: str, colour, nits: float) -> dict:
    """What a lamp's lens is made of: `colour` by day. At night the game gives each lamp's own object the colour of its light
    (`instanceColor`), and it glows that brightly."""
    stage = {"baseColorFactor": [*colour, 1], "roughnessFactor": 0.5, "metallicFactor": 0.0, "emissive": True, "emissiveFactor": [1, 1, 1],
             "emissiveIntensityNits": nits, "instanceEmissive": True}
    return {"name": name, "mapTo": name, "class": "Material", "persistentId": persistent_id("material", name), "version": 1.5,
            "castShadows": False, "Stages": [stage, {}, {}, {}]}


INSTANCE_COLOURS = ("instanceColor", "instanceColor1", "instanceColor2")


def signal_material(name: str, colours: str, palette: str, nits: float) -> dict:
    """What a set of traffic lights' lenses is made of, `colours` and `palette` being pictures: each lens's colour when it's lit,
    and which of the object's own colours (`INSTANCE_COLOURS`) lights it, by how red, green or blue the palette is there. The
    game sets those to black or white as the lights change, and a lens is black while it's off."""
    stage = {"baseColorMap": colours, "emissiveMap": colours, "colorPaletteMap": palette,
             "roughnessFactor": 0.5, "metallicFactor": 0.0, "emissive": True, "emissiveFactor": [1, 1, 1],
             "emissiveIntensityNits": nits, "instanceDiffuse": True, "instanceEmissive": True}
    return {"name": name, "mapTo": name, "class": "Material", "persistentId": persistent_id("material", name), "version": 1.5,
            "castShadows": False, "Stages": [stage, {}, {}, {}]}


# How far off (m) a terrain material's middle and fine layers fade in and out, and how strong they are near and far.
MACRO_DISTANCES, DETAIL_DISTANCES = (0, 10, 150, 1200), (0, 0, 30, 80)
MACRO_TILE_M, DETAIL_TILE_M = 90.0, 3.0


def _called(name: str) -> dict:
    """What a terrain material is known by."""
    return {"internalName": name, "name": f"{name}-{persistent_id('terrain', name)}", "persistentId": persistent_id("terrain", name)}


def terrain_material_as(made: dict, name: str) -> dict:
    """The same terrain material again, under another name."""
    return made | _called(name)


def terrain_material(name: str, ground: str, textures: dict[str, str], tile_m: float) -> dict:
    """A terrain material. `textures`: "colour" (its own) and the shared "grey_macro", "grey_detail", "normal",
    "normal_macro", "normal_detail", "rough", "white" and "half". All fifteen slots must be filled."""
    out = {"class": "TerrainMaterial", **_called(name), "groundmodelName": ground,
           "macroDistances": list(MACRO_DISTANCES), "detailDistances": list(DETAIL_DISTANCES),
           "macroDistAtten": [0, 1], "detailDistAtten": [1, 0]}
    slots = {"baseColor": ("colour", "grey_macro", "grey_detail", (0.1, 0.25), (0.2, 0.0)),
             "normal": ("normal", "normal_macro", "normal_detail", (0.2, 0.5), (0.5, 0.0)),
             "roughness": ("rough", "half", "half", (0.0, 0.0), (0.0, 0.0)),
             "ao": ("white", "white", "white", None, None),
             "height": ("half", "half", "half", (0.0, 0.0), (0.0, 0.0))}
    for slot, (base, macro, detail, macro_s, detail_s) in slots.items():
        for layer, tex, size in (("Base", base, tile_m), ("Macro", macro, MACRO_TILE_M), ("Detail", detail, DETAIL_TILE_M)):
            out[f"{slot}{layer}Tex"], out[f"{slot}{layer}TexSize"] = textures[tex], size
        if macro_s is not None:
            out[f"{slot}MacroStrength"], out[f"{slot}DetailStrength"] = list(macro_s), list(detail_s)
    return out


def materials_json(materials: Iterable[dict]) -> str:
    return as_json({m["name"]: m for m in materials}, indent=1) + "\n"


# -- pictures ------------------------------------------------------------------------

def power_of_two(im: Image.Image, least: int = 16) -> Image.Image:
    size = tuple(max(least, 2 ** round(np.log2(s))) for s in im.size)
    return im if size == im.size else im.resize(size, Image.Resampling.LANCZOS)


def png(im: Image.Image) -> bytes:
    out = io.BytesIO()
    im.save(out, "PNG")
    return out.getvalue()


def jpeg(im: Image.Image) -> bytes:
    out = io.BytesIO()
    im.save(out, "JPEG", quality=88)
    return out.getvalue()


def write(path: Path, data: str | bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
