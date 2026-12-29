"""Our own tree models as BeamNG.drive forest items, and our grass pieces as its ground cover."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from PIL import Image

from mapcreator.core import grass, grassfx, sprites, street_models, treefx
from mapcreator.core.beamng import billboards, formats, from_ac

# The least height on screen, in pixels, each of a model's three details is drawn at: about where Tree FX changes them on
# a screen 1080 pixels high (at a third, two thirds and the whole of ten tree heights), but the last held for longer.
# Below that the game draws its own picture of the tree, down to the last figure.
DETAIL_PX, BILLBOARD_PX = (260, 120, 40), 6
TRUNK_SIDES, TRUNK_HIGH_M = 8, 4.0
FLUTTER = (0.3, 0.7)  # how much a leaf trembles near the trunk and at the end of a branch, of the most it can (`detailAmp`)
# Our pictures of the trees' materials, and how much of a leaf's edge is cut out (`sprites.SOLID_ALPHA`).
PICTURES = {"bark": lambda: sprites.bark_atlas()[0], "leaves": sprites.leaf_sprays, "fronds": sprites.frond,
            "shrubs": sprites.shrub_sprays, "bush": sprites.bush_sprays, "street": street_models.atlas}
CUT_OUT = tuple(m for m in PICTURES if m != "bark")


def trunk(model: treefx.TreeModel, material: str) -> formats.Part | None:
    """The part of a tree that stops a car: an eight-sided post as wide as its trunk. None for a bush."""
    if model.name in treefx.SHRUBS:
        return None
    r = max(treefx.trunk_radius(model), 0.05)
    a = np.arange(TRUNK_SIDES) * 2 * np.pi / TRUNK_SIDES
    out = np.column_stack([np.cos(a), np.sin(a), np.zeros(TRUNK_SIDES)])
    high = min(TRUNK_HIGH_M, model.box[0] * 0.6)
    pos = np.vstack([out * r + (0, 0, -0.5), out * r + (0, 0, high)])
    i, j = np.arange(TRUNK_SIDES), (np.arange(TRUNK_SIDES) + 1) % TRUNK_SIDES
    n = TRUNK_SIDES
    side = np.vstack([np.column_stack([i, j, j + n]), np.column_stack([i, j + n, i + n])])
    cap = np.column_stack([np.full(n - 2, n), n + 1 + i[:n - 2], n + 2 + i[:n - 2]])
    return formats.Part(material, pos, np.vstack([out, out]), np.zeros((2 * n, 2)), np.vstack([side, cap]))


def sway(pos: np.ndarray, reach: float, leaf: bool) -> np.ndarray:
    """How the wind moves each point of a tree, as the colour the game reads it from: red is how far its branch lifts and drops
    there, none at the trunk and all of it at the end, green sets when, so that one side of the tree isn't in step with the
    next, and blue is how much a leaf trembles. All change smoothly over the tree, so leaves stay together. Wood is black, as
    on the game's own trees: only the whole trunk's bend moves it."""
    if not leaf:
        return np.zeros((len(pos), 3))
    out = np.hypot(pos[:, 0], pos[:, 1])
    green = 0.5 + 0.5 * np.sin(2 * np.arctan2(pos[:, 1], pos[:, 0]) + 3 * pos[:, 2] / reach)
    along = np.clip((out - 0.1 * reach) / (0.9 * reach), 0, 1)
    return np.column_stack([along, green, np.interp(along, (0, 1), FLUTTER)])


def shape(model: treefx.TreeModel, materials: dict[str, str]) -> str:
    """A tree's Collada file. `materials`: what each of the model's materials is called in the level."""
    written = treefx.written(model)
    reach = max(np.hypot(g.pos[:, 0], g.pos[:, 2]).max() for g in written[0].values() if len(g.pos))
    details = [(px, [formats.Part(materials[m], from_ac(g.pos), from_ac(g.nrm), g.uv, g.tri,
                                  sway(from_ac(g.pos), reach, m in CUT_OUT)) for m, g in lod.items() if len(g.tri)])
               for px, lod in zip(DETAIL_PX, written, strict=True)]
    return formats.dae(details, trunk(model, materials["bark"] if "bark" in materials else next(iter(materials.values()))),
                       BILLBOARD_PX)


def far_pictures(model: treefx.TreeModel, pictures: Mapping[str, Image.Image]) -> dict[str, bytes]:
    """The files beside a tree's own that the game draws it from where it's far off, by their ending. `pictures`: of the
    model's materials, as the level has them. Without these it takes its own, badly (`billboards`)."""
    details = [[formats.Part(m, from_ac(g.pos), from_ac(g.nrm), g.uv, g.tri) for m, g in lod.items() if len(g.tri)]
               for lod in treefx.written(model)]
    pos = np.concatenate([p.pos for d in details for p in d])
    return billboards.files(details[0], pictures, pos.min(axis=0), pos.max(axis=0))


def definition(name: str, shape_file: str, model: treefx.TreeModel) -> dict:
    """What the forest knows of one kind of tree. The wind moves it by the colours on its points (`sway`), about as much as the
    game's own trees of its height: a tall one's trunk bends less for each metre than a bush."""
    tall = min(model.box[0] / 20.0, 1.0)
    return {"name": name, "class": "TSForestItemData", "internalName": name, "shapeFile": shape_file,
            "collidable": model.name not in treefx.SHRUBS, "radius": round(max(treefx.trunk_radius(model), 0.1), 2),
            "snapRotationToTerrain": False, "windScale": 0.5, "trunkBendScale": round(0.05 - 0.03 * tall, 3), "branchAmp": 0.1,
            "detailAmp": 0.2, "detailFreq": 0.5, "mass": 10, "rigidity": 10, "tightnessCoefficient": 1, "dampingCoefficient": 0.2}


# How tall each piece of the grass atlas stands (m), least and most: ours, for the plants they're drawn from.
PIECE_M = {"base": (0.12, 0.3), "poa": (0.4, 0.75), "poa_2": (0.4, 0.75), "themeda": (0.4, 0.7), "rank": (0.4, 0.8),
           "bracken": (0.5, 0.9), "bracken_brown": (0.5, 0.9), "rushes": (0.6, 1.0), "sedge": (0.4, 0.7)}
OTHER_PIECE_M = (0.4, 0.8)
BASE_PIECES = 4  # of the eight clumps of fine blades: the game takes eight kinds of plant in a cover
MOST_KINDS = 8
COVER_RADIUS_M, COVER_ELEMENTS = 70.0, 400_000
THINNED = {"bracken": 0.3, "bracken_brown": 0.3}  # of what the ordinary track has: a whole plant to a picture


def tinted(atlas: Image.Image, ground: np.ndarray) -> Image.Image:
    """The grass atlas coloured for one ground. Its leaves are drawn as shades of green alone, for a game that takes their
    colour from the ground under them; here that's done once, from the ground picture's mean colour (`ground`, 0 to 255).
    What has a colour of its own keeps it."""
    a = np.asarray(atlas, np.float32)
    shade = a[..., 1:2] / 215.0
    leaf = a[..., [0, 2]].max(axis=-1, keepdims=True) < grassfx.LEAF_SHARE * a[..., 1:2]
    rgb = np.where(leaf, np.clip(shade * ground * 1.1, 0, 255), a[..., :3])
    return Image.fromarray(np.concatenate([rgb, a[..., 3:]], axis=-1).round().astype(np.uint8), "RGBA")


def cover(name: str, layer: str, material: str, ground: grass.GroundClass, look: grass.Look) -> dict | None:
    """The ground cover over one terrain material, or None where no grass grows."""
    config, weight = look.config(ground)
    if config is None:
        return None
    pieces = [(p, 1.0) for p in grassfx.BASE[:BASE_PIECES]]
    settings = look.configurations.get(config, {})
    for i, group in enumerate(look.groups):
        chance = float(settings.get(f"TEXTURE_GROUP_{i}_CHANCE", 0)) * weight
        if chance and group:
            pieces += [(p, 0.6 * chance * (1.0 if c is None else c) / len(group) * THINNED.get(p.name, 1.0))
                       for p, c, _ in group]
    pieces = sorted(pieces, key=lambda p: -p[1])[:MOST_KINDS]
    width, height = grassfx.SIZE
    boxes = [p.pixels() for p, _ in pieces]
    sizes = [PIECE_M["base"] if p.name.startswith("base_") else PIECE_M.get(p.name, OTHER_PIECE_M) for p, _ in pieces]
    kinds = [{"layer": layer, "billboardUVs": [x / width, y / height, w / width, h / height], "probability": round(chance, 3),
              "sizeMin": least, "sizeMax": most, "sizeExponent": 1, "windScale": 0.3, "maxSlope": 45, "minClumpCount": 2,
              "maxClumpCount": 6, "clumpExponent": 1, "clumpRadius": 0.8}
             for (_, chance), (x, y, w, h), (least, most) in zip(pieces, boxes, sizes, strict=True)]
    return {"class": "GroundCover", "name": name, "position": [0, 0, 0], "material": material, "radius": COVER_RADIUS_M,
            "dissolveRadius": COVER_RADIUS_M * 0.6, "gridSize": 7, "maxElements": COVER_ELEMENTS, "seed": 7, "zOffset": -0.02,
            "windGustLength": 20, "windGustFrequency": 0.2, "windGustStrength": 0.1, "windTurbulenceFrequency": 1,
            "windTurbulenceStrength": 0.05, "Types": kinds}
