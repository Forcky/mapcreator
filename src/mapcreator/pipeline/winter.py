"""Winter snow on a track (`core.snow`), laid by the track stage just before it makes the materials: the ground, roofs and
far hills above the snow line, split into meshes of their own, and what the game's script changes on them."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from mapcreator.config import Settings
from mapcreator.core import far_ground, snow, textures
from mapcreator.core.scene import Mesh, Scene
from mapcreator.pipeline import drawn_once

log = logging.getLogger(__name__)
FAR = (far_ground.NAME, far_ground.HORIZON_NAME)


@dataclass
class Winter:
    """What the script changes: each snowy material's look, the texture it's drawn over, and that one's KN5 values."""

    line: snow.Line
    looks: dict[str, snow.Look] = field(default_factory=dict)
    under: dict[str, tuple[str | None, Mapping[str, float]]] = field(default_factory=dict)  # by texture: its PNG, if any

    def write(self, settings: Settings | None, ext: Path) -> str:
        """Put the script and its textures in the extension folder. Returns the script's name."""
        folder = ext / snow.FOLDER
        folder.mkdir()
        for look in self.looks.values():
            for texture, state in sorted(set(look.drawn())):
                name = look.file(state, texture)
                if name is None or (folder / f"{name}.dds").exists():
                    continue
                (folder / f"{name}.dds").write_bytes(self._texture(settings, look, texture, state, name))
        (ext / snow.SCRIPT_FILE).write_text(snow.script(self.looks), encoding="ascii", newline="")
        return snow.SCRIPT_FILE

    def _texture(self, settings: Settings | None, look: snow.Look, texture: str, state: int, name: str) -> bytes:
        if name == snow.FULL_FILE:
            return drawn_once.kept(settings, "snow_full.dds", lambda: textures.to_dds(snow.full()))
        png, values = self.under[texture]

        def draw() -> bytes:
            if png is None:
                ground = textures.LIBRARY[texture]()
            else:
                with Image.open(png) as im:
                    ground = im.convert("RGB")
            return textures.to_dds(snow.over(ground, look.shares[state], values["ksAmbient"], values["ksDiffuse"],
                                             fine=look.shares is snow.FOREST_SHARE))

        return draw() if png is not None else drawn_once.kept(settings, f"snow_{name}.dds", draw)


def lay(line: snow.Line | None, scenes: list[Scene], values: Mapping[str, Mapping[str, float]],
        months: Mapping[str, tuple[str, ...]] | None = None) -> Winter | None:
    """Split the ground, roofs and far hills of `scenes` that lie under snow in some month into meshes with materials of
    their own. Nothing changes, and it returns None, where there's no snow line or too little is above it. `values`: the
    KN5 values of a material that brings none of its own, by its name's first word (`track_stage.MATERIAL_PROPS`).
    `months`: the texture in each month of each material whose grass follows the date (`grass_year.by_month`)."""
    if line is None or all(h is None for h in line.heights):
        return None
    h0 = scenes[0].frame.h0
    found = [(s, m) for s in scenes for m in s.meshes if m.renderable and len(m.triangles) and snow.shares(m.material) is not None]
    if not found:
        return None
    top = max(float(m.positions[:, 1].max()) for _, m in found) + h0 + 3 * snow.WANDER_M
    bands = line.bands(top)
    if not bands:
        return None
    winter = Winter(line)
    split: list[tuple[Scene, Mesh, list[Mesh]]] = []
    for s, m in found:
        parts = (snow.split_far if m.name.startswith(FAR) else snow.split_ground)(m, h0, bands)
        if parts[0] is not m:
            split.append((s, m, parts))
    area = snow.snowy_m2(p for _, _, parts in split for p in parts)
    if area < snow.MIN_M2:
        return None
    for s in scenes:
        swap = {id(m): parts for scene, m, parts in split if scene is s}
        if swap:
            s.meshes = [p for m in s.meshes for p in swap.get(id(m), (m,))]
    for _, m, parts in split:
        own = next(s for s in scenes if m.material in s.materials)  # as `_materials_and_textures` takes it
        material = own.materials[m.material]
        for p in parts:
            if p.material == m.material or p.material in winter.looks:
                continue
            own.materials[p.material] = dataclasses.replace(material, name=p.material)
            shares = snow.shares(m.material)
            look = snow.Look(material.texture, bands[int(p.material.rsplit(snow.SUFFIX)[-1])], shares,
                             "_far" if shares is snow.FOREST_SHARE else "", (months or {}).get(m.material, ()))
            winter.looks[p.material] = look
            for texture in {material.texture, *look.months}:
                winter.under[texture] = (own.textures.get(texture), material.properties or values[m.material.split("_")[0]])
    log.info("winter snow: %.2f km2 in %d materials, in midwinter half the ground white at %d m", area / 1e6,
             len(winter.looks), min(h for h in line.heights if h is not None))
    return winter
