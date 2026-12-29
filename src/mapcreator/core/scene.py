"""A neutral 3D scene: meshes, materials and dummies in AC axes, before KN5 encoding.

AC axes: Y up, metres. Region coordinates (easting, northing, height) map to
x = E - E0, y = H - H0, z = Z_SIGN * (N - N0), around a local origin, so
float32 keeps millimetre precision. Z_SIGN and the triangle winding are the
two conventions settled empirically on the first in-game load (milestone M0/M3),
so each lives in one place.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

Z_SIGN = -1.0  # z = -(N - N0): looking down, x east and z south
MAX_VERTICES = 65_535  # KN5 indices are u16


@dataclass(frozen=True)
class LocalFrame:
    e0: float
    n0: float
    h0: float

    def to_ac(self, e, n, h) -> np.ndarray:
        e, n, h = (np.asarray(v, dtype=float) for v in (e, n, h))
        return np.stack([e - self.e0, h - self.h0, Z_SIGN * (n - self.n0)], axis=-1)

    def from_ac(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = np.asarray(p, dtype=float)
        return p[..., 0] + self.e0, p[..., 2] / Z_SIGN + self.n0, p[..., 1] + self.h0


@dataclass
class Mesh:
    name: str
    material: str
    positions: np.ndarray  # (n, 3) float32
    normals: np.ndarray  # (n, 3) float32, unit
    uvs: np.ndarray  # (n, 2) float32
    triangles: np.ndarray  # (m, 3) int, wound so the face normal points up (+Y) when seen from above
    renderable: bool = True  # False for invisible physics-only meshes (collision walls)
    lod_out_m: float = 0.0  # the game stops drawing it this far away; 0 for never
    cast_shadows: bool = True  # an invisible mesh never does
    visible: bool = True  # False for one that waits, hidden, for a track script to show it
    # The point (AC axes) a track script turns it about: its KN5 gives it a node of its own there. None for the rest.
    pivot: tuple[float, float, float] | None = None
    rpm: float = 0.0  # how fast, with a pivot

    def validate(self) -> None:
        n = len(self.positions)
        if n > MAX_VERTICES:
            raise ValueError(f"{self.name}: {n} vertices exceeds {MAX_VERTICES}")
        if self.triangles.size and (self.triangles.min() < 0 or self.triangles.max() >= n):
            raise ValueError(f"{self.name}: triangle index out of range")
        for arr, w in ((self.normals, 3), (self.uvs, 2)):
            if arr.shape != (n, w):
                raise ValueError(f"{self.name}: attribute shape {arr.shape} != ({n}, {w})")
        if not np.isfinite(self.positions).all():
            raise ValueError(f"{self.name}: non-finite positions")


def in_pieces(meshes: Sequence[Mesh], most: int = MAX_VERTICES) -> list[Mesh]:
    """`meshes`, each with more than `most` vertices cut into pieces that have no more, by its triangles' own order: a
    strip along a road comes apart across it. A piece is named for its mesh, with its number."""
    out = []
    for m in meshes:
        if len(m.positions) <= most:
            out.append(m)
            continue
        first, pieces = 0, []
        while first < len(m.triangles):
            # The vertices the triangles from here on use, in the order they first do.
            rest = m.triangles[first:first + 4 * most]
            used, at = np.unique(rest, return_index=True)
            over = np.sort(at)[most] // 3 if len(used) > most else len(rest)
            pieces.append(m.triangles[first:first + over])
            first += over
        for i, tri in enumerate(pieces):
            used, own = np.unique(tri, return_inverse=True)
            out.append(replace(m, name=f"{m.name}_{i}", positions=m.positions[used], normals=m.normals[used],
                               uvs=m.uvs[used], triangles=own.reshape(-1, 3)))
    return out


@dataclass
class Dummy:
    name: str
    position: list[float]  # AC axes
    forward: list[float]  # unit, direction of travel
    up: list[float] = field(default_factory=lambda: [0.0, 1.0, 0.0])


@dataclass
class Material:
    name: str
    texture: str  # key into Scene.textures
    uv_scale: float = 1.0
    kind: str = "opaque"  # opaque | alpha_test | alpha_blend
    # The KN5 values by day (ksAmbient, ksDiffuse, ksSpecular, ksSpecularEXP), where the material brings its own; the
    # track stage otherwise looks them up by name (`track_stage.MATERIAL_PROPS`).
    properties: dict[str, float] | None = None
    night_diffuse: float | None = None  # its ksDiffuse at night, where CSP should change it (a retroreflective face)
    uprights: tuple[float, float] | None = None  # which part of a cut-out's height shows upright bars (`textures.to_dds`)
    depth_write: bool = True  # not where see-through pieces lie over each other at one height (`core.road_wear`)


@dataclass
class Scene:
    frame: LocalFrame
    meshes: list[Mesh] = field(default_factory=list)
    materials: dict[str, Material] = field(default_factory=dict)
    dummies: list[Dummy] = field(default_factory=list)
    textures: dict[str, str] = field(default_factory=dict)  # name -> file path

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for i, m in enumerate(self.meshes):
            m.validate()
            arrays[f"{i}_pos"] = m.positions.astype(np.float32, copy=False)
            arrays[f"{i}_nrm"] = m.normals.astype(np.float32, copy=False)
            arrays[f"{i}_uv"] = m.uvs.astype(np.float32, copy=False)
            arrays[f"{i}_tri"] = m.triangles.astype(np.uint32, copy=False)
        np.savez(folder / "scene.npz", **arrays)  # not compressed: only the stages after this read it
        meta = {
            "frame": asdict(self.frame),
            "meshes": [{"name": m.name, "material": m.material, "renderable": m.renderable,
                        **({"lod_out_m": m.lod_out_m} if m.lod_out_m else {}),
                        **({} if m.cast_shadows else {"cast_shadows": False}),
                        **({} if m.visible else {"visible": False}),
                        **({"pivot": list(m.pivot), "rpm": m.rpm} if m.pivot is not None else {})} for m in self.meshes],
            "materials": {k: asdict(v) for k, v in self.materials.items()},
            "dummies": [asdict(d) for d in self.dummies],
            "textures": self.textures,
        }
        (folder / "scene.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder: Path) -> "Scene":
        meta = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
        data = np.load(folder / "scene.npz")
        meshes = [
            Mesh(m["name"], m["material"], data[f"{i}_pos"], data[f"{i}_nrm"], data[f"{i}_uv"],
                 data[f"{i}_tri"].astype(np.int64), m.get("renderable", True), m.get("lod_out_m", 0.0),
                 m.get("cast_shadows", True), m.get("visible", True),
                 tuple(m["pivot"]) if "pivot" in m else None, m.get("rpm", 0.0))
            for i, m in enumerate(meta["meshes"])
        ]
        return cls(
            frame=LocalFrame(**meta["frame"]),
            meshes=meshes,
            materials={k: Material(**v) for k, v in meta["materials"].items()},
            dummies=[Dummy(**d) for d in meta["dummies"]],
            textures=meta["textures"],
        )

    @staticmethod
    def load_frame(folder: Path) -> LocalFrame:
        """The saved scene's local frame alone, without reading its meshes: a long road's are hundreds of megabytes."""
        return LocalFrame(**json.loads((folder / "scene.json").read_text(encoding="utf-8"))["frame"])

    def write_obj(self, path: Path) -> None:
        """Wavefront OBJ (Y up) for eyeballing in any 3D viewer."""
        with path.open("w", encoding="utf-8") as f:
            base = 1
            for m in self.meshes:
                f.write(f"o {m.name}\n")
                np.savetxt(f, m.positions, fmt="v %.3f %.3f %.3f")
                np.savetxt(f, m.uvs, fmt="vt %.4f %.4f")
                np.savetxt(f, m.normals, fmt="vn %.4f %.4f %.4f")
                t = m.triangles + base
                np.savetxt(f, np.repeat(t, 3, axis=1), fmt="f %d/%d/%d %d/%d/%d %d/%d/%d")
                base += len(m.positions)
