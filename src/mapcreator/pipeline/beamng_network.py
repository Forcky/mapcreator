"""Several joined roads as one level for BeamNG.drive.

Each road was built on its own, with the country round it, and so was its finished track. Here each keeps what's nearest to it,
by the same rules as the joined Assetto Corsa track (`core.network`, `network_track.share_out`), so that the level is made
of all of them as it's made of one road (`beamng_level.build`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import shapely

from mapcreator.core import grass
from mapcreator.core import network as net
from mapcreator.core import signals, street_lights
from mapcreator.core.scene import Mesh, Scene
from mapcreator.pipeline import mesh_stage, network_track
from mapcreator.pipeline.network import Road

if TYPE_CHECKING:
    from mapcreator.pipeline.beamng_level import OneRoad

# A strip that hangs under the ground's cut edges: the terrain is one piece, with no gap to hide.
SEAM = "SEAM_"
# Materials that are known by their names: the ground's, the verge's, and the lenses of lamps and traffic lights.
KEPT_NAMES = (*grass.BY_MATERIAL, "grass", *street_lights.LENS.values(), signals.LENS_MATERIAL)
ENDS = ("_retro", "_reflector")  # and these by how their names end

LEAD_OFF_M, LEAD_EVERY_M = 0.2, 8.0  # a way between two roads stays this near its middle, with a point this often at least


def share_out(roads: Sequence[OneRoad], joined: Sequence[Road]) -> None:
    """Leaves each road with what's nearer to it than to the others, under names that no other road has, and with the ways that
    lead from it to the others."""
    frame = roads[0].scene.frame
    shapes = [network_track.shape(j, frame) for j in joined]
    built = [network_track.Built(j, j.work.root, r.title, {}, {}, *shape,
                                 meshes={network_track.SHARED: [_piece(m, k) for k, s in enumerate(r.scenes) for m in s.meshes]})
             for r, j, shape in zip(roads, joined, shapes, strict=True)]
    network_track.share_out(built)
    pictures, materials = {}, {}
    for k, (r, j, b) in enumerate(zip(roads, joined, built, strict=True)):
        r.key = f"_r{k + 1}" if k else ""
        r.leads = [_lead(r, s) for s in mesh_stage.built_stubs(j.work, j.job) if s.get("open")]
        r.holds = lambda at, country=b.country: country.holds(np.asarray(at, float)[:, :2] * (1, -1))
        if b.moved is not None:
            r.moved = lambda at, moved=b.moved: moved(np.asarray(at, float)[:, :2] * (1, -1))
        kept = [p for p in b.meshes.get(network_track.SHARED, []) if not p.name.startswith(SEAM)]
        for i, s in enumerate(r.scenes):
            s.meshes = [_mesh(p, r.key) for p in kept if p.about["scene"] == i]
            _name_apart(s, r.key, pictures, materials)


def _piece(m: Mesh, scene: int) -> net.Piece:
    return net.Piece(m.name, m.material, np.asarray(m.positions, float),
                     np.hstack([m.normals, m.uvs, np.zeros((len(m.positions), 3))]).astype(float), np.asarray(m.triangles, np.int64),
                     {"renderable": m.renderable, "pivot": m.pivot, "mesh": m, "scene": scene})


def _mesh(p: net.Piece, key: str) -> Mesh:
    # The lenses of traffic lights say in their names, to the end, which ones they are.
    name = p.name if p.name.startswith(signals.LENS_PREFIX) else p.name + key
    return replace(p.about["mesh"], name=name, positions=p.pos.astype(np.float32), normals=p.extra[:, :3].astype(np.float32),
                   uvs=p.extra[:, 3:5].astype(np.float32), triangles=p.tri, pivot=p.about["pivot"])


def _name_apart(scene: Scene, key: str, pictures: dict[str, bytes], materials: dict[str, tuple]) -> None:
    """Gives a scene's pictures and materials names of their own where an earlier road has others by the same ones."""
    called = {}
    for name, path in scene.textures.items():
        data = Path(path).read_bytes()
        called[name] = name if pictures.setdefault(name, data) == data else name + key
        pictures.setdefault(called[name], data)
    new = {}
    for name, m in scene.materials.items():
        m = replace(m, texture=called.get(m.texture, m.texture))
        own = name if name in KEPT_NAMES or materials.setdefault(name, m) == m else _own(name, key)
        new[name] = replace(m, name=own)
        materials.setdefault(own, m)
    scene.textures = {called[name]: path for name, path in scene.textures.items()}
    scene.materials = {m.name: m for m in new.values()}
    for mesh in scene.meshes:
        mesh.material = new[mesh.material].name if mesh.material in new else mesh.material


def _own(name: str, key: str) -> str:
    end = next((e for e in ENDS if name.endswith(e)), "")
    return f"{name.removesuffix(end)}{key}{end}"


def _lead(r: OneRoad, stub: dict) -> np.ndarray:
    """The way down an open side road to where the next road begins, from the middle of this one: each place on it and how wide
    the road is there."""
    rows, frame = stub["rows"], r.scene.frame
    at = np.column_stack([np.asarray(rows["xy"], float) - (frame.e0, frame.n0), np.asarray(rows["z"], float) - frame.h0])
    out = r.route.nearest(at[0])
    start = np.array([*r.route.xy[out], r.route.z[out]])
    # Its corners are tight: a point every few metres of it would take the game's drivers over the kerb inside them.
    line = shapely.LineString(at[:, :2])
    some = shapely.get_coordinates(shapely.segmentize(shapely.simplify(line, LEAD_OFF_M), LEAD_EVERY_M))
    along = np.concatenate([[0], np.hypot(*np.diff(at[:, :2], axis=0).T).cumsum()])
    some = np.column_stack([some, np.interp(shapely.line_locate_point(line, shapely.points(some)), along, at[:, 2])])
    return np.column_stack([np.vstack([start, some]), np.full(len(some) + 1, float(stub["width_m"]))])
