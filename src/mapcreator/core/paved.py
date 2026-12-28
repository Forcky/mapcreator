"""City centres' ground: paved, not grass.

The vegetation maps call a city "cleared land", the same as a paddock, so the ground between a city's buildings was drawn
as pasture, long grass and all: towers on a green field, with a farm's texture up to the footpath. No open dataset maps
paving across the country, but roofs give it away. A suburb's houses cover up to about a third of its ground and gardens
the rest; where roofs cover more than PAVED_SHARE of what's round about, what's left is forecourt, lane and car park.

That share is the footprints' cover averaged about a point with a Gaussian of ROUND_M, so a small gap between towers
counts with them and a park beside them doesn't. A gap of up to twice GAP_M between two paved parts is paved too: a wide
street, or a junction. `Roofs.paved` is the ground this makes PAVED:
the terrain's as its classes are given out (`grass.GroundMap.materials`), and the strips behind the kerbs and round the
junctions, which are built as pasture, afterwards (`strips`).

PAVED_SHARE was set by OSM's land use beside 45 random roads (Dec 2026). It's reached on 41% of the ground mapped as
retail, 22% of commercial, 12% of industrial, 6% of residential (terraces, mostly) and 0.1% of parks; at 0.35 residential
is 11%. An estimate, and only of the look: it drives like the grass it replaces. A street of close-set houses passes it too,
so where a street has a nature strip (`core.kerbs`), what's behind that isn't a city centre's (`lawns`)."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, gaussian_filter

from mapcreator.core import grass, mesh
from mapcreator.core.scene import LocalFrame, Mesh
from mapcreator.core.unique_rows import unique_rows

ROUND_M = 30.0  # the standard deviation of what's "round about"
PAVED_SHARE = 0.40
GAP_M = 30.0
CELL_M = 2.5
TILE_M = 1000.0
VERGE, ISLANDS = "grass", "1GRASS_RB"  # the mown verge's material, and the roundabouts' meshes, whose islands have it too
BY_BEACH_M = 30.0  # bare ground this close to mapped sand is sand too: the outline seldom ends just where the water does
REACH = 3.0  # of ROUND_M: how far the average looks


class Roofs:
    """Which ground is a city centre's, from building footprints in metres. Worked out a tile at a time, for the tiles
    asked about. `forecourts`: other ground that's paved whatever stands about it, as shapes (petrol stations' and some car
    parks'). `streets`: asphalt (`core.streets`, and car parks). `bare`: the same, unsealed. `lawns`: the ground that isn't a
    city centre's however much of it is under roofs, or None. `courts`, `ovals`: sports grounds, painted and mown. `sand`:
    beaches and other sand (`core.sand`). A playground's soft ground is among them by its kind (`core.playgrounds`)."""

    def __init__(self, footprints, forecourts=(), bare=(), streets=(), lawns=None, courts=(), ovals=(),
                 sand=()) -> None:
        self.courts = [g for g in courts if not g.is_empty]
        self._courts = shapely.STRtree(self.courts)
        self.ovals = [g for g in ovals if not g.is_empty]
        self._ovals = shapely.STRtree(self.ovals)
        self.sand = [g for g in sand if not g.is_empty]
        self._sand = shapely.STRtree(self.sand)
        self.lawns = lawns
        if lawns is not None:
            shapely.prepare(lawns)
        self.forecourts = [g for g in forecourts if not g.is_empty]
        self._yards = shapely.STRtree(self.forecourts)
        self.bare = [g for g in bare if not g.is_empty]
        self._bare = shapely.STRtree(self.bare)
        self.streets = [g for g in streets if not g.is_empty]
        self._streets = shapely.STRtree(self.streets)
        self.footprints = np.array([p for p in footprints if p is not None and not p.is_empty], dtype=object)
        self._tree = shapely.STRtree(self.footprints)
        self._tiles: dict[tuple[int, int], np.ndarray | None] = {}

    def _tile(self, key: tuple[int, int]) -> np.ndarray | None:
        """What's paved in tile `key`, a row to each CELL_M north, or None where nothing is."""
        if key not in self._tiles:
            margin = int(np.ceil((REACH * ROUND_M + 2 * GAP_M) / CELL_M))
            n = int(round(TILE_M / CELL_M)) + 2 * margin
            x0, y0 = (k * TILE_M - margin * CELL_M for k in key)
            near = self._tree.query(shapely.box(x0, y0, x0 + n * CELL_M, y0 + n * CELL_M))
            paved = np.zeros((n, n), bool)
            if len(near):
                roofs = Image.new("L", (n, n), 0)
                draw = ImageDraw.Draw(roofs)
                for poly in shapely.get_parts(self.footprints[near]):
                    ring = (shapely.get_coordinates(poly.exterior) - (x0, y0)) / CELL_M - 0.5
                    draw.polygon([tuple(p) for p in ring], fill=1)
                share = gaussian_filter(np.asarray(roofs, dtype=np.float32), ROUND_M / CELL_M, truncate=REACH)
                paved = share >= PAVED_SHARE
                if paved.any():  # grown by GAP_M and shrunk again, so what's between two parts of it joins them
                    grown = distance_transform_edt(~paved) * CELL_M <= GAP_M
                    paved |= distance_transform_edt(np.pad(grown, 1, constant_values=True))[1:-1, 1:-1] * CELL_M > GAP_M
            paved = paved[margin:-margin, margin:-margin]
            self._tiles[key] = paved if paved.any() else None
        return self._tiles[key]

    @property
    def edges(self) -> list[list]:
        """The shapes whose edges the ground is cut along (`mesh.cut_along`), those that lie on top first."""
        return [g for g in (self.courts, self.streets, self.forecourts, self.bare, self.ovals, self.sand) if g]

    def on_forecourt(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point is on a petrol station's ground or a paved car park."""
        return _on(self._yards, xy)

    def on_bare(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point is on an unsealed car park, driveway or track."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = _on(self._bare, xy)
        out[out] = ~self.on_street(xy[out])
        return out

    def on_street(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point is on asphalt."""
        return _on(self._streets, xy)

    def on_court(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point is on a painted court."""
        return _on(self._courts, xy)

    def on_oval(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point is on a sports ground's grass."""
        return _on(self._ovals, xy)

    def on_sand(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point is on a beach, or other mapped sand."""
        return _on(self._sand, xy)

    def by_sand(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point is within BY_BEACH_M of mapped sand."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = np.zeros(len(xy), bool)
        if len(self.sand) and len(xy):
            out[self._sand.query(shapely.points(xy), predicate="dwithin", distance=BY_BEACH_M)[0]] = True
        return out

    def on_yard(self, xy: np.ndarray) -> np.ndarray:
        """Whether each point is on any of them."""
        return (self.on_forecourt(xy) | self.on_street(xy) | _on(self._bare, xy) | self.on_court(xy)
                | self.on_oval(xy) | self.on_sand(xy))

    def paved(self, xy: np.ndarray) -> np.ndarray:
        """Whether the ground at each point is a city centre's or a forecourt's."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        out = self.on_forecourt(xy)
        if not len(xy) or not len(self.footprints):
            return out
        tile = np.floor(xy / TILE_M).astype(int)
        for key in unique_rows(tile):
            paved = self._tile((int(key[0]), int(key[1])))
            if paved is None:
                continue
            on = np.flatnonzero((tile == key).all(axis=1))
            col, row = np.minimum(((xy[on] - key * TILE_M) / CELL_M).astype(int), len(paved) - 1).T
            here = paved[row, col] & ~self.on_oval(xy[on]) & ~self.on_sand(xy[on])
            if self.lawns is not None:
                here &= ~shapely.contains_xy(self.lawns, xy[on, 0], xy[on, 1])
            out[on] |= here
        return out


def _on(tree: shapely.STRtree, xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, dtype=float).reshape(-1, 2)
    out = np.zeros(len(xy), bool)
    near = np.flatnonzero(mesh.may_touch(tree.geometries, xy, xy))
    if len(near):
        out[near[tree.query(shapely.points(xy[near]), "intersects")[0]]] = True
    return out


def cured(gmap) -> Callable[[np.ndarray], np.ndarray]:
    """For `strips`: whether the grass at a kerb is straw (`grass.PASTURE_DRY`), as the cleared ground of `gmap` round it
    mostly is. One answer for all the points of a call (a mesh's), so a strip isn't patched along a class's edge."""
    def there(xy: np.ndarray) -> np.ndarray:
        keys = gmap.classes(xy)
        dry, green = int((keys == grass.PASTURE_DRY).sum()), int((keys == grass.PASTURE).sum())
        return np.full(len(xy), dry > green or (dry == green and gmap.look.verge not in ("grass", "verge_fading")))

    return there


def strips(meshes: Iterable[Mesh], frame: LocalFrame, paved: Callable[[np.ndarray], np.ndarray],
           key: str = grass.PAVED, edges: list = (), verges: bool = False) -> list[Mesh]:
    """The meshes, with the pasture among them that isn't terrain (the strips behind kerbs and round junctions) paved where
    `paved` says the ground is, or of another class (`key`; pasture's texture coordinates suit any that grass grows on).
    A mesh partly on it is split in two, the paved part's name ending
    as the terrain's do. `edges`: shapes whose edges the meshes are cut along first (`mesh.cut_along`). `verges`: the mown
    verge too, which a driveway crosses to the road."""
    pasture, city = grass.BY_KEY[grass.PASTURE], grass.BY_KEY[key]
    out = []
    for m in meshes:
        verge = verges and m.material == VERGE and not m.name.startswith(ISLANDS)
        if (m.material != pasture.material and not verge) or m.name.startswith("1GRASS_T") or not len(m.triangles):
            out.append(m)
            continue
        e, n, _ = frame.from_ac(m.positions)
        xy, tri, pos, up, uv = mesh.cut_along(np.column_stack([e, n]), m.triangles, edges,
                                              m.positions, m.normals, m.uvs)
        if tri is not m.triangles:
            up = (up / np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-9)).astype(np.float32)
            m = replace(m, positions=pos, normals=up, uvs=uv, triangles=tri)
        on = np.asarray(paved(xy[tri].mean(axis=1)), bool)
        uvs = m.uvs if city.warp else (m.positions[:, [0, 2]] / city.tile_m).astype(np.float32)
        for part, take in ((m, ~on), (replace(m, name=m.name + city.letter, material=city.material, uvs=uvs), on)):
            if take.all():
                out.append(part)
            elif take.any():
                used, tri = np.unique(m.triangles[take], return_inverse=True)
                out.append(replace(part, positions=part.positions[used], normals=part.normals[used], uvs=part.uvs[used],
                                   triangles=tri.reshape(-1, 3)))
    return out
