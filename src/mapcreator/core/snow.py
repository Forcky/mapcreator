"""Winter snow on high ground, by the game's date.

A track is built without snow, which is what the game shows without a date. CSP passes the session's date on only with
Weather FX on. With it off, scripts are told it's day 160, early June, whatever the session's date (0.2.11, read in game, Dec
2026), so the script changes nothing then. Where a track's ground is high enough for snow to lie in winter, this adds a track Lua script (`extension/snow.lua`) that reads
the date once, as the session starts, and in a month with snow gives the ground, the roofs and the far hills snowy
textures. Only pictures change: every mesh a car can touch keeps its place, its surface and its grip, and the road, its
shoulders, kerbs, footpaths and the paved ground beside it are drawn as cleared.

**How much snow** (`Line`): the height where half the ground is white in each month, for the place, from
`providers.copernicus.snow_line`; the share under snow rises with height as a logistic curve does. That's a mean of ten
winters' clear days, so it's a typical day of the month and no real one.

**What's drawn:** four states of ground (`BARE`, `PATCHY`, `BROKEN`, `FULL`), by the share the curve gives (`FROM`). The
ground is sorted into bands of height that change where midwinter's state does, each with its state in every month, and
the ground of a band gets its own copy of its material (`terrain_alpine_snow1640`: alpine ground from 1,640 m), so the
script can change it by name. The height is moved up and down across the country by `WANDER_M`, as wind and sun do to a
real snow line, and that much is taken off the curve's own spread. Faces steeper than `STEEP` keep none. The hills far
off are cut along the line; the verges, roofs and other small pieces change whole.

Where the grass follows the date as well (`core.grass_year`), patches of snow lie on that month's ground, and in a month
without snow this leaves a band's ground to that script, which runs first.

Grass FX's blades stay, though it draws them from the colour of the ground under them: tufts of straw through full snow and
a few green ones through the patches, which look natural (seen in game, Dec 2026).

The script calls only what CSP's library documents (acc-lua-sdk, `lib_scene.lua` at `7cf60f5`): `ac.findMeshes`,
`setMaterialTexture` and `setMaterialProperty`, `ac.isModuleActive`, and `dayOfYear` and `isWeatherFXActive` of
`ac.getSim()`. Its docs say a missing file changes nothing.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from mapcreator.core import far_ground, grass, textures
from mapcreator.core.scene import Mesh

SCRIPT_FILE = "snow.lua"  # next to ext_config.ini, loaded by its `[SCRIPT_...]` section
FOLDER = "snow"  # its textures, beside it
FULL_FILE = "snow"  # the texture of a full cover, whatever is under it
SUFFIX = "_snow"  # then the band's foot in metres
_COPY = re.compile(rf"{SUFFIX}\d+(?=$|_)")

BARE, PATCHY, BROKEN, FULL = range(4)
FROM = (0.15, 0.45, 0.78)  # the share under snow each state after BARE starts from
SHARE = {PATCHY: 0.3, BROKEN: 0.62}  # and the share drawn white in the two between
MONTHS = 12
MONTH_ENDS = (31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 366)  # the last day of each, and a leap year's

BAND_M = 200.0  # how high each band is, once midwinter's cover is full; under that they're about as high by themselves
WANDER_M = 100.0  # standard deviation
WAVES_M = (90.0, 180.0, 360.0, 720.0)  # the lengths it's made of, equally
FAR_WAVES = 1  # how many of the longest the far ground takes: its triangles are up to 1 km across
_LOGISTIC_SD = math.pi / math.sqrt(3)  # a logistic curve's standard deviation, by its scale
STEEP = 0.6  # a face's normal less upright than this (over about 53 degrees) sheds its snow
WHOLE_M = 250.0  # a piece of ground no longer or wider than this isn't split between two bands: it's in its middle's
MIN_M2 = 20_000.0  # less snowy ground than this, the far hills' included, isn't worth a script

# The KN5 values of ground under snow, where grass has 0.36 and 0.44. A white wall's 0.6 in the sun burnt it out to plain
# white in game, with none of its hollows showing; in the shade 0.4 looked right (Dec 2026). The ground that shows between
# is darkened by as much as these are over its own (`over`).
AMBIENT, DIFFUSE = 0.4, 0.48

# The ground that takes snow: all of `grass.CLASSES` but the asphalt laid beside the road, and courts. Nobody clears the
# gravel tracks: left out, they were brown stripes across a white hill.
CLEARED = frozenset(grass.BY_KEY[k].material for k in (grass.PAVED, grass.STREET, grass.COURT))
GROUND = frozenset({"grass", *(c.material for c in grass.CLASSES)}) - CLEARED
ROOF = "roof_"  # how a roof's material starts
# How much of what else takes snow is white in each state, where that isn't SHARE: a roof shows only a full cover, and
# forest far off stays mostly dark, evergreen trees over white ground.
ROOF_SHARE = {PATCHY: 0.0, BROKEN: 0.0}
FOREST_SHARE = {PATCHY: 0.0, BROKEN: 0.12, FULL: 0.3}

# Snow gums and alpine ash keep their leaves: on a clear day they show some snow, not a white crown. How much of CSP's
# winter look (`SEASON_WINTER`: 0.5 whitens all its leaves) the trees take, an estimate. Tree FX takes its season by model
# file, so each model with at least half its trees above the snow line takes it: copies for just those up there made
# Hotham's track 4.5 MB bigger, for a look this slight.
TREE_WINTER = 0.2
TREES_ABOVE = 0.5


@dataclass(frozen=True)
class Line:
    """Where snow lies at a place: the height (m above the datum) with half the ground white in each month, January
    first, None in a month without any; and the logistic curve's scale (m), by which the share changes with height."""

    heights: tuple[float | None, ...]
    scale_m: float
    credits: tuple = ()

    def share(self, height, month: int, scale_m: float | None = None) -> np.ndarray:
        """The share of the ground at `height` under snow in `month` (0 is January)."""
        half = self.heights[month]
        h = np.asarray(height, float)
        return np.zeros_like(h) if half is None else 1 / (1 + np.exp(-(h - half) / (scale_m or self.scale_m)))

    def _within(self) -> float:
        """The curve's scale without the part of its spread that the ground's wander stands for."""
        return math.sqrt(max((self.scale_m * _LOGISTIC_SD) ** 2 - WANDER_M**2, 1.0)) / _LOGISTIC_SD

    def states(self, height: float) -> tuple[int, ...]:
        """The state of the ground in each month, at a height that has the wander in it already."""
        return tuple(int(np.searchsorted(FROM, float(self.share(height, m, self._within())), side="right"))
                     for m in range(MONTHS))

    def bands(self, top: float) -> dict[int, tuple[int, ...]]:
        """The bands with snow up to the height `top`: each one's foot (m), from the lowest, and its state in each month,
        as in its middle. None where nothing under `top` has any."""
        if all(h is None for h in self.heights):
            return {}
        middle = min(h for h in self.heights if h is not None)
        feet = [middle + math.log(p / (1 - p)) * self._within() for p in FROM]
        while feet[-1] < top:
            feet.append(feet[-1] + BAND_M)
        return {round(a): self.states((a + b) / 2) for a, b in zip(feet, feet[1:]) if a < top}


# -- where ---------------------------------------------------------------------------------------------------------

def _waves(longest: int) -> Iterable[tuple[float, float, float]]:
    """The plane waves that move the snow line: each one's length (m), its way (radians) and its phase."""
    first = len(WAVES_M) - longest
    for i, length in enumerate(WAVES_M[first:], first):
        for j in range(3):
            yield length, 2.399963 * (3 * i + j) + 0.7, 1.7 * (3 * i + j)  # the golden angle, over and over


def wander(x: np.ndarray, z: np.ndarray, longest: int = len(WAVES_M)) -> np.ndarray:
    """How far (m) the snow line moves at AC x/z: smooth, the same for every mesh, with only the `longest` waves of
    WAVES_M. Three plane waves of each length, at angles that never line up."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    out = np.zeros(np.broadcast(x, z).shape)
    each = WANDER_M * math.sqrt(2 / (3 * len(WAVES_M)))
    for length, angle, phase in _waves(longest):
        out += each * np.sin(2 * math.pi / length * (x * math.cos(angle) + z * math.sin(angle)) + phase)
    return out


def wander_grid(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """`wander` at every crossing of the lines `x` and `z`, a row for each of `z`: a dozen times faster."""
    each = WANDER_M * math.sqrt(2 / (3 * len(WAVES_M)))
    length, angle, phase = (np.array(v)[:, None] for v in zip(*_waves(len(WAVES_M))))
    a, b = 2 * math.pi / length * np.cos(angle) * x, 2 * math.pi / length * np.sin(angle) * z + phase
    return each * (np.cos(b).T @ np.sin(a) + np.sin(b).T @ np.cos(a))


def base(material: str) -> str:
    """A material's own name, from its name or a snowy copy's (`terrain_snow14_tunnel` is `terrain_tunnel`)."""
    return _COPY.sub("", material)


def with_copies(names: Iterable[str], present: Iterable[str]) -> list[str]:
    """`names`, each followed by its snowy copies among the materials `present`."""
    copies: dict[str, list[str]] = {}
    for name in present:
        if base(name) != name:
            copies.setdefault(base(name), []).append(name)
    return [n for name in names for n in (name, *copies.get(name, ()))]


def grass_fx(made: tuple[dict, list] | None, present: Iterable[str]) -> tuple[dict, list] | None:
    """The grass pack's part of ext_config.ini (`grass.grass_fx`), with each list of materials given its snowy copies."""
    if made is None:
        return None
    present = list(present)
    return made[0], [(name, {**values, "MATERIALS": ", ".join(with_copies(values["MATERIALS"].split(", "), present))}
                      if "MATERIALS" in values else values) for name, values in made[1]]


def shares(material: str) -> Mapping[int, float] | None:
    """How much of a material shows white in each state (as in `Look`); None for one that never takes snow."""
    if material in GROUND or material in (far_ground.OPEN, far_ground.TOWN):
        return SHARE
    if material == far_ground.TREES:
        return FOREST_SHARE
    return ROOF_SHARE if material.startswith(ROOF) else None


def _band(height: np.ndarray, feet: np.ndarray) -> np.ndarray:
    """The band (index into `feet`, -1 below them all) of each height."""
    return np.searchsorted(feet, height, side="right") - 1


def _taking(m: Mesh, keep: np.ndarray, suffix: str, band: str) -> Mesh:
    """The triangles `keep` of a mesh as a mesh of its own, in its material's copy for a band."""
    tri = np.asarray(m.triangles)[keep]
    used, new = np.unique(tri, return_inverse=True)
    return replace(m, name=f"{m.name}{suffix}", material=f"{m.material}{band}", positions=m.positions[used],
                   normals=m.normals[used], uvs=m.uvs[used], triangles=new.reshape(-1, 3).astype(tri.dtype))


def _by_band(m: Mesh, band: np.ndarray, feet: np.ndarray, snowy: np.ndarray) -> list[Mesh]:
    """A mesh split by its triangles' bands (`band`, -1 for none): itself, untouched, where none of it is snowy."""
    band = np.where((band >= 0) & snowy[band], band, -1)
    if (band < 0).all():
        return [m]
    out = [_taking(m, band < 0, "", "")] if (band < 0).any() else []
    return out + [_taking(m, band == k, f"_SN{k}", f"{SUFFIX}{feet[k]}") for k in np.unique(band[band >= 0])]


def _facing(m: Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each triangle's middle, how upright its face's normal is, and its area."""
    p = np.asarray(m.positions, float)[np.asarray(m.triangles)]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    size = np.linalg.norm(n, axis=1)
    return p.mean(axis=1), np.abs(n[:, 1]) / np.maximum(size, 1e-12), size / 2


def _snowy(m: Mesh, bands: Mapping[int, tuple[int, ...]]) -> np.ndarray:
    """Which of the bands, from the lowest, show any snow on a mesh's material."""
    look = shares(m.material)
    return np.array([any(Look("", (), look).file(s) for s in bands[k]) for k in sorted(bands)])


def split_ground(m: Mesh, h0: float, bands: Mapping[int, tuple[int, ...]]) -> list[Mesh]:
    """A ground mesh (or roofs) as one mesh for each band, by whole triangles, so a car feels the same ground; or as it
    was, in the band of its middle, where it's small (WHOLE_M). `h0`: the height of AC's y = 0."""
    feet = np.array(sorted(bands))
    mid, upright, _ = _facing(m)
    if np.ptp(m.positions[:, [0, 2]], axis=0).max() <= WHOLE_M:
        x, y, z = np.median(m.positions, axis=0).astype(float)
        return _by_band(m, np.full(len(mid), int(_band(y + h0 + wander(x, z), feet))), feet, _snowy(m, bands))
    band = _band(mid[:, 1] + h0 + wander(mid[:, 0], mid[:, 2]), feet)
    return _by_band(m, np.where(upright < STEEP, -1, band), feet, _snowy(m, bands))


def split_far(m: Mesh, h0: float, bands: Mapping[int, tuple[int, ...]]) -> list[Mesh]:
    """A mesh of the far ground the same way, but cut along the bands' edges: its triangles are up to 1 km across, and
    whole ones would show as a snow line in teeth."""
    feet = np.array(sorted(bands))
    p = np.asarray(m.positions, float)
    height = p[:, 1] + h0 + wander(p[:, 0], p[:, 2], FAR_WAVES)
    snowy = _snowy(m, bands)
    if not snowy.any() or height.max() <= feet[snowy][0]:
        return [m]
    cut, height = _cut(m, height, feet[snowy])
    return _by_band(cut, _band(height[np.asarray(cut.triangles)].mean(axis=1), feet), feet, snowy)


def _cut(m: Mesh, value: np.ndarray, levels: np.ndarray) -> tuple[Mesh, np.ndarray]:
    """A mesh with every triangle cut where `value` (one a vertex, straight between them) passes a level, and the values
    at its vertices. Two triangles that share an edge are cut at the same place on it."""
    pos, nrm, uv = (np.asarray(a, float) for a in (m.positions, m.normals, m.uvs))
    tri = np.asarray(m.triangles, np.int64)
    value = np.asarray(value, float)
    for level in levels:
        over = value[tri] >= level
        crossed = np.flatnonzero(over.any(axis=1) & ~over.all(axis=1))
        if not len(crossed):
            continue
        t, o = tri[crossed], over[crossed]
        # Turned so that the corner alone on its side comes first.
        alone = np.argmax(o == (o.sum(axis=1) == 1)[:, None], axis=1)
        t = np.take_along_axis(t, (alone[:, None] + np.arange(3)) % 3, axis=1)
        ends = np.concatenate([t[:, [0, 1]], t[:, [0, 2]]])
        ends = np.where((value[ends[:, 0]] <= value[ends[:, 1]])[:, None], ends, ends[:, ::-1])
        a, b = ends.T
        at = ((level - value[a]) / (value[b] - value[a]))[:, None]
        n = nrm[a] + (nrm[b] - nrm[a]) * at
        first = np.arange(len(crossed)) + len(pos)
        second = first + len(crossed)
        pos, uv = (np.concatenate([x, x[a] + (x[b] - x[a]) * at]) for x in (pos, uv))
        nrm = np.concatenate([nrm, n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)])
        value = np.concatenate([value, np.full(2 * len(crossed), level)])
        tri = np.concatenate([np.delete(tri, crossed, axis=0), np.column_stack([t[:, 0], first, second]),
                              np.column_stack([first, t[:, 1], t[:, 2]]), np.column_stack([first, t[:, 2], second])])
    return replace(m, positions=pos.astype(np.float32), normals=nrm.astype(np.float32), uvs=uv.astype(np.float32),
                   triangles=tri), value


def snowy_m2(meshes: Iterable[Mesh]) -> float:
    """How much ground of `meshes` is in a snowy copy of its material."""
    return float(sum(_facing(m)[2].sum() for m in meshes if base(m.material) != m.material))


# -- how it looks ---------------------------------------------------------------------------------------------------

PATCHES_PX = 512  # a patchy texture's size: half the ground's own, as a track carries two for each kind of ground


def _white(size: int | tuple[int, int], seed: int) -> np.ndarray:
    """Settled snow, a little blue in its hollows: hardly any contrast, or its repeat would show."""
    v = 0.6 * textures.tileable_noise(size, 1.3, seed) + 0.4 * textures.tileable_noise(size, 0.5, seed + 1)
    return np.array([232.0, 236.0, 242.0]) + (v[..., None] - 0.5) * np.array([26.0, 22.0, 16.0])


def full(size: int = PATCHES_PX, seed: int = 901) -> Image.Image:
    """Ground under a full cover."""
    return Image.fromarray(np.clip(_white(size, seed), 0, 255).astype(np.uint8))


def over(ground: Image.Image, share: float, ambient: float = 0.36, diffuse: float = 0.44, *, fine: bool = False,
         seed: int = 911) -> Image.Image:
    """A ground texture with snow lying on `share` of it, in patches. `ambient` and `diffuse`: the KN5 values the ground is
    drawn with when it has no snow, so what shows of it stays as bright as it was. `fine`: in specks, as snow shows between
    the crowns of a forest far off, where patches looked like spots on the hills."""
    size = (min(ground.size[1], PATCHES_PX), min(ground.size[0], PATCHES_PX))
    under = np.asarray(ground.convert("RGB").resize(size[::-1], Image.Resampling.LANCZOS), float)
    # No patch as big as the texture, or its repeat would show across a hillside.
    lying = 0.8 * textures.even_noise(size, 1.5, seed, 4.0, textures.tileable_noise(size, 1.5, seed)) \
        + 0.2 * textures.tileable_noise(size, 0.7, seed + 1)
    if fine:
        lying = textures.tileable_noise(size, 0.4, seed + 1)
    rank = np.argsort(np.argsort(lying.ravel())).reshape(size) / lying.size
    t = np.clip((rank - (1 - share)) / 0.06 + 0.5, 0, 1)[..., None]
    darker = 2 / (AMBIENT / ambient + DIFFUSE / diffuse)
    return Image.fromarray(np.clip(under * darker * (1 - t) + _white(size, seed + 2) * t, 0, 255).astype(np.uint8))


# -- the script -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Look:
    """What a snowy material shows: its texture without snow, its state in each month, and how much of it is white in each
    state. A state with none of it white is no snow, and FULL is a full cover where `shares` doesn't say."""

    texture: str
    states: tuple[int, ...]
    shares: Mapping[int, float]
    group: str = ""  # tells apart the same texture's files under different shares
    months: tuple[str, ...] = ()  # its texture without snow in each month, where that follows the date (`core.grass_year`)

    def drawn(self) -> list[tuple[str, int]]:
        """The texture under the snow and the state, in each month."""
        return list(zip(self.months or (self.texture,) * len(self.states), self.states))

    def file(self, state: int, texture: str | None = None) -> str | None:
        """The texture file for a state, over `texture` (else its own), without its `.dds`; None for no snow."""
        if state == BARE or self.shares.get(state) == 0:
            return None
        return f"{texture or self.texture}{self.group}_{state}" if state in self.shares else FULL_FILE


def script(looks: Mapping[str, Look]) -> str | None:
    """The track's script, from each snowy material's look; None without any."""
    files = sorted({f for look in looks.values() for under, s in look.drawn() if (f := look.file(s, under))})
    if not files:
        return None
    number = {None: 0, **{f: i for i, f in enumerate(files, 1)}}
    rows = "\n".join(f"  ['{name}'] = {{ {', '.join(str(number[look.file(s, under)]) for under, s in look.drawn())} }},"
                     for name, look in sorted(looks.items()))
    names = "\n".join(f"  '{f}.dds'," for f in files)
    return f"""-- Winter snow by the game's date: generated by mapcreator (core/snow.py). Not hand-edited.
-- Loaded by ext_config.ini's [SCRIPT_...] section. For show: nothing here touches the physics.
local FILES = {{
{names}
}}
-- Each material's file in each month, January first; 0 for no snow.
local MATERIALS = {{
{rows}
}}
local ENDS = {{ {", ".join(map(str, MONTH_ENDS))} }} -- each month's last day
local wait = 3 -- updates: after any other script that sets the ground's textures as the session starts

function script.update(dt)
  if wait == 0 then return end
  wait = wait - 1
  if wait > 0 then return end
  -- With Weather FX off the day isn't the session's, but one of CSP's own: no snow.
  local sim = ac.getSim()
  if not sim.isWeatherFXActive or not ac.isModuleActive(ac.CSPModuleID.WeatherFX) then return end
  local day = sim.dayOfYear
  local month = 1
  -- 1 January is day 0, whatever CSP's docs say: 15 August read as 226 in game (0.2.11).
  while month < 12 and day >= ENDS[month] do month = month + 1 end
  local folder = 'content/tracks/' .. ac.getTrackID() .. '/extension/{FOLDER}/'
  for material, files in pairs(MATERIALS) do
    local file = FILES[files[month]]
    if file ~= nil then
      local ground = ac.findMeshes('material:' .. material)
      ground:setMaterialTexture('txDiffuse', folder .. file)
      ground:setMaterialProperty('ksAmbient', {AMBIENT:g})
      ground:setMaterialProperty('ksDiffuse', {DIFFUSE:g})
    end
  end
end
""".replace("\n", "\r\n")


# -- trees ----------------------------------------------------------------------------------------------------------

def tree_line(line: Line) -> tuple[float, tuple[bool, ...]] | None:
    """The height from which trees show snow, with the months they do: where the ground is all but covered in the middle of
    winter, and while it's at least broken there. None where no height has that."""
    if all(h is None for h in line.heights):
        return None
    foot = min(h for h in line.heights if h is not None) + math.log(FROM[2] / (1 - FROM[2])) * line.scale_m
    return foot, tuple(bool(line.share(foot, m) >= FROM[1]) for m in range(MONTHS))


def snowy_trees(line: Line, names: Sequence[str], model: np.ndarray, pos: np.ndarray, h0: float) -> list[str]:
    """The tree models that show snow in winter: those with at least TREES_ABOVE of their trees (`model`, an index into
    `names`, at AC `pos`) above the snow line."""
    up = tree_line(line)
    if up is None or not len(pos):
        return []
    high = pos[:, 1] + h0 >= up[0]
    return [name for i, name in enumerate(names) if (own := model == i).any() and high[own].mean() >= TREES_ABOVE]


def tree_lut(months: Sequence[bool]) -> tuple[tuple[float, float], ...]:
    """How much of CSP's winter look snowy trees take through the year, by its YEAR_PROGRESS (`treefx.seasons`): all of
    TREE_WINTER in the months given, none in the rest, and none for a session without a date (-1)."""
    out = [(-1.0, 0.0)]
    start = 0
    for month, end in enumerate(MONTH_ENDS):
        value = TREE_WINTER if months[month] else 0.0
        out += [(round(start / 366 + (0.001 if start else 0.0), 4), value), (round(end / 366, 4), value)]
        start = end
    # Only the corners: a point between two of the same value says nothing.
    return tuple(p for i, p in enumerate(out) if i in (0, len(out) - 1)
                 or not out[i - 1][1] == p[1] == out[i + 1][1])


NOTE = ("The winter snow is an estimate: how high up it lies in each month is the mean of ten winters' clear days in "
        "satellite pictures (2017 to 2026), not any one winter, and how it lies on the ground is made up. It follows the "
        "date set in the game (with CSP's Weather FX on). The road is drawn cleared, and drives the same.")
