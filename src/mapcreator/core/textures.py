"""Tileable procedural textures, encoded as DXT1 DDS with mipmaps.

Generating our own textures sidesteps imagery licensing entirely. The noise
is shaped in the frequency domain, so it is periodic and tiles seamlessly.
CC0 photo textures can replace these later through the same `Texture` interface.

DDS encoding uses Pillow's DXT1 block encoder (Pillow >= 11.2) one mip level
at a time, then writes a single legacy DDS header holding the whole chain.
That is the layout the game's loader expects for DXT1.
"""

from __future__ import annotations

import io
import math
import struct
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter

from mapcreator.core import wear_pictures

DDS_HEADER_FLAGS = 0x000A1007  # CAPS | HEIGHT | WIDTH | PIXELFORMAT | MIPMAPCOUNT | LINEARSIZE
DDS_CAPS = 0x00401008  # TEXTURE | MIPMAP | COMPLEX


def tileable_noise(size: int | tuple[int, int], beta: float, seed: int) -> np.ndarray:
    """Periodic 1/f^beta noise scaled to [0, 1]: square, or (rows, columns). It wraps along both axes."""
    rows, cols = (int(size), int(size)) if np.ndim(size) == 0 else (int(size[0]), int(size[1]))
    rng = np.random.default_rng(seed)
    fx, fy = np.meshgrid(np.fft.fftfreq(cols), np.fft.fftfreq(rows))
    radius = np.hypot(fx, fy)
    radius[0, 0] = 1.0
    spectrum = np.fft.fft2(rng.normal(size=(rows, cols))) / radius**beta
    spectrum[0, 0] = 0
    out = np.real(np.fft.ifft2(spectrum))
    out -= out.min()
    return out / max(out.max(), 1e-12)


def even_noise(size: int | tuple[int, int], beta: float, seed: int, least: float, like: np.ndarray) -> np.ndarray:
    """1/f^beta noise as `tileable_noise`'s, but with no patch much wider than half of 1/`least` of the texture, and as
    much of every value as `like` has. Patches as big as the texture show its repeat as a checkerboard over open ground,
    and as bands along a verge."""
    rows, cols = (int(size), int(size)) if np.ndim(size) == 0 else (int(size[0]), int(size[1]))
    cycles = np.hypot(*np.meshgrid(np.fft.fftfreq(cols) * cols, np.fft.fftfreq(rows) * rows))
    cycles[0, 0] = 1.0
    # What's coarser than `least` cycles goes to where that is, then fades out below it.
    gain = np.minimum(cycles / least, 1.0) ** (beta + 1.5)
    even = np.real(np.fft.ifft2(np.fft.fft2(tileable_noise(size, beta, seed)) * gain)).ravel()
    out, held = np.empty(even.size), np.sort(like, axis=None)
    out[np.argsort(even, kind="stable")] = held[(np.arange(even.size) * held.size) // even.size]
    return out.reshape(rows, cols)


def _mix(base: np.ndarray, variation: np.ndarray, amount: np.ndarray) -> np.ndarray:
    rgb = base[None, None, :] * (1 + (variation[..., None] - 0.5) * amount[None, None, :])
    return np.clip(rgb, 0, 255).astype(np.uint8)


def asphalt(size: int = 512, seed: int = 1) -> Image.Image:
    coarse = tileable_noise(size, 1.2, seed)
    grain = tileable_noise(size, 0.2, seed + 1)
    v = 0.55 * coarse + 0.45 * grain
    return Image.fromarray(_mix(np.array([92.0, 92.0, 96.0]), v, np.array([0.45, 0.45, 0.42])))


def _setts(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Small granite setts in arcs, 20 rows of ten to each metre-wide arc: how far each pixel is from its sett's edge (0 at
    the edge, 1 a quarter in), each sett's own shade, and where a joint is wide."""
    y, x = np.mgrid[0:size, 0:size] / size  # of the 2 m picture
    arc = np.floor(x * 2).astype(int)
    across = x * 2 - arc
    up = (y + 0.125 * (1 - (2 * across - 1) ** 2)) * 20  # rows of 0.1 m, a quarter of a metre higher in an arc's middle
    row = np.floor(up).astype(int) % 20
    along = across * 10 + 0.5 * (row % 2)
    n = np.floor(along).astype(int)
    shift = rng.uniform(-0.12, 0.12, (2, 20, 12))  # no two setts are of one size
    left, right = shift[arc, row, n], shift[arc, row, n + 1]
    t = (along - n - left) / (1 + right - left)
    return np.stack([t, up - np.floor(up)]), rng.uniform(0, 1, (2, 20, 12))[arc, row, n], None


def _herringbone(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blocks 0.2 by 0.1 m laid in a herringbone, as `_setts` has it."""
    y, x = np.mgrid[0:size, 0:size] * 20 / size  # squares of 0.1 m
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    m = (i - j) % 4
    lying = m < 2
    u = np.where(lying, x - i + (m == 1), x - i)
    v = np.where(lying, y - j, y - j + (m == 2))
    first = np.where(lying, (i - (m == 1)) % 20, i), np.where(lying, j, (j - (m == 2)) % 20)
    return np.stack([u / np.where(lying, 2, 1), v / np.where(lying, 1, 2)]), rng.uniform(0, 1, (20, 20))[first], lying


# How each kind of paving (`cobbles.KINDS`) looks: its stones' colour, how far that varies from one to the next, the
# joints' colour and width (of 0.1 m), and how rounded the stones are.
PAVING = {"setts": ((130.0, 128.0, 125.0), 0.30, (82.0, 78.0, 71.0), 0.09, 0.30),
          "blocks": ((132.0, 130.0, 126.0), 0.12, (96.0, 93.0, 87.0), 0.05, 0.10),
          "bricks": ((132.0, 88.0, 72.0), 0.24, (92.0, 82.0, 72.0), 0.06, 0.12)}


def paving(kind: str, size: int = 1024, seed: int = 61) -> Image.Image:
    """A street's setts, blocks or bricks, 2 m of it both ways (`cobbles.TILE_M`), repeating."""
    colour, varies, joint, gap, round_ = PAVING[kind]
    rng = np.random.default_rng(seed + sorted(PAVING).index(kind))
    (u, v), own, lying = (_setts if kind == "setts" else _herringbone)(size, rng)
    # Metres (of 0.1) to the stone's own nearest edge along each side.
    long_u = 1.0 if lying is None else np.where(lying, 2.0, 1.0)
    long_v = 1.0 if lying is None else np.where(lying, 1.0, 2.0)
    du, dv = np.minimum(u, 1 - u) * long_u, np.minimum(v, 1 - v) * long_v
    edge = np.minimum(du, dv) - round_ * np.exp(-(du + dv) / round_) * 0.35
    top = np.clip((edge - gap / 2) / max(round_, 0.05), 0, 1)
    on = np.clip((edge - gap / 2) * size / 20 / 1.5 + 0.5, 0, 1)[..., None]
    grain = 0.6 * tileable_noise(size, 0.5, seed + 7) + 0.4 * tileable_noise(size, 1.4, seed + 8)
    shade = (1 - varies / 2 + varies * own) * (0.80 + 0.20 * top) * (0.86 + 0.28 * grain)
    stone = np.array(colour) * shade[..., None]
    filled = np.array(joint) * (0.8 + 0.4 * grain[..., None])
    return Image.fromarray(np.clip(stone * on + filled * (1 - on), 0, 255).astype(np.uint8))


# The verge's and the pasture's patches (`even_noise`): at least this many across their texture, with ragged edges. How
# much of each is green, and how green, is as it was with one big patch: CSP's grass grows by it.
PATCHES, PATCH_BETA = 4.0, 1.2


def _grass_rgb(size: int | tuple[int, int], seed: int, name: str = "grass") -> np.ndarray:
    """The mown verge `grass`, green with a few dry patches; `verge_fading`, part cured all over (`_faded`); or `verge_moor`,
    grazed grass with a hill's tawny grass all through it."""
    patches = even_noise(size, PATCH_BETA, seed, PATCHES, tileable_noise(size, 1.6, seed))
    blades = tileable_noise(size, 0.4, seed + 1)
    v = 0.6 * patches + 0.4 * blades
    dry = even_noise(size, PATCH_BETA, seed + 2, PATCHES, tileable_noise(size, 2.0, seed + 2))[..., None]
    green = _mix(np.array([88.0, 118.0, 58.0]), v, np.array([0.5, 0.45, 0.5])).astype(float)
    straw = _mix(np.array([150.0, 140.0, 88.0]), v, np.array([0.35, 0.35, 0.4])).astype(float)
    if name == "verge_fading":
        return _faded(green, dry[..., 0])
    if name == "verge_moor":
        tawny = green.mean(axis=2, keepdims=True) / 88.0 * np.array([122.0, 108.0, 66.0])
        t = (0.3 + 0.5 * np.clip((_uniform(dry[..., 0]) - 0.2) * 1.5, 0, 1))[..., None]
        return green * (1 - t) + tawny * t
    t = np.clip((dry - 0.55) * 3, 0, 1)
    return green * (1 - t) + straw * t


def _faded(green: np.ndarray, dry: np.ndarray) -> np.ndarray:
    """Green grass part cured, as in Canberra or Hobart in January (`grass.FADING`): straw through all of it, from a third
    to nearly all by `dry`'s own patches, whose edges are soft. The green's light and dark stay."""
    straw = green.mean(axis=2, keepdims=True) / 88.0 * np.array([166.0, 151.0, 104.0])
    t = (0.32 + 0.6 * np.clip((_uniform(dry) - 0.2) * 1.5, 0, 1))[..., None]
    return np.clip(green * (1 - t) + straw * t, 0, 255)


def grass(size: int = 512, seed: int = 2) -> Image.Image:
    return Image.fromarray(_grass_rgb(size, seed).astype(np.uint8))


def _ground_layers(size: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The terrain texture's bare soil, its vegetation, and how much vegetation covers each pixel."""
    soil = even_noise(size, PATCH_BETA, seed, PATCHES, tileable_noise(512, 1.4, seed))
    cover = even_noise(size, PATCH_BETA, seed + 1, PATCHES, tileable_noise(512, 1.8, seed + 1))[..., None]
    v = 0.5 * soil + 0.5 * tileable_noise(size, 0.5, seed + 2)
    dirt = _mix(np.array([120.0, 104.0, 78.0]), v, np.array([0.45, 0.45, 0.45])).astype(float)
    veg = _mix(np.array([84.0, 104.0, 60.0]), v, np.array([0.45, 0.4, 0.45])).astype(float)
    return dirt, veg, np.clip((cover - 0.4) * 2.5, 0, 1)


def ground(size: int = 1024, seed: int = 3) -> Image.Image:
    dirt, veg, t = _ground_layers(size, seed)
    return Image.fromarray((dirt * (1 - t) + veg * t).astype(np.uint8))


def verge_fading(size: int = 512, seed: int = 2) -> Image.Image:
    return Image.fromarray(_grass_rgb(size, seed, "verge_fading").astype(np.uint8))


def verge_moor(size: int = 512, seed: int = 2) -> Image.Image:
    return Image.fromarray(_grass_rgb(size, seed, "verge_moor").astype(np.uint8))


def ground_fading(size: int = 1024, seed: int = 3) -> Image.Image:
    """`ground` with its vegetation part cured."""
    dirt, veg, t = _ground_layers(size, seed)
    veg = _faded(veg, even_noise(size, PATCH_BETA, seed + 40, PATCHES, tileable_noise(512, 1.6, seed + 40)))
    return Image.fromarray((dirt * (1 - t) + veg * t).astype(np.uint8))


# The ground of each grass class (`core.grass`): a base colour, then patches over it, each as (colour, share of the
# texture, noise exponent: higher makes bigger, smoother patches). CSP's Grass FX colours its blades from the ground
# under them and grows them only where that colour passes the class's mask, so the patches decide where grass
# grows as well as how the class looks beyond the grass. A class's texture repeats every 16 m with warped
# coordinates (`mesh.warped_uv`), and its patches are small beside that (exponents near 1): with one big patch a
# repeat, the repeat itself shows as rows across open ground. Pasture and towns use today's `ground`. Starting
# points, to tune in game with the Grass FX debug app (`docs/known-issues.md`).
GROUND_COVERS = {
    # Saltmarsh, cushion moor and other short herbland: green and fine, hardly any dry patches.
    "ground_short": ((82, 124, 54), (((104, 136, 66), 0.3, 0.9), ((146, 140, 92), 0.05, 1.2))),
    # Native grassland: straw, olive and blue-green tussocks, with a little bare soil.
    "ground_tussock": ((158, 146, 96), (((124, 124, 76), 0.35, 1.0), ((110, 122, 96), 0.2, 1.1),
                                         ((122, 108, 82), 0.06, 0.9))),
    # Buttongrass moorland: olive-tan, with small dark peat pools that stay bare (below the configuration's
    # luminance).
    "ground_moor": ((136, 124, 80), (((112, 114, 66), 0.3, 1.0), ((48, 40, 32), 0.14, 0.9),
                                      ((164, 148, 100), 0.12, 0.8))),
    # Sedgeland and wetland: dark green, with water-dark patches.
    "ground_wet": ((60, 82, 46), (((86, 96, 54), 0.25, 1.0), ((34, 42, 36), 0.16, 1.0))),
    # Bracken fernland: green-brown, with russet dead fronds.
    "ground_bracken": ((92, 100, 54), (((124, 90, 56), 0.3, 1.1), ((64, 86, 42), 0.15, 0.9))),
    # Regrowth, weeds and easements: rank grass between pasture and bracken, with scrub.
    "ground_rough": ((88, 108, 58), (((142, 132, 88), 0.15, 1.1), ((118, 90, 58), 0.12, 1.0),
                                      ((62, 80, 46), 0.15, 1.1))),
    # Grassy woodland: mostly leaf litter, with straw-green grassy patches.
    "ground_woodland": ((116, 98, 74), (((110, 114, 68), 0.35, 1.1), ((76, 64, 50), 0.1, 0.9),
                                         ((136, 126, 110), 0.06, 0.6))),
    # Forest, plantation and scrub floor: grey-brown litter and bark flakes.
    "ground_forest": ((96, 82, 64), (((66, 56, 46), 0.25, 1.0), ((134, 120, 100), 0.06, 0.6))),
    # Forest seen from afar, where it has few or no trees: a dark canopy green.
    "ground_canopy": ((46, 62, 38), (((34, 46, 30), 0.3, 1.1), ((60, 78, 46), 0.15, 1.0))),
    # Sand, mud, rock and pans.
    "ground_bare": ((150, 142, 124), (((124, 122, 116), 0.3, 1.1), ((98, 92, 82), 0.1, 0.9))),
    # The mainland's (`core.landcover`), added after Tasmania's so those keep their seeds. The arid ones are red
    # ground that fails the grass mask, with patches that pass it where the class grows something: the blades take
    # the patches' colour (`grass.ARID`).
    # Spinifex, open and under trees: red-orange sand with olive-straw hummock patches and a little dark litter.
    "ground_hummock": ((186, 102, 58), (((156, 148, 96), 0.45, 1.0), ((92, 70, 50), 0.05, 0.9))),
    # Saltbush and bluebush: red-brown loam with silver-grey shrub patches and dark gibber stones.
    "ground_chenopod": ((160, 108, 76), (((148, 154, 130), 0.35, 1.0), ((72, 58, 50), 0.08, 0.7))),
    # Mallee and arid scrub, and forest in the arid look: red-brown litter, grey-green low shrubs, pale bark strips.
    "ground_scrub_red": ((138, 92, 64), (((104, 112, 88), 0.2, 1.0), ((178, 162, 138), 0.06, 0.6))),
    # Mulga: red soil with straw tussock patches and litter.
    "ground_mulga": ((172, 104, 66), (((170, 152, 98), 0.25, 1.0), ((112, 82, 60), 0.1, 0.9))),
    # Red sand, rock and claypan: paler patches and rock.
    "ground_bare_red": ((190, 108, 62), (((206, 142, 96), 0.25, 1.1), ((122, 98, 86), 0.08, 0.8))),
    # Salt lakes and pans: a white-grey crust with damp grey.
    "ground_salt": ((214, 210, 198), (((172, 170, 162), 0.25, 1.2), ((196, 186, 168), 0.1, 0.9))),
    # Cleared grazing land in the arid look: straw-olive with red-brown soil.
    "ground_pasture_dry": ((164, 150, 98), (((150, 104, 72), 0.25, 1.0), ((132, 132, 84), 0.15, 1.0))),
    # Cropping: stubble straw with soil and a little green regrowth. No rows (a paddock's direction isn't known).
    "ground_crop": ((186, 166, 112), (((138, 112, 84), 0.15, 0.9), ((120, 130, 80), 0.06, 0.8))),
    # Heath: grey-green with pale sand and dark shrub mottle.
    "ground_heath": ((104, 112, 84), (((196, 186, 160), 0.2, 1.0), ((64, 72, 52), 0.2, 1.0))),
    # Alpine herbfield and snow grass: pale yellow-green, herb green, and bright grey rock outside the mask.
    "ground_alpine": ((150, 156, 104), (((110, 130, 70), 0.25, 1.0), ((178, 178, 174), 0.08, 0.8))),
    # The tropical savanna in the dry season (`grass.SAVANNA_LOOK`): cured straw grass, leaf litter and red-brown earth.
    "ground_savanna": ((184, 166, 126), (((152, 109, 78), 0.28, 1.3), ((122, 98, 70), 0.15, 0.9),
                                          ((156, 148, 102), 0.08, 1.0))),
    # Its mown verge: straw with a little green left, and earth showing.
    "verge_savanna": ((178, 161, 118), (((160, 149, 104), 0.12, 1.1), ((158, 126, 92), 0.12, 0.9))),
    # A leafy crop (potatoes, poppies, peas) closing over brown earth.
    "ground_crop_green": ((78, 106, 52), (((104, 82, 60), 0.18, 0.7), ((98, 126, 66), 0.2, 0.9))),
    # The arid look's mown verge (`grass.ARID`): cured grass, thin enough that the red soil shows.
    "verge_arid": ((176, 148, 100), (((170, 106, 68), 0.35, 1.2), ((150, 142, 98), 0.1, 1.0))),
    # Where the south's grass is straw in midsummer (`grass.STRAW`): its paddocks, with some brown soil and olive; and
    # regrowth and weeds, straw with the shrubs' olive and soil.
    "ground_straw": ((174, 156, 109), (((134, 110, 82), 0.12, 1.0), ((144, 138, 90), 0.18, 1.2))),
    "ground_rough_dry": ((158, 142, 96), (((108, 110, 66), 0.25, 1.1), ((118, 90, 58), 0.12, 1.0))),
    # A city centre's ground (`core.paved`): worn concrete and asphalt, patched and stained. An estimate.
    "ground_paved": ((126, 125, 121), (((112, 112, 110), 0.35, 1.5), ((140, 138, 132), 0.15, 1.4),
                                       ((102, 100, 96), 0.04, 1.0))),
    # Streets, driveways and car parks beside the road (`core.streets`): asphalt, the road's own grey, with older patches.
    "ground_street": ((90, 90, 94), (((82, 82, 85), 0.3, 1.5), ((98, 98, 101), 0.15, 1.3))),
    # And the unsealed ones: the gravel road's colour.
    "ground_gravel": ((150, 134, 107), (((134, 120, 95), 0.3, 1.3), ((160, 146, 120), 0.12, 1.1))),
    # Sports grounds (`core.sports_grounds`): a mown oval, watered greener than the paddocks, in patches small enough
    # not to show the repeat; and a painted court.
    "ground_oval": ((88, 122, 58), (((104, 132, 68), 0.3, 0.7), ((126, 130, 80), 0.05, 0.6))),
    "ground_court": ((72, 108, 88), (((66, 101, 82), 0.3, 1.6), ((80, 114, 94), 0.12, 1.3))),
    # Beaches and other mapped sand (`core.sand`): pale quartz sand, a little darker where it's damp or trodden.
    "ground_sand": ((206, 190, 156), (((192, 174, 138), 0.3, 1.4), ((216, 203, 174), 0.15, 1.2))),
    # Native grassland and grassy woodland in the months when the grass there is green (`core.grass_year`): new green
    # through last summer's straw, and through all but a quarter of the litter (at half of it, the slopes stayed brown in
    # game beside a green verge).
    "ground_tussock_green": ((112, 126, 66), (((140, 136, 84), 0.25, 1.0), ((94, 114, 66), 0.25, 1.1),
                                               ((122, 108, 82), 0.05, 0.9))),
    "ground_woodland_green": ((104, 120, 64), (((106, 92, 68), 0.28, 1.1), ((86, 110, 54), 0.25, 1.0),
                                                ((136, 126, 110), 0.04, 0.6))),
    # Europe's (`grass.EUROPE`). A grazed field that is green all summer, thicker than Tasmania's town lawns, with the
    # darker tufts the animals leave.
    "ground_meadow": ((92, 124, 54), (((108, 136, 64), 0.35, 1.1), ((74, 106, 46), 0.2, 1.0), ((134, 132, 78), 0.05, 1.1))),
    # Wild hill grass (purple moor grass, mat grass): olive, with last year's straw through it.
    "ground_hill_grass": ((130, 134, 76), (((154, 146, 94), 0.28, 1.0), ((100, 116, 60), 0.25, 1.1), ((86, 80, 54), 0.05, 0.8))),
    # Heather, out of flower but for some of it: brown and dark, with grass and moss between.
    "ground_heather": ((88, 78, 58), (((110, 86, 88), 0.22, 1.0), ((100, 110, 62), 0.28, 1.0), ((62, 56, 46), 0.15, 0.9))),
    # An alpine meadow: short green grass, a little straw and grey stones; and the rock and scree over it.
    "ground_alp": ((106, 128, 62), (((90, 116, 54), 0.28, 1.1), ((140, 140, 88), 0.18, 1.0), ((158, 158, 152), 0.05, 0.7))),
    "ground_scree": ((142, 142, 138), (((116, 116, 114), 0.3, 1.1), ((168, 168, 162), 0.15, 0.8), ((112, 122, 80), 0.06, 0.9))),
    # The red rock country of Utah and Arizona (`grass.RED_ROCK`): sandstone and its sand, paler than Australia's red.
    "ground_bare_sandstone": ((202, 146, 110), (((220, 180, 146), 0.25, 1.1), ((142, 114, 98), 0.08, 0.8))),
}
PATCH_EDGE = 0.12  # how soft a patch's edge is, as a share of the pixels ranked across it
# The ground classes' textures are 1024 px: 1.6 cm a texel at their 16 m repeat. At 512 px a forest floor on a steep
# cutting showed 5-7 cm texels and DXT1 blocks of 20-30 cm. Each is about 0.5 MB deflated in each KN5 that uses it.
GROUND_COVER_PX = 1024


def ground_cover(name: str, size: int | tuple[int, int] = GROUND_COVER_PX, seed: int | None = None) -> Image.Image:
    """The ground texture `name` from GROUND_COVERS: tileable, a base colour with each patch layer over it."""
    base, patches = GROUND_COVERS[name]
    seed = 50 + 20 * list(GROUND_COVERS).index(name) if seed is None else seed
    coarse = tileable_noise(size, 1.5, seed)
    grain = 0.55 * even_noise(size, 1.5, seed, PATCHES, coarse) + 0.45 * tileable_noise(size, 0.4, seed + 1)
    rgb = _mix(np.array(base, dtype=float), grain, np.full(3, 0.4)).astype(float)
    for k, (colour, share, beta) in enumerate(patches):
        rank = _uniform(even_noise(size, beta, seed + 2 + k, PATCHES, tileable_noise(size, beta, seed + 2 + k)))
        t = np.clip((rank - (1 - share)) / PATCH_EDGE + 0.5, 0.0, 1.0)[..., None]  # about `share` of the pixels
        rgb = rgb * (1 - t) + _mix(np.array(colour, dtype=float), grain, np.full(3, 0.35)) * t
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


# Bush growing back, from outside: its clumps' greens over their leaves' own (`sprites.bush_sprays`), as what they're
# multiplied by. Dark: ground is lit more than Tree FX's leaves are, and lighter read as yellow moss beside the bushes.
BUSH_TINTS = ((0.45, 0.51, 0.57), (0.4, 0.47, 0.5), (0.51, 0.54, 0.6), (0.37, 0.44, 0.49), (0.49, 0.53, 0.54))
BUSH_CLUMPS, BUSH_CLUMP_M = 9000, (0.5, 1.1)  # how many in the picture, and how wide
BUSH_LIGHT = (0.55, 1.4)  # from its hollows to its high crowns, in patches 1 to 6 m across: what shows from far off


def ground_bush(size: int = GROUND_COVER_PX, seed: int = 283, across_m: float = 32.0) -> Image.Image:
    """New Zealand's low bush between the bushes that stand on it (`core.shrubs`): the same leaves in clumps about a metre
    across, in darker and lighter patches. Flat green reads as a paddock from the road, however dark, and crowns 2 m across,
    each lit on top, as mossy boulders (Remutaka Hill, in game)."""
    from mapcreator.core import sprites

    rng, px = np.random.default_rng(seed), size / across_m
    sheet, cell = sprites.bush_sprays(), sprites.SHRUB_CELL
    small = 2 * int(BUSH_CLUMP_M[1] * px)
    leaves = [np.asarray(sheet.crop((k * cell, 0, (k + 1) * cell, cell)).resize((small, small), Image.Resampling.BOX),
                         dtype=np.float32) for k in range(2)]
    patches = gaussian_filter(tileable_noise(size, 1.3, seed + 1), 0.4 * px, mode="wrap")
    # No patch wider than about 6 m, or it shows in rows across a hill, once in every repeat.
    patches = np.interp(_uniform(patches - uniform_filter(patches, int(6 * px), mode="wrap")), (0.0, 1.0), BUSH_LIGHT)
    out = Image.new("RGB", (size, size), (18, 25, 16))
    for wide in rng.uniform(*BUSH_CLUMP_M, BUSH_CLUMPS):
        x, y = (int(v) for v in rng.integers(0, size, 2))
        one = leaves[int(rng.random() < 0.2)].copy()
        tint = np.array(BUSH_TINTS[int(rng.integers(len(BUSH_TINTS)))]) * rng.uniform(0.85, 1.12)
        px_wide = max(int(wide * px), 4)
        half = int(0.7 * px_wide)
        one[..., :3] *= tint * patches[(y + half) % size, (x + half) % size]
        stamp = Image.fromarray(np.clip(one, 0, 255).astype(np.uint8), "RGBA").resize((px_wide, px_wide), Image.Resampling.BOX)
        stamp = stamp.rotate(float(rng.uniform(0, 360)), Image.Resampling.BILINEAR, expand=True)
        for i in (x, x - size):
            for j in (y, y - size):
                out.paste(stamp, (i, j), stamp)
    return out


def _streaks(size: int, beta: float, stretch: float, seed: int) -> np.ndarray:
    """Tileable noise drawn out `stretch` times longer down the columns than across them, in [0, 1]: streaks
    running along v, which on a cut batter (`classmap.road_uv`) is up and down the face."""
    rng = np.random.default_rng(seed)
    fx, fy = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size))
    radius = np.hypot(fx, fy * stretch)
    radius[0, 0] = 1.0
    spectrum = np.fft.fft2(rng.normal(size=(size, size))) / radius**beta
    spectrum[0, 0] = 0
    out = np.real(np.fft.ifft2(spectrum))
    out -= out.min()
    return out / max(out.max(), 1e-12)


# A cut batter's colours: its earth, the streaks washed down it, and its pale weathered bands.
CUT_CLAY = ((142.0, 110.0, 80.0), (92.0, 72.0, 56.0), (170.0, 146.0, 112.0))
# In the arid look (`grass.ARID`): red-orange rock and earth.
CUT_RED = ((168.0, 92.0, 56.0), (110.0, 60.0, 42.0), (196.0, 140.0, 100.0))
# In Europe's (`grass.EUROPE`): grey stone, mossed over.
CUT_GREY = ((116.0, 112.0, 98.0), (78.0, 84.0, 58.0), (146.0, 142.0, 130.0))
CUT_SANDSTONE = ((190.0, 130.0, 96.0), (138.0, 90.0, 68.0), (212.0, 174.0, 140.0))  # in Utah's (`grass.RED_ROCK`)


def ground_cut(size: int = GROUND_COVER_PX, seed: int = 251, colours=CUT_CLAY, drawn: float = 6.0) -> Image.Image:
    """A cut batter's bare earth (`grass.CUT`): clay brown, with darker streaks washed down the face, paler
    weathered bands, and stones. One texture a look (`CUT_RED` in the arid one): nothing in the pipeline says what
    rock a cutting is in.

    The streaks are spread evenly: their noise less its own mean over a sixth of the tile (about 2.7 m at the
    cut's 16 m repeat), so every piece of a face 5 m long has a fair share of them. Left to the noise, one 5 m
    piece of the tile had 7 % streaks to the tile's 25 %, and where a short cut stood framed by darker forest floor
    it read as a flat, pale tan panel (Strickland Avenue, 24 Nov 2026). The pale bands are narrow and few for the
    same reason.

    `drawn` is how many times longer than wide the streaks are. Europe's are moss, which grows in patches: six times as
    long, they looked like grass pulled down the bank (the Furka Pass, Dec 2026)."""
    grain = 0.55 * tileable_noise(size, 1.5, seed) + 0.45 * tileable_noise(size, 0.4, seed + 1)
    earth, streak, band = colours
    rgb = _mix(np.array(earth), grain, np.full(3, 0.4)).astype(float)
    wash = _streaks(size, 0.9, drawn, seed + 2)
    wash = _uniform(wash - uniform_filter(wash, size // 6, mode="wrap"))
    dark = np.clip((wash - 0.75) / PATCH_EDGE + 0.5, 0.0, 1.0)[..., None]  # about a quarter, in streaks
    rgb = rgb * (1 - 0.8 * dark) + _mix(np.array(streak), grain, np.full(3, 0.3)) * 0.8 * dark
    pale = np.clip((_uniform(_streaks(size, 1.1, drawn, seed + 3)) - 0.92) / PATCH_EDGE + 0.5, 0.0, 1.0)[..., None]
    rgb = rgb * (1 - 0.6 * pale) + _mix(np.array(band), grain, np.full(3, 0.3)) * 0.6 * pale
    pebbles = _uniform(tileable_noise(size, 0.8, seed + 4))
    for colour, lo, hi in (((178, 170, 156), 0.96, 1.0), ((62, 56, 50), 0.0, 0.03)):  # pale and dark stones
        t = ((pebbles >= lo) & (pebbles <= hi))[..., None]
        rgb = np.where(t, _mix(np.array(colour, dtype=float), grain, np.full(3, 0.3)), rgb)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def _blocks(im: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="DDS", pixel_format=fmt)
    data = buf.getvalue()
    header = 148 if data[84:88] == b"DX10" else 128
    return data[header:]


BETWEEN_ALPHA = 64


def _uprights(level: Image.Image, solid: Image.Image, top: float, foot: float) -> Image.Image:
    """`level`, one of a cut-out's smaller sizes, with its bars still there from `top` to `foot` of its height.

    A bar narrower than one of its pixels leaves that pixel mostly clear, and the game draws nothing where a cut-out is
    under half solid: from 40 m a fence's bars were gone and its top rail floated along by itself. Here whole pixels are
    solid, as many in a row as the share of it that's solid in the full-size alpha (`solid`), each as near as can be to
    a real bar. The rest are BETWEEN_ALPHA solid: the game blends one size into the next, whose bars stand elsewhere, and
    between two sizes most would drop under half again."""
    share = np.asarray(solid.convert("F").resize(level.size, Image.Resampling.BOX), float) / 255.0
    so_far = np.floor(np.cumsum(share, axis=1) + 0.5 + 1e-4)
    a = np.asarray(level).copy()
    rows = slice(round(top * len(a)), round(foot * len(a)))
    a[rows, :, 3] = np.where(np.diff(so_far, axis=1, prepend=0.0) > 0, 255, BETWEEN_ALPHA)[rows]
    return Image.fromarray(a, "RGBA")


def sizes(im: Image.Image, fill=None, uprights=None):
    """A picture and its smaller sizes, each half the last, until one side is 4 px.

    A picture with alpha is downsized with alpha premultiplied and then un-premultiplied, so transparent pixels never
    bleed dark into a sprite's edges. `fill`, if given, takes each size and returns it with its transparent pixels' colour
    set, before it's encoded: the samples beside a sprite's edge then blend into its own colour, not black.
    `uprights`, if given, is the part of a cut-out's height (from, to; 0 to 1) that shows upright bars (`_uprights`).
    """
    cur, first = im, True
    while True:
        if fill is not None:
            cur = fill(cur)
        yield cur if uprights is None or first else _uprights(cur, im.getchannel("A"), *uprights)
        if min(cur.size) <= 4:
            return
        size, first = (max(4, cur.size[0] // 2), max(4, cur.size[1] // 2)), False
        if im.mode == "RGBA":
            cur = cur.convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")
        else:
            cur = cur.resize(size, Image.Resampling.LANCZOS)


def to_dds(im: Image.Image, fmt: str = "DXT1", fill=None, uprights=None) -> bytes:
    """DXT1 (opaque) or DXT5 (with alpha) DDS with a mip chain down to 4 px. `fill` and `uprights`: as `sizes` has them."""
    if fmt not in ("DXT1", "DXT5"):
        raise ValueError(f"unsupported DDS format {fmt}")
    w, h = im.size
    if w % 4 or h % 4:
        raise ValueError("DXT textures need sides divisible by 4")
    levels = [_blocks(s, fmt) for s in sizes(im.convert("RGB" if fmt == "DXT1" else "RGBA"), fill, uprights)]
    block = 8 if fmt == "DXT1" else 16
    linear = ((w + 3) // 4) * ((h + 3) // 4) * block
    header = b"DDS " + struct.pack("<7I", 124, DDS_HEADER_FLAGS, h, w, linear, 0, len(levels))
    header += b"\0" * 44
    header += struct.pack("<2I", 32, 0x4) + fmt.encode() + b"\0" * 20
    header += struct.pack("<5I", DDS_CAPS, 0, 0, 0, 0)
    assert len(header) == 128
    return header + b"".join(levels)


def to_dds_dxt1(im: Image.Image) -> bytes:
    return to_dds(im, "DXT1")


ROAD_TILE_M = 12.0  # one texture repeat along the road: a 3 m dash and a 9 m gap (Australian rural centre line)
LINE_W_M = 0.10
EDGE_INSET_M = 0.15
DASH_M = 3.0
CENTRE_CLEAR_U = 0.02  # past the dashed centre line's edge, with room for the texture's smaller mips
# The carriageway each sealed texture is drawn for: u = 0..1 stretches it to the road's real width.
ROAD_MARKED_WIDTH_M = 6.4
ROAD_PLAIN_WIDTH_M = 4.0
ROAD_RACE_WIDTH_M = 10.0
RACE_LINE_W_M = 0.15


def _sealed(width_m: float, size: int, seed: int, centre_line: bool, line_m: float = LINE_W_M) -> Image.Image:
    img = np.asarray(asphalt(size, seed)).astype(float)
    u = (np.arange(size) + 0.5) / size
    v = (np.arange(size) + 0.5) / size
    paint = np.zeros((size, size), dtype=bool)
    half_line = line_m / width_m / 2
    for centre in (EDGE_INSET_M / width_m, 1 - EDGE_INSET_M / width_m):
        paint[:, np.abs(u - centre) <= half_line] = True
    if centre_line:
        dash_rows = v < DASH_M / ROAD_TILE_M
        paint[np.ix_(dash_rows, np.abs(u - 0.5) <= half_line)] = True
    wear = tileable_noise(size, 0.8, seed + 9)
    white = np.array([225.0, 225.0, 218.0]) * (0.88 + 0.12 * wear)[..., None]
    img[paint] = white[paint]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def road_marked(width_m: float = ROAD_MARKED_WIDTH_M, size: int = 512, seed: int = 1) -> Image.Image:
    """Asphalt with white edge lines and a dashed centre line.

    The road mesh stretches u = 0..1 across the carriageway and repeats the
    texture every ROAD_TILE_M along it, so markings sit on the real edges
    whatever the road's width (line widths scale a little with it).
    """
    return _sealed(width_m, size, seed, centre_line=True)


def road_plain(width_m: float = ROAD_PLAIN_WIDTH_M, size: int = 512, seed: int = 1) -> Image.Image:
    """Asphalt with edge lines and no centre line, for single-lane seals (`lanes=1` or `lane_markings=no`).
    Australian narrow seals generally carry no centre line; most single-lane ones in Tasmania have no edge lines
    either, but v1 keeps them."""
    return _sealed(width_m, size, seed, centre_line=False)


def road_race(width_m: float = ROAD_RACE_WIDTH_M, size: int = 1024, seed: int = 1) -> Image.Image:
    """A race track's asphalt: a white line along each edge, wider than a road's, and nothing down the middle. What else
    is painted on it is `core.race`'s."""
    return _sealed(width_m, size, seed, centre_line=False, line_m=RACE_LINE_W_M)


ROAD_FADE_SIZE = (1024, 256)  # (rows along the road, columns across it)
ROAD_FADE_M = 72.0  # its length: a whole number of repeats of every road texture


def road_fade(road: str, size: tuple[int, int] = ROAD_FADE_SIZE, seed: int = 53) -> Image.Image:
    """The last ROAD_FADE_M of a road seen from far off (`crossing_roads.fade_meshes`), once from where it starts to
    fade (v = 0) to its end (v = 1): the road texture `road` from LIBRARY, repeated as along the road, with an alpha
    that falls from 1 to 0 a repeat short of the end (a road's own end falls up to a repeat short of it). The edges go
    first and unevenly, as grass grows in over a road, so neither a square end nor two ruled sides are left. Blended
    (RGBA)."""
    rows, cols = size
    tile_m = GRAVEL_TILE_M if road.startswith(("gravel", "dirt")) else ROAD_TILE_M
    repeats = int(round(ROAD_FADE_M / tile_m))
    one = LIBRARY[road]().convert("RGB")
    w, h = cols, one.size[1] * cols // one.size[0]
    one = one.resize((w, h), Image.Resampling.LANCZOS)
    strip = Image.new("RGB", (w, h * repeats))
    for k in range(repeats):
        strip.paste(one, (0, k * h))
    strip = strip.resize((cols, rows), Image.Resampling.LANCZOS)
    t = (np.arange(rows) + 0.5) / rows * ROAD_FADE_M / (ROAD_FADE_M - tile_m)
    u = (np.arange(cols) + 0.5) / cols
    middle = np.clip(np.minimum(u, 1 - u) / 0.3, 0.0, 1.0)[None, :]  # 0 at either edge, 1 from 0.3 in
    left = 1.0 - t[:, None] * (1.25 - 0.25 * middle)  # the edges are gone at 0.8 of the way
    left = left + (tileable_noise(size, 1.6, seed) - 0.5) * 0.35 * np.clip(4 * t * (1 - t), 0, 1)[:, None]
    a = np.clip(left, 0.0, 1.0)
    a = np.where(t[:, None] >= 1.0, 0.0, a * a * (3 - 2 * a))
    return Image.fromarray(np.dstack([np.asarray(strip), np.round(a * 255).astype(np.uint8)]), "RGBA")


def edge_line_u(texture: str) -> float:
    """How far in from u = 0 a sealed texture's edge line reaches (and out from u = 1 on the other side): its
    outer edge, as a share of the carriageway. 0 for a texture with no edge lines."""
    width = {"road_marked": ROAD_MARKED_WIDTH_M, "road_plain": ROAD_PLAIN_WIDTH_M}.get(texture)
    return 0.0 if width is None else (EDGE_INSET_M + LINE_W_M / 2) / width


GRAVEL_TILE_M = 24.0  # one gravel repeat along the road: twice ROAD_TILE_M, so the period shows less
GRAVEL_SIZE = (2048, 512)  # (rows along the road, columns across it): 1.2 cm per pixel along, 0.9-1.2 cm across
GRAVEL_WIDTH_M = {1: 4.5, 2: 6.0}  # the carriageway each layout is drawn for; u = 0..1 stretches it to the road's
# The palette comes from the CC0 photo texture "gravel_ground_01" on Poly Haven (diffuse, 1k; Nov 2026): the mean of
# its greyer and browner halves (split by saturation after a 12 px blur), and of its lightest 5% and darkest 4% of
# pixels for stones. A grey-brown, as Tasmanian dolerite gravel is (to confirm in game). No pixels are copied.
GRAVEL_GREY = np.array([149.0, 135.0, 111.0])
GRAVEL_BROWN = np.array([144.0, 127.0, 98.0])
STONE_LIGHT = np.array([190.0, 177.0, 156.0])
STONE_DARK = np.array([98.0, 80.0, 50.0])
# Dirt (`dirt_road`): the gravel's palette made darker and browner, towards forest soil (a rally mod's dark forest
# soil is #362E20, CSP's generic dirt #998865; GRAVEL_ROADS research §3.4), with fewer, darker stones. Derived, not
# measured: to check in game beside the gravel.
DIRT_GREY = np.array([118.0, 103.0, 82.0])
DIRT_BROWN = np.array([110.0, 90.0, 64.0])
DIRT_STONE_LIGHT = np.array([160.0, 146.0, 124.0])
DIRT_STONE_DARK = np.array([70.0, 56.0, 36.0])
WHEEL_PATH_FROM_LANE_CENTRE_M = 0.8
WHEEL_PATH_HALF_M = 0.25  # each wheel path about 0.5 m wide
GRASS_STRIP_HALF_M = 0.15  # a single-lane road's centre strip, about 0.3 m wide


def _band(x: np.ndarray, centre: float, half: float, soft: float) -> np.ndarray:
    """A soft-edged stripe along the road: 1 up to `half - soft` from `centre`, easing to 0 at `half + soft`."""
    t = np.clip((half + soft - np.abs(x - centre)) / (2 * soft), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _uniform(a: np.ndarray) -> np.ndarray:
    """Each value's rank, scaled to [0, 1): thresholds on it pick an exact share of the pixels."""
    flat = a.ravel()
    out = np.empty(flat.size)
    out[flat.argsort(kind="stable")] = np.arange(flat.size) / flat.size
    return out.reshape(a.shape)


@dataclass(frozen=True)
class LooseLook:
    """What tells one loose road texture from another (`_loose_road`): its palette, how patchy its brightness is, how
    much darker its wheel paths are and lighter its ridges, how many stones it has (shares of the pixels, light and
    dark), and how much of it is potholed and how dark."""
    grey: np.ndarray
    brown: np.ndarray
    stone_light: np.ndarray
    stone_dark: np.ndarray
    patchy: float = 0.35
    path_dark: float = 0.06
    ridge_light: float = 0.04
    light_share: float = 0.055
    dark_share: float = 0.035
    hole_quantile: float = 0.993
    hole_dark: float = 0.18
    grass: str = "grass"  # what a single-lane road's strip and edges grow: `grass`, `verge_fading` or one of GROUND_COVERS


GRAVEL_LOOK = LooseLook(GRAVEL_GREY, GRAVEL_BROWN, STONE_LIGHT, STONE_DARK)
# Looser than the gravel: blotchier, deeper-rutted wheel paths, fewer stones (fines and soil, not a laid pavement) and
# more potholes.
DIRT_LOOK = LooseLook(DIRT_GREY, DIRT_BROWN, DIRT_STONE_LIGHT, DIRT_STONE_DARK, patchy=0.5, path_dark=0.11,
                      ridge_light=0.06, light_share=0.025, dark_share=0.03, hole_quantile=0.985, hole_dark=0.25)
# Dry country's (`grass.Look.roads`), by the end of its texture's name. "_fading" and "_dry": the same road, its grass
# part or all cured. "_red": red ground's, in the arid and savanna looks, as an unsealed road there is made of the
# ground beside it. The red is `ground_mulga`'s and `ground_hummock`'s, less strong; an estimate, to check in game.
DRY_LOOKS = {
    "gravel_road_fading": replace(GRAVEL_LOOK, grass="verge_fading"),
    "dirt_road_fading": replace(DIRT_LOOK, grass="verge_fading"),
    "gravel_road_dry": replace(GRAVEL_LOOK, grass="verge_savanna"),
    "dirt_road_dry": replace(DIRT_LOOK, grass="verge_savanna"),
    "gravel_road_red": replace(GRAVEL_LOOK, grey=np.array([170.0, 122.0, 88.0]), brown=np.array([162.0, 102.0, 68.0]),
                               stone_light=np.array([196.0, 158.0, 126.0]), stone_dark=np.array([104.0, 64.0, 42.0]),
                               grass="verge_arid"),
    "dirt_road_red": replace(DIRT_LOOK, grey=np.array([150.0, 100.0, 70.0]), brown=np.array([142.0, 82.0, 52.0]),
                             stone_light=np.array([176.0, 134.0, 104.0]), stone_dark=np.array([86.0, 50.0, 34.0]),
                             grass="verge_arid"),
}


def gravel_road(lanes: int = 2, size: tuple[int, int] = GRAVEL_SIZE, seed: int = 41) -> Image.Image:
    """A gravel road seen from above: u = 0..1 across the carriageway (as `road_marked`), repeating every
    GRAVEL_TILE_M along it. Every layer is periodic along the road, so the texture tiles without a seam.

    - **Base:** a grey and a brown mixed by low-frequency noise, with brightness patches and grain.
    - **Stones:** the lightest 5.5% and darkest 3.5% of mid-frequency noise, 1-3 px (1-3 cm) each.
    - **Wheel paths:** a pair per lane, 0.8 m either side of its centre and about 0.5 m wide: compacted fines,
      6% darker, with 30% of the stones.
    - **Loose ridges:** between the paths of a pair, between the lanes, and within 0.4 m of each edge: a touch
      lighter, with 180% of the stones.
    - **Potholes:** a few darker patches in the running surface.
    - **One lane only:** a patchy grass strip about 0.3 m wide down the middle and green fringes at the edges,
      coloured as the `grass` texture. CSP's Grass FX grows blades on green, so with the material in
      `GRASS_MATERIALS` they grow there and nowhere else on the road.
    """
    return _loose_road(GRAVEL_LOOK, lanes, size, seed)


def dirt_road(lanes: int = 2, size: tuple[int, int] = GRAVEL_SIZE, seed: int = 43) -> Image.Image:
    """A dirt road or soft track seen from above (the DIRT surface, `core.package`): the gravel's generator
    (`gravel_road`) with `DIRT_LOOK`, darker and looser. The same wheel paths, ridges and (one lane) grass strip, in
    the same places, so a stub's throat takes the same band of it (`stubs.THROAT_U`)."""
    return _loose_road(DIRT_LOOK, lanes, size, seed)


def dirt_road_narrow() -> Image.Image:
    """`dirt_road` for a single-lane road or track: one pair of wheel paths, and the grass strip."""
    return dirt_road(lanes=1)


DAMP_M = 48.0  # one repeat of a damp road's texture along it: a whole number of every road texture's own
DAMP_DARK = 0.42  # how much darker the dampest of it is
MOSS = np.array([62.0, 78.0, 38.0])
LITTER = (np.array([104.0, 72.0, 42.0]), np.array([70.0, 48.0, 30.0]), np.array([132.0, 100.0, 58.0]))


def damp_road(road: str, kind: str = "full", seed: int = 71) -> Image.Image:
    """DAMP_M of the road texture `road` from LIBRARY, damp from the shade over it (`core.damp`): dark in soft patches,
    the wheel paths a little drier, with moss along its edges and leaf litter mostly there too. `kind`: "full", which
    repeats; the change from dry to damp ("in") or back ("out"), along which the damp patches grow from the edges; or
    "ends", the two one after the other, dry at both edges so that it repeats too.
    The road's paint shows through it, dulled."""
    if kind == "ends":
        return Image.fromarray(np.concatenate([np.asarray(damp_road(road, k, seed)) for k in ("in", "out")]))
    loose = road.startswith(("gravel", "dirt"))
    one = LIBRARY[road]().convert("RGB")
    if loose:  # as fine across as before, and half as fine along: the file stays the size of the dry one's
        one = one.resize((one.size[0], one.size[1] // 2), Image.Resampling.LANCZOS)
    repeats = int(round(DAMP_M / (GRAVEL_TILE_M if loose else ROAD_TILE_M)))
    rgb = np.tile(np.asarray(one, float), (repeats, 1, 1))
    rows, cols = rgb.shape[:2]
    size = (rows, cols)
    edge = np.abs(2 * (np.arange(cols) + 0.5) / cols - 1)[None, :]  # 0 on the crown, 1 at either edge
    def patches(beta: float, k: int, even: bool = False) -> np.ndarray:
        """Noise in patches as long as they're wide on the ground (the road is about 5.5 m wide), wrapping along it.
        `even`: as much of it high as low all along the road."""
        wide = 2 * int(round(rows * 5.5 / DAMP_M / 2))
        noise = Image.fromarray(tileable_noise((rows, wide), beta, seed + k).astype(np.float32))
        out = np.asarray(noise.resize((cols, rows), Image.Resampling.BILINEAR), float)
        return _uniform(out - out.mean(axis=1, keepdims=True) if even else out)

    rank = patches(1.5, 0, even=True)  # or a change would stop in a line where one patch crosses the whole road
    t = (np.arange(rows)[:, None] + 0.5) / rows
    t = {"full": np.ones_like(t), "in": t, "out": 1 - t}[kind]
    paths = np.maximum(_band(edge, 0.25, 0.09, 0.08), _band(edge, 0.72, 0.09, 0.08))
    # How damp: everywhere in the full one, from the edges in and patch by patch along a change.
    reach = np.clip((t * 1.5 - 0.85 * rank + 0.2 * edge - 0.1 * paths - 0.05) / 0.5, 0, 1)
    damp = np.where(t >= 1, 1.0, reach * np.clip(t * 8, 0, 1))
    damp = damp * (0.62 + 0.38 * patches(1.3, 1)) * (1 - 0.28 * paths)
    rgb = rgb * (1 - DAMP_DARK * damp[..., None])
    green = np.clip((edge - 0.86 + 0.16 * (patches(1.2, 2) - 0.5)) / 0.08, 0, 1) * np.clip(
        (patches(1.0, 3) - 0.3) * 3, 0, 1)
    fine = tileable_noise(size, 0.4, seed + 4)
    green = (0.6 * green * damp)[..., None]
    rgb = rgb * (1 - green) + MOSS * (0.7 + 0.6 * fine[..., None]) * green
    # Leaves: a few to the square metre, thick at the edges and thin in the wheel paths.
    rng = np.random.default_rng(seed + 5)
    n = 5200
    x = rng.random(n)
    r, c = rng.integers(0, rows, n), (x * cols).astype(int)
    stays = rng.random(n) < (0.05 + 0.95 * edge[0, c] ** 4) * (1 - 0.7 * paths[0, c]) * (t[r, 0] ** 0.5)
    r, c = r[stays], c[stays]
    m = len(r)
    # Each a small soft-edged oval lying its own way, 5 to 10 cm long; many are half rotted into the road.
    long, turn = rng.uniform(0.025, 0.05, m), rng.uniform(0, np.pi, m)
    wide = long * rng.uniform(0.3, 0.55, m)
    strong = rng.uniform(0.25, 0.75, m)
    tone = np.array(LITTER)[rng.integers(0, len(LITTER), m)] * rng.uniform(0.75, 1.05, (m, 1))
    along_m, across_m = DAMP_M / rows, 5.5 / cols  # a pixel's size on the ground
    for dr in range(-math.ceil(0.05 / along_m), math.ceil(0.05 / along_m) + 1):
        for dc in range(-math.ceil(0.05 / across_m), math.ceil(0.05 / across_m) + 1):
            y, x = dr * along_m, dc * across_m
            u, v = x * np.cos(turn) + y * np.sin(turn), y * np.cos(turn) - x * np.sin(turn)
            # The oval blurred by half a pixel, so that a thin leaf doesn't break up between rows.
            inside = (u / (long + along_m / 2)) ** 2 + (v / (wide + along_m / 2)) ** 2
            cover = strong * np.clip((1 - inside) * 1.8, 0, 1)
            hit = (cover > 0) & (c + dc >= 0) & (c + dc < cols)
            at = (r[hit] + dr) % rows, c[hit] + dc
            rgb[at] += (tone[hit] - rgb[at]) * cover[hit, None]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


TRACK_MOUTH_SIZE = (1024, 256)  # (rows along the track's first metres, columns across it): one image, end to end
TRACK_MOUTH_FADE = 0.35  # the far share of its length over which it gives way to the ground


def track_mouth(size: tuple[int, int] = TRACK_MOUTH_SIZE, seed: int = 47) -> Image.Image:
    """A side track's first metres off the road (`stub_closures.mouth_mesh`), drawn once from the road's edge (v = 0)
    to where the track goes on as ground (v = 1): `dirt_road_narrow`'s wheel paths and grass strip, with an alpha
    that's ragged along both edges (a few centimetres to a decimetre) and breaks up over the last TRACK_MOUTH_FADE of
    its length, so it fades into the ground under the trees rather than ending square. Alpha-tested (RGBA)."""
    rgb = np.asarray(dirt_road(lanes=1, size=size, seed=seed), float)
    rows, cols = size
    u = (np.arange(cols) + 0.5) / cols
    v = (np.arange(rows) + 0.5) / rows
    edge = np.minimum(u, 1 - u)[None, :]  # 0 at either edge, 0.5 down the middle
    ragged = tileable_noise(size, 1.4, seed + 11)
    keep = edge > 0.01 + 0.05 * ragged
    fade = np.clip((v - (1 - TRACK_MOUTH_FADE)) / TRACK_MOUTH_FADE, 0, 1)[:, None]
    keep &= _uniform(tileable_noise(size, 1.0, seed + 12)) >= fade
    alpha = np.where(keep, 255, 0).astype(np.uint8)
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), alpha]), "RGBA")


def _loose_road(look: LooseLook, lanes: int, size: tuple[int, int], seed: int) -> Image.Image:
    """`gravel_road`'s drawing, in a `LooseLook`."""
    rows, cols = size
    width = GRAVEL_WIDTH_M[lanes]
    x = ((np.arange(cols) + 0.5) / cols - 0.5) * width  # metres from the centreline, + = right in the image
    lane_centres = [0.0] if lanes == 1 else [-width / 4, width / 4]
    path = np.zeros(cols)
    ridge = np.zeros(cols)
    for c in lane_centres:
        for side in (-1.0, 1.0):
            path = np.maximum(path, _band(x, c + side * WHEEL_PATH_FROM_LANE_CENTRE_M, WHEEL_PATH_HALF_M, 0.12))
        ridge = np.maximum(ridge, _band(x, c, 0.25, 0.15))
    if lanes == 2:
        ridge = np.maximum(ridge, _band(x, 0.0, 0.2, 0.15))
    edge = np.maximum(_band(x, -width / 2, 0.4, 0.15), _band(x, width / 2, 0.4, 0.15))
    ridge = np.maximum(ridge, edge)

    hue = tileable_noise(size, 1.6, seed)[..., None]
    bright = 0.6 * tileable_noise(size, 1.6, seed + 1) + 0.4 * tileable_noise(size, 0.3, seed + 2)
    rgb = look.grey * (1 - hue) + look.brown * hue
    rgb = rgb * (1 + (bright[..., None] - 0.5) * look.patchy)
    rgb = rgb * (1 - look.path_dark * path + look.ridge_light * ridge)[None, :, None]

    density = (1.0 - 0.7 * path + 0.8 * ridge)[None, :]
    rank = _uniform(tileable_noise(size, 0.6, seed + 3))
    grain = tileable_noise(size, 0.2, seed + 4)[..., None]
    light = rank > 1 - look.light_share * density
    dark = rank < look.dark_share * density
    rgb = np.where(light[..., None], 0.75 * look.stone_light * (0.92 + 0.16 * grain) + 0.25 * rgb, rgb)
    rgb = np.where(dark[..., None], 0.75 * look.stone_dark * (0.9 + 0.2 * grain) + 0.25 * rgb, rgb)

    pot = tileable_noise(size, 2.0, seed + 5)
    holes = np.clip((pot - np.quantile(pot, look.hole_quantile)) / 0.02, 0, 1) * (1 - edge)[None, :]
    rgb = rgb * (1 - look.hole_dark * holes[..., None])

    if lanes == 1:
        # Ragged edges (a few centimetres either way) and gaps every metre or two: grass, not a painted line.
        ragged = (tileable_noise(size, 1.3, seed + 6) - 0.5) * 0.14
        patchy = np.clip((tileable_noise(size, 1.1, seed + 8) - 0.32) * 3, 0, 1)
        xr = x[None, :] + ragged
        strip = np.maximum(_band(xr, 0.0, GRASS_STRIP_HALF_M, 0.06),
                           np.maximum(_band(xr, -width / 2, 0.12, 0.06), _band(xr, width / 2, 0.12, 0.06)))
        cover = (0.9 * strip * patchy)[..., None]
        grown = (_grass_rgb(size, seed + 7, look.grass) if look.grass in ("grass", "verge_fading") else
                 np.asarray(ground_cover(look.grass, size, seed + 7), dtype=float))
        rgb = rgb * (1 - cover) + grown * cover
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def gravel_road_narrow() -> Image.Image:
    """`gravel_road` for a single-lane road: one pair of wheel paths, and the grass strip."""
    return gravel_road(lanes=1)


def mean_colour(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("RGB"), dtype=float).reshape(-1, 3).mean(axis=0)


def hex_colour(rgb, scale: float = 1.0) -> str:
    r, g, b = (int(round(min(max(c * scale, 0.0), 255.0))) for c in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


# Dark shade of each pair, as a share of the texture's mean. CSP's generic pairs run from 0.41 (soil) to 0.7 (grass).
DIRT_SHADE = 0.55
# Dry country's bare earth by its verge's texture (`grass.Look.verge`): the red-brown patches in `ground_pasture_dry`
# and the red ground of `ground_bare_red`. Dry dirt is thrown paler than damp: its darker shade is nearer the mean.
DRY_EARTH = {"verge_savanna": (150.0, 104.0, 72.0), "verge_arid": (190.0, 108.0, 62.0)}
DRY_DIRT_SHADE = 0.8  # estimate


def tyre_dirt_colours(road: str = "gravel_road", verge: str = "grass") -> dict[str, str]:
    """`[TYRES_FX]` colour pairs for CSP from our own textures, so dust and dirty tyres match the ground they came
    from: dirt from the loose road (`road`: the gravel, or the dirt on a track with no gravel), grass from the `verge`,
    soil from the terrain's bare earth (its vegetation left out; dry country's from DRY_EARTH). A is the mean colour, B
    a darker shade of it, as in CSP's generic pairs (`config/tracks/generic/generic.ini`)."""
    dry = verge in DRY_EARTH
    soil = np.array(DRY_EARTH[verge]) if dry else _ground_layers(512, 3)[0]
    means = (("DIRT", mean_colour(LIBRARY[road]())), ("GRASS", mean_colour(LIBRARY[verge]())),
             ("SOIL", soil.reshape(-1, 3).mean(axis=0)))
    out = {}
    for key, mean in means:
        out[f"{key}_COLOR_A"] = hex_colour(mean)
        out[f"{key}_COLOR_B"] = hex_colour(mean, DRY_DIRT_SHADE if dry else DIRT_SHADE)
    return out


def steel(size: int = 256, seed: int = 21) -> Image.Image:
    """Weathered galvanised steel for guard rails."""
    v = 0.6 * tileable_noise(size, 1.2, seed) + 0.4 * tileable_noise(size, 0.3, seed + 1)
    return Image.fromarray(_mix(np.array([168.0, 172.0, 174.0]), v, np.array([0.25, 0.25, 0.25])))


def tunnel_light(size: int = 64) -> Image.Image:
    """A tunnel's light fitting (`core.tunnels`): a warm white diffuser in a grey frame. CSP's emissive lights it."""
    rgb = np.empty((size, size, 3))
    rgb[:] = [120.0, 122.0, 124.0]
    m = size // 8
    rgb[m:-m, m:-m] = [250.0, 242.0, 228.0]
    return Image.fromarray(rgb.astype(np.uint8), "RGB")


def water(size: int = 512, seed: int = 31) -> Image.Image:
    """Deep blue-green with soft ripples: what vanilla AC shows (CSP draws its own water shader instead)."""
    ripple = tileable_noise(size, beta=2.4, seed=seed)
    base = np.array([38, 74, 84], dtype=float)
    light = np.array([70, 112, 120], dtype=float)
    rgb = base + (light - base) * np.clip(ripple * 0.5 + 0.5, 0, 1)[..., None]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")


def ford_water(size: int = 256, seed: int = 33) -> Image.Image:
    """The water in a ford (`gates.water_meshes`): a creek with the sky in it. Across (u) it repeats; down it (v) is how deep the
    water is, from nothing at v = 0 to `gates.WATER_TEXTURE_DEPTH_M`, where little of the ground shows. Blended (RGBA).
    The colours and how fast it hides the ground are estimates."""
    ripple = np.repeat(tileable_noise(size, beta=1.6, seed=seed)[:1], size, axis=0)[..., None]
    deep = ((np.arange(size) + 0.5) / size)[:, None, None]
    rgb = np.array([92.0, 106.0, 112.0]) * (1 - deep) + np.array([46.0, 62.0, 66.0]) * deep + 34.0 * (ripple - 0.5)
    # Quick to rise at the shore, so the water has an edge, then slow: the road shows through a hand's depth of it.
    alpha = np.broadcast_to(0.68 * (1 - np.exp(-deep / 0.04)) + 0.2 * deep, (size, size, 1)) * 255
    return Image.fromarray(np.clip(np.dstack([rgb, alpha]), 0, 255).astype(np.uint8), "RGBA")


def kerb(size: int = 256, seed: int = 61) -> Image.Image:
    """Weathered concrete for a roundabout island's kerb (`core.roundabouts`): a mid grey, a little warm, with fine
    grain and darker stains. Not near white, which would clip in the headlights at night."""
    grain = 0.55 * tileable_noise(size, 0.4, seed) + 0.45 * tileable_noise(size, 1.6, seed + 1)
    return Image.fromarray(_mix(np.array([150.0, 148.0, 142.0]), grain, np.array([0.18, 0.18, 0.18])))


def ballast(size: int = 256, seed: int = 81) -> Image.Image:
    """Crushed-stone track ballast (`core.decks`): coarse grey stones, some rust-stained, with dark gaps between."""
    stones = tileable_noise(size, 0.15, seed)
    gaps = np.clip((tileable_noise(size, 0.6, seed + 1) - 0.25) * 4.0, 0.0, 1.0)
    rust = np.clip((tileable_noise(size, 1.6, seed + 2) - 0.6) * 3.0, 0.0, 1.0)[..., None]
    grey = _mix(np.array([128.0, 124.0, 118.0]), stones * gaps, np.array([0.7, 0.7, 0.7])).astype(float)
    brown = _mix(np.array([122.0, 98.0, 78.0]), stones * gaps, np.array([0.6, 0.6, 0.6])).astype(float)
    return Image.fromarray(np.clip(grey * (1 - 0.5 * rust) + brown * 0.5 * rust, 0, 255).astype(np.uint8))


SLEEPER_ROWS = 4  # in one tile, as `railways.SLEEPERS`


def sleepers(kind: str, size: int = 256) -> Image.Image:
    """A railway's bed from above (`core.railways`): SLEEPER_ROWS sleepers up the tile, across 2.5 m of its 3 m, in ballast.
    `kind`: "timber" (weathered hardwood), "concrete", or "old" (a disused line's: grey timber, weeds in the stone)."""
    colour, seed = {"timber": ((104.0, 88.0, 74.0), 611), "concrete": ((168.0, 164.0, 154.0), 621),
                    "old": ((112.0, 104.0, 94.0), 631)}[kind]
    out = np.asarray(ballast(size), float)
    if kind == "old":
        weeds = np.clip((tileable_noise(size, 1.1, seed + 3) - 0.42) * 4.0, 0.0, 1.0)[..., None]
        out = out * (1 - 0.75 * weeds) + 0.75 * weeds * np.array([112.0, 112.0, 62.0])
    rows, cols = np.mgrid[0:size, 0:size]
    pitch = size / SLEEPER_ROWS
    row = (rows // pitch).astype(int)
    rng = np.random.default_rng(seed)
    tone = rng.uniform(0.88, 1.12, SLEEPER_ROWS)[row]
    shift = rng.uniform(-0.012, 0.012, SLEEPER_ROWS)[row] * size * (kind != "concrete")
    along = np.abs((rows % pitch) / pitch - 0.5) * 0.65  # metres from the sleeper's middle
    across = np.abs(cols + shift - size / 2) / size * 3.0
    on = (along <= 0.115) & (across <= 1.25)
    edge = on & ((along > 0.10) | (across > 1.23))
    grain = tileable_noise((size, size), 0.7, seed + 1)
    wood = np.array(colour) * (tone * (0.8 + 0.4 * grain))[..., None]
    out[on] = wood[on]
    out[edge] *= 0.7
    if kind == "old":
        out = out * (1 - 0.35 * weeds) + 0.35 * weeds * np.array([112.0, 112.0, 62.0])
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def rust(size: int = 128, seed: int = 641) -> Image.Image:
    """A disused line's rails (`core.railways`)."""
    v = 0.5 * tileable_noise(size, 1.2, seed) + 0.5 * tileable_noise(size, 0.3, seed + 1)
    return Image.fromarray(_mix(np.array([112.0, 72.0, 50.0]), v, np.array([0.5, 0.5, 0.5])))


def rail_flush(size: int = 256, seed: int = 651, *, old: bool = False) -> Image.Image:
    """A rail across a road with the gap a wheel's flange runs in beside it (`core.railways`), from its outer side at
    the left to its inner: FLUSH_W wide, the rail in the middle, and clear at both sides, so it thins out evenly in the
    texture's smaller sizes."""
    from mapcreator.core import railways as rw

    x = ((np.arange(size) + 0.5) / size - 0.5) * rw.FLUSH_W
    soft = 1.5 * rw.FLUSH_W / size
    rail, gap = rw.RAIL_W / 2, rw.RAIL_W / 2 + rw.GROOVE_W
    alpha = np.clip((x + rail) / soft + 0.5, 0, 1) * np.clip((gap - x) / soft + 0.5, 0, 1)
    dark = np.clip((x - rail) / soft + 0.5, 0, 1)[None, :, None]
    metal = np.asarray((rust if old else steel)(size), float)[..., :3] * (1.0 if old else 1.25)  # polished by wheels
    grit = _mix(np.array([38.0, 36.0, 34.0]), tileable_noise(size, 0.4, seed), np.array([0.5] * 3)).astype(float)
    rgb = metal * (1 - dark) + grit * dark
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255), np.broadcast_to(alpha * 255, (size, size))]).round()
                           .astype(np.uint8), "RGBA")


TGSI_DOTS = 12  # truncated domes across one tile (TGSI_TILE_M, 0.6 m): 50 mm centres


def tgsi(size: int = 256, seed: int = 91, base=(196.0, 160.0, 28.0), top=(236.0, 196.0, 40.0)) -> Image.Image:
    """Yellow warning TGSIs for a pram ramp (`core.kerbs`): a square grid of truncated domes, TGSI_DOTS a tile, each
    lit on its upper side and shaded below, on a slightly darker yellow base with fine grain. Our own drawing; the
    colour is a look (Q8), not a rule: any with 30% luminance contrast against the path complies. `base` and `top`:
    another country's (`road_rules.RoadRules.tactile`)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    cell = size / TGSI_DOTS
    u, v = (xx % cell) / cell - 0.5, (yy % cell) / cell - 0.5
    r = np.hypot(u, v)
    dome = np.clip((0.32 - r) / 0.06, 0.0, 1.0)  # a dome's footprint, 0.64 of its cell, soft-edged
    light = np.clip(0.5 - v * 1.6, 0.0, 1.0)  # lit from above (the far side of each dome, as drawn)
    grain = tileable_noise(size, 0.4, seed)
    ground = np.array(base) * (0.92 + 0.1 * grain[..., None])
    bumps = np.array(top) * (0.85 + 0.3 * light[..., None])
    rgb = ground * (1 - dome[..., None]) + bumps * dome[..., None]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


# The stone of old masonry bridges (`core.stone_arches`) and of retaining walls: block colours, their joints', how much one block differs from
# the next, the courses' heights and the blocks' lengths in metres, and how much dark weathering runs over them.
MASONRY = {
    "sandstone": {"colour": (164.0, 138.0, 102.0), "joint": (122.0, 106.0, 82.0), "vary": 0.12,
                  "course_m": (0.2, 0.36), "block_m": (0.3, 0.85), "joint_m": 0.014, "stain": 0.45},
    "bluestone": {"colour": (98.0, 100.0, 102.0), "joint": (130.0, 127.0, 120.0), "vary": 0.12,
                  "course_m": (0.22, 0.36), "block_m": (0.35, 0.8), "joint_m": 0.014, "stain": 0.25},
    "brick": {"colour": (142.0, 84.0, 64.0), "joint": (156.0, 146.0, 130.0), "vary": 0.16,
              "course_m": (0.086, 0.086), "block_m": (0.24, 0.24), "joint_m": 0.01, "stain": 0.3},
    # Retaining walls (`core.retaining_walls`): rough rock, split-faced concrete blocks and timber sleepers (estimates).
    "fieldrock": {"colour": (126.0, 118.0, 106.0), "joint": (58.0, 54.0, 48.0), "vary": 0.2,
                  "course_m": (0.3, 0.6), "block_m": (0.35, 1.0), "joint_m": 0.035, "stain": 0.35},
    # A field's wall laid with no mortar (`core.mapped_fences`), and the walls of a stone house (`core.facades`; estimates).
    "drystone": {"colour": (120.0, 117.0, 107.0), "joint": (44.0, 43.0, 39.0), "vary": 0.26,
                 "course_m": (0.08, 0.17), "block_m": (0.14, 0.5), "joint_m": 0.02, "stain": 0.3},
    "drystone_buff": {"colour": (152.0, 136.0, 102.0), "joint": (54.0, 47.0, 35.0), "vary": 0.24,
                      "course_m": (0.06, 0.13), "block_m": (0.14, 0.45), "joint_m": 0.02, "stain": 0.3},
    "stone_grey": {"colour": (132.0, 127.0, 116.0), "joint": (104.0, 100.0, 92.0), "vary": 0.18,
                   "course_m": (0.18, 0.36), "block_m": (0.26, 0.85), "joint_m": 0.02, "stain": 0.3},
    "stone_buff": {"colour": (190.0, 168.0, 126.0), "joint": (160.0, 142.0, 108.0), "vary": 0.12,
                   "course_m": (0.18, 0.32), "block_m": (0.26, 0.75), "joint_m": 0.016, "stain": 0.2},
    "blockwork": {"colour": (172.0, 162.0, 144.0), "joint": (112.0, 106.0, 96.0), "vary": 0.08,
                  "course_m": (0.2, 0.2), "block_m": (0.4, 0.4), "joint_m": 0.012, "stain": 0.25},
    "sleeper": {"colour": (120.0, 96.0, 70.0), "joint": (48.0, 40.0, 32.0), "vary": 0.14,
                "course_m": (0.2, 0.2), "block_m": (1.8, 2.4), "joint_m": 0.012, "stain": 0.35},
}
MASONRY_TILE_M = 4.0  # `stone_arches.TILE_M`
DRESSED_BLOCKS = 4  # in the dressed stone's tile


def masonry(stone: str, size: int = 1024, seed: int = 401) -> Image.Image:
    """A masonry wall, MASONRY_TILE_M square: courses of blocks of random height and length in `MASONRY`'s ranges,
    each its own tone, with recessed joints. It wraps both ways. (Rows are the wall's height, columns its length.)"""
    m = MASONRY[stone]
    rng = np.random.default_rng(seed)
    px = size / MASONRY_TILE_M
    count = max(int(round(2 * MASONRY_TILE_M / sum(m["course_m"]))), 1)
    heights = rng.uniform(*m["course_m"], count)
    rows = np.round(np.concatenate([[0.0], np.cumsum(heights)]) / heights.sum() * size).astype(int)
    tone, joint = np.zeros((size, size)), np.zeros((size, size), bool)
    warm = np.zeros((size, size))
    width = max(int(round(m["joint_m"] * px)), 1)
    n = max(int(round(2 * MASONRY_TILE_M / sum(m["block_m"]))), 1)
    for k, (r0, r1) in enumerate(zip(rows, rows[1:])):
        lengths = rng.uniform(*m["block_m"], n)
        cols = np.round(np.concatenate([[0.0], np.cumsum(lengths)]) / lengths.sum() * size).astype(int)
        shift = int(rng.integers(size)) if m["block_m"][0] != m["block_m"][1] else (k % 2) * size // (2 * n)
        for c0, c1 in zip(cols, cols[1:]):
            at = (np.arange(c0, c1) + shift) % size
            tone[r0:r1, at] = rng.uniform(-1, 1)
            warm[r0:r1, at] = rng.uniform(-1, 1)
            joint[r0:r1, at[:width]] = True
        joint[r0:r0 + width] = True
    grain = tileable_noise(size, 0.5, seed + 1) - 0.5
    stain = np.clip((tileable_noise(size, 1.7, seed + 2) - 0.55) * 3.0, 0.0, 1.0) * m["stain"]
    base = np.array(m["colour"])[None, None] * (1 + m["vary"] * tone + 0.35 * grain)[..., None]
    base = base * (1 + 0.05 * warm[..., None] * np.array([1.0, 0.0, -1.0]))
    out = np.where(joint[..., None], np.array(m["joint"])[None, None] * (1 + 0.3 * grain[..., None]), base)
    return Image.fromarray(np.clip(out * (1 - 0.5 * stain[..., None]), 0, 255).astype(np.uint8))


def dressed_stone(stone: str, size: int = 256, seed: int = 431) -> Image.Image:
    """Dressed blocks side by side, DRESSED_BLOCKS across, for arch rings, copings and string courses: smoother and a
    little darker than the wall, with a joint between each. Brick bridges' are brick on edge."""
    m = MASONRY[stone]
    rng = np.random.default_rng(seed)
    blocks = DRESSED_BLOCKS * (4 if stone == "brick" else 1)
    k = np.arange(size) * blocks // size
    tone = rng.uniform(-1, 1, blocks)[k]
    first = np.flatnonzero(np.diff(np.concatenate([[-1], k])))
    joint = np.isin(np.arange(size), np.concatenate([first, first + 1] if stone != "brick" else [first]))
    grain = tileable_noise(size, 0.8, seed + 1) - 0.5
    base = 0.88 * np.array(m["colour"])[None, None] * (1 + 0.6 * m["vary"] * tone[None, :] + 0.3 * grain)[..., None]
    out = np.where(joint[None, :, None], 0.85 * np.array(m["joint"])[None, None], base)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


PLANK_ROWS = 9  # planks in the tile: `timber_bridges`' 228 mm ones, near enough, over its 2 m


def _grain(size: int, beta: float, seed: int, stretch: int = 8) -> np.ndarray:
    """Wood grain running along the columns: noise drawn out `stretch` times that way. It wraps both ways."""
    noise = tileable_noise((size, size // stretch), beta, seed)
    at = np.arange(size) / stretch
    k, f = at.astype(int), at % 1.0
    return noise[:, k] * (1 - f) + noise[:, (k + 1) % noise.shape[1]] * f


def timber_planks(size: int = 512, seed: int = 661) -> Image.Image:
    """A timber bridge's deck (`core.timber_bridges`), 2 m square: weathered hardwood planks across the road, side by
    side along the columns, each its own tone, with dark gaps between."""
    rng = np.random.default_rng(seed)
    pos = np.arange(size) * PLANK_ROWS / size
    k, f = pos.astype(int), pos % 1.0
    tone = rng.uniform(0.82, 1.14, PLANK_ROWS)[k]
    grain = _grain(size, 0.7, seed + 1).T
    worn = tileable_noise(size, 1.6, seed + 2)
    out = np.array([124.0, 114.0, 100.0]) * (tone[None, :] * (0.72 + 0.4 * grain + 0.2 * worn))[..., None]
    out[:, f < 0.05] *= 0.35
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def timber_log(size: int = 512, seed: int = 671) -> Image.Image:
    """A timber bridge's girders, piles and headstocks: grey weathered hardwood, its grain and splits along the
    columns."""
    grain, long = _grain(size, 0.6, seed), _grain(size, 1.1, seed + 1, 32)
    worn = tileable_noise(size, 1.5, seed + 2)
    v = 0.62 + 0.35 * grain + 0.25 * long + 0.2 * worn
    v = np.where(long < 0.2, v * 0.6, v)
    return Image.fromarray(np.clip(np.array([112.0, 103.0, 92.0]) * v[..., None], 0, 255).astype(np.uint8))


def timber_white(size: int = 256, seed: int = 681) -> Image.Image:
    """White paint on a timber bridge's kerb and rails, weathered along the grain."""
    v = 0.86 + 0.1 * _grain(size, 0.7, seed) + 0.08 * tileable_noise(size, 1.6, seed + 1)
    return Image.fromarray(np.clip(np.array([226.0, 224.0, 214.0]) * v[..., None], 0, 255).astype(np.uint8))


LIBRARY = {"timber_planks": timber_planks, "timber_log": timber_log, "timber_white": timber_white, "asphalt": asphalt, "tgsi": tgsi, "road_marked": road_marked, "road_plain": road_plain,
           "road_race": road_race, "road_wear": wear_pictures.sheet, "gravel_road": gravel_road,
           "gravel_road_narrow": gravel_road_narrow, "dirt_road": dirt_road, "dirt_road_narrow": dirt_road_narrow,
           "track_mouth": track_mouth, "grass": grass, "ground": ground,
           "verge_fading": verge_fading, "verge_moor": verge_moor, "ground_fading": ground_fading, "steel": steel, "water": water,
           "ford_water": ford_water,
           "kerb": kerb, "ballast": ballast, "rail_rust": rust, "rail_flush": rail_flush,
           "rail_flush_old": partial(rail_flush, old=True),
           **{f"track_{kind}": partial(sleepers, kind) for kind in ("timber", "concrete", "old")},
           "ground_bush": ground_bush, "ground_cut": ground_cut, "tunnel_light": tunnel_light,
           "ground_cut_red": partial(ground_cut, seed=271, colours=CUT_RED),
           "ground_cut_grey": partial(ground_cut, seed=277, colours=CUT_GREY, drawn=2.0),
           "ground_cut_sandstone": partial(ground_cut, seed=281, colours=CUT_SANDSTONE),
           **{name: partial(ground_cover, name) for name in GROUND_COVERS}}
LIBRARY |= {"tgsi_buff": partial(tgsi, base=(178.0, 150.0, 108.0), top=(206.0, 178.0, 134.0)),
            "tgsi_grey": partial(tgsi, base=(150.0, 149.0, 144.0), top=(200.0, 199.0, 193.0))}
LIBRARY |= {f"road_{kind}": partial(paving, kind) for kind in PAVING}
LIBRARY |= {f"{name}_wall": partial(masonry, name) for name in MASONRY}
LIBRARY |= {f"{name}_dressed": partial(dressed_stone, name) for name in MASONRY}
# Dry country's loose roads: `gravel_road_red`, `gravel_road_narrow_red` and the like (`DRY_LOOKS`).
LIBRARY |= {name.replace("_road_", f"_road{narrow}_"): partial(_loose_road, look, lanes, GRAVEL_SIZE,
                                                              41 if name.startswith("gravel") else 43)
            for name, look in DRY_LOOKS.items() for narrow, lanes in (("", 2), ("_narrow", 1))}
_ROADS = ("road_marked", "road_plain", *(name for name in LIBRARY if name.startswith(("gravel_road", "dirt_road"))))
LIBRARY |= {f"{name}_damp{end}": partial(damp_road, name, kind) for name in _ROADS
            for end, kind in (("", "full"), ("_ends", "ends"))}
LIBRARY |= {f"{name}_fade": partial(road_fade, name) for name in _ROADS}
