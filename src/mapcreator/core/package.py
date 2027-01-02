"""The small text and image files around the KN5: ini files, ui_track.json, map and UI images."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw

from mapcreator.core import damp, rain

MAP_MARGIN = 20
MAP_MAX = 1600
CRLF = "\r\n"

# ROAD/GRASS values are the ones johnzara/ac-track-studio writes (MIT; see THIRD_PARTY_NOTICES.md), but for the road's
# friction: 1, as the game's own system/data/surfaces.ini gives ROAD (the maintainer's choice, 2 Jan 2027; 0.98 before).
# The main road surface of 17 of the game's own tracks is between 0.96 and 1. A change here moves `damp.DRY` and its steps.
# There is deliberately no WALL entry: defining one is reported to make walls driveable.
SURFACES = [
    {"KEY": "ROAD", "FRICTION": "1", "DAMPING": "0", "WAV": "", "WAV_PITCH": "0", "FF_EFFECT": "NULL",
     "DIRT_ADDITIVE": "0", "IS_VALID_TRACK": "1", "BLACK_FLAG_TIME": "0", "SIN_HEIGHT": "0", "SIN_LENGTH": "0",
     "IS_PITLANE": "0", "VIBRATION_GAIN": "0", "VIBRATION_LENGTH": "0"},
    {"KEY": "GRASS", "FRICTION": "0.75", "DAMPING": "0", "WAV": "grass.wav", "WAV_PITCH": "0", "FF_EFFECT": "NULL",
     "DIRT_ADDITIVE": "1", "IS_VALID_TRACK": "0", "BLACK_FLAG_TIME": "0", "SIN_HEIGHT": "0.03", "SIN_LENGTH": "0.5",
     "IS_PITLANE": "0", "VIBRATION_GAIN": "0.2", "VIBRATION_LENGTH": "0.6",
     # Custom Shaders Patch: tell SurfacesFX this is grass (ignored by vanilla AC).
     "_EXT_SURFACE_TYPE": "GRASS"},
]
# Unsealed road (1GRAVEL_### meshes), written only for a track that has some. AC's own loose surfaces (Kunos's
# Laguna Seca and Zandvoort GRAVEL, Black Cat County's OFF: friction 0.7-0.8, dirt 1) are run-off built to slow a
# car down. Community gravel stages settle on friction 0.87-0.90, damping 0-0.02 and dirt 0.8-1
# (assettocorsamods.net "new CSP +Gravel" and "How to use surfaces in surfaces.ini"):
# - FRICTION 0.80, the maintainer's choice, not yet tried by hand. It started at 0.88, in the community range,
#   but in game (5 Nov 2026) AC's AI read that as only 10% under the seal's 0.98 of then and drove the gravel at
#   near-tarmac pace, with wheel slip as on a seal. 0.80 is the top of the range of AC's own loose surfaces. Like
#   0.88 it's under 0.89, above which one modder found gravel made the tyres squeal, and under 0.9, below which
#   CSP's ParticlesFX makes "dusty tracks" (CSP 0.2.5 changelog). Dirt on the tyres takes off roughly another 20%
#   (one community skidpad test). The AI also gets a pace hint over unsealed road (`layout.AI_GRAVEL_PACE`).
# - DIRT_ADDITIVE 0.8: dirt builds up on the tyres; at least 0.7 makes CSP's SurfacesFX treat it as loose
#   (cup.acstuff.club/docs/csp/tracks/surface-tweaks).
# - WAV gravel.wav, which Kunos ships (Black Cat County's OFF uses it). Never grass.wav: CSP draws the dirt of a
#   grass.wav surface as grass (docs/csp/tracks/dirt-on-tyres).
# - A 1 cm ripple at a 2 m wavelength (SIN_LENGTH is inverse: 0.5 = 2 m), as CSP's Perlin noise instead of a sine.
# - VIBRATION between Black Cat County's OFF (0.05 / 0.35) and Laguna Seca's GRAVEL (0.5 / 0.6).
# - _EXT_* are CSP's (surface-tweaks); vanilla AC ignores them. No `WAV_PITCH=extended-0`: extended track physics
#   isn't needed for these, and vanilla AC would crash on it.
# All of it is to confirm in game.
GRAVEL_SURFACE = {
    "KEY": "GRAVEL", "FRICTION": "0.80", "DAMPING": "0.01", "WAV": "gravel.wav", "WAV_PITCH": "0",
    "FF_EFFECT": "NULL", "DIRT_ADDITIVE": "0.8", "IS_VALID_TRACK": "1", "BLACK_FLAG_TIME": "0",
    "SIN_HEIGHT": "0.01", "SIN_LENGTH": "0.5", "IS_PITLANE": "0", "VIBRATION_GAIN": "0.1", "VIBRATION_LENGTH": "0.35",
    "_EXT_SURFACE_TYPE": "GRAVEL", "_EXT_SURFACE_TYPE_MODIFIER": "REGULAR", "_EXT_PERLIN_NOISE": "1",
    "_EXT_PERLIN_OCTAVES": "3", "_EXT_PERLIN_PERSISTENCE": "0.5",
}
# The looser unsealed road (1DIRT_### meshes): `dirt`, `earth`, `ground`, `mud` and `sand`, and tracks graded 4 or 5
# with no `surface` (`core.section`), written only for a track that has some. The forestry tracks research's phase 2
# (Q6, accepted 29 Nov 2026), its starting values from the gravel research's tables, none of them tried by hand:
# - FRICTION 0.72, inside Kunos's own loose surfaces (0.7-0.8) and under GRAVEL's 0.80, so the two can be tuned
#   against each other by a person at the wheel (in-game test 4).
# - DAMPING 0.03 and DIRT_ADDITIVE 1.0, as Kunos's loose surfaces have it: the tyres clog more than on gravel.
# - WAV gravel.wav, as GRAVEL (never grass.wav: CSP would draw its dirt as grass).
# - _EXT_SURFACE_TYPE GRAVEL with the LOOSE modifier, which "adjusts SurfacesFX behavior for sand, grass and gravel"
#   (values LOOSE, REGULAR and FIRM; cup.acstuff.club/docs/csp/tracks/surface-tweaks): GRAVEL itself is REGULAR.
# - A 2 cm ripple at GRAVEL's 2 m wavelength, as CSP's Perlin noise: rougher than GRAVEL's 1 cm.
# - Valid track: it's the road, not run-off.
# DIRT contains no other KEY and is contained in none (a mesh name must match exactly one).
DIRT_SURFACE = {
    **GRAVEL_SURFACE, "KEY": "DIRT", "FRICTION": "0.72", "DAMPING": "0.03", "DIRT_ADDITIVE": "1.0",
    "SIN_HEIGHT": "0.02", "_EXT_SURFACE_TYPE_MODIFIER": "LOOSE",
}
# A kerbed town road's footpaths (1FOOTWAY_### meshes, `core.kerbs`), written only for a track that has some: ROAD's
# grip, but not valid track (Q4), so running on the footpath counts as off the track, as grass does. No sound or
# vibration (AC's built-in KERB, a race track's rumble strip, isn't a concrete footpath).
FOOTWAY_SURFACE = {**SURFACES[0], "KEY": "FOOTWAY", "IS_VALID_TRACK": "0"}
# A race track's own ground (`core.race`), each written only for a track that has some. All but KERB are starting values:
# none has been compared with the game's own files or tried by hand yet.
# - KERB: a ripple strip, with the values the game's own system/data/surfaces.ini gives KERB: a little under the road's
#   grip, felt through the wheel and heard. It counts as track, as the rules have it: a car is off once all four wheels
#   are past the edge line, and AC asks for four too.
# - SAND: a gravel trap. AC has no digging in, so DAMPING does the slowing; real cars lose about half a g in one.
#   Rolling in at 97 km/h it averaged 0.61 g in game at 0.15, and 0.42 g at 0.10 (docs/race-tracks.md).
# - RUNOFF: sealed run-off, the road's grip but not track.
# - PITLANE: the working part of a pit lane, where the game holds its speed limit.
# - LINK: the road only some layouts drive (Symmons Plains' bus stop): the road's, but not track in the others.
# - PADDOCK: a sealed yard or service road off the circuit: the road's grip, but not track.
# - ACCESS: a gravel or dirt one: GRAVEL's values, but not track.
# - BYPASS: the piece of the main loop such a layout leaves out: the road's, but not track in that layout.
RACE_SURFACES = {s["KEY"]: s for s in (
    {**SURFACES[0], "KEY": "KERB", "FRICTION": "0.92", "WAV": "kerb.wav", "WAV_PITCH": "1.3", "FF_EFFECT": "1",
     "VIBRATION_GAIN": "1.0", "VIBRATION_LENGTH": "1.5"},
    {**SURFACES[1], "KEY": "SAND", "FRICTION": "0.70", "DAMPING": "0.15", "WAV": "gravel.wav",
     "VIBRATION_LENGTH": "0.5", "_EXT_SURFACE_TYPE": "GRAVEL", "_EXT_SURFACE_TYPE_MODIFIER": "LOOSE"},
    {**SURFACES[0], "KEY": "RUNOFF", "IS_VALID_TRACK": "0"},
    {**SURFACES[0], "KEY": "PITLANE", "IS_PITLANE": "1"},
    {**SURFACES[0], "KEY": "PADDOCK", "IS_VALID_TRACK": "0"},
    {**GRAVEL_SURFACE, "KEY": "ACCESS", "IS_VALID_TRACK": "0"},
    {**SURFACES[0], "KEY": "LINK"},
    {**SURFACES[0], "KEY": "BYPASS"},
)}
# Damp road under wet forest (`core.damp`), a KEY for each step of grip: the road it stands in for, with less friction and,
# as damp earth doesn't lift, no more dirt on the tyres than it. Written only for a track that has some.
DAMP_SURFACES = {key: {**base, "KEY": key, "FRICTION": f"{mu:g}"}
                 for base in (SURFACES[0], GRAVEL_SURFACE, DIRT_SURFACE) for key, mu in damp.STEPS[base["KEY"]]}
# Every KEY a track of ours can define. A physics mesh name must contain exactly one of these (or WALL).
SURFACE_KEYS = tuple(s["KEY"] for s in SURFACES) + (GRAVEL_SURFACE["KEY"], FOOTWAY_SURFACE["KEY"], DIRT_SURFACE["KEY"],
                                                    *RACE_SURFACES, *DAMP_SURFACES)
SEALED_KEYS = ("ROAD", "RUNOFF", "PITLANE", "LINK", "BYPASS")  # a race track's patches of these are tarmac (`core.race.Context`)
ROAD_KEYS = ("ROAD", "GRAVEL", "DIRT", "LINK", "BYPASS", *DAMP_SURFACES)  # the drivable road: spawns, the AI line and colliders are checked against these


def ini(sections: list[tuple[str, dict]]) -> str:
    lines = []
    for name, values in sections:
        lines.append(f"[{name}]")
        lines.extend(f"{k}={v}" for k, v in values.items())
        lines.append("")
    return CRLF.join(lines)


def surfaces_ini(gravel: bool = False, footway: bool = False, dirt: bool = False, race: Iterable[str] = (),
                 closed: Iterable[str] = (), damp_keys: Iterable[str] = ()) -> str:
    """`data/surfaces.ini`: ROAD and GRASS, plus GRAVEL for a track with gravel road, FOOTWAY for one with kerbed
    town roads' footpaths and DIRT for one with dirt road, numbered on in that order. DIRT comes last, so a track
    without it is written as before it existed; then a race track's own, those named in `race`.
    `closed`: those of them that aren't track in this layout. `damp_keys`: the steps of damp road it has, last."""
    extra = ([GRAVEL_SURFACE] if gravel else []) + ([FOOTWAY_SURFACE] if footway else []) + (
        [DIRT_SURFACE] if dirt else []) + [{**s, "IS_VALID_TRACK": "0"} if k in closed else s
                                           for k, s in RACE_SURFACES.items() if k in race] + [
        s for k, s in DAMP_SURFACES.items() if k in damp_keys]
    return ini([(f"SURFACE_{i}", s) for i, s in enumerate(SURFACES + extra)])


def surface_keys(text: str) -> set[str]:
    """The KEYs a `surfaces.ini` defines."""
    return set(re.findall(r"^KEY=(\S+)\s*$", text, re.M))


def models_ini(kn5_files: list[str]) -> str:
    return ini([(f"MODEL_{i}", {"FILE": f, "POSITION": "0,0,0", "ROTATION": "0,0,0"}) for i, f in enumerate(kn5_files)])


def lighting_ini() -> str:
    return ini([("LIGHTING", {"SUN_PITCH_ANGLE": "50", "SUN_HEADING_ANGLE": "16"})])


def groove_ini() -> str:
    return ini([("HEADER", {"GROOVES_NUMBER": "0"})])


def ai_hints_ini(sections: list[tuple[float, float, float]]) -> str:
    """`data/ai_hints.ini`: one `[HINT_n]` per (start, end, pace), numbered in the order given (`ai_line.pace_hints`
    gives them in order along the line). START and END are fractions of the AI spline (0 at its start, 1 at its
    end), and VALUE scales the speed AC allows for the line's curvature between them (the format other tracks use;
    checked against AC modding guides, Nov 2026; what VALUE scales was measured in game, `layout.AI_RUNOFF_RAMP`)."""
    def clamp(v):
        return min(max(v, 0.0), 1.0)

    return ini([(f"HINT_{i}", {"START": f"{clamp(a):.4f}", "END": f"{clamp(b):.4f}", "VALUE": f"{pace:g}"})
                for i, (a, b, pace) in enumerate(sections)])


def crew_ini() -> str:
    return ini([("HEADER", {"SIDE": "1"})])


def compass(heading_rad: float) -> str:
    """Heading (east = 0, counter-clockwise) to a 8-point compass label."""
    bearing = (90 - math.degrees(heading_rad)) % 360
    return ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"][
        int((bearing + 22.5) // 45) % 8]


def _drawable(px: np.ndarray, tolerance: float = 0.5) -> list[tuple[float, float]]:
    """A polyline in pixels, simplified to `tolerance` px. Drawing all 63,000 points of a 63 km road with
    rounded joints took 28 s for images at most 1,600 px across; the simplified line looks the same."""
    import shapely

    # Plain Douglas-Peucker: a drawn line may cross itself, and keeping its topology would keep every point.
    line = shapely.LineString(px).simplify(tolerance, preserve_topology=False) if len(px) > 2 else None
    return [tuple(p) for p in (np.asarray(line.coords) if line is not None and not line.is_empty else px)]


def turning(e: np.ndarray, n: np.ndarray) -> str:
    """Which way round a closed line of eastings and northings goes: "clockwise" or "anticlockwise" on the map."""
    e, n = np.asarray(e, float) - float(e[0]), np.asarray(n, float) - float(n[0])
    return "anticlockwise" if float(np.sum(e[:-1] * n[1:] - e[1:] * n[:-1])) > 0 else "clockwise"


def map_files(xz: np.ndarray, others: Sequence[np.ndarray] = ()) -> tuple[Image.Image, str]:
    """map.png and map.ini from the centreline in AC X/Z (north up, as the game draws it). `others`: more roads on the
    track, drawn thinner (`core.network`)."""
    every = np.vstack([xz, *others])
    lo, hi = every.min(axis=0), every.max(axis=0)
    span = float(max(hi - lo))
    scale = max(1.0, span / (MAP_MAX - 2 * MAP_MARGIN))  # metres per pixel
    w = int(math.ceil((hi[0] - lo[0]) / scale)) + 2 * MAP_MARGIN
    h = int(math.ceil((hi[1] - lo[1]) / scale)) + 2 * MAP_MARGIN
    x_off = -lo[0] + MAP_MARGIN * scale
    z_off = -lo[1] + MAP_MARGIN * scale
    px = (xz + [x_off, z_off]) / scale
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    for other in others:
        pts = _drawable((other + [x_off, z_off]) / scale)
        draw.line(pts, fill=(0, 0, 0, 255), width=6, joint="curve")
        draw.line(pts, fill=(170, 170, 170, 255), width=3, joint="curve")
    pts = _drawable(px)
    draw.line(pts, fill=(0, 0, 0, 255), width=9, joint="curve")
    draw.line(pts, fill=(255, 255, 255, 255), width=5, joint="curve")
    text = ini([("PARAMETERS", {
        "WIDTH": str(w), "HEIGHT": str(h), "MARGIN": str(MAP_MARGIN), "SCALE_FACTOR": f"{scale:.6f}",
        "MAX_SIZE": str(MAP_MAX), "X_OFFSET": f"{x_off:.4f}", "Z_OFFSET": f"{z_off:.4f}", "DRAWING_SIZE": "5"})])
    return im, text


def _fit(xz: np.ndarray, size: tuple[int, int], pad: int) -> np.ndarray:
    lo, hi = xz.min(axis=0), xz.max(axis=0)
    s = min((size[0] - 2 * pad) / max(hi[0] - lo[0], 1e-6), (size[1] - 2 * pad) / max(hi[1] - lo[1], 1e-6))
    centre = (lo + hi) / 2
    return (xz - centre) * s + np.array(size) / 2


def outline_png(xz: np.ndarray, size=(365, 192)) -> Image.Image:
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    pts = _drawable(_fit(xz, size, 12))
    ImageDraw.Draw(im).line(pts, fill=(255, 255, 255, 255), width=4, joint="curve")
    return im


PREVIEW_SIZE = (355, 200)
PREVIEW_BACKGROUND = (34, 38, 42)


def preview_frame(xz: np.ndarray, size=PREVIEW_SIZE, margin: float = 0.08) -> tuple[float, float, float, float]:
    """An AC X/Z window with the preview's aspect ratio that holds the whole route plus a margin."""
    lo, hi = xz.min(axis=0), xz.max(axis=0)
    centre = (lo + hi) / 2
    w, h = (hi - lo) * (1 + 2 * margin)
    aspect = size[0] / size[1]
    if w / max(h, 1e-6) < aspect:
        w = h * aspect
    else:
        h = w / aspect
    return centre[0] - w / 2, centre[0] + w / 2, centre[1] - h / 2, centre[1] + h / 2


def preview_png(shade_rgb: np.ndarray, alpha: np.ndarray, frame: tuple[float, float, float, float],
                xz: np.ndarray, size=PREVIEW_SIZE, supersample: int = 3) -> Image.Image:
    """Hillshaded terrain fading out away from the road, the road in yellow, the start in green.

    `shade_rgb` and `alpha` are rasters covering `frame` (north at the top).
    """
    big_size = (size[0] * supersample, size[1] * supersample)
    terrain = Image.fromarray(shade_rgb).convert("RGB").resize(big_size, Image.Resampling.BILINEAR)
    mask = Image.fromarray((np.clip(alpha, 0, 1) * 255).astype(np.uint8)).resize(big_size, Image.Resampling.BILINEAR)
    img = Image.new("RGB", big_size, PREVIEW_BACKGROUND)
    img.paste(terrain, (0, 0), mask)
    x0, x1, z0, z1 = frame
    px = (xz - [x0, z0]) * [big_size[0] / (x1 - x0), big_size[1] / (z1 - z0)]
    d = ImageDraw.Draw(img)
    pts = _drawable(px)
    d.line(pts, fill=(20, 20, 20), width=5 * supersample, joint="curve")
    d.line(pts, fill=(250, 210, 60), width=3 * supersample, joint="curve")
    sx, sz = px[0]
    r = 5 * supersample
    d.ellipse([sx - r, sz - r, sx + r, sz + r], fill=(40, 200, 80), outline=(0, 0, 0), width=supersample)
    return img.resize(size, Image.Resampling.LANCZOS)


def hillshade(z: np.ndarray, cell: float) -> np.ndarray:
    """RGB hillshade with a gentle hypsometric tint; NaN becomes dark grey."""
    zz = np.where(np.isfinite(z), z, np.nanmin(z) if np.isfinite(z).any() else 0)
    gy, gx = np.gradient(zz, cell)
    az, alt = math.radians(315), math.radians(45)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    shade = np.clip(shade, 0, 1)
    t = (zz - zz.min()) / max(np.ptp(zz), 1e-6)
    low, high = np.array([96, 130, 80]), np.array([170, 160, 120])
    rgb = (low * (1 - t[..., None]) + high * t[..., None]) * (0.35 + 0.65 * shade[..., None])
    rgb[~np.isfinite(z)] = (40, 40, 40)
    return np.clip(rgb, 0, 255).astype(np.uint8)


TYRES_FX_GAINS = {"DIRT_GAIN": "1.0", "DIRT_FADE_GAIN": "1.0", "GRASS_GAIN": "1.0", "GRASS_FADE_GAIN": "1.0"}


def ext_config_ini(*, grass_materials: list[str], road_materials: list[str], version: str,
                   gravel_materials: list[str] = (), grassy_gravel: list[str] = (),
                   bare_ground: list[str] = (),
                   grass_fx: tuple[dict[str, str], list[tuple[str, dict[str, str]]]] | None = None,
                   dirt_colours: dict[str, str] | None = None,
                   water_materials: list[str] | None = None, water_type: str = "LAKE",
                   shallow_water: list[str] | tuple[str, ...] = (),
                   grass_free: list[str] | tuple[str, ...] = (),
                   tree_list: str | None = None, tree_surfaces: list[str] | None = None,
                   retro_materials: dict[str, tuple[float, float]] | None = None,
                   night_glow: dict[str, str] | None = None,
                   flashing: tuple[list[str], dict[str, str], str] | None = None,
                   scripts: list[str] | tuple[str, ...] = (), tunnel_lights: bool = False, tunnel_inside: list[str] | tuple[str, ...] = (),
                   street_lights: list | tuple = (), canopy_lights: bool = False,
                   other_materials: list[str] | tuple[str, ...] = (),
                   tree_seasons: tuple[list[tuple[str, dict[str, str]]], dict[str, str]] = ((), {})) -> str:
    """Custom Shaders Patch track config (`extension/ext_config.ini`). Vanilla AC ignores it.

    - Grass FX grows procedural grass on our grass materials. CSP's default colour mask means it follows the
      green patches of the texture. The sealed road occludes it so none grows through the asphalt.
      - Gravel with a grass strip (`grassy_gravel`, single-lane) is a grass material too, so blades grow on the
        strip; gravel tracks in CSP's own configs list their road materials there the same way (karelia). Other
        gravel occludes, as the seal does.
      - `grass_free` are materials lying over grass (a ford's water, a crossing road's fading end, a bus shelter's slab): they
        occlude too, or the blades on the ground under them stand up through them.
      - `grass_fx`, for a track with ground classes (`core.grass.grass_fx`), is the grass pack: keys [GRASS_FX]
        gains (our atlas, the base configuration's shape) and the sections after it (texture groups,
        configurations A-D, and the adjustments that give each class's materials theirs).
      - `bare_ground` are ground materials Grass FX doesn't grow on (forest floor, bare sand and rock): rough for
        Rain FX like the grass.
    - Rain FX: each material's lists by what it is (`core.rain`), from the road, gravel and ground materials here and
      `other_materials`, the rest of the track's. Not seen in game.
    - `[TYRES_FX]` (with `dirt_colours`, for a track with gravel) colours dust and dirty tyres. A track's own
      section switches off CSP's generic one entirely (CSP 0.2.4 changelog), so it carries all three colour
      pairs, and the generic's four gains at 1.0.
    - No tiling fix (`ksPerPixel_tilingfix`) on the gravel: it offsets the texture at random and would break the
      wheel paths that run along it.
    - Water surfaces get CSP's water shader (waves, reflections), as LAKE or SEA. The shader's template
      comes from CSP's own common/materials_track.ini. `shallow_water` (a ford's) takes the same shader as a POND that
      lets the ground show through by its texture's alpha (`UseAlphaFromDiffuse`), so its material and meshes must be
      blended.
    - Tree FX draws the 3D trees in `tree_list` (relative to the extension folder), standing them on
      `tree_surfaces`. They are the track's only trees. `tree_seasons` (`treefx.seasons`) colours the deciduous
      ones in autumn: the conditions it needs, and the keys [TREES] gains.
    - No `[WIND] DYNAMIC_CABLES` for the power line wires: CSP 0.2.11 redraws them as tubes about 8 times thicker
      than the mesh (in game, 4 Nov), and they look right without it.
    - `retro_materials` (name -> its ksDiffuse at night, and the KN5's own by day) are the furniture's
      retroreflective faces. At night a `[MATERIAL_ADJUSTMENT_n]` raises their diffuse (CONDITION = NIGHT_SMOOTH),
      and VALUE_0_OFF puts the KN5's value back by day. It's the way CSP's own Imola config makes "curbs + start
      markers reflective at night" (`extension/config/tracks/loaded/imola.ini`, MATERIAL_ADJUSTMENT_15: ksDiffuse
      0.3666 -> 0.666, ksAmbient 0.2, CONDITION=NIGHT_SMOOTH), rather than ksEmissive, which would make them glow by
      themselves wherever they are (as Bathurst's street lights do). The diffuse term is lit by the headlights; the
      ambient term, the night sky, is left as it is, so a reflector out of the beam stays dark. NIGHT_SMOOTH is
      defined in CSP's `common/conditions.ini` (CONDITION_80: sun above 88 degrees, LAG 0.97), which the file then
      includes, as every shipped config that uses it does. `night_glow` (name -> ksEmissive) gives some of them a
      little light of their own as well: the signs' faces, which dipped beams don't reach (`furniture.SIGN_FACE_GLOW`).
    - `flashing` (materials, condition keys, emissive) makes the traffic signals' amber lenses flash
      (`core.signals`): a `[CONDITION_...]` of INPUT=ONE with FLASHING_* keys, named by the keys' NAME, and a
      `[MATERIAL_ADJUSTMENT_n]` of ksEmissive under it, off between flashes, as CSP's own `leipzig_stadtpark.ini` and
      `pudsey.ini` flash "blinking yellow traffic lights". `[CONDITION_...]`'s suffix is CSP's own, numbering it
      clear of the conditions an included file defines (`pudsey.ini` writes it so).
    - `scripts` (file names next to this one) are track Lua scripts, each as a `[SCRIPT_...]` section with `SCRIPT=`:
      the traffic signals' cycling (`core.signals.cycle_script`), when the job asks for it in place of the flashing, and
      the flags at a race track's marshal posts (`core.marshal_flags`), wind turbines' turning (`core.landmarks`),
      and the grass by the game's date (`core.grass_year`). The
      section is the one CSP's track-script library names (acc-lua-sdk `ac_track_script.lua`: `script.update` "for
      `[SCRIPT_...]` called when sim updates"), with the key CSP documents for the same section on a server
      (acc-extension-config wiki, "Misc - Server extra options", Online scripts: `SCRIPT = path`). They only change
      materials, show or hide meshes and turn rotors that aren't physics, so it needs none of `[_SCRIPTING_PHYSICS]`'s permissions (`ALLOW_TRACK_SCRIPTS` is for "access [to]
      physics API", wiki "Tracks - General extended physics options").
    - `tunnel_lights` lights the route's tunnels (`core.tunnels`): a `[CONDITION_...]` of INPUT=ONE ("always returns 1",
      wiki "Tracks - Conditions"), so they're on by day as well as at night (a light's default CONDITION is
      NightLights); a `[LIGHT_SERIES_...]` that makes one light of each fitting from its material (wiki "Tracks -
      Lights": "To generate lights from meshes, list either their names or materials. All meshes will be split into
      groups, and a light will be created for each of those groups"); and a `[MATERIAL_ADJUSTMENT_n]` of ksEmissive
      under the same condition, so the fittings glow, as the signals' amber does.
    - `tunnel_inside` names the meshes inside the tunnels' boxes: a `[SHADER_REPLACEMENT_...]` on them turns their
      ksAmbient down, so the sky lights the inside less (`tunnels.inside_shading`). It's static, applied once on
      loading (wiki "General - Shader replacements"), so it costs nothing a frame.
    - `street_lights` (`core.street_lights.Kind`s) lights the street lights at night: a `[LIGHT_SERIES_...]` per class
      from its lens material, and a `[MATERIAL_ADJUSTMENT_n]` of ksEmissive so the lenses glow, both under
      NIGHT_SMOOTH from `common/conditions.ini`, so they're off by day.
    - `canopy_lights`: the panels under petrol stations' canopies (`core.canopies`) glow at night the same way. They only
      look lit: no light is made of them.
    """
    water = [("Material_Water", {"Materials": ", ".join(water_materials), "Type": water_type})] if water_materials else []
    if shallow_water:
        water.append(("Material_Water", {"Materials": ", ".join(shallow_water), "Type": "POND", "UseAlphaFromDiffuse": 1}))
    if water:
        water.insert(0, ("INCLUDE: common/materials_track.ini", {}))
    trees = [*tree_seasons[0],
             ("TREES", {"LIST_0": tree_list, **({"SURFACE_MATERIALS": ", ".join(tree_surfaces)} if tree_surfaces else {}),
                        **tree_seasons[1]})] if tree_list else []
    tyres = [("TYRES_FX", {**{k: f"'{v}'" for k, v in dirt_colours.items()}, **TYRES_FX_GAINS})] if dirt_colours else []
    occluding = list(road_materials) + [m for m in gravel_materials if m not in grassy_gravel] + list(
        grass_free)
    pack_keys, pack_sections = grass_fx or ({}, [])
    retro = [("INCLUDE: common/conditions.ini", {})] if retro_materials or street_lights or canopy_lights else []
    retro += [
        (f"MATERIAL_ADJUSTMENT_{i}", {
            "ACTIVE": "1", "DESCRIPTION": "how brightly it shows in the headlights at night",
            "MATERIALS": name, "CONDITION": "NIGHT_SMOOTH", "KEY_0": "ksDiffuse", "VALUE_0": night, "VALUE_0_OFF": day,
            **({"KEY_1": "ksEmissive", "VALUE_1": night_glow[name], "VALUE_1_OFF": "0, 0, 0"}
               if name in (night_glow or {}) else {})})
        for i, (name, (night, day)) in enumerate(sorted((retro_materials or {}).items()))]
    if flashing and flashing[0]:
        materials, condition, emissive = flashing
        retro += [("CONDITION_...", condition), (f"MATERIAL_ADJUSTMENT_{len(retro_materials or {})}", {
            "ACTIVE": "1", "DESCRIPTION": "traffic signals out of normal service: amber flashing",
            "MATERIALS": ", ".join(materials), "KEY_0": "ksEmissive", "VALUE_0": emissive, "VALUE_0_OFF": "0, 0, 0",
            "CONDITION": condition["NAME"]})]
    if tunnel_lights:
        from mapcreator.core import tunnels

        count = len(retro_materials or {}) + (1 if flashing and flashing[0] else 0)
        retro += [("CONDITION_...", tunnels.light_condition()), (f"MATERIAL_ADJUSTMENT_{count}", {
            "ACTIVE": "1", "DESCRIPTION": "tunnel light fittings: lit", "MATERIALS": tunnels.LIGHT_MATERIAL,
            "KEY_0": "ksEmissive", "VALUE_0": tunnels.LIGHT_EMISSIVE, "VALUE_0_OFF": "0, 0, 0",
            "CONDITION": tunnels.LIGHT_CONDITION}), ("LIGHT_SERIES_...", tunnels.light_series())]
    if street_lights:
        from mapcreator.core import street_lights as lamps

        count = sum(name.startswith("MATERIAL_ADJUSTMENT_") for name, _ in retro)
        retro += [(f"MATERIAL_ADJUSTMENT_{count}", {
            "ACTIVE": "1", "DESCRIPTION": "street lights' lenses: lit at night",
            "MATERIALS": ", ".join(lamps.LENS[k.key] for k in street_lights), "KEY_0": "ksEmissive",
            "VALUE_0": lamps.EMISSIVE, "VALUE_0_OFF": "0, 0, 0", "CONDITION": lamps.CONDITION})]
        retro += [("LIGHT_SERIES_...", lamps.light_series(k)) for k in street_lights]
    if canopy_lights:
        from mapcreator.core import canopies

        count = sum(name.startswith("MATERIAL_ADJUSTMENT_") for name, _ in retro)
        retro += [(f"MATERIAL_ADJUSTMENT_{count}", {
            "ACTIVE": "1", "DESCRIPTION": "petrol stations' canopy lights: lit at night", "MATERIALS": canopies.LIGHT,
            "KEY_0": "ksEmissive", "VALUE_0": canopies.LIGHT_EMISSIVE, "VALUE_0_OFF": "0, 0, 0",
            "CONDITION": "NIGHT_SMOOTH"})]
    if tunnel_inside:
        from mapcreator.core import tunnels

        retro += [("SHADER_REPLACEMENT_...", tunnels.inside_shading(list(tunnel_inside)))]
    text = ini(retro + water + [
        ("ABOUT", {"AUTHOR": "mapcreator", "VERSION": version}),
        ("GRASS_FX", {"GRASS_MATERIALS": ", ".join(list(grass_materials) + list(grassy_gravel)),
                      "OCCLUDING_MATERIALS": ", ".join(occluding), **pack_keys}),
        *pack_sections,
        ("RAIN_FX", rain.section(road=road_materials, loose=gravel_materials,
                                 ground=list(grass_materials) + list(bare_ground), others=other_materials)),
    ] + tyres + trees + [("SCRIPT_...", {"SCRIPT": s}) for s in scripts])
    return text


RALLY_SHARE = 0.5  # a circuit more than this share unsealed is tagged `rally` as well as `gravel`


def stage_tags(unsealed_m: float, length_m: float, circuit: bool = False) -> list[str]:
    """`ui_track.json` tags for what a track can be driven as: `gravel` with any unsealed road, and `rally` for every
    road with two ends, sealed or not, as Content Manager lists only tracks tagged so for CSP's Rally Stage mode. A
    circuit has no stage to drive, and is `rally` only when more than half of it is unsealed."""
    rally = not circuit or unsealed_m > RALLY_SHARE * length_m
    return ["gravel"] * (unsealed_m > 0) + ["rally"] * rally


def ui_track_json(*, name: str, description: str, tags: list[str], lat: float, lon: float, country: str,
                  city: str, length_m: float, width_m: tuple[float, float], run: str, version: str,
                  year: int, priority: int | None = None, pitboxes: int = 1) -> str:
    w0, w1 = width_m
    width = f"{w0:.1f}" if abs(w1 - w0) < 0.05 else f"{w0:.1f}-{w1:.1f}"
    data = {
        "name": name,
        "description": description,
        "tags": tags,
        "geotags": [f"{lat:.5f}", f"{lon:.5f}"],
        "country": country,
        "city": city,
        # CM parses length with a unit (km / mi / m); a bare number isn't read.
        "length": f"{length_m / 1000:.2f} km",
        "width": width,
        "pitboxes": str(pitboxes),  # one per AC_PIT_k; CM offers this many cars less one as AI opponents
        "run": run,
        "author": "mapcreator",
        "version": version,
        "year": year,
    }
    if priority is not None:
        data["priority"] = priority  # CM picks the highest-priority layout as the default
    return json.dumps(data, indent=2, ensure_ascii=True)
