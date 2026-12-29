"""How each of a track's materials takes rain: the lists of Custom Shaders Patch's `[RAIN_FX]` (`package.ext_config_ini`).

**Not seen in game.** Rain FX is off in the public CSP 0.2.11 the tracks are tested with ("Extension `Rain FX` disabled:
not available yet" in its log), so all of this comes from CSP's documentation and its published shader source. In the dry
the lists do nothing.

**What CSP documents** (cup.acstuff.club/docs/csp/tracks/rainfx, read 24 Dec 2026). Every material gets 35% darker when
wet, and shiny, unless a list says otherwise:

- `PUDDLES_MATERIALS`: "the key part for physics for generating puddles"; "for roads only".
- `SOAKING_MATERIALS`: 70% darker. The road is both; kerbs only puddle.
- `SMOOTH_MATERIALS`: no darker, with raindrops on it: glass, cars, clean metal.
- `ROUGH_MATERIALS`: darker, never shiny: grass, rough sand, bystanders.

**What its shaders show** (gitlab.com/ac-custom-shaders-patch/public/acc-shaders, MIT, commit 165f581, `rainFX.hlsl` and
`rain.hlsl`; read, not copied). It's newer than 0.2.11, and none of it is promised to modders:

- **Where puddles lie can't be set.** CSP measures the track's own meshes from above and fills what is lower than the
  ground around it, adds noise, and thins puddles on ground steeper than about 1 in 10. So a kerb's gutter and a dip in
  the road fill because our meshes have them. Wheel paths don't: the road is built smooth, with no ruts.
- **Cover doesn't keep a surface dry.** Drops don't fall under a roof, but the wet look there depends only on ambient
  occlusion baked into the track, which ours don't have, and which would change how they look in the dry.
- **A material that is both smooth and rough is left alone**: smooth stops the darkening, rough the shine and the drops.
  That's `DRY`, for what stands under cover.

The road under a bridge across the route still gets wet: it's part of a longer mesh.

`[TRACK_OCCLUDER_BOX_n]`, which the same page gives for "areas where rain should not fall", isn't used: CSP's own settings
(`general.ini`) call these the track's visibility occluders, which hide what is behind them, rain or not.
`LINES_MATERIALS`, which makes wet paint slippery, isn't either: it only changes the physics, and hasn't been driven.
"""
from __future__ import annotations

from collections.abc import Iterable

from mapcreator.core import cobbles, snow

# The kinds, each as the lists it goes in.
SEAL = ("PUDDLES_MATERIALS", "SOAKING_MATERIALS")
PUDDLES = ("PUDDLES_MATERIALS",)  # kerbs, and paint on the road, or it would lie dry across a puddle
LOOSE = ("PUDDLES_MATERIALS", "ROUGH_MATERIALS")  # an unsealed road
SOAKING = ("SOAKING_MATERIALS",)
SMOOTH = ("SMOOTH_MATERIALS",)
ROUGH = ("ROUGH_MATERIALS",)
DRY = ("SMOOTH_MATERIALS", "ROUGH_MATERIALS")
PLAIN = ()  # CSP's default: a little darker, with a sheen
KEYS = ("PUDDLES_MATERIALS", "SOAKING_MATERIALS", "SMOOTH_MATERIALS", "ROUGH_MATERIALS")

TUNNEL_SUFFIX = "_tunnel"  # a material's copy for the meshes inside a tunnel's box (`track_stage`)
FADE_SUFFIX = "_fade"  # a crossing road's fading end (`crossing_roads.FADE_SUFFIX`): as its road
# A snowy copy (`core.snow.SUFFIX`) is as its own material.

# By material name.
KINDS = {
    # Railways and level crossings (`railways`): what lies in the road, signs, timber, and concrete and rusty steel.
    **dict.fromkeys(("rail_flush", "rail_flush_old", "crossing_paint"), PUDDLES),
    **dict.fromkeys(("crossing", "crossing_retro"), SMOOTH),
    **dict.fromkeys(("track_timber", "track_old"), ROUGH),
    **dict.fromkeys(("track_concrete", "rail_rust"), PLAIN),
    **dict.fromkeys(("road", "road_plain", "road_race", "race_link", "pit_asphalt", "run_off", "paddock_seal",
                     "road_hump", *cobbles.MATERIALS.values()), SEAL),
    **dict.fromkeys(("kerb", "kerb_lip", "lane_paint", "lane_yellow", "sign_paint", "parking_paint", "startline", "racepaint", "rubber",
                     "road_wear", "paddock_concrete", "hump_paint"), PUDDLES),
    **dict.fromkeys(("gravel", "gravel_narrow", "dirt", "dirt_narrow", "dirt_track", "paddock_gravel",
                     "paddock_gravel_road", "paddock_dirt_road"), LOOSE),
    **dict.fromkeys(("terrain_street", "footpath_asphalt", "path_asphalt", "marshal_flag"), SOAKING),
    **dict.fromkeys(("rail", "gate", "bus_stop_retro", "race_cone", "marshal_post", "brakeboard", "pit_glass", "pit_doors",
                     "pit_boards", "power_metal", "power_cable", "wall_office_glass", "wall_shopfront", "stand_frame",
                     "canopy", "parked_car", "tram_pole", "tram_wire", "rail_mast",
                     "rail_wire", "solar_panel", "street_item"), SMOOTH),
    **dict.fromkeys(("grass", "gravel_trap", "ballast", "path_ground", "spectators", "fence", "walls", "parapet", "letterbox",
                     "power_timber", "carpark_paint",  # as the ground it's on
                     "farm_rows", "farm_crops", "farm_orchards", "farm_posts"), ROUGH),
    # Under cover. A bus shelter is one mesh, so its roof stays dry with its bench and slab.
    **dict.fromkeys(("bridge_soffit", "soffit", "tunnel_light", "bus_stop", "canopy_light"), DRY),
    # Bare concrete and rubber; and water: a lake's has CSP's own shader, and a ford's is wet already.
    **dict.fromkeys(("bridge_concrete", "footpath_concrete", "tgsi", "barrier_concrete", "barrier_tyre", "pit_concrete",
                     "pit_wall", "pit_panel", "pit_roof", "stand_bench", "water", "ford_water"), PLAIN),
    # Landmarks, and the far ground under them (`core.landmarks`, `core.far_ground`).
    **dict.fromkeys(("lm_white", "lm_steel"), SMOOTH),
    **dict.fromkeys(("far_open", "far_trees", "far_town", "lm_brick"), ROUGH),
    **dict.fromkeys(("far_water", "lm_concrete", "lm_dark"), PLAIN),
}
# By the start of the name, for the families; the longest that fits wins.
FAMILIES = {
    "terrain": ROUGH, "roof_": PLAIN,
    "wall_": ROUGH, "wall_shed_": PLAIN,  # masonry, render and weatherboard; painted steel
    "bridge_sandstone": ROUGH, "bridge_bluestone": ROUGH, "bridge_brick": ROUGH,
    "retaining_": ROUGH,
    "bridge_timber_": ROUGH,
    "ripple_": PUDDLES,
    **dict.fromkeys(("furniture", "sign", "signal", "parking", "closure", "stageboard", "street_light", "police_",
                     "barrier_rail", "barrier_mesh", "footbridge_", "startlight_"), SMOOTH),
}
UNDERSIDE_SUFFIX = "_under"  # a stone arch's underside (`stone_arches.MATERIAL_TABLE`)


def kind(name: str) -> tuple[str, ...] | None:
    """The lists material `name` goes in; None for one nobody has sorted, which CSP then treats as `PLAIN`."""
    if name.endswith((TUNNEL_SUFFIX, UNDERSIDE_SUFFIX)):
        return DRY
    name = snow.base(name.removesuffix(FADE_SUFFIX))
    if name in KINDS:
        return KINDS[name]
    fits = [p for p in FAMILIES if name.startswith(p)]
    return FAMILIES[max(fits, key=len)] if fits else None


def section(*, road: Iterable[str] = (), loose: Iterable[str] = (), ground: Iterable[str] = (),
            others: Iterable[str] = ()) -> dict[str, str]:
    """`[RAIN_FX]`'s keys. `road`, `loose` and `ground` are the track's road, unsealed road and ground materials, taken as
    such where `kind` doesn't know them; `others` are the rest of its materials."""
    lists: dict[str, list[str]] = {k: [] for k in KEYS}
    seen = set()
    for names, usual in ((road, SEAL), (ground, ROUGH), (loose, LOOSE), (others, PLAIN)):
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            known = kind(name)
            for key in usual if known is None else known:
                lists[key].append(name)
    return {k: ", ".join(v) for k, v in lists.items() if v}
