"""Grass that follows the game's date: green in a southern winter, straw by January, and the other way about on
Queensland's coast.

A track is built with midsummer's grass (`grass.cured`), which is what the game shows without a date. This adds a track Lua
script (`extension/grass_year.lua`) that reads the date once, as the session starts, and in a month when the grass there
is in another state (`GroundMap.months`, from `providers.silo.dry_country`) gives the ground that state's textures:
the verge, paddocks, towns, regrowth, loose roads' grass and the far country; and in a green month native grassland and
grassy woodland too, whose usual ground is straw and litter all year. Without those two, a green verge ran past straw slopes
on Gorge Road, near Adelaide (seen in game, Dec 2026). Forest keeps its litter. Grass FX's blades follow the ground (they
turned yellow-green with the verge, 0.2.11); its masks stay as built, which straw's and fading's take greener ground too.

CSP passes the session's date on only with Weather FX on. With it off, `dayOfYear` is always 160, a day in June (0.2.11, read
in game), so then the track stays as built. The day counts from 0: 15 August is 226.

It calls only what CSP's library documents: `dayOfYear` and `isWeatherFXActive` of `ac.getSim()`, `ac.isModuleActive`,
`ac.findMeshes('material:...')` and `ac.SceneReference:setMaterialTexture(slot, filename)` (acc-lua-sdk, `lib_scene.lua`
at `7cf60f5`), with the file named from the game's root folder as CSP's own scripts name theirs. Its docs say a missing
file changes nothing (from 0.2.2).

Ground high enough for snow is in copies of its materials (`core.snow`), and they change as their own ground does. The snow
is put on them afterwards by its own script, over this month's ground where it lies in patches (`by_month`).

A race track is watered, and arid and savanna country keep the look they're built with, so none of those has a script.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from mapcreator.core import grass, snow

SCRIPT_FILE = "grass_year.lua"  # next to ext_config.ini, loaded by its `[SCRIPT_...]` section
FOLDER = "grass_year"  # its textures, beside it
SUMMER = 2  # January and February: as the track is built
MONTH_ENDS = (31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 366)  # the days up to the end of each, and a leap year's
GREENED = {grass.TUSSOCK: "ground_tussock_green", grass.WOODLAND: "ground_woodland_green"}  # in a green month
_LOOSE = ("gravel_road", "dirt_road")  # how the loose roads' textures' names start


def states(look: grass.Look, months: Sequence[int] | None) -> tuple[int | None, ...]:
    """The grass's state in each month, January first; None where it's as the track in `look` is built."""
    if not months:
        return (None,) * 12
    return tuple(None if m < SUMMER or grass.in_month(look, k) in (None, look) else int(k) for m, k in enumerate(months))


def textures(look: grass.Look, state: int, was: Mapping[str, str]) -> dict[str, str]:
    """The textures that a track built in `look` changes while its grass is in `state`, by material, from the texture each
    of its materials has (`was`)."""
    now = grass.in_month(look, state)
    towns, dry, rough = (grass.BY_KEY[k] for k in (grass.PASTURE, grass.PASTURE_DRY, grass.ROUGH))
    paddocks = now.texture(dry if state >= grass.STRAW else towns)
    # In straw looks pasture is town alone, and paddocks are dry pasture (`grass._straw_look`).
    ground = ({dry.material: paddocks, towns.material: now.texture(towns)} if look.summer >= grass.STRAW else
              {towns.material: paddocks}) | {rough.material: now.texture(rough)}
    if state == grass.GREEN:
        ground |= {grass.BY_KEY[k].material: texture for k, texture in GREENED.items()}
    # The far country's texture is one of the track's own ground's (`track_stage._match_far_ground`).
    far = {was[name]: texture for name, texture in ground.items() if name in was}
    ground["grass"] = now.verge
    found = {name: now.road(look.usual_road(t)) if t.startswith(_LOOSE) else ground.get(snow.base(name)) or far.get(t, t)
             for name, t in was.items()}
    return {name: t for name, t in found.items() if t != was[name]}


def by_month(look: grass.Look, months: Sequence[int] | None, was: Mapping[str, str]) -> dict[str, tuple[str, ...]]:
    """The texture in each month, January first, of each material in `was` that changes with the date."""
    year = states(look, months)
    sets = {k: textures(look, k, was) for k in set(year) - {None}}
    return {name: tuple(sets[k].get(name, was[name]) if k is not None else was[name] for k in year)
            for name in sorted({n for found in sets.values() for n in found})}


def script(months: Sequence[int | None], sets: Mapping[int, Mapping[str, str]]) -> str | None:
    """The script, from each month's state (`states`) and each state's textures by material (`textures`); None where the
    grass is the same all year."""
    if not any(sets.get(k) for k in months if k is not None):
        return None
    listed = ", ".join("0" if k is None or not sets.get(k) else str(k + 1) for k in months)
    rows = "\n".join(f"  [{k + 1}] = {{\n" + "\n".join(f"    ['{name}'] = '{texture}.dds'," for name, texture in found.items())
                     + "\n  }," for k, found in sorted(sets.items()) if found and k in months)
    return f"""-- Grass by the game's date: generated by mapcreator (core/grass_year.py). Not hand-edited.
-- Loaded by ext_config.ini's [SCRIPT_...] section. For show: nothing here touches the physics.
-- Each month's set of textures, January first: 0 as the track is built, 1 green, 2 fading, 3 straw.
local MONTHS = {{ {listed} }}
local ENDS = {{ {", ".join(map(str, MONTH_ENDS))} }}
local SETS = {{
{rows}
}}
local done = false

function script.update(dt)
  if done then return end
  done = true
  -- With Weather FX off the day isn't the session's, but one of CSP's own: the grass stays as built.
  local sim = ac.getSim()
  if not sim.isWeatherFXActive or not ac.isModuleActive(ac.CSPModuleID.WeatherFX) then return end
  local day = sim.dayOfYear
  local month = 1
  while month < 12 and day >= ENDS[month] do month = month + 1 end
  local set = SETS[MONTHS[month]]
  if set == nil then return end
  local folder = 'content/tracks/' .. ac.getTrackID() .. '/extension/{FOLDER}/'
  for material, file in pairs(set) do
    ac.findMeshes('material:' .. material):setMaterialTexture('txDiffuse', folder .. file)
  end
end
""".replace("\n", "\r\n")
