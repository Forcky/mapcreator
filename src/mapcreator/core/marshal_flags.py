"""The flags at a race track's marshal posts (`core.race.marshal_posts`), and the track Lua script that waves them.

Each post has a yellow, a green and a blue flag, each drawn at `FRAMES` places of one wave, and the marshal who waves
them. All of that is in the KN5 but hidden (`Mesh.visible`), and the marshal at rest is seen, so without Custom Shaders
Patch the posts just show no flags. With it, `script` shows a flag's frames in turn.

**What each flag is for** (FIA Appendix H, 2.5, read as a summary):
- **Yellow** at the last post before a car that has stopped or crawls on the track, and **green** at the post after it.
- **Blue**, in a race, to a car that's about to be lapped, at the post it's coming to.

One post shows one flag: yellow before green before blue. When a car counts as stopped, and how near the lapping car
must be, are our own numbers. It's for show alone: the game's own flags, penalties and AI don't know of it. There's no
red, white or chequered flag.

The cloth is 800 x 600 mm (Motorsport Australia, Track Control and Flag Signalling, 8.25). Its colours are near the
Pantone ones that names. The pole's length and the wave are guesses.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from PIL import Image

from mapcreator.core import spectators
from mapcreator.core.scene import LocalFrame, Material, Mesh

COLOURS = {"YELLOW": (240, 208, 10), "GREEN": (0, 126, 60), "BLUE": (72, 172, 220)}
POLE = (196, 190, 176)
FLAG_W, FLAG_H = 0.8, 0.6
POLE_M = 1.3  # from the hands
POLE_BACK_M = 0.12
POLE_R = 0.012
GRIP_AHEAD_M, GRIP_UP_M = 0.46, 1.29  # the hands of `spectators`' "flag" pose, before the figure's own scale
# One wave: the pole's angle above level, and the way the cloth trails from it, in degrees. It hangs below the pole on
# the way up and flies above it on the way down.
FRAMES = ((10, -50), (28, -32), (48, -12), (58, -2), (48, 90), (28, 95))
FRAME_S = 0.15
RIPPLE_M = 0.05

SLOW_KMH = 15.0  # a car under this for SLOW_S, once it has been over GOING_KMH, is a hazard
GOING_KMH = 40.0
SLOW_S = 3.0
HOLD_S = 5.0  # a flag stays out this long after its reason has gone
BLUE_BEHIND_M = 80.0  # the lapping car is this near behind
BLUE_BEFORE_M = 200.0  # and the post this near ahead

MATERIAL = "marshal_flag"
TEXTURE = "marshal_flag"
IDLE, WAVER, FLAG = "MARSHAL_IDLE_", "MARSHAL_WAVER_", "MARSHAL_FLAG_"
SCRIPT_FILE = "marshals.lua"
CELL_PX = 64


def flag_name(post: int, colour: str, frame: int) -> str:
    return f"{FLAG}{post}_{colour}_{frame}"


def atlas() -> Image.Image:
    """Each flag's colour and the pole's, side by side."""
    img = Image.new("RGB", (4 * CELL_PX, CELL_PX))
    for i, colour in enumerate((*COLOURS.values(), POLE)):
        img.paste(colour, (i * CELL_PX, 0, (i + 1) * CELL_PX, CELL_PX))
    return img


def materials() -> dict[str, Material]:
    return {MATERIAL: Material(MATERIAL, TEXTURE, properties=dict(spectators.KN5_PROPERTIES),
                               night_diffuse=spectators.NIGHT_DIFFUSE)}


def _swatch(i: int) -> tuple[float, float]:
    return (i + 0.5) / 4, 0.5


def _flag(colour: str, frame: int, scale: float):
    """One flag on its pole, held by a figure at the origin facing +z (`spectators`' frame): x is along the track."""
    a, trail = (math.radians(x) for x in FRAMES[frame])
    up = np.array([0.0, math.sin(a), math.cos(a)])
    out = np.array([0.0, math.sin(trail), math.cos(trail)])
    grip = np.array([0.0, GRIP_UP_M, GRIP_AHEAD_M]) * scale
    pos, nrm, uv, tri = [], [], [], []

    def add(p, n, cell, t):
        tri.append(np.asarray(t) + sum(len(x) for x in pos))
        pos.append(np.asarray(p, float))
        nrm.append(np.asarray(n, float))
        uv.append(np.tile(_swatch(cell), (len(p), 1)))

    # The pole: a thin four-sided bar.
    x, side = np.array([1.0, 0.0, 0.0]), np.array([0.0, -up[2], up[1]])
    ends = grip - up * POLE_BACK_M, grip + up * POLE_M
    for n in (x, side, -x, -side):
        w = np.cross(up, n)
        p = [ends[0] + POLE_R * (n - w), ends[0] + POLE_R * (n + w), ends[1] + POLE_R * (n + w),
             ends[1] + POLE_R * (n - w)]
        add(p, np.tile(n, (4, 1)), 3, [[0, 1, 2], [0, 2, 3]])
    # The cloth, as strips from the pole outward, seen from both sides.
    m = 7
    t = np.linspace(0.0, 1.0, m)
    ripple = RIPPLE_M * t * np.sin(2 * np.pi * (1.2 * t - frame / len(FRAMES)))
    slope = np.gradient(ripple, t * FLAG_W)
    low, high = (grip + up * s for s in (POLE_M - FLAG_H, POLE_M))
    for sign in (1.0, -1.0):
        n = sign * (x - slope[:, None] * out)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        p = np.concatenate([e + t[:, None] * FLAG_W * out + (ripple + sign * 0.003)[:, None] * x for e in (low, high)])
        i = np.arange(m - 1)
        add(p, np.concatenate([n, n]), list(COLOURS).index(colour),
            np.concatenate([np.column_stack([i, i + 1, i + m + 1]), np.column_stack([i, i + m + 1, i + m])]))
    return np.concatenate(pos), np.concatenate(nrm), np.concatenate(uv), np.concatenate(tri)


def meshes(post: int, at, heading: float, scale: float, frame: LocalFrame) -> list[Mesh]:
    """Every flag of one post, hidden, in the hands of a figure standing `at` (e, n, h) and facing `heading`."""
    out = []
    for colour in COLOURS:
        for k in range(len(FRAMES)):
            pos, nrm, uv, tri = _flag(colour, k, scale)
            p, n, t = spectators._to_ac(pos, nrm, tri, at, heading, frame)
            out.append(Mesh(flag_name(post, colour, k), MATERIAL, p.astype(np.float32), n.astype(np.float32),
                            uv.astype(np.float32), t.astype(np.int64), visible=False))
    return out


def script(track: Sequence[Mesh]) -> str | None:
    """The track Lua script (`extension/marshals.lua`), from the track's meshes; None where no post has flags.

    It works out each post's place along the layout being driven from where its marshal stands, so one script serves
    every layout, and either direction. What it calls is in CSP's own library or the scripts CSP ships with
    (acc-lua-sdk, acc-lua-internal): `ac.findMeshes`, `setVisible`, `ac.getSim`, `ac.getCar`,
    `ac.worldCoordinateToTrackProgress`, `script.update(dt)`, and the cars' `splinePosition`, `speedKmh`,
    `isInPitlane`, `isConnected`."""
    posts = []
    for m in track:
        if m.name.startswith(IDLE):
            c = (m.positions.min(axis=0) + m.positions.max(axis=0)) / 2
            posts.append((int(m.name[len(IDLE):]), c))
    if not posts:
        return None
    rows = "\n".join(f"  {{ id = {k}, at = vec3({x:.2f}, {y:.2f}, {z:.2f}) }}," for k, (x, y, z) in sorted(
        posts, key=lambda p: p[0]))
    colours = ", ".join(f"'{c}'" for c in COLOURS)
    text = f"""-- Flags at the marshal posts: generated by mapcreator (core/marshal_flags.py). Not hand-edited.
-- Loaded by ext_config.ini's [SCRIPT_...] section. For show: the game's own flags and penalties don't change.
local SLOW_KMH, GOING_KMH, SLOW_S, HOLD_S = {SLOW_KMH:g}, {GOING_KMH:g}, {SLOW_S:g}, {HOLD_S:g}
local BLUE_BEHIND, BLUE_BEFORE = {BLUE_BEHIND_M:g}, {BLUE_BEFORE_M:g}
local FRAMES, FRAME_S = {len(FRAMES)}, {FRAME_S:g}
local COLOURS = {{ {colours} }}
local POSTS = {{
{rows}
}}

local function show(ref, on)
  ref:setVisible(on)
end

for _, post in ipairs(POSTS) do
  post.idle = ac.findMeshes('{IDLE}' .. post.id)
  post.waver = ac.findMeshes('{WAVER}' .. post.id)
  post.flags = {{}}
  post.hold = {{}}
  for _, colour in ipairs(COLOURS) do
    post.flags[colour] = {{}}
    post.hold[colour] = 0
    for k = 1, FRAMES do
      local ref = ac.findMeshes('{FLAG}' .. post.id .. '_' .. colour .. '_' .. (k - 1))
      show(ref, false)
      post.flags[colour][k] = ref
    end
  end
  show(post.waver, false)
  show(post.idle, true)
end

-- How far round the lap b is past a, 0 to 1.
local function ahead(a, b)
  return (b - a) % 1
end

local order

local function place()
  local found = {{}}
  for _, post in ipairs(POSTS) do
    post.progress = ac.worldCoordinateToTrackProgress(post.at)
    if post.progress and post.progress >= 0 and post.progress <= 1 then table.insert(found, post) end
  end
  table.sort(found, function(a, b) return a.progress < b.progress end)
  return found
end

-- The last post before a place on the lap, and the next one after it.
local function around(progress)
  local n = #order
  for i = n, 1, -1 do
    if order[i].progress <= progress then return order[i], order[i % n + 1] end
  end
  return order[n], order[1]
end

local cars = {{}}

local function look(dt, sim)
  local length = math.max(sim.trackLengthM, 1)
  local race = sim.raceSessionType == ac.SessionType.Race
  local running = {{}}
  for i = 0, sim.carsCount - 1 do
    local car = ac.getCar(i)
    local seen = cars[i] or {{ slow = 0, going = false }}
    local running_now = car and car.isConnected and sim.isSessionStarted
    cars[i] = seen
    if not running_now then
      seen.done = nil
    elseif not seen.done then
      -- Laps done, counted here: the game's count turns over at the line, which needn't be where splinePosition does.
      seen.done = car.splinePosition > 0.5 and car.splinePosition - 1 or car.splinePosition
    else
      seen.done = seen.done + (car.splinePosition - seen.done + 0.5) % 1 - 0.5
    end
    if not running_now or car.isInPitlane then
      seen.slow, seen.going = 0, false
    else
      if car.speedKmh > GOING_KMH then seen.going = true end
      seen.slow = seen.going and car.speedKmh < SLOW_KMH and seen.slow + dt or 0
      if seen.slow >= SLOW_S then
        local before, after = around(car.splinePosition)
        before.hold.YELLOW = HOLD_S
        if after ~= before then after.hold.GREEN = HOLD_S end
      end
      table.insert(running, {{ at = car.splinePosition, done = seen.done }})
    end
  end
  if not race then return end
  for _, slow in ipairs(running) do
    for _, fast in ipairs(running) do
      if fast.done - slow.done > 0.5 and ahead(fast.at, slow.at) * length < BLUE_BEHIND then
        local _, post = around(slow.at)
        if ahead(slow.at, post.progress) * length < BLUE_BEFORE then post.hold.BLUE = 1 end
      end
    end
  end
end

local time = 0

function script.update(dt)
  local sim = ac.getSim()
  order = order or place()
  if #order == 0 then return end
  time = time + dt
  for _, post in ipairs(order) do
    for _, colour in ipairs(COLOURS) do post.hold[colour] = math.max(post.hold[colour] - dt, 0) end
  end
  look(dt, sim)
  for _, post in ipairs(order) do
    local colour
    for _, c in ipairs(COLOURS) do
      if not colour and post.hold[c] > 0 then colour = c end
    end
    local flag = colour and post.flags[colour][math.floor(time / FRAME_S + post.id * 2) % FRAMES + 1] or nil
    if flag ~= post.flag then
      if post.flag then show(post.flag, false) end
      if flag then show(flag, true) end
      if (flag == nil) ~= (post.flag == nil) then
        show(post.idle, flag == nil)
        show(post.waver, flag ~= nil)
      end
      post.flag = flag
    end
  end
end
"""
    return text.replace("\n", "\r\n")
