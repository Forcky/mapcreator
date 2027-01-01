"""Guide posts, signs, letterboxes, bins and benches that fall over when a car reaches them, in BeamNG.drive.

On a real road they're made to give way; in the game they'd otherwise be something to drive through, or a wall. The game has no
scenery that breaks: what does is a vehicle, and a road has a thousand posts. So each stands in the level as an object that
nothing collides with, and the level's own script (`SCRIPT_FILE`, which the game loads with the level) looks at each frame for
those a car reaches, lays them down ahead of it and plays the sound. They stand up again when the player's car is reset. The car
itself feels nothing of a post, and loses a little of its speed to a bin or a bench.

- **What's one thing** (`things`): the triangles that hang together, and those whose outlines in plan meet: a post, its reflector
  and its board. What's wide or tall, or doesn't stand on the ground (a sign on a lamp post), stays as it was.
- **Alike things share a shape.** A thing is of a kind if the first of that kind lies over it, turned about the vertical, corner for
  corner (`_over`): the same builder made both.

That the game loads `levels/<name>/mainLevel.lua` and tells it of the level's start and end, of each frame and of each car's
reset, the functions it calls, and that the game's own quaternions turn clockwise come from reading the game's Lua (version 0.41). So does
how it makes and scales an object while a level runs, and pushes a car (`core.beamng.wire_fences`).
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import shapely
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from mapcreator.core.beamng import formats

FILE, SCRIPT_FILE = "loose.json", "mainLevel.lua"  # in the level
GROUP = "loose"
WIDEST_M, TALLEST_M = 2.6, 4.2  # of what falls: a big board on two legs is felt as it is on an ordinary track
TOUCH_M = 0.03  # outlines this near each other are one thing's
STANDS_M = 0.3  # what starts higher than this over the ground hangs on something else
FOOT_M = 0.3  # how much of it, from the ground up, says where its foot is
SAME_M = 0.004  # the most any corner of a thing may be off its kind's
BUMPER_M = 1.2  # a car meets what's lower than this
LEAST_HALF_M = 0.06  # half as wide as the thinnest post is taken to be
POST_HALF_M = 0.1  # what's nowhere wider than two of these is a post alone
THICK_HALF_M, KG_M3, CAR_KG = 0.18, 150.0, 1500.0  # a bin, a bench or a phone box: guesses at how heavy they are, all of them hollow


@dataclass
class Thing:
    name: str
    kind: int
    at: np.ndarray  # its foot, on the ground
    turn: float  # degrees counter-clockwise from its kind's first
    normal: np.ndarray  # the ground's there: it comes to lie on that


@dataclass
class Kind:
    parts: list[formats.Part]  # about the foot
    high: float
    low: tuple[float, float]  # half as long and half as wide as what a car meets of it, along its own x and y
    metal: bool  # by its sound: a guide post is plastic, and a sign isn't

    @property
    def takes(self) -> float:
        """How much of a car's speed it takes, going on with the car as it does."""
        if min(self.low) < THICK_HALF_M:
            return 0.0
        kg = KG_M3 * 4 * self.low[0] * self.low[1] * self.high
        return kg / (kg + CAR_KG)


def things(parts: Sequence[formats.Part], height: Callable[[np.ndarray], np.ndarray]) -> tuple[list[Thing], list[Kind], list[formats.Part]]:
    """The things in `parts` that fall, their kinds, and what's left. `height`: of the ground at places in plan."""
    parts = [p for p in parts if len(p.tri)]
    if not parts:
        return [], [], []
    start = np.cumsum([0] + [len(p.pos) for p in parts])
    pos, tri = np.concatenate([p.pos for p in parts]), np.concatenate([p.tri + n for p, n in zip(parts, start)])
    part_of = np.repeat(np.arange(len(parts)), [len(p.tri) for p in parts])
    thing_of = _apart(pos, tri)
    order = np.argsort(thing_of, kind="stable")
    out, kinds, stay, alike = [], [], np.zeros(len(tri), bool), {}
    for mine in sorted(np.split(order, np.flatnonzero(np.diff(thing_of[order])) + 1), key=lambda mine: mine[0]):
        used = np.unique(tri[mine])
        lo, hi = pos[used].min(axis=0), pos[used].max(axis=0)
        ground = float(height((lo + hi)[None, :2] / 2)[0])
        z = max(ground, float(lo[2]))
        foot = pos[used][pos[used][:, 2] < z + FOOT_M]  # both legs of two, though one starts lower on a slope
        at = np.array([*(foot.min(axis=0) + foot.max(axis=0))[:2] / 2, z])
        if _across(pos[used][:, :2]) > WIDEST_M or hi[2] - z > TALLEST_M or hi[2] < z + STANDS_M or lo[2] > ground + STANDS_M:
            stay[mine] = True
            continue
        pieces = _pieces(parts, start, tri, part_of, mine)
        key = tuple((p.material, len(p.pos), p.tri.tobytes(), np.round(p.uv, 4).tobytes()) for p in pieces)
        corners = np.concatenate([p.pos for p in pieces])
        for k, first in alike.setdefault(key, []):
            if (laid := _over(first, corners)) is not None:
                turn, moved = laid
                break
        else:
            about = corners - at
            low = about[about[:, 2] < BUMPER_M]
            k, moved, turn = len(kinds), at, _long_way(low[:, :2])
            r = _turned(-turn)
            about, low = about @ r.T, low @ r.T
            kinds.append(Kind([replace(p, pos=(p.pos - at) @ r.T, nrm=p.nrm @ r.T) for p in pieces], float(about[:, 2].max()),
                              tuple(np.maximum(np.abs(low[:, :2]).max(axis=0), LEAST_HALF_M).tolist()), bool(np.abs(about[:, :2]).max() > POST_HALF_M)))
            alike[key].append((k, about))
        out.append(Thing(f"loose_{len(out)}", k, moved, turn, _normal(height, moved)))
    rest = [replace(p, tri=p.tri[keep]) for i, p in enumerate(parts) if (keep := stay[part_of == i]).any()]
    return out, kinds, rest


def _apart(pos: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Which thing each triangle is of."""
    _, point = np.unique(np.round(pos, 3), axis=0, return_inverse=True)
    t = point.ravel()[tri]
    a, b = t[:, [0, 1]].ravel(), t[:, [1, 2]].ravel()
    n = int(point.max()) + 1
    _, of = connected_components(sparse.coo_matrix((np.ones(len(a), bool), (a, b)), (n, n)), directed=False)
    piece = np.unique(of[t[:, 0]], return_inverse=True)[1]
    count, corner = piece.max() + 1, pos[tri][:, :, :2]
    lo, hi = np.full((count, 2), np.inf), np.full((count, 2), -np.inf)
    np.minimum.at(lo, piece, corner.min(axis=1))
    np.maximum.at(hi, piece, corner.max(axis=1))
    outline = shapely.box(*(lo - TOUCH_M / 2).T, *(hi + TOUCH_M / 2).T)
    a, b = shapely.STRtree(outline).query(outline, "intersects")
    _, of = connected_components(sparse.coo_matrix((np.ones(len(a), bool), (a, b)), (count, count)), directed=False)
    return of[piece]


def _across(xy: np.ndarray) -> float:
    """The furthest that two of some places are apart."""
    hull = shapely.get_coordinates(shapely.convex_hull(shapely.multipoints(xy)))
    return float(np.linalg.norm(hull[:, None] - hull[None], axis=2).max())


def _pieces(parts, start, tri, part_of, mine) -> list[formats.Part]:
    """The triangles `mine` as parts of their own, one a material, in the order they were made."""
    out: dict[str, list] = {}
    for i in np.unique(part_of[mine]):
        p = parts[i]
        used, t = np.unique(tri[mine[part_of[mine] == i]] - start[i], return_inverse=True)
        out.setdefault(p.material, []).append((p.pos[used], p.nrm[used], p.uv[used], t.reshape(-1, 3)))
    made = []
    for material, of in out.items():
        n = np.cumsum([0] + [len(p[0]) for p in of])
        made.append(formats.Part(material, *(np.concatenate([p[k] for p in of]) for k in range(3)),
                                 np.concatenate([p[3] + k for p, k in zip(of, n)])))
    return made


def _over(first: np.ndarray, corners: np.ndarray) -> tuple[float, np.ndarray] | None:
    """How far `first`, a kind's corners about its foot, is turned to lie over `corners`, and where its foot is then; None if it doesn't."""
    m, n = first.mean(axis=0), corners.mean(axis=0)
    a, b = first - m, corners - n
    turn = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a[:, :2] * b[:, :2]).sum())
    r = _turned(np.degrees(turn))
    return None if np.abs(a @ r.T - b).max() > SAME_M else (float(np.degrees(turn)), n - r @ m)


def _turned(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _long_way(xy: np.ndarray) -> float:
    """Which way the longer side of the box round some places goes, in degrees."""
    box = shapely.get_coordinates(shapely.oriented_envelope(shapely.multipoints(xy)))
    if len(box) < 4:
        return 0.0
    side = max(np.diff(box, axis=0), key=np.linalg.norm)
    return float(np.degrees(np.arctan2(side[1], side[0])))


def _normal(height: Callable, at: np.ndarray, m: float = 0.75) -> np.ndarray:
    e, w, n, s = height(at[:2] + m * np.array([[1.0, 0], [-1, 0], [0, 1], [0, -1]]))
    up = np.array([(w - e) / (2 * m), (s - n) / (2 * m), 1.0])
    return up / np.linalg.norm(up)


def standing(parts: Sequence[formats.Part], fallen: Sequence[Thing], kinds: Sequence[Kind]) -> list[formats.Part]:
    """What stops a car, `parts`, without what stood where things now fall."""
    if not fallen or not parts:
        return list(parts)
    feet = shapely.STRtree(shapely.points([t.at[:2] for t in fallen]))
    reach = np.array([np.hypot(*kinds[t.kind].low) for t in fallen]) + TOUCH_M
    out = []
    for p in parts:
        of = _apart(p.pos, p.tri)
        lo, hi = np.full((of.max() + 1, 2), np.inf), np.full((of.max() + 1, 2), -np.inf)
        np.minimum.at(lo, of, p.pos[p.tri][:, :, :2].min(axis=1))
        np.maximum.at(hi, of, p.pos[p.tri][:, :, :2].max(axis=1))
        middle = (lo + hi) / 2
        near, off = feet.query_nearest(shapely.points(middle), return_distance=True, all_matches=False)
        gone = np.zeros(len(middle), bool)
        gone[near[0]] = off < reach[near[1]]
        if not gone.any():
            out.append(p)
        elif not gone.all():
            out.append(replace(p, tri=p.tri[~gone[of]]))
    return out


def objects(things: Sequence[Thing], shape: Callable[[int], str]) -> list[dict]:
    """The level's objects for `things`. `shape`: the path of a kind's."""
    return [{"class": "TSStatic", "name": t.name, "position": formats.rounded(t.at), "rotationMatrix": formats.turned(t.turn),
             "scale": [1, 1, 1], "shapeName": shape(t.kind), "collisionType": "None", "decalType": "None", "dynamic": True,
             "useInstanceRenderData": True} for t in things]


def listed(things: Sequence[Thing], kinds: Sequence[Kind], fences: dict | None = None) -> str:
    """The level's `FILE`, which its script reads. `fences`: `core.beamng.wire_fences.listed`."""
    return formats.as_json({"kinds": [{"high": round(k.high, 2), "halfLong": round(k.low[0], 2), "halfWide": round(k.low[1], 2), "metal": k.metal,
                                  "takes": round(k.takes, 3)} for k in kinds],
                       "things": [{"name": t.name, "kind": t.kind, "normal": formats.rounded(t.normal)} for t in things],
                       **({"fences": fences} if fences else {})}, separators=(",", ":"))


def script(level: str) -> str:
    """The level's `SCRIPT_FILE`."""
    return SCRIPT.replace("@FILE@", f"/levels/{level}/{FILE}")


def problems(root: Path, objects: Sequence[dict]) -> list[str]:
    standing, told = {o["name"] for o in objects if re.match(rf"({GROUP}|fence)_\d+$", o["name"])}, {}
    if (root / FILE).exists():
        told = json.loads((root / FILE).read_text(encoding="utf-8"))
        names = {t["name"] for t in told["things"]} | {f"fence_{k}" for k in range(told.get("fences", {}).get("pieces", 0))}
        found = [f"{FILE} tells of {n}, which isn't there" for n in sorted(names - standing)]
        found += [f"{n} would never fall: {FILE} doesn't tell of it" for n in sorted(standing - names)]
        found += [f"{t['name']} is of a kind that {FILE} doesn't have" for t in told["things"] if not 0 <= t["kind"] < len(told["kinds"])]
        return found + [f"the level has no {SCRIPT_FILE}"] * (not (root / SCRIPT_FILE).exists())
    return [f"{n} would never fall: there's no {FILE}" for n in sorted(standing)]


SCRIPT = """\
-- Made with mapcreator. Guide posts, signs, letterboxes, bins, benches and paddocks' wire fences fall over when a car reaches
-- them, and stand up again when the player's car is reset.
local M = {}

local SQUARE = 20 -- the posts are kept by squares of the map this wide (m)
local SLOWEST, FASTEST = 1, 150 -- a car slower than this (m/s) knocks nothing over; one faster was put somewhere else
local LEAST_TURN, MOST_TURN = 4, 25 -- how fast a post goes over (radians a second)
local BUMPER = 0.6 -- a car pushes a post over at this height (m)
local PROPPED = 0.05 -- a post on the ground lies this far off it (radians)
local STEEPEST = -0.7 -- it doesn't go down further than this slope, or it would hang down a wall
local PLASTIC = "event:>Destruction>Vehicle>vehicle_part_impact_plastic"
local METAL = "event:>Destruction>Vehicle>vehicle_part_impact"
local MOST_PIECES = 60 -- of fences, down at once: about 2.4 km
local FENCE_TAKES = 16 -- off a car's speed squared (m2/s2), at each bay: 12 kJ from a car of 1.5 t
local AWAY = 1000 -- a piece of fence is put away this far under the ground (m)

local floor, abs, sqrt, min, max = math.floor, math.abs, math.sqrt, math.min, math.max
local squares, going, down = {}, {}, {}
local cars, iterator = {}, {}
local fences, spans, away = nil, {}, 0 -- what's told of the fences, their bays by squares, and how many pieces are put away
local sideways = vec3(1, 0, 0)

local function key(i, j) return i * 65536 + j end

-- What's upright, laid over by so much (radians) towards (dx, dy).
local function laid(dx, dy, over) return quatFromAxisAngle(vec3(-dy, dx, 0), -over) end

-- Where a fence's post has a wire that's so high up it.
local function on(post, high)
  local out = high * math.sin(post.over)
  return post.x + out * post.dx, post.y + out * post.dy, post.z + high * math.cos(post.over)
end

-- The wires of a bay, from one of its posts to the other.
local function stretch(bay)
  for k, id in ipairs(bay.wires or {}) do
    local obj = scenetree.findObjectById(id)
    local ax, ay, az = on(bay.a, fences.wires[k])
    local bx, by, bz = on(bay.b, fences.wires[k])
    local dx, dy, dz = bx - ax, by - ay, bz - az
    local flat = sqrt(dx * dx + dy * dy)
    local long = sqrt(flat * flat + dz * dz)
    if obj and flat > 0.01 then
      local q = laid(dx / flat, dy / flat, math.acos(dz / long))
      obj:setPosRot(ax, ay, az, q.x, q.y, q.z, q.w)
      obj:setScale(vec3(1, 1, long))
      obj:updateInstanceRenderData()
    end
  end
end

local function put(post)
  local obj = post.id and scenetree.findObjectById(post.id)
  if obj then
    -- the game does the left one of two turns first, and turns clockwise
    local q = post.stood * laid(post.dx, post.dy, post.over)
    local on = post.edge or 0 -- what's thick goes over its edge, not into the ground
    local along = on * (1 - math.cos(post.over))
    obj:setPosRot(post.x + along * post.dx, post.y + along * post.dy, post.z + on * math.sin(post.over), q.x, q.y, q.z, q.w)
    obj:updateInstanceRenderData()
  end
  for _, bay in ipairs(post.bays or {}) do stretch(bay) end
end

local function clear()
  squares, going, down, cars = {}, {}, {}, {}
  fences, spans, away = nil, {}, 0
end

local function loadFences(told)
  if not told then return end
  fences = {wires = told.wires, shapes = told.shapes, wire = told.wire, pieces = {}}
  local posts = {}
  for k, p in ipairs(told.posts) do
    posts[k] = {
      x = p[1], y = p[2], z = p[3], nx = p[4], ny = p[5], nz = p[6], kind = p[7] + 1, stays = p[7] < 0, piece = p[8] + 1,
      stood = quat(0, 0, 0, 1), over = 0, dx = 1, dy = 0, bays = {},
    }
  end
  for k = 1, told.pieces do
    local obj = scenetree.findObject("fence_" .. (k - 1))
    local at = obj and obj:getPosition()
    fences.pieces[k] = {id = obj and obj:getID(), x = at and at.x, y = at and at.y, z = at and at.z, posts = {}, bays = {}}
  end
  for _, post in ipairs(posts) do
    if not post.stays then table.insert(fences.pieces[post.piece].posts, post) end
  end
  for _, b in ipairs(told.bays) do
    local a, c = posts[b[1] + 1], posts[b[2] + 1]
    local dx, dy = c.x - a.x, c.y - a.y
    local long = sqrt(dx * dx + dy * dy)
    local bay = {
      a = a, b = c, piece = b[3] + 1, x = (a.x + c.x) / 2, y = (a.y + c.y) / 2, z = min(a.z, c.z), high = told.wires[#told.wires] + abs(a.z - c.z),
      ax = dx / long, ay = dy / long, long = long / 2, wide = 0.05,
    }
    table.insert(a.bays, bay)
    table.insert(c.bays, bay)
    table.insert(fences.pieces[bay.piece].bays, bay)
    local k = key(floor(bay.x / SQUARE), floor(bay.y / SQUARE))
    spans[k] = spans[k] or {}
    table.insert(spans[k], bay)
  end
end

local function piecePlaced(piece, z)
  local obj = scenetree.findObjectById(piece.id)
  if not obj then return end
  obj:setPosRot(piece.x, piece.y, z, 0, 0, 0, 1)
  obj:updateInstanceRenderData()
end

local function make(shape)
  local obj = createObject("TSStatic")
  obj:setField("shapeName", 0, shape)
  obj:setField("collisionType", 0, "None")
  obj:setField("decalType", 0, "None")
  obj.dynamic = true
  obj.useInstanceRenderData = true
  obj.canSave = false
  fences.made = (fences.made or 0) + 1
  obj:registerObject("fence_made_" .. fences.made)
  scenetree.MissionGroup:addObject(obj)
  return obj:getID()
end

-- A piece of a fence put away, and posts and wires that can move in its place. Whether it's so.
local function apart(piece)
  if piece.away then return true end
  if not piece.id or away >= MOST_PIECES then return false end
  piece.away, away = true, away + 1
  piecePlaced(piece, piece.z - AWAY)
  for _, post in ipairs(piece.posts) do
    post.id = make(fences.shapes[post.kind])
    put(post)
  end
  for _, bay in ipairs(piece.bays) do
    bay.wires = {}
    for k = 1, #fences.wires do bay.wires[k] = make(fences.wire) end
    stretch(bay)
  end
  return true
end

local function whole(piece)
  if not piece.away then return end
  local function gone(id)
    local obj = id and scenetree.findObjectById(id)
    if obj then obj:delete() end
  end
  for _, post in ipairs(piece.posts) do
    gone(post.id)
    post.id = nil
  end
  for _, bay in ipairs(piece.bays) do
    for _, id in ipairs(bay.wires or {}) do gone(id) end
    bay.wires, bay.fell = nil, false
  end
  piece.away = false
  piecePlaced(piece, piece.z)
end

local function load()
  clear()
  local told = jsonReadFile("@FILE@")
  if not told then return end
  loadFences(told.fences)
  for _, t in ipairs(told.things) do
    local obj = scenetree.findObject(t.name)
    if obj then
      local kind, at, stood = told.kinds[t.kind + 1], obj:getPosition(), quat(obj:getRotation())
      local along = stood * sideways
      local post = {
        id = obj:getID(), x = at.x, y = at.y, z = at.z, stood = stood, ax = along.x, ay = along.y,
        long = kind.halfLong, wide = kind.halfWide, high = kind.high, metal = kind.metal,
        nx = t.normal[1], ny = t.normal[2], nz = t.normal[3], over = 0, dx = 1, dy = 0, takes = kind.takes,
      }
      local k = key(floor(post.x / SQUARE), floor(post.y / SQUARE))
      squares[k] = squares[k] or {}
      table.insert(squares[k], post)
    end
  end
end

local function standUp()
  for _, post in ipairs(down) do
    post.over, post.fell = 0, false
    put(post)
  end
  going, down = {}, {}
  if fences then
    for _, piece in ipairs(fences.pieces) do whole(piece) end
    away = 0
  end
end

local function sound(x, y, z, speed, which)
  Engine.Audio.playOnce("AudioGui", which, {position = vec3(x, y, z + 0.5), volume = min(0.8, 0.2 + speed * 0.02), pitch = 1})
end

-- A post goes over towards (dx, dy), and what's thick over the nearest of its own four sides, or it would lie on a corner.
local function fall(post, dx, dy, speed)
  if post.takes and post.takes > 0 then
    local along, across = post.ax * dx + post.ay * dy, post.ax * dy - post.ay * dx
    if abs(along) >= abs(across) then
      local side = along < 0 and -1 or 1
      dx, dy, post.edge = side * post.ax, side * post.ay, post.long
    else
      local side = across < 0 and -1 or 1
      dx, dy, post.edge = -side * post.ay, side * post.ax, post.wide
    end
  end
  post.fell, post.dx, post.dy = true, dx, dy
  local rise = max(STEEPEST, -(post.nx * post.dx + post.ny * post.dy) / post.nz)
  post.last = math.pi / 2 - math.atan(rise) - PROPPED
  post.rate = min(MOST_TURN, max(LEAST_TURN, speed / BUMPER))
  table.insert(going, post)
  table.insert(down, post)
end

-- The car loses so much of its speed.
local function push(veh, vx, vy, off) veh:applyClusterVelocityScaleAdd(veh:getRefNodeId(), 1, -off * vx, -off * vy, 0) end -- in m/s

-- A bay's posts go over, square to it and the way the car goes, with the wires they hold. The car loses some of its speed.
local function flatten(bay, veh, vx, vy, speed)
  bay.fell = true
  local falls = {}
  for _, post in ipairs({bay.a, bay.b}) do
    if not post.stays and not post.fell then
      local ready = apart(fences.pieces[post.piece])
      for _, its in ipairs(post.bays) do ready = apart(fences.pieces[its.piece]) and ready end
      if ready then table.insert(falls, post) end
    end
  end
  if #falls == 0 then return end
  local side = bay.ay * vx - bay.ax * vy < 0 and -1 or 1
  for _, post in ipairs(falls) do fall(post, side * bay.ay, -side * bay.ax, speed) end
  sound(bay.x, bay.y, bay.z, speed, METAL)
  push(veh, vx, vy, 1 - sqrt(max(speed * speed - FENCE_TAKES, speed * speed / 4)) / speed)
end

-- Whether a car, an upright box at (x, y) that faces (fx, fy), has reached a post, a smaller one.
local function meets(post, x, y, fx, fy, half, wide)
  local dx, dy = post.x - x, post.y - y
  local c, s = abs(post.ax * fx + post.ay * fy), abs(post.ax * fy - post.ay * fx)
  return abs(dx * fx + dy * fy) < half + post.long * c + post.wide * s
    and abs(dx * fy - dy * fx) < wide + post.long * s + post.wide * c
    and abs(dx * post.ax + dy * post.ay) < post.long + half * c + wide * s
    and abs(dx * post.ay - dy * post.ax) < post.wide + half * s + wide * c
end

local function look(id, veh, dt)
  local x, y, z = veh:getSpawnWorldOOBBCenterXYZ()
  local car = cars[id]
  if not car then
    local wide, half, high = veh:getSpawnWorldOOBB():getHalfExtentsXYZ()
    cars[id] = {x = x, y = y, wide = wide, half = half, high = high}
    return
  end
  local vx, vy = (x - car.x) / dt, (y - car.y) / dt
  car.x, car.y = x, y
  local speed = sqrt(vx * vx + vy * vy)
  if speed < SLOWEST or speed > FASTEST then return end
  local fx, fy = veh:getDirectionVectorXYZ()
  local flat = sqrt(fx * fx + fy * fy)
  if flat < 0.1 then return end
  fx, fy = fx / flat, fy / flat
  local reach = car.half + car.wide + 3 -- half as long as the longest bay
  for i = floor((x - reach) / SQUARE), floor((x + reach) / SQUARE) do
    for j = floor((y - reach) / SQUARE), floor((y + reach) / SQUARE) do
      for _, post in ipairs(squares[key(i, j)] or {}) do
        if not post.fell and post.z < z + car.high and post.z + post.high > z - car.high
          and meets(post, x, y, fx, fy, car.half, car.wide) then
          fall(post, vx / speed, vy / speed, speed)
          if post.takes > 0 then push(veh, vx, vy, post.takes) end
          sound(post.x, post.y, post.z, speed, post.metal and METAL or PLASTIC)
        end
      end
      for _, bay in ipairs(spans[key(i, j)] or {}) do
        if not bay.fell and bay.z < z + car.high and bay.z + bay.high > z - car.high
          and meets(bay, x, y, fx, fy, car.half, car.wide) then
          flatten(bay, veh, vx, vy, speed)
        end
      end
    end
  end
end

local function onUpdate(dtReal, dtSim)
  if dtSim <= 0 or not (next(squares) or next(spans)) then return end
  for id, veh in activeVehiclesIterator(iterator) do look(id, veh, dtSim) end
  for k = #going, 1, -1 do
    local post = going[k]
    post.over = min(post.last, post.over + post.rate * dtSim)
    put(post)
    if post.over >= post.last then table.remove(going, k) end
  end
end

local function forget(id) cars[id] = nil end

local function onVehicleResetted(id)
  forget(id)
  if id == be:getPlayerVehicleID(0) then standUp() end
end

M.onClientStartMission = load
M.onClientEndMission = clear
M.onUpdate = onUpdate
M.onVehicleSpawned = forget
M.onVehicleDestroyed = forget
M.onVehicleResetted = onVehicleResetted

return M
"""
