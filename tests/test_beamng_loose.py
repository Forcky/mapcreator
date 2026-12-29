"""Posts and signs that fall over (`core.beamng.loose`). Its script runs here in a small stand-in for the game."""

import dataclasses
import json

import lupa.luajit21 as lupa
import numpy as np
import pytest

from mapcreator.core.beamng import formats, loose

POST = [((0, 0, 0.35), (0.1, 0.05, 1.3))]
SIGN = [((0, 0, 0.8), (0.06, 0.06, 2.4)), ((0, 0.05, 1.7), (0.6, 0.02, 0.6))]
TWO_LEGS = [((-0.8, 0, 0.8), (0.08, 0.08, 2.4)), ((0.8, 0, 0.8), (0.08, 0.08, 2.4)), ((0, 0.06, 1.7), (2.0, 0.02, 0.6))]


def put(boxes, at, degrees=0.0, material="post"):
    p = formats.boxes(material, boxes)
    r = loose._turned(degrees)
    return formats.Part(material, p.pos @ r.T + np.asarray(at, float), p.nrm @ r.T, p.uv, p.tri)


def as_one(parts):
    n = np.cumsum([0] + [len(p.pos) for p in parts])
    return formats.Part(parts[0].material, *(np.concatenate([getattr(p, k) for p in parts]) for k in ("pos", "nrm", "uv")),
                        np.concatenate([p.tri + k for p, k in zip(parts, n)]))


def slope(xy):
    return 10 + 0.2 * np.atleast_2d(xy)[:, 0]


def flat(xy):
    return np.zeros(len(np.atleast_2d(xy)))


def test_alike_posts_share_a_shape_whichever_way_they_face():
    parts = [put(POST, (5 * k, 3, 10 + k), 37.0 * k) for k in range(6)] + [put(SIGN, (50, 9, 20), 80)]
    found, kinds, rest = loose.things([as_one(parts)], slope)
    assert len(found) == 7 and len(kinds) == 2 and not rest
    assert sorted(k.metal for k in kinds) == [False, True]
    whole = np.concatenate([p.pos for p in parts])
    placed = np.concatenate([kinds[t.kind].parts[0].pos @ loose._turned(t.turn).T + t.at for t in found])
    near = np.linalg.norm(whole[:, None] - placed[None], axis=2).min(axis=1)
    assert near.max() < 0.002
    post = kinds[found[0].kind]
    assert post.high == pytest.approx(1.0) and post.low == pytest.approx((loose.LEAST_HALF_M, loose.LEAST_HALF_M))
    assert found[0].normal == pytest.approx(np.array([-0.2, 0, 1]) / np.hypot(1, 0.2))


def test_what_hangs_or_is_big_stays():
    hung = put([((0, 0, 1.8), (0.6, 0.02, 0.6))], (0, 0, 0))
    shelter = put([((0, 0, 1.2), (3.6, 1.5, 2.4))], (20, 0, 0))
    tall = put([((0, 0, 2.5), (0.2, 0.2, 5))], (40, 0, 0))
    kerb = put([((0, 0, 0.05), (0.5, 0.5, 0.1))], (60, 0, 0))
    found, kinds, rest = loose.things([hung, shelter, tall, kerb, put(TWO_LEGS, (80, 0, 0), 45)], flat)
    assert len(found) == 1 and sum(len(p.tri) for p in rest) == 4 * 12
    assert found[0].at == pytest.approx([80, 0, 0], abs=1e-6)
    assert kinds[0].low == pytest.approx((0.84, 0.06), abs=1e-6)  # its legs, along its own x however it stands
    assert found[0].turn % 180 == pytest.approx(45)


def test_the_post_that_stopped_a_car_goes_with_its_sign():
    found, kinds, _ = loose.things([put(TWO_LEGS, (80, 0, 0), 45)], flat)
    leg = [((0, 0, 1.75), (0.16, 0.16, 3.5))]
    legs = [put(leg, (80 + d, d, 0)) for d in (-0.566, 0.566)]
    signal = put(leg, (83, 0, 0))
    left = loose.standing([as_one([*legs, signal])], found, kinds)
    assert len(left) == 1 and left[0].pos[left[0].tri][:, :, 0].min() == pytest.approx(82.92)
    assert loose.standing([signal], [], []) == [signal]


# What the script is given: the few things of the game's that it calls. Its quaternions turn clockwise, and the left of two goes first.
GAME = """
local V, Q = {}, {}
function vec3(x, y, z) return setmetatable({x = x, y = y, z = z}, V) end
function quat(x, y, z, w) if type(x) == "table" then return x end return setmetatable({x = x, y = y, z = z, w = w}, Q) end
function quatFromAxisAngle(a, r) local s = math.sin(r / 2) return quat(a.x * s, a.y * s, a.z * s, math.cos(r / 2)) end
Q.__mul = function(a, b)
  if getmetatable(b) == V then
    local x, y, z, w = -a.x, -a.y, -a.z, a.w
    local tx, ty, tz = 2 * (y * b.z - z * b.y), 2 * (z * b.x - x * b.z), 2 * (x * b.y - y * b.x)
    return vec3(b.x + w * tx + y * tz - z * ty, b.y + w * ty + z * tx - x * tz, b.z + w * tz + x * ty - y * tx)
  end
  return quat(a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y, a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
              a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z)
end
things, cars, played, pushes, player = {}, {}, {}, {}, 1
local function thing(id, name, at, turn)
  local o = {id = id, at = at, rot = quatFromAxisAngle(vec3(0, 0, 1), -math.rad(turn)), told = 0}
  function o:getID() return self.id end
  function o:getPosition() return self.at end
  function o:getRotation() return self.rot end
  function o:setPosRot(x, y, z, a, b, c, d) self.at, self.rot = vec3(x, y, z), quat(a, b, c, d) end
  function o:updateInstanceRenderData() self.told = self.told + 1 end
  things[id], things[name] = o, o
end
function stand(id, name, x, y, z, turn) thing(id, name, vec3(x, y, z), turn) end
function top(id, high) local t = things[id]; local v = t.rot * vec3(0, 0, high) return t.at.x + v.x, t.at.y + v.y, t.at.z + v.z end
scenetree = {findObject = function(n) return things[n] end, findObjectById = function(i) return things[i] end}
jsonReadFile = function(path) return told[path] end
Engine = {Audio = {playOnce = function(where, name, how) table.insert(played, name) end}}
be = {getPlayerVehicleID = function() return player end}
function car(id, x, y, z, fx, fy)
  cars[id] = {x = x, y = y, z = z, fx = fx, fy = fy,
    getSpawnWorldOOBBCenterXYZ = function(c) return c.x, c.y, c.z end,
    getSpawnWorldOOBB = function(c) return {getHalfExtentsXYZ = function() return 0.95, 2.2, 0.7 end} end,
    getDirectionVectorXYZ = function(c) return c.fx, c.fy, 0 end, getRefNodeId = function() return 7 end,
    applyClusterVelocityScaleAdd = function(c, node, scale, x, y, z) table.insert(pushes, {id, scale, x, y, z}) end}
end
function activeVehiclesIterator(ctx) return pairs(cars) end
"""


class Game:
    def __init__(self, things, kinds, level="here"):
        self.lua = lua = lupa.LuaRuntime()
        lua.execute(GAME)
        lua.globals().told = lua.table_from({f"/levels/{level}/{loose.FILE}": self._table(json.loads(loose.listed(things, kinds)))})
        for k, o in enumerate(loose.objects(things, str)):
            lua.globals().stand(100 + k, o["name"], *o["position"], things[k].turn)
        self.mod = lua.execute(loose.script(level))
        self.mod.onClientStartMission(f"/levels/{level}/info.json")

    def _table(self, o):
        if isinstance(o, dict):
            return self.lua.table_from({k: self._table(v) for k, v in o.items()})
        return self.lua.table_from([self._table(v) for v in o]) if isinstance(o, list) else o

    def drive(self, car, frm, to, speed, z=0.6, dt=1 / 60):
        """A car driven straight from one place to another, frame by frame."""
        a, b = np.asarray(frm, float), np.asarray(to, float)
        way = (b - a) / np.linalg.norm(b - a)
        self.lua.globals().car(car, *a, z, *way)
        for s in np.arange(0, np.linalg.norm(b - a), speed * dt):
            c = self.lua.globals().cars[car]
            c.x, c.y = (a + way * s).tolist()
            self.mod.onUpdate(dt, dt)

    def top(self, k, high=1.0):
        return np.array(self.lua.globals().top(100 + k, high))


@pytest.fixture
def row():
    """A post every 10 m along y at x = 0, turned about, on level ground, and a sign on two legs at y = 50."""
    parts = [put(POST, (0, 10 * k, 0), 30 * k) for k in range(5)] + [put(TWO_LEGS, (0, 50, 0), 0)]
    return loose.things(parts, flat)[:2]


def test_a_post_falls_away_from_the_car_and_stands_up_again(row):
    game = Game(*row)
    game.drive(1, (-1.5, -20), (-1.5, 45), 20)
    assert [game.top(k) for k in range(5)] == [pytest.approx([0, 10 * k, 1]) for k in range(5)]  # 0.55 m between them
    game.drive(1, (0.9, -20), (0.9, 25), 20)
    tops = [game.top(k) for k in range(5)]
    for k in range(3):
        assert tops[k][:2] == pytest.approx([0, 10 * k + 1], abs=0.01) and 0 < tops[k][2] < 0.1  # on the ground, the way the car went
    assert tops[3] == pytest.approx([0, 30, 1]) and len(game.lua.globals().played) == 3
    game.mod.onVehicleResetted(2)  # another car's
    assert game.top(0) == pytest.approx(tops[0])
    game.mod.onVehicleResetted(1)
    assert [game.top(k) for k in range(5)] == [pytest.approx([0, 10 * k, 1]) for k in range(5)]
    game.drive(1, (0, -20), (0, 5), 20)
    assert game.top(0)[2] < 0.1


BIN = [((0, 0, 0.375), (0.6, 0.6, 1.35)), ((0, 0, 1.15), (0.66, 0.66, 0.2))]
TABLE = [((0, 0, 0.72), (1.8, 0.76, 0.05)), ((0, 0, 0.2), (1.3, 1.6, 0.3))]


def test_a_bin_goes_over_its_edge_and_slows_the_car():
    found, kinds, rest = loose.things([put(BIN, (0, 0, 0)), put(BIN, (0, 40, 0), 45), put(TABLE, (0, 80, 0), 45), put(POST, (0, 120, 0))], flat)
    assert len(found) == 4 and not rest  # the table is 2.4 m from corner to corner, however it stands
    bin_, table, post = (kinds[found[k].kind] for k in (0, 2, 3))
    assert 0.03 < bin_.takes < table.takes < 0.2 and post.takes == 0
    game = Game(found, kinds)
    game.drive(1, (0, -20), (0, 20), 20)
    foot, top = game.top(0, 0), game.top(0, 1.25)
    assert foot == pytest.approx([0, 0.33, 0.33], abs=0.03) and top == pytest.approx([0, 1.58, 0.33], abs=0.08)  # its side is on the ground
    push, = game.lua.globals().pushes.values()
    assert list(push.values())[:2] == [1, 1] and push[3] == pytest.approx(0) and push[4] == pytest.approx(-20 * bin_.takes, abs=0.02)
    game.mod.onVehicleResetted(1)
    assert game.top(0, 0) == pytest.approx([0, 0, 0]) and game.top(0) == pytest.approx([0, 0, 1])
    game.drive(1, (0, 20), (0, 60), 20)
    x, y, z = game.top(1, 0)
    assert z == pytest.approx(0.33, abs=0.03) and abs(x) == pytest.approx(y - 40) == pytest.approx(0.33 / 2 ** 0.5, abs=0.03)  # on its side too
    game.drive(1, (0, 60), (0, 85), 20)
    assert game.top(2, 0)[2] == pytest.approx(0.05 + 0.9, abs=0.03)  # and the table over its end, from 5 cm up
    game.drive(1, (0, 100), (0, 140), 20)
    assert game.top(3, 0) == pytest.approx([0, 120, 0]) and len(game.lua.globals().pushes) == 3


def test_a_sign_is_as_wide_as_its_legs(row):
    game = Game(*row)
    game.drive(1, (-20, 50), (-3.1, 50), 15)
    assert game.top(5, 2)[2] == pytest.approx(2)
    game.drive(1, (1.9, 40), (1.9, 56), 15)  # its right leg is at 0.8, and the car reaches to 0.95
    assert game.top(5, 2)[2] == pytest.approx(2)
    game.drive(1, (1.7, 40), (1.7, 56), 15)
    assert game.top(5, 2)[2] < 0.2 and list(game.lua.globals().played.values()) == ["event:>Destruction>Vehicle>vehicle_part_impact"]


def test_a_post_on_a_bank_lies_on_it():
    found, kinds, _ = loose.things([put(POST, (0, 0, 10))], slope)
    up, down = Game(found, kinds), Game(found, kinds)
    up.drive(1, (-10, 0), (5, 0), 20, z=10.6)
    down.drive(1, (10, 0), (-5, 0), 20, z=10.6)
    for game, way in ((up, 1), (down, -1)):
        x, y, z = game.top(0)
        assert x * way > 0.9 and y == pytest.approx(0, abs=1e-6) and 0.02 < z - (10 + 0.2 * x) < 0.1
    over_a_wall = Game([dataclasses.replace(found[0], normal=np.array([0.98, 0, 0.2]))], kinds)
    over_a_wall.drive(1, (-10, 0), (5, 0), 20, z=10.6)
    x, _, z = over_a_wall.top(0)
    assert 0.8 < x < 0.9 and 9.4 < z < 9.5


def test_a_car_above_or_put_down_or_standing_knocks_nothing_over(row):
    game = Game(*row)
    game.drive(1, (0, -20), (0, 60), 20, z=8)
    game.drive(2, (0, -20), (0, 60), 0.5, dt=1)
    game.lua.globals().car(3, 40, 0, 0.6, 0, 1)
    game.mod.onUpdate(1 / 60, 1 / 60)
    game.lua.globals().cars[3].x = 0  # put there
    game.mod.onUpdate(1 / 60, 1 / 60)
    game.mod.onUpdate(1 / 60, 0)  # paused
    assert game.top(0)[2] == pytest.approx(1) and not len(game.lua.globals().played)


def test_a_level_ended_is_forgotten(row):
    game = Game(*row)
    game.mod.onClientEndMission("")
    game.drive(1, (0, -20), (0, 60), 20)
    assert game.top(0)[2] == pytest.approx(1)


def test_what_doesn_t_agree_is_told(row, tmp_path):
    found, kinds = row
    made = loose.objects(found, str)
    (tmp_path / loose.FILE).write_text(loose.listed(found, kinds), encoding="utf-8")
    assert loose.problems(tmp_path, made) == [f"the level has no {loose.SCRIPT_FILE}"]
    (tmp_path / loose.SCRIPT_FILE).write_text(loose.script("here"), encoding="utf-8")
    assert loose.problems(tmp_path, made) == []
    assert loose.problems(tmp_path, made[1:]) == ["loose.json tells of loose_0, which isn't there"]
    (tmp_path / loose.FILE).write_text(loose.listed(found[1:], kinds), encoding="utf-8")
    assert loose.problems(tmp_path, made) == ["loose_0 would never fall: loose.json doesn't tell of it"]
