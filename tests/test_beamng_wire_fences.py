"""Wire fences that go down when a car drives into them (`core.beamng.wire_fences`). The script runs in `test_beamng_loose`'s stand-in for the game."""

import json

import numpy as np
import pytest
from test_beamng_loose import GAME, Game

from mapcreator.core import fences
from mapcreator.core.beamng import formats, from_ac, ground, loose, turn_over, wire_fences
from mapcreator.core.scene import LocalFrame

MORE = """
made, slowed = 100000, {}
function createObject(class)
  made = made + 1
  local o = {id = made, class = class, set = {}, told = 0, scale = vec3(1, 1, 1)}
  function o:getID() return self.id end
  function o:setField(k, n, v) self.set[k] = v end
  function o:registerObject(name) assert(not things[name], name) self.name = name things[name], things[self.id] = self, self end
  function o:setPosRot(x, y, z, a, b, c, d) self.at, self.rot = vec3(x, y, z), quat(a, b, c, d) end
  function o:setScale(v) self.scale = v end
  function o:updateInstanceRenderData() self.told = self.told + 1 end
  function o:delete() things[self.name], things[self.id] = nil, nil end
  return o
end
scenetree.MissionGroup = {addObject = function(self, o) assert(o.name and not o.canSave) end}
function there()
  local out = {}
  for k, o in pairs(things) do if type(k) == "number" and o.class then table.insert(out, o) end end
  return out
end
local car0 = car
function car(id, ...)
  car0(id, ...)
  cars[id].getRefNodeId = function() return 7 end
  cars[id].applyClusterVelocityScaleAdd = function(c, node, k, x, y, z)
    assert(node == 7 and k == 1 and z == 0)
    table.insert(slowed, -(x * c.fx + y * c.fy))
  end
end
"""


def rise(xy):
    return 10 + 0.1 * np.atleast_2d(xy)[:, 1]


def strung(*lines, cut=None):
    """The fences along `lines`, as the ordinary track has them, and what's found in them."""
    runs = [fences.Run(np.asarray(xy, float), "L", np.linspace(0, 10, len(xy))) for xy in lines]
    built = fences.build(fences.Plan(runs), LocalFrame(0, 0, 0), lambda x, y: rise(np.column_stack([np.ravel(x), np.ravel(y)])).reshape(np.shape(x)))
    parts = {wire_fences.POSTS: [], wire_fences.WIRES: []}
    for m in built.meshes:
        p = formats.Part("", from_ac(m.positions), from_ac(m.normals), np.asarray(m.uvs, float), np.asarray(m.triangles))
        parts[m.name[:len(wire_fences.POSTS)]].append(ground.parted(p, cut)[0] if cut is not None else p)
    return parts, wire_fences.found(*parts.values(), rise)


def corners(parts):
    return np.concatenate([p.pos[p.tri].reshape(-1, 9) for p in parts if p is not None])


@pytest.fixture(scope="module")
def paddock():
    return strung([(0, 0), (0, 100)])


def test_a_fence_is_found_in_its_meshes_and_nothing_is_lost(paddock):
    parts, (made, posts, wires) = paddock
    assert len(made.bays) == 20 and len(made.at) == 3 and wires is None
    assert made.posts == pytest.approx(np.column_stack([np.zeros(21), 5.0 * np.arange(21), 10 + 0.5 * np.arange(21)])[made.posts[:, 1].round().astype(int) // 5], abs=1e-3)
    kind = dict(zip(made.posts[:, 1].round().astype(int).tolist(), made.kinds.tolist()))
    assert kind[0] == kind[100] == wire_fences.STAYS_UP  # with the stays at both ends, which are left as they are
    assert [kind[5 * k] for k in range(1, 20)] == [0 if k % fences.TIMBER_EVERY == 0 else 1 for k in range(1, 20)]
    assert np.bincount(made.piece).tolist() == [8, 8, 4]
    assert made.normals == pytest.approx(np.tile(np.array([0, -0.1, 1]) / np.hypot(1, 0.1), (21, 1)))
    before = corners([*parts[wire_fences.POSTS], *parts[wire_fences.WIRES]])
    after = np.concatenate([corners([posts, wires]), *(corners([formats.Part("", p.pos + at, p.nrm, p.uv, p.tri)]) for p, at in zip(made.parts, made.at))])
    assert np.sort(after.round(2), axis=0) == pytest.approx(np.sort(before.round(2), axis=0), abs=0.011)


def test_an_opening_leaves_the_bays_beside_it_as_they_are():
    import shapely
    gap = shapely.box(-2, 41, 2, 53)
    shapely.prepare(gap)
    parts, (made, posts, wires) = strung([(0, 0), (0, 100)], cut=gap)
    assert len(made.bays) == 17 and wires is not None  # 40 to 55 m
    assert not ((made.posts[made.bays][:, :, 1] > 41) & (made.posts[made.bays][:, :, 1] < 53)).any()
    assert np.bincount(made.piece).tolist() == [8, 8, 1]
    assert strung([(0, 0), (0, 100)], cut=shapely.box(-2, -2, 2, 102))[1][0] is None


def test_what_a_track_without_fences_has():
    assert wire_fences.found([], [None], rise) == (None, None, None)
    parts, _ = strung([(0, 0), (0, 40)])
    made, posts, wires = wire_fences.found(parts[wire_fences.POSTS], [], rise)
    assert made is None and wires is None and len(posts.tri)


def test_what_the_script_is_told_is_turned_over_where_cars_keep_right():
    (made, *_) = strung([(0, 0), (30, 5), (60, 0)])[1]
    told = loose.listed([], [], wire_fences.listed(made, str))
    over = turn_over.turned(loose.FILE, told)
    was, now = json.loads(told)["fences"], json.loads(over)["fences"]
    assert len(was["posts"]) > 5 and np.allclose(np.array(now["posts"]), np.array(was["posts"]) * (-1, 1, 1, -1, 1, 1, 1, 1))
    assert now | {"posts": 0} == was | {"posts": 0}
    assert json.loads(turn_over.turned(loose.FILE, over)) == json.loads(told)


class Paddock(Game):
    def __init__(self, made, level="here"):
        import lupa.luajit21 as lupa
        self.lua = lua = lupa.LuaRuntime()
        lua.execute(GAME)
        lua.execute(MORE)
        told = json.loads(loose.listed([], [], wire_fences.listed(made, str)))
        lua.globals().told = lua.table_from({f"/levels/{level}/{loose.FILE}": self._table(told)})
        for k, o in enumerate(wire_fences.objects(made, str, str)):
            lua.globals().stand(100 + k, o["name"], *o["position"], 0)
        self.made = made
        self.mod = lua.execute(loose.script(level))
        self.mod.onClientStartMission(f"/levels/{level}/info.json")

    def there(self, shape):
        out = []
        for o in self.lua.globals().there().values():
            if o.set.shapeName == shape:
                out.append((np.array([o.at.x, o.at.y, o.at.z]), np.array(self.lua.globals().top(o.id, o.scale.z))))
        return sorted(out, key=lambda p: (round(p[0][1], 1), p[0][2]))

    def pieces(self):
        return [self.lua.globals().things[f"fence_{k}"].at.z for k in range(len(self.made.at))]


def test_the_bay_a_car_drives_into_goes_down_with_its_wires(paddock):
    made = paddock[1][0]
    game = Paddock(made)
    stood = made.at[:, 2].tolist()
    game.drive(1, (-10, 12.5), (-2.3, 12.5), 15, z=11.8)
    assert not len(game.lua.globals().slowed) and game.pieces() == stood
    game.drive(1, (-10, 12.5), (10, 12.5), 15, z=11.8)
    assert list(game.lua.globals().slowed.values()) == [pytest.approx(15 - np.sqrt(15**2 - 16), abs=1e-6)] and len(game.lua.globals().played) == 1
    assert game.pieces()[0] < -900 and game.pieces()[1:] == stood[1:]
    pickets = game.there("picket")
    assert len(pickets) == 7 and len(game.there("timber")) == 1  # 5 to 40 m: the end's strainer stays as it was
    for foot, top in pickets:
        if foot[1] in (pytest.approx(10), pytest.approx(15)):
            assert top[0] - foot[0] > 0.99 and abs(top[2] - foot[2]) < 0.1  # away from the car, on the ground
        else:
            assert top - foot == pytest.approx([0, 0, 1])
    wires = game.there("wire")
    assert len(wires) == 8 * 4
    ends = [e for w in wires for e in w]
    for y, over in ((5, False), (10, True), (15, True), (20, False)):
        mine = sorted(e[0] if over else e[2] - (10 + 0.1 * y) for e in ends if e[1] == pytest.approx(y, abs=0.01))
        want = sorted([*fences.WIRES_M] * 2)
        assert mine == pytest.approx(want, abs=0.01)  # each still at its place on the post, lying or standing
    game.mod.onVehicleResetted(1)
    assert game.pieces() == stood and not game.there("wire") and not game.there("picket")
    game.drive(1, (10, 12.5), (-10, 12.5), 3, z=11.8)
    assert game.lua.globals().slowed[2] == pytest.approx(1.5) and game.there("picket")[1][1][0] < -0.99  # slow, and the other way


def test_a_car_along_a_fence_takes_down_all_it_passes(paddock):
    made = paddock[1][0]
    game = Paddock(made)
    game.drive(1, (0.5, 2), (0.5, 30), 20, z=19)  # over it
    assert not len(game.lua.globals().slowed)
    game.drive(1, (0.5, 2), (0.5, 30), 20, z=11.6)  # and into the ground from 23 m on
    down = [foot[1] for foot, top in game.there("picket") if top[2] - foot[2] < 0.2]
    assert down == pytest.approx([5, 10, 15, 20], abs=0.01) and sum(z < -900 for z in game.pieces()) == 1
    assert len(game.lua.globals().slowed) == 5


def test_a_long_run_of_fence_goes_down_only_so_far():
    _, (made, *_) = strung([(0, 0), (0, 3000)])
    game = Paddock(made)
    for y in np.arange(2.5, 3000, 40):
        game.drive(1, (-4, y), (4, y), 20, z=float(rise((0, y))[0]) + 0.6)
    assert sum(z < -500 for z in game.pieces()) == 60
    game.mod.onVehicleResetted(1)
    assert game.pieces() == made.at[:, 2].tolist() and not len(game.lua.globals().there())


def test_the_list_and_the_objects_agree(paddock, tmp_path):
    made = paddock[1][0]
    objects = wire_fences.objects(made, str, str)
    (tmp_path / loose.SCRIPT_FILE).write_text(loose.script("here"), encoding="utf-8")
    (tmp_path / loose.FILE).write_text(loose.listed([], [], wire_fences.listed(made, str)), encoding="utf-8")
    assert loose.problems(tmp_path, objects) == []
    assert loose.problems(tmp_path, objects[1:]) == ["loose.json tells of fence_0, which isn't there"]
