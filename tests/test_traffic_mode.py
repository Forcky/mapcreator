"""Our own game mode for two-way traffic (`core.traffic_mode`), run in Lua against stand-ins for what it calls in CSP."""

import re

import lupa.luajit21 as lupa
import pytest

from mapcreator.core import traffic, traffic_mode

# A straight road 12 km long, east along x, with a lane each way. As CSP's own code does, `tryCreateWandering` picks any
# place 400 to 1,000 m from the player, and a car over `despawnDistance` away is taken off.
CSP = """
local V = {}; V.__index = V
function V:dot(o) return self.x * o.x + self.y * o.y + self.z * o.z end
function vec3(x, y, z) return setmetatable({ x = x or 0, y = y or 0, z = z or 0 }, V) end
script, player, toasts, warnings = {}, { position = vec3(), look = vec3(1) }, {}, {}
ac = { INIConfig = { scriptSettings = function() return { mapSection = function(_, _, d) settings = d return d end } end },
  addMainMenuSettings = function(f) menu = f end, getCar = function() return player end,
  warn = function(s) warnings[#warnings + 1] = s end }
ui = { Icons = {}, toast = function(_, s) toasts[#toasts + 1] = s end, pushItemWidth = function() end,
  popItemWidth = function() end, slider = function(id, v, from, to) return slide and slide(id, v, from, to) or v end }
package.add = function(dir) added = (added or 0) + 1 end
local LENGTH = 12000
local Lane = {}; Lane.__index = Lane
local function lane(name, way, z) return setmetatable({ name = name, way = way, z = z, orderedCars = {},
  edgesMeta = setmetatable({}, { __index = function() return { dir = vec3(way) } end }) }, Lane) end
function Lane:worldToPointEdgePos(p)
  if p.x < 0 or p.x > LENGTH then return 0, 0 end
  local d = self.way > 0 and p.x or LENGTH - p.x
  return math.floor(d / 3) + 1, d / 3 % 1
end
function Lane:pointEdgePosToDistance(i, e) return (i - 1 + e) * 3 end
function Lane:interpolateDistance(d) return vec3(self.way > 0 and d or LENGTH - d, 0, self.z) end
function Lane:interpolateInto(v, i, e) local p = self:interpolateDistance((i - 1 + e) * 3); v.x, v.y, v.z = p.x, p.y, p.z end
Config = { despawnDistance = 1500 }
Grid = {}; Grid.__index = Grid
function Grid:update() end
function Grid:randomPath() started.usual = true end
Path = {}
function Path.tryCreateWandering(grid)
  local lanes = grid.lanes
  local l, d = lanes[math.random(#lanes)], math.random() * LENGTH
  local far = math.abs(l:interpolateDistance(d).x - player.position.x)
  if far > 400 and far < 1000 then return { nextLane = l, nextLanePos = d } end
end
Tags = { Blocking = {}, Lane = {} }
Guide = setmetatable({}, { __call = function(G, path, driver) return setmetatable({ path = path, driver = driver }, { __index = G }) end })
function Guide:distanceToNextCar() return 1, blocking, Tags.Blocking end
for name, module in pairs { TrafficConfig = Config, TrafficGrid = Grid, TrafficPath = Path, TrafficGuide = Guide, DistanceTags = Tags } do
  package.preload[name] = function() return module end
end
local list = setmetatable({}, { __index = { filter = function(self, f) local r = {} for i = 1, #self do if f(self[i]) then r[#r + 1] = self[i] end end return r end } })
list[1], list[2] = lane('With the player', 1, -1.6), lane('Oncoming 1', -1, 1.6)
started = {}
package.preload['shared/sim/traffic'] = function() return {
  lookup = function(online, f) asked_online = online; f(missing, { jsonConfigurationFilename = 'traffic.json' }) end,
  run = function(p) ran = p; return { update = step, draw3D = function() drawn = true end } end } end
local grid = setmetatable({ lanes = list }, Grid)
local clock, cars = 0, {}
function step(dt)
  clock = clock + dt
  grid:update(dt)
  for k = 1, ran.driversCount do
    local c = cars[k]
    if not c then
      local driver = {}
      local guide = grid:randomPath(driver)
      if guide then
        local l = guide.path.nextLane
        c = { lane = l, distance = guide.path.nextLanePos, speed = (0.6 + 0.4 * driver.speedy) * 20,
          calculateCurrentPosInto = function(c, v) local p = c.lane:interpolateDistance(c.distance); v.x, v.y, v.z = p.x, p.y, p.z end }
        cars[k] = c; l.orderedCars[#l.orderedCars + 1] = c
        started[#started + 1] = { t = clock, way = l.way, ahead = l:interpolateDistance(c.distance).x - player.position.x, speedy = driver.speedy }
      end
    else
      c.distance = c.distance + c.speed * dt
      local x = c.lane:interpolateDistance(c.distance).x
      if c.distance > LENGTH or math.abs(x - player.position.x) > Config.despawnDistance then
        cars[k] = nil
        for i, o in ipairs(c.lane.orderedCars) do if o == c then table.remove(c.lane.orderedCars, i) break end end
      end
    end
  end
end
function drive(seconds, speed)
  local most = 0
  for _ = 1, seconds * 20 do
    player.position.x = player.position.x + speed / 20
    script.simUpdate(0.05)
    local same = 0
    for _, c in ipairs(list[speed < 0 and 2 or 1].orderedCars) do
      if (c.lane:interpolateDistance(c.distance).x - player.position.x) * (speed < 0 and -1 or 1) > 0 then same = same + 1 end
    end
    most = math.max(most, same)
  end
  return most
end
"""


class Game:
    def __init__(self, before="", oncoming=10, same_way=3):
        self.lua = lupa.LuaRuntime()
        self.lua.execute("math.randomseed(3)")
        self.lua.execute(CSP + before)
        self.lua.execute(traffic_mode.MODE)
        self.g = self.lua.globals()
        self.g.settings.ONCOMING, self.g.settings.SAME_WAY = oncoming, same_way

    def started(self):
        return [dict(s) for s in self.g.started.values() if lupa.lua_type(s) == "table"]


@pytest.mark.parametrize("asked", [5, 20])
def test_as_many_oncoming_cars_as_asked_for_and_all_of_them_ahead(asked):
    game = Game(oncoming=asked)
    game.g.player.position.x = 100
    most = game.g.drive(400, 20)
    cars = game.started()
    oncoming = [c for c in cars if c["way"] < 0]
    assert len(oncoming) / 400 * 60 == pytest.approx(asked, rel=0.25)
    assert min(c["ahead"] for c in cars) > traffic_mode.AHEAD_M
    assert 3 <= most <= 4  # one it left behind may come past again
    assert any(c["way"] > 0 for c in cars)


def test_it_follows_the_player_who_turns_round():
    game = Game()
    game.g.player.position.x = 9000
    game.g.player.look = game.g.vec3(-1)
    most = game.g.drive(300, -20)
    cars = game.started()[1:]  # the first may start before the mode has looked which way the player faces
    assert max(c["ahead"] for c in cars) < -traffic_mode.AHEAD_M  # further back along the road, so ahead of them
    assert sum(c["way"] > 0 for c in cars) / 5 == pytest.approx(10, rel=0.3)
    assert 0 < most <= 4


def test_either_kind_can_be_turned_off_while_driving():
    game = Game(oncoming=0, same_way=0)
    game.g.player.position.x = 100
    game.g.drive(60, 20)
    assert game.started() == []
    game.lua.execute("function slide(id, v, from, to) assert(from == 0 and v <= to) return id == '##oncoming' and to or v end")
    game.g.menu()
    game.g.drive(120, 20)
    cars = game.started()
    assert {c["way"] for c in cars} == {-1} and len(cars) / 2 == pytest.approx(40, rel=0.3)


def test_it_runs_on_an_older_csp_with_no_room_in_the_esc_menu():
    game = Game("ac.addMainMenuSettings = nil")
    game.g.player.position.x = 100
    game.g.drive(60, 20)
    assert game.g.menu is None and {c["way"] for c in game.started()} == {1, -1}


def test_the_slowest_drivers_do_not_go_the_player_s_way():
    game = Game(same_way=10)
    game.g.player.position.x = 100
    game.g.drive(400, 20)
    speedy = {way: [c["speedy"] for c in game.started() if c["way"] == way] for way in (1, -1)}
    assert min(speedy[1]) >= 0.5 and min(speedy[-1]) < 0.3


@pytest.mark.parametrize("across, way, brakes", [(-1.6, 1, False), (0.2, 1, True), (-1.6, -1, True)],
                         ids=["in their own lane", "over the middle", "going the same way"])
def test_an_oncoming_driver_passes_a_player_who_keeps_left(across, way, brakes):
    """Their lane is 1.6 m the other side of the middle. CSP says to stop for the player, 1 m away."""
    game = Game()
    game.lua.execute("""
      function meet(z, way)
        blocking = { getPosRef = function() return vec3(500, 0, z) end, getDirRef = function() return vec3(way) end }
        local grid = setmetatable({ lanes = nil }, Grid)
        local g = Guide({}, { getDirRef = function() return vec3(-1) end })
        g._curCursor = { lane = theirs, distanceToNextCar = function() return 80, 'the car ahead', Tags.Lane end }
        return g:distanceToNextCar()
      end""")
    game.g.drive(1, 1)
    game.lua.execute("""theirs = { worldToPointEdgePos = function() return 3, 0 end,
      interpolateInto = function(_, v) v.x, v.y, v.z = 500, 0, 1.6 end }""")
    assert game.g.meet(across, way)[0] == (1 if brakes else 80)


def test_another_csp_s_traffic_runs_as_it_is_with_few_cars():
    game = Game("Path.tryCreateWandering = nil")
    assert game.g.ran.driversCount == traffic_mode.UNSHARED and len(game.g.warnings) == 1
    game.g.script.simUpdate(0.05)
    assert game.g.started.usual  # CSP's own choice of places


@pytest.mark.parametrize("before", ["package.preload['shared/sim/traffic'] = nil", "missing = 'traffic data is missing'"],
                         ids=["no traffic in this CSP", "no lanes on this track"])
def test_it_says_so_where_there_can_be_no_traffic(before):
    game = Game(before)
    game.g.script.simUpdate(0.05)
    game.g.script.draw3D()
    assert len(game.g.toasts) == 1 and game.g.ran is None


def test_it_never_looks_for_lanes_online_and_draws_csp_s_cars():
    game = Game()
    game.g.script.draw3D()
    assert game.g.asked_online is False and game.g.drawn and game.g.ran.jsonConfigurationFilename == "traffic.json"


def test_the_files_are_where_csp_looks_for_modes_and_name_our_layouts():
    files = traffic_mode.files()
    assert {n.removeprefix(traffic_mode.FOLDER + "/") for n in files} == {"manifest.ini", "settings.ini",
                                                                         "description.txt", "mode.lua"}
    assert re.fullmatch(r"extension/lua/new-modes/[a-z-]+", traffic_mode.FOLDER)
    for text in files.values():
        assert text.isascii() and text.count(b"\n") == text.count(b"\r\n") > 0
    assert f"ALLOWED_TRACKS=#{traffic.OWN_TAG}\r\n".encode() in files[f"{traffic_mode.FOLDER}/manifest.ini"]
    for key, (now, least, most) in {"ONCOMING": traffic_mode.ONCOMING_A_MINUTE, "SAME_WAY": traffic_mode.SAME_WAY}.items():
        line = re.search(rf"^{key}=(\d+) ; .*; from (\d+) to (\d+)$", traffic_mode.SETTINGS, re.M)
        assert [int(v) for v in line.groups()] == [now, least, most]
