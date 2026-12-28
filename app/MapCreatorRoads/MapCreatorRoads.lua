-- MapCreator Roads: a Custom Shaders Patch app that shows, on a track made with mapcreator, the road's name and number,
-- its speed limit, the distance left and the fixed speed cameras ahead.
--
-- Everything comes from one file in the track's folder, road_guide.json (docs/ac-format.md, "Road names on screen"). The app
-- only reads it and the car's place, heading and speed. It writes nothing but its own settings and never touches the car.
--
-- Part of mapcreator (https://github.com/Forcky/mapcreator), Apache License 2.0.

local FILE = 'road_guide.json'
local WIDE, HIGH = 420, 110 -- the window as designed; what's drawn scales with it

local NEAR_M = 30 -- a car this near the road's line is on it: no need to look along all of it
local LOST_M = 80 -- and one further from it than this is told nothing of the road ahead
local LOOK_EVERY_S = 0.25 -- how often the whole line is searched while it's lost
local WINDOW = 12 -- segments either side of the last one to look in
local JUMP_M = 100 -- a car that moves further than this between two frames was put there

local WARN_S, WARN_LEAST_M, WARN_MOST_M = 12, 200, 500 -- how far ahead of a camera to say so
local OVER_KMH = 3 -- how far over the limit counts as too fast at a camera
local CAUGHT_S, FLASH_S = 5, 0.35

local settings = ac.storage {
  number = true, -- the road's number
  left = true, -- the distance left
  cameras = true,
  flash = true,
  schools = true,
}

-- ---- the file ----

local function folders()
  local out = {}
  if ac.FolderID.CurrentTrack then out[1] = ac.getFolder(ac.FolderID.CurrentTrack) end
  out[#out + 1] = ac.getFolder(ac.FolderID.ContentTracks) .. '/' .. ac.getTrackID()
  return out
end

local function read()
  for _, folder in ipairs(folders()) do
    local text = io.load(folder .. '/' .. FILE)
    if text then
      local ok, doc = pcall(JSON.parse, text)
      if ok and doc and doc.version == 1 and doc.line and #doc.line > 1 then return doc end
    end
  end
  return nil
end

local guide = read()

-- ---- where the car is ----

local here = {
  segment = nil, -- of the line, that it was last beside
  at = nil, -- metres along the road
  way = 1, -- 1 going as the line runs, -1 the other way
  off = 0, -- metres from the line
  wait = 0, -- until the next look along the whole line
  car = nil,
}
local caught = { left = 0, flash = 0, kmh = 0, limit = 0 }

-- The nearest place on segments `first` to `last`: the segment, metres along the road, and how far off (squared). Past
-- either end of a circuit it goes on from the other. A road over or under this one is further than it looks on a map: height
-- counts twice.
local function nearest(p, first, last)
  local line, segments, segment, at, best = guide.line, #guide.line - 1, nil, nil, math.huge
  if not guide.closed then first, last = math.max(first, 1), math.min(last, segments) end
  for n = first, last do
    local i = (n - 1) % segments + 1
    local a, b = line[i], line[i + 1]
    local dx, dz = b[1] - a[1], b[3] - a[3]
    local long = dx * dx + dz * dz
    local t = long > 0 and ((p.x - a[1]) * dx + (p.z - a[3]) * dz) / long or 0
    t = math.min(math.max(t, 0), 1)
    local ex, ey, ez = p.x - a[1] - t * dx, 2 * (p.y - a[2] - t * (b[2] - a[2])), p.z - a[3] - t * dz
    local d = ex * ex + ey * ey + ez * ez
    if d < best then segment, at, best = i, a[4] + t * (b[4] - a[4]), d end
  end
  return segment, at, best
end

-- Metres from station `a` to `b` along the way the car goes: on a circuit, always ahead.
local function ahead(a, b)
  local d = (b - a) * here.way
  if guide.closed then d = d % guide.length_m end
  return d
end

-- The row of a list that holds at station `at`: each holds from its own first number to the next one's.
local function row_at(list, at)
  local row = list[1]
  for _, r in ipairs(list) do
    if r[1] > at then break end
    row = r
  end
  return row
end

-- The limit there for the way the car goes; nil where it isn't known, which the file has as 0.
local function limit_at(at)
  local row = row_at(guide.limits, at)
  local limit = row and row[here.way > 0 and 2 or 3] or 0
  return limit > 0 and limit or nil
end

local function school_at(at)
  for _, r in ipairs(guide.schools) do
    if at >= r[1] and at <= r[2] then return r end
  end
  return nil
end

-- The next camera ahead and how far it is.
local function next_camera()
  local found, best
  for _, r in ipairs(guide.cameras) do
    local d = ahead(here.at, r[1])
    if d > 0 and (not best or d < best) then found, best = r, d end
  end
  return found, best
end

-- Whether the car went past a camera since it was at `before`, too fast.
local function pass_cameras(before, kmh)
  local moved = ahead(before, here.at)
  if moved <= 0 or moved > JUMP_M then return end
  for _, r in ipairs(guide.cameras) do
    local d = ahead(before, r[1])
    if d > 0 and d <= moved then
      local limit = limit_at(r[1]) or r[2]
      if limit > 0 and kmh > limit + OVER_KMH then
        caught.left, caught.flash, caught.kmh, caught.limit = CAUGHT_S, FLASH_S, kmh, limit
      end
    end
  end
end

local function follow(car, index, dt)
  local segments = #guide.line - 1
  if here.car ~= index then here.car, here.segment, here.at, here.wait = index, nil, nil, 0 end
  local segment, at, off = nil, nil, math.huge
  if here.segment then
    segment, at, off = nearest(car.position, here.segment - WINDOW, here.segment + WINDOW)
  end
  if off <= NEAR_M * NEAR_M then
    here.wait = 0
  else
    here.wait = here.wait - dt
    if here.wait <= 0 then
      local s, a, o = nearest(car.position, 1, segments)
      if o < off then segment, at, off = s, a, o end
      here.wait = off > NEAR_M * NEAR_M and LOOK_EVERY_S or 0
    end
  end
  if not segment then return end
  local before = here.at
  here.segment, here.at, here.off = segment, at, math.sqrt(off)
  -- Which way it goes is the way it faces, so a car that spins or backs up a little doesn't change it at once.
  local a, b = guide.line[segment], guide.line[segment + 1]
  local dx, dz = b[1] - a[1], b[3] - a[3]
  local long = math.sqrt(dx * dx + dz * dz)
  if long > 0 then
    local along = (car.look.x * dx + car.look.z * dz) / long
    if not before or math.abs(along) > 0.5 then here.way = along < 0 and -1 or 1 end
  end
  if settings.cameras and before and here.off < LOST_M then pass_cameras(before, car.speedKmh) end
end

-- ---- what it shows ----

local function metres(d)
  if d >= 975 then return string.format('%.1f km', d / 1000) end
  local step = d > 175 and 50 or 10
  return string.format('%d m', math.max(math.floor(d / step + 0.5) * step, step))
end

-- What the second line says, and how it looks: the most pressing of what there is to say.
local function second_line(car)
  if caught.left > 0 then
    return string.format('Camera: %d in a %d zone', math.floor(caught.kmh + 0.5), caught.limit), 'caught'
  end
  if settings.cameras then
    local camera, d = next_camera()
    if camera and d <= math.min(math.max(car.speedKmh / 3.6 * WARN_S, WARN_LEAST_M), WARN_MOST_M) then
      return 'Speed camera in ' .. metres(d), 'warning'
    end
  end
  local school = settings.schools and school_at(here.at)
  if school then return string.format('School zone: %d at %s', school[3], school[4]), 'plain' end
  local finish = here.way > 0 and guide.finish_m.forward or here.way < 0 and guide.finish_m.back
  local left = settings.left and finish and ahead(here.at, finish) or 0
  if left > 0 then return metres(left) .. (guide.closed and ' left in the lap' or ' to the finish'), 'plain' end
  return nil, 'plain'
end

local WHITE, BLACK, RED = rgbm(1, 1, 1, 1), rgbm(0, 0, 0, 1), rgbm(0.8, 0.06, 0.09, 1)
local PANEL, FAINT = rgbm(0.05, 0.06, 0.08, 0.8), rgbm(0.78, 0.81, 0.85, 1)
local GREEN, YELLOW, AMBER = rgbm(0.0, 0.33, 0.2, 1), rgbm(1, 0.85, 0.2, 1), rgbm(1, 0.72, 0.1, 1)

-- One line of text in a box, at `size` or as much smaller as it takes to fit: a letter is taken to be 0.52 of the size wide.
local function text(words, size, x, y, w, h, color, how)
  local fits = w / (0.52 * math.max(#words, 1))
  ui.setCursor(vec2(x, y))
  ui.dwriteTextAligned(words, math.min(size, fits), how or ui.Alignment.Start, ui.Alignment.Center, vec2(w, h), false, color)
end

local function sign(limit, x, y, r)
  ui.drawCircleFilled(vec2(x, y), r, RED, 48)
  ui.drawCircleFilled(vec2(x, y), r * 0.8, WHITE, 48)
  text(tostring(limit), r * 0.95, x - r, y - r, 2 * r, 2 * r, BLACK, ui.Alignment.Center)
end

function script.windowMain(dt)
  local size = ui.windowSize()
  local k = math.min(size.x / WIDE, size.y / HIGH)
  local w, h = size.x, HIGH * k
  ui.drawRectFilled(vec2(0, 0), vec2(w, h), PANEL, 10 * k)
  if ui.pushDWriteFont then ui.pushDWriteFont('Segoe UI;Weight=SemiBold') end
  if not guide then
    text('This track has no road names', 20 * k, 20 * k, 0, w - 40 * k, h, FAINT)
  else
    local index = math.max(ac.getSim().focusedCar, 0)
    local car = ac.getCar(index)
    if car then
      follow(car, index, dt)
      caught.left, caught.flash = math.max(caught.left - dt, 0), math.max(caught.flash - dt, 0)
    end
    if car and here.off > LOST_M and caught.left <= 0 then
      text('Off the road', 20 * k, 20 * k, 0, w - 40 * k, h, FAINT)
    elseif car and here.at then
      local x, limit, road = 20 * k, limit_at(here.at), row_at(guide.roads, here.at)
      if limit then
        sign(limit, 55 * k, 55 * k, 40 * k)
        x = 110 * k
      end
      local room = w - x - 16 * k
      local name, number = road and road[2] or '', road and road[3] or ''
      if name == '' then name, number = number, '' end
      if name == '' then name = 'Unnamed road' end
      text(name, 28 * k, x, 12 * k, room, 44 * k, WHITE)
      local words, how = second_line(car)
      local y, high = 60 * k, 34 * k
      if how ~= 'plain' then
        ui.drawRectFilled(vec2(x, y), vec2(x + room, y + high), how == 'caught' and RED or AMBER, 6 * k)
        text(words, 20 * k, x + 10 * k, y, room - 20 * k, high, how == 'caught' and WHITE or BLACK)
      else
        if settings.number and number ~= '' then
          local wide = (14 + 12 * #number) * k
          ui.drawRectFilled(vec2(x, y + 3 * k), vec2(x + wide, y + high - 3 * k), GREEN, 5 * k)
          text(number, 18 * k, x, y, wide, high, YELLOW, ui.Alignment.Center)
          x, room = x + wide + 10 * k, room - wide - 10 * k
        end
        if words then text(words, 19 * k, x, y, room, high, FAINT) end
      end
      if settings.flash and caught.flash > 0 then
        ui.drawRectFilled(vec2(0, 0), vec2(w, h), rgbm(1, 1, 1, caught.flash / FLASH_S), 10 * k)
      end
    end
  end
  if ui.popDWriteFont then ui.popDWriteFont() end
end

local function tick(label, key)
  if ui.checkbox(label, settings[key]) then settings[key] = not settings[key] end
end

function script.windowSettings(dt)
  tick('Road number', 'number')
  tick('Distance to the finish', 'left')
  tick('School zones', 'schools')
  tick('Speed cameras', 'cameras')
  tick('Flash when a camera catches you', 'flash')
end
