-- MapCreator Roads: a Custom Shaders Patch app that shows, on a track made with mapcreator, the road's name and number,
-- its speed limit, the distance left and the fixed speed cameras ahead, and, in a second window, the time at places along
-- a road with two ends, against the driver's best run.
--
-- Everything comes from one file in the track's folder, road_guide.json (docs/ac-format.md, "Road names on screen" and "Split
-- times"). The app only reads it, the car's place, heading and speed, and the game's own lap clock. It writes nothing but its
-- settings and each road's best run, and never touches the car.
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
local GRID_M = 300 -- a run starts from the grid behind the start gate, at most this far back
local SETTLE_S = 0.5 -- how long past the finish to wait for the game's own time
local SAME_M = 5 -- a gate or a split that has moved further than this isn't the same one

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

local function tracker()
  return {
    segment = nil, -- of the line, that it was last beside
    at = nil, -- metres along the road
    way = 1, -- 1 going as the line runs, -1 the other way
    off = 0, -- metres from the line
    wait = 0, -- until the next look along the whole line
    car = nil,
  }
end
local here = tracker() -- the car on screen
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

-- Finds a car on the road, from where the tracker `on` last had it, which it returns: nil where it hadn't.
local function follow(on, car, index, dt)
  local segments = #guide.line - 1
  if on.car ~= index then on.car, on.segment, on.at, on.wait = index, nil, nil, 0 end
  local segment, at, off = nil, nil, math.huge
  if on.segment then
    segment, at, off = nearest(car.position, on.segment - WINDOW, on.segment + WINDOW)
  end
  if off <= NEAR_M * NEAR_M then
    on.wait = 0
  else
    on.wait = on.wait - dt
    if on.wait <= 0 then
      local s, a, o = nearest(car.position, 1, segments)
      if o < off then segment, at, off = s, a, o end
      on.wait = off > NEAR_M * NEAR_M and LOOK_EVERY_S or 0
    end
  end
  if not segment then return nil end
  local before = on.at
  on.segment, on.at, on.off = segment, at, math.sqrt(off)
  -- Which way it goes is the way it faces, so a car that spins or backs up a little doesn't change it at once.
  local a, b = guide.line[segment], guide.line[segment + 1]
  local dx, dz = b[1] - a[1], b[3] - a[3]
  local long = math.sqrt(dx * dx + dz * dz)
  if long > 0 then
    local along = (car.look.x * dx + car.look.z * dz) / long
    if not before or math.abs(along) > 0.5 then on.way = along < 0 and -1 or 1 end
  end
  return before
end

-- ---- the times along a run ----

-- Whether CSP's Rally Stage mode is running. It keeps its own time from its own "Go" and marks every lap as one that doesn't
-- count, so runs in it have a best of their own, whatever the game says of them.
local function rally_stage()
  local ok, mode = pcall(function() return ac.INIConfig.raceConfig():get('RACE', '__CM_CUSTOM_MODE', '') end)
  return ok and mode == 'rally'
end

-- The game's lap clock starts at a road's start gate and stops at its finish, but the game takes no time in between. So the
-- app reads the clock as the car goes past each of the file's splits, and keeps the best run each way in each car.
local run -- nil where the track has no splits
do
  local starts = guide and guide.start_m or {}
  local key = starts.forward and 'forward' or 'back'
  if starts.forward and starts.back and string.sub(ac.getTrackLayout() or '', 1, 7) == 'reverse' then key = 'back' end
  if starts[key] then
    run = {
      way = key == 'forward' and 1 or -1,
      start = starts[key],
      marks = {}, -- the splits' stations as they come, then the finish's
      times = {}, -- when the car went past each, in ms
      best = nil, -- and those of the best run before this one
      last = 0, -- the last one passed
      on = false, -- between the start gate and the finish
      gone = false, -- the car has left the start gate behind
      wait = nil, -- past the finish by its place, for the game's own time
      counts = true, -- not where the game says the run just finished doesn't, or drove it itself
      saved = false, -- it's now the best
      clock = 0, -- the game's, and its count of laps, a frame ago
      laps = nil,
      rally = rally_stage(),
    }
    run.key = 'best.' .. ac.getTrackID() .. '.' .. key .. (run.rally and '.rally.' or '.')
    for i, m in ipairs(guide.splits_m[key]) do run.marks[i] = m end
    run.marks[#run.marks + 1] = guide.finish_m[key]
  end
end
local driver = tracker() -- the player's own car, whatever is on screen

local function numbers(text)
  local out = {}
  for n in string.gmatch(text, '[^,]+') do out[#out + 1] = tonumber(n) end
  return out
end

-- The best run kept for this road, way and car; nil where there's none, or the road has been built anew with its gates or
-- splits somewhere else.
local function kept()
  local marks, times = string.match(ac.storage[run.key .. ac.getCarID(0)] or '', '^([^|]+)|([^|]+)$')
  if not marks then return nil end
  marks, times = numbers(marks), numbers(times)
  if #marks ~= #run.marks + 1 or #times ~= #run.marks or math.abs(marks[1] - run.start) > SAME_M then return nil end
  for i, m in ipairs(run.marks) do
    if math.abs(marks[i + 1] - m) > SAME_M then return nil end
  end
  return times
end

local function keep()
  ac.storage[run.key .. ac.getCarID(0)] = string.format('%.1f,%s|%s', run.start, table.concat(run.marks, ','),
    table.concat(run.times, ','))
end

-- An empty table, for a run that starts now or one to come.
local function clear(on)
  run.on, run.gone, run.wait, run.times, run.last = on, false, nil, {}, 0
  run.counts, run.saved, run.best = true, false, kept()
end

local function over(car)
  run.on, run.wait = false, nil
  for i = 1, #run.marks do
    if not run.times[i] then return end
  end
  local n = #run.marks
  run.counts = (car.isLastLapValid or run.rally) and not car.isAIControlled
  run.saved = run.counts and not (run.best and run.best[n] <= run.times[n])
  if run.saved then keep() end
end

local function time_run(dt)
  local car = ac.getCar(0)
  if not car or ac.getSim().isReplayActive then return end
  local clock, laps, was = car.lapTimeMs, car.lapCount, run.clock
  local before, n = follow(driver, car, 0, dt), #run.marks
  if not run.laps then run.laps, run.best = laps, kept() end
  local past = driver.at and (driver.at - run.start) * run.way or 0
  -- Every pit box is behind the start gate, and the game's clock runs on in them: only the car's place tells it's back there.
  if run.gone and past < 0 then clear(false) end
  run.gone = run.gone or run.on and past > SAME_M
  if run.on and before then
    local moved = (driver.at - before) * run.way
    for i, m in ipairs(run.marks) do
      local d = (m - before) * run.way
      if d > 0 and d <= moved and moved <= JUMP_M and not run.times[i] then
        run.times[i] = was + math.max(clock - was, 0) * d / moved
        run.last = i
        if i == n then run.wait = SETTLE_S end
      end
    end
  end
  if laps > run.laps and run.on then -- the game has the car over the finish, and its own time for the run
    if car.previousLapTimeMs > 0 then run.times[n], run.last = car.previousLapTimeMs, n end
    over(car)
  elseif run.wait then -- it's past the finish, and the game hasn't said so
    run.wait = run.wait - dt
    if run.wait <= 0 then over(car) end
  elseif clock > 0 and (was == 0 or clock < was) then
    if driver.at and past > -GRID_M and past < JUMP_M then clear(true) end
  elseif clock < was then -- the session starts again
    clear(false)
  end
  run.clock, run.laps = clock, laps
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
      local before = follow(here, car, index, dt)
      if settings.cameras and before and here.off < LOST_M then pass_cameras(before, car.speedKmh) end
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

-- ---- the split times ----

local TALL, ROWS = 214, 5 -- the window's height as designed, and how many of the times it has room for
local SPLITS_WIDE = 300
local FASTER, SLOWER = rgbm(0.25, 0.85, 0.4, 1), rgbm(1, 0.42, 0.36, 1)
local DIM = rgbm(0.78, 0.81, 0.85, 0.6)

-- Both in hundredths, cut off as the game's own are, so a time and a difference on the screen add up.
local function hundredths(ms) return math.floor(ms / 10) end

local function clock_words(ms)
  local c = hundredths(ms)
  return string.format('%d:%02d.%02d', math.floor(c / 6000), math.floor(c / 100) % 60, c % 100)
end

-- How far behind the best run (+) or ahead of it (-) the car was at mark `i`, and the colour for it; nil without a best run.
local function difference(i)
  if not run.best or not run.times[i] then return nil end
  local c = hundredths(run.times[i]) - hundredths(run.best[i])
  local a = math.abs(c)
  local words = a < 6000 and string.format('%d.%02d', math.floor(a / 100), a % 100) or clock_words(a * 10)
  return (c > 0 and '+' or c < 0 and '−' or '') .. words, c > 0 and SLOWER or FASTER
end

local function no_splits()
  if guide and guide.closed then return 'A circuit: the game times its sectors' end
  if guide then return 'Build this track again for split times' end
  return 'This track has no split times'
end

function script.windowSplits(dt)
  local size = ui.windowSize()
  local k = math.min(size.x / SPLITS_WIDE, size.y / TALL)
  local rows = run and math.min(ROWS, #run.marks) or 0
  local w, h = size.x, (TALL - 28 * (ROWS - math.max(rows, 1))) * k -- no taller than what's in it
  ui.drawRectFilled(vec2(0, 0), vec2(w, h), PANEL, 10 * k)
  if ui.pushDWriteFont then ui.pushDWriteFont('Segoe UI;Weight=SemiBold') end
  if not run then
    text(no_splits(), 18 * k, 16 * k, 0, w - 32 * k, h, FAINT)
  else
    local n, x, wide = #run.marks, 16 * k, w - 32 * k
    -- On top, the clock as it runs, or the run just finished; beside it, how the car stood at the last place it passed.
    local total = run.times[n] or run.on and run.clock or 0
    text(clock_words(total), 34 * k, x, 8 * k, wide * 0.55, 48 * k, WHITE)
    local words, color = difference(run.last)
    if not run.counts then
      words, color = 'Not counted', FAINT
    elseif not words then
      words, color = run.saved and 'First run' or '', FAINT
    end
    text(words, 26 * k, x + wide * 0.55, 8 * k, wide * 0.45, 48 * k, color, ui.Alignment.End)
    -- Below, the places one by one: those passed with their times, those to come with the best run's, in grey.
    local first = math.max(math.min(run.last - ROWS + 2, n - ROWS + 1), 1)
    for row = 0, rows - 1 do
      local i, y, high = first + row, (62 + 28 * row) * k, 28 * k
      local time = run.times[i] or run.best and run.best[i]
      local here_now = run.times[i] and WHITE or DIM
      local place = i == n and 'Finish' or string.format('%.1f km', math.abs(run.marks[i] - run.start) / 1000)
      text(place, 17 * k, x, y, wide * 0.32, high, here_now)
      if time then text(clock_words(time), 17 * k, x + wide * 0.32, y, wide * 0.36, high, here_now, ui.Alignment.End) end
      local by, tint = difference(i)
      if by then text(by, 17 * k, x + wide * 0.68, y, wide * 0.32, high, tint, ui.Alignment.End) end
    end
  end
  if ui.popDWriteFont then ui.popDWriteFont() end
end

function script.update(dt)
  if run then time_run(dt) end
end

function script.windowSplitsSettings(dt)
  if run and ui.button('Forget my best run on this road in this car') then
    ac.storage[run.key .. ac.getCarID(0)] = ''
    run.best = nil
  end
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
