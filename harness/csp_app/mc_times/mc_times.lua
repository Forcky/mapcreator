-- mapcreator times: development-only Custom Shaders Patch app. Logs what the game's own clock says of every car: the lap
-- time as it runs, laps, sectors and splits, and whether the lap counts.
--
-- It does nothing unless Documents/Assetto Corsa/mapcreator_probe/times.on exists when the session starts (it stays there:
-- delete it yourself). It writes times_<session>_<part>.jsonl in the same folder, a part every 5 s: a line for each car every
-- 0.5 s, and one at once when a car's laps, sector or splits change or its clock goes back.

local dir = ac.getFolder(ac.FolderID.ACDocuments) .. '/mapcreator_probe'
local active = io.load(dir .. '/times.on') ~= nil
local out = dir .. '/times_' .. os.time()
local t, wait, save_at, last, lines, parts = 0, 0, 5, {}, 0, 0

local PLAIN = { 'lapTimeMs', 'previousLapTimeMs', 'bestLapTimeMs', 'lapCount', 'currentSector', 'splinePosition', 'isLapValid',
  'isLastLapValid', 'lapCutsCount', 'lastLapCutsCount', 'isAIControlled', 'isInPit', 'isInPitlane', 'speedKmh', 'racePosition',
  'estimatedLapTimeMs', 'performanceMeter', 'sessionLapCount', 'isRaceFinished', 'isActive' }
local LISTS = { 'currentSplits', 'lastSplits', 'bestSplits', 'bestLapSplits', 'splits' }
local OF_SIM = { 'time', 'gameTime', 'currentSessionTime', 'sessionTimeLeft', 'isSessionStarted', 'isSessionFinished', 'isPaused',
  'isInMainMenu', 'raceSessionType', 'trackLengthM', 'timeToSessionStart' }

local function try(f)
  local ok, v = pcall(f)
  if ok and type(v) ~= 'cdata' then return v end
  return nil
end

-- A list of the game's, from 0 or from 1, as far as it goes (at most 12).
local function list(owner, key)
  local ok, l = pcall(function() return owner[key] end)
  if not ok or l == nil then return nil end
  local values = {}
  for i = 0, 11 do
    local v = try(function() return l[i] end)
    if v ~= nil then values[tostring(i)] = tonumber(v) end
  end
  values.count = try(function() return #l end)
  return values
end

local pending = {}
local function sim_row()
  local sim, row = ac.getSim(), {}
  for _, k in ipairs(OF_SIM) do row[k] = try(function() return sim[k] end) end
  row.lapSplits = list(sim, 'lapSplits')
  return row
end

function script.update(dt)
  if not active then return end
  t, wait = t + dt, wait - dt
  local every = wait <= 0
  if every then
    wait = 0.5
    pending[#pending + 1] = { t = t, sim = sim_row() }
  end
  for i = 0, ac.getSim().carsCount - 1 do
    local c = ac.getCar(i)
    if c then
      local laps, clock = try(function() return c.lapCount end), try(function() return c.lapTimeMs end)
      local now = { laps = laps, clock = clock, sector = try(function() return c.currentSector end),
        splits = JSON.stringify({ list(c, 'currentSplits'), list(c, 'lastSplits') }) }
      local was = last[i] or {}
      local why = (was.laps ~= now.laps and 'laps') or (was.sector ~= now.sector and 'sector') or (was.splits ~= now.splits and 'splits')
        or (was.clock and clock and clock < was.clock and 'clock back') or nil
      last[i] = now
      if every or why then
        local row = { t = t, car = i, why = why or nil, before = why and was.clock or nil, x = c.position.x, y = c.position.y, z = c.position.z }
        for _, k in ipairs(PLAIN) do row[k] = try(function() return c[k] end) end
        for _, k in ipairs(LISTS) do row[k] = list(c, k) end
        pending[#pending + 1] = row
      end
    end
  end
  if t >= save_at and #pending > 0 then
    local text = {}
    for i, row in ipairs(pending) do text[i] = JSON.stringify(row) end
    io.save(string.format('%s_%04d.jsonl', out, parts), table.concat(text, '\n') .. '\n')
    lines, parts, pending, save_at = lines + #text, parts + 1, {}, t + 5
  end
end

function script.windowMain(dt)
  local c = ac.getCar(0)
  ui.text(active and ('mapcreator times: ' .. lines .. ' lines') or 'mapcreator times: off')
  if c then ui.text(string.format('%d ms, lap %d', c.lapTimeMs or -1, c.lapCount or -1)) end
end
