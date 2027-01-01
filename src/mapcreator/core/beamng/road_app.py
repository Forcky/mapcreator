"""A small app on the screen of BeamNG.drive with the name, the number and the speed limit of the road the car is on, side roads
too. The game shows a street's name on its map alone, and a limit nowhere in free roam.

A player adds it from the game's own list of UI apps, once. It's the same in every level and goes with each, at one place in the
game's files, so any of them may bring it and it works in all. So a change here has to go on reading older levels' `FILE`.

Format: documentation.beamng.com, "Creating an app", read December 2026. How it asks the game for something (`bngApi.engineLua`)
and the rest of `app.json` come from reading the game's own apps (version 0.41).
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import shapely
from PIL import Image, ImageDraw

from mapcreator.core import lettering
from mapcreator.core.beamng import formats

FILE = "road_names.json"  # in the level
FOLDER = "ui/modules/apps/mapCreatorRoads"
FILES = tuple(f"{FOLDER}/{n}" for n in ("app.js", "app.json", "app.png"))
KM_A_MILE = 1.609344
STRAY_M, LONGEST_M = 0.5, 40.0  # how far the line given may stray from the road's middle, and how far apart its points may be: heights change between them


@dataclass
class Road:
    name: str
    number: str
    line: np.ndarray  # its middle: x, y and z a row
    wide_m: float
    ahead: float  # the limits along the line and against it (km/h), 0 where none is known
    back: float


def names(roads: Sequence[Road], mph: bool = False) -> str:
    """The level's `FILE`."""
    def limit(kmh: float) -> int:
        return round(kmh / KM_A_MILE / 5) * 5 if mph else round(kmh)

    def line(r: Road) -> list[list[float]]:
        plan = shapely.LineString(r.line[:, :2])
        kept = shapely.get_coordinates(shapely.segmentize(plan.simplify(STRAY_M), LONGEST_M))
        s = shapely.line_locate_point(plan, shapely.points(kept))
        along = np.concatenate([[0], np.hypot(*np.diff(r.line[:, :2], axis=0).T).cumsum()])
        return np.column_stack([kept, np.interp(s, along, r.line[:, 2])]).round(1).tolist()

    return formats.as_json({"version": 1, "unit": "mph" if mph else "km/h", "roads": [
        {"name": r.name, "number": r.number, "wide": round(r.wide_m, 1), "ahead": limit(r.ahead), "back": limit(r.back), "nodes": line(r)}
        for r in roads]}, separators=(",", ":"))


def app() -> dict[str, bytes]:
    """The app's own files, by their whole path in the zip."""
    about = {"name": "MapCreator Roads", "author": "mapcreator", "version": "1.0", "description": "The road's name, its number and its speed limit, on maps made with mapcreator.",
             "directive": "mapCreatorRoads", "domElement": "<map-creator-roads></map-creator-roads>",
             "types": ["ui.apps.categories.info"], "category": "Dashboard", "isAuxiliary": False, "preserveAspectRatio": True,
             "interactive": "no",  # or it takes the mouse's clicks
             "css": {"width": "340px", "height": "80px", "top": "20px", "left": "20px"}}
    return dict(zip(FILES, (SCRIPT.encode(), formats.as_json(about, indent=1).encode(), _icon())))


def _icon() -> bytes:
    im = Image.new("RGBA", (500, 240), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((10, 50, 490, 190), 20, fill=(13, 15, 20, 215))
    draw.ellipse((25, 60, 145, 180), fill="white", outline=(204, 15, 23), width=16)
    draw.text((85, 120), "60", (0, 0, 0), lettering.font(58), anchor="mm")
    draw.text((165, 120), "Main Road", (255, 255, 255), lettering.font(58), anchor="lm")
    out = io.BytesIO()
    im.resize((250, 120), Image.Resampling.LANCZOS).save(out, "PNG")
    return out.getvalue()


SCRIPT = """\
// MapCreator Roads: the name, the number and the speed limit of the road the car is on, on a map made with mapcreator.
// It reads the level's road_names.json and where the car is, and changes nothing.
// Part of mapcreator (https://github.com/Forcky/mapcreator), Apache License 2.0.
angular.module('beamng.apps').directive('mapCreatorRoads', ['$interval', function ($interval) {
  'use strict'
  var EVERY_MS = 250
  var OFF_M = 6 // a car this far past a road's edge is on it still
  var TURN_M = 5 // a road across the car's way counts as this much further off
  var KEEP_M = 2 // the road it was on stays, but for one nearer by this
  var OVER = 3 // how far over the limit is too fast

  var LEVEL = '(getCurrentLevelIdentifier and getCurrentLevelIdentifier() or "")'
  var READ = '(function() local f = "/levels/" .. ' + LEVEL + ' .. "/road_names.json" ' +
    'return FS:fileExists(f) and jsonReadFile(f) or {} end)()'
  var WHERE = '(function() local v = getPlayerVehicle(0) if not v then return {} end ' +
    'local p, d, s = v:getPosition(), v:getDirectionVector(), v:getVelocity() ' +
    'return {level = ' + LEVEL + ', x = p.x, y = p.y, z = p.z, dx = d.x, dy = d.y, speed = s:length()} end)()'

  function boxes(roads) {
    roads.forEach(function (r) {
      r.box = [Infinity, Infinity, -Infinity, -Infinity]
      r.nodes.forEach(function (n) {
        r.box = [Math.min(r.box[0], n[0]), Math.min(r.box[1], n[1]), Math.max(r.box[2], n[0]), Math.max(r.box[3], n[1])]
      })
    })
    return roads
  }

  // The road the car is on, and whether it's driven along its line. `was`: the one it was on.
  function find(roads, car, was) {
    var best = null, least = Infinity
    roads.forEach(function (r) {
      var near = r.wide / 2 + OFF_M
      if (car.x < r.box[0] - near || car.y < r.box[1] - near || car.x > r.box[2] + near || car.y > r.box[3] + near) return
      for (var i = 1; i < r.nodes.length; i++) {
        var a = r.nodes[i - 1], b = r.nodes[i], x = b[0] - a[0], y = b[1] - a[1], long = Math.hypot(x, y)
        if (!long) continue
        var t = Math.max(0, Math.min(1, ((car.x - a[0]) * x + (car.y - a[1]) * y) / (long * long)))
        var up = car.z - a[2] - t * (b[2] - a[2])
        var off = Math.hypot(car.x - a[0] - t * x, car.y - a[1] - t * y)
        if (off > near || Math.abs(up) > 4) continue // over it or under it on a bridge
        var along = (car.dx * x + car.dy * y) / long / (Math.hypot(car.dx, car.dy) || 1)
        var cost = off + TURN_M * Math.sqrt(Math.max(0, 1 - along * along)) - (r === was ? KEEP_M : 0)
        if (cost < least) {
          least = cost
          best = { road: r, ahead: along >= 0 }
        }
      }
    })
    return best
  }

  return {
    template: '<div style="width:100%;height:100%;box-sizing:border-box;display:flex;align-items:center;gap:12px;padding:6px 14px 6px 8px;' +
      'border-radius:10px;border:2px solid transparent;background:rgba(13,15,20,.8);color:#fff;font-family:Overpass,Roboto,sans-serif;overflow:hidden">' +
      '<div class="limit" style="flex:none;width:62px;height:62px;box-sizing:border-box;border-radius:50%;border:8px solid #cc0f17;background:#fff;' +
      'color:#000;font-weight:700;font-size:26px;line-height:46px;text-align:center"></div>' +
      '<div style="min-width:0;flex:1"><div class="name" style="font-size:22px;font-weight:600;line-height:1.15;max-height:2.3em;overflow:hidden"></div></div>' +
      '<div class="number" style="flex:none;background:#00543a;border-radius:4px;padding:2px 8px;font-weight:700;font-size:18px"></div></div>',
    replace: true,
    restrict: 'EA',
    link: function (scope, element) {
      var panel = element[0], level = null, map = null, was = null

      function put(name, text) {
        var at = panel.querySelector('.' + name)
        at.textContent = text
        at.style.display = text === '' ? 'none' : ''
      }

      function show(car) {
        var on = map && find(map.roads, car, was)
        var limit = on ? on.road[on.ahead ? 'ahead' : 'back'] : 0
        was = on ? on.road : null
        put('limit', limit ? String(limit) : '')
        put('name', on ? on.road.name : map ? '' : 'No road names on this map')
        put('number', on ? on.road.number : '')
        var speed = car.speed * (map && map.unit === 'mph' ? 2.23694 : 3.6)
        panel.style.borderColor = limit && speed > limit + OVER ? '#ffb71a' : 'transparent'
      }

      function look() {
        bngApi.engineLua(WHERE, function (car) {
          if (!car || car.x === undefined) return
          if (car.level === level) return show(car)
          level = car.level
          map = was = null
          bngApi.engineLua(READ, function (file) {
            map = file && file.version === 1 ? { unit: file.unit, roads: boxes(file.roads) } : null
          })
        })
      }

      put('limit', '')
      put('name', '')
      put('number', '')
      var timer = $interval(look, EVERY_MS, 0, false)
      scope.$on('$destroy', function () { $interval.cancel(timer) })
    }
  }
}])
"""
