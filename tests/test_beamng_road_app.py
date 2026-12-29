"""The app that shows a road's name and speed limit in BeamNG.drive: the level's file, and what it makes of it."""

import io
import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from mapcreator.core.beamng import road_app

STRAIGHT = np.column_stack([np.arange(0, 500.0), np.zeros(500), np.zeros(500)])
OVER = np.column_stack([np.full(200, 250.0), np.arange(-100, 100.0), np.full(200, 6.0)])  # on a bridge
ROADS = [road_app.Road("Main Road", "A6", STRAIGHT, 8, 60, 80), road_app.Road("High Street", "", OVER, 6, 0, 0),
         road_app.Road("Side Street", "", np.array([[100.0, 0, 0], [100, 200, 10]]), 5.8, 50, 50)]


def test_a_road_s_line_is_simple_in_plan_and_keeps_its_height():
    hill = STRAIGHT + np.column_stack([np.zeros((500, 2)), 20 * np.sin(np.arange(500) / 80)])
    out = json.loads(road_app.names([road_app.Road("Hill", "", hill, 6, 48.3, 96.6)], mph=True))
    road, = out["roads"]
    nodes = np.array(road["nodes"])
    assert out["unit"] == "mph" and (road["ahead"], road["back"]) == (30, 60)
    assert len(nodes) < 20 and np.abs(nodes[:, 2] - np.interp(nodes[:, 0], hill[:, 0], hill[:, 2])).max() < 0.2


def test_the_app_is_all_there():
    files = road_app.app()
    assert tuple(files) == road_app.FILES
    about = json.loads(files[road_app.FILES[1]])
    assert f"directive('{about['directive']}'" in road_app.SCRIPT and about["domElement"] == "<map-creator-roads></map-creator-roads>"
    assert Image.open(io.BytesIO(files[road_app.FILES[2]])).size == (250, 120)


def test_the_app_names_the_road_the_car_is_on():
    if shutil.which("node") is None:
        pytest.skip("node isn't installed")
    script = """
let make, tick, car
global.angular = { module: () => ({ directive: (name, d) => { make = d[d.length - 1] } }) }
global.bngApi = { engineLua: (lua, back) => back(lua.includes('jsonReadFile') ? (car.level === 'other' ? {} : JSON.parse(process.argv[2])) : car) }
eval(process.argv[1])
const at = { limit: { style: {} }, name: { style: {} }, number: { style: {} } }, panel = { style: {}, querySelector: (q) => at[q.slice(1)] }
make((look) => { tick = look }).link({ $on() {} }, [panel])
const out = JSON.parse(process.argv[3]).map((c) => {
  car = Object.assign({ level: 'one' }, c); tick(); tick()
  return [at.limit.textContent, at.name.textContent, at.number.textContent, panel.style.borderColor !== 'transparent']
})
console.log(JSON.stringify(out))"""
    cars = [{"x": 50, "y": 2, "z": 0.3, "dx": 1, "dy": 0, "speed": 16},
            {"x": 50, "y": 2, "z": 0.3, "dx": -1, "dy": 0, "speed": 23.5},  # the other way, over that way's limit
            {"x": 100, "y": 3, "z": 0.3, "dx": 0, "dy": 1, "speed": 5},  # turning off
            {"x": 250, "y": 1, "z": 6.3, "dx": 0, "dy": 1, "speed": 5},  # over the main road, on the bridge
            {"x": 250, "y": 1, "z": 0.3, "dx": 0, "dy": 1, "speed": 5},  # and under it
            {"x": 50, "y": 40, "z": 0.3, "dx": 1, "dy": 0, "speed": 5},  # in a paddock
            {"x": 50, "y": 2, "z": 0.3, "dx": 1, "dy": 0, "speed": 5, "level": "other"}]
    done = subprocess.run(["node", "-e", script, road_app.SCRIPT, road_app.names(ROADS), json.dumps(cars)], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [["60", "Main Road", "A6", False], ["80", "Main Road", "A6", True], ["50", "Side Street", "", False],
                                       ["", "High Street", "", False], ["60", "Main Road", "A6", False], ["", "", "", False],
                                       ["", "No road names on this map", "", False]]
