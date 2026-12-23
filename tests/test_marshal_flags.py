"""The flags at the marshal posts and the script that waves them (`core.marshal_flags`)."""

import types

import lupa.luajit21 as lupa
import numpy as np
import pytest

from mapcreator.core import marshal_flags as mf
from mapcreator.core.race import marshal_posts as mp
from mapcreator.core.scene import LocalFrame
from mapcreator.pipeline.track_stage import _kn5_mesh

LAP = 1000.0


def post(k=0, road=(0.0, 1.0), turn=0.0):
    return mp._marshals((0.0, 0.0, 0.0), np.array([1.0, 0.0]), np.array(road), k, 3 + k, LocalFrame(0, 0, 0),
                        turn)[1]


@pytest.mark.parametrize("turn", [-mp.FACE_TURN_MAX, 0.0, mp.FACE_TURN_MAX])
@pytest.mark.parametrize("road", [(0.0, 1.0), (0.0, -1.0)])
def test_the_flags_wave_clear_of_the_hut_and_wait_hidden(road, turn):
    meshes = post(road=road, turn=turn)
    flags = [m for m in meshes if m.name.startswith(mf.FLAG)]
    assert len(flags) == len(mf.COLOURS) * len(mf.FRAMES)
    assert [m.name for m in meshes if m.visible] == [mf.IDLE + "0"]
    for m in flags:
        m.validate()
        _, n, z = LocalFrame(0, 0, 0).from_ac(m.positions)
        y = n * road[1]  # towards the road from the hut's middle
        cloth = m.uvs[:, 0] < 0.75
        assert (y[cloth] > mp.HUT_M / 2 + mp.EAVES_M).all()  # past the front wall and the eaves
        assert z[cloth].min() > 0.5 and y.max() < mp.HUT_M / 2 + 2.0
        through = y[~cloth] < mp.HUT_M / 2
        assert (z[~cloth][through] > mp.SILL_M).all() and (z[~cloth][through] < mp.HEAD_M).all()


def test_hidden_meshes_go_into_the_kn5_hidden():
    made = [_kn5_mesh(m, {mf.MATERIAL: 0, "spectators": 0}) for m in post()[:3]]
    assert [m.visible for m in made] == [True, False, False] and all(m.renderable for m in made)


class Game:
    """Just enough of CSP for the script: a straight lap along x, `LAP` long, with posts and cars on it."""

    def __init__(self, places, race=True):
        meshes = []
        for k, x in enumerate(places):
            made = post(k)
            for m in made:
                m.positions = m.positions - [m.positions[:, 0].mean(), 0, 0] + [x, 0, 0]
            meshes += made
        text = mf.script(meshes)
        assert text is not None and "\n" not in text.replace("\r\n", "") and text.isascii()
        self.visible = {m.name: m.visible for m in meshes}
        self.cars = {}
        self.sim = types.SimpleNamespace(carsCount=0, trackLengthM=LAP, raceSessionType=3 if race else 1,
                                         isSessionStarted=True)
        self.lua = lupa.LuaRuntime()
        g = self.lua.globals()
        g.vec3 = lambda x, y, z: (x, y, z)
        known = self.visible

        def find(name):
            assert name in known, name
            return self.lua.table_from({"setVisible": lambda ref, on: known.__setitem__(name, bool(on))})

        g.ac = self.lua.table_from({
            "findMeshes": find, "getSim": lambda: self.sim, "getCar": lambda i: self.cars.get(i),
            "worldCoordinateToTrackProgress": lambda p: p[0] / LAP,
            "SessionType": self.lua.table_from({"Race": 3})})
        g.script = self.lua.table_from({})
        self.lua.execute(text)

    def car(self, i, at, kmh, pit=False):
        self.cars[i] = types.SimpleNamespace(splinePosition=at / LAP % 1, speedKmh=kmh, isConnected=True,
                                             isInPitlane=pit, metres=at)
        self.sim.carsCount = len(self.cars)

    def run(self, seconds, dt=0.05):
        shown = set()
        for _ in range(int(round(seconds / dt))):
            for c in self.cars.values():
                c.metres += c.speedKmh / 3.6 * dt
                c.splinePosition = c.metres / LAP % 1
            self.lua.globals().script.update(dt)
            shown |= self.flags()
        return shown

    def flags(self):
        """(post, colour) of each flag out now, checking each post shows one and its marshal once."""
        out = [n[len(mf.FLAG):].split("_")[:2] for n, on in self.visible.items() if on and n.startswith(mf.FLAG)]
        posts = [int(k) for k, _ in out]
        assert len(posts) == len(set(posts))
        for n, on in self.visible.items():
            if n.startswith(mf.WAVER):
                k = int(n[len(mf.WAVER):])
                assert on == (k in posts) and self.visible[f"{mf.IDLE}{k}"] == (k not in posts)
        return {(int(k), colour) for k, colour in out}


def test_a_stopped_car_brings_out_yellow_before_it_and_green_after():
    g = Game([700.0, 100.0, 400.0])  # out of order: post 1 at 100 m, 2 at 400 m, 0 at 700 m
    g.car(0, 150.0, 100.0)
    assert g.run(3) == set()
    g.cars[0].speedKmh = 0.0
    assert g.run(2) == set()  # it may only be slow
    g.run(2)
    assert g.flags() == {(1, "YELLOW"), (2, "GREEN")}
    g.cars[0].speedKmh = 60.0
    g.run(6)
    assert g.flags() == set()


def test_the_lap_wraps_round():
    g = Game([100.0, 700.0])
    g.car(0, 940.0, 60.0)
    g.run(2)
    g.cars[0].speedKmh = 0.0
    g.run(4)
    assert g.flags() == {(1, "YELLOW"), (0, "GREEN")}


def test_a_car_on_the_grid_or_in_the_pits_brings_out_nothing():
    g = Game([100.0, 700.0])
    g.car(0, 990.0, 0.0)
    g.car(1, 300.0, 60.0, pit=True)
    g.run(2)
    g.cars[1].speedKmh = 0.0
    assert g.run(10) == set()


def test_blue_is_for_a_car_about_to_be_lapped_in_a_race_alone():
    for race in (True, False):
        g = Game([100.0, 600.0], race=race)
        g.car(0, 995.0, 160.0)  # laps the other in the race's third lap
        g.car(1, 985.0, 100.0)
        assert g.run(10) == set()  # racing for place, past the start line: no blue
        seen = g.run(120)
        assert {colour for _, colour in seen} == ({"BLUE"} if race else set())


def test_flags_show_every_frame_of_the_wave():
    g = Game([100.0, 700.0])
    g.car(0, 150.0, 60.0)
    g.run(1)
    g.cars[0].speedKmh = 0.0
    g.run(4)
    seen = set()
    for _ in range(40):
        g.run(0.05)
        seen |= {n for n, on in g.visible.items() if on and n.startswith(f"{mf.FLAG}0_YELLOW")}
    assert len(seen) == len(mf.FRAMES)


def test_no_posts_no_script():
    assert mf.script([]) is None
