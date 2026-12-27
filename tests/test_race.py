"""Race tracks: the shared pieces every item is built on (`core.race`)."""

import numpy as np
import pytest

from mapcreator.core import race
from mapcreator.core.scene import LocalFrame


def oval(straight=300.0, radius=50.0):
    """Curvature at every metre round an oval driven anticlockwise, starting half way down a straight."""
    bend = np.pi * radius
    lap = int(round(2 * (straight + bend)))
    s = np.arange(lap + 1, dtype=float)
    at = (s + straight / 2) % (straight + bend)
    return s, np.where(at >= straight, 1 / radius, 0.0)


def test_corners_are_numbered_from_the_start_line():
    s, k = oval()
    found = race.corners(s, k)
    assert [c.number for c in found] == [1, 2]
    assert [c.inside for c in found] == ["L", "L"]
    assert found[0].radius_m == pytest.approx(50.0) and found[0].turn_deg == pytest.approx(180.0, abs=2.0)
    assert 140 < found[0].from_m < 160
    # A start line past the first bend makes the other one corner 1.
    assert race.corners(s, k, start_m=400.0)[0].apex_m == found[1].apex_m


def test_a_corner_over_the_join_is_one_corner():
    s, k = oval()
    moved = np.roll(k[:-1], -200)
    found = race.corners(s, np.append(moved, moved[0]))
    assert len(found) == 2 and all(c.turn_deg == pytest.approx(180.0, abs=2.0) for c in found)
    assert max(c.to_m for c in found) > s[-1]


def test_a_gentle_or_short_bend_is_no_corner():
    s = np.arange(1001.0)
    k = np.zeros(1001)
    k[100:300] = 1 / 300.0  # 38 degrees, never tight
    k[500:510] = 1 / 50.0  # 11 degrees
    assert race.corners(s, k, closed=False) == []


def test_context_finds_places_beside_the_road():
    n = 101
    flat = np.zeros(n)
    ctx = race.Context(np.arange(float(n)), np.column_stack([np.arange(float(n)), flat]), flat, flat, flat, flat + 5,
                       flat + 5, flat, flat, LocalFrame(0, 0, 0), lambda e, n: 0 * e, 0.0, None)
    assert ctx.beside(40.0, 6.0) == pytest.approx((40.0, 6.0))
    assert ctx.station(40.0, -6.0) == pytest.approx((40.0, -6.0))


def test_every_item_module_is_in_the_order():
    import pkgutil

    assert {m.name for m in pkgutil.iter_modules(race.__path__)} <= set(race.ORDER)


def test_a_race_track_s_verge_meets_the_pasture_beside_it_without_a_line():
    from mapcreator.core import grass, mesh
    from mapcreator.core.scene import Mesh

    pasture = next(c for c in grass.CLASSES if c.key == grass.PASTURE)
    pos = np.array([[3.0, 1.0, 5.0], [11.0, 1.0, 5.0], [3.0, 1.0, 21.0]], np.float32)
    verge = Mesh("1GRASS_V000L", "grass", pos, np.tile(np.float32([0, 1, 0]), (3, 1)), pos[:, [0, 2]] / 6.0,
                 np.array([[0, 1, 2]]))
    mesh.race_road([verge])
    assert pasture.warp
    assert np.allclose(verge.uvs, mesh.warped_uv(pos[:, 0], pos[:, 2], pasture.tile_m))  # as the terrain's pasture
    verge.validate()
    assert mesh.race_verge(grass.TASMANIA.verge) == pasture.texture
    assert mesh.race_verge(grass.SAVANNA_LOOK.verge) == grass.SAVANNA_LOOK.verge
