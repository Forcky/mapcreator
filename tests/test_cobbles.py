"""Streets of setts, blocks and bricks (`core.cobbles`): which are, what's drawn on them, and their pictures."""

import numpy as np
import pytest
from test_stubs import FRAME, built, flat, junction, road

from mapcreator.core import cobbles, mesh, rain, section, textures


@pytest.mark.parametrize("surface,kind", [
    ("sett", "setts"), ("cobblestone", "setts"), ("unhewn_cobblestone", "setts"), ("cobblestone:flattened", "setts"),
    ("paving_stones", "blocks"), ("paving_stones:30", "blocks"), ("Bricks", "bricks"), ("asphalt", ""), ("gravel", ""), (None, "")])
def test_what_a_street_is_paved_with(surface, kind):
    tags = {"highway": "residential", **({"surface": surface} if surface else {})}
    assert cobbles.kind(tags) == kind
    if kind:
        assert section.surface_class(tags) == section.SEALED


def test_a_paved_stretch_has_no_lines_and_a_short_one_is_as_its_neighbour():
    way = {"highway": "secondary", "surface": "asphalt", "lanes": "2"}
    got = section.run_sections([way, way | {"surface": "sett"}, way, way | {"surface": "paving_stones"}, way],
                               [300.0, 40.0, 300.0, 5.0, 300.0])
    assert [r.paving for r in got] == ["", "setts", "", "", ""]
    assert [r.bare for r in got] == [False, True, False, False, False]
    assert {r.surface for r in got} == {section.SEALED} and {r.width_m for r in got} == {got[0].width_m}
    lane = {"highway": "track", "surface": "gravel"}
    assert [r.paving for r in section.run_sections([lane, way | {"surface": "sett"}, lane], [400.0, 20.0, 400.0])] == [""] * 3


def _drawn(paving):
    c, sec = road(400)
    rb = mesh.build_ribbon(c["xy"], c["z"], c["heading"], c["curvature"], sec["half_left"], sec["half_right"],
                           sec["slope_left"], sec["slope_right"], flat())
    return [m for m in mesh.ribbon_meshes(rb, c["s"], FRAME, style=sec["style"], skirt=False, paving=paving)
            if m.name.startswith("1ROAD")]


def test_the_road_s_setts_and_blocks_are_drawn_where_they_are_and_metre_for_metre():
    paving = np.zeros(400, np.int8)
    paving[100:150], paving[150:201] = 1, 2
    drawn = _drawn(paving)
    at = {k: [m for m in drawn if m.material == k] for k in ("road", "road_setts", "road_blocks")}
    assert sum(map(len, at.values())) == len(drawn) == len({m.name for m in drawn})
    x = {k: np.concatenate([m.positions[:, 0] for m in ms]) for k, ms in at.items()}
    assert (x["road_setts"].min(), x["road_setts"].max()) == (100, 149)
    assert (x["road_blocks"].min(), x["road_blocks"].max()) == (150, 200)
    for m in at["road_setts"] + at["road_blocks"]:
        assert np.allclose(m.uvs, m.positions[:, [0, 2]] / cobbles.TILE_M)
    # The same road, without a gap: the vertices are those of a road with none.
    plain = _drawn(None)
    assert {tuple(p) for m in drawn for p in m.positions.round(3)} == {tuple(p) for m in plain for p in m.positions.round(3)}


def test_a_side_road_keeps_its_own_setts():
    for surface, material in (("sett", "road_setts"), ("asphalt", "road")):
        *_, plan, _, b = built([junction(300.0, 90.0, tags={"surface": surface})])
        assert plan[0].get("paving", "") == ("setts" if surface == "sett" else "")
        (m,) = [m for m in b.meshes if m.name.startswith("1ROAD_J")]
        assert m.material == material
        if material == "road_setts":
            assert np.allclose(m.uvs, m.positions[:, [0, 2]] / cobbles.TILE_M)


def test_every_paving_has_a_picture_that_repeats_and_is_wet_in_the_rain():
    assert set(textures.PAVING) == set(cobbles.MATERIALS) == set(cobbles.KINDS) - {""}
    for kind, name in cobbles.MATERIALS.items():
        assert mesh.ROAD_TEXTURE[name] == name and rain.KINDS[name] == rain.KINDS["road"]
        a = np.asarray(textures.LIBRARY[name](), float).mean(axis=2)
        inside = np.abs(np.diff(a, axis=0)).mean(), np.abs(np.diff(a, axis=1)).mean()
        across = np.abs(a[0] - a[-1]).mean(), np.abs(a[:, 0] - a[:, -1]).mean()
        assert across[0] < 4 * inside[0] + 2 and across[1] < 4 * inside[1] + 2
        assert 60 < a.mean() < 150 and a.std() > 8
