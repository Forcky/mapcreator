"""Timber bridges (`core.timber_bridges`): which bridges are one by the register, and how they're built."""

import numpy as np
import pytest

from mapcreator.core import bridges, textures, timber_bridges
from mapcreator.pipeline import mesh_stage
from mapcreator.providers.qld import state_bridges
from mapcreator.regions import region_for
from test_bridges import FRAME, built, graded, gully, road, triangles

STYLE = {"name": "Station Creek", "source": "a register"}
RECORD = {"xy": (200.0, 5.0), "timber": True, "length_m": 68.0, **STYLE}


def test_the_nearest_record_decides():
    c, _ = road(gully())
    rows = bridges.rows(c)

    def found(*records):
        return timber_bridges.styles(c, rows, records)

    assert found(RECORD) == {165: STYLE}
    assert found({**RECORD, "length_m": None})
    assert not found()
    assert not found({**RECORD, "timber": False})
    assert not found({**RECORD, "xy": (200.0, 31.0)})
    assert not found({**RECORD, "length_m": 20.0})  # 70 m as mapped: another bridge
    assert not found(RECORD, {**RECORD, "xy": (200.0, 1.0), "timber": False})  # its replacement


def test_piers_stand_a_girder_log_apart():
    c, _ = road(gully())
    (beam,), (wood,) = bridges.plan(c), bridges.plan(c, timber={165: STYLE})
    assert wood["open_rows"] == beam["open_rows"] and wood["timber"] == STYLE and "timber" not in beam
    ends = [wood["open_rows"][0], *wood["piers_m"], wood["open_rows"][1]]
    assert max(np.diff(ends)) < 1.3 * timber_bridges.SPAN_M and len(wood["piers_m"]) > len(beam["piers_m"])
    (clear,) = bridges.plan(c, timber={165: STYLE}, keep_out=[(195.0, 205.0)])
    assert not any(195 <= p <= 205 for p in clear["piers_m"])
    (stone,) = bridges.plan(c, timber={165: STYLE}, masonry={165: {
        "stone": "brick", "spans_m": None, "semicircular": False, "by": "osm", "source": "OSM"}})
    assert "timber" not in stone


CASES = [dict(), dict(radius=150.0, dem=lambda x, y: np.full(np.shape(x), 12.0)),
         dict(grade=0.05, dem=graded(gully(), 0.05)), dict(angle=0.7)]


@pytest.mark.parametrize("kw", CASES, ids=["straight", "curved", "graded", "turned"])
def test_a_timber_bridge_is_sound_and_a_car_meets_what_it_would_on_any_other(kw):
    c, sec, (b,), dk, rb, meshes, deck, stats = built(timber={165: STYLE}, **kw)
    assert b["look"] == "open" and stats["piers"] == len(b["piers_m"]) > 0
    assert not bridges.faults(dk.records(rb), meshes + deck, FRAME)
    assert {m.material for m in deck if m.renderable} == set(timber_bridges.MATERIAL_TABLE)
    for m in deck:
        m.validate()
        p = m.positions.astype(float)[m.triangles]
        cross = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        if m.renderable:  # every face turned the way it's lit
            assert ((cross * m.normals[m.triangles].mean(axis=1)).sum(axis=1) > -1e-6).all(), m.name
    # The kerb strip's shape and the colliders are the generic bridge's.
    solid = {m.name: m.positions for m in built(**kw)[6] if m.name.startswith("1")}
    mine = {m.name: m.positions for m in deck if m.name.startswith("1")}
    assert solid.keys() == mine.keys() and all(np.array_equal(solid[k], mine[k]) for k in solid)


def test_nothing_stands_above_the_road_and_the_piles_reach_the_ground():
    dem = gully(depth=10.0, width=80.0)
    c, sec, (b,), *_, deck, _ = built(dem=dem, timber={165: STYLE})
    logs, planks = (triangles([m for m in deck if m.material == part], "BRIDGE_0")
                    for part in (timber_bridges.LOG, timber_bridges.SHADE))
    a, z = b["open_rows"]
    assert logs[..., 1].max() < planks[..., 1].max() + 0.02  # AC's y is up: every log is under the planks
    for m in b["piers_m"]:
        near = logs[(logs[..., 0].min(axis=1) > m - 1.2) & (logs[..., 0].max(axis=1) < m + 1.2)]
        assert near[..., 1].min() < dem(m, 0.0)
    # Between two piers the girders are all there is: the span is open below the generic deck's depth.
    m = (b["piers_m"][0] + b["piers_m"][1]) / 2
    over = logs[(logs[..., 0].min(axis=1) < m) & (logs[..., 0].max(axis=1) > m)]
    assert over[..., 1].min() > 20.0 - bridges.DECK_DEPTH_M


def test_a_shallow_one_has_its_kerb_and_rails_on_the_ground():
    *_, plan, dk, rb, meshes, deck, stats = built(dem=gully(depth=1.0), timber={165: STYLE})
    assert plan[0]["look"] == "parapets" and stats["piers"] == 0
    assert {m.material for m in deck if m.renderable} == {timber_bridges.DECK, timber_bridges.WHITE}


def test_the_rails_are_as_high_as_the_collider_and_outside_it():
    base = np.column_stack([np.arange(10.0), np.zeros(10)])
    for sign in (1.0, -1.0):
        pos = np.concatenate([p.pos for p in timber_bridges.parapet(base, np.zeros(10), sign)[timber_bridges.WHITE]])
        assert pos[:, 2].max() == pytest.approx(bridges.COLLIDER[1], abs=0.05)
        assert (pos[:, 1] * sign).min() > -1e-6


def test_every_material_has_a_texture_that_wraps():
    for name in {texture for texture, _ in timber_bridges.MATERIAL_TABLE.values()}:
        image = np.asarray(textures.LIBRARY[name]()).astype(float)
        for axis in (0, 1):
            edge = np.abs(np.take(image, 0, axis) - np.take(image, -1, axis)).mean()
            # No sharper than the sharpest step inside it: a plank's edge.
            assert edge < 1.2 * np.abs(np.diff(image, axis=axis)).mean(axis=(1 - axis, 2)).max() + 1.0, (name, axis)
        assert np.array_equal(image, np.asarray(textures.LIBRARY[name]()))


# -- Queensland's register ---------------------------------------------------------------------------------------------

def feature(x=1.0, y=2.0, **a):
    return {"attributes": {"objectid": 1, "name": "Eel  Creek ", "cons_mtrl": "Timber", "tdist_strt": 4.3,
                           "tdist_end": 4.364, **a}, "geometry": {"x": x, "y": y}}


def test_the_register_is_read():
    (b,) = state_bridges.from_features([feature()])
    assert b == {"xy": (1.0, 2.0), "timber": True, "length_m": 64.0, "name": "Eel Creek",
                 "source": state_bridges.SOURCE}
    steel, odd = state_bridges.from_features([feature(cons_mtrl="Steel"),
                                              feature(cons_mtrl=None, name=None, tdist_end=None)])
    assert not steel["timber"] and not odd["timber"] and odd["length_m"] is None and odd["name"] is None
    assert state_bridges.from_features([feature(x="NaN", y="NaN"), {"attributes": {}}]) == []


def test_only_queensland_is_asked_and_a_failed_service_leaves_the_generic_bridge(monkeypatch, caplog):
    asked = []
    monkeypatch.setattr(state_bridges.par, "arcgis_features",
                        lambda url, bbox, *a, **k: asked.append(bbox) or [feature(*np.mean([bbox[:2], bbox[2:]], 0))])
    c, _ = road(gully())
    for lon, lat, count in ((152.43, -26.19, 1), (147.0, -37.0, 0)):
        region = region_for(lon, lat)
        here = {**c, "xy": c["xy"] + np.array(region.to_xy().transform(lon, lat))}
        asked.clear()
        assert len(mesh_stage.timber(here, region, None)) == count == len(asked)
    region = region_for(152.43, -26.19)
    here = {**c, "xy": c["xy"] + np.array(region.to_xy().transform(152.43, -26.19))}
    assert not mesh_stage.timber({**here, "bridge": np.zeros(len(c["s"]), bool)}, region, None)

    def down(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(state_bridges.par, "arcgis_features", down)
    assert mesh_stage.timber(here, region, None) == {} and "generic look" in caplog.text
    assert region_for(147.3, -42.8).bridge_register is None


def test_a_timber_bridge_is_in_the_track_s_combined_data_and_a_route_with_none_writes_no_list(tmp_path):
    import json

    from mapcreator.core import bridges, combined
    from mapcreator.providers.qld import state_bridges
    from mapcreator.regions import australia

    n = 101
    c = {"s": np.arange(n, dtype=float), "xy": np.column_stack([500000.0 + np.arange(n), np.full(n, 7000000.0)]),
         "bridge": np.zeros(n, bool)}
    c["bridge"][20:41] = c["bridge"][60:81] = True
    region = australia(56)
    first = bridges.rows(c)[0][0]
    said = {first: {"name": "Old Creek", "source": state_bridges.SOURCE}}
    assert combined.write(tmp_path, "bridges", mesh_stage._combined_bridges(c, said, region), region.to_lonlat())
    old, other = json.loads((tmp_path / "combined_bridges.geojson").read_text(encoding="utf-8"))["features"]
    assert (old["properties"]["material"], old["properties"]["name"]) == ("timber", "Old Creek")
    assert len(old["properties"]["sources"]) == 2 and len(other["properties"]["sources"]) == 1
    assert not combined.write(tmp_path, "bridges", mesh_stage._combined_bridges(c, {}, region), region.to_lonlat())


# -- Western Australia's register --------------------------------------------------------------------------------------

def test_western_australia_s_timber_bridges_are_drawn_as_timber_and_the_new_one_beside_is_not():
    from mapcreator.providers.wa import bridges as wa

    everything = wa._all()
    assert sum(timber for *_, timber, _ in everything) > 700 and not all(timber for *_, timber, _ in everything)
    assert all(112 < lon < 129.01 and -36 < lat < -13 for lon, lat, *_ in everything)
    lon, lat, length, _, name = next(b for b in everything if b[3] and 60 <= b[2] <= 75)
    region = region_for(lon, lat)
    x, y = region.to_xy().transform(lon, lat)
    c, _ = road(gully())
    middle = c["xy"][np.flatnonzero(c["bridge"])].mean(axis=0)
    found = mesh_stage.timber({**c, "xy": c["xy"] - middle + (x, y)}, region, None)
    assert [b["name"] for b in found.values()] == [name]
    assert region.bridge_register_attribution == wa.ATTRIBUTION
    assert not mesh_stage.timber({**c, "xy": c["xy"] - middle + (x + 5000.0, y + 5000.0)}, region, None)
