"""Several joined roads as one level for BeamNG.drive: what each keeps, and under which names."""

from types import SimpleNamespace

import numpy as np
import pytest
import shapely

from mapcreator.core.scene import LocalFrame, Material, Mesh, Scene
from mapcreator.pipeline import beamng_network


def test_each_road_s_pictures_and_materials_are_its_own_where_they_differ(tmp_path):
    def scene(sign: bytes, folder: str) -> Scene:
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "sign.png").write_bytes(sign)
        (tmp_path / folder / "wood.png").write_bytes(b"wood")
        meshes = [Mesh("A", m, np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 2)), np.array([[0, 1, 2]])) for m in ("sign_retro", "fence", "terrain")]
        return Scene(LocalFrame(0, 0, 0), meshes, {"sign_retro": Material("sign_retro", "sign"), "fence": Material("fence", "wood"),
                                                   "terrain": Material("terrain", "ground_" + folder)},
                     textures={k: str(tmp_path / folder / f"{k}.png") for k in ("sign", "wood")})

    first, same, other = scene(b"60", "a"), scene(b"60", "b"), scene(b"80", "c")
    pictures, materials = {}, {}
    for s, key in ((first, ""), (same, "_r2"), (other, "_r3")):
        beamng_network._name_apart(s, key, pictures, materials)
    assert set(same.materials) == set(first.materials) == {"sign_retro", "fence", "terrain"}  # the ground is known by its name
    assert set(other.materials) == {"sign_r3_retro", "fence", "terrain"}  # and what shines back by the end of its name
    assert other.materials["sign_r3_retro"].texture == "sign_r3" and set(other.textures) == {"sign_r3", "wood"}
    assert [m.material for m in other.meshes] == ["sign_r3_retro", "fence", "terrain"]


def test_a_mesh_comes_back_as_it_went(tmp_path):
    m = Mesh("SIGN_4", "sign", np.random.rand(3, 3).astype(np.float32), np.eye(3, dtype=np.float32), np.random.rand(3, 2).astype(np.float32),
             np.array([[0, 1, 2]]), pivot=(1.0, 2.0, 3.0), rpm=4.0)
    back = beamng_network._mesh(beamng_network._piece(m, 0), "_r2")
    assert back.name == "SIGN_4_r2" and (back.pivot, back.rpm) == (m.pivot, m.rpm)
    for k in ("positions", "normals", "uvs", "triangles"):
        assert getattr(back, k) == pytest.approx(getattr(m, k), abs=1e-7)
    lens = beamng_network._mesh(beamng_network._piece(Mesh("SIGNAL_LENS_3A_RED_0", *list(vars(m).values())[1:6]), 0), "_r2")
    assert lens.name == "SIGNAL_LENS_3A_RED_0"  # its name says, to the end, which one it is


def test_the_way_from_one_road_to_the_next_stays_in_the_middle_of_a_tight_corner():
    """The game's drivers go from point to point of it, and a corner cut by a metre is over the kerb."""
    turn = np.linspace(0, np.pi / 2, 14)
    xy = np.vstack([np.column_stack([np.zeros(9), np.arange(-9, 0)]), np.column_stack([8 - 8 * np.cos(turn), 8 * np.sin(turn)]), [[9 + k, 8] for k in range(16)]])
    z = 0.01 * np.arange(len(xy)) ** 2
    road = SimpleNamespace(scene=SimpleNamespace(frame=SimpleNamespace(e0=0, n0=0, h0=0)),
                           route=SimpleNamespace(xy=np.array([[-50.0, -12], [0, -12], [50, -12]]), z=np.zeros(3), nearest=lambda at: 1))
    lead = beamng_network._lead(road, {"rows": {"xy": xy.tolist(), "z": z.tolist()}, "width_m": 5.8})
    assert lead[0].tolist() == [0, -12, 0, 5.8] and lead[1, :2].tolist() == [0, -9] and lead[-1, :3] == pytest.approx([24, 8, z[-1]])
    assert shapely.distance(shapely.LineString(lead[:, :2]), shapely.points(xy)).max() <= beamng_network.LEAD_OFF_M
    along = [int(np.hypot(*(xy - p[:2]).T).argmin()) for p in lead[1:]]
    assert np.abs(lead[1:, 2] - z[along]).max() < 0.3  # and on the road
    assert len(lead) < 14
