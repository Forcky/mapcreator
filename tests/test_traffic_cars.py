"""The cars for the trial of two-way traffic (`core.traffic_cars`), in the form CSP's traffic reads."""

import io
import json

import numpy as np
import pytest
from PIL import Image

from mapcreator.core import kn5, parked_cars, traffic_cars


@pytest.fixture(scope="module")
def sheet():
    return parked_cars.drawn(2)


@pytest.fixture(scope="module", params=range(len(parked_cars.BODIES)), ids=[b.name for b in parked_cars.BODIES])
def car(request, sheet, tmp_path_factory):
    """One car of each body: its body, what CSP is told of it, and its three models."""
    out = tmp_path_factory.mktemp("cars")
    traffic_cars.files(sheet, "mapcreator_x", request.param, 5, out)
    told = json.loads((out / "mapcreator_x.json").read_text(encoding="ascii"))
    return parked_cars.BODIES[request.param], told, {k: kn5.read(out / told[k]) for k in ("main", "lod", "collider")}


def meshes(model):
    return [n for n in model["nodes"] if n["class"] == 2]


def faces(mesh):
    p, t = mesh["vertices"]["pos"].astype(float), mesh["indices"].reshape(-1, 3)
    return p[t], np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]), mesh["vertices"]["normal"][t].sum(axis=1)


def test_every_body_comes_in_every_colour_as_often_as_on_the_road():
    names = traffic_cars.names()
    assert len({n for n, _, _ in names}) == len(parked_cars.BODIES) * len(parked_cars.COLOURS)
    chance = np.array([traffic_cars.definition(*n)["chance"] for n in names])
    assert chance.sum() == pytest.approx(100, abs=0.1) and chance.min() > 0
    white = [traffic_cars.definition(*n)["chance"] for n in names if n[2] == 0]
    assert sum(white) == pytest.approx(37, abs=0.1)


def test_a_car_has_the_parts_csp_moves_where_it_looks_for_them(car):
    body, told, models = car
    nodes = {n["name"]: n for n in models["main"]["nodes"]}
    assert np.allclose(nodes["BODY"]["matrix"], np.eye(4))
    for name, side, axle in (("WHEEL_LF", 1, 0), ("WHEEL_RF", -1, 0), ("WHEEL_LR", 1, 1), ("WHEEL_RR", -1, 1)):
        x, y, z = nodes[name]["matrix"][3, :3]
        assert np.sign(x) == side and y == pytest.approx(body.wheel_r) and z == pytest.approx(body.axles[axle])
    for light in (*told["lights"]["headlights"], *told["lights"]["rearCombined"]):
        assert nodes[light]["parent"] == "BODY"  # they lean with it
        lit = models["main"]["materials"][nodes[light]["material"]]
        assert "ksEmissive" in lit["properties"]


def test_the_lights_stand_just_outside_the_right_end(car):
    body, told, models = car
    nodes = {n["name"]: n for n in models["main"]["nodes"]}
    front = nodes[told["lights"]["headlights"][0]]["vertices"]["pos"][:, 2]
    rear = nodes[told["lights"]["rearCombined"][0]]["vertices"]["pos"][:, 2]
    assert np.all((front > body.stations[0].z) & (front < body.stations[0].z + 0.03))
    assert np.all((rear < body.stations[-1].z) & (rear > body.stations[-1].z - 0.03))


def test_every_face_can_be_seen_from_outside(car):
    for model in car[2].values():
        for mesh in meshes(model):
            _, face, corners = faces(mesh)
            assert ((face * corners).sum(axis=1) > 0).all(), mesh["name"]


def test_a_car_is_the_size_csp_is_told(car):
    body, told, models = car
    p = np.concatenate([m["vertices"]["pos"] for m in meshes(models["main"])])
    size = told["dimensions"]
    assert p[:, 1].min() == pytest.approx(0, abs=0.01) and p[:, 1].max() == pytest.approx(body.roof, abs=0.01)
    assert size["front"] + size["rear"] == pytest.approx(np.ptp(p[:, 2]), abs=0.05)
    assert size["width"] == pytest.approx(np.ptp(p[:, 0]), abs=0.05)
    # The point CSP steers is half a metre behind the front, and the rear axle trails it.
    assert body.length / 2 - size["front"] - size["turningOffset"] == pytest.approx(body.axles[1], abs=0.01)


def test_the_solid_shape_is_one_closed_mesh_off_the_road(car):
    body, _, models = car
    (mesh,) = meshes(models["collider"])
    corners, _, _ = faces(mesh)
    volume = (corners[:, 0] * np.cross(corners[:, 1], corners[:, 2])).sum() / 6
    assert 0.5 * body.length * body.width * body.roof < volume < body.length * body.width * body.roof
    p = corners.reshape(-1, 3)
    assert p[:, 1].min() == pytest.approx(traffic_cars.CLEAR_M) and p[:, 1].max() == pytest.approx(body.roof)
    t = mesh["indices"].reshape(-1, 3)
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()


def test_a_car_wears_its_own_colour(car):
    model = car[2]["main"]
    (data,) = model["textures"].values()
    picture = np.asarray(Image.open(io.BytesIO(data)).convert("RGB")).astype(int)
    roof = next(m for m in meshes(model) if m["name"] == "BODY_MESH")
    top = roof["vertices"]["pos"][:, 1] > 0.98 * car[0].roof
    up = roof["vertices"]["normal"][:, 1] > 0.9
    u, v = roof["vertices"]["uv"][top & up].T
    paint = picture[(v * picture.shape[0]).astype(int), (u * picture.shape[1]).astype(int)]
    assert np.abs(paint - parked_cars.COLOURS[5][0]).max() < 10


def test_the_same_car_is_the_same_bytes_every_time(sheet, tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        traffic_cars.files(sheet, "mapcreator_x", 0, 0, tmp_path / name)
    for p in (tmp_path / "a").iterdir():
        assert p.read_bytes() == (tmp_path / "b" / p.name).read_bytes()


def test_a_mesh_hangs_only_beside_one_with_a_pivot(tmp_path):
    p, n, t = traffic_cars.collider(0)
    one = kn5.Kn5Mesh("ONE", 0, p, n, np.zeros((len(p), 2)), t)
    two = kn5.Kn5Mesh("TWO", 0, p, n, np.zeros((len(p), 2)), t, beside="ONE")
    with pytest.raises(ValueError, match="pivot"):
        kn5.write(tmp_path / "x.kn5", root="x", textures={}, materials=[kn5.Kn5Material("m")], meshes=[one, two], dummies=[])
