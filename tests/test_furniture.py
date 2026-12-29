"""Roadside furniture: guide post spacing, CAMs on the outside of tight bends, speed signs where the limit changes."""

import numpy as np
import pytest
import shapely

from mapcreator.core import furniture
from mapcreator.core import kerbs as kerbs_core
from mapcreator.core.scene import MAX_VERTICES, LocalFrame

FRAME = LocalFrame(0.0, 0.0, 0.0)
HALF = 3.2


def road(curvature: np.ndarray, step: float = 1.0):
    """A road from its curvature (1/m, + turning left), heading east from the origin, flat at 100 m."""
    n = len(curvature)
    s = np.arange(n) * step
    heading = np.concatenate([[0.0], np.cumsum(curvature[:-1] * step)])
    xy = np.column_stack([np.cumsum(np.cos(heading)) * step, np.cumsum(np.sin(heading)) * step]) - [step, 0.0]
    flat = np.zeros(n)
    return dict(s=s, xy=xy, z=np.full(n, 100.0), heading=heading, curvature=curvature, half_l=np.full(n, HALF),
                half_r=np.full(n, HALF), slope_l=flat, slope_r=flat, superelevation=flat)


def build(r, limits=None, rail_l=None, rail_r=None, unsealed=None, **kw):
    n = len(r["s"])
    limits = np.full(n, 80.0) if limits is None else limits
    return furniture.furniture(r["s"], r["xy"], r["z"], r["heading"], r["curvature"], r["half_l"], r["half_r"],
                               r["slope_l"], r["slope_r"], r["superelevation"], limits, FRAME, rail_l, rail_r,
                               unsealed=unsealed, **kw)


def posts_by_side(meshes, r):
    """Each guide post's station and side, from the meshes: posts are the 1.3 m boxes 4 m off the centreline."""
    pos = np.vstack([m.positions for m in meshes]).astype(float)
    e, n, h = FRAME.from_ac(pos)
    out = []
    for quad in range(0, len(pos), 4):
        if not (h[quad + 2] - h[quad] == pytest.approx(furniture.GUIDE_POST_HEIGHT_M + 0.3, abs=1e-3)):
            continue
        p = np.array([e[quad:quad + 4].mean(), n[quad:quad + 4].mean()])
        i = int(np.argmin(np.hypot(*(r["xy"] - p).T)))
        left = np.array([-np.sin(r["heading"][i]), np.cos(r["heading"][i])])
        out.append((round(float(r["s"][i])), "L" if (p - r["xy"][i]) @ left > 0 else "R"))
    return sorted(set(out))  # each post's four sides share a station and side


def test_guide_posts_stand_150_m_apart_on_a_straight_on_both_sides():
    r = road(np.zeros(1001))
    meshes, info, _ = build(r)
    assert info["guide_posts"] == {"L": 7, "R": 7}
    left = [s for s, side in posts_by_side(meshes, r) if side == "L"]
    assert np.diff(left).tolist() == [150] * 6


def test_on_a_curve_the_outside_gets_posts_twice_as_close_as_the_inside():
    r = road(np.full(400, 1 / 150.0))  # turning left at 150 m radius: the outside is on the right
    _, info, _ = build(r, limits=np.full(400, 50.0))  # slow enough that the bend gets no CAMs
    assert info["cams"] == 0
    assert info["guide_posts"]["R"] == pytest.approx(2 * info["guide_posts"]["L"], abs=2)  # 10 m against 20 m


def test_france_has_thick_posts_on_the_outside_of_a_bend_alone():
    from mapcreator.core.road_rules import FRANCE

    k = np.zeros(1001)
    k[400:501] = 1.0 / 120.0  # to the left, at a speed the limit allows, so with no curve boards
    r = road(k)
    meshes, info, _ = build(r, limits=np.full(1001, 50.0), rules=FRANCE)
    assert info["guide_posts"]["L"] == 0 and 12 <= info["guide_posts"]["R"] <= 17  # each 10 m, from 25 m before it to 25 m after
    assert build(road(np.full(1001, 1.0 / 400.0)), rules=FRANCE)[1]["guide_posts"] == {"L": 0, "R": 0}  # a gentle bend
    assert build(r, limits=np.full(1001, 50.0))[1]["guide_posts"]["L"] > 0
    bands = _quads(meshes, furniture.REFLECTOR_MATERIAL)
    assert len(bands) == 2 * info["guide_posts"]["R"]
    assert np.ptp(bands[0][:, 2]) == pytest.approx(0.2, abs=1e-3)
    assert np.hypot(*np.ptp(bands[0][:, :2], axis=0)) == pytest.approx(0.2, abs=1e-3)


def test_a_tight_bend_gets_cams_on_its_outside_instead_of_guide_posts():
    k = np.zeros(600)
    k[200:300] = 1 / 50.0  # a left-hander at 50 m radius: advisory about 54 km/h, against 80
    r = road(k)
    meshes, info, _ = build(r)
    assert info["cam_curves"] == 1 and info["cams"] >= furniture.CAM_MIN
    # The CAM boards are 0.6 m tall, 2 m beyond the right-hand edge (the outside), around the bend.
    pos = np.vstack([m.positions for m in meshes]).astype(float)
    e, n, h = FRAME.from_ac(pos)
    high = h >= 100.0 + furniture.CAM_BOTTOM_M - 1e-6  # boards and their posts' tops
    i = np.argmin(np.hypot(r["xy"][:, None, 0] - e[high], r["xy"][:, None, 1] - n[high]), axis=0)
    near = (r["s"][i] > 120) & (r["s"][i] < 380)  # not the speed signs near the layouts' starts
    i, pts = i[near], np.column_stack([e[high], n[high]])[near]
    left = np.column_stack([-np.sin(r["heading"][i]), np.cos(r["heading"][i])])
    assert len(i) and (((pts - r["xy"][i]) * left).sum(axis=1) < 0).all()  # all on the right
    assert r["s"][i].min() >= 200 - 40 and r["s"][i].max() <= 300 + 40
    # No guide posts on that side through the bend; they carry on on the inside.
    right = [s for s, sd in posts_by_side(meshes, r) if sd == "R"]
    assert not [s for s in right if 200 <= s <= 300]
    assert [s for s, sd in posts_by_side(meshes, r) if sd == "L" and 200 <= s <= 300]


def test_an_s_bend_gets_cams_on_each_bend_s_own_outside():
    k = np.zeros(800)
    k[200:300], k[300:400] = 1 / 50.0, -1 / 50.0
    _, info, _ = build(road(k))
    assert info["cam_curves"] == 2


def _arrows(monkeypatch, k):
    """Each arrow board's station and side of the road, in order, on a road that curves by `k`."""
    r, out, sign = road(k), [], furniture._Builder.sign

    def noted(self, e, n, h, along, board, bottom, front, back, **kw):
        if front.startswith("cam_"):
            out.append((float(r["s"][np.argmin(np.hypot(*(r["xy"] - [e, n]).T))]), "R" if front == "cam_left" else "L"))
        return sign(self, e, n, h, along, board, bottom, front, back, **kw)

    monkeypatch.setattr(furniture._Builder, "sign", noted)
    build(r)
    return sorted(out)


@pytest.mark.parametrize("between", [0, 5, 20, 60])
def test_quick_left_right_bends_keep_their_arrows_apart(monkeypatch, between):
    k = np.zeros(800)
    k[300:350], k[350 + between:400 + between], k[400 + 2 * between:450 + 2 * between] = 1 / 25.0, -1 / 25.0, 1 / 25.0
    arrows = _arrows(monkeypatch, k)
    sides = "".join(side for _, side in arrows)
    first, second = sides.index("L"), sides.rindex("L") + 1
    assert set(sides[:first]) == {"R"} and set(sides[first:second]) == {"L"} and set(sides[second:]) == {"R"}
    s = np.array([at for at, _ in arrows])
    assert np.diff(s).min() >= 10.0  # and no two stand together
    for (a, b), mine in zip([(300, 350), (350 + between, 400 + between), (400 + 2 * between, 450 + 2 * between)],
                            (s[:first], s[first:second], s[second:])):
        assert ((mine >= a - 17) & (mine <= b + 17)).all() and ((mine > a - 1) & (mine < b + 1)).sum() >= 2


def test_two_bends_the_same_way_have_no_arrows_a_metre_or_two_apart(monkeypatch):
    k = np.zeros(800)
    k[300:350], k[370:420] = 1 / 25.0, 1 / 25.0
    arrows = _arrows(monkeypatch, k)
    assert {side for _, side in arrows} == {"R"}
    assert 8.0 < np.diff([at for at, _ in arrows]).min() and np.diff([at for at, _ in arrows]).max() < 30.0


def test_a_bend_alone_has_all_its_arrows(monkeypatch):
    k = np.zeros(800)
    k[300:350] = 1 / 25.0
    alone = _arrows(monkeypatch, k)
    k[450:500] = -1 / 25.0  # far enough on
    assert _arrows(monkeypatch, k)[:len(alone)] == alone
    assert alone[0][0] < 300 and alone[-1][0] > 340


def test_every_board_is_listed_with_half_its_width():
    k = np.zeros(1001)
    k[400:450] = 1 / 30.0
    _, info, _ = build(road(k))
    assert len(info["boards"]) == info["cams"] + info["speed_signs"] > 3
    assert {half for _, _, half in info["boards"]} == {furniture.CAM_BOARD[0] / 2, furniture.SIGN_BOARD[0] / 2}


def test_a_gentle_curve_gets_no_cams():
    _, info, _ = build(road(np.full(500, 1 / 500.0)))
    assert info["cams"] == 0


def test_no_guide_posts_along_a_guard_rail():
    r = road(np.zeros(1001))
    rail = np.zeros(1001, dtype=bool)
    rail[300:700] = True
    meshes, info, _ = build(r, rail_l=rail)
    left = [s for s, side in posts_by_side(meshes, r) if side == "L"]
    assert not [s for s in left if 300 <= s < 700] and info["guide_posts"]["R"] == 7


def test_in_a_narrow_median_posts_and_signs_stand_short_of_the_other_leg():
    # A divided street in Ballarat, driven up one side and back down the other (Dec 2026): 1.4 m of median, and a curve
    # marker 1 m inside the other side's lane.
    r = bend_road()
    n = len(r["s"])
    room = 0.7
    legs = {"L": np.full(n, np.inf), "R": np.where((r["s"] > 300) & (r["s"] < 900), HALF + room, np.inf)}
    args = (r["s"], r["xy"], r["z"], r["heading"], r["curvature"], r["half_l"], r["half_r"], r["slope_l"], r["slope_r"],
            r["superelevation"], np.full(n, 80.0), FRAME)
    meshes, info, _ = furniture.furniture(*args, legs=legs)
    before = furniture.furniture(*args)[1]
    assert len(info.pop("boards")) == len(before.pop("boards"))
    assert info == before and info["cams"] >= furniture.CAM_MIN  # nothing's left out
    pos = np.vstack([m.positions for m in meshes]).astype(float)
    e, nn, _ = FRAME.from_ac(pos)
    i = np.argmin(np.hypot(r["xy"][:, None, 0] - e, r["xy"][:, None, 1] - nn), axis=0)
    left = np.column_stack([-np.sin(r["heading"]), np.cos(r["heading"])])[i]
    off = ((np.column_stack([e, nn]) - r["xy"][i]) * left).sum(axis=1)
    beside = (r["s"][i] > 310) & (r["s"][i] < 890) & (off < 0)
    board = max(furniture.CAM_BOARD[0], furniture.GUIDE_POST_W) / 2
    assert beside.any() and off[beside].min() > -(HALF + room + board)
    assert off[beside].max() < -HALF + 0.05  # nor back on its own road


def bend_road():
    k = np.zeros(1201)
    k[600:700] = 1 / 50.0  # a left-hander at 50 m radius: advisory about 54 km/h, against 80
    return road(k)


def cam_stations(meshes, r, around=(300.0, 1000.0)):
    """Stations of the CAM boards (and their posts' tops) near the bend: not the speed signs near the ends."""
    pos = np.vstack([m.positions for m in meshes]).astype(float)
    e, n, h = FRAME.from_ac(pos)
    high = h >= 100.0 + furniture.CAM_BOTTOM_M - 1e-6
    i = np.argmin(np.hypot(r["xy"][:, None, 0] - e[high], r["xy"][:, None, 1] - n[high]), axis=0)
    s = r["s"][i]
    return s[(s > around[0]) & (s < around[1])]


def _beside(r, height, side=None):
    """Ground that lies as the road's edge says, but for `height(metres past the edge)` over it, on `side` (+1: left) alone
    if given."""
    def ground(e, n):
        at = np.argmin(np.hypot(r["xy"][:, 0] - np.asarray(e)[:, None], r["xy"][:, 1] - np.asarray(n)[:, None]), axis=1)
        left = np.column_stack([-np.sin(r["heading"][at]), np.cos(r["heading"][at])])
        off = ((np.column_stack([e, n]) - r["xy"][at]) * left).sum(axis=1)
        half = np.where(off > 0, r["half_l"][at], r["half_r"][at])
        beyond = np.maximum(np.abs(off) - half, 0.0)
        edge = r["z"][at] - np.where(off > 0, r["slope_l"][at], r["slope_r"][at]) * half
        there = np.where((side is None) | (np.sign(off) == side), height(beyond), 0.0)
        return edge - beyond * furniture.VERGE_FALL + there
    return ground


def _stood(r, height, monkeypatch):
    """Each arrow board on a left bend beside such ground: (metres past the road's edge, height over the edge's level there,
    its foot's) and the summary."""
    out, put = [], furniture._Builder.sign

    def sign(self, e, n, h, along, board, bottom, front, back, back_reflects=True, foot=None):
        i = int(np.argmin(np.hypot(*(r["xy"] - (e, n)).T)))
        beyond = float(np.hypot(*(r["xy"][i] - (e, n)))) - r["half_r"][i]
        level = r["z"][i] - r["slope_r"][i] * r["half_r"][i] - beyond * furniture.VERGE_FALL
        if back_reflects:  # not a speed sign
            out.append((round(float(beyond), 2), round(float(h - level), 2), round(float(foot - level), 2)))
        return put(self, e, n, h, along, board, bottom, front, back, back_reflects, foot)

    with monkeypatch.context() as m:
        m.setattr(furniture._Builder, "sign", sign)
        _, stats, _ = build(r, ground=None if height is None else _beside(r, height))
    return out, stats


def test_an_arrow_beside_a_steep_bank_stands_at_its_foot_not_inside_it(monkeypatch):
    r = bend_road()
    level, _ = _stood(r, None, monkeypatch)
    assert {b[0] for b in level} == {furniture.CAM_OFFSET_M}
    same, stats = _stood(r, lambda d: 0.2 * (d > 1.0), monkeypatch)  # nearly level: all as it was
    assert same == level and stats["steep"] == {"nearer": 0, "left_out": 0}
    bank, stats = _stood(r, lambda d: np.maximum(d - 1.0, 0.0), monkeypatch)
    assert len(bank) == len(level) and {b[0] for b in bank} == {1.2}  # 0.2 m up there, 1 m at the usual place
    assert {b[1:] for b in bank} == {(0.0, 0.0)} and stats["steep"]["nearer"] >= len(bank)
    sheer, stats = _stood(r, lambda d: 4.0 * (d > 0.3), monkeypatch)  # a wall by the road: nowhere to stand
    assert sheer == [] and stats["steep"]["left_out"] >= len(level)


def test_an_arrow_over_a_drop_keeps_its_height_and_its_post_reaches_the_ground(monkeypatch):
    r = bend_road()
    level, _ = _stood(r, None, monkeypatch)
    drop, _ = _stood(r, lambda d: -1.0 * (d > 0.5), monkeypatch)
    assert len(drop) == len(level) and {b[1:] for b in drop} == {(0.0, -1.0)}
    bridge, stats = _stood(r, lambda d: -20.0 * (d > 0.2), monkeypatch)  # far below is a bridge's: as it was
    assert bridge == level and stats["steep"] == {"nearer": 0, "left_out": 0}


def test_guide_posts_beside_a_bank_stand_nearer_the_road_on_the_ground():
    r = road(np.zeros(1001))
    plain, _, _ = build(r)
    meshes, stats, _ = build(r, ground=_beside(r, lambda d: 2.0 * np.maximum(d - 0.4, 0.0), side=-1.0))
    assert posts_by_side(plain, r) and stats["guide_posts"]["R"] == stats["guide_posts"]["L"]
    lateral = lambda ms: sorted({round(float(v), 1) for m in ms if m.material == furniture.REFLECTOR_MATERIAL  # noqa: E731
                                 for v in m.positions[:, 2]})
    assert lateral(meshes) != lateral(plain) and stats["steep"]["nearer"] == stats["guide_posts"]["R"] + 1  # and the sign


def test_gravel_gets_no_guide_posts_and_no_cams_but_keeps_its_speed_signs():
    r = bend_road()
    limits = np.where(r["s"] < 900, 80.0, 60.0)
    unsealed = r["s"] >= 400  # sealed for 400 m, then gravel, with the tight bend on the gravel
    sealed_meshes, sealed, _ = build(r, limits=limits)
    meshes, gravel, _ = build(r, limits=limits, unsealed=unsealed)
    posts = posts_by_side(meshes, r)
    assert posts and all(s < 400 for s, _ in posts)  # posts on the seal only
    assert posts == [p for p in posts_by_side(sealed_meshes, r) if p[0] < 400]  # and just as they were there
    assert sealed["cam_curves"] == 1 and sealed["cams"] >= furniture.CAM_MIN  # sealed, the bend has CAMs
    assert gravel["cam_curves"] == gravel["cams"] == 0  # on gravel, none
    assert gravel["speed_signs"] == sealed["speed_signs"] == 4  # the signs as mapped


def test_a_bend_partly_on_gravel_gets_cams_only_if_its_sealed_part_qualifies_alone():
    r = bend_road()  # tight from about 590 m to 710 m (the curvature is smoothed over 20 m)
    sealed_meshes, sealed, _ = build(r)
    # The seal ends at 680 m: 90 m of the bend is sealed, enough on its own. Its CAMs stand on the seal only.
    meshes, info, _ = build(r, unsealed=r["s"] >= 680)
    at = cam_stations(meshes, r)
    assert info["cam_curves"] == 1 and 0 < info["cams"] < sealed["cams"]
    assert len(at) and at.max() < 680 and at.min() < 600  # one before the bend, as on a seal
    # The seal ends at 600 m: about 10 m of the bend is sealed, under CAM_MIN_CURVE_M. No CAMs at all.
    _, info, _ = build(r, unsealed=r["s"] >= 600)
    assert info["cam_curves"] == info["cams"] == 0


def test_speed_signs_where_the_limit_changes_for_both_directions_and_near_each_start():
    r = road(np.zeros(1001))
    limits = np.where(r["s"] < 500, 60.0, 80.0)
    _, info, tex = build(r, limits=limits)
    # At the change: 80 for forward traffic on its left, 60 for reverse traffic on its left (our right). And one
    # repeater near each layout's start.
    assert info["speed_signs"] == 4 and info["speed_limits"] == [60, 80]
    assert {"speed_60", "speed_80"} <= set(tex.cells)


def test_unknown_limits_make_no_signs():
    r = road(np.zeros(1001))
    limits = np.where(r["s"] < 500, np.nan, 80.0)
    _, info, _ = build(r, limits=limits)
    assert info["speed_signs"] == 1  # only the repeater near the reverse layout's start, inside the 80 zone


def test_speed_limits_come_from_each_station_s_osm_way():
    runs = [{"tags": {"maxspeed": "60"}}, {"tags": {}}, {"tags": {"maxspeed": "80 km/h"}}, {"tags": {"maxspeed": "50 mph"}},
            {"tags": {"maxspeed": "AU:rural"}}]
    got = furniture.speed_limits(np.array([0, 0, 1, 2, 3, 4]), runs)
    assert got[:2].tolist() == [60.0, 60.0] and got[3] == 80.0 and got[4] == pytest.approx(80.4672)
    assert np.isnan(got[[2, 5]]).all()  # no tag, or not a number


def test_meshes_are_valid_visual_only_and_face_outward():
    k = np.zeros(3000)
    k[1000:1100] = 1 / 40.0
    meshes, _, _ = build(road(k))
    for m in meshes:
        m.validate()
        assert m.name.startswith("FURNITURE_") and m.renderable and len(m.positions) <= MAX_VERTICES
        p0, p1, p2 = (m.positions[m.triangles[:, j]].astype(float) for j in range(3))
        agree = (np.cross(p1 - p0, p2 - p0) * m.normals[m.triangles].mean(axis=1)).sum(axis=1) >= 0
        assert agree.all()


def test_cams_need_an_advisory_speed_of_60_or_less():
    k = np.zeros(800)
    k[200:400] = 1 / 90.0  # about 66 km/h advisory: 15 under an 80 limit, but over 60
    _, info, _ = build(road(k))
    assert info["cams"] == 0
    k[200:400] = 1 / 50.0  # about 47 km/h
    _, info, _ = build(road(k))
    assert info["cam_curves"] == 1


def test_a_long_tight_bend_gets_at_most_cam_max_markers():
    k = np.zeros(1200)
    k[200:900] = 1 / 40.0  # a 700 m bend at 40 m radius
    _, info, _ = build(road(k))
    assert info["cam_curves"] == 1 and furniture.CAM_MIN <= info["cams"] <= furniture.CAM_MAX


def test_an_unknown_limit_is_judged_at_the_default():
    k = np.zeros(800)
    k[200:400] = 1 / 70.0  # about 59 km/h advisory: tight against 100 (85), not against 80 (65)... and under 60
    _, unknown, _ = build(road(k), limits=np.full(800, np.nan))
    _, at_80, _ = build(road(k), limits=np.full(800, 80.0))
    assert unknown["cam_curves"] == at_80["cam_curves"]


def _quads(meshes, material):
    """Each quad of the given material: its four corners (region e, n, h)."""
    pos = [m.positions for m in meshes if m.material == material]
    if not pos:
        return np.zeros((0, 4, 3))
    e, n, h = FRAME.from_ac(np.vstack(pos).astype(float))
    return np.column_stack([e, n, h]).reshape(-1, 4, 3)


def test_retroreflective_faces_have_their_own_material():
    k = np.zeros(1001)
    k[400:450] = 1 / 30.0  # a bend with CAMs (advisory about 37 km/h, against 60)
    r = road(k)
    limits = np.where(r["s"] < 700, 60.0, 80.0)
    meshes, info, tex = build(r, limits=limits)
    assert {m.material for m in meshes} == {furniture.MATERIAL, furniture.REFLECTOR_MATERIAL, furniture.RETRO_MATERIAL}
    posts = sum(info["guide_posts"].values())
    cams, signs = info["cams"], info["speed_signs"]
    assert posts and cams and signs
    # Retroreflective: a reflector on each face of a post; both faces of a CAM board and a speed sign's face.
    assert len(_quads(meshes, furniture.REFLECTOR_MATERIAL)) == 2 * posts
    assert len(_quads(meshes, furniture.RETRO_MATERIAL)) == 2 * cams + signs
    # The rest: each post's four sides; each pole's four, and each board's two edges and its back (a CAM has two boards).
    assert len(_quads(meshes, furniture.MATERIAL)) == 4 * posts + 10 * cams + 7 * signs
    assert {"post", "reflector_red", "reflector_white"} <= set(tex.cells) and "post_red" not in tex.cells


def test_nothing_stands_in_front_of_an_arrow_seen_from_either_way():
    k = np.zeros(1001)
    k[400:450] = 1 / 30.0
    meshes, info, _ = build(road(k), limits=np.full(1001, np.nan))  # no speed signs: every bright face is an arrow
    faces, rest = _quads(meshes, furniture.RETRO_MATERIAL), _quads(meshes, furniture.MATERIAL)
    assert info["cams"] and len(faces) == 2 * info["cams"]
    corners = rest.reshape(-1, 3)
    for face in faces:
        across, up = face[1] - face[0], face[3] - face[0]
        out = np.cross(across, up)
        out /= np.linalg.norm(out)
        off = corners - face[0]
        near = np.linalg.norm(off, axis=1) < 3.0
        within = (off @ across > 1e-3) & (off @ across < across @ across - 1e-3) & (off[:, 2] > 1e-3)
        assert not (near & within & (off @ out > 1e-3)).any()  # the post is behind both


def test_a_guide_post_reflector_sits_on_its_face_in_the_black_band():
    r = road(np.zeros(400))
    meshes, info, _ = build(r, limits=np.full(400, np.nan))  # no speed signs
    quads = _quads(meshes, furniture.REFLECTOR_MATERIAL)
    assert len(quads) == 2 * sum(info["guide_posts"].values())
    assert not len(_quads(meshes, furniture.RETRO_MATERIAL))  # no CAMs or signs on this road
    tops = quads[:, :, 2].max(axis=1) - quads[:, :, 2].min(axis=1)
    assert np.allclose(tops, furniture.REFLECTOR_H)
    widths = np.hypot(*(quads[:, 1, :2] - quads[:, 0, :2]).T)
    assert np.allclose(widths, furniture.REFLECTOR_W)
    # Each stands just in front of a post's face: half the post's depth and the gap from its centre, along the road.
    post_quads = _quads(meshes, furniture.MATERIAL)
    centres = post_quads[:, :, :2].mean(axis=1)
    for q in quads:
        c = q[:, :2].mean(axis=0)
        assert np.min(np.hypot(*(centres - c).T)) < furniture.GUIDE_POST_D


def test_ext_config_brightens_the_retroreflective_materials_only_at_night():
    from mapcreator.core import package

    retro = {name: (night, 0.6) for name, night in furniture.NIGHT_DIFFUSE.items()}
    text = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t",
                                  retro_materials=retro)
    lines = text.split("\r\n")
    assert "[INCLUDE: common/conditions.ini]" in lines  # where CSP defines NIGHT_SMOOTH
    found = {}
    for at, line in enumerate(lines):
        if line.startswith("[MATERIAL_ADJUSTMENT_"):
            adj = dict(x.split("=", 1) for x in lines[at + 1:lines.index("", at)])
            assert adj["CONDITION"] == "NIGHT_SMOOTH" and adj["KEY_0"] == "ksDiffuse" and "KEY_1" not in adj
            found[adj["MATERIALS"]] = (float(adj["VALUE_0"]), float(adj["VALUE_0_OFF"]))
    assert found == retro  # the KN5's own value by day
    # Lit by the headlights (diffuse), not glowing (no emissive); the reflectors far more than the boards' faces,
    # whose legends wash out when pushed.
    assert furniture.NIGHT_DIFFUSE[furniture.REFLECTOR_MATERIAL] > 0.6 and "Emissive" not in text
    assert furniture.NIGHT_DIFFUSE[furniture.REFLECTOR_MATERIAL] > furniture.NIGHT_DIFFUSE[furniture.RETRO_MATERIAL]
    # A sign's face has a little light of its own as well, off by day; the reflectors none.
    text = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t", retro_materials=retro,
                                  night_glow={furniture.RETRO_MATERIAL: furniture.SIGN_FACE_GLOW})
    (glow,) = [x for x in text.split("[") if "ksEmissive" in x]
    assert f"MATERIALS={furniture.RETRO_MATERIAL}\r\n" in glow and f"VALUE_1={furniture.SIGN_FACE_GLOW}" in glow
    assert "KEY_1=ksEmissive" in glow and "VALUE_1_OFF=0, 0, 0" in glow
    plain = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t")
    assert "MATERIAL_ADJUSTMENT" not in plain and "conditions.ini" not in plain


# -- pram ramps --------------------------------------------------------------------------------------------------------

def _kerbed(n):
    every = {side: np.ones(n) for side in "LR"}
    wide = {side: np.full(n, 1.5) for side in "LR"}
    return kerbs_core.Kerbs(every, wide, wide, {side: np.zeros(n, bool) for side in "LR"})


def _boards(meshes, r):
    """The stations of the boards (CAMs' and speed signs') and how far off the middle each stands."""
    pos = np.vstack([m.positions for m in meshes if m.material == furniture.RETRO_MATERIAL]).astype(float)
    e, n, h = FRAME.from_ac(pos)
    out = set()
    for q in range(0, len(pos), 4):
        if h[q:q + 4].max() < 100.0 + furniture.CAM_BOTTOM_M:
            continue  # a guide post's reflector
        p = np.array([e[q:q + 4].mean(), n[q:q + 4].mean()])
        i = int(np.argmin(np.hypot(*(r["xy"] - p).T)))
        out.add(i)
    return sorted(out)


def _ramp(r, a, b, side=-1.0):
    """A pram ramp's ground on the kerb from station a to b: from the lip to past a footpath's post."""
    left = np.column_stack([-np.sin(r["heading"]), np.cos(r["heading"])])[a:b + 1]
    edge = r["xy"][a:b + 1]
    return shapely.Polygon(np.vstack([edge + left * side * HALF, (edge + left * side * (HALF + 2.0))[::-1]]))


def test_a_marker_or_speed_sign_due_on_a_pram_ramp_stands_beside_it():
    k = np.zeros(600)
    k[200:300] = 1 / 50.0
    r = road(k)
    n = len(k)
    before = _boards(build(r, kerbs=_kerbed(n))[0], r)
    on = [i for i in before if 230 < i < 270][0]
    zone = _ramp(r, on - 2, on + 2)
    meshes, info, _ = build(r, kerbs=_kerbed(n), ramps=zone)
    after = _boards(meshes, r)
    assert info["off_pram_ramps"] == {"moved": 1, "left_out": 0} and len(after) == len(before)
    (moved,) = set(after) - set(before)
    assert set(before) - set(after) == {on} and 2 < abs(moved - on) <= 4  # just clear of it, its half width too
    # The speed sign near the start, on the left.
    sign = min(before)
    zone = _ramp(r, sign - 2, sign + 2, side=1.0)
    _, info, _ = build(r, kerbs=_kerbed(n), ramps=zone)
    assert info["off_pram_ramps"] == {"moved": 1, "left_out": 0}


def test_a_marker_with_no_place_clear_of_a_ramp_isn_t_put_up():
    k = np.zeros(600)
    k[200:300] = 1 / 50.0
    r = road(k)
    n = len(k)
    before = build(r, kerbs=_kerbed(n))[1]
    _, info, _ = build(r, kerbs=_kerbed(n), ramps=_ramp(r, 150, 350))
    assert info["off_pram_ramps"]["left_out"] == before["cams"] - info["cams"] > 0
    assert "off_pram_ramps" not in before
    # Without a kerb there's no pram ramp for it to stand on: the zone changes nothing.
    assert build(r, ramps=_ramp(r, 150, 350))[1]["cams"] == build(r)[1]["cams"]


def _floodway(at, n=1000, **kw):
    r = road(np.zeros(n))
    return furniture.furniture(r["s"], r["xy"], r["z"], r["heading"], r["curvature"], r["half_l"], r["half_r"],
                               r["slope_l"], r["slope_r"], r["superelevation"], np.full(n, np.nan), FRAME,
                               floodways=at, **kw)


def _faces(meshes, tex, cell):
    """The middle of each quad drawing an atlas cell (east, north, height), and the way it faces (east)."""
    u0, v0, u1, v1 = tex.cells[cell]
    out = []
    for m in meshes:
        for q in range(0, len(m.positions), 4):
            uv = m.uvs[q:q + 4]
            if (uv[:, 0] >= u0 - 1e-6).all() and (uv[:, 0] <= u1 + 1e-6).all() and (
                    uv[:, 1] >= v0 - 1e-6).all() and (uv[:, 1] <= v1 + 1e-6).all():
                e, n, h = FRAME.from_ac(m.positions[q:q + 4].astype(float))
                out.append((e.mean(), n.mean(), h.min(), h.max(), float(m.normals[q, 0]), m.material))
    return out


def test_a_floodway_has_a_sign_ahead_each_way_and_a_gauge_from_the_roads_level_either_side():
    meshes, stats, tex = _floodway([500.0])
    assert stats["floodways"] == {"floodways": 1, "signs": 2, "gauges": 2}
    signs = sorted(_faces(meshes, tex, "floodway"))
    assert [round(f[0] / 10) * 10 for f in signs] == [380, 620]
    assert signs[0][1] > HALF and signs[1][1] < -HALF  # each on the left of the traffic it faces
    assert signs[0][4] < 0 < signs[1][4]
    assert signs[0][3] - signs[0][2] == pytest.approx(furniture.FLOODWAY_SIDE_M * np.sqrt(2), abs=1e-3)
    gauges = _faces(meshes, tex, "gauge")
    assert len(gauges) == 2 and all(abs(f[0] - 500.0) < 1.0 for f in gauges)
    assert all(f[2] == pytest.approx(100.0, abs=1e-3) and f[3] == pytest.approx(102.0, abs=1e-3) for f in gauges)
    assert {f[5] for f in signs + gauges} == {furniture.RETRO_MATERIAL}


def test_floodways_close_together_share_their_signs_and_none_stands_off_the_end():
    _, stats, _ = _floodway([50.0, 400.0, 560.0])
    # 50 m in, there's no room for the sign ahead of it; the next two share theirs.
    assert stats["floodways"] == {"floodways": 3, "signs": 3, "gauges": 6}
    _, stats, tex = _floodway([])
    assert "floodways" not in stats and "gauge" not in tex.cells


def test_a_floodways_signs_keep_out_of_a_side_roads_mouth():
    mouth = np.zeros(1000, bool)
    mouth[370:391] = True
    meshes, _, tex = _floodway([500.0], mouth_l=mouth)
    at = min(f[0] for f in _faces(meshes, tex, "floodway"))
    assert not 370 <= at <= 390 and abs(at - 380) < 13
