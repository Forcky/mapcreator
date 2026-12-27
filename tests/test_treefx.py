"""3D trees for Custom Shaders Patch Tree FX: the model files, read back with an independent parser, and the list."""

import io
import struct
import zipfile

import numpy as np
import pytest
from PIL import Image

from mapcreator.core import package, reach, scenery, sprites, treefx


def read_mesh(data: bytes):
    """Parse a Tree FX .mesh: textures, sub-meshes (diffuse, normal, indices, vertices) and the trunk trailer."""
    off = 0

    def take(fmt):
        nonlocal off
        v = struct.unpack_from(fmt, data, off)
        off += struct.calcsize(fmt)
        return v

    version, zero, count = take("<iBi")
    textures = []
    for _ in range(count):
        h, n = take("<Ii")
        textures.append((h, data[off:off + n].decode("utf-8")))
        off += n
    subs, trunk = [], None
    while off < len(data):
        diffuse, normal = take("<ii")
        if diffuse == -1:
            assert normal == 4
            trunk = take("<f")[0]
            break
        (ni,) = take("<i")
        idx = np.frombuffer(data, "<u2", ni, off).reshape(-1, 3)
        off += 2 * ni
        (nv,) = take("<i")
        verts = np.frombuffer(data, treefx.VERTEX, nv, off)
        off += 44 * nv
        subs.append((diffuse, normal, idx, verts))
    assert off == len(data)
    return version, zero, textures, subs, trunk


@pytest.fixture(scope="module")
def lib():
    return treefx.library()


@pytest.fixture(scope="module")
def tex():
    return treefx.texture_files()


@pytest.mark.parametrize("data,expected", [(b"", 0x02CC5D05), (b"abc", 0x32D153FF),
                                           (b"Nobody inspects the spammish repetition", 0xE2293B2F)])
def test_xxh32_matches_the_reference_vectors(data, expected):
    assert treefx.xxh32(data) == expected


def test_lods_get_lighter_and_stay_under_the_index_limit(lib):
    for model in lib.values():
        tris = model.triangles
        assert tris == sorted(tris, reverse=True) and tris[-1] < tris[0] / 3
        for lod in model.lods:
            assert all(len(g.pos) <= 0xFFFF for g in lod.values())


def test_mesh_files_parse_and_are_normalised_to_the_model_box(lib, tex):
    model = lib["euc_tall"]
    height, half_w = model.box
    names = sorted(tex)
    hashes = [treefx.xxh32(tex[n]) or 1 for n in names]
    lods = [read_mesh(treefx.mesh_file(lod, names, hashes, height, half_w)) for lod in model.lods]
    # Positions are normalised by the box over every LOD (the far LODs' bigger leaf cards reach a bit further).
    every = np.vstack([v["pos"] for *_, subs, _ in lods for *_, v in subs])
    assert np.abs(every[:, [0, 2]]).max() == pytest.approx(1.0, abs=1e-6)
    assert every[:, 1].max() == pytest.approx(1.0, abs=1e-6)
    version, zero, textures, subs, trunk = lods[0]
    assert (version, zero) == (1, 0)
    assert textures == list(zip(hashes, names))
    by_diffuse = {names[d]: (names[n], idx, v) for d, n, idx, v in subs}
    assert set(by_diffuse) == {"bark.dds", "leaves.dds"}
    assert by_diffuse["bark.dds"][0] == "bark_nm.dds" and by_diffuse["leaves.dds"][0] == "leaves_nm.dds"
    allpos = np.vstack([v["pos"] for _, _, v in by_diffuse.values()])
    assert np.abs(allpos).max() <= 1.0 + 1e-6
    assert allpos[:, 1].min() < 0  # the trunk goes a little below the base, so it never floats on a slope
    # Trunk trailer: the base's half-width, normalised by the model's half-width.
    assert trunk == pytest.approx(treefx.KINDS["euc_tall"].radius * 1.25 / half_w, rel=0.1)
    for _, idx, v in by_diffuse.values():
        assert idx.max() < len(v)
        assert (v["extra"] == (255, 255, 255, 0)).all() and (v["tangent"][:, 3] == 0).all()
        assert np.allclose(np.linalg.norm(v["normal"], axis=1), 1, atol=1e-5)
        # Stored the converter's way round: the face's cross product points away from the normal.
        p = v["pos"].astype(float) * [half_w, height, half_w]
        face = np.cross(p[idx[:, 1]] - p[idx[:, 0]], p[idx[:, 2]] - p[idx[:, 0]])
        assert ((face * v["normal"][idx].mean(axis=1)).sum(axis=1) < 0).mean() > 0.99


def test_a_trunk_on_a_steep_bank_has_wood_under_its_downhill_side(lib):
    """Tree FX stands the trunk's middle on the ground. On a cutting's face of 2 to 1 a wet forest giant's flat end
    hung 1.4 m clear on the side the driver sees."""
    for name, model in lib.items():
        for lod in model.lods:
            pos = lod["bark"].pos
            foot = pos[pos[:, 1] < -0.1]
            r = np.hypot(foot[:, 0], foot[:, 2]).max()
            assert foot[:, 1].max() <= -max(2.0 * r, 0.35), name
            assert np.abs(foot[:, [0, 2]].mean(axis=0)).max() < 0.2 * r, name  # straight down


def test_trunk_radius_is_the_trailer_in_metres(lib, tex):
    """The trunk colliders are sized from the same number the .mesh trailer gives Tree FX."""
    names = sorted(tex)
    for name, model in lib.items():
        height, half_w = model.box
        *_, trunk = read_mesh(treefx.mesh_file(model.lods[0], names, [1] * len(names), height, half_w))
        assert treefx.trunk_radius(model) == pytest.approx(trunk * half_w, rel=1e-6)
        # The base radius with its root flare, seen across the ring's flats.
        kind = treefx.KINDS[treefx.VARIANTS[name][0] if name in treefx.VARIANTS else name]
        assert kind.radius < treefx.trunk_radius(model) < kind.radius * 1.3


def test_a_bin_is_a_zip_with_tree_ini_lods_and_textures(lib, tex):
    model = lib["wattle"]
    with zipfile.ZipFile(io.BytesIO(treefx.model_bin(model, tex))) as z:
        names = set(z.namelist())
        assert names == {"tree.ini", "lod0.mesh", "lod1.mesh", "lod2.mesh", *tex}
        assert z.read("bark.dds") == tex["bark.dds"]
        ini = z.read("tree.ini").decode("utf-8")
    assert not ini.startswith("﻿") and "\r\n" in ini
    height, half_w = model.box
    assert f"HEIGHT={height:.3f}" in ini and f"WIDTH={2 * half_w:.3f}" in ini
    assert "[LOD_0]\r\nMODEL=lod0.mesh" in ini and "[LOD_2]\r\nMODEL=lod2.mesh" in ini
    assert f"DISTANCE={height * 10:.1f}" in ini  # the last LOD reaches ten heights out
    # The same model gives the same bytes, so builds are reproducible.
    assert treefx.model_bin(model, tex) == treefx.model_bin(model, tex)


def test_far_trees_are_left_to_tree_fx_billboards(lib):
    """Past its last LOD, Tree FX draws a tree as a baked billboard of six vertices, not as a mesh (CSP wiki, Tracks:
    Trees; its billboard shader). That's the cheapest far tree, so the meshes stop far inside the scenery reach:
    beyond about 270 m, every tree on a 600 m hillside is a billboard. The tall models' LODs shrink in step to fit."""
    capped = set()
    for name, model in lib.items():
        height, half_w = model.box
        ini = treefx.tree_ini(height, half_w, ["lod0.mesh", "lod1.mesh", "lod2.mesh"])
        distances = [float(line.split("=")[1]) for line in ini.split("\r\n") if line.startswith("DISTANCE=")]
        assert distances == sorted(distances) and len(distances) == 3
        # Content Manager's converter's own rule, ten heights, unless that passes the cap
        assert distances[-1] == pytest.approx(min(height * 10, treefx.LOD_REACH_M), abs=0.05)
        assert distances[0] == pytest.approx(distances[-1] / 3, abs=0.05)  # the LODs keep their spacing
        assert distances[-1] < 0.5 * reach.SCENERY_M
        if height * 10 > treefx.LOD_REACH_M:
            capped.add(name)
    assert capped == {"euc_wet", "myrtle", "pine", "deciduous"}


def _leaf_area(lod) -> float:
    g = lod["leaves"]
    p0, p1, p2 = (g.pos[g.tri[:, k]] for k in range(3))
    return float(np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1).sum() / 2)


def test_the_lighter_trees_are_the_same_trees_with_every_card_cut(lib, tex):
    for name, model in lib.items():
        full, light = treefx.written(model), treefx.written(model, lighter=True)
        for k in (0, 1):  # near the road they look the same
            assert all(np.array_equal(full[k][m].tri, light[k][m].tri) for m in full[k]), name
        assert _leaf_area(light[2]) < _leaf_area(full[2])

    def read(data):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            return [line for line in z.read("tree.ini").decode().split("\r\n")], read_mesh(z.read("lod0.mesh"))[4]

    model = lib["euc_tall"]
    (ini, trunk), (light_ini, light_trunk) = (read(treefx.model_bin(model, tex, lighter)) for lighter in (False, True))
    changed = [(a, b) for a, b in zip(ini, light_ini, strict=True) if a != b]
    # Only how far out each LOD goes, so trees.txt's sizes draw every tree as tall and wide, with its trunk's collider on it.
    assert len(changed) == 3 and all(a.startswith("DISTANCE=") and b.startswith("DISTANCE=") for a, b in changed)
    assert light_trunk == trunk


def test_the_lighter_trees_turn_to_billboards_sooner():
    for height in (7.0, 12.0, 18.0, 26.0, 50.0):
        full, light = treefx.lod_ends(height, 3), treefx.lod_ends(height, 3, lighter=True)
        assert all(a < b for a, b in zip(light, full))
        assert treefx.LIGHTER_LAST_M <= light[-1] <= treefx.LIGHTER_REACH * treefx.LOD_REACH_M + 1e-9
    # Models with distances of their own keep them: they cost little, and a bush's billboard leaves its foot out.
    for name in treefx.MODEL_LOD_ENDS_M:
        assert treefx.lod_ends(3.0, 3, name, lighter=True) == treefx.lod_ends(3.0, 3, name)
    assert treefx.lod_ends(3.0, 3, lighter=True) == treefx.lod_ends(3.0, 3)  # never further out


def test_the_lighter_trees_are_fewer_away_from_the_road():
    rng = np.random.default_rng(4)
    xy = np.column_stack([rng.uniform(0, 300, 1500), rng.uniform(0, 200, 1500)])
    height, edge = rng.uniform(6, 30, 1500), xy[:, 0]  # the road is along x = 0
    keep = treefx.thinned(xy, height, edge)
    # Every trunk a car can hit has its tree: solid ones stand within `scenery.TRUNK_REACH_M`.
    assert treefx.LIGHTER_KEEP_M > scenery.TRUNK_REACH_M and keep[edge <= treefx.LIGHTER_KEEP_M].all()
    share = [keep[(edge > a) & (edge <= b)].mean() for a, b in ((25, 60), (60, 120), (120, 300))]
    assert 0.6 > share[0] > share[1] > share[2] > 0.1
    # A tree goes only where a taller one stays near it, so the forest has no new clearing, and its tallest trees are there.
    gone = np.flatnonzero(~keep)
    for i in gone[::20]:
        by = np.hypot(*(xy[keep] - xy[i]).T) < 0.5 * height[keep]
        assert (height[keep][by] >= height[i]).any()
    assert keep[np.argmax(height)]
    # On their own, trees stay, whatever their height, and a line of them as far apart as they're tall.
    row = np.column_stack([np.full(20, 200.0), np.arange(20) * 12.0])
    assert treefx.thinned(row, np.full(20, 12.0), row[:, 0]).all()
    assert treefx.thinned(np.zeros((0, 2)), np.zeros(0), np.zeros(0)).shape == (0,)


def test_leaves_are_greener_than_red_and_bark_is_not():
    """Tree FX tells leaves from bark by green minus red."""
    leaves = np.asarray(sprites.leaf_sprays()).astype(int)
    solid = leaves[..., 3] > 200
    green = leaves[..., 1] - leaves[..., 0]
    assert (green[solid] >= sprites.MIN_LEAF_GREEN - 2).mean() > 0.9  # twigs aside
    for cell in range(sprites.LEAF_GRID ** 2):  # every species' cell, not just the atlas as a whole
        c, r = cell % sprites.LEAF_GRID, cell // sprites.LEAF_GRID
        sl = (slice(r * sprites.LEAF_CELL, (r + 1) * sprites.LEAF_CELL), slice(c * sprites.LEAF_CELL, (c + 1) * sprites.LEAF_CELL))
        assert solid[sl].mean() > 0.05, cell
        assert (green[sl][solid[sl]] >= sprites.MIN_LEAF_GREEN - 2).mean() > 0.85, cell
    bark = np.asarray(sprites.bark_atlas()[0]).astype(int)
    assert (bark[..., 1] <= bark[..., 0]).all()


def test_the_atlases_keep_todays_gum_bark_and_leaves():
    bark, _ = sprites.bark_atlas()
    w, h = sprites.BARK_SIZE
    assert bark.size == (w * sprites.BARK_COLUMNS, h)
    assert np.array_equal(np.asarray(bark)[:, :w], np.asarray(sprites.bark(sprites.BARK_SIZE)))
    # The first four leaf cells are drawn as before (three eucalypt sprays and the wattle), the new ones after.
    assert sprites.LEAF_KINDS[:4] == ("eucalypt", "eucalypt", "eucalypt", "wattle")


def test_every_model_carries_the_same_textures_and_uses_its_own_cells(lib, tex):
    for name, model in lib.items():
        kind = treefx.KINDS[treefx.VARIANTS[name][0] if name in treefx.VARIANTS else name]
        bark = treefx.VARIANTS[name][1] if name in treefx.VARIANTS else kind.bark
        u = np.vstack([lod["bark"].uv for lod in model.lods])[:, 0] * sprites.BARK_COLUMNS
        assert (u > bark).all() and (u < bark + 1).all(), name  # its own bark column, clear of the next
        cells = [sprites.leaf_uv_cell(c) for c in kind.leaf_cells]
        uv = np.vstack([lod["leaves"].uv for lod in model.lods])
        inside = np.zeros(len(uv), dtype=bool)
        for u0, v0, u1, v1 in cells:
            inside |= (uv[:, 0] >= u0 - 1e-6) & (uv[:, 0] <= u1 + 1e-6) & (uv[:, 1] >= v0 - 1e-6) & (uv[:, 1] <= v1 + 1e-6)
        assert inside.all(), name
    with zipfile.ZipFile(io.BytesIO(treefx.model_bin(lib["pine"], tex))) as a, \
            zipfile.ZipFile(io.BytesIO(treefx.model_bin(lib["euc_tall"], tex))) as b:
        for n in tex:
            assert a.read(n) == b.read(n)


def test_rough_bark_variants_keep_their_base_shape(lib):
    for name, (base, _) in treefx.VARIANTS.items():
        if name in treefx.DECIDUOUS:
            continue  # the myrtle's and wattle's shapes under another name, for the season's colour alone
        for mine, theirs in zip(lib[name].lods, lib[base].lods):
            assert np.array_equal(mine["bark"].pos, theirs["bark"].pos)
            assert np.array_equal(mine["leaves"].pos, theirs["leaves"].pos)
            assert not np.array_equal(mine["bark"].uv, theirs["bark"].uv)


def test_new_species_stay_in_the_triangle_budget_and_the_pine_is_a_cone(lib):
    for name in ("euc_wet", "tea_tree", "myrtle", "pine"):
        tris = lib[name].triangles
        assert tris[0] <= 2200 and tris == sorted(tris, reverse=True), (name, tris)
    # The pine's needles spread less towards the top: a cone, not a ball.
    leaves = lib["pine"].lods[0]["leaves"].pos
    height = lib["pine"].box[0]
    r = np.hypot(leaves[:, 0], leaves[:, 2])
    low = r[(leaves[:, 1] > 0.2 * height) & (leaves[:, 1] < 0.4 * height)].mean()
    assert low > 2 * r[leaves[:, 1] > 0.75 * height].mean()


def test_models_suit_the_tree_height():
    names = list(treefx.KINDS)
    rng = np.random.default_rng(1)
    short = {names[i] for i in treefx.assign(np.full(500, 6.0), names, rng)}
    tall = {names[i] for i in treefx.assign(np.full(500, 30.0), names, rng)}
    assert short <= {"wattle", "euc_young"} and tall <= {"euc_tall", "euc_spread"}


def test_tree_list_lines():
    text = treefx.trees_txt(["euc_tall", "wattle"], np.array([1, 0]), np.array([[1.234, 5.0, -6.789], [10, 2, 3]]),
                            np.array([12.4, 300.0]), np.array([0.5, 1.25]), np.array([1.0, 0.9]))
    assert text.endswith("\r\n")
    lines = text[:-2].split("\r\n")
    # Only configuration and tree lines: CSP took a comment line for a model name and loaded no trees.
    assert all(line.startswith(("configure: ", "tree: ")) for line in lines)
    assert "configure: size variance = 1, 1" in lines
    assert "tree: wattle.bin; pos=1.23, 5.00, -6.79; angle = 12; size = 0.500; width = 1.000" in lines
    assert "tree: euc_tall.bin; pos=10.00, 2.00, 3.00; angle = 300; size = 1.250; width = 0.900" in lines


def test_ext_config_lists_the_trees():
    text = package.ext_config_ini(grass_materials=["grass", "terrain"], road_materials=["road"], version="t",
                                  tree_list="trees/trees.txt", tree_surfaces=["terrain", "grass"])
    assert "[TREES]\r\nLIST_0=trees/trees.txt\r\nSURFACE_MATERIALS=terrain, grass" in text
    assert "MESH_ADJUSTMENT" not in text
    bare = package.ext_config_ini(grass_materials=["grass"], road_materials=["road"], version="t")
    assert "TREES" not in bare


def _fold(counts: dict[str, int], heights: dict[str, float]):
    names = list(treefx.MODEL_NAMES)
    model = np.concatenate([np.full(n, names.index(m)) for m, n in counts.items()])
    height = np.concatenate([np.full(n, heights.get(m, 20.0)) for m, n in counts.items()])
    out, folded = treefx.fold_rare(model, height, names)
    return {m: int((out == names.index(m)).sum()) for m in names if (out == names.index(m)).any()}, folded


def test_a_rarely_drawn_model_folds_into_a_similar_one_that_stays():
    # Lady Wakehurst Drive's three rare models: 5 smooth gums of each outline go to the rough-barked outlines (no
    # smooth model stays), and 7 wattles to tea-tree. 123 young eucalypts are over 0.2% of 31,000, so they stay.
    left, folded = _fold({"euc_wet": 21_000, "myrtle": 4_900, "euc_tall_rough": 3_600, "tea_tree": 1_400,
                          "euc_spread_rough": 450, "euc_young": 123, "wattle": 7, "euc_spread": 5, "euc_tall": 5},
                         {"tea_tree": 6.0, "wattle": 6.0, "euc_young": 10.0, "euc_wet": 45.0})
    assert folded == {"euc_tall": "euc_tall_rough", "euc_spread": "euc_spread_rough", "wattle": "tea_tree"}
    assert left["euc_tall_rough"] == 3_605 and left["euc_spread_rough"] == 455 and left["tea_tree"] == 1_407
    assert len(left) == 6 and sum(left.values()) == 31_490


def test_folding_keeps_pines_scales_and_small_tracks_in_mind():
    # A pine never folds; a rare model whose only similar ones would scale its trees past the clip stays.
    left, folded = _fold({"euc_tall": 5_000, "wattle": 4_000, "pine": 3, "myrtle": 4}, {"myrtle": 25.0})
    assert folded == {} and left["pine"] == 3 and left["myrtle"] == 4  # 25 m myrtles as 7.5 m wattles: 3.3x
    # On a small track the floor applies: fewer than FOLD_MIN trees fold, FOLD_MIN don't.
    assert _fold({"euc_tall": 300, "euc_spread": treefx.FOLD_MIN - 1}, {})[1] == {"euc_spread": "euc_tall"}
    assert _fold({"euc_tall": 300, "euc_spread": treefx.FOLD_MIN}, {})[1] == {}
    # The same trees fold the same way every time.
    assert _fold({"euc_tall": 300, "euc_spread": 2, "euc_young": 2}, {}) == \
        _fold({"euc_tall": 300, "euc_spread": 2, "euc_young": 2}, {})


def _own(name: str) -> float:
    return treefx.KINDS[treefx.VARIANTS[name][0] if name in treefx.VARIANTS else name].height


def test_every_family_draws_its_made_up_heights_within_the_size_clip():
    # Made-up trees take their family's height range (species.HEIGHT_M); a band that hands one to a model it
    # sits at the 0.3 or 3x clip of draws it the wrong height (54% of Dalgarth's pines stood at 9 m).
    from mapcreator.core import species
    for family, (_, _, lo, hi) in species.HEIGHT_M.items():
        for h in np.linspace(lo, hi, 40):
            lower = -np.inf
            for upper, shares in treefx.FAMILY_BANDS[family]:
                if lower < h <= upper:
                    for name in shares:
                        assert treefx.SIZE_CLIP[0] <= h / _own(name) <= treefx.SIZE_CLIP[1], (family, h, name)
                lower = upper


def test_short_and_tall_crowns_get_a_model_of_their_size():
    names = list(treefx.MODEL_NAMES)
    rng = np.random.default_rng(2)

    def drawn(family: str, h: float) -> set[str]:
        return {names[i] for i in treefx.assign_families(np.full(50, h), np.full(50, family, dtype=object), names, rng)}

    assert drawn("pine", 6.0) == {"pine_young"} and drawn("pine", 25.0) == {"pine"}
    assert drawn("rainforest", 5.0) == {"wattle"} and drawn("rainforest", 25.0) == {"myrtle"}
    assert drawn("rainforest", 55.0) == drawn("blackwood", 50.0) == {"euc_wet"}  # emergent eucalypts
    assert drawn("snow_gum", 5.0) == {"euc_young"}
    assert drawn("willow", 5.0) == {"deciduous_small"} and drawn("willow", 14.0) == {"deciduous"}
    assert drawn("wet", 13.0) == {"euc_tall_rough"}


def test_tea_tree_is_dimmer_than_the_rest_at_night():
    def brightness(model: str) -> str:
        ini = treefx.tree_ini(7.0, 2.0, ["lod0.mesh"], model)
        return next(ln.split("=")[1] for ln in ini.splitlines() if ln.startswith("BRIGHTNESS"))

    assert brightness("tea_tree") == brightness("euc_wet") == "0.4"
    assert brightness("myrtle") == brightness("pine") == brightness("") == treefx.SHADING["BRIGHTNESS"] == "0.6"


def test_no_leaf_texture_has_red_edges_at_any_size():
    # In game leaves had red and pink edges close up: nearly clear pixels came back from shrinking as pure red.
    for name, dds in ({"leaves.dds": treefx.texture_files()["leaves.dds"]} | treefx.fern_textures()).items():
        head, w, h, at = bytearray(dds[:128]), *struct.unpack_from("<II", dds, 12)[::-1], 128
        while at < len(dds):
            size = ((w + 3) // 4) * ((h + 3) // 4) * 16
            struct.pack_into("<2I", head, 12, h, w)
            level = np.asarray(Image.open(io.BytesIO(bytes(head) + dds[at:at + size])).convert("RGBA")).astype(int)
            assert level[..., 0].max() < 170, (name, w)
            assert (level[..., 0] - level[..., 1]).max() < 60, (name, w)  # twigs and midribs are brown
            at, w, h = at + size, max(4, w // 2), max(4, h // 2)
