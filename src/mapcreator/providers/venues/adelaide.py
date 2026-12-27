"""What Adelaide's two circuits from 2027 have in common: one place with one pit lane, whose walls, gravel and three of
its corners are moved between the two events. `w4053959731.py` is the motorcycles' and `w4053959732.py` the Supercars'.

**Neither is built yet.** The South Australian government published the final design on 30 August 2026, for the
motorcycle Grand Prix and the Adelaide Grand Final from 2027. Work is due to run from December 2026 to about April
2027. The Supercars' lap up to 2026 is a different, shorter circuit: `w405395973.py`.

**From the map.** The lap and its width, the walls, the gravel, the sealed run-off, the pit lane, its wall and its
building, and the start line are traced from the Department for Infrastructure and Transport's "Circuit maps", which
draws them to scale and is under CC BY 4.0. We placed it on OpenStreetMap's streets, to a metre or two. The laps come
to 4.12 and 4.16 km; the department says 4.13.

**Our estimates.** The map doesn't say what the walls are made of, where the debris fences stand, or how the pit
building looks. Nor are the ground's new heights published: the lap lies on today's ground.
"""

from __future__ import annotations

SOURCE = 'Department for Infrastructure and Transport (South Australia), "Circuit maps", 30 August 2026'
MAP = {"source": SOURCE, "licence": "CC BY 4.0", "estimated": False}
ON_MAP = {"source": f"{SOURCE}; what it's made of is our estimate", "licence": "CC BY 4.0", "estimated": True}
OURS = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
NAMES = {"source": "supercars.com, 30 August 2026; the corners' places are the old Grand Prix circuit's",
         "licence": "none needed: a fact", "estimated": False}

PIT_LANE = 4053959733  # its way in both circuits' JOINS

PIT_WALL = [
    [138.6225614, -34.9303572], [138.622538, -34.9304547], [138.622711, -34.9328557], [138.6227627, -34.9331848],
    [138.6228145, -34.9339032]]
PIT_ENTRY_WALL = [
    [138.6230677, -34.9300831], [138.6227256, -34.9302031], [138.6226763, -34.9302324], [138.6226234, -34.9302772],
    [138.6225845, -34.9303214], [138.6225614, -34.9303572]]
GARAGES = [
    [138.6226849, -34.9303514], [138.6228919, -34.933225], [138.6228891, -34.9338997]]
PIT_BUILDINGS = {
    4053959734: [
        [138.6229282, -34.9305483], [138.6230554, -34.9323135], [138.622841, -34.9323235], [138.6227138, -34.9305582]],
    4053959735: [
        [138.6230605, -34.9323846], [138.6231077, -34.9330396], [138.6228933, -34.9330496], [138.6228461, -34.9323946]],
}
START_LINE = [
    [138.6226025, -34.9317391], [138.622458, -34.9317458]]


def facts(name: str, corners: dict[str, list[float]], outer: list, infield: list, gravel: list, sealed: list) -> dict:
    """One circuit's FACTS. `outer` and `infield` are its walls, and `gravel` and `sealed` the outlines between them."""
    return {
        "name": {"value": name, **MAP},
        "width": {"value_m": 13.0, **MAP},
        # The map has the start line here, and the finish line 59 m before it. The game has one line for both.
        "start_line": {"line": START_LINE, **MAP},
        "planned": {"value": True, **MAP},
        "barriers": [{"id": "outer", "kind": "concrete", "line": outer, **ON_MAP},
                     {"id": "infield", "kind": "concrete", "line": infield, **ON_MAP},
                     {"id": "pit_entry", "kind": "concrete", "line": PIT_ENTRY_WALL, **ON_MAP}],
        "barriers_complete": {"value": True, **MAP},
        "debris_fences": [{"line": outer, **OURS}, {"line": infield, **OURS}],
        "gravel_traps": [{"outline": p, **MAP} for p in gravel],
        "sealed_run_off": [{"outline": p, **MAP} for p in sealed],
        "pit_lane": {"ways": [PIT_LANE], **MAP},
        "pit_wall": {"line": PIT_WALL, **MAP},
        "pit_lane_outer_edge": {"line": GARAGES, **MAP},
        "pit_buildings": [{"way": k, "kind": "garages", "storeys": 2, "outline": xy, **ON_MAP}
                          for k, xy in PIT_BUILDINGS.items()],
        "corner_names": [{"name": k, "at": at, **NAMES} for k, at in corners.items()],
        # The roads of the circuit that was here before, which these replace.
        "other_links": {"built": False, **MAP},
    }
