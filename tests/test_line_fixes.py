import copy

import numpy as np
import pytest

from mapcreator.core.centreline import distance_to_polyline
from mapcreator.providers.osm import line_fixes, roads

FIX = line_fixes.Fix(7, ((2, 146.001, -41.0), (3, 146.002, -41.0), (4, 146.003, -41.0)),
                     ((146.0015, -41.0002), (146.0025, -41.0002)))


def _data(order=(1, 2, 3, 4, 5)):
    nodes = [{"type": "node", "id": i, "lon": 146.0 + (i - 1) / 1000, "lat": -41.0} for i in (1, 2, 3, 4, 5, 6)]
    return {"elements": nodes + [{"type": "way", "id": 7, "nodes": list(order), "tags": {"highway": "secondary"}},
                                 {"type": "way", "id": 8, "nodes": [5, 6], "tags": {"highway": "secondary"}}]}


def _way(data, way=7):
    at = {e["id"]: (e["lon"], e["lat"]) for e in data["elements"] if e["type"] == "node"}
    return [at[n] for w in data["elements"] if w["type"] == "way" and w["id"] == way for n in w["nodes"]]


def test_a_stretch_is_redrawn_between_its_ends():
    data = _data()
    before = copy.deepcopy(data)
    out = line_fixes.apply(data, (FIX,))
    assert _way(out) == [(146.0, -41.0), (146.001, -41.0), *FIX.line, (146.003, -41.0), (146.004, -41.0)]
    assert _way(out, 8) == _way(data, 8)
    assert data == before
    assert line_fixes.redrawn({e["id"]: e["nodes"] for e in out["elements"] if e["type"] == "way"}) == [7]


@pytest.mark.parametrize("change", ["moved", "added", "joined", "gone"])
def test_osms_own_change_wins(change):
    data = _data()
    if change == "moved":
        data["elements"][2]["lat"] += 1e-5
    elif change == "added":
        data["elements"][6]["nodes"].insert(2, 6)
    elif change == "joined":  # a road mapped since that meets the stretch
        data["elements"][7]["nodes"].append(3)
    else:
        del data["elements"][6]
    assert line_fixes.apply(data, (FIX,)) == data


@pytest.mark.parametrize("fix", line_fixes.FIXES, ids=lambda f: str(f.way))
def test_each_fix_is_a_line_from_one_end_to_the_other(fix):
    def metres(p):
        p = np.asarray(p, dtype=float)
        return np.column_stack([p[:, 0] * 111_320 * np.cos(np.radians(41.5)), p[:, 1] * 110_574])
    was, moved = metres([(lon, lat) for _, lon, lat in fix.was]), fix.moved()
    assert set(moved) <= {n for n, _, _ in fix.was}
    now = np.vstack([was[:0 if fix.was[0][0] in moved else 1], metres([p[-2:] for p in fix.line]),
                     was[len(was) - (fix.was[-1][0] not in moved):]])
    steps = np.hypot(*np.diff(now, axis=0).T)
    assert steps.min() > 0.5 and steps.max() < 30
    assert distance_to_polyline(now, was).max() < 25  # the same road


def test_the_attribution_names_the_redrawn_way():
    note = roads.selection_note({"index": "x.osm.pbf", "redrawn_ways": "7 9"}, build="b")
    assert "x.osm.pbf" in note and "way 7, 9 were redrawn" in note and "CC BY 4.0" in note
    assert "redrawn" not in roads.selection_note({"index": "x.osm.pbf"}, build="b")


MOVES = line_fixes.Fix(7, ((2, 146.001, -41.0), (3, 146.002, -41.0), (4, 146.003, -41.0), (5, 146.004, -41.0)),
                       ((146.0015, -41.0002), (3, 146.002, -41.0003), (146.0025, -41.0003), (5, 146.004, -41.0001)))


def test_a_node_the_line_names_moves_with_the_road():
    data = _data()
    data["elements"].append({"type": "way", "id": 9, "nodes": [3, 6], "tags": {"highway": "track"}})
    out = line_fixes.apply(data, (MOVES,))
    assert _way(out) == [(146.0, -41.0), (146.001, -41.0), *[p[-2:] for p in MOVES.line]]
    assert _way(out, 8)[0] == (146.004, -41.0001)  # the way that goes on from the stretch's end
    assert _way(out, 9)[0] == (146.002, -41.0003)
    assert next(w for w in out["elements"] if w["id"] == 7)["nodes"].count(3) == 1
    # Another answer for the same place agrees, and one where OSM has moved the node since keeps its place.
    gate = {"elements": [{"type": "node", "id": 3, "lon": 146.002, "lat": -41.0, "tags": {"barrier": "gate"}}]}
    assert line_fixes.follow(gate, (MOVES,))["elements"][0]["lat"] == -41.0003
    gate["elements"][0]["lat"] = -41.0001
    assert line_fixes.follow(gate, (MOVES,)) == gate
