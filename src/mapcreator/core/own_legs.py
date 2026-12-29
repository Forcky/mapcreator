"""Where a route runs back beside itself: down one side of a divided road and up the other, a narrow median between.

The route stage refuses two legs within 5 m of each other for over 10 m (`route_stage.alongside`). Other legs side by
side are two carriageways, but each is built to its class's width, not to what's there: in Perth (Dec 2026) two of them
6.7 m apart were drawn 8.3 m kerb to kerb, so each one's kerb stood on the other's road for 80 m, and an AI car's line
met one. So along such a stretch the road stops short of half way to the other leg (`narrowed`), it has no kerb or
footpath on that side unless there's room for one (`no_kerb`), and its verge, a bridge's skirt, its guard rails and its
roadside furniture stop half way too (`mesh.build_ribbon`'s `leg_l`, `leg_r`; `barrier_beyond`). Where legs cross or
meet at an angle, neither has a kerb across the other's road (`met`).

A hairpin's two legs are the same where they run close together, however far one is above the other: on the Furka Pass
(Dec 2026) they were 6.9 m apart and 5.2 m in height, and the bank down from the upper one's verge lay over the lower one's
lane, up to 3.9 m high. Kept to its half, it's a steep face between them. A leg on a bridge over the other, or in a tunnel
under it, is another matter (`half_way`'s `grounded`).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label, maximum_filter1d
from scipy.spatial import cKDTree

from mapcreator.core import circuit
from mapcreator.core import section as sec

# The other leg is at least this much further along: a hairpin's two legs aren't this (as `route_stage.ALONGSIDE_GAP_M`).
GAP_M = 30.0
# It runs within about 35 degrees of this one's line, either way, and at about its height: not a road crossing over.
PARALLEL_COS = 0.8
LEVEL_M = 2.5
# Legs that come nearer than this meet or cross. That isn't a median, and it's left as it is. The route stage lets two
# legs within 5 m of each other through for up to 10 m (`ALONGSIDE_RUN_M`): on a street in Ballarat (Dec 2026) they came
# to 4.85 m, and one's grass lay on the other's lane for 70 m.
MEET_M = 3.5
NOSE_M = 0.3  # from the road's edge to half way, at least
KERB_ROOM_M = 2.5  # from the road's edge to half way, for a kerb and the least footpath and ground behind it
MEET_ROOM_M = 1.0  # a kerb ends this far short of the road of a leg that crosses this one (`met`)
BARRIER_CLEAR_M = 0.1  # a barrier's line stops this short of half way: the other leg's own stands as far the other side


def half_way(s: np.ndarray, xy: np.ndarray, heading: np.ndarray, z: np.ndarray, within_m: float, *,
             closed: bool = False, grounded: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per side ("L", "R") and station, half the distance to another leg of the route beside it, where that's within
    `within_m`; inf elsewhere. `closed`: a circuit, whose last station is its first. `grounded`: the stations that stand on
    the ground, on no bridge and in no tunnel: two of those are beside each other at any height, others within LEVEL_M."""
    s, xy, z = np.asarray(s, float), np.asarray(xy, float), np.asarray(z, float)
    out = {"L": np.full(len(s), np.inf), "R": np.full(len(s), np.inf)}
    pairs = cKDTree(xy).query_pairs(2 * within_m, output_type="ndarray")
    if not len(pairs):
        return out
    i, j = np.vstack([pairs, pairs[:, ::-1]]).T
    length = float(s[-1] - s[0])
    d = np.hypot(*(xy[j] - xy[i]).T)
    way = np.column_stack([np.cos(heading), np.sin(heading)])
    level = np.abs(z[i] - z[j]) <= LEVEL_M
    if grounded is not None:
        level |= np.asarray(grounded, bool)[i] & np.asarray(grounded, bool)[j]
    other = ((circuit.gap(s[i], s[j], length, closed) >= np.maximum(GAP_M, 2 * d)) & level
             & (np.abs((way[i] * way[j]).sum(axis=1)) >= PARALLEL_COS))
    i, j, d = i[other], j[other], d[other]
    to = xy[j] - xy[i]
    left = way[i, 0] * to[:, 1] - way[i, 1] * to[:, 0] > 0
    for side, on in (("L", left), ("R", ~left)):
        np.minimum.at(out[side], i[on], d[on] / 2)
        runs, count = label(np.isfinite(out[side]))
        for k in range(1, count + 1):
            if out[side][runs == k].min() < MEET_M / 2:
                out[side][runs == k] = np.inf
    return out


def met(s: np.ndarray, xy: np.ndarray, heading: np.ndarray, z: np.ndarray, half: np.ndarray, *,
        closed: bool = False) -> np.ndarray:
    """The stations where the road reaches another leg of the route that crosses or meets it, level with it: no kerb runs
    along there, since it would stand across the other leg's road. `half`: the road's half width to a kerb's foot. A
    route in Brisbane (Dec 2026) finished at a junction it had already driven through, with its last kerb 1.2 m from an
    AI car's line, and was refused at its last check."""
    s, xy, z, half = (np.asarray(a, float) for a in (s, xy, z, half))
    out = np.zeros(len(s), bool)
    pairs = cKDTree(xy).query_pairs(2 * float(half.max()) + MEET_ROOM_M, output_type="ndarray")
    if len(pairs):
        i, j = pairs.T
        d = np.hypot(*(xy[j] - xy[i]).T)
        across = ((circuit.gap(s[i], s[j], float(s[-1] - s[0]), closed) >= np.maximum(GAP_M, 2 * d))
                  & (d <= half[i] + half[j] + MEET_ROOM_M) & (np.abs(z[i] - z[j]) <= LEVEL_M)
                  & (np.abs(np.cos(heading[i] - heading[j])) < PARALLEL_COS))
        out[pairs[across].ravel()] = True
    return out


def no_kerb(half: np.ndarray, to_half_way: np.ndarray) -> np.ndarray:
    """The stations with no room for a kerb and footpath between the road's edge and half way to the other leg."""
    return np.asarray(to_half_way) < np.asarray(half) + KERB_ROOM_M


def barrier_beyond(half: np.ndarray, to_half_way: np.ndarray, beyond: np.ndarray | float) -> np.ndarray:
    """How far past the road's edge a guard rail, a guide post or a sign stands: `beyond`, but never past half way to the
    other leg. The verge is narrower there than its usual distance, which would put it on the other leg's road."""
    room = np.maximum(np.asarray(to_half_way, float) - np.asarray(half, float) - BARRIER_CLEAR_M, BARRIER_CLEAR_M)
    return np.minimum(beyond, room)


def narrowed(half: np.ndarray, to_half_way: np.ndarray, step: float, ease_m: float = sec.WIDTH_EASE_M) -> np.ndarray:
    """The road's half width on one side, stopping NOSE_M short of half way to the other leg, eased in and out."""
    half = np.asarray(half, float)
    over = np.maximum(half - (np.asarray(to_half_way) - NOSE_M), 0.0)
    if not over.any():
        return half
    size = max(int(round(ease_m / step)), 1) | 1
    # The mean over a window of the most within the same window is never less than what's wanted at its middle.
    return half - sec.eased(np.arange(len(half)) * step, maximum_filter1d(over, size, mode="nearest"), size * step)
