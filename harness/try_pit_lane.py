"""Trial tool: a pit lane line for a built circuit, to see whether the AI then leaves its boxes in practice.

    python harness/try_pit_lane.py <track folder> <layout>                      list the boxes against the AI line
    python harness/try_pit_lane.py <track folder> <layout> --write line|edge|boxes   and write ai/pit_lane.ai
    python harness/try_pit_lane.py <track folder> <layout> --remove

A tutorial's author says cars need `pit_lane.ai` to find their way out of AC_PIT_n, and that a race from AC_START_n
works without it (assettocorsamods.net, "Build your first track", page 14). The line runs with the AI line from
LEAD_M before the first box to TAIL_M after the last, moved sideways between the two:

    line   not at all
    edge   to 1.5 m inside the road's edge, on the side with most boxes
    boxes  through that side's boxes
"""

import argparse
import re
from pathlib import Path

import numpy as np

from mapcreator.core import ai_line, kn5

LEAD_M, TAIL_M, MERGE_M = 60.0, 100.0, 40.0
PIT_SPEED = 80 / 3.6


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("track", type=Path)
    p.add_argument("layout")
    p.add_argument("--write", choices=("line", "edge", "boxes"))
    p.add_argument("--remove", action="store_true")
    a = p.parse_args()
    ai = a.track / a.layout / "ai"
    if a.remove:
        (ai / "pit_lane.ai").unlink(missing_ok=True)
        return
    line = ai_line.read(ai / "fast_lane.ai")
    model = kn5.read(a.track / f"{a.track.name}_{a.layout}.kn5")
    boxes = {int(n["name"][7:]): n["matrix"] for n in model["nodes"]
             if n["class"] == 1 and re.fullmatch(r"AC_PIT_\d+", n["name"])}
    xz, n = line.pos[:, [0, 2]], len(line.pos)
    way = np.roll(xz, -1, axis=0) - np.roll(xz, 1, axis=0)
    way /= np.hypot(*way.T)[:, None]
    left = np.column_stack([way[:, 1], -way[:, 0]])  # x east, z south
    lap = line.lap
    rows = {}
    print("box  along(m)  from line(m, + left)  past edge(m)  turned(deg, + left)  slope(%)  line's radius(m)")
    for k, m in sorted(boxes.items()):
        at, nose = m[3, [0, 2]], m[2, [0, 2]] / np.hypot(*m[2, [0, 2]])
        i = int(np.argmin(np.hypot(*(xz - at).T)))
        off = float((at - xz[i]) @ left[i])
        along = (line.length[i] + float((at - xz[i]) @ way[i]) + lap / 2) % lap - lap / 2
        past = off - line.extra[i, 5] if off > 0 else -off - line.extra[i, 6]
        turned = np.degrees(np.arctan2(nose @ left[i], nose @ way[i]))
        rows[k] = (along, off)
        print(f"{k:3d} {along:9.1f} {off:15.2f} {past:15.2f} {turned:15.1f} {100 * line.extra[i, 17]:15.1f}"
              f" {line.extra[i, 4]:14.0f}")
    if a.write is None:
        return
    side = 1.0 if sum(np.sign(off) for _, off in rows.values()) >= 0 else -1.0
    chosen = sorted((s, off) for s, off in rows.values() if off * side > 0 or a.write != "boxes")
    first, last = chosen[0][0], chosen[-1][0]
    s = np.arange(first - LEAD_M, last + TAIL_M, float(np.median(np.diff(line.length))))
    at_line = np.append(line.length, lap)
    wrapped = np.mod(s, lap)

    def read(v: np.ndarray) -> np.ndarray:
        return np.interp(wrapped, at_line, np.append(v, v[0]))

    if a.write == "line":
        move = np.zeros(len(s))
    elif a.write == "edge":
        move = side * (read(line.extra[:, 5 if side > 0 else 6]) - 1.5)
    else:
        move = np.interp(s, [c[0] for c in chosen], [c[1] for c in chosen])
    ease = np.clip(np.minimum((s - s[0]) / MERGE_M, (s[-1] - s) / MERGE_M), 0.0, 1.0)
    move *= ease * ease * (3 - 2 * ease)
    pos = np.column_stack([read(line.pos[:, k]) for k in range(3)])
    pos[:, [0, 2]] += move[:, None] * np.column_stack([read(left[:, k]) for k in range(2)])
    seg = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    fwd = np.gradient(pos, axis=0)
    fwd /= np.linalg.norm(fwd, axis=1, keepdims=True)
    extra = np.column_stack([read(line.extra[:, k]) for k in range(ai_line.EXTRA_FIELDS)])
    extra[:, 0] = np.minimum(extra[:, 0], PIT_SPEED)
    extra[:, 2] = 0.0
    extra[:, 5] = np.maximum(extra[:, 5] - move, 2.5)  # off the road, room for a car on the pit lane's own line
    extra[:, 6] = np.maximum(extra[:, 6] + move, 2.5)
    extra[:, 12] = np.append(seg, seg[-1])
    extra[:, 13:16] = fwd
    ai_line.write(ai / "pit_lane.ai", ai_line.AiLine(pos=pos, length=np.concatenate([[0.0], np.cumsum(seg)]),
                                                     extra=extra))
    print(f"pit_lane.ai: {len(s)} points, {s[0]:.0f} to {s[-1]:.0f} m along the AI line, "
          f"{'left' if side > 0 else 'right'} side, moved up to {np.abs(move).max():.1f} m")


if __name__ == "__main__":
    main()
