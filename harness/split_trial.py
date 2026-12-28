"""Which timing gates give split times on a road with two ends? (development only, for one test)

    python harness/split_trial.py names FILE.kn5                 the AC_ objects a model has
    python harness/split_trial.py make TRACK_FOLDER LAYOUT OUT   copies of a built track with AC_TIME gates added
    python harness/split_trial.py read times_<session>           what a session's log says (`csp_app/mc_times`)

`make` writes three copies of the track beside each other in OUT, each with only that layout, and the start and finish gates
it had. They differ in what's added:

    <id>_sa   AC_TIME_0 at the start gate, AC_TIME_1 and AC_TIME_2 a third and two thirds of the way to the finish
    <id>_sb   the same without AC_TIME_0
    <id>_sc   AC_TIME_0, 1 and 2 at 25, 50 and 75% of the AI line, and RALLY_STAGE_READY=1 in surfaces.ini
"""

from __future__ import annotations

import json
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np

from mapcreator.core import ai_line, kn5

OUTSIDE_EDGE_M = 0.5


def objects(path: Path) -> dict[str, np.ndarray]:
    return {n["name"]: n["matrix"] for n in kn5.read(path)["nodes"] if n["class"] == 1 and n["name"].startswith("AC_")}


def with_dummies(data: bytes, root: str, children: int, dummies: list[kn5.Kn5Dummy]) -> bytes:
    """The model with more childless dummies under its root: they go last in the file, and the root counts them."""
    head = struct.pack("<ii", 1, len(root)) + root.encode() + struct.pack("<i", children)
    at = data.rindex(head) + len(head) - 4
    out = data[:at] + struct.pack("<i", children + len(dummies)) + data[at + 4:]
    for d in dummies:
        out += (struct.pack("<ii", 1, len(d.name)) + d.name.encode() + struct.pack("<iB", 0, 1)
                + np.asarray(d.matrix, "<f4").tobytes())
    return out


def gate(line: ai_line.AiLine, k: int, name: str) -> list[kn5.Kn5Dummy]:
    """A gate across the road at the AI line's point `k`, a little past either edge as the file gives them."""
    ahead = line.pos[min(k + 1, len(line.pos) - 1)] - line.pos[max(k - 1, 0)]
    ahead = ahead / np.linalg.norm(ahead[[0, 2]])
    left = np.array([ahead[2], 0.0, -ahead[0]])
    forward = [float(ahead[0]), 0.0, float(ahead[2])]
    return [kn5.Kn5Dummy(f"{name}_{side}", kn5.dummy_matrix(
                line.pos[k] + sign * left * (line.extra[k, field] + OUTSIDE_EDGE_M), forward))
            for side, sign, field in (("L", 1, 5), ("R", -1, 6))]


def make(track: Path, layout: str, out: Path) -> None:
    models = (track / f"models_{layout}.ini").read_text(encoding="utf-8")
    model = next(m for m in re.findall(r"FILE=(\S+)", models) if m.endswith(f"_{layout}.kn5"))
    line = ai_line.read(track / layout / "ai" / "fast_lane.ai")
    found = objects(track / model)
    middle = {g: (found[f"AC_AB_{g}_L"][3, :3] + found[f"AC_AB_{g}_R"][3, :3]) / 2 for g in ("START", "FINISH")}
    first, last = (int(np.linalg.norm(line.pos - p, axis=1).argmin()) for p in middle.values())
    # Which side is the left: as the start gate has it.
    probe = {d.name[-1]: np.asarray(d.matrix)[3, :3] for d in gate(line, first, "X")}
    start_l = found["AC_AB_START_L"][3, :3]
    if np.linalg.norm(probe["L"] - start_l) > np.linalg.norm(probe["R"] - start_l):
        raise SystemExit("left and right are the wrong way round")
    data = (track / model).read_bytes()
    root = kn5.read(track / model)["nodes"][0]
    thirds = [first, first + (last - first) // 3, first + 2 * (last - first) // 3]
    quarters = [int(np.abs(line.length - share * line.length[-1]).argmin()) for share in (0.25, 0.5, 0.75)]
    gates = {"sa": dict(enumerate(thirds)), "sb": {1: thirds[1], 2: thirds[2]}, "sc": dict(enumerate(quarters))}
    for tag, places in gates.items():
        to = out / f"{track.name}_{tag}"
        shutil.copytree(track, to, dirs_exist_ok=True)
        for other in to.glob("models_*.ini"):  # only the layout tried
            other_layout = other.stem.removeprefix("models_")
            if other_layout != layout:
                other.unlink()
                shutil.rmtree(to / other_layout, ignore_errors=True)
                shutil.rmtree(to / "ui" / other_layout, ignore_errors=True)
        added = [d for n, k in places.items() for d in gate(line, k, f"AC_TIME_{n}")]
        (to / model).write_bytes(with_dummies(data, root["name"], root["children"], added))
        ui = to / "ui" / layout / "ui_track.json"
        doc = json.loads(ui.read_text(encoding="utf-8"))
        doc["name"] = f"{doc['name']} {tag}"
        ui.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        if tag == "sc":
            surfaces = to / layout / "data" / "surfaces.ini"
            surfaces.write_text(surfaces.read_text(encoding="utf-8") + "\n[_EXTENSION]\nRALLY_STAGE_READY=1\n", encoding="utf-8")
        print(to.name, {n: f"{line.length[k]:.0f} m" for n, k in places.items()}, sorted(objects(to / model))[:12])


def read(session: str) -> None:
    """Every change of each car's laps, sector or splits and every time its clock went back, and every 20 s between."""
    path = Path(session)
    rows = [json.loads(x) for p in sorted(path.parent.glob(path.name + "_*.jsonl")) for x in p.read_text(encoding="utf-8").splitlines()]
    sims = [r for r in rows if "sim" in r]
    print("sim, first and last:", json.dumps(sims[0]["sim"]), json.dumps(sims[-1]["sim"]))
    cars = sorted({r["car"] for r in rows if "car" in r})
    print("fields the first car has:", [k for k in rows[1] if k not in ("t", "car", "why", "before", "x", "y", "z")])
    for car in cars:
        print(f"-- car {car}")
        shown, running = -99.0, False
        for r in (r for r in rows if r.get("car") == car):
            starts = bool(r.get("lapTimeMs")) and not running
            running = bool(r.get("lapTimeMs"))
            if r.get("why") or starts or r["t"] - shown >= 20:
                shown = r["t"]
                print(f"{r['t']:7.2f} {'starts' if starts else r.get('why') or ''}", {k: v for k, v in r.items() if k not in ("t", "car", "why")})


if __name__ == "__main__":
    if sys.argv[1] == "read":
        read(sys.argv[2])
    elif sys.argv[1] == "names":
        for name, m in sorted(objects(Path(sys.argv[2])).items()):
            print(name, m[3, :3].round(1).tolist())
    else:
        make(Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]))
