"""How AC's AI took every bend of the races logged by mc_watch, against what `ai_line.bend_paces` reckons there.

    python harness/bend_report.py FOLDER [--bends 25]

FOLDER holds one subfolder per build, each with that build's `fast_lane.ai`, its `ai_hints.ini` and any number of
race logs, at any depth below it (`races` says which formats it reads). For each build it prints every dropout and the bends the cars ran
widest in; then, over all of them, how the speed in a bend compares with the line's corner speed, sqrt(0.9 g R):
by radius, by grade, by crest, by the hint written there and by whether another car was near. It reads files only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mapcreator.core import ai_line  # noqa: E402

BEND_M = 250.0  # a bend: the line's radius up to this
JOIN_M = 15.0  # bends of the same hand closer than this are one
NEAR_M = 15.0  # another car this close counts as near
CAR_HALF_M = 0.85
RUNNING_S = 15.0  # a car that was still getting further this long before the log ended is running, not out


def hint_at(ini: Path, n: np.ndarray) -> np.ndarray:
    """The pace written at each fraction `n` of the line, 1 where there's none."""
    out = np.ones(len(n))
    text = ini.read_text(encoding="ascii", errors="ignore") if ini.exists() else ""
    for block in re.split(r"\[HINT_\d+\]", text)[1:]:
        v = {k: float(x) for k, x in re.findall(r"(START|END|VALUE)\s*=\s*([-\d.]+)", block.split("[")[0])}
        on = (n >= v["START"]) & (n <= v["END"])
        out[on] = np.minimum(out[on], v["VALUE"])
    return out


@dataclass
class Race:
    name: str
    t: np.ndarray  # (samples,)
    xz: np.ndarray  # (samples, cars, 2)
    kmh: np.ndarray  # (samples, cars)
    laps: np.ndarray


def _pivot(name: str, rows: np.ndarray, every: float = 0.2) -> Race:
    """Rows of (t, car, x, z, km/h, laps) as arrays by time and car, at most one sample each `every` seconds: at the
    times of car 1 where there is one (car 0 may be logged oftener), each car read at its own nearest sample."""
    cars = np.unique(rows[:, 1])
    clock = np.sort(rows[rows[:, 1] == cars[min(1, len(cars) - 1)], 0])
    keep, last = [], -1e9
    for x in clock:
        if x - last >= every - 1e-3:
            keep.append(x)
            last = x
    t = np.array(keep)
    out = []
    for c in cars:
        r = rows[rows[:, 1] == c]
        r = r[np.argsort(r[:, 0], kind="stable")]
        k = np.clip(np.searchsorted(r[:, 0], t), 1, max(len(r) - 1, 1))
        k = np.where(np.abs(r[k - 1, 0] - t) < np.abs(r[np.minimum(k, len(r) - 1), 0] - t), k - 1, np.minimum(k, len(r) - 1))
        out.append(r[k])
    a = np.stack(out, axis=1)
    return Race(name, t, a[:, :, 2:4], a[:, :, 4], a[:, :, 5])


def races(folder: Path) -> list[Race]:
    """Every race logged under `folder`, in four formats: mc_watch's own (json, "samples"); rows with their columns
    named (json, "cols" and "rows"); and two without a header, a folder of csv files a race: `all_*.csv` (t, car, x,
    y, z, km/h, spline, laps, ...) and `log_*.csv` (t, car, x, y, z, vertical speed, km/h, three accelerations,
    spline, laps, ...)."""
    out = []
    for p in sorted(folder.rglob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict) and d.get("samples"):
            n = max(len(x["cars"]) for x in d["samples"])
            s = [x for x in d["samples"] if len(x["cars"]) == n]
            out.append(Race(p.name, np.array([x["t"] for x in s]),
                            np.array([[(c["pos"][0], c["pos"][2]) for c in x["cars"]] for x in s], dtype=float),
                            np.array([[c["kmh"] for c in x["cars"]] for x in s], dtype=float),
                            np.array([[c.get("laps") or 0 for c in x["cars"]] for x in s])))
        elif isinstance(d, dict) and d.get("rows") and "cols" in d:
            k = [d["cols"].index(c) for c in ("t", "car", "x", "z", "kmh", "laps")]
            out.append(_pivot(p.name, np.array([[r[j] or 0 for j in k] for r in d["rows"]], dtype=float)))
    for pattern, cols in (("all_*.csv", (0, 1, 2, 4, 5, 7)), ("log_*.csv", (0, 1, 2, 4, 6, 11))):
        for parent in sorted({p.parent for p in folder.rglob(pattern)}):
            rows = [np.loadtxt(p, delimiter=",", usecols=cols, ndmin=2) for p in sorted(parent.glob(pattern))
                    if p.stat().st_size]
            if rows:
                out.append(_pivot(parent.name, np.concatenate(rows)))
    return out


class Build:
    def __init__(self, folder: Path):
        self.name = folder.name
        line = ai_line.read(next(folder.rglob("fast_lane.ai")))
        self.model = m = ai_line.bend_paces(line)
        self.s = s = m["s"]
        self.xz = np.column_stack([np.interp(s, line.length, line.pos[:, k]) for k in (0, 2)])
        self.tree = cKDTree(self.xz)
        t = np.gradient(self.xz, axis=0)
        self.t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        # The turn's sign in the same sense as `lateral`, whatever the axes' handedness.
        k = np.gradient(self.t, axis=0)
        w = np.ones(9) / 9
        self.hand = np.sign(np.convolve(self.t[:, 0] * k[:, 1] - self.t[:, 1] * k[:, 0], w, "same"))
        left = np.interp(s, line.length, line.extra[:, 8]) > 0
        self.room = np.where(left, np.interp(s, line.length, line.extra[:, 6]), np.interp(s, line.length, line.extra[:, 5]))
        self.grade = np.interp(s, line.length, line.extra[:, 17])
        ini = next(folder.rglob("ai_hints.ini"), folder / "none")
        self.hint = hint_at(ini, s / s[-1])
        self.races = races(folder)
        r = m["radius"]
        bend = np.r_[False, (r <= BEND_M) & (s < s[-1] - 400), False].astype(np.int8)
        runs = [list(x) for x in zip(np.flatnonzero(np.diff(bend) == 1), np.flatnonzero(np.diff(bend) == -1))]
        joined: list[list[int]] = []
        for a, b in runs:
            if joined and a - joined[-1][1] < JOIN_M and self.hand[a] == self.hand[joined[-1][1] - 1]:
                joined[-1][1] = b
            else:
                joined.append([a, b])
        self.bends = [(a, b) for a, b in joined if b - a >= 10]
        self.passes = [[] for _ in self.bends]  # (outside offset, room there, top q, near, dropped)
        self.samples: list[tuple] = []
        self.trace: list[tuple] = []  # (metre of the line, km/h, nearest car, metres off the line)
        self.lines: list[str] = []

    def read(self, race: Race) -> None:
        t, pos, kmh, laps = race.t, race.xz, race.kmh, race.laps
        n = pos.shape[1]
        _, at = self.tree.query(pos.reshape(-1, 2))
        at = at.reshape(len(t), n)
        v = pos - self.xz[at]
        lat = self.t[at][..., 0] * v[..., 1] - self.t[at][..., 1] * v[..., 0]
        outside = -lat * self.hand[at]
        gap = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
        gap[:, np.arange(n), np.arange(n)] = np.inf
        near = gap.min(axis=2) if n > 1 else np.full(kmh.shape, np.inf)
        out = []
        for c in range(n):
            moving = np.flatnonzero(kmh[:, c] > 5)
            if not len(moving):
                continue
            done = np.flatnonzero(laps[:, c] > 0)
            along = self.s[at[:, c]].copy()
            if along[moving[0]] > 0.6 * self.s[-1]:  # a circuit's grid, before the line
                first = np.flatnonzero(along < 0.5 * self.s[-1])
                along[:first[0] if len(first) else None] -= self.s[-1]
            far = int(done[0]) if len(done) else int(np.argmax(along))
            finished = bool(len(done)) or self.s[at[far, c]] > self.s[-1] - 400
            stop = None
            if not finished and t[-1] - t[far] > RUNNING_S:
                on = np.flatnonzero((np.abs(lat[:far + 1, c]) < self.room[at[:far + 1, c]] + 0.5) & (kmh[:far + 1, c] > 20))
                k = int(on[-1]) if len(on) else far
                stop = self.s[at[k, c]]
                i = at[k, c]
                out.append(f"    car {c} dropped at {stop:.0f} m: R {self.model['radius'][i]:.0f}, grade {self.grade[i] * 100:.1f}%, "
                           f"{kmh[k, c]:.0f} km/h (corner speed {self.corner(i):.0f}), nearest car {near[k, c]:.0f} m; "
                           f"rest {lat[far, c]:+.1f} m off the line at {self.s[at[far, c]]:.0f} m")
            use = np.arange(moving[0], far + 1)
            ix = at[use, c]
            for b, (i0, i1) in enumerate(self.bends):
                k = use[(ix >= i0) & (ix < i1 + 20)]
                if not len(k):
                    continue
                w = k[np.argmax(outside[k, c] - self.room[at[k, c]])]
                q = max(kmh[k, c] / np.array([self.corner(j) for j in at[k, c]]))
                dropped = stop is not None and self.s[i0] - 10 <= stop <= self.s[min(i1 + 30, len(self.s) - 1)]
                self.passes[b].append((outside[w, c] - self.room[at[w, c]], q, near[k, c].min() < NEAR_M, dropped))
            self.trace += zip(at[use, c].tolist(), kmh[use, c].tolist(), near[use, c].tolist(), lat[use, c].tolist())
            for k in use:
                i = at[k, c]
                if self.model["radius"][i] <= BEND_M and abs(lat[k, c]) < 3:
                    self.samples.append((self.model["radius"][i], self.grade[i], self.model["crest"][i], self.hint[i],
                                         kmh[k, c] / self.corner(i), near[k, c],
                                         kmh[k, c] / (self.model["speed"][i] * 3.6)))
        ends = sum("dropped" in x for x in out)
        self.lines.append(f"  {race.name}: {n} cars, {t[-1]:.0f} s, {len(t)} samples, {ends} dropped")
        self.lines += out

    def corner(self, i: int) -> float:
        return float(np.sqrt(0.9 * 9.81 * self.model["radius"][i]) * 3.6)

    def report(self, most: int) -> None:
        m = self.model
        print(f"\n== {self.name}: {self.s[-1]:.0f} m, {len(self.bends)} bends, "
              f"hints {sorted(set(np.round(self.hint[self.s < self.s[-1] - 400], 2).tolist()))}")
        print("\n".join(self.lines))
        rows = []
        for (i0, i1), p in zip(self.bends, self.passes):
            if not p:
                continue
            a = np.array([x[0] for x in p]) + CAR_HALF_M
            j = i0 + int(np.argmin(m["radius"][i0:i1]))
            pace = float(m["pace"][i0:i1].min())
            low = float(np.sum(1 / m["car"][i0:i1][m["pace"][i0:i1] < 0.95])) if pace < 0.95 else 0.0
            crest = float(m["crest"][max(i0 - 40, 0):i1].max())
            rows.append((a.max(), f"    {self.s[i0]:6.0f}-{self.s[i1 - 1]:<6.0f} R{m['radius'][j]:4.0f} grade {self.grade[i0:i1].mean() * 100:5.1f}% "
                         f"crest {1 / crest if crest > 1e-4 else 9999:5.0f} room {self.room[i0:i1].min():3.1f} model pace {pace:.2f} for {low:.1f} s "
                         f"hint {self.hint[i0:i1].min():.2f} | {len(p)} passes, wheels past the edge {np.mean(a > 0) * 100:3.0f}%, over 1 m "
                         f"{np.mean(a > 1) * 100:3.0f}%, worst {a.max():+.1f} m, dropped {sum(x[3] for x in p)}, top speed/corner "
                         f"{np.median([x[1] for x in p]):.2f}"))
        print(f"  widest bends (m the outer wheels went past the outside edge):")
        for _, text in sorted(rows, key=lambda x: -x[0])[:most]:
            print(text)


def table(title: str, keys: np.ndarray, edges: list[float], x: np.ndarray) -> None:
    print(f"  by {title}:")
    for a, b in zip(edges[:-1], edges[1:]):
        on = (keys >= a) & (keys < b)
        if on.sum() >= 10:
            q = np.percentile(x[on, 4], [10, 50, 90])
            print(f"    {a:g} to {b:g}: n {on.sum()}, speed/corner speed 10% {q[0]:.2f}, median {q[1]:.2f}, 90% {q[2]:.2f}; "
                  f"speed/profile median {np.median(x[on, 6]):.2f}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--bends", type=int, default=25)
    args = p.parse_args()
    every, bends = [], []
    for folder in sorted(x for x in args.folder.iterdir() if x.is_dir()):
        try:
            build = Build(folder)
            for log in build.races:
                build.read(log)
        except (StopIteration, ValueError, KeyError, IndexError) as err:
            print(f"\n== {folder.name}: skipped ({type(err).__name__}: {err})")
            continue
        build.report(args.bends)
        every += build.samples
        m = build.model
        for (i0, i1), ps in zip(build.bends, build.passes):
            for x in ps:
                bends.append((float(m["pace"][i0:i1].min()), float(build.hint[i0:i1].min()), x[0] + CAR_HALF_M, x[3], x[2]))
    if not every:
        print("no races found")
        return 1
    x = np.array(every, dtype=float)
    # Where the AI is at its corner speed: the profile is at it too (not still braking or speeding up to it).
    held = np.isclose(x[:, 4] / np.maximum(x[:, 6], 1e-9), 1.0, atol=0.03)
    print(f"\n== all: {len(x)} samples in bends, {held.sum()} where the profile is at the corner speed; the tables are of those")
    x = x[held]
    plain = x[:, 3] >= 0.995
    print(" no hint:")
    y = x[plain]
    table("line radius, m", y[:, 0], [0, 30, 50, 80, 120, 180, 250], y)
    table("grade (- is down)", y[:, 1], [-0.3, -0.08, -0.05, -0.02, 0.02, 0.05, 0.3], y)
    table("crest, 1/m (0.002 is 500 m)", y[:, 2], [0, 0.0005, 0.001, 0.002, 0.004, 0.1], y)
    table("nearest car, m", y[:, 5], [0, 8, 15, 30, 60, 1e9], y)
    print(" with hints:")
    table("hint", x[:, 3], [0.05, 0.6, 0.66, 0.72, 0.78, 0.84, 0.9, 0.95, 0.995, 1.01], x)
    b = np.array(bends, dtype=float)
    print("passes through a bend, by the model's pace there:")
    for lo, hi in ((0, 0.7), (0.7, 0.8), (0.8, 0.85), (0.85, 0.9), (0.9, 0.93), (0.93, 0.96), (0.96, 0.999), (0.999, 1.1)):
        for what, on in (("no hint", b[:, 1] >= 0.995), ("hinted", b[:, 1] < 0.995)):
            y = b[on & (b[:, 0] >= lo) & (b[:, 0] < hi)]
            if len(y):
                print(f"  {lo:g}-{hi:g} {what}: {len(y)} passes, past the edge {np.mean(y[:, 2] > 0) * 100:.1f}%, over 1 m "
                      f"{np.mean(y[:, 2] > 1) * 100:.1f}%, dropped {int(y[:, 3].sum())} (near another car {int((y[:, 3] * y[:, 4]).sum())})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
