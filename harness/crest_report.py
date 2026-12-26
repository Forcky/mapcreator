"""TEMPORARY, not for merging: what AC's AI plans and what its cars manage, from a zip made by pack_races.py.

    python harness/crest_report.py races.zip > report.txt

Reads the zip only and writes text only. Needs this repository's Python environment (numpy, scipy), a few minutes and
about 2 GB of memory. For each line raced it takes the median speed of the cars with nobody within 20 m ahead or 9 m
around, then compares today's reckoning (`ai_line.bend_paces`) and others with it.
"""
import hashlib
import io
import re
import sys
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mapcreator.core import ai_line  # noqa: E402

G, STEP = 9.81, 5


def hint_at(text, n):
    out = np.ones(len(n))
    for block in re.split(r"\[HINT_\d+\]", text)[1:]:
        v = {k: float(x) for k, x in re.findall(r"(START|END|VALUE)\s*=\s*([-\d.]+)", block.split("[")[0])}
        if len(v) == 3:
            on = (n >= v["START"]) & (n <= v["END"])
            out[on] = np.minimum(out[on], v["VALUE"])
    return out


class Line:
    def __init__(self, raw, ini):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "fast_lane.ai"
            p.write_bytes(raw)
            l = ai_line.read(p)
        L = l.length
        self.s = s = np.arange(0.0, L[-1] + 1e-6, 1.0)
        f = lambda k: np.interp(s, L, l.extra[:, k])
        self.R, self.turn, self.g = np.maximum(f(4), 1.0), np.sign(f(8)), f(17)
        self.vk = ai_line.vertical_curvature(L, l.pos[:, 1], s)
        self.k = np.maximum(-self.vk, 0.0)
        self.left, self.right = f(5), f(6)
        self.xz = np.column_stack([np.interp(s, L, l.pos[:, i]) for i in (0, 2)])
        self.hint, self.tree = hint_at(ini, s / s[-1]), cKDTree(self.xz)
        d = np.gradient(self.xz, axis=0)
        self.t = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        self.closed = np.hypot(*(self.xz[0] - self.xz[-1])) < 12 and s[-1] > 500
        self.bank = np.zeros(len(s))


def builds(path):
    z = zipfile.ZipFile(path)
    folders = defaultdict(dict)
    for n in z.namelist():
        f, _, b = n.rpartition("/")
        folders[f][b] = n
    groups = {}
    for f, m in sorted(folders.items()):
        if "fast_lane.ai" not in m:
            continue
        raw = z.read(m["fast_lane.ai"])
        ini = z.read(m["ai_hints.ini"]).decode("ascii", "ignore") if "ai_hints.ini" in m else ""
        key = hashlib.md5(raw + ini.encode()).hexdigest()
        if key not in groups:
            groups[key] = dict(names=[], path=f, line=Line(raw, ini), races=[], linekey=hashlib.md5(raw).hexdigest())
        groups[key]["names"].append(f.rpartition("/")[2])
        for b, n in sorted(m.items()):
            if b.endswith(".npy"):
                q = np.load(io.BytesIO(z.read(n)), allow_pickle=False).astype(np.int64)
                groups[key]["races"].append((b[:-4], np.cumsum(q, axis=1).T / np.array([100, 1, 100, 100, 100, 10, 1, 100, 100, 100.0])))
    return list(groups.values())


def cars_of(line, a, every=0.2):
    """One race as cars on a common clock: index along the line, offset to the right, speed, car ahead, nearest car."""
    cars = np.unique(a[:, 1])
    t0 = max(a[a[:, 1] == c, 0].min() for c in cars)
    t1 = max(a[a[:, 1] == c, 0].max() for c in cars)
    if t1 - t0 < 20:
        return None
    dt = max(every, float(np.median(np.diff(np.unique(a[a[:, 1] == cars[-1], 0])))))
    t = np.arange(t0, t1, dt)
    C, shape = len(cars), (len(t), len(cars))
    i, lat, v, live, pos = np.zeros(shape, int), np.zeros(shape), np.zeros(shape), np.zeros(shape, bool), np.zeros(shape + (2,))
    for j, c in enumerate(cars):
        q = a[a[:, 1] == c]
        q = q[np.argsort(q[:, 0], kind="stable")]
        k = np.clip(np.searchsorted(q[:, 0], t), 0, len(q) - 1)
        km = np.maximum(k - 1, 0)
        q = q[np.where(np.abs(q[km, 0] - t) < np.abs(q[k, 0] - t), km, k)]
        live[:, j] = np.abs(q[:, 0] - t) < dt
        _, i[:, j] = line.tree.query(q[:, [2, 4]])
        d = q[:, [2, 4]] - line.xz[i[:, j]]
        lat[:, j] = line.t[i[:, j], 0] * d[:, 1] - line.t[i[:, j], 1] * d[:, 0]
        v[:, j], pos[:, j] = q[:, 5] / 3.6, q[:, [2, 4]]
    n = len(line.s)
    d = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1)
    d[:, np.arange(C), np.arange(C)] = np.inf
    along = (i[:, None, :] - i[:, :, None]).astype(float)
    if line.closed:
        along = np.where(along < -n / 2, along + n, np.where(along > n / 2, along - n, along))
    along[(along <= 0) | (d > 200)] = np.inf
    return i, lat, v, live, along.min(2), d.min(2)


def free(b):
    line = b["line"]
    n = len(line.s) // STEP + 1
    V, O = [[] for _ in range(n)], [[] for _ in range(n)]
    b["over"] = []  # (metres, metres past the edge, speed over corner speed, follower)
    for _, a in b["races"]:
        r = cars_of(line, a)
        if r is None:
            continue
        i, lat, v, live, ahead, near = r
        for c in range(i.shape[1]):
            past = np.where(lat[:, c] > 0, lat[:, c] - line.right[i[:, c]], -lat[:, c] - line.left[i[:, c]])
            for m in np.flatnonzero(live[1:, c] & (past[1:] > 0.85) & (past[:-1] <= 0.85) & (v[1:, c] > 6)) + 1:
                q = i[m, c]
                w = slice(max(m - 15, 0), m + 1)
                b["over"].append((q, float(past[m:m + 15].max()), float(v[m, c]), bool(ahead[w, c].min() < 20 or near[w, c].min() < 9)))
            ok = live[:, c] & (ahead[:, c] > 20) & (near[:, c] > 9) & (np.abs(lat[:, c]) < 6) & (v[:, c] > 4)
            step = np.diff(i[:, c])
            for q in np.flatnonzero(ok[:-1] & ok[1:] & (step > 0) & (step < 40)):
                p, e = i[q, c], i[q + 1, c]
                for m in range(-(-p // STEP), (e - 1) // STEP + 1):
                    w = (m * STEP - p) / (e - p)
                    V[m].append(v[q, c] * (1 - w) + v[q + 1, c] * w)
                    O[m].append(lat[q, c] * (1 - w) + lat[q + 1, c] * w)
    b["n"] = np.array([len(x) for x in V])
    b["v"] = np.array([np.median(x) if len(x) > 2 else np.nan for x in V])
    b["v9"] = np.array([np.percentile(x, 90) if len(x) > 2 else np.nan for x in V])
    b["o"] = np.array([np.median(x) if len(x) > 2 else np.nan for x in O])


def plan(L, mu, brake, ellipse, slope, top=60.0):
    """The speeds the AI is taken to plan: its corner speeds, joined by braking at `brake` m/s2."""
    vc = np.minimum(np.sqrt(mu * G * L.R) * L.hint, top).tolist()
    R, g, n = L.R.tolist(), L.g.tolist(), len(vc)
    for lap in range(2 if L.closed else 1):
        v = vc if not lap else v
        v[-1] = min(v[-1], v[0]) if L.closed else v[-1]
        for i in range(n - 2, -1, -1):
            b = brake + slope * G * g[i]
            if ellipse:
                b *= max(1 - (min(v[i + 1] ** 2 / R[i] / (mu * G), 1.0)) ** 2, 0.0) ** 0.5
            v[i] = min(v[i], (v[i + 1] ** 2 + 2 * max(b, 0.5)) ** 0.5)
    return np.array(v)


def drive(L, p, tyre, most, shared, start, v0):
    """A car from `start` metres at `v0`, up to 400 m on, behind the plan `p`: it brakes with what the tyres leave."""
    v, out = v0, [v0]
    for i in range(start, min(start + 400, len(p) - 1)):
        if v > p[i + 1]:
            load = max(1 - v * v * L.k[i] / G, 0.05)
            b = most * load
            if shared:
                grip = tyre * G * load
                b = min(b, max(grip * grip - min(v * v / L.R[i], 0.98 * grip) ** 2, 0.0) ** 0.5)
            v = max(max(v * v - 2 * (b + G * L.g[i]), 0.0) ** 0.5, p[i + 1])
        else:
            v = min((v * v + 2 * max(3.0 - G * L.g[i], 0.3)) ** 0.5, p[i + 1])
        out.append(v)
    return np.array(out)


def slowings(b):
    """Each slowing of the free cars by 4 m/s or more: (where it starts, where it ends, on a STEP grid)."""
    v = b["v"]
    a = np.full(len(v), np.nan)
    a[1:-1] = -(v[2:] ** 2 - v[:-2] ** 2) / (4 * STEP)
    out, i = [], 1
    while i < len(v) - 2:
        if not a[i] > 1.5:
            i += 1
            continue
        j = i
        while j < len(v) - 2 and a[j + 1] > 0.7:
            j += 1
        if v[i - 1] - v[min(j + 1, len(v) - 1)] > 4:
            out.append((i, j))
        i = j + 2
    return out, a


def pct(x, f=".2f"):
    return "/".join(format(q, f) for q in np.percentile(x, [10, 50, 90])) if len(x) > 4 else "-"


def main(path):
    B = builds(path)
    for b in B:
        free(b)
    print("== LINES: names, races, metres, closed, share seen by free cars, cars past the edge by 0.85 m (of them following)")
    for b in B:
        print(" ".join(b["names"])[:70], len(b["races"]), len(b["line"].s), int(b["line"].closed), f"{np.mean(b['n'] > 2):.2f}",
              len(b["over"]), sum(o[3] for o in b["over"]))
    rows, runs = [], []
    for b in B:
        L = b["line"]
        found, a = slowings(b)
        vc = np.sqrt(0.9 * G * L.R) * L.hint
        for i, j in found:
            s0 = i * STEP
            to = np.arange(s0 + 5, min(s0 + 260, len(L.s)))
            if not len(to):
                continue
            need = (b["v"][i] ** 2 - vc[to] ** 2) / (2 * (to - s0))
            t = int(to[np.argmax(need)])
            vt = np.interp(t, np.arange(len(b["v"])) * STEP, b["v"])
            m = slice(s0, t + 1)
            v_on = np.interp(np.arange(s0, t + 1), np.arange(len(b["v"])) * STEP, b["v"])
            rows.append((need.max(), L.g[m].mean(), (1 - v_on ** 2 * L.k[m] / G).min(), b["v"][i] ** 2 / L.R[s0] / G, b["v"][i],
                         L.R[t], vt / vc[t], L.hint[m].min()))
            runs.append((b, i, j, t, vt / vc[t]))
    x = np.array(rows)
    ok = (x[:, 7] > 0.99) & np.isfinite(x).all(1)
    print(f"\n== BRAKING COUNTED ON: {len(x)} slowings, {ok.sum()} without a hint. m/s2 at 10/50/90%, and speed over 0.9 g corner speed where due")
    for name, c, edges in (("grade", 1, [-.2, -.08, -.05, -.02, .02, .05, .08, .2]), ("least load", 2, [-2, .5, .65, .8, .9, .97, 1.1]),
                           ("turning at start, g", 3, [0, .1, .2, .3, .5, .8, 1.5]), ("speed m/s", 4, [0, 20, 25, 30, 35, 40, 60]),
                           ("radius", 5, [0, 20, 35, 50, 80, 120, 200, 1000])):
        for lo, hi in zip(edges, edges[1:]):
            q = x[ok & (x[:, c] >= lo) & (x[:, c] < hi)]
            print(f"{name} {lo} to {hi}: {len(q)}; {pct(q[:, 0], '.1f')}; {pct(q[:, 6])}")
    print("\n== BRAKING MANAGED less the slope, m/s2 (count median 90%): turning g down, load across <.6 .6-.75 .75-.85 .85-.95 >.95")
    acc = []
    for b, i, j, *_ in runs:
        L, v = b["line"], b["v"]
        q = np.arange(i + 1, j)
        a = -(v[q + 1] ** 2 - v[q - 1] ** 2) / (4 * STEP)
        m = np.minimum(q * STEP, len(L.s) - 1)
        acc.append(np.column_stack([a - G * L.g[m], v[q] ** 2 / L.R[m] / G, 1 - v[q] ** 2 * L.k[m] / G]))
    acc = np.concatenate(acc)
    for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1), (1, 1.5)):
        cells = []
        for l0, l1 in ((-9, .6), (.6, .75), (.75, .85), (.85, .95), (.95, 9)):
            q = acc[(acc[:, 1] >= lo) & (acc[:, 1] < hi) & (acc[:, 2] >= l0) & (acc[:, 2] < l1), 0]
            cells.append(f"{len(q)} {np.median(q):.1f} {np.percentile(q, 90):.1f}" if len(q) > 5 else "-")
        print(f"{lo}-{hi}: " + " | ".join(cells))

    print("\n== MODELS: speed predicted where each slowing is due, against the free cars': error km/h 10/50/90%, mean size on even/odd lines,"
          " and of the places over corner speed by 8%: found/missed/false")
    part = np.array([int(r[0]["linekey"][:8], 16) % 2 for r in runs])
    real = np.array([np.interp(t, np.arange(len(b["v"])) * STEP, b["v"]) for b, _, _, t, _ in runs])
    corner = np.array([np.sqrt(0.9 * G * b["line"].R[t]) * b["line"].hint[t] for b, _, _, t, _ in runs])
    best, table = None, []
    for mu in (0.9, 1.0):
        for brake, ellipse, slope in ((8, 1, 1), (8, 0, 1), (8, 0, 0), (10, 0, 0), (10, 0, 1), (12, 0, 0)):
            P = {id(b): plan(b["line"], mu, brake, ellipse, slope) for b in B}
            for tyre, most, shared in ((9, 8, 0), (1.1, 9, 1), (1.2, 10, 1), (1.3, 11, 1), (1.4, 12, 1)):
                pred = np.empty(len(runs))
                for q, (b, i, j, t, _) in enumerate(runs):
                    s0 = max((i - 6) * STEP, 0)
                    v0 = b["v"][max(i - 6, 0)]
                    got = drive(b["line"], P[id(b)], tyre, most, shared, s0, v0 if np.isfinite(v0) else b["v"][i])
                    pred[q] = got[min(t - s0, len(got) - 1)]
                e = (pred - real) * 3.6
                f = np.isfinite(e)
                hit, said = real / corner > 1.08, pred / corner > 1.08
                table.append((np.mean(np.abs(e[f & (part == 0)])), f"mu {mu} brake {brake} ellipse {ellipse} slope {slope} | tyre {tyre} most {most} shared {shared}: "
                              f"{pct(e[f], '.1f')}; {np.mean(np.abs(e[f & (part == 0)])):.1f} {np.mean(np.abs(e[f & (part == 1)])):.1f}; "
                              f"{(hit & said).sum()}/{(hit & ~said).sum()}/{(said & ~hit).sum()}"))
    for _, text in sorted(table)[:15]:
        print(text)
    print("today's: " + next(t for _, t in table if t.startswith("mu 0.9 brake 8 ellipse 1 slope 1 | tyre 9")))

    print("\n== WORST SLOWINGS: line, metres, speed there km/h, over corner speed, today's reckoning over it, radius, grade, load, past edge within 60 m")
    order = np.argsort(-real / corner)
    for q in order[:45]:
        b, i, j, t, r = runs[q]
        L = b["line"]
        if "now" not in b:
            w = plan(L, 0.9, 8, 1, 1)
            b["now"] = ai_line.arrival_speeds(L.s, w, L.g, L.k)
        past = [o for o in b["over"] if -20 <= o[0] - t <= 60]
        print(f"{b['names'][0][-34:]} {t} {real[q] * 3.6:.0f} {real[q] / corner[q]:.2f} {b['now'][t] / corner[q]:.2f} R{L.R[t]:.0f} "
              f"{L.g[max(t - 60, 0):t + 1].mean():+.3f} {rows[q][2]:.2f} {len(past)} ({sum(o[3] for o in past)} following)")

    places(B, (("mcnamara", 1950, 2260), ("lhd", 9480, 9720), ("cethana", 31550, 31800), ("wakefield", 40, 200)))


def places(B, wanted):
    """The free cars' speeds every 20 m through some places: (part of a build's name, from, to)."""
    print("\n== PLACES")
    for word, lo, hi in wanted:
        for b in B:
            name = next((n for n in b["names"] if word in n.lower()), None)
            if name is None or len(b["line"].s) < hi:
                continue
            L = b["line"]
            print(f"{name} hint {L.hint[lo:hi].min():.2f}, past the edge {[(int(o[0]), round(o[1], 1), round(o[2] * 3.6), 'F' if o[3] else 'free') for o in b['over'] if lo <= o[0] <= hi][:12]}")
            for m in range(lo, hi, 20):
                w = m // STEP
                print(f" {m}: n{b['n'][w]} {b['v'][w] * 3.6:.0f}({b['v9'][w] * 3.6:.0f}) corner {np.sqrt(0.9 * G * L.R[m]) * 3.6:.0f} R{L.R[m]:.0f} "
                      f"grade {L.g[m]:+.3f} crest {min(1 / max(L.k[m], 1e-4), 9999):.0f} off {b['o'][w]:+.1f}")


if __name__ == "__main__":
    main(sys.argv[1])
