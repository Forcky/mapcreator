"""TEMPORARY, not for merging: do AI cars run wide where a crest leaves their tyres too little to hold the turn they're in?

    python harness/crest_slide.py races.zip > slide.txt

Reads the logged races packed on 27 December 2026 and writes text only. No game, no graphics card. One core, a few
minutes, about 2 GB. Needs this repository's Python environment.

Along each line raced, a car's speed is reckoned (`ai_line.entry_speeds`, with the hints it had) or measured (the
median of the cars with nobody near). Where v^2/R is more than the tyres give, TYRE x g x (1 - v^2 x crest / g), the
shortfall slides it wide. The slide in metres is held against where cars went past the edge.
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

G, SEG = 9.81, 50
TYRES, LIMITS = (1.2, 1.4), (0.35, 0.5, 0.8)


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
        self.line = l
        self.s = s = np.arange(0.0, L[-1] + 1e-6, 1.0)
        f = lambda k: np.interp(s, L, l.extra[:, k])
        self.R, self.turn, self.g = np.maximum(f(4), 1.0), np.sign(f(8)), f(17)
        self.k = np.maximum(-ai_line.vertical_curvature(L, l.pos[:, 1], s), 0.0)
        self.left, self.right = f(5), f(6)
        self.xz = np.column_stack([np.interp(s, L, l.pos[:, i]) for i in (0, 2)])
        self.hint, self.tree = hint_at(ini, s / s[-1]), cKDTree(self.xz)
        d = np.gradient(self.xz, axis=0)
        self.t = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
        self.closed = np.hypot(*(self.xz[0] - self.xz[-1])) < 12 and s[-1] > 500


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
            groups[key] = dict(name=f.rpartition("/")[2], new="ai_races_new" in f or "ai_races2" in f, line=Line(raw, ini), races=[])
        for b, n in sorted(m.items()):
            if b.endswith(".npy"):
                q = np.load(io.BytesIO(z.read(n)), allow_pickle=False).astype(np.int64)
                groups[key]["races"].append(np.cumsum(q, axis=1).T / np.array([100, 1, 100, 100, 100, 10, 1, 100, 100, 100.0]))
    return list(groups.values())


def cars_of(line, a, every=0.2):
    """One race as cars on a common clock: index along the line, offset to the right, speed, live, car ahead, nearest car."""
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


def tally(b):
    """Per SEG metres of the line: passes, passes where a car's middle first went past the edge there, those that got over
    1 m past it, each by cars on their own and near another; and the median speed of the cars on their own."""
    L = b["line"]
    n = len(L.s) // SEG + 1
    out, V = np.zeros((n, 2, 3), int), [[] for _ in range(n)]
    for a in b["races"]:
        r = cars_of(L, a)
        if r is None:
            continue
        i, lat, v, live, ahead, near = r
        for c in range(i.shape[1]):
            on = live[:, c] & (v[:, c] > 5) & (np.abs(lat[:, c]) < 25)
            p, seg = i[:, c], i[:, c] // SEG
            past = np.where(lat[:, c] > 0, lat[:, c] - L.right[p], -lat[:, c] - L.left[p])
            alone = (ahead[:, c] > 20) & (near[:, c] > 9)
            k = np.flatnonzero(on)
            for run in np.split(k, np.flatnonzero(np.diff(seg[k]) != 0) + 1) if len(k) else []:
                q, who = seg[run[0]], 0 if alone[run].all() else 1
                out[q, who, 0] += 1
                if who == 0:
                    V[q].append(float(np.median(v[run, c])))
                m = run[0]
                first = [x for x in run if x > 0 and past[x] > 0 and past[x - 1] <= 0 and on[x - 1]]
                if first:
                    m = first[0]
                    out[q, who, 1] += 1
                    out[q, who, 2] += past[m:m + 15].max() > 1
    return out, np.array([np.median(x) if len(x) > 2 else np.nan for x in V])


def slide(L, v, tyre, crest=1):
    """How far wide the shortfall carries a car, every metre; with `crest` 0, on the same road without its crests. Once the tyres hold again they stop the slide, and the car
    comes back 5 cm a metre."""
    out, x, u = np.zeros(len(v)), 0.0, 0.0
    for j, (s, r, k) in enumerate(zip(v.tolist(), L.R.tolist(), (L.k * crest).tolist())):
        if s != s:  # no speed there: start again after the gap
            x = u = 0.0
            out[j] = np.nan
            continue
        s = max(s, 3.0)
        short = s * s / r - tyre * G * max(1 - s * s * k / G, 0.0)
        if short > 0 or u > 0:
            u = max(u + short / s, 0.0)
            x += u / s
        else:
            x = max(x - 0.05, 0.0)
        out[j] = x
    return out


def main(path):
    rows = []  # one per segment of each build
    for b in builds(path):
        L = b["line"]
        count, seen = tally(b)
        if not count.any():
            continue
        speed = ai_line.entry_speeds(L.R, L.g, L.k, L.hint)
        at = np.arange(len(seen)) * SEG + SEG / 2
        ok = np.isfinite(seen)
        real = np.full(len(L.s), np.nan)
        if ok.sum() > 3:
            real = np.interp(L.s, at[ok], seen[ok])
            gap = np.interp(L.s, at, ok.astype(float)) < 0.999
            real[gap] = np.nan
        S = [f for w in (speed, real) for t in TYRES for f in (slide(L, w, t), slide(L, w, t, 0))]
        # The hints this road would get now: those found on its line, whatever it was raced with.
        found = ai_line.bend_hints(L.line)
        L.now = np.minimum(ai_line._hint_paces(L.s, found), L.hint)
        end = len(L.s) - (0 if L.closed else 450)
        for q in range(2, len(seen)):
            lo, hi = q * SEG - 60, min((q + 1) * SEG, len(L.s))
            if hi > end or hi - q * SEG < SEG:
                continue
            w = slice(lo, hi)
            top = lo + int(np.argmax(L.k[w]))
            rows.append((b["name"], b["new"], q * SEG, L.hint[w].min(), L.R[w].min(), L.R[top], 1 / max(L.k[top], 1e-4), L.g[top],
                         speed[top] * 3.6, seen[q - 1] * 3.6, *count[q].ravel(), L.now[w].min(), *(np.max(s[w]) for s in S)))
    new, hint, now = (np.array([r[i] for r in rows]) for i in (1, 3, 16))
    n = np.array([r[10:16] for r in rows]).reshape(-1, 2, 3)
    score = np.array([r[17:] for r in rows]).reshape(len(rows), 2, len(TYRES), 2)  # speed, tyre, with crests or without
    # The same place on another build of the road counts once as a place.
    key = np.array([hash((round(r[4]), round(r[5] / 5), round(r[6] / 5), round(r[7], 2))) for r in rows])
    print(f"{len(rows)} pieces of {SEG} m, {len(set(key))} different; {n[:, :, 0].sum()} passes")

    def cell(q):
        ran, bad = n[q].sum((0,)), n[q][:, :, 1].sum(1) > 0
        clean = len(set(key[q]) - set(key[q][bad]))
        return f"{len(set(key[q]))} pl, {clean} clean; alone {ran[0, 0]}/{ran[0, 1]}/{ran[0, 2]}; near {ran[1, 0]}/{ran[1, 1]}/{ran[1, 2]}"

    raced = hint > 0.99  # with no hint near
    for title, group in (("RACED WITHOUT A HINT, and today's rules give none either", raced & (now > 0.99)),
                         ("RACED WITHOUT A HINT, but today's rules give one", raced & (now <= 0.99))):
        print(f"\n== {title}: places, clean places; passes/went past the edge there/over 1 m, on their own and near another. Old roads | new roads")
        print("all:", " | ".join(cell(group & w) for w in (~new, new)))
        for v, what in enumerate(("reckoned", "measured")):
            print(f"all with a {what} speed:", " | ".join(cell(group & w & np.isfinite(score[:, v, 0, 0])) for w in (~new, new)))
            for j, tyre in enumerate(TYRES):
                for T in LIMITS:
                    wide = np.nan_to_num(score[:, v, j, 0]) >= T
                    print(f"{what}, tyre {tyre}, slide {T}+:", " | ".join(cell(group & wide & w) for w in (~new, new)))
                    q = group & wide & (np.nan_to_num(score[:, v, j, 1]) < T)
                    print("   only with the crest:", " | ".join(cell(q & w) for w in (~new, new)))
    j = TYRES.index(1.4)
    print("\n== PLACES raced without a hint, none today, with a reckoned slide of 0.35 m or more (tyre 1.4): line, metres, least radius, radius at the "
          "crest, crest radius, grade; km/h reckoned, measured; slide reckoned, without the crest, measured; alone; near")
    said, one = set(), raced & (now > 0.99) & (score[:, 0, j, 0] >= 0.35)
    for r in sorted(np.flatnonzero(one), key=lambda r: (-n[key == key[r]][:, :, 1].sum(), -n[key == key[r]][:, :, 0].sum())):
        if len(said) >= 70:
            break
        if key[r] in said:
            continue
        said.add(key[r])
        x, s, m = rows[r], np.minimum(score[r, :, j], 99), n[(key == key[r]) & one].sum(0)
        print(f"{x[0][-26:]} {x[2]} R{x[4]:.0f} {x[5]:.0f} {x[6]:.0f} {x[7]:+.3f}; {x[8]:.0f} {x[9]:.0f}; {s[0, 0]:.1f} {s[0, 1]:.1f} {s[1, 0]:.1f}; "
              f"{m[0, 0]}/{m[0, 1]}/{m[0, 2]}; {m[1, 0]}/{m[1, 1]}/{m[1, 2]}")


if __name__ == "__main__":
    main(sys.argv[1])
