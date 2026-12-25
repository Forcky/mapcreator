"""What does an AI car do differently with a car 4-15 m ahead? Read-only; layout as for harness/follow.py.

    python follow2.py REPO FOLDER [FOLDER ...]

Every pass is compared with the FREE passes (nothing within 30 m ahead, 15 m behind or 6 m beside, in the 3 s before the
bend) through the same bend of the same line, metre for metre: speed and place across the road.
"""
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "harness"))
from bend_report import Build, ai_line  # noqa: E402

AT = (-120, -90, -60, -30, 0, "tight-20", "tight", "tight+20", "end")
PASSES = defaultdict(list)
SHUT = []


def study(b, line_id, r, early):
    n = r.xz.shape[1]
    _, at = b.tree.query(r.xz.reshape(-1, 2))
    at = at.reshape(len(r.t), n)
    v = r.xz - b.xz[at]
    lat = b.t[at][..., 0] * v[..., 1] - b.t[at][..., 1] * v[..., 0]
    s, total = b.s[at], b.s[-1]
    for c in range(n):
        go = np.flatnonzero(r.kmh[:, c] > 5)
        if not len(go):
            continue
        done = np.flatnonzero(r.laps[:, c] > 0)
        sc = s[:, c].copy()
        if sc[go[0]] > 0.6 * total:
            first = np.flatnonzero(sc < 0.5 * total)
            sc[:first[0] if len(first) else None] -= total
        far = int(done[0]) if len(done) else int(np.argmax(sc))
        stop = None
        if not len(done) and s[far, c] <= total - 400 and r.t[-1] - r.t[far] > 15:
            on = np.flatnonzero((np.abs(lat[:far + 1, c]) < b.room[at[:far + 1, c]] + .5) & (r.kmh[:far + 1, c] > 20))
            stop = int(on[-1]) if len(on) else far
        near = np.linalg.norm(r.xz - r.xz[:, c][:, None], axis=2)
        near[:, c] = np.inf
        gap = np.where(near < 60, s - s[:, c][:, None], np.nan)
        gap[:, c] = np.nan
        ahead = np.where(gap >= 4, gap, np.inf).min(axis=1)
        behind = np.where(gap <= -4, -gap, np.inf).min(axis=1)
        beside = np.where(np.abs(gap) < 4, near, np.inf).min(axis=1)
        use = np.arange(go[0], (stop if stop is not None else far) + 1)
        x = sc[use]
        order = np.r_[True, np.diff(np.maximum.accumulate(x)) > 0]
        xs, use1 = x[order], use[order]
        for k, (i0, i1) in enumerate(b.bends):
            if b.s[i0] < 400 or early[k] or b.model["radius"][i0:i1].min() > 180:
                continue
            q = use[(at[use, c] >= i0) & (at[use, c] < i1 + 20)]
            if len(q) < 2:
                continue
            tight = b.s[i0 + int(np.argmin(b.model["radius"][i0:i1]))]
            want = np.array([b.s[i0] + a for a in AT[:5]] + [tight - 20, tight, tight + 20, b.s[i1 - 1]])
            speed = np.interp(want, xs, r.kmh[use1, c], left=np.nan, right=np.nan)
            hand = b.hand[i0:i1][len(b.hand[i0:i1]) // 2]
            side = np.interp(want, xs, -lat[use1, c] * hand, left=np.nan, right=np.nan)
            out = -lat[q, c] * b.hand[at[q, c]] - b.room[at[q, c]] + .85
            a = int(np.searchsorted(r.t, r.t[q[0]] - 3))
            pre = np.arange(a, q[0] + 1)
            A, Z, S = ahead[pre].min(), behind[pre].min(), beside[pre].min()
            dropped = stop is not None and b.s[i0] - 10 <= s[stop, c] <= b.s[min(i1 + 30, len(b.s) - 1)]
            kind = "beside" if S < 6 else "follow" if A < 15 else "free" if A >= 30 and Z >= 15 else "other"
            PASSES[line_id, k].append(dict(kind=kind, a=A, z=Z, v=speed, y=side, past=out.max() > 0, wide=out.max() > 1, out=dropped,
                                           t=float(r.t[q[0]] - r.t[go[0]]), corner=b.corner(i0 + int(np.argmin(b.model["radius"][i0:i1])))))
            if kind == "follow":
                # What the car ahead did at the SAME metres: did it brake sooner, and was it slower?
                j = int(np.argmin(np.where(gap[pre[-1]] >= 4, gap[pre[-1]], np.inf)))
                w = np.arange(max(a - 20, 0), min(q[-1] + 1, len(r.t)))
                p, u = np.unique(s[w, j], return_index=True)
                if len(p) > 3:
                    SHUT.append((speed - np.interp(want, p, r.kmh[w, j][u], left=np.nan, right=np.nan), PASSES[line_id, k][-1]))


for folder in sys.argv[2:]:
    for f in sorted(x for x in Path(folder).iterdir() if x.is_dir() and "block" not in x.name):
        try:
            b = Build(f)
            raw = next(f.rglob("fast_lane.ai"))
            ini = next(f.rglob("ai_hints.ini"), None)
            line_id = hashlib.sha1(raw.read_bytes() + (ini.read_bytes() if ini else b"")).hexdigest()
            l = ai_line.read(raw)
            x = lambda k: np.interp(b.s, l.length, l.extra[:, k])
            st = ai_line.exit_stretches(b.s, np.maximum(x(4), 1), np.sign(x(8)), x(17), x(5), x(6))
            early = [any(e.start < b.s[i1 - 1] and e.end > b.s[i0] for e in st) for i0, i1 in b.bends]
            for r in b.races:
                study(b, line_id, r, early)
        except Exception as err:  # noqa: BLE001
            print("skipped", f.name, type(err).__name__, err)

used = []
for q in PASSES.values():
    free = [p for p in q if p["kind"] == "free"]
    if len(free) < 4:
        continue
    v, y = np.nanmedian([p["v"] for p in free], axis=0), np.nanmedian([p["y"] for p in free], axis=0)
    for p in q:
        p["dv"], p["dy"], p["base"] = p["v"] - v, p["y"] - y, v / p["corner"]
        used.append(p)
print(f"{len(used)} passes in {len(PASSES)} bends of a line; bends with 4 free passes or more, no early apex, radius to 180 m")
print("columns: " + ", ".join(str(a) for a in AT) + " (m from the bend's start; tight = its least radius)")


def show(name, q):
    if len(q) < 5:
        print(f"  {name}: {len(q)}")
        return
    f = lambda k, g: " ".join(f"{x:+.1f}" for x in g(np.array([p[k] for p in q])))
    print(f"  {name}: {len(q)}, past {sum(p['past'] for p in q)}, over 1 m {sum(p['wide'] for p in q)}, out {sum(p['out'] for p in q)}")
    print("     km/h against free, median:", f("dv", lambda x: np.nanmedian(x, axis=0)))
    print("     km/h against free,    90%:", f("dv", lambda x: np.nanpercentile(x, 90, axis=0)))
    print("     m further out than free, median:", f("dy", lambda x: np.nanmedian(x, axis=0)))


print("1. All of each kind")
for kind in ("free", "other", "follow", "beside"):
    show(kind, [p for p in used if p["kind"] == kind])
fol = [p for p in used if p["kind"] == "follow"]
print("2. Following, by gap ahead in the 3 s before")
for a, z in ((4, 8), (8, 11), (11, 13), (13, 15)):
    show(f"{a}-{z} m", [p for p in fol if a <= p["a"] < z])
print("3. Following, by what came of it")
show("stayed on", [p for p in fol if not p["past"]])
show("over 1 m past or out", [p for p in fol if p["wide"] or p["out"]])
show("out", [p for p in fol if p["out"]])
print("4. Following against the car ahead at the same metre (its own speed there less the other's)")
for name, on in (("all", lambda p: True), ("over 1 m past or out", lambda p: p["wide"] or p["out"])):
    d = np.array([x for x, p in SHUT if on(p)])
    if len(d) > 4:
        print(f"  {name}: {len(d)}, median " + " ".join(f"{x:+.1f}" for x in np.nanmedian(d, axis=0))
              + " | 90% " + " ".join(f"{x:+.1f}" for x in np.nanpercentile(d, 90, axis=0)))
print("5. By seconds since the car started: passes, over 1 m past, out (free | follow)")
for a, z in ((0, 45), (45, 90), (90, 180), (180, 360), (360, 9999)):
    cell = lambda k: (lambda q: f"{len(q)}, {sum(p['wide'] for p in q)}, {sum(p['out'] for p in q)}")([p for p in used if p["kind"] == k and a <= p["t"] < z])
    print(f"  {a}-{z}: {cell('free')} | {cell('follow')}")
print("6. By car behind as well: following with nothing within 15 m behind | with one")
for name, on in (("none behind", lambda p: p["z"] >= 15), ("one behind", lambda p: p["z"] < 15)):
    q = [p for p in fol if on(p)]
    print(f"  {name}: {len(q)}, over 1 m {sum(p['wide'] for p in q)}, out {sum(p['out'] for p in q)}")
