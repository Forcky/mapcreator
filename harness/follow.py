"""Do AC's AI cars leave the road because of the car near them? Read-only: reads race logs, writes nothing.

    python follow.py REPO FOLDER [FOLDER ...]

Each FOLDER is laid out as for harness/bend_report.py. A pass is one car through one bend. It's sorted by the cars
near it from 3 s before the bend to its widest point (or where it left the road), and each kind is compared with what
the SAME bends' average would give ("expected"), so a bend that everyone runs wide in doesn't count against a kind.
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "harness"))
from bend_report import Build, ai_line  # noqa: E402

HALF = 0.85
P, DROPS, LOOSE = [], [], []


def study(b, r, early):
    n = r.xz.shape[1]
    _, at = b.tree.query(r.xz.reshape(-1, 2))
    at = at.reshape(len(r.t), n)
    v = r.xz - b.xz[at]
    lat = b.t[at][..., 0] * v[..., 1] - b.t[at][..., 1] * v[..., 0]
    s = b.s[at]
    total = b.s[-1]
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
        fin = bool(len(done)) or s[far, c] > total - 400
        stop = None
        if not fin and r.t[-1] - r.t[far] > 15:
            on = np.flatnonzero((np.abs(lat[:far + 1, c]) < b.room[at[:far + 1, c]] + .5) & (r.kmh[:far + 1, c] > 20))
            stop = int(on[-1]) if len(on) else far
        caught = stop is None
        near = np.linalg.norm(r.xz - r.xz[:, c][:, None], axis=2)
        near[:, c] = np.inf
        gap = s - s[:, c][:, None]  # + ahead along the line
        gap = np.where(near < 60, gap, np.nan)
        gap[:, c] = np.nan
        with np.errstate(all="ignore"):
            ahead = np.where(gap >= 4, gap, np.inf).min(axis=1)
            behind = np.where(gap <= -4, -gap, np.inf).min(axis=1)
            beside = np.where(np.abs(gap) < 4, near, np.inf).min(axis=1)
        use = np.arange(go[0], far + 1)
        for k, (i0, i1) in enumerate(b.bends):
            if b.s[i0] < 250:
                continue  # the pack off the grid
            q = use[(at[use, c] >= i0) & (at[use, c] < i1 + 20)]
            if len(q) < 2:
                continue
            out = -lat[q, c] * b.hand[at[q, c]] - b.room[at[q, c]] + HALF
            w = int(q[np.argmax(out)])
            dropped = stop is not None and b.s[i0] - 10 <= s[stop, c] <= b.s[min(i1 + 30, len(b.s) - 1)]
            end = min(w, stop) if dropped else w
            a = int(np.searchsorted(r.t, r.t[q[0]] - 3))
            win = np.arange(a, max(end, a) + 1)
            enter = int(q[0])
            pre = np.arange(a, enter + 1)  # the 3 s before the bend only: as long for every pass
            row = dict(bend=(b.name, k), race=(b.name, r.name), early=early[k], past=out.max() > 0, wide=out.max() > 1, drop=dropped,
                       ahead=ahead[win].min(), behind=behind[win].min(), beside=beside[win].min(),
                       ahead0=ahead[pre].min(), behind0=behind[pre].min(), beside0=beside[pre].min(),
                       off=abs(lat[enter, c]), v=float(r.kmh[enter, c]))
            P.append(row)
            caught |= dropped
            if dropped:
                def seen(sec):
                    j = int(np.clip(np.searchsorted(r.t, r.t[stop] - sec), 0, len(r.t) - 1))
                    h = np.argmin(np.where(gap[j] >= 4, gap[j], np.inf)) if np.isfinite(ahead[j]) else None
                    shut = f"{r.kmh[j, c] - r.kmh[j, h]:+.0f}" if h is not None else "-"
                    f = lambda x: f"{x:.0f}" if np.isfinite(x) else "-"
                    # speed, m outside the line, ahead (closing km/h), behind, beside
                    return f"{r.kmh[j, c]:.0f} {-lat[j, c] * b.hand[at[stop, c]]:+.1f} {f(ahead[j])}({shut}) {f(behind[j])} {f(beside[j])}"
                DROPS.append([row, k, f"{b.name[-38:]} {b.s[i0]:.0f} car {c} at {s[stop, c]:.0f}{' EARLY' if early[k] else ''}", (seen(4), seen(2), seen(0))])

        if not caught:
            LOOSE.append(f"{b.name[-38:]} car {c} at {s[stop, c]:.0f}")


for folder in sys.argv[2:]:
    for f in sorted(x for x in Path(folder).iterdir() if x.is_dir() and "block" not in x.name):
        try:
            b = Build(f)
            l = ai_line.read(next(f.rglob("fast_lane.ai")))
            x = lambda k: np.interp(b.s, l.length, l.extra[:, k])
            stretches = ai_line.exit_stretches(b.s, np.maximum(x(4), 1), np.sign(x(8)), x(17), x(5), x(6))
            early = [any(e.start < b.s[i1 - 1] and e.end > b.s[i0] for e in stretches) for i0, i1 in b.bends]
            for r in b.races:
                study(b, r, early)
        except Exception as err:  # noqa: BLE001
            print("skipped", f.name, type(err).__name__, err)

rate = {}
for key in {p["bend"] for p in P}:
    q = [p for p in P if p["bend"] == key]
    rate[key] = [np.mean([p[m] for p in q]) for m in ("past", "wide", "drop")]
    for p in q:  # what the bend's OTHER passes gave
        p["exp"] = [(sum(x[m] for x in q) - p[m]) / (len(q) - 1) if len(q) > 1 else 0.0 for m in ("past", "wide", "drop")]
    med = np.median([p["v"] for p in q])
    for p in q:
        p["fast"] = p["v"] / med


def table(title, kind, keep=lambda p: True):
    print(f"\n{title}\n  kind: passes | past the edge (expected) | over 1 m (exp) | out (exp)")
    groups = defaultdict(list)
    for p in P:
        if keep(p):
            groups[kind(p)].append(p)
    for g in sorted(groups):
        q = groups[g]
        cells = [f"{sum(p[m] for p in q)} ({sum(p['exp'][i] for p in q):.1f})" for i, m in enumerate(("past", "wide", "drop"))]
        print(f"  {g}: {len(q)} | " + " | ".join(cells))


def cars(p, w=""):
    if p["beside" + w] < 6:
        return "1 beside another"
    a, z = p["ahead" + w], p["behind" + w]
    if a < 8:
        return "2 car 4-8 m ahead"
    if a < 11:
        return "3 car 8-11 m ahead"
    if a < 15:
        return "4 car 11-15 m ahead"
    if a < 30:
        return "5 car 15-30 m ahead"
    return "6 none ahead in 30 m, one within 15 m behind" if z < 15 else "7 none within 30 m ahead or 15 m behind"


band = lambda x, edges: next((f"{i} {a}-{b}" for i, (a, b) in enumerate(zip(edges, edges[1:])) if a <= x < b), "9 more")
print(f"{len(P)} passes, {sum(p['drop'] for p in P)} out, {len({p['race'] for p in P})} races")
no = lambda p: not p["early"]
table("A. By the cars near, bends without an early apex", cars, no)
table("A2. The same, by the 3 s before the bend only", lambda p: cars(p, "0"), no)
table("B. The same, early apexes", cars, lambda p: p["early"])
table("C. Metres off its line entering the bend, no early apex", lambda p: band(p["off"], [0, .5, 1, 1.5, 2, 3, 5]), no)
table("D. The same, only passes with no car beside and none within 15 m ahead", lambda p: band(p["off"], [0, .5, 1, 1.5, 2, 3, 5]),
      lambda p: no(p) and p["beside"] >= 6 and p["ahead"] >= 15)
table("E. Entry speed against the bend's median, no early apex", lambda p: band(p["fast"], [0, .9, .97, 1.03, 1.06, 1.1]), no)
table("F. Car within 15 m ahead and not beside: metres off its line entering", lambda p: band(p["off"], [0, .5, 1, 1.5, 2, 3, 5]),
      lambda p: no(p) and p["beside"] >= 6 and p["ahead"] < 15)
print("\nG. Every car out. At 4, 2 and 0 s before it left: km/h, m outside its line, car ahead m (closing km/h), behind, beside")
for row, k, text, z in DROPS:
    print(f"  {text} | " + " | ".join(z) + f" | bend's passes past {rate[row['bend']][0] * 100:.0f}%")

print(f"  and {len(LOOSE)} out that aren't in a bend counted here: " + "; ".join(LOOSE))

# H. Wanneroo's long downhill bend: every lap, not just the first.
for folder in sys.argv[2:]:
    for f in sorted(Path(folder).iterdir()):
        if not f.is_dir() or not any(w in f.name.lower() for w in ("barbagallo", "wanneroo")):
            continue
        b = Build(f)
        l = ai_line.read(next(f.rglob("fast_lane.ai")))
        x = lambda k: np.interp(b.s, l.length, l.extra[:, k])
        h = np.interp(b.s, l.length, l.pos[:, 1])
        crest = ai_line.vertical_curvature(l.length, l.pos[:, 1], b.s)
        T = []
        for r in b.races:
            _, at = b.tree.query(r.xz.reshape(-1, 2))
            at = at.reshape(r.kmh.shape)
            v = r.xz - b.xz[at]
            lat = b.t[at][..., 0] * v[..., 1] - b.t[at][..., 1] * v[..., 0]
            go = r.kmh > 5
            T.append(np.column_stack([b.s[at][go], r.kmh[go], (-lat * b.hand[at])[go]]))
        T = np.concatenate(T)
        print(f"\nH. {f.name}: lap {b.s[-1]:.0f} m. at | line R, grade %, height, crest 1/m, AI file km/h, corner km/h, hint, camber, room out, room in"
              " | samples, km/h median (10-90%), m outside the line median (90%), share past the edge")
        both = x(5) + x(6)
        for m in range(1140, 1561, 15):
            i = int(np.argmin(np.abs(b.s - m)))
            q = T[np.abs(T[:, 0] - m) < 8]
            line = (f"  {m} | {x(4)[i]:.0f} {x(17)[i] * 100:+.1f} {h[i]:.1f} {crest[i]:+.4f} {x(0)[i] * 3.6:.0f} {b.corner(i):.0f} {b.hint[i]:.2f} "
                    f"{x(7)[i]:+.3f} {b.room[i]:.1f} {both[i] - b.room[i]:.1f} | {len(q)}")
            if len(q):
                line += (f" {np.median(q[:, 1]):.0f} ({np.percentile(q[:, 1], 10):.0f}-{np.percentile(q[:, 1], 90):.0f}) "
                         f"{np.median(q[:, 2]):+.1f} ({np.percentile(q[:, 2], 90):+.1f}) {np.mean(q[:, 2] > b.room[i] - HALF) * 100:.0f}%")
            print(line)
