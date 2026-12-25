"""Does AC's AI brake for a closing bend as if turning cost it no grip? Read-only; layout as for harness/follow.py.

    python over.py REPO FOLDER [FOLDER ...]

The AI's plan is taken as a speed profile whose braking ignores cornering, and the car as one whose tyres must share
their grip between the two, so it falls behind the plan where the bend is already tight. How far that throws the car
off its line (metres) is set against how wide the cars really ran.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "harness"))
from bend_report import Build, ai_line  # noqa: E402

G = 9.81


def plan(R, g, hint, mu, brake):
    v = np.minimum(np.sqrt(mu * G * R) * hint, 200 / 3.6)
    v[0] = min(v[0], 15.0)
    for i in range(1, len(v)):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * max(4.5 - G * g[i], .8)))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * max(brake + G * g[i], 3)))
    return v


def car(R, g, crest, p, tyre, brake):
    v = p.copy()
    for i in range(len(v) - 1):
        if v[i] > p[i + 1]:
            grip = max(tyre * (1 - v[i] ** 2 * crest[i] / G), .05) * G
            turn = min(v[i] ** 2 / R[i], .95 * grip)
            v[i + 1] = max(np.sqrt(max(v[i] ** 2 - 2 * (min(brake, np.sqrt(grip ** 2 - turn ** 2)) + G * g[i]), 0)), p[i + 1])
    return v


def slide(R, crest, v, tyre):
    """Metres the car is thrown out: its turning short of the bend's, twice over time, let go where it has grip again."""
    out, w, y = np.zeros(len(v)), 0.0, 0.0
    for i in range(len(v)):
        dt = 1 / max(v[i], 3)
        a = v[i] ** 2 / R[i] - tyre * G * max(1 - v[i] ** 2 * crest[i] / G, .05)
        w = max(w + a * dt, 0.0) if a > 0 or w > 0 else 0.0
        y = max(y + w * dt - (0.0 if w > 0 else 1.5 * dt), 0.0)
        out[i] = y
    return out


SETS = [(mu, b, t) for mu in (.9, 1.0, 1.1) for b in (8, 10) for t in (1.1, 1.2, 1.3)]
bends = {}
for folder in sys.argv[2:]:
    for f in sorted(x for x in Path(folder).iterdir() if x.is_dir() and "block" not in x.name):
        try:
            b = Build(f)
            for r in b.races:
                b.read(r)
            raw, ini = next(f.rglob("fast_lane.ai")), next(f.rglob("ai_hints.ini"), None)
            key = hashlib.sha1(raw.read_bytes() + (ini.read_bytes() if ini else b"")).hexdigest()
            l = ai_line.read(raw)
            x = lambda k: np.interp(b.s, l.length, l.extra[:, k])
            st = ai_line.exit_stretches(b.s, np.maximum(x(4), 1), np.sign(x(8)), x(17), x(5), x(6))
            R, crest = b.model["radius"], b.model["crest"]
            made = None
            trace = np.array(b.trace) if b.trace else np.zeros((0, 4))
            for k, (i0, i1) in enumerate(b.bends):
                if b.s[i0] < 400 or not b.passes[k]:
                    continue
                if (key, k) not in bends:
                    if made is None:
                        made = []
                        for mu, brake, tyre in SETS:
                            p = plan(R, b.grade, b.hint, mu, brake)
                            v = car(R, b.grade, crest, p, tyre, brake)
                            made.append((p, v, slide(R, crest, v, tyre)))
                    j = i0 + int(np.argmin(R[i0:i1]))
                    e = slice(i0, min(i1 + 20, len(b.s)))
                    bends[key, k] = dict(name=b.name[-40:], at=b.s[i0], R=R[j], tight=b.s[j], room=b.room[i0:i1].min(), hint=b.hint[i0:i1].min(),
                                         grade=b.grade[i0:i1].mean(), corner=b.corner(j), pace=b.model["pace"][i0:i1].min(),
                                         early=any(z.start < b.s[i1 - 1] and z.end > b.s[i0] for z in st), n=0, past=0, wide=0, out=0, v=[],
                                         slide=[m[2][e].max() for m in made], over=[(m[2] - b.room + .85)[e].max() for m in made],
                                         vm=[m[1][j] * 3.6 for m in made], vp=[m[0][j] * 3.6 for m in made])
                q = bends[key, k]
                w = np.array([p[0] for p in b.passes[k]]) + .85
                q["n"] += len(w)
                q["past"] += int((w > 0).sum())
                q["wide"] += int((w > 1).sum())
                q["out"] += sum(p[3] for p in b.passes[k])
                q["v"] += trace[np.abs(trace[:, 0] - q["tight"]) < 4, 1].tolist()
        except Exception as err:  # noqa: BLE001
            print("skipped", f.name, type(err).__name__, err)

B = [q for q in bends.values() if q["R"] <= 180]
print(f"{len(B)} bends, {sum(q['n'] for q in B)} passes, {sum(q['past'] for q in B)} past, {sum(q['wide'] for q in B)} over 1 m, {sum(q['out'] for q in B)} out")


def auc(score, q, what):
    """How often a pass that ran wide was in a bend scored higher than one that didn't."""
    order = np.argsort(score)
    s = np.asarray(score)[order]
    bad = np.array([x[what] for x in q], float)[order]
    good = np.array([x["n"] - x[what] for x in q], float)[order]
    below = np.cumsum(good) - good
    total = 0.0
    for u in np.unique(s):
        on = s == u
        total += bad[on].sum() * (below[on][0] + good[on].sum() / 2)
    return total / max(bad.sum() * good.sum(), 1)


for name, q in (("all", B), ("no early apex", [q for q in B if not q["early"]])):
    print(f"\nAUC, {name} ({len(q)} bends): past, over 1 m, out")
    print("  today's pace:", *(f"{auc([-x['pace'] for x in q], q, w):.2f}" for w in ("past", "wide", "out")))
    print("  room alone:", *(f"{auc([-x['room'] for x in q], q, w):.2f}" for w in ("past", "wide", "out")))
    for i, z in enumerate(SETS):
        print(f"  mu {z[0]} brake {z[1]} tyre {z[2]}: slide", *(f"{auc([x['slide'][i] for x in q], q, w):.2f}" for w in ("past", "wide", "out")),
              "| slide past the edge", *(f"{auc([x['over'][i] for x in q], q, w):.2f}" for w in ("past", "wide", "out")))
print("\nMeasured speed at the tightest point over the model's: car (10%, median, 90%) | plan median")
V = [q for q in B if len(q["v"]) >= 4]
for i, z in enumerate(SETS):
    a, p = np.array([np.median(q["v"]) / q["vm"][i] for q in V]), np.array([np.median(q["v"]) / q["vp"][i] for q in V])
    print(f"  {z}: {np.percentile(a, 10):.2f} {np.median(a):.2f} {np.percentile(a, 90):.2f} | {np.median(p):.2f}, correlation of overspeed "
          f"{np.corrcoef([np.median(q['v']) / q['corner'] for q in V], [q['vm'][i] / q['corner'] for q in V])[0, 1]:.2f}")
best = max(range(len(SETS)), key=lambda i: auc([x["over"][i] for x in B], B, "wide"))
print(f"\nBest set for over 1 m: {SETS[best]}. By how far past the edge it says: bends, passes, past, over 1 m, out")
edges = [-99, -4, -3, -2, -1, 0, 1, 2, 4, 8, 999]
for a, z in zip(edges, edges[1:]):
    q = [x for x in B if a <= x["over"][best] < z]
    n = max(sum(x["n"] for x in q), 1)
    print(f"  {a} to {z}: {len(q)}, {sum(x['n'] for x in q)}, " + ", ".join(f"{sum(x[w] for x in q)} ({100 * sum(x[w] for x in q) / n:.1f}%)" for w in ("past", "wide", "out")))


def rows(title, q):
    print("\n" + title)
    for x in q:
        print(f"  {x['name']} {x['at']:.0f} R{x['R']:.0f} {x['grade'] * 100:+.1f}% room {x['room']:.1f} hint {x['hint']:.2f} pace {x['pace']:.2f}{' EARLY' if x['early'] else ''}: "
              f"slide {x['slide'][best]:.1f} past {x['over'][best]:+.1f}, says {x['vm'][best]:.0f} km/h, driven {np.median(x['v']) if x['v'] else 0:.0f}, corner {x['corner']:.0f} | "
              f"{x['n']}, {x['past']}, {x['wide']}, {x['out']}")


rows("Most past the edge by the model (30)", sorted(B, key=lambda x: -x["over"][best])[:30])
rows("Really over 1 m in 15% or more, 6 passes or more (30)", sorted([x for x in B if x["n"] >= 6 and x["wide"] >= .15 * x["n"]], key=lambda x: -x["wide"] / x["n"])[:30])
