"""TEMPORARY, not for merging: the rule for bends that tighten, on every logged bend; how hints act; roundabouts.

    python harness/crest_last.py races.zip > last.txt

Reads the zip only and prints about 110 lines. One core, about 2 minutes, about 2 GB.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crest_fit  # noqa: E402
from crest_fit import BEFORE, W, simulate, windows  # noqa: E402
from crest_report import G, builds, cars_of  # noqa: E402
from crest_rule import bends_of  # noqa: E402

SETS = {"A": (1.0, 7, 0, 1.4, 9, 1, 0), "B": (1.0, 7, 0, 1.5, 9, 1, 2), "C": (1.0, 8, 0, 1.4, 10, 1, 0)}


def mean50(x):
    """The mean over 25 m either side, down the windows."""
    c = np.cumsum(np.vstack([np.zeros((1, x.shape[1])), x]), axis=0)
    lo, hi = np.clip(np.arange(W) - 25, 0, W), np.clip(np.arange(W) + 26, 0, W)
    return (c[hi] - c[lo]) / (hi - lo)[:, None]


def behind(X, par, act, power):
    """`simulate`, but with the hint acting where the car is ("here") or where the bend is ("ahead"), to a power."""
    R, g, k, hint, real, use = X
    if act == "ahead":
        return simulate((R, g, k, hint ** power, real, use), *par)
    level = np.round(hint / 0.02).astype(int)
    aim = np.empty_like(R)
    for q in np.unique(level):
        p = np.sqrt(par[0] * G * R) * (q * 0.02) ** power
        for i in range(W - 2, -1, -1):
            p[i] = np.minimum(p[i], np.sqrt(p[i + 1] ** 2 + 2 * par[1]))
        aim = np.where(level == q, p, aim)
    v = np.empty_like(aim)
    v[0] = np.where(np.isfinite(real[0]), real[0], np.minimum(aim[0], 45))
    for i in range(W - 1):
        u = v[i]
        load = np.maximum(1 - u * u * k[i] / G, 0.05)
        grip = par[3] * G * load
        side = np.minimum(u * u / R[i], 0.98 * grip)
        b = par[4] * load * np.sqrt(1 - (side / grip) ** 2)
        slow = np.maximum(np.sqrt(np.maximum(u * u - 2 * (b + G * g[i]), 1.0)), aim[i + 1])
        go = np.minimum(np.sqrt(u * u + 2 * np.clip(np.interp(u, *crest_fit.PULL) - G * g[i], -1, 4.5)), aim[i + 1])
        v[i + 1] = np.where(u > aim[i + 1], slow, go)
    return v


def main(path):
    crest_fit.PULL[0][:] = [x / 3.6 for x in range(50, 200, 20)]
    crest_fit.PULL[1][:] = [3.11, 3.31, 2.06, 2.09, 1.57, 1.17, 0.80, 0.33]
    B = builds(path)
    X, info = windows(B)
    R, g, k, hint, real, use = X
    new, low = np.array([i[3] for i in info]), np.array([i[4] for i in info])
    n = np.array([i[5:11] for i in info], int)
    ran, past, off = n[:, 0] + n[:, 3], n[:, 1] + n[:, 4], n[:, 2] + n[:, 5]
    key = np.array([hash((i[11], i[12], round(i[13], 2))) for i in info])
    bend = np.sqrt(mean50(1 / R) / (0.9 * G))
    plain = np.sqrt(1 / R / (0.9 * G))
    seen = use & np.isfinite(real)
    measured = np.where(seen, np.nan_to_num(real) * bend, 0).max(0)

    print("== HOW HINTS ACT, set A: on bends with a hint of under 0.95 and 250 m or less: error km/h (mean size; mean) over the 60 m before the bend, then in it; by hint 0.6-0.75, 0.75-0.85, 0.85-0.95")
    short = (low < 0.95) & ((hint < 0.99).sum(0) <= 250) & (hint.min(0) > 0.55)
    zone = np.zeros_like(use)
    zone[BEFORE - 60:BEFORE] = True
    Y = [x[:, short] for x in X]
    for act in ("ahead", "here"):
        for power in (0.5, 0.75, 1.0):
            for brake in (7, 8):
                e = 3.6 * (behind(Y, (1.0, brake, *SETS["A"][2:]), act, power) - np.nan_to_num(Y[4]))
                cells = []
                for lo, hi in ((0.55, 0.75), (0.75, 0.85), (0.85, 0.95)):
                    q = (low[short] >= lo) & (low[short] < hi)
                    for z in (zone[:, short] & np.isfinite(Y[4]), seen[:, short]):
                        x = e[:, q][z[:, q]]
                        cells.append(f"{np.abs(x).mean():.1f};{x.mean():+.1f}" if len(x) > 20 else "-")
                print(act, power, brake, " ".join(cells))

    print("\n== FLAGS on bends without a hint, over corner speed (50 m mean) from T up; old roads: places, passes, past, over 1 m, clean places; new roads the same")
    fit, test = ~new & (low > 0.99), new & (low > 0.99)
    print("all:", " | ".join(f"{len(set(key[t]))} {ran[t].sum()} {past[t].sum()} {off[t].sum()}" for t in (fit, test)))
    plainly = (R, g, k, np.ones_like(hint), real, use)
    score = {}
    for name, par in SETS.items():
        v = simulate(plainly, *par)
        score[name] = np.where(use, v * bend, 0).max(0)
        score[name + " unsmoothed"] = np.where(use, v * plain, 0).max(0)
    score["measured"] = measured
    clean = (ran >= 4) & (past == 0)
    for name in ("A", "B", "C", "A unsmoothed", "measured"):
        for T in (1.1, 1.15, 1.2, 1.25, 1.3, 1.4):
            cells = []
            for t in (fit, test):
                q = t & (score[name] >= T)
                cells.append(f"{len(set(key[q]))} {ran[q].sum()} {past[q].sum()} {off[q].sum()} {len(set(key[q & clean]) - set(key[t & (past > 0)]))}")
            print(name, T, " | ".join(cells))

    print("\n== PLACES set A puts at 1.18 or more, all builds of a place together: line, metres, least radius, grade, crest radius; least hint; without a hint: passes/past/over 1 m; "
          "with one: the same; reckoned, measured")
    found = {}
    for i in np.flatnonzero(score["A"] >= 1.18):
        found.setdefault(key[i], []).append(i)
    for members in sorted(found.values(), key=lambda m: -max(score["A"][m]))[:48]:
        m = np.array(members)
        i = m[np.argmax(score["A"][m])]
        no, yes = m[low[m] > 0.99], m[low[m] <= 0.99]
        free = measured[no][measured[no] > 0]
        print(f"{info[i][0][-30:]} {info[i][1]}-{info[i][2]} R{info[i][11]} {info[i][13]:+.3f} {1 / max(info[i][14], 1e-4):.0f}; {low[m].min():.2f}; "
              f"{ran[no].sum()}/{past[no].sum()}/{off[no].sum()}; {ran[yes].sum()}/{past[yes].sum()}/{off[yes].sum()}; {score['A'][i]:.2f} {free.max() if len(free) else 0:.2f}")

    print("\n== ROUNDABOUTS and other bends under 30 m on roads named for one: passes; wheels past the inner edge %, past the outer edge %, on their own then near another; median km/h; hint")
    rows = []
    for b in B:
        L = b["line"]
        if not any("roundabout" in x or "new_town" in x or "pedder" in x for x in b["names"]):
            continue
        spots = [(s0, s1) for s0, s1 in bends_of(L) if L.R[s0:s1].min() < 30]
        tally = {q: [] for q in spots}
        for _, a in b["races"]:
            r = cars_of(L, a)
            if r is None:
                continue
            i, lat, v, live, ahead, near = r
            for s0, s1 in spots:
                for c in range(i.shape[1]):
                    on = live[:, c] & (i[:, c] >= s0) & (i[:, c] < s1) & (np.abs(lat[:, c]) < 15)
                    if on.sum() < 2:
                        continue
                    p = i[on, c]
                    side = np.where(L.turn[p] > 0, -lat[on, c], lat[on, c])  # towards the inside of the bend
                    inner = np.where(L.turn[p] > 0, L.left[p], L.right[p])
                    outer = np.where(L.turn[p] > 0, L.right[p], L.left[p])
                    tally[s0, s1].append(((side + 0.85 > inner).any(), (-side + 0.85 > outer).any(), near[on, c].min() < 9, np.median(v[on, c]) * 3.6))
        for (s0, s1), t in tally.items():
            t = np.array(t, float)
            if len(t) < 6:
                continue
            f = lambda q: f"{len(q)} {100 * q[:, 0].mean():.0f} {100 * q[:, 1].mean():.0f}" if len(q) else "0 - -"
            rows.append((len(t), f"{b['names'][0][-34:]} {s0}-{s1} R{L.R[s0:s1].min():.0f} {L.g[s0:s1].mean():+.3f}: {f(t[t[:, 2] == 0])}; {f(t[t[:, 2] == 1])}; {np.median(t[:, 3]):.0f}; {L.hint[s0:s1].min():.2f}"))
    for _, text in sorted(rows, reverse=True)[:14]:
        print(text)


if __name__ == "__main__":
    main(sys.argv[1])
