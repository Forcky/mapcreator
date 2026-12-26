"""TEMPORARY, not for merging: fits how AC's AI plans its braking and what its cars manage, on old roads, and tries it on new ones.

    python harness/crest_fit.py races.zip > fit.txt

Reads the zip only and prints about 100 lines. One core, a few minutes, about 2 GB.
"""
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crest_report import G, STEP, builds, free  # noqa: E402
from crest_rule import bends_of, passes  # noqa: E402

BEFORE, WITHIN, AFTER = 300, 300, 200
W = BEFORE + WITHIN + AFTER
PULL = ([20.0, 60.0], [3.0, 0.0])  # m/s2 the cars gain by speed in m/s, set from the logs in main()


def windows(B):
    rows, info = [], []
    for b in B:
        L, found = b["line"], bends_of(b["line"])
        if not found:
            continue
        free(b)
        n = passes(b, found)
        at, seen = np.arange(len(b["v"])) * STEP, np.isfinite(b["v"])
        if seen.sum() < 6:
            continue
        real = np.interp(L.s, at[seen], b["v"][seen])
        real[np.interp(L.s, at, seen.astype(float)) < 0.999] = np.nan
        size = len(L.s)
        for (s0, s1), c in zip(found, n):
            i = np.arange(s0 - BEFORE, s0 - BEFORE + W)
            i = i % size if L.closed else np.clip(i, 0, size - 1)
            use = np.zeros(W, bool)
            use[BEFORE:BEFORE + min(s1 - s0, WITHIN)] = True
            rows.append((L.R[i], L.g[i], L.k[i], L.hint[i], real[i], use))
            info.append((b["names"][0], s0, s1, "ai_races_new" in b["path"] or "ai_races2" in b["path"], L.hint[max(s0 - 30, 0):s1].min(), *c.ravel(),
                         round(L.R[s0:s1].min()), round((s1 - s0) / 10), L.g[s0:s1].mean(), L.k[max(s0 - 60, 0):s1].max(), b["line"].closed and s0 < 250))
    return [np.array(x, dtype=bool if k == 5 else np.float32).T for k, x in enumerate(zip(*rows))], info


def simulate(X, mu, brake, slope, tyre, most, form, lag, pull=PULL):
    """The free cars' speeds through every window (metres down, bends across): the AI's plan, then the car behind it."""
    R, g, k, hint, real, _ = X
    p = np.sqrt(mu * G * R) * hint
    for i in range(W - 2, -1, -1):
        p[i] = np.minimum(p[i], np.sqrt(p[i + 1] ** 2 + 2 * np.maximum(brake + slope * G * g[i], 1.0)))
    v = np.empty_like(p)
    v[0] = np.where(np.isfinite(real[0]), real[0], np.minimum(p[0], 45))
    for i in range(W - 1):
        u = v[i]
        load = np.maximum(1 - u * u * k[i] / G, 0.05)
        grip = tyre * G * load
        side = np.minimum(u * u / R[i], 0.98 * grip)
        if form:
            b = most * load * np.sqrt(1 - (side / grip) ** 2)
        else:
            b = np.minimum(most * load, np.sqrt(grip ** 2 - side ** 2))
        aim = p[max(i + 1 - lag, 0)]
        slow = np.maximum(np.sqrt(np.maximum(u * u - 2 * (b + G * g[i]), 1.0)), aim)
        go = np.minimum(np.sqrt(u * u + 2 * np.clip(np.interp(u, *pull) - G * g[i], -1, 4.5)), aim)
        v[i + 1] = np.where(u > aim, slow, go)
    return v


def main(path):
    B = builds(path)
    X, info = windows(B)
    R, g, k, hint, real, use = X
    new = np.array([i[3] for i in info])
    hinted = np.array([i[4] < 0.99 for i in info])
    n = np.array([i[5:11] for i in info], int)
    off, ran = n[:, 2] + n[:, 5], n[:, 0] + n[:, 3]
    corner = np.sqrt(0.9 * G * R) * hint
    good = use & np.isfinite(real) & (real > 0.85 * corner)
    print(f"{len(info)} bends, {hinted.sum()} hinted, {new.sum()} on new roads")
    print("\n== PULL on roads straighter than 300 m: speed km/h, metres, m/s2 less the slope 25/50/75%")
    a, v = [], []
    for b in B:
        if "v" not in b:
            continue
        L, u = b["line"], b["v"]
        q = np.arange(2, len(u) - 2)
        m = q * STEP
        acc = (u[q + 2] ** 2 - u[q - 2] ** 2) / (8 * STEP) + G * L.g[m]
        keep = np.isfinite(acc) & (L.R[m] > 300) & (u[q + 2] >= u[q - 2])
        a.append(acc[keep])
        v.append(u[q][keep])
    a, v = np.concatenate(a), np.concatenate(v) * 3.6
    gain = []
    for lo in range(40, 200, 20):
        q = a[(v >= lo) & (v < lo + 20)]
        if len(q) > 20:
            print(f"{lo}-{lo + 20}: {len(q) * STEP}, " + " ".join(f"{x:.2f}" for x in np.percentile(q, [25, 50, 75])))
            gain.append(((lo + 10) / 3.6, float(np.median(q))))
    PULL[0][:], PULL[1][:] = map(list, zip(*gain))
    real_over = np.where(good, real / corner, 0).max(0)
    key = np.array([hash((i[11], i[12], round(i[13], 2))) for i in info])
    fit, test = ~new & ~hinted, new & ~hinted
    # Each place once for the fit, the one with the most passes; the rest repeat it on another build.
    first, taken = np.zeros(len(info), bool), set()
    for i in np.argsort(-ran, kind="stable"):
        mark = (key[i], bool(hinted[i]), bool(new[i]))
        if mark not in taken and good[:, i].any():
            taken.add(mark)
            first[i] = True
    Y = [x[:, first] for x in X]
    ro, gd, co, re = real_over[first], good[:, first], corner[:, first], np.nan_to_num(real[:, first])
    f, t, h, fast = fit[first], test[first], hinted[first], real_over[first] > 1.15
    print(f"{first.sum()} different places: {f.sum()} old, {t.sum()} new, {h.sum()} hinted; over 1.15 corner speed {(f & fast).sum()} old, {(t & fast).sum()} new")
    done = {}

    def score(par):
        if par not in done:
            s = simulate(Y, *par)
            e, over = np.where(gd, np.abs(s - re), 0), np.where(gd, s / co, 0).max(0)
            mean = lambda q: 3.6 * e[:, q].sum() / max(gd[:, q].sum(), 1)
            r = lambda q: np.corrcoef(over[q], ro[q])[0, 1] if q.sum() > 5 else np.nan
            done[par] = (mean(f) + mean(f & fast), mean(f), mean(f & fast), mean(t), mean(t & fast), mean(h), r(f), r(t), par)
        return done[par][0]

    choices = ((0.9, 0.95, 1.0, 1.05, 1.1), (6, 7, 8, 9, 10, 11, 12, 14), (0, 0.5, 1), (1.0, 1.1, 1.2, 1.3, 1.4, 1.5), (7, 8, 9, 10, 11, 12), (0, 1), (0, 2, 4, 7, 10))
    for par in itertools.product((0.95, 1.0, 1.05), (8, 10), (0,), (1.1, 1.2, 1.3, 1.4), (10,), (0, 1), (0, 4)):
        score(par)
    for start in sorted(done, key=lambda x: done[x][0])[:5]:
        best = start
        for _ in range(4):
            was = best
            for a, b in ((0, 1), (3, 4), (0, 3), (1, 6), (2, 5)):  # two at a time: they trade off
                near = lambda q: [x for x in choices[q] if abs(choices[q].index(x) - choices[q].index(best[q])) <= 2]
                trial = [tuple(x if q == a else y if q == b else z for q, z in enumerate(best)) for x in near(a) for y in near(b)]
                best = min(trial, key=score)
            if best == was:
                break
    sets = list(done.values())
    sets.sort(key=lambda x: x[0])
    print("\n== BEST ON OLD ROADS (mu, brake, slope, tyre, most, form, lag): error km/h old, old fast bends, new, new fast bends, hinted; agreement old, new")
    for x in sets[:10]:
        print(x[8], " ".join(f"{y:.1f}" for y in x[1:6]), f"{x[6]:.2f} {x[7]:.2f}")
    print("best on new roads:", (w := min(sets, key=lambda x: x[3] + x[4]))[8], " ".join(f"{y:.1f}" for y in w[1:6]))
    clean = (ran >= 4) & (n[:, 1] + n[:, 4] == 0)
    past = n[:, 1] + n[:, 4]
    for rank, x in enumerate(sets[:1] + sets[5:6]):
        s = simulate(X, *x[8])
        over = np.where(use, s / corner, 0).max(0)
        print(f"\n== FLAGS with {x[8]}: over corner speed from; old roads: bends, places, passes, past, over 1 m, clean places; new roads the same")
        for lo, hi in zip((0, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5), (1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 9)):
            cells = []
            for t in (fit, test):
                q = t & (over >= lo) & (over < hi)
                cells.append(f"{q.sum()} {len(set(key[q]))} {ran[q].sum()} {past[q].sum()} {off[q].sum()} {len(set(key[q & clean]) - set(key[t & ~clean & (past > 0)]))}")
            print(f"{lo}-{hi}: " + " | ".join(cells))
        if rank:
            continue
        name = lambda i: f"{info[i][0][-34:]} {info[i][1]}-{info[i][2]} R{info[i][11]} {info[i][13]:+.3f} {1 / max(info[i][14], 1e-4):.0f}"
        seen = set()
        print("\nclean, but over 1.25: bend, least radius, grade, crest radius; passes; over corner speed reckoned, measured")
        for i in np.argsort(-over):
            if over[i] < 1.25 or len(seen) >= 22:
                break
            if clean[i] and ran[i] >= 6 and not hinted[i] and key[i] not in seen:
                seen.add(key[i])
                print(name(i), f"; {ran[i]}; {over[i]:.2f} {real_over[i]:.2f}")
        seen = set()
        print("\n2 or more over 1 m past, but under 1.25: the same, with past and over 1 m")
        for i in np.argsort(-off):
            if off[i] < 2 or len(seen) >= 18:
                break
            if over[i] < 1.25 and not hinted[i] and key[i] not in seen:
                seen.add(key[i])
                print(name(i), f"; {ran[i]} {past[i]} {off[i]}; {over[i]:.2f} {real_over[i]:.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
