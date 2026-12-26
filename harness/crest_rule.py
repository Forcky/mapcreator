"""TEMPORARY, not for merging: which reckoning of the AI's speed picks out the bends where its cars run wide.

    python harness/crest_rule.py races.zip > rule.txt

Reads the zip only and writes text only, as crest_report.py, which it builds on. A few minutes, about 2 GB.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crest_report import G, STEP, builds, cars_of, free, places, plan  # noqa: E402
from mapcreator.core import ai_line  # noqa: E402

END_M = 450  # the end of a point-to-point line, where hints stop the cars


def bends_of(L):
    """Stretches of radius up to 250 m, 10 m or more long, joined over gaps under 10 m, clear of a line's ends."""
    on = L.R <= 250
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    out = []
    for a, b in zip(e[::2], e[1::2]):
        same = out and a - out[-1][1] < 10 and L.turn[a] == L.turn[out[-1][1] - 1]
        if same:
            out[-1][1] = b
        else:
            out.append([a, b])
    last = len(L.s) - (0 if L.closed else END_M)
    return [(a, b) for a, b in out if b - a >= 10 and a > 60 and b < last]


def passes(b, bends):
    """For each bend, its passes by cars on their own and by cars near another: (count, wide, off) each."""
    L = b["line"]
    which = np.full(len(L.s), -1)
    for q, (s0, s1) in enumerate(bends):
        which[s0:min(s1 + 30, len(which))] = q
    out = np.zeros((len(bends), 2, 3), int)
    for _, a in b["races"]:
        r = cars_of(L, a)
        if r is None:
            continue
        i, lat, v, live, ahead, near = r
        for c in range(i.shape[1]):
            k = np.flatnonzero(live[:, c] & (v[:, c] > 5))
            if len(k) < 3:
                continue
            w = which[i[k, c]]
            cut = np.flatnonzero(np.diff(w) != 0) + 1
            for run in np.split(k, cut):
                q = which[i[run[0], c]]
                if q < 0 or len(run) < 2:
                    continue
                s0, s1 = bends[q]
                if i[run[0], c] > s0 + 0.4 * (s1 - s0):
                    continue
                p = i[run, c]
                past = np.where(lat[run, c] > 0, lat[run, c] - L.right[p], -lat[run, c] - L.left[p]).max()
                alone = ahead[run, c].min() > 20 and near[run, c].min() > 9
                out[q, 0 if alone else 1] += (1, past > 0, past > 1)
    return out


def drive(L, p, tyre, most):
    """A car all along the line behind the plan `p`: it brakes with what turning, a crest and the slope leave."""
    R, g, k, p, v = L.R.tolist(), L.g.tolist(), L.k.tolist(), p.tolist(), float(p[0])
    out = [v]
    for i in range(len(p) - 1):
        if v > p[i + 1]:
            load = max(1 - v * v * k[i] / G, 0.05)
            grip = tyre * G * load
            b = min(most * load, max(grip * grip - min(v * v / R[i], 0.98 * grip) ** 2, 0.0) ** 0.5)
            v = max(max(v * v - 2 * (b + G * g[i]), 0.0) ** 0.5, p[i + 1])
        else:
            v = min((v * v + 2 * max(4.0 - G * g[i], 0.3)) ** 0.5, p[i + 1])
        out.append(v)
    return np.array(out)


def auc(score, bad, good):
    """The chance that a bad pass's bend scores over a good pass's."""
    o = np.argsort(score, kind="stable")
    s, bad, good = score[o], bad[o].astype(float), good[o].astype(float)
    if bad.sum() < 5:
        return np.nan
    edge = np.r_[True, np.diff(s) > 1e-9]
    group = np.cumsum(edge) - 1
    B, H = np.bincount(group, bad), np.bincount(group, good)
    under = np.cumsum(H) - H
    return float(np.sum(B * (under + H / 2)) / bad.sum() / good.sum())


def main(path):
    rows, scores, where = [], [], []
    names = None
    B = builds(path)
    for b in B:
        L = b["line"]
        found = bends_of(L)
        if not found:
            continue
        free(b)
        n = passes(b, found)
        at = np.arange(len(b["v"])) * STEP
        seen = np.isfinite(b["v"])
        real = np.interp(L.s, at[seen], b["v"][seen]) if seen.sum() > 5 else np.full(len(L.s), np.nan)
        real[~np.interp(L.s, at, seen.astype(float)).astype(bool)] = np.nan
        corner = np.sqrt(0.9 * G * L.R) * L.hint
        now = plan(L, 0.9, 8, 1, 1)
        now = ai_line.arrival_speeds(L.s, now, L.g, L.k)
        speeds = {"measured": real, "today": now}
        for mu, brake, tyre, most in ((1.0, 8, 1.3, 11), (1.0, 9, 1.3, 11), (1.0, 10, 1.3, 11), (1.0, 9, 1.2, 10), (1.0, 10, 1.4, 12), (1.0, 10, 1.2, 10)):
            speeds[f"{mu}/{brake}/{tyre}/{most}"] = drive(L, plan(L, mu, brake, 0, 0), tyre, most)
        # Today's pace, the crown and banking left out: they aren't in the file.
        load = 1 - now ** 2 * L.k / G
        left = G * (0.9 * load - np.maximum(-L.g, 0))
        pace = np.sqrt(np.clip(left / (now ** 2 / L.R), 0, 1))
        top = 0 if "ai_races_new" not in b["path"] and "ai_races2" not in b["path"] else 1
        for (s0, s1), c in zip(found, n):
            m = slice(s0, s1)
            one = {"today's pace": 1 / max(pace[m].min(), 0.05)}
            for k, v in speeds.items():
                share = v[m] ** 2 / L.R[m] / G / np.maximum(1 - v[m] ** 2 * L.k[m] / G + np.minimum(L.g[m], 0), 0.1)
                bad = not np.isfinite(v[m]).any()
                one[k + " over corner"] = np.nan if bad else np.nanmax(v[m] / corner[m])
                one[k + " grip used"] = np.nan if bad else np.nanmax(share)
                one[k + " time over 1.1"] = np.nan if bad else np.nansum((share > 1.1) / np.maximum(v[m], 3))
            names = names or list(one)
            rows.append((top, L.hint[max(s0 - 30, 0):s1].min(), *c.ravel(), L.R[m].min(), L.g[m].mean(), L.k[max(s0 - 60, 0):s1].max(), s1 - s0))
            scores.append([one[k] for k in names])
            where.append((b["names"][0], s0, s1))
    r, x = np.array(rows, float), np.array(scores, float)
    ok = (r[:, 1] > 0.99) & np.isfinite(x).all(1) & (r[:, 2] + r[:, 5] > 0)
    print(f"{len(r)} bends, {ok.sum()} without a hint and seen by free cars. Old roads (fit) {int((ok & (r[:, 0] == 0)).sum())}, new (test) {int((ok & (r[:, 0] == 1)).sum())}")
    for t, name in ((0, "old"), (1, "new")):
        q = ok & (r[:, 0] == t)
        print(name, "alone: passes, past the edge, over 1 m past", r[q, 2:5].sum(0).astype(int), "near another", r[q, 5:8].sum(0).astype(int))
    print("\n== AUC, alone past / alone over 1 m / near past / near over 1 m, old roads then new; then with a crest under 600 m near, all roads")
    for j, k in enumerate(names):
        cells = []
        for q in (ok & (r[:, 0] == 0), ok & (r[:, 0] == 1), ok & (r[:, 10] > 1 / 600)):
            cells.append(" ".join(f"{auc(x[q, j], r[q, w], r[q, a] - r[q, w]):.2f}" for a, w in ((2, 3), (2, 4), (5, 6), (5, 7))))
        print(f"{k}: " + " | ".join(cells))
    print("\n== BY SCORE, unhinted bends: bends; passes alone, % past, % over 1 m; passes near, % past, % over 1 m")
    for k, edges in (("measured over corner", (0, .95, 1, 1.05, 1.1, 1.15, 1.2, 1.3, 9)), ("measured grip used", (0, .7, .8, .9, 1, 1.1, 1.2, 1.3, 1.5, 99)),
                     ("today's pace", (0, 1.001, 1.03, 1.06, 1.11, 1.2, 1.4, 99)), ("1.0/9/1.3/11 grip used", (0, .8, .9, 1, 1.1, 1.2, 1.3, 1.5, 99)),
                     ("1.0/10/1.2/10 grip used", (0, .8, .9, 1, 1.1, 1.2, 1.3, 1.5, 2, 99))):
        print(k)
        for lo, hi in zip(edges, edges[1:]):
            q = ok & (x[:, names.index(k)] >= lo) & (x[:, names.index(k)] < hi)
            c = r[q, 2:8].sum(0)
            pc = lambda a, d: f"{100 * a / d:.1f}" if d else "-"
            print(f" {lo}-{hi}: {q.sum()}; {c[0]:.0f} {pc(c[1], c[0])} {pc(c[2], c[0])}; {c[3]:.0f} {pc(c[4], c[3])} {pc(c[5], c[3])}")
    print("\n== THE SAME NUMBER OF BENDS FLAGGED: for the worst 1, 2, 4% of unhinted bends by each score: over 1 m past caught of all, clean bends (4 passes or more, none past) flagged")
    allq = np.flatnonzero(ok)
    off = r[:, 4] + r[:, 7]
    clean = (r[:, 2] + r[:, 5] >= 4) & (r[:, 3] + r[:, 6] == 0)
    for j, k in enumerate(names):
        o = allq[np.argsort(-x[allq, j], kind="stable")]
        print(f"{k}: " + " | ".join(f"{off[o[:n]].sum():.0f}/{off[allq].sum():.0f}, {clean[o[:n]].sum()}/{n}" for n in (len(allq) // 100, len(allq) // 50, len(allq) // 25)))
    print("\n== WORST BENDS by passes over 1 m past: line, metres, hint, least radius, grade, crest radius; alone passes/past/over 1 m, near the same; "
          "over corner speed measured, today, 1.0/9/1.3/11; grip used the same; today's pace")
    pick = [names.index(k) for k in ("measured over corner", "today over corner", "1.0/9/1.3/11 over corner", "measured grip used", "today grip used", "1.0/9/1.3/11 grip used")]
    for i in np.argsort(-off, kind="stable")[:40]:
        n, s0, s1 = where[i]
        c = r[i, 2:8].astype(int)
        print(f"{n[-32:]} {s0}-{s1} h{r[i, 1]:.2f} R{r[i, 8]:.0f} {r[i, 9]:+.3f} {1 / max(r[i, 10], 1e-4):.0f}; {c[0]}/{c[1]}/{c[2]} {c[3]}/{c[4]}/{c[5]}; "
              + " ".join(f"{x[i, j]:.2f}" for j in pick) + f" {1 / x[i, 0]:.2f}")
    places([b for b in B if "v" in b], (("adelint_after__main", 1300, 1400), ("adelint_after__main", 1790, 1900), ("bend__int", 2550, 2700), ("wanneroo", 1220, 1400),
                                        ("barbagallo", 1220, 1400), ("lyell_highway__reverse", 13860, 14020)))


if __name__ == "__main__":
    main(sys.argv[1])
