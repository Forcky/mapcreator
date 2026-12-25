"""Working script for one investigation (AI cars running off bends): fits how fast AC's AI really comes into bends, and
ranks what the bends it leaves the road at have in common. Reads the same folder as bend_report.py."""

import argparse
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bend_report import Build, ai_line  # noqa: E402

G = 9.81


def profile(radius, grade, mu, brake, ellipse, top=200 / 3.6):
    v = np.minimum(np.sqrt(mu * G * radius), top).tolist()
    r, gr = radius.tolist(), grade.tolist()
    for i in range(1, len(v)):
        v[i] = min(v[i], math.sqrt(v[i - 1] ** 2 + 2 * max(4.5 - G * gr[i], 0.8)))
    for i in range(len(v) - 2, -1, -1):
        b = max(brake + G * gr[i], 3.0)
        if ellipse:
            b *= math.sqrt(max(1 - (min(v[i + 1] ** 2 / r[i], mu * G) / (mu * G)) ** 2, 0.0))
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * b))
    return np.array(v)


def auc(x, y):
    order = rankdata(x)
    a, b = y.sum(), (~y).sum()
    return (order[y].sum() - a * (a + 1) / 2) / max(a * b, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    folder = p.parse_args().folder
    groups = {}
    for f in sorted(x for x in folder.iterdir() if x.is_dir()):
        if "block" in f.name:
            continue
        try:
            b = Build(f)
            for r in b.races:
                b.read(r)
        except Exception as err:  # noqa: BLE001
            print("skipped", f.name, type(err).__name__, err)
            continue
        key = hashlib.md5(np.round(b.xz[::5], 2).tobytes() + np.round(b.hint, 2).tobytes()).hexdigest()
        groups.setdefault(key, []).append(b)
    print(len(groups), "different lines and hints")
    fits = {}
    rows = []
    for bs in groups.values():
        b = bs[0]
        m = b.model
        r = m["radius"]
        got = []  # index along, speed, alone, offset
        for x in bs:
            got += x.trace
        if not got:
            continue
        g = np.array(got)
        g = g[(g[:, 2] > 12) & (np.abs(g[:, 3]) < 1.5)]  # alone, near the line
        i, v = g[:, 0].astype(int), g[:, 1] / 3.6
        corner = np.sqrt(0.9 * G * r)
        for mu in (0.9, 1.0, 1.1, 1.2, 1.3):
            for brake in (8.0, 10.0, 12.0):
                for ell in (True, False):
                    for e in (0.0, 1.0):
                        if e == 0 and b.hint[b.s < b.s[-1] - 400].min() > 0.99:
                            q = None  # same as e = 1
                        else:
                            q = b.hint ** e
                        pr = profile(np.maximum(r * (1 if q is None else q ** 2), 1.0), b.grade, mu, brake, ell)
                        ratio = v / np.maximum(pr[i], 1)
                        # Slowing into a bend, in its tight part, and speeding up or flat out are told apart by the plan.
                        dv = np.gradient(m["speed"])
                        part = np.where(r[i] > 250, 3, np.where(dv[i] < -0.02, 0, np.where(dv[i] > 0.02, 2, 1)))
                        hinted = b.hint[i] < 0.995
                        for h in (0, 1):
                            for k in (0, 1):
                                on = (part == k) & (hinted == h)
                                if on.any():
                                    fits.setdefault((h, k, mu, brake, ell, e), []).append(ratio[on])
        late = profile(r, b.grade, 1.1, 10.0, False)
        for j, (i0, i1) in enumerate(b.bends):
            ps = [x for y in bs for x in y.passes[j]]
            if not ps:
                continue
            k = i0 + int(np.argmin(r[i0:i1]))
            back = max(k - 120, 0)
            w = slice(max(i0 - 30, 0), k + 10)
            wide = np.array([x[0] for x in ps]) + 0.85
            rows.append(dict(
                name=b.name, s=b.s[i0], n=len(ps), dropped=sum(x[3] for x in ps), near=sum(x[3] and x[2] for x in ps),
                wide=np.mean(wide > 0), wide1=np.mean(wide > 1), radius=r[k], hint=b.hint[i0:i1].min(),
                pace=m["pace"][i0:i1].min(), grade=b.grade[i0:i1].mean(), grade_in=b.grade[back:k + 1].mean(),
                crest_in=m["crest"][w].max(), crest_sum=float(m["crest"][w].sum()), fast=m["speed"][back:k + 1].max() * 3.6,
                shed=(m["speed"][back:k + 1].max() - m["speed"][k]) * 3.6, close=float(k - i0), length=float(i1 - i0),
                angle=float(np.sum(1 / r[i0:i1])) * 57.3, room=b.room[k], room_in=b.room[i0:k + 1].min(),
                late=float((late[i0:k + 1] / m["road"][i0:k + 1].clip(1)).max()),
                latg=float((late[i0:k + 1] ** 2 / r[i0:k + 1] / G).max()), corner=corner[k] * 3.6,
                load=float((1 - late[w] ** 2 * m["crest"][w] / G).min())))
    print("\nactual speed / profile, for (hinted, part 0 slowing 1 tight, mu, brake, ellipse, hint power): n, 10%, 50%, 90%, spread")
    for h in (0, 1):
        for k in (0, 1):
            best = []
            for key, x in fits.items():
                if key[:2] == (h, k) and (h == 1 or key[5] == 1):
                    q = np.percentile(np.concatenate(x), [10, 50, 90])
                    best.append((abs(q[1] - 1) + (q[2] - q[0]) / 2, key[2:], sum(map(len, x)), q))
            best.sort(key=lambda z: z[0])
            for _, key, n, q in best[:6] + [z for z in best[6:] if z[1] in ((0.9, 8.0, True, 1.0), (0.9, 8.0, True, 0.0))]:
                print(f"  {h},{k} mu {key[0]} brake {key[1]:.0f} ellipse {int(key[2])} power {key[3]:.0f}: {n}, "
                      f"{q[0]:.2f} {q[1]:.2f} {q[2]:.2f}")
    names = ("radius hint pace grade grade_in crest_in crest_sum fast shed close length angle room room_in late latg "
             "corner load").split()
    road = [x for x in rows if x["s"] > 250]
    w = np.repeat(np.arange(len(road)), [x["n"] for x in road])
    y = np.concatenate([np.arange(x["n"]) < x["dropped"] for x in road])
    y1 = np.concatenate([np.arange(x["n"]) < round(x["wide1"] * x["n"]) for x in road])
    print(f"\n{len(road)} bends, {len(y)} passes, {y.sum()} dropped, {y1.sum()} over 1 m past the edge. "
          "AUC (0.5 tells nothing; under 0.5 low values are the risky ones), dropped then wide:")
    for n in names:
        x = np.array([z[n] for z in road])[w]
        q = np.quantile(x, [0, 0.5, 0.75, 0.9, 0.96, 1]) if auc(x, y) >= 0.5 else np.quantile(x, [0, 0.04, 0.1, 0.25, 0.5, 1])
        rate = " ".join(f"{a:.3g}-{b:.3g}:{y[(x >= a) & (x <= b)].sum()}/{((x >= a) & (x <= b)).sum()}" for a, b in zip(q, q[1:]))
        print(f"  {n:9s} {auc(x, y):.2f} {auc(x, y1):.2f}  dropped/passes {rate}")
    cols = "radius hint pace grade grade_in crest_in fast shed close angle room late latg load".split()
    print("\nbend: from m, passes, dropped (near a car), share over 1 m wide, then " + " ".join(cols))
    order = sorted(road, key=lambda z: (-z["dropped"], -z["wide1"] * z["n"]))
    for x in order[:70]:
        print(f"  {x['name'][-34:]} {x['s']:.0f}: {x['n']} {x['dropped']} ({x['near']}) {x['wide1']:.2f} | "
              + " ".join(f"{x[c]:.3g}" for c in cols))


if __name__ == "__main__":
    main()
