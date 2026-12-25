"""When a car behind another runs wide, does it slide or does it steer? Read-only; layout as for harness/follow.py.

    python follow3.py REPO FOLDER [FOLDER ...]

For every pass that ended over 1 m past the edge, from where the car first was 0.5 m further out than the bend's free
cars: how hard it was turning and braking (from its path), and the angle between its nose and its path, next to the
free cars at the same metres. At the tyres' limit it slides: about 1 g or more in all. Well under that it let go of
the bend itself: steered out, or straightened up.
"""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) / "harness"))
from bend_report import Build, _pivot, ai_line  # noqa: E402

BINS = np.arange(-40, 61, 5)  # metres from where it first left the free cars' path


def looks(folder):
    """The way each car's nose points, by race name, on the same clock as bend_report's races."""
    out = {}
    for pattern, cols in (("all_*.csv", (0, 1, 12, 13)), ("log_*.csv", (0, 1, 19, 20))):
        for parent in sorted({p.parent for p in folder.rglob(pattern)}):
            try:
                rows = [np.loadtxt(p, delimiter=",", usecols=cols, ndmin=2) for p in sorted(parent.glob(pattern)) if p.stat().st_size]
            except (ValueError, IndexError):
                continue
            if rows:
                a = np.concatenate(rows)
                out[parent.name] = _pivot(parent.name, np.column_stack([a, a[:, :2] * 0])).xz
    for p in folder.rglob("*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict) and d.get("samples") and all("look" in c for c in d["samples"][0]["cars"]):
            n = max(len(x["cars"]) for x in d["samples"])
            out[p.name] = np.array([[(c["look"][0], c["look"][2]) for c in x["cars"]] for x in d["samples"] if len(x["cars"]) == n], float)
    return out


def motion(t, xz):
    """Turning and slowing (g, + turning left in the logs' axes, + slowing) from the path, by a parabola over 0.5 s."""
    turn, slow, way = (np.full(len(t), np.nan) for _ in range(3))
    for i in range(len(t)):
        on = np.abs(t - t[i]) <= .5
        if on.sum() < 5 or t[on][-1] - t[on][0] < .7:
            continue
        u = t[on] - t[i]
        cx, cz = np.polyfit(u, xz[on, 0], 2), np.polyfit(u, xz[on, 1], 2)
        vx, vz, ax, az = cx[1], cz[1], 2 * cx[0], 2 * cz[0]
        v = np.hypot(vx, vz)
        if v > 5:
            turn[i], slow[i], way[i] = (vx * az - vz * ax) / v / 9.81, -(vx * ax + vz * az) / v / 9.81, np.arctan2(vz, vx)
    return turn, slow, way


free, wide = defaultdict(list), []
for folder in sys.argv[2:]:
    for f in sorted(x for x in Path(folder).iterdir() if x.is_dir() and "block" not in x.name):
        try:
            b = Build(f)
            raw, ini = next(f.rglob("fast_lane.ai")), next(f.rglob("ai_hints.ini"), None)
            key = hashlib.sha1(raw.read_bytes() + (ini.read_bytes() if ini else b"")).hexdigest()
            look = looks(f)
            total = b.s[-1]
            for r in b.races:
                if np.median(np.diff(r.t)) > .3:
                    continue  # logged once a second: too coarse
                n = r.xz.shape[1]
                _, at = b.tree.query(r.xz.reshape(-1, 2))
                at = at.reshape(len(r.t), n)
                v = r.xz - b.xz[at]
                lat = b.t[at][..., 0] * v[..., 1] - b.t[at][..., 1] * v[..., 0]
                s = b.s[at]
                nose = look.get(r.name)
                if nose is not None and nose.shape != r.xz.shape:
                    nose = None
                for c in range(n):
                    go = np.flatnonzero(r.kmh[:, c] > 5)
                    if not len(go):
                        continue
                    done = np.flatnonzero(r.laps[:, c] > 0)
                    far = int(done[0]) if len(done) else int(np.argmax(np.where(np.arange(len(r.t)) >= go[0], s[:, c], -1)))
                    near = np.linalg.norm(r.xz - r.xz[:, c][:, None], axis=2)
                    near[:, c] = np.inf
                    gap = np.where(near < 60, s - s[:, c][:, None], np.nan)
                    ahead = np.where(gap >= 4, gap, np.inf).min(axis=1)
                    behind = np.where(gap <= -4, -gap, np.inf).min(axis=1)
                    beside = np.where(np.abs(gap) < 4, near, np.inf).min(axis=1)
                    use = np.arange(go[0], far + 1)
                    for k, (i0, i1) in enumerate(b.bends):
                        if b.s[i0] < 400 or b.s[i0] > total - 500 or b.model["radius"][i0:i1].min() > 180:
                            continue
                        q = use[(at[use, c] >= i0) & (at[use, c] < i1 + 20)]
                        if len(q) < 3:
                            continue
                        hand = b.hand[(i0 + i1) // 2]
                        over = (-lat[q, c] * hand - b.room[at[q, c]] + .85).max()
                        a = int(np.searchsorted(r.t, r.t[q[0]] - 3))
                        pre = np.arange(a, q[0] + 1)
                        A, Z, S = ahead[pre].min(), behind[pre].min(), beside[pre].min()
                        kind = "beside" if S < 6 else "follow" if A < 15 else "free" if A >= 30 and Z >= 15 else "other"
                        if not (over > 1 or (kind == "free" and over < 0 and len(free[key, k]) < 12)):
                            continue
                        w = np.arange(max(a, 0), min(q[-1] + 10, len(r.t)))
                        turn, slow, way = motion(r.t[w], r.xz[w, c])
                        slip = np.full(len(w), np.nan)
                        if nose is not None:
                            d = np.arctan2(nose[w, c, 1], nose[w, c, 0]) - way
                            d = np.degrees((d + np.pi) % (2 * np.pi) - np.pi)
                            slip = np.abs(d if np.nanmedian(np.abs(d)) < 90 else (d + 360) % 360 - 180)
                        row = dict(s=s[w, c], turn=np.abs(turn) if hand == 0 else turn * hand, slow=slow, slip=slip, y=-lat[w, c] * hand, v=r.kmh[w, c],
                                   ahead=ahead[w], kind=kind, who=f"{b.name[-34:]} {b.s[i0]:.0f} {r.name[-14:]} car {c}", key=(key, k))
                        (wide.append(row) if over > 1 else free[key, k].append(row))
        except Exception as err:  # noqa: BLE001
            print("skipped", f.name, type(err).__name__, err)

table = defaultdict(lambda: defaultdict(list))
lines = []
sign = 1.0
every = [x for q in free.values() for x in q]
if every and np.nanmean([np.nanmean(x["turn"]) for x in every]) < 0:
    sign = -1.0
for x in wide:
    q = free[x["key"]]
    if len(q) < 3:
        continue
    grid = np.arange(x["s"].min(), x["s"].max(), 5.0)

    def on(p, k):
        o = np.argsort(p["s"], kind="stable")
        return np.interp(grid, p["s"][o], p[k][o], left=np.nan, right=np.nan)

    with np.errstate(all="ignore"):
        base = {k: np.nanmedian([on(p, k) for p in q], axis=0) for k in ("turn", "slow", "slip", "y", "v")}
    me = {k: on(x, k) for k in ("turn", "slow", "slip", "y", "v", "ahead")}
    leave = np.flatnonzero(me["y"] - base["y"] > .5)
    if not len(leave):
        continue
    s0 = grid[leave[0]]
    for a in BINS[:-1]:
        i = np.flatnonzero((grid - s0 >= a) & (grid - s0 < a + 5))
        if len(i):
            i = i[0]
            table[x["kind"]][a].append((me["v"][i], base["v"][i], me["turn"][i] * sign, base["turn"][i] * sign, me["slow"][i], base["slow"][i],
                                        me["slip"][i], base["slip"][i], me["y"][i] - base["y"][i], me["ahead"][i]))
    i = np.flatnonzero((grid >= s0 - 10) & (grid <= s0 + 15))
    g = np.hypot(me["turn"][i], me["slow"][i])
    lines.append((x["kind"], f"  {x['who']} {x['kind']}: from {s0:.0f} m, {np.nanmean(me['v'][i]):.0f} km/h (free {np.nanmean(base['v'][i]):.0f}), turning "
                  f"{np.nanmean(me['turn'][i]) * sign:.2f} (free {np.nanmean(base['turn'][i]) * sign:.2f}), slowing {np.nanmean(me['slow'][i]):+.2f} "
                  f"({np.nanmean(base['slow'][i]):+.2f}), in all {np.nanmean(g):.2f} g, nose {np.nanmean(me['slip'][i]):.1f} deg ({np.nanmean(base['slip'][i]):.1f}), "
                  f"car ahead {np.nanmin(me['ahead'][i]) if np.isfinite(me['ahead'][i]).any() else -1:.0f} m"))
print(f"{len(wide)} passes over 1 m past the edge in finely logged races, {len(lines)} with 3 or more free passes to compare")
for kind, rows in table.items():
    print(f"\n{kind}: {max(len(v) for v in rows.values())} passes. Metres from where it left the free cars' path | n | medians: km/h own, free | turning g own, free | "
          "slowing g own, free | nose off path deg own, free | m further out | car ahead m")
    for a in BINS[:-1]:
        if len(rows[a]) >= 3:
            m = np.nanmedian(np.where(np.isfinite(rows[a]), rows[a], np.nan), axis=0)
            print(f"  {a:+4d} | {len(rows[a])} | {m[0]:.0f} {m[1]:.0f} | {m[2]:.2f} {m[3]:.2f} | {m[4]:+.2f} {m[5]:+.2f} | {m[6]:.1f} {m[7]:.1f} | {m[8]:+.1f} | {m[9]:.0f}")
print("\nEach follower (means from 10 m before to 15 m after)")
print("\n".join(t for k, t in lines if k == "follow"))
