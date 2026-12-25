"""Working script for one investigation (AI cars running off bends): do cars run wide where the line apexes early,
whichever way the road slopes? Reads the same folder as bend_report.py."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bend_report import Build, ai_line  # noqa: E402


def main():
    seen, places = set(), {}
    for f in sorted(x for x in Path(sys.argv[1]).iterdir() if x.is_dir() and "block" not in x.name):
        try:
            b = Build(f)
            for r in b.races:
                key = (r.xz.shape[1], round(float(r.t[-1]) / 3), b.name[-20:])
                if key in seen and len(b.races) > 1 and f.name.startswith("pr1"):
                    continue  # the same race in two formats
                seen.add(key)
                b.read(r)
        except Exception as err:  # noqa: BLE001
            print("skipped", f.name, type(err).__name__, err)
            continue
        line = ai_line.read(next(f.rglob("fast_lane.ai")))
        s = b.s

        def at(k):
            return np.interp(s, line.length, line.extra[:, k])

        def early(grade):
            return ai_line.exit_stretches(s, np.maximum(at(4), 1.0), np.sign(at(8)), grade, at(5), at(6))

        down = early(b.grade)
        every = early(np.full(len(s), -0.01))
        for (i0, i1), ps in zip(b.bends, b.passes):
            if not ps or s[i0] < 250:
                continue
            x = next((e for e in every if e.start < s[i1 - 1] and e.end > s[i0]), None)
            kind = "none"
            if x is not None:
                kind = ("down" if any(abs(e.start - x.start) < 1 for e in down) else "level or up") + (
                    ", short of room" if x.room < ai_line.EXIT_CLEARANCE_M - 0.1 else ", has room")
            mid = b.xz[(i0 + i1) // 2]
            p = places.setdefault((kind, int(mid[0] // 60), int(mid[1] // 60), b.name.split("__")[-1], round(s[-1] / 200)),
                                  dict(n=0, wide=0, wide1=0, out=0, names=[], s=s[i0], r=b.model["radius"][i0:i1].min(),
                                       g=b.grade[i0:i1].mean(), hint=1.0, room=9.0))
            w = np.array([y[0] for y in ps]) + 0.85
            p["n"] += len(ps)
            p["wide"] += int((w > 0).sum())
            p["wide1"] += int((w > 1).sum())
            p["out"] += sum(y[3] for y in ps)
            p["names"].append(b.name)
            p["hint"] = min(p["hint"], b.hint[i0:i1].min())
            if x is not None:
                p["room"] = min(p["room"], x.room)
    print("bends by kind of apex: places, passes, past the edge, over 1 m past, out")
    for kind in sorted({k[0] for k in places}):
        q = [v for k, v in places.items() if k[0] == kind]
        n = sum(v["n"] for v in q)
        print(f"  {kind}: {len(q)}, {n}, " + ", ".join(f"{sum(v[c] for v in q)} ({100 * sum(v[c] for v in q) / n:.1f}%)" for c in ("wide", "wide1", "out")))
    print("each early apex short of room:")
    for k, v in sorted(places.items(), key=lambda z: -z[1]["wide"] / z[1]["n"]):
        if "short" in k[0]:
            print(f"  {k[0].split(',')[0]} {v['names'][0][-40:]} (+{len(v['names']) - 1}) {v['s']:.0f} m R{v['r']:.0f} {v['g'] * 100:+.1f}% room {v['room']:.1f} "
                  f"hint {v['hint']:.2f}: {v['n']} passes, {v['wide']} past, {v['wide1']} over 1 m, {v['out']} out")
    print("bends with no early apex where 20% or more ran past the edge (5 passes or more):")
    for k, v in sorted(places.items(), key=lambda z: -z[1]["wide"] / z[1]["n"]):
        if k[0] == "none" and v["n"] >= 5 and v["wide"] >= 0.2 * v["n"]:
            print(f"  {v['names'][0][-40:]} (+{len(v['names']) - 1}) {v['s']:.0f} m R{v['r']:.0f} {v['g'] * 100:+.1f}% hint {v['hint']:.2f}: "
                  f"{v['n']} passes, {v['wide']} past, {v['wide1']} over 1 m, {v['out']} out")


if __name__ == "__main__":
    main()
