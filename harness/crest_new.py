"""TEMPORARY, not for merging: where the new rule for crests (`ai_line.crest_hints`) would slow AI cars on the roads already
raced, and how the cars got through there without it.

    python harness/crest_new.py races.zip > new.txt

Reads the zip only and writes text only, as crest_slide.py, which it builds on. No game. About a minute, 2 GB.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crest_slide import SEG, builds, tally  # noqa: E402
from mapcreator.core import ai_line  # noqa: E402


def main(path):
    places, metres, lost, spent, everywhere = {}, 0.0, 0.0, 0.0, {}
    lines = set()
    for b in builds(path):
        L = b["line"]
        line = L.line
        now = ai_line.grip_hints(line)
        now += ai_line.entry_hints(line, now)
        found = ai_line.crest_hints(line, now)
        given = np.minimum(ai_line._hint_paces(L.s, now), L.hint)
        if L.line.length.tobytes() not in lines:
            lines.add(L.line.length.tobytes())
            metres += L.s[-1]
            was = ai_line.entry_speeds(L.R, L.g, L.k, given)[1:]
            new = ai_line.entry_speeds(L.R, L.g, L.k, np.minimum(given, ai_line._hint_paces(L.s, found)))[1:]
            spent += (1 / np.maximum(was, 1)).sum()
            lost += (1 / np.maximum(new, 1) - 1 / np.maximum(was, 1)).sum()
        count, seen = tally(b)
        got = everywhere.setdefault(b["new"], np.zeros((2, 3), int))
        got += count.sum(0)
        for h in found:
            q = slice(int((h.at - 30) // SEG), int((h.end + 60) // SEG) + 1)
            n = np.vstack([count[q, :, 0].max(0)[None], count[q, :, 1:].sum(0).T]).T  # passes; past; over 1 m
            raced = L.hint[int(h.start):int(h.end)].min()
            key = (round(h.crest_radius_m / 10), round(h.radius_m / 5), raced > 0.99)
            p = places.setdefault(key, dict(h=h, name=b["name"], n=np.zeros((2, 3), int), raced=raced, new=b["new"], builds=0,
                                            v=[], wide=[]))
            p["n"] += n
            p["builds"] += 1
            p["wide"].append(h.wide_m)
            v = seen[int(h.at // SEG)]
            if np.isfinite(v):
                p["v"].append(v * 3.6)
    print(f"{metres / 1000:.0f} km of different lines; the new hints cost {lost:.0f} of {spent:.0f} s")
    for k, n in everywhere.items():
        print("new roads" if k else "old roads", "in all: alone %d/%d/%d, near another %d/%d/%d" % tuple(n.ravel()))
    print("\n== Each place: line, builds, hint from-to, pace, crest at; bend's least radius, crest radius; wide m; km/h over the crest reckoned -> with "
          "the hint, measured; hint raced with; passes/past the edge/over 1 m on their own; near another")
    for p in sorted(places.values(), key=lambda p: (-p["n"][:, 1].sum(), -p["n"][:, 0].sum())):
        h, n = p["h"], p["n"]
        print(f"{'NEW ' if p['new'] else ''}{p['name'][-30:]} x{p['builds']} {h.start:.0f}-{h.end:.0f} {h.pace:.2f} at {h.at:.0f}; R{h.radius_m:.0f} {h.crest_radius_m:.0f}; "
              f"{min(p['wide']):.1f}-{max(p['wide']):.1f}; {h.ai_kmh:.0f}->{h.road_kmh:.0f}, {np.median(p['v']) if p['v'] else 0:.0f}; {p['raced']:.2f}; "
              f"{n[0, 0]}/{n[0, 1]}/{n[0, 2]}; {n[1, 0]}/{n[1, 1]}/{n[1, 2]}")


if __name__ == "__main__":
    main(sys.argv[1])
