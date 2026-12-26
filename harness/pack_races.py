"""Temporary, for one investigation (AI cars misjudging crests): packs logged races into one small file. Read-only.

    python pack_races.py OUT.zip FOLDER [FOLDER ...]

Each FOLDER holds one subfolder per track layout, each with its fast_lane.ai, its ai_hints.ini and its race logs at any
depth, as harness/bend_report.py reads them. Writes the two files as they are, and each race as whole centimetres.
"""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

# t, car, x, y, z, km/h, laps, gas, brake, steer: the column of each in the two csv formats, or None
ALL = (0, 1, 2, 3, 4, 5, 7, None, None, None)
LOG = (0, 1, 2, 3, 4, 6, 11, 16, 17, 18)
SCALE = np.array([100, 1, 100, 100, 100, 10, 1, 100, 100, 100], float)


def csv(parent, pattern, cols):
    use = [c for c in cols if c is not None]
    rows = []
    for p in sorted(parent.glob(pattern)):
        try:
            if p.stat().st_size:
                rows.append(np.loadtxt(p, delimiter=",", usecols=use, ndmin=2))
        except ValueError as err:
            print("  a bad row in", p.name, err)
    if not rows:
        return None
    got = np.concatenate(rows)
    out = np.zeros((len(got), 10))
    out[:, [i for i, c in enumerate(cols) if c is not None]] = got
    return out


def js(p):
    d = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(d, dict) and d.get("samples"):
        return np.array([[s["t"], i, *c["pos"], c["kmh"], c.get("laps") or 0, 0, 0, 0]
                         for s in d["samples"] for i, c in enumerate(s["cars"])], float)
    if isinstance(d, dict) and d.get("rows") and "cols" in d:
        k = [d["cols"].index(c) for c in ("t", "car", "x", "z", "kmh", "laps")]
        r = np.array([[x[j] or 0 for j in k] for x in d["rows"]], float)
        z = np.zeros(len(r))
        return np.column_stack([r[:, 0], r[:, 1], r[:, 2], z, r[:, 3], r[:, 4], r[:, 5], z, z, z])
    return None


def thin(a):
    """At most a sample each 0.1 s for each car."""
    a = a[np.lexsort((a[:, 0], a[:, 1]))]
    slot = np.floor(a[:, 0] / 0.1 + 1e-6)
    return a[np.r_[True, (np.diff(slot) != 0) | (np.diff(a[:, 1]) != 0)]]


def main():
    races = 0
    with zipfile.ZipFile(sys.argv[1], "w", zipfile.ZIP_LZMA) as z:
        for top in map(Path, sys.argv[2:]):
            for f in sorted(x for x in top.iterdir() if x.is_dir()):
                line = next(f.rglob("fast_lane.ai"), None)
                if line is None:
                    print("no fast_lane.ai:", f.name)
                    continue
                name = f"{top.name}/{f.name}"
                z.writestr(f"{name}/fast_lane.ai", line.read_bytes())
                ini = next(f.rglob("ai_hints.ini"), None)
                z.writestr(f"{name}/ai_hints.ini", ini.read_bytes() if ini else b"")
                found = []
                for pattern, cols in (("all_*.csv", ALL), ("log_*.csv", LOG)):
                    for parent in sorted({p.parent for p in f.rglob(pattern)}):
                        found.append((parent.name, csv(parent, pattern, cols)))
                for p in sorted(f.rglob("*.json")):
                    try:
                        found.append((p.stem, js(p)))
                    except Exception as err:  # noqa: BLE001
                        print("  skipped", p.name, type(err).__name__)
                n = 0
                for i, (what, a) in enumerate(found):
                    if a is None or not len(a):
                        continue
                    a = np.rint(np.nan_to_num(thin(a)) * SCALE).astype("<i4")
                    d = np.diff(a, axis=0, prepend=0)  # each car's own steps, small whole numbers
                    b = io.BytesIO()
                    np.save(b, d.T)
                    z.writestr(f"{name}/{i:02d}_{re.sub('[^A-Za-z0-9_-]', '_', what)}.npy", b.getvalue())
                    n += 1
                races += n
                print(f"{f.name}: {n} races", flush=True)
    print(races, "races,", Path(sys.argv[1]).stat().st_size, "bytes")


if __name__ == "__main__":
    main()
