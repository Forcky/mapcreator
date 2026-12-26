"""Fetch the 1 m LiDAR tiles that were ordered from ELVIS, check them, and lay them out as builds read them.

    python3 scripts/fetch_lidar.py nsw <dir>/nsw-lidar             Mount Panorama (`nsw_lidar`)
    python3 scripts/fetch_lidar.py surveys <dir>/lidar-surveys     Queensland and the ACT (`lidar_surveys`)

It needs Python 3.10 or later and nothing else, so it runs on a host without mapcreator. `lidar_orders.json`, beside
this file, says what each order holds. ELVIS sends a zip by email and deletes it after about two days. There is no
lasting link, so keep a copy of the folder. From zips saved earlier:

    python3 scripts/fetch_lidar.py nsw <dir>/nsw-lidar --zips <folder of zips>

The check is on the tiles, not on the zip, so a new order passes if its area gives the same tiles. For any other order,
use `mirror_nsw_lidar.py` or `mirror_lidar_surveys.py`, which take any tiles and don't check them. Nothing is laid out
until all of an order's tiles match. Run again, it carries on where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date
from pathlib import Path, PurePosixPath

ORDERS = Path(__file__).with_name("lidar_orders.json")
LINK = "https://elvis-downloads.s3.amazonaws.com/DATA_{}.zip"
DONE = "fetched.json"  # in the folder: the orders already laid out
PART = ".part"
BLOCK = 1 << 20
TRIES = 5


class Bad(Exception):
    """An order that can't be used, and why."""


def wanted(name: str, surveys: list[str]) -> str | None:
    """The survey a file belongs to, if builds want it: its tiles, and the metadata page NSW wants with each copy."""
    if not (name.endswith(".tif") or name.endswith("_Elevation_Metadata.html")):
        return None
    return next((s for s in surveys if name.startswith(s + "_")), None)


def unpack(archive: Path, surveys: list[str], into: Path) -> tuple[dict[str, str], str]:
    """Unpack the wanted files to `into`/<survey>/; {name: sha256}, and the day ELVIS packed them."""
    got, days = {}, []
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            name = PurePosixPath(info.filename).name  # never a path from the zip
            survey = wanted(name, surveys)
            if survey is None:
                continue
            (into / survey).mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with z.open(info) as src, open(into / survey / name, "wb") as out:
                while block := src.read(BLOCK):
                    digest.update(block)
                    out.write(block)
            got[name] = digest.hexdigest()
            days.append(date(*info.date_time[:3]).isoformat())
    return got, min(days, default="")


def digest_of(files: dict[str, str]) -> str:
    """One checksum for a set of files: over each one's name and sha256, in the order of their names."""
    return hashlib.sha256("".join(f"{sha}  {name}\n" for name, sha in sorted(files.items())).encode()).hexdigest()


def download(url: str, to: Path, size: int) -> None:
    """Download `url`, carrying on after a dropped connection."""
    failed = None
    for attempt in range(TRIES):
        have = to.stat().st_size if to.exists() else 0
        if have >= size:
            break
        try:
            ask = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
            with urllib.request.urlopen(ask, timeout=60) as r, open(to, "ab" if r.status == 206 else "wb") as out:
                shutil.copyfileobj(r, out, BLOCK)
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                raise Bad("its link has gone (ELVIS keeps a zip about two days): use --zips with a saved copy or a new order") from e
            failed = e
        except OSError as e:
            failed = e
        if attempt < TRIES - 1 and (to.stat().st_size if to.exists() else 0) < size:
            time.sleep(2 ** attempt)
    have = to.stat().st_size if to.exists() else 0
    if have != size:
        to.unlink(missing_ok=True) if have > size else None
        raise Bad(f"got {have:,} of {size:,} bytes" + (f" ({failed})" if failed else ""))


def lay_out(root: Path, order: dict, archives: list[Path], extracted: bool) -> None:
    """Check an order's files and move them into place."""
    stage = root / PART / "files"
    shutil.rmtree(stage, ignore_errors=True)
    why = "no zip holds its tiles"
    for archive in archives:
        try:
            files, day = unpack(archive, order["surveys"], stage)
        except (zipfile.BadZipFile, EOFError) as e:
            files, day, why = {}, "", f"{archive.name} is damaged ({e})"
        if files and digest_of(files) == order["sha256"]:
            break
        if files and len(archives) == 1:
            why = f"its {len(files)} files aren't the {order['files']} expected"
        shutil.rmtree(stage, ignore_errors=True)
    else:
        raise Bad(why)
    for folder in sorted(stage.iterdir()):
        to = root / folder.name
        to.mkdir(exist_ok=True)
        to.chmod(0o755)
        for f in sorted(folder.iterdir()):
            f.chmod(0o644)  # builds run as another user
            os.replace(f, to / f.name)
        if extracted:  # NSW's licence wants the day of extraction in the credit: the earliest, as orders are joined
            side = to / "source.json"
            if side.exists():
                day = min(day, json.loads(side.read_text(encoding="utf-8"))["extracted"])
            side.write_text(json.dumps({"extracted": day}) + "\n", encoding="utf-8")
            side.chmod(0o644)
    shutil.rmtree(stage)


def fetch(root: Path, orders: list[dict], *, zips: Path | None = None, extracted: bool = False) -> list[str]:
    """Lay out every order that isn't yet; what went wrong, a line for each that failed."""
    root.mkdir(parents=True, exist_ok=True)
    part, done = root / PART, root / DONE
    part.mkdir(exist_ok=True)
    have = json.loads(done.read_text(encoding="utf-8")) if done.exists() else {}
    wrong = []
    for order in orders:
        place = order["place"]
        if have.get(place) == order["sha256"]:
            print(f"{place}: already here")
            continue
        archive = part / f"{place}.zip"
        try:
            if zips is None:
                free, needs = shutil.disk_usage(root).free, order["bytes"] * 2
                if free < needs:
                    raise Bad(f"needs {needs / 1e9:.1f} GB free, and there's {free / 1e9:.1f}")
                print(f"{place}: downloading {order['bytes'] / 1e6:,.0f} MB", flush=True)
                download(LINK.format(order["job"]), archive, order["bytes"])
            lay_out(root, order, [archive] if zips is None else sorted(zips.glob("*.zip")), extracted)
        except Bad as e:
            wrong.append(f"{place}: {e}")
            continue
        finally:
            if zips is None and archive.exists() and archive.stat().st_size >= order["bytes"]:
                archive.unlink()
        have[place] = order["sha256"]
        done.write_text(json.dumps(have, indent=1) + "\n", encoding="utf-8")
        print(f"{place}: {order['files']} files match, laid out", flush=True)
    if not wrong:
        shutil.rmtree(part)
    return wrong


def main(argv=None) -> int:
    sets = json.loads(ORDERS.read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("set", choices=sorted(sets))
    ap.add_argument("folder", type=Path)
    ap.add_argument("--zips", type=Path, help="a folder of zips already downloaded, instead of ELVIS's links")
    args = ap.parse_args(argv)
    wrong = fetch(args.folder, sets[args.set], zips=args.zips, extracted=args.set == "nsw")
    for line in wrong:
        print(line, file=sys.stderr)
    if not wrong:
        size = sum(f.stat().st_size for f in args.folder.rglob("*") if f.is_file())
        print(f"complete: {args.folder} ({size / 1e9:.2f} GB)")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
