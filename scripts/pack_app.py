"""Zip the on-screen app (`app/MapCreatorRoads`) for the website.

    python scripts/pack_app.py

Run it after any change to the app, and commit the zip: the site serves it as a plain file. The zip holds the app's folder
from `apps/lua` down, so it unzips into the game's own folder and Content Manager can install it. The same sources give the
same zip.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "MapCreatorRoads"
OUT = ROOT / "src" / "mapcreator" / "service" / "static" / "vendor" / "roads-app" / "MapCreatorRoads.zip"


def files() -> dict[str, bytes]:
    """What the zip holds: each file's name in it, and its contents."""
    return {f"apps/lua/{APP.name}/{p.name}": p.read_bytes() for p in sorted(APP.iterdir()) if p.is_file()}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT, "w") as z:
        for name, data in files().items():
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1000:.0f} KB")


if __name__ == "__main__":
    main()
