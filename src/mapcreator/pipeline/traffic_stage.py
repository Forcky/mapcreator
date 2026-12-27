"""A copy of a finished track with one more layout, for driving among other cars (`core.traffic`).

Not a stage of a build: `scripts/add_traffic.py` runs it on a built track's work folder. It reads the track stage's
folder and writes its own, so the ordinary track and its zip stay as they were, and in the copy every file of the
ordinary layouts is the same to the byte. The cars themselves (`core.traffic_cars`) and the game mode that shares them
out (`core.traffic_mode`) go in a zip of their own, as they belong in CSP's folder, not in a track's.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from mapcreator import __version__
from mapcreator.config import Settings
from mapcreator.core import traffic, traffic_cars, traffic_mode
from mapcreator.core.layout import RoadModel, layouts_for
from mapcreator.core.scene import Scene
from mapcreator.job import Job
from mapcreator.pipeline import mesh_stage, profile_stage, race_track, route_stage, section_stage, track_stage
from mapcreator.pipeline.workdir import WorkDir
from mapcreator.regions import job_region

STAGE = "05b_traffic"
SOURCE = "forward"  # the ordinary layout the new one is made from
GAME_ZIP = "traffic_mode_and_cars.zip"  # to unpack in the game's own folder


def run(job: Job, settings: Settings, work: WorkDir) -> dict:
    """Write the track with its traffic layout, its zip and the one for the game's folder, and return what was made. Raises `traffic.NoTraffic`
    where the road can't have two-way traffic, or the track has no layouts to put another beside."""
    built = work.root / track_stage.STAGE / job.track_id
    if race_track.venue(work) or job.circuit:
        raise traffic.NoTraffic("two-way traffic is for roads, not race tracks")
    if not (built / SOURCE / "data").is_dir():
        raise traffic.NoTraffic("build the track with both directions first (layouts: both), so that it has layouts")

    c = work.arrays(profile_stage.STAGE, "centreline.npz")
    sec = work.arrays(section_stage.STAGE, "section.npz")
    runs = work.read_json(route_stage.STAGE, "runs.json")
    frame = Scene.load_frame(work.root / mesh_stage.STAGE)
    lay = next(x for x in layouts_for(job.layouts.value) if x.key == SOURCE)
    road = RoadModel.from_arrays(c["s"], c["xy"], c["z"], c["heading"], c["curvature"], c["grade"], sec["half_left"],
                                 sec["half_right"], sec["slope_left"], sec["slope_right"], lay.reverse)
    limits = mesh_stage.speed_limits(job_region(job.waypoints), settings, c, runs)[:2]
    loose = np.asarray(sec["unsealed"]) > 0
    forward, back = (np.where(loose, np.fmin(v, traffic.UNSEALED_LIMIT_KMH), v) for v in limits)
    both = np.array([traffic.two_way(r.get("tags") or {}) for r in runs])[c["run"]]
    marked = work.root / section_stage.STAGE / section_stage.LANES
    stretches = json.loads(marked.read_text(encoding="utf-8"))["stretches"] if marked.exists() else []
    found = traffic.lanes(road, frame, forward, back, both, stretches)

    out = work.stage(STAGE)
    track = out / job.track_id
    if track.exists():
        shutil.rmtree(track)
    shutil.copytree(built, track)
    data, ui = track / traffic.LAYOUT / "data", track / "ui" / traffic.LAYOUT
    shutil.copytree(built / SOURCE, track / traffic.LAYOUT)
    shutil.copytree(built / "ui" / SOURCE, ui)
    _write(data / traffic.TRAFFIC_JSON, traffic.traffic_json(found))
    _write(data / "surfaces.ini", traffic.surfaces_ini(_read(data / "surfaces.ini")))
    _write(ui / "ui_track.json", traffic.ui_track_json(_read(ui / "ui_track.json")))
    (track / traffic.LAYOUT / "ai" / traffic.AIP).write_bytes(traffic.aip(found, job.track_id, __version__))

    # The layout's own KN5, with the player's places in the left lane.
    own, mine = (f"{job.track_id}_{key}.kn5" for key in (SOURCE, traffic.LAYOUT))
    models = _read(track / f"models_{SOURCE}.ini")
    if own not in models:
        raise ValueError(f"models_{SOURCE}.ini doesn't list {own}")
    _write(track / f"models_{traffic.LAYOUT}.ini", models.replace(own, mine))
    (track / mine).write_bytes(traffic.move_dummies((built / own).read_bytes(),
                                                    traffic.spawns(road, frame, both, stretches)))

    zip_path = out / f"{job.track_id}_traffic.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in sorted(track.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(out).as_posix())
    game_path = out / GAME_ZIP
    with tempfile.TemporaryDirectory() as made, zipfile.ZipFile(game_path, "w", zipfile.ZIP_DEFLATED) as z:
        for p in traffic_cars.make(Path(made)):
            z.write(p, f"{traffic_cars.DATA}/{p.name}")
        for name, data in traffic_mode.files().items():
            z.writestr(name, data)
    return {
        "track": str(track), "zip": str(zip_path), "zip_mb": round(zip_path.stat().st_size / 1e6, 1),
        "game_zip": str(game_path), "cars": len(traffic_cars.names()),
        "lanes": [{"name": ln.name, "length_m": round(ln.length), "points": len(ln.d),
                   "from_the_middle_m": [round(float(ln.offset.min()), 2), round(float(ln.offset.max()), 2)],
                   "speed_kmh": [int(ln.speed.min()), int(ln.speed.max())]} for ln in found],
    }


def _read(path) -> str:
    return path.read_bytes().decode("ascii")


def _write(path, text: str) -> None:
    path.write_bytes(text.encode("ascii"))
