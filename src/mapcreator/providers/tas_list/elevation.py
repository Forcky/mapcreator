"""Tasmania's most accurate elevation at each place: LiDAR project DEMs where they beat the statewide DEM, the
statewide DEM elsewhere. The 2026-08-07 release already holds the projects finished before it, on its 2 m grid; their
own 1 m DEMs add detail there, and a project finished after the release adds its survey.

`TasElevation` wraps the statewide 2 m DEM (`dem.TasDem`, of the release its source is: `dem.release`) with the
project DEMs in a local folder (`lidar_projects`, the `tas_lidar_projects` setting). It is modelled on
`ga.dem_5m.NationalElevation`, with two differences: it chooses per place rather than per road, and it ranks by
accuracy rather than by date.

**Ranking.** Each source is ranked by what its survey states, best first: vertical accuracy at 95% confidence (a 68%
figure is scaled by 1.96; compared to the nearest 5 cm, `ACCURACY_STEP_M`), then point density, then grid cell size,
and only then the completion date, newer first.
The project DEMs' figures come from theLIST's LiDAR index (layer 97: PPM and VER_ACC, `lidar_index.survey_quality`),
or from a project's `source.json`. The statewide DEM at a place is as good as the best survey it holds there (one
finished before its release, `dem_date`: the 2026-08-07 release holds Kingborough 2022, the 2021 one doesn't); where
it holds none it's the coarse model and every project outranks it. A project's own areas never outrank it: the
statewide DEM holds them on its 2 m grid, the project on its finer one (`TasElevation._outranks`). So a project is used
only where it beats the statewide DEM, and where two projects overlap the better one is on top.

**Per place, with feathered seams.** Every point takes the best source with data there. Each project's say fades in
over `FEATHER_M` (40 m) inside the edge of its usable area (its data, less any place the statewide DEM outranks it):
nothing at the edge, all of it 40 m in, along a smoothstep, so the profile's grade has no kink either. Sources are
laid best on top: `z = w1 z1 + (1 - w1)(w2 z2 + (1 - w2)(... z_statewide))`. A seam between surveys a few tenths of a
metre apart becomes a grade change of about 1% over 40 m. The weight at a point depends only on the data within
40 m of it (each block's weights are worked out from its neighbours' data too), so every stage, whatever corridor it
loads, samples the same heights there.

**Decisions.** The ranking is decided once per road and kept in the cache, keyed by the centreline, the statewide
DEM's release and the project folders' contents, like `NationalElevation`'s: if the index is unreachable for a later
stage, or a folder changed, that stage fails rather than build on another model. A project the index doesn't list,
and with no `source.json` saying what it is, can't be ranked and isn't used (the decision says so).

**What it tells the other stages.** `lidar_mask`: a point fully on a project DEM is LiDAR (fine), as is one where the
statewide DEM is. `surveys`: theLIST's surveys over each point, `in_dem` meaning the elevation used there holds it: on a
project DEM, every survey up to that project's completion (so `core.dem_age` no longer reports a bridge as newer than
its data where the newer survey covers it); a newer project on hand but outranked there is marked `on_hand`.
`attributions`: the statewide DEM, and each project within `CREDIT_M` of the road. `along`: which source each stretch
of a road takes, and its seams (the profile stage writes it to `dem_sources.json`).

OFF IN PRODUCTION until the 1 m mirror is in place: NRE Tas has confirmed the project DEMs' licence (CC BY 4.0, Dec
2026; `lidar_projects`), and the setting stays empty there until the tiles are.
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import logging
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import LineString

from mapcreator.providers import cache
from mapcreator.providers.tas_list import lidar_index
from mapcreator.providers.tas_list import lidar_projects as lp

log = logging.getLogger(__name__)

FEATHER_M = 40.0  # a project's weight rises from 0 to 1 over this far inside the edge of its usable area
EDGE_CELLS = 1.5  # ... starting this many cells in, so a point next to a hole in its data takes none of it
FULL = 0.999  # a point this much on project DEMs is on them alone
CREDIT_M = 2000.0  # projects this near the road are credited (past the terrain and the preview's hillshade)
INDEX_MARGIN_M = 100.0
DECISION_VERSION = 3  # 2: the statewide DEM's release in the decision and its key; 3: never a project's own areas
UNSTATED_M = 99.0  # the accuracy of a source that doesn't state one: below any that does
# Stated accuracies are compared to the nearest 5 cm. The index states ceilings ("≤ 0.30m (95%)"), and the ICSM
# specification's two forms of one class differ by less: "≤ 0.15m (68%)" is 0.29 m at 95%. Compared to the
# centimetre, Mount Wellington 2011 (1 point a square metre, "≤ 0.15m (68%)") would outrank Kingborough 2022 (4 points,
# "≤ 0.30m (95%)") over Kingston; as one class, density decides, and Kingborough 2022 is used.
ACCURACY_STEP_M = 0.05


def rank_key(quality: dict, resolution_m: float) -> tuple:
    """Sort key, best first: stated vertical accuracy (95%, to the nearest ACCURACY_STEP_M), density, cell size,
    then the newest."""
    v = quality.get("vertical_95_m")
    ppm = quality.get("points_per_m2")
    done = quality.get("completed")
    acc = round(float(v) / ACCURACY_STEP_M) * ACCURACY_STEP_M if v is not None else UNSTATED_M
    return (round(acc, 3), -(float(ppm) if ppm is not None else 0.0),
            float(resolution_m), -(dt.date.fromisoformat(done).toordinal() if done else 0))


def _label(feature: dict) -> str:
    """A survey area in the index: "Climate Futures Coastal 2008 (Derwent)". A project's areas can differ in density and
    accuracy, so each is judged on its own."""
    a = feature.get("attributes") or {}
    name, area = str(a.get("PROJ_NAME") or "").strip(), str(a.get("AREA_NAME") or "").strip()
    return f"{name} ({area})" if area and area != name else name


def statewide_name(dem_date: dt.date) -> str:
    """How `along` names the statewide DEM: "Tasmania 2 m DEM (2026-08-07 release)"."""
    return f"Tasmania 2 m DEM ({dem_date.isoformat()} release)"


def _smoothstep(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class _Source:
    """One ranked project: its mosaic, where the statewide DEM outranks it, and its weights by block."""

    def __init__(self, project: lp.Project, entry: dict, below: shapely.Geometry | None):
        self.project, self.entry = project, entry
        self.name = entry["name"]
        self.completed = dt.date.fromisoformat(entry["completed"])
        self.mosaic = project.mosaic
        # Where the statewide DEM's own LiDAR beats this project, in the project's CRS (cell centres there are
        # tested against it).
        self.below = None
        if below is not None and not below.is_empty:
            m = self.mosaic
            self.below = (below if m.to_raster is None else
                          shapely.transform(below, lambda c: np.column_stack(m.to_raster.transform(c[:, 0], c[:, 1]))))
            shapely.prepare(self.below)
        self.valid: dict[tuple[int, int], np.ndarray | bool] = {}
        self.weights: dict[tuple[int, int], np.ndarray] = {}
        self._view = copy.copy(self.mosaic)  # the same grid, sampling the weights' blocks
        self._view.blocks = self.weights
        self.box = self.mosaic.box()

    def _valid(self, key) -> np.ndarray | bool:
        """Where this block is usable: data, and not where the statewide DEM outranks it (True/False if all/none)."""
        if key in self.valid:
            return self.valid[key]
        m = self.mosaic
        if not m.has_block(key):
            out = False
        else:
            data = m.blocks.get(key)
            if data is None:
                data = m.blocks[key] = m._read_block(key)
            ok = np.isfinite(data)
            if self.below is not None and ok.any():
                b = m.block
                x = m.x0 + (key[0] * b + np.arange(b) + 0.5) * m.res_x
                y = m.y0 + (key[1] * b + np.arange(b) + 0.5) * m.res_y
                if self.below.intersects(shapely.box(x[0], y[-1], x[-1], y[0])):
                    gx, gy = np.meshgrid(x, y)
                    ok &= ~shapely.contains_xy(self.below, gx, gy)
            out = True if ok.all() else False if not ok.any() else ok
        self.valid[key] = out
        return out

    def weigh(self, key) -> None:
        """This block's weights, from the usable cells in it and its eight neighbours (a block is wider than the
        feather, so nothing further away could change them)."""
        if key in self.weights:
            return
        b = self.mosaic.block
        centre = self._valid(key)
        if centre is False:
            self.weights[key] = np.broadcast_to(np.float32(0.0), (b, b))
            return
        around = [[self._valid((key[0] + i, key[1] + j)) for i in (-1, 0, 1)] for j in (-1, 0, 1)]
        if all(v is True for row in around for v in row):
            self.weights[key] = np.broadcast_to(np.float32(1.0), (b, b))
            return
        ok = np.block([[np.full((b, b), v) if isinstance(v, bool) else v for v in row] for row in around])
        m = self.mosaic
        d = ndimage.distance_transform_edt(ok, sampling=(abs(m.res_y), abs(m.res_x)))[b:2 * b, b:2 * b]
        self.weights[key] = _smoothstep((d - EDGE_CELLS * abs(m.res_x)) / FEATHER_M).astype(np.float32)

    def at(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Heights and weights at region-CRS points; weight 0 (and NaN height) off its data or its loaded blocks."""
        z = np.full(x.shape, np.nan)
        w = np.zeros(x.shape)
        x0, y0, x1, y1 = self.box
        inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        if inside.any():
            xi, yi = x[inside], y[inside]
            zi = self.mosaic.sample(xi, yi)
            wi = np.nan_to_num(self._view.sample(xi, yi), nan=0.0)
            z[inside] = zi
            w[inside] = np.where(np.isfinite(zi), np.clip(wi, 0.0, 1.0), 0.0)
        return z, w


class TasElevation:
    """The statewide DEM with project DEMs over it where they're more accurate (the module docstring)."""

    resolution_m = 2.0  # the statewide grid's; the projects' finer grids only sharpen it
    mixed_detail = True  # partly the statewide DEM's coarse model: `lidar_mask` says where

    def __init__(self, base, root: str | Path, cache_dir: Path, *, user_agent: str = "mapcreator",
                 projects: list[lp.Project] | None = None):
        from mapcreator.providers.tas_list.dem import attribution

        self.base = base
        self.root = Path(root)
        self.cache_dir = Path(cache_dir)
        self.user_agent = user_agent
        self.projects = projects if projects is not None else lp.discover(self.root, self.cache_dir)
        self.decisions = self.cache_dir / "tas_lidar" / "decisions"
        self.dem_date: dt.date = getattr(base, "dem_date")
        self.sources: list[_Source] = []  # ranked, best first
        self.decision: dict | None = None
        self._key: str | None = None
        self._credited: set[str] = set()
        # The statewide DEM's credit, naming its release (`dem.TasDem.attributions`).
        self._tas_dem = tuple(getattr(base, "attributions", None) or (attribution(self.dem_date),))

    # -- deciding ----------------------------------------------------------------------------------------------------

    def _features(self, project: lp.Project) -> list[dict]:
        return lidar_index.projects(project.mosaic.box(INDEX_MARGIN_M), self.cache_dir, self.user_agent, detail=True)

    def rank(self, near=None) -> dict:
        """Rank the projects on hand (no cache), or those whose tiles reach `near` (a geometry in the region's CRS):
        `{"version", "sources": [entry, best first], "skipped": {folder: why}}`. An entry has the project's `name` (the
        index's), `folder`, its quality (`completed`, `points_per_m2`, `vertical_95_m`), `resolution_m`, where that
        came from (`metadata`), whether the index was read for it (`index`), and the statewide DEM's surveys that beat
        it (`below_dem`, "project (area)": it isn't used in their footprints; never its own areas, `_outranks`)."""
        entries, skipped = [], {}
        for p in self.projects:
            if near is not None and not p.mosaic.footprint().intersects(near):
                continue
            features = None
            try:
                features = self._features(p)
            except Exception as e:  # noqa: BLE001 - the index only adds what source.json doesn't say
                log.warning("LiDAR index unavailable for %s (%s: %s)", p.folder.name, type(e).__name__, e)
            listed = lidar_index.survey_quality(features, p.name) if features is not None else None
            quality = dict(listed or {})
            for k in ("completed", "points_per_m2", "vertical_95_m"):
                if p.sidecar.get(k) is not None:
                    quality[k] = p.sidecar[k]
            if not quality.get("completed") or (quality.get("points_per_m2") is None
                                                and quality.get("vertical_95_m") is None):
                skipped[p.folder.name] = ("not in theLIST's LiDAR index, and no source.json saying what it is"
                                          if features is not None else
                                          "the LiDAR index is unavailable and no source.json says what it is")
                continue
            res = p.mosaic.resolution_m
            key = rank_key(quality, res)
            below = [_label(f) for f in features or () if self._outranks(f, key, p.name)]
            entries.append({"name": (listed or {}).get("name") or p.name, "folder": p.folder.name,
                            "completed": str(quality["completed"]),
                            "points_per_m2": quality.get("points_per_m2"),
                            "vertical_95_m": quality.get("vertical_95_m"), "resolution_m": res,
                            "metadata": ("theLIST LiDAR index" if listed else "") +
                                        (" + source.json" if listed and p.sidecar else "source.json" if not listed
                                         else ""),
                            "index": features is not None, "below_dem": sorted(set(below))})
        entries.sort(key=lambda e: rank_key(e, e["resolution_m"]))
        return {"version": DECISION_VERSION, "dem_release": self.dem_date.isoformat(), "sources": entries,
                "skipped": skipped}

    def _outranks(self, feature: dict, key: tuple, project: str) -> bool:
        """Whether this area of the index is in the statewide DEM (finished before its release) and beats a project
        ranked `key` there. Never the project's own areas (by PROJ_NAME, as `lidar_index.survey_quality` matches
        them): the statewide DEM holds the same survey on its 2 m grid, the project's DEM on its finer one. The project
        is ranked by the worst of its areas, so its denser areas would otherwise outrank it, and the release would take
        their place with a coarser copy of the same points."""
        a = feature.get("attributes") or {}
        if lidar_index.normalise(a.get("PROJ_NAME")) == lidar_index.normalise(project):
            return False
        done = lidar_index.completed(feature)
        if done is None or done >= self.dem_date:
            return False  # the statewide DEM can't hold it
        theirs = {"completed": done.isoformat(), "points_per_m2": lidar_index.density(a.get("PPM")),
                  "vertical_95_m": lidar_index.vertical_95(a.get("VER_ACC"))}
        return rank_key(theirs, self.base.resolution_m) < key

    def _apply(self, decided: dict) -> None:
        by_folder = {p.folder.name: p for p in self.projects}
        sources = []
        for e in decided["sources"]:
            p = by_folder.get(e["folder"])
            if p is None:  # an earlier stage built on it: failing beats mixing models within one build
                raise RuntimeError(f"LiDAR project {e['folder']!r} was used earlier in this build and is now missing")
            below = None
            if e.get("below_dem"):
                # Only the listed areas that beat it themselves: a project's areas without an AREA_NAME share one label.
                names, key = set(e["below_dem"]), rank_key(e, e["resolution_m"])
                shapes = [lidar_index._shape(f) for f in self._features(p)
                          if _label(f) in names and self._outranks(f, key, p.name)]
                shapes = [g for g in shapes if g is not None and not g.is_empty]
                below = shapely.union_all(shapes) if shapes else None
            sources.append(_Source(p, e, below))
        self.sources = sources
        self.decision = decided

    def _decide(self, line_xy: np.ndarray, near) -> None:
        # The statewide DEM's release is in the key: which of its surveys outrank a project (`below_dem`) depends on it,
        # so a decision made over one release is never applied over another.
        sig = "|".join([self.dem_date.isoformat()] + [p.signature() for p in self.projects]).encode()
        key = hashlib.sha256(np.round(line_xy, 2).tobytes() + b"|" + sig).hexdigest()[:24]
        if key == self._key:
            return
        path = self.decisions / f"{key}.json"
        decided = cache.read_json(path)
        if (decided is None or decided.get("version") != DECISION_VERSION
                or decided.get("dem_release") != self.dem_date.isoformat()):
            decided = self.rank(near)
            cache.write_json(path, decided)
        self._apply(decided)
        self._key = key

    # -- the DEM's interface -----------------------------------------------------------------------------------------

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        line_xy = np.asarray(line_xy, dtype=float)
        tiles = self.base.load_corridor(line_xy, buffer_m)
        line = LineString(line_xy)
        corridor, credit = line.buffer(buffer_m), line.buffer(max(buffer_m, CREDIT_M))
        # Only the projects near the road are ranked for it (one index query each, the first time).
        self._decide(line_xy, line.buffer(CREDIT_M))
        for s in self.sources:
            foot = s.mosaic.footprint()
            if foot.intersects(credit):
                self._credited.add(s.name)
            if foot.intersects(corridor):
                tiles += s.mosaic.load_corridor(line_xy, buffer_m)
                for key in list(s.mosaic.blocks_for(s.mosaic._to_raster_geom(corridor))):
                    s.weigh(key)
        return tiles

    @property
    def attributions(self) -> tuple:
        return (*self._tas_dem, *(lp.attribution(s.name) for s in self.sources if s.name in self._credited))

    def _layers(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        base = np.asarray(self.base.sample(x, y), dtype=float)
        zs, ws = [], []
        for s in self.sources:
            z, w = s.at(x, y)
            zs.append(z)
            ws.append(w)
        return base, zs, ws

    def sample(self, x, y) -> np.ndarray:
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if not self.sources:
            return self.base.sample(x, y)
        shape = np.broadcast(x, y).shape
        xf, yf = np.broadcast_to(x, shape).ravel(), np.broadcast_to(y, shape).ravel()
        z, zs, ws = self._layers(xf, yf)
        for zp, w in zip(reversed(zs), reversed(ws)):  # the worst first, so the best ends on top
            on = w > 0
            z = np.where(on, np.where(np.isfinite(z), w * np.nan_to_num(zp) + (1 - w) * z, zp), z)
        return z.reshape(shape)

    def shares(self, x, y) -> np.ndarray:
        """Each point's share from each source: columns in rank order, then the statewide DEM's (they sum to 1)."""
        xf, yf = np.ravel(np.asarray(x, dtype=float)), np.ravel(np.asarray(y, dtype=float))
        _, _, ws = self._layers(xf, yf)
        out = np.zeros((len(xf), len(ws) + 1))
        rest = np.ones(len(xf))
        for i, w in enumerate(ws):
            out[:, i] = rest * w
            rest = rest * (1 - w)
        out[:, -1] = rest
        return out

    def lidar_mask(self, xy: np.ndarray) -> np.ndarray:
        """Fine where the statewide DEM is LiDAR (`dem.lidar_mask`), or where the point is wholly on project DEMs."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        mask = np.asarray(self.base.lidar_mask(xy), dtype=bool)
        if not self.sources or not len(xy):
            return mask
        return mask | (self.shares(xy[:, 0], xy[:, 1])[:, -1] <= 1 - FULL)

    def surveys(self, xy: np.ndarray, *, around: np.ndarray | None = None) -> list[list[dict]]:
        """theLIST's surveys over each point (`dem.surveys`), with `in_dem` meaning the elevation used there holds
        it (the module docstring)."""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        listed = self.base.surveys(xy, around=around)
        if not self.sources or not len(xy):
            return listed
        shares = self.shares(xy[:, 0], xy[:, 1])
        out = []
        for i, found in enumerate(listed):
            top = int(np.argmax(shares[i]))
            if top == len(self.sources):  # the statewide DEM: as it says
                upto, used = None, None
            else:
                used = self.sources[top]
                upto = used.completed
            on_hand = {s.name for s in self.sources if s is not used and
                       np.isfinite(s.at(xy[i:i + 1, 0], xy[i:i + 1, 1])[0][0])}
            rows = []
            for v in found:
                v = dict(v)
                if used is not None:
                    v["in_dem"] = v["name"] == used.name or dt.date.fromisoformat(v["completed"]) <= upto
                if not v["in_dem"] and v["name"] in on_hand:
                    v["on_hand"] = True
                rows.append(v)
            if used is not None and used.name not in {v["name"] for v in rows}:  # a project the index doesn't list
                rows.append({"name": used.name, "completed": used.completed.isoformat(), "in_dem": True})
                rows.sort(key=lambda v: (v["completed"], v["name"]))
            out.append(rows)
        return out

    # -- the report --------------------------------------------------------------------------------------------------

    def ranking(self) -> list[dict]:
        return list((self.decision or {}).get("sources", []))

    def along(self, line_xy) -> dict:
        """Which source each stretch of a line takes (its largest share), and the seams between them: where each
        blend starts and ends, and the most a height there moves off the statewide DEM's."""
        line_xy = np.asarray(line_xy, dtype=float).reshape(-1, 2)
        names = [s.name for s in self.sources] + [statewide_name(self.dem_date)]
        if not len(line_xy):
            return {"stretches": [], "seams": [], "share_m": {}, "feather_m": FEATHER_M}
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(line_xy, axis=0).T))]
        sh = self.shares(line_xy[:, 0], line_xy[:, 1]) if self.sources else np.ones((len(s), 1))
        top = np.argmax(sh, axis=1)
        blend = sh.max(axis=1) < FULL
        step = np.gradient(s) if len(s) > 1 else np.zeros(1)
        stretches, start = [], 0
        for i in range(1, len(s) + 1):
            if i == len(s) or top[i] != top[start]:
                stretches.append({"source": names[top[start]], "from_m": round(float(s[start]), 1),
                                  "to_m": round(float(s[i - 1]), 1)})
                start = i
        seams = []
        for a, b in zip(stretches, stretches[1:]):
            at = b["from_m"]
            i = int(np.searchsorted(s, at))
            lo = i
            while lo > 0 and blend[lo - 1]:
                lo -= 1
            hi = i
            while hi < len(s) - 1 and blend[hi]:
                hi += 1
            seams.append({"at_m": at, "from": a["source"], "to": b["source"],
                          "blend_from_m": round(float(s[lo]), 1), "blend_to_m": round(float(s[hi]), 1)})
        share_m = {n: round(float(step[top == k].sum()), 1) for k, n in enumerate(names) if (top == k).any()}
        return {"stretches": stretches, "seams": seams, "share_m": share_m, "feather_m": FEATHER_M,
                "blend_m": round(float(step[blend].sum()), 1)}
