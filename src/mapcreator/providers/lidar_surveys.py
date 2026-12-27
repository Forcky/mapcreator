"""The states' 1 m LiDAR surveys, read from a local folder of tiles (`lidar_surveys`): Queensland's and the ACT's.

GA's 5 m DEM and NSW's get a road's height right to a decimetre or so, but on a hillside not its cross-fall: a 5 m cell
at the road's edge holds the bank beside it. The 1 m surveys see the road itself. They also cover roads GA's doesn't,
which otherwise get 30 m heights (most of Toowoomba's).

They're delivered only as ELVIS orders (elevation.fsdf.org.au), by email, as zips of 1 km tiles. A build can't place an
order, so a copy is ordered by hand, place by place, and laid out by `scripts/mirror_lidar_surveys.py`:

    <lidar_surveys>/
        GoldCoast_2014_LGA/
            GoldCoast_2014_LGA_SW_528000_6885000_1K_DEM_1m.tif ...    as delivered
        ScenicRim_2011_LGA/
            ...

Only the surveys in `SURVEYS` are read: each one's licence is read at its own record before it's added. Queensland's
differ by survey, and the newest aren't open (Townsville 2025).
The live image services state other licences again and aren't used.

**Which roads.** One with the surveys' own data under (nearly) all of it, `ga.dem_5m.MIN_COVERAGE`. Any other stays on
the DEM it would have had throughout. Where surveys overlap the newer is on top, and one gives way to the next, or to
the 5 m DEM beyond them, over 40 m (`feathered`).
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer
from shapely.geometry import LineString

from mapcreator.providers import cache
from mapcreator.providers.base import LONLAT_CRS, Attribution
from mapcreator.providers.feathered import Feathered, laid
from mapcreator.providers.tas_list.lidar_projects import TileMosaic

log = logging.getLogger(__name__)

GB = 1_000_000_000
# What's read of the tiles is kept in the cache, about 14 MB for each km of road: it saves each stage reading them again
# (5 s for 8 km). At most this much, and never the disk's last LEAVE_FREE: the oldest goes first, and is read again if a
# build wants it.
CACHE = "lidar_surveys"
MOST_KEPT = 3 * GB
LEAVE_FREE = 3 * GB
CREDIT_M = 2000.0  # surveys this near the road are credited (past the terrain and the preview's hillshade)
QUEENSLAND = "© The State of Queensland 2025"
TABLELANDS = "© Tablelands Regional Council 2016"
ACT = "© Australian Capital Territory and Aerometrex Limited"
QSPATIAL = "https://qldspatial.information.qld.gov.au/catalogue/custom/viewMetadataDetails.page?uuid=%7B{}%7D"
ACT_LIDAR = "https://www.planning.act.gov.au/professionals/survey-spatial/spatial-information/lidar-data"


@dataclass(frozen=True)
class Survey:
    folder: str  # what its tiles' names start with
    name: str
    epsg: int  # the builds' grid (GDA94 / MGA) for the zone its tiles are in
    state: str
    holder: str  # the credit its record asks for
    record: str  # where its licence was read


def _qld(folder: str, name: str, epsg: int, record: str, holder: str = QUEENSLAND) -> Survey:
    return Survey(folder, f"Queensland LiDAR Data, {name}", epsg, "qld", holder, QSPATIAL.format(record))


# Newest first: that's the order they're laid in. All say CC BY 4.0 at `record`, read on 27 Dec 2026. The papers ELVIS
# packs with ten of Queensland's name a "Limited Use Licence" instead: docs/data-sources.md has what's known of that.
SURVEYS = (
    _qld("Lockyer_Valley_2022_LGA", "Lockyer Valley 2022", 28356, "7F5B5741-55E2-4A71-9856-F180A03CA23D"),
    Survey("ACT2020_DEM", "ACT Government 2020 LiDAR DEM", 28355, "act", ACT, ACT_LIDAR),
    _qld("Ipswich_2019_LGA", "Ipswich 2019", 28356, "3934C31E-5BE9-4164-9099-A9B7935AA8E9"),
    _qld("Brisbane_2019_Prj", "Brisbane 2019", 28356, "E5EAAFE5-3EDA-4FC6-B41E-78237CDEC0BE"),
    _qld("Townsville_2018_Prj", "Townsville 2018", 28355, "DEE7F34F-3E9F-4A64-92D5-A53E1C0BA6DB"),  # opens only in lower case
    _qld("Moreton_Bay_2018_LGA", "Moreton Bay 2018", 28356, "6EE83860-5864-4E3F-87BF-2BE991B4C71E"),
    _qld("Toowoomba_2015_Prj", "Toowoomba-Lockyer Valley 2015", 28356, "F60B945C-3F22-4136-BDB7-42F95C99F320"),
    _qld("GoldCoast_2014_LGA", "South East Queensland 2014", 28356, "0A19A853-A7F1-46FA-AAD7-B1471E7711DF"),
    _qld("BarronRivKuranda_2013_Prj", "Inland Towns Stage 5 2013", 28355, "F2F95A16-824B-415A-BF9E-F8DF14C613ED"),
    _qld("MaryvaletoGoomburra_2012_Rgn", "Inland Towns Stage 4 2012", 28356, "FE66EB25-4D3C-4738-95E0-A7B22B3A8218"),
    _qld("Speewah_2011_Loc", "Tablelands 2011", 28355, "FDC6937D-399C-4333-ADC3-F1A9DF608AA3", TABLELANDS),
    _qld("ScenicRim_2011_LGA", "Scenic Rim 2011", 28356, "EC672207-9F9A-4E56-88FE-1C3B558B70F9"),
    _qld("SouthernDowns_2010_Rgn", "Southern Downs 2010", 28356, "0B16EF86-BF83-49E9-B4D8-F14B59665F9F"),
    _qld("Cairns_2010_Prj", "Cairns 2010", 28355, "1320946E-34F1-4DAD-8EBD-12A6AE7FAAE4"),
    _qld("Somerset_2009_Prj", "South East Queensland 2009", 28356, "BFC8E002-FDFF-4F5F-9B5A-FF9AACC13148"),
)


def attribution(survey: Survey) -> Attribution:
    return Attribution(dataset=f"{survey.name} (1 m DEM)", holder=survey.holder, licence="CC BY 4.0",
                       licence_url="https://creativecommons.org/licenses/by/4.0/",
                       note="The track's ground is derived from it.")


class LidarSurveys:
    """One state's surveys on hand in one zone, over `beyond` (its 5 m DEM), for `ga.dem_5m.NationalElevation`."""

    resolution_m = 1.0

    def __init__(self, state: str, surveys: list[tuple[Survey, TileMosaic]], region_epsg: int, *, beyond,
                 kept: Path):
        self.kept = kept
        # What's on hand is in the name, which `NationalElevation` keys its decisions by: surveys ordered later make a
        # road decide again.
        held = hashlib.sha256(",".join(m.cache.name for _, m in surveys).encode()).hexdigest()[:8]
        self.name = f"lidar_surveys_{state}_{held}"
        self.beyond = beyond
        self.surveys = [(s, Feathered(m)) for s, m in surveys]
        to_lonlat = Transformer.from_crs(region_epsg, LONLAT_CRS, always_xy=True)
        self._footprint = shapely.transform(shapely.union_all([m.footprint() for _, m in surveys]),
                                            lambda p: np.column_stack(to_lonlat.transform(p[:, 0], p[:, 1])))
        self._near: list[Survey] = []

    @property
    def attributions(self) -> tuple[Attribution, ...]:
        return (*(attribution(s) for s in self._near), self.beyond.attribution)

    def covers(self, lon_min: float, lat_min: float, lon_max: float, lat_max: float) -> bool:
        return bool(self._footprint.intersects(shapely.box(lon_min, lat_min, lon_max, lat_max)))

    def has(self, line_xy) -> np.ndarray:
        """Which points have a survey's own data, whatever is beyond it."""
        out = np.zeros(len(line_xy), dtype=bool)
        for _, f in self.surveys:
            out |= np.isfinite(f.mosaic.sample(line_xy[:, 0], line_xy[:, 1]))
        return out

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        line_xy = np.asarray(line_xy, dtype=float)
        line = LineString(line_xy)
        corridor, credit = line.buffer(buffer_m), line.buffer(max(buffer_m, CREDIT_M))
        tiles, self._near = 0, []
        for survey, f in self.surveys:
            foot = f.mosaic.footprint()
            if foot.intersects(credit):
                self._near.append(survey)
            if foot.intersects(corridor):
                tiles += f.mosaic.load_corridor(line_xy, buffer_m)
                for key in list(f.mosaic.blocks_for(f.mosaic._to_raster_geom(corridor))):
                    f.weigh(key)
        cache.trim(self.kept, most=MOST_KEPT, leave_free=LEAVE_FREE)
        return tiles + self.beyond.load_corridor(line_xy, buffer_m)

    def sample(self, x, y) -> np.ndarray:
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        xf, yf = x.ravel(), y.ravel()
        at = [f.at(xf, yf) for _, f in self.surveys]
        z = np.asarray(self.beyond.sample(xf, yf), dtype=float)
        return laid(z, [a[0] for a in at], [a[1] for a in at]).reshape(x.shape)


def sources(root: str, cache_dir: Path, region_epsg: int, *, beyond: dict) -> list[LidarSurveys]:
    """Each state's surveys in the folder for this zone, over `beyond[state]`; none with no folder set. What can't be
    read is left out with a warning, and its roads are built on the heights they'd have without it."""
    if not root:
        return []
    folders = {s: Path(root) / s.folder for s in SURVEYS}
    try:
        there = {s for s, folder in folders.items() if folder.is_dir()}
    except OSError as e:
        log.warning("lidar_surveys: %s can't be read (%s: %s); building without it", root, type(e).__name__, e)
        return []
    if not there:
        log.warning("lidar_surveys: %s isn't there, or holds none of the surveys; building without it", root)
        return []
    out = []
    for state, dem in beyond.items():
        found = []
        for s in SURVEYS:
            if s.state != state or s.epsg != region_epsg or s not in there:
                continue
            try:
                found.append((s, TileMosaic(folders[s], cache_dir, region_epsg=region_epsg, cache_name=CACHE)))
            except (OSError, ValueError) as e:  # NoTiles is a ValueError
                log.warning("lidar_surveys: %s can't be read (%s: %s); building without it", s.folder,
                            type(e).__name__, e)
        if found:
            out.append(LidarSurveys(state, found, region_epsg, beyond=dem, kept=Path(cache_dir) / CACHE))
    return out
