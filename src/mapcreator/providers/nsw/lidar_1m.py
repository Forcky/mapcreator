"""NSW Spatial Services' 1 m LiDAR DEMs, read from a local folder of tiles (`nsw_lidar`): Mount Panorama's for now.

NSW's statewide 5 m DEM (`dem_5m`) gets a hillside road's height right but not its camber: a 5 m cell at the road's
edge holds the bank beside it. The 1 m DEM sees the road itself. On the lap of Mount Panorama the two agree on height
to 4 cm (median; 1.0 m at worst).

They're delivered only as ELVIS orders (elevation.fsdf.org.au), by email, as zips of 1 km tiles. A build can't place an
order, so a copy is ordered by hand and laid out by `scripts/mirror_nsw_lidar.py`, one folder a survey:

    <nsw_lidar>/
        Bathurst_202302/
            Bathurst_202302_LID1_AHD_1m_1km_55_7366294.tif ...    as delivered
            Bathurst_202302_55_Elevation_Metadata.html            NSW's own statement, which goes with every copy
            source.json                                           {"extracted": "2026-12-26"}

Only the surveys in `SURVEYS` are read: each one's licence is read, and its use decided, before it's added.

**Which roads.** One wholly inside the survey's tiles. A road that leaves them stays on the 5 m DEM throughout, so it
never steps from one model to the other. The ground further out than the tiles, and any hole in them, is the 5 m DEM's.

Licence: the survey's metadata (15 April 2026) says Spatial Services "has applied the Creative Commons Australia
Attribution 4.0 Licence", and adds the same two terms as the 5 m DEM's: a derived product marks the date the data was
extracted, which the credit does, and Spatial Services' intellectual property "should only be loaded on any external
cloud platforms if [it] remains unchanged, maintained and preserved". They're read as `dem_5m` says: the tiles are kept
as delivered and never published, and a track is a derived product. NSW hasn't confirmed that reading; the maintainer
chose to go ahead on it for Mount Panorama (26 Dec 2026). To stop using them, leave `nsw_lidar` empty.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import shapely
from pyproj import Transformer

from mapcreator.providers.base import LONLAT_CRS, Attribution
from mapcreator.providers.tas_list.lidar_projects import TileMosaic

log = logging.getLogger(__name__)

SIDECAR = "source.json"


@dataclass(frozen=True)
class Survey:
    folder: str  # NSW's project name, which its tiles' names start with
    holder: str  # the credit its metadata asks for
    licence: str
    licence_url: str


SURVEYS = (
    Survey("Bathurst_202302", "© Spatial Services, a business unit of the Department of Customer Service, NSW, 15/04/2026",
           "CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/"),
)


def extracted(folder: Path) -> str:
    """The day the tiles were extracted, which the licence wants on a derived product: no credit without it."""
    try:
        return date.fromisoformat(json.loads((folder / SIDECAR).read_text(encoding="utf-8"))["extracted"]).isoformat()
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{folder.name}/{SIDECAR} doesn't say when the tiles were extracted ({e!r})") from e


class NswLidar1m:
    """One survey's tiles, with `beyond` (NSW's 5 m DEM) around them, for `ga.dem_5m.NationalElevation`."""

    def __init__(self, survey: Survey, folder: Path, cache_dir: Path, region_epsg: int, *, beyond):
        self.name = f"nsw_lidar_{survey.folder.lower()}"
        self.beyond = beyond
        self.mosaic = TileMosaic(folder, cache_dir, region_epsg=region_epsg, cache_name="nsw_lidar")
        self.resolution_m = self.mosaic.resolution_m
        self.attribution = Attribution(
            dataset=f"NSW 1 metre Digital Elevation Model ({survey.folder})",
            holder=f"{survey.holder}, data extracted {extracted(folder)}",
            licence=survey.licence, licence_url=survey.licence_url,
            note="The track's ground is derived from it.",
        )
        to_lonlat = Transformer.from_crs(region_epsg, LONLAT_CRS, always_xy=True)
        self._footprint = shapely.transform(self.mosaic.footprint(),
                                            lambda p: np.column_stack(to_lonlat.transform(p[:, 0], p[:, 1])))

    @property
    def attributions(self) -> tuple[Attribution, ...]:
        return self.attribution, self.beyond.attribution

    def covers(self, lon_min: float, lat_min: float, lon_max: float, lat_max: float) -> bool:
        return bool(self._footprint.contains(shapely.box(lon_min, lat_min, lon_max, lat_max)))

    def has(self, line_xy) -> np.ndarray:
        """Which points have the survey's own data, whatever is beyond it."""
        return np.isfinite(self.mosaic.sample(line_xy[:, 0], line_xy[:, 1]))

    def load_corridor(self, line_xy, buffer_m: float) -> int:
        return self.mosaic.load_corridor(line_xy, buffer_m) + self.beyond.load_corridor(line_xy, buffer_m)

    def sample(self, x, y) -> np.ndarray:
        fine = self.mosaic.sample(x, y)
        return np.where(np.isfinite(fine), fine, self.beyond.sample(x, y))


def sources(root: str, cache_dir: Path, region_epsg: int, *, beyond) -> list[NswLidar1m]:
    """The surveys in the folder that builds may use; none with no folder set. What can't be read, or can't be credited,
    is left out with a warning, and the circuit is built on the heights it'd have without it."""
    if not root:
        return []
    out = []
    for s in SURVEYS:
        folder = Path(root) / s.folder
        try:
            if folder.is_dir():
                out.append(NswLidar1m(s, folder, cache_dir, region_epsg, beyond=beyond))
            else:
                log.warning("nsw_lidar: %s isn't there; building without it", folder)
        except (OSError, ValueError) as e:  # NoTiles is a ValueError
            log.warning("nsw_lidar: %s can't be used (%s: %s); building without it", folder, type(e).__name__, e)
    return out
