"""Local settings: environment variables first, then an optional `config.local.toml`.

Nothing machine-specific is committed. Copy `config.local.toml.example` to
`config.local.toml` (gitignored) and fill in what applies to your machine.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = REPO_ROOT / "config.local.toml"


@dataclass(frozen=True)
class Settings:
    cache_dir: Path
    work_dir: Path
    # Where the Tasmania 2 m DEM is read from: a local mirror path or a /vsicurl/ URL.
    tas_dem_source: str
    # Local mirror of theLIST 2 m canopy height model; empty means fall back to ESA WorldCover.
    tas_chm_source: str
    overpass_url: str
    user_agent: str
    # The local OSM index (providers/osm/index.py, built from a Geofabrik extract) that roads, and
    # buildings outside Tasmania, are read from. Empty means roads come from `overpass_url`, which
    # is for light development use only, and the national fallback has no buildings.
    osm_index: str
    # Write 04_mesh/preview.obj, a debug view of the scene. Off by default: on a 63 km road it took about half
    # the mesh stage, and nothing ships it.
    preview_obj: bool = False
    # Outside a canopy model, keep WorldCover's tree cells only where Meta/WRI's canopy map also sees canopy
    # (providers/meta/canopy.py). On by default; MAPCREATOR_META_CANOPY=0 turns it off.
    meta_canopy: bool = True
    # Local COG mirror of NVIS 7.0's Major Vegetation Subgroups (providers/dcceew/nvis.py); outside Tasmania it
    # types the made-up trees. Empty means they're typed by height alone.
    nvis_source: str = ""
    # Local COG mirror of NSW's State Vegetation Type Map, with its PCT table beside it (providers/nsw/svtm.py);
    # in NSW it types the made-up trees and gives the ground classes ahead of NVIS. Empty means NVIS does both there.
    svtm_source: str = ""
    # Local COG of Victoria's Ecological Vegetation Classes, with its EVC table beside it (providers/vic/evc.py;
    # written by scripts/mirror_evc.py). In Victoria it gives the ground classes ahead of NVIS, alpine and heath
    # among them. Empty means NVIS gives them there, with a warning.
    evc_source: str = ""
    # Local COG of Queensland's Regional Ecosystems (remnant 2021, v13.1), with its table beside it
    # (providers/qld/regional_ecosystems.py; written by scripts/mirror_qld_re.py). In Queensland it types the made-up
    # trees and gives the ground classes ahead of NVIS, heath, spinifex and wetland among them. Empty means NVIS does
    # both there, with a warning.
    qld_re_source: str = ""
    # Local copy of ABARES' Catchment Scale Land Use of Australia, Dec 2023 v2 (providers/abares/clum.py; written by
    # scripts/mirror_clum.py). With NVIS it tells cropping, pasture and towns apart in the mainland's ground classes.
    # Empty means they come from NVIS and WorldCover alone, with a warning.
    clum_source: str = ""
    # Where this code is published, such as a repository's web address. ATTRIBUTION.txt names it as the place to
    # find how the OpenStreetMap data was selected (ODbL 4.6), so a fork points at its own code. Empty leaves the
    # address out.
    source_url: str = ""
    # The councils' kerb lines (`providers/councils/kerb_lines.py`): the local mirror `scripts/mirror_kerb_lines.py`
    # writes. Empty means kerbs come from the rules alone. `live` reads the councils' own servers instead: for
    # development only, never on a worker.
    kerb_lines: str = ""
    # Tasmania's speed limits on State roads (`providers/tas_list/speed_limits.py`): the local mirror
    # `scripts/mirror_speed_limits.py` writes. On the State roads it covers, the speed signs and curve markers follow
    # its zones instead of OSM's `maxspeed` (`core/speed_zones.py`). Empty means they follow OSM alone. `live` reads
    # the layer's own host instead: for development only, never on a worker.
    speed_limits: str = ""
    # Victoria's speed zones on every road (`providers/vic/speed_zones.py`): the local mirror
    # `scripts/mirror_speed_limits.py --state vic` writes. On the roads it covers in Victoria, the speed signs and curve
    # markers follow its zones instead of OSM's `maxspeed`. Empty means they follow OSM alone. `live` reads DTP's layer
    # instead: for development only, never on a worker.
    vic_speed_limits: str = ""
    # Victoria's speed limit signs, one by one (`providers/vic/speed_signs.py`): the local mirror
    # `scripts/mirror_speed_signs.py` writes. On Victoria's roads they stand instead of the made-up speed signs
    # (`core/posted_signs.py`). Empty means the signs are made up from the limits, as elsewhere.
    vic_speed_signs: str = ""
    # Western Australia's regulatory and warning signs, one by one (`providers/wa/road_signs.py`): the local mirror
    # `scripts/mirror_road_signs.py` writes. On WA's roads they stand instead of the made-up speed signs and the
    # stop, give way and no-turn signs OpenStreetMap maps (`core/sign_boards.py`). Empty means those stay.
    wa_road_signs: str = ""
    # South Australia's regulatory and warning signs on State maintained roads, one by one
    # (`providers/sa/road_signs.py`): the local mirror `scripts/mirror_road_signs.py --state sa` writes. They stand
    # where they really are, and signs are made up or OpenStreetMap's only elsewhere. Empty means those stay everywhere.
    sa_road_signs: str = ""
    # Microsoft's building outlines, as Overture Maps publishes them (`providers/overture/buildings.py`): the local file
    # `scripts/mirror_building_outlines.py` writes. Outside Tasmania they stand where neither OpenStreetMap nor a state's
    # own outlines have a building. Empty means those places stay open ground.
    building_outlines: str = ""
    # New South Wales' speed zones (`providers/nsw/speed_zones.py`): the local mirror
    # `scripts/mirror_speed_limits.py --state nsw` writes. On the roads whose limit is posted in NSW, the speed signs
    # and curve markers follow its zones instead of OSM's `maxspeed`. Empty means they follow OSM alone. `live` downloads
    # Transport for NSW's whole file instead: for development only, never on a worker.
    nsw_speed_limits: str = ""
    # Western Australia's legal speed limits (`providers/wa/speed_zones.py`): the local mirror
    # `scripts/mirror_speed_limits.py --state wa` writes. On the roads with a limit of their own in WA, the speed signs
    # and curve markers follow it instead of OSM's `maxspeed`. Empty means they follow OSM alone. `live` downloads
    # Main Roads' whole file instead: for development only, never on a worker.
    wa_speed_limits: str = ""
    # Victoria's arterial roads as surveyed for AusRAP (`providers/vic/road_survey.py`): the local mirror
    # `scripts/mirror_road_survey.py` writes. On the roads it covers, safety barriers stand where it has them and lanes
    # are as wide as it says (`core/road_survey.py`). Empty means barriers come from the ground's slope alone.
    vic_road_survey: str = ""
    # How wide the lanes of Sydney's State roads are (`providers/nsw/road_widths.py`): the local mirror
    # `scripts/mirror_road_survey.py --state nsw` writes. Empty means lane widths come from the road's class alone.
    nsw_road_widths: str = ""
    # Western Australia's State roads as Main Roads records them (`providers/wa/road_survey.py`): the local mirror
    # `scripts/mirror_road_survey.py --state wa` writes. On the roads it covers, lanes and shoulders are as wide as it says. Empty
    # means the usual width for the class of road.
    wa_road_survey: str = ""
    # The ACT Government's speed zones, kerbs, street trees, street lights, safety barriers, road signs
    # and land parcels (`providers/act/assets.py`): the local mirror `scripts/mirror_act.py` writes. Empty means a road in the ACT
    # is built from the national data alone.
    act_assets: str = ""
    # New Zealand's building outlines, land parcels and speed limits, and Otago's land cover (`providers/nz_records.py`):
    # the local file `scripts/mirror_new_zealand.py` writes. Empty means OpenStreetMap stands in for them. `live` asks
    # each one's service instead: for development only, never on a worker.
    nz_records: str = ""
    # The State's bridge records (`providers/tas_list/structures.py`): the local mirror `scripts/mirror_structures.py`
    # writes. Their licences are unconfirmed, so this stays empty on a worker until they are. Empty means clearances
    # come from OSM's `maxheight` alone. `live` reads the State Growth services instead: for development only.
    structures: str = ""
    # A local folder of Tasmania's newer LiDAR project DEMs, one sub-folder per project as ELVIS delivers its tiles
    # (`providers/tas_list/lidar_projects.py`). Where one is more accurate than the statewide 2 m DEM, the elevation
    # comes from it (`providers/tas_list/elevation.py`). Empty (the default) uses the statewide DEM alone. Their licence
    # is CC BY 4.0, as for all of Tasmania's LiDAR on ELVIS (Land Tasmania, Dec 2026).
    tas_lidar_projects: str = ""
    # A local folder of NSW's 1 m LiDAR tiles, as `scripts/mirror_nsw_lidar.py` lays out ELVIS's zips: one sub-folder a
    # survey, only those `providers/nsw/lidar_1m.py` lists (Mount Panorama's for now). A road wholly inside one is built
    # on it. Empty (the default) leaves such a road on NSW's 5 m DEM.
    nsw_lidar: str = ""
    # A local folder of Queensland's and the ACT's 1 m LiDAR tiles, as `scripts/mirror_lidar_surveys.py` lays out ELVIS's
    # zips: one sub-folder a survey, only those `providers/lidar_surveys.py` lists. A road with their data under it is
    # built on them. Empty (the default) leaves it on the 5 m DEMs.
    lidar_surveys: str = ""


DEFAULT_TAS_DEM = (
    "/vsicurl/https://data.source.coop/alexgleith/tasmania-dem-2m/"
    "Tasmania_Statewide_2m_DEM_14-08-2021.tif"
)


def _file_settings() -> dict:
    if CONFIG_FILE.exists():
        with CONFIG_FILE.open("rb") as f:
            return tomllib.load(f)
    return {}


def load() -> Settings:
    f = _file_settings()

    def get(env: str, key: str, default: str) -> str:
        return os.environ.get(env) or f.get(key) or default

    return Settings(
        cache_dir=Path(get("MAPCREATOR_CACHE_DIR", "cache_dir", str(REPO_ROOT / "cache"))),
        work_dir=Path(get("MAPCREATOR_WORK_DIR", "work_dir", str(REPO_ROOT / "out"))),
        tas_dem_source=get("MAPCREATOR_TAS_DEM", "tas_dem_source", DEFAULT_TAS_DEM),
        tas_chm_source=get("MAPCREATOR_TAS_CHM", "tas_chm_source", ""),
        overpass_url=get("MAPCREATOR_OVERPASS_URL", "overpass_url", "https://overpass-api.de/api/interpreter"),
        user_agent=get("MAPCREATOR_USER_AGENT", "user_agent", "mapcreator (development)"),
        osm_index=get("MAPCREATOR_OSM_INDEX", "osm_index", ""),
        preview_obj=str(os.environ.get("MAPCREATOR_PREVIEW_OBJ") or f.get("preview_obj") or "").lower()
        in ("1", "true", "yes"),
        meta_canopy=str(os.environ.get("MAPCREATOR_META_CANOPY") or f.get("meta_canopy", "1")).lower()
        not in ("0", "false", "no", "off"),
        nvis_source=get("MAPCREATOR_NVIS", "nvis_source", ""),
        svtm_source=get("MAPCREATOR_SVTM", "svtm_source", ""),
        evc_source=get("MAPCREATOR_EVC", "evc_source", ""),
        qld_re_source=get("MAPCREATOR_QLD_RE", "qld_re_source", ""),
        clum_source=get("MAPCREATOR_CLUM", "clum_source", ""),
        source_url=get("MAPCREATOR_SOURCE_URL", "source_url", "").strip(),
        kerb_lines=get("MAPCREATOR_KERB_LINES", "kerb_lines", "").strip(),
        speed_limits=get("MAPCREATOR_SPEED_LIMITS", "speed_limits", "").strip(),
        vic_speed_limits=get("MAPCREATOR_VIC_SPEED_LIMITS", "vic_speed_limits", "").strip(),
        vic_speed_signs=get("MAPCREATOR_VIC_SPEED_SIGNS", "vic_speed_signs", "").strip(),
        wa_road_signs=get("MAPCREATOR_WA_ROAD_SIGNS", "wa_road_signs", "").strip(),
        sa_road_signs=get("MAPCREATOR_SA_ROAD_SIGNS", "sa_road_signs", "").strip(),
        building_outlines=get("MAPCREATOR_BUILDING_OUTLINES", "building_outlines", "").strip(),
        nsw_speed_limits=get("MAPCREATOR_NSW_SPEED_LIMITS", "nsw_speed_limits", "").strip(),
        wa_speed_limits=get("MAPCREATOR_WA_SPEED_LIMITS", "wa_speed_limits", "").strip(),
        vic_road_survey=get("MAPCREATOR_VIC_ROAD_SURVEY", "vic_road_survey", "").strip(),
        nsw_road_widths=get("MAPCREATOR_NSW_ROAD_WIDTHS", "nsw_road_widths", "").strip(),
        wa_road_survey=get("MAPCREATOR_WA_ROAD_SURVEY", "wa_road_survey", "").strip(),
        act_assets=get("MAPCREATOR_ACT_ASSETS", "act_assets", "").strip(),
        nz_records=get("MAPCREATOR_NZ_RECORDS", "nz_records", "").strip(),
        structures=get("MAPCREATOR_STRUCTURES", "structures", "").strip(),
        tas_lidar_projects=get("MAPCREATOR_TAS_LIDAR", "tas_lidar_projects", "").strip(),
        nsw_lidar=get("MAPCREATOR_NSW_LIDAR", "nsw_lidar", "").strip(),
        lidar_surveys=get("MAPCREATOR_LIDAR_SURVEYS", "lidar_surveys", "").strip(),
    )
