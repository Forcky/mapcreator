"""Cyprus: the south of the island, for now by a job file only (`regions.job_region`); the service doesn't offer it.

`regions.mapped` is most of it. Its own:
- Heights 1 m apart from the Department of Lands and Surveys' laser survey of 2019, through Mapterhorn's tiles
  (`providers.mapterhorn`), which have the ground at its true place to half a metre. `SURVEYED` is where it went, and so
  what's offered: the areas under the Government's control and the British bases. The north has no survey but a strip.
- Kilometres an hour and British ways of marking a road (`core.road_rules.CYPRUS`).
- Pine forest on the hills, olives, carobs, vines and citrus below, and grass that is straw all summer (`core.woods`).
"""

from __future__ import annotations

import numpy as np
import shapely

from mapcreator.config import Settings
from mapcreator.core import grass, woods
from mapcreator.core.houses import Houses
from mapcreator.core.road_rules import CYPRUS as RULES
from mapcreator.providers.base import Attribution
from mapcreator.providers.mapterhorn import Mapterhorn
from mapcreator.regions.mapped import Country, region

EPSG = 32636  # UTM zone 36N
SURVEY = Attribution(dataset="Digital terrain model of Cyprus, 1 m (2019)",
                     holder="Department of Lands and Surveys, Republic of Cyprus (data.gov.cy)", licence="CC BY 4.0",
                     licence_url="https://creativecommons.org/licenses/by/4.0/")


def _line(text: str) -> list[tuple[float, float]]:
    return [tuple(map(float, p.split(","))) for p in text.split()]


# The survey's edge, to 200 m, from its own outline in Mapterhorn's archive (`cy.tar`, `coverage.gpkg`), and round the coast
# a few kilometres out to sea. One square north of Athienou was never flown.
_EDGE = (
    "32.304,35.091 32.301,35.089 32.305,35.083 32.323,35.071 32.361,35.047 32.402,35.04 32.429,35.045 "
    "32.459,35.06 32.488,35.084 32.506,35.11 32.518,35.137 32.541,35.154 32.551,35.176 32.572,35.17 32.589,35.178 "
    "32.611,35.18 32.623,35.193 32.669,35.194 32.677,35.187 32.717,35.18 32.707,35.171 32.708,35.152 "
    "32.726,35.144 32.726,35.163 32.753,35.163 32.753,35.13 32.758,35.126 32.781,35.128 32.799,35.118 "
    "32.808,35.106 32.814,35.107 32.814,35.101 32.824,35.101 32.825,35.089 32.87,35.09 32.87,35.101 32.918,35.101 "
    "32.926,35.108 32.98,35.109 32.981,35.121 32.988,35.123 33,35.141 32.973,35.141 32.973,35.163 33,35.163 "
    "33,35.149 33.023,35.148 33.027,35.16 33.124,35.16 33.137,35.169 33.137,35.18 33.143,35.192 33.2,35.192 "
    "33.22,35.185 33.22,35.208 33.247,35.208 33.247,35.185 33.235,35.185 33.236,35.175 33.247,35.172 "
    "33.274,35.174 33.291,35.165 33.302,35.168 33.306,35.175 33.318,35.173 33.325,35.181 33.347,35.182 "
    "33.355,35.174 33.372,35.178 33.373,35.185 33.389,35.194 33.412,35.17 33.424,35.17 33.422,35.145 33.43,35.128 "
    "33.439,35.128 33.439,35.117 33.45,35.108 33.466,35.101 33.466,35.117 33.494,35.117 33.493,35.072 "
    "33.521,35.072 33.521,35.067 33.545,35.067 33.545,35.06 33.555,35.06 33.554,35.049 33.63,35.049 33.63,35.036 "
    "33.74,35.036 33.74,35.048 33.795,35.048 33.795,35.07 33.85,35.07 33.85,35.061 33.904,35.061 33.904,35.07 "
    "34.004,35.069 34.007,35.062 34.035,35.043 34.045,35.029 34.056,35.016 34.065,35.013 34.062,35.008")
_SEA = (
    "34.12,35.0 34.13,34.95 34.05,34.91 33.9,34.89 33.76,34.92 33.71,34.9 33.68,34.8 33.5,34.71 33.3,34.65 "
    "33.15,34.65 33.1,34.63 33.12,34.55 33.05,34.51 32.9,34.51 32.87,34.58 32.84,34.61 32.7,34.58 32.4,34.69 "
    "32.33,34.76 32.32,34.81 32.25,34.89 32.24,34.96 32.23,35.1 32.283,35.105")
SURVEYED = shapely.Polygon(_line(_EDGE) + _line(_SEA)).difference(shapely.box(33.438, 35.01, 33.494, 35.05))


def _fine(settings: Settings, epsg: int | str) -> list:
    from pyproj import Transformer

    def surveyed(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return shapely.contains_xy(SURVEYED, *lonlat.transform(x, y))

    lonlat = Transformer.from_crs(epsg, 4326, always_xy=True)
    return [Mapterhorn(settings.cache_dir, epsg, name="cyprus_1m", zoom=16, credit=SURVEY, cover=surveyed,
                       user_agent=settings.user_agent)]


# Rendered blocks and stone walls, under flat roofs or red tiles (estimates).
HOUSES = Houses((("harling", 0.75), ("stone_buff", 0.25)), (("tiles_terracotta", 1.0),), pitch_deg=(18.0, 26.0), two_floors=0.6,
                gabled=0.4, flat=0.55, overhang_m=0.35, chimneys=0.25,
                offices=(("office_render", 0.85), ("office_glass", 0.1), ("office_sandstone", 0.05)), base="base_render")


# The Troodos hills from about 400 m up, where a village's gardens have no palms.
HILLS = shapely.Polygon([(32.45, 35.09), (32.48, 34.87), (32.72, 34.8), (33.0, 34.8), (33.3, 34.86), (33.3, 34.98), (33.0, 35.06)])


def _planting(lonlat: tuple[float, float]):
    return woods.MEDITERRANEAN_HILLS if HILLS.contains(shapely.Point(lonlat)) else woods.MEDITERRANEAN


CYPRUS = region(Country(
    key="cy", name="Cyprus", epsg=EPSG, bbox=tuple(SURVEYED.bounds), outline=SURVEYED, fine=_fine, rules=RULES,
    planting=_planting, rough_from_m=600.0, houses=lambda lonlat: HOUSES, height_datum="MSL",
    ground_of=woods.DRY_GROUND_OF, look=grass.MEDITERRANEAN, bushes=woods.DRY_BUSHES))
