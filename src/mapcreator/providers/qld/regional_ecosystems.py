"""Queensland's Regional Ecosystems (Queensland Herbarium, CC BY 4.0): the dominant regional ecosystem (RE) and broad
vegetation group (BVG) of each 10 m cell, from "Biodiversity status of 2021 remnant regional ecosystems - Queensland"
(version 13.1, May 2024), with each RE's description from the Regional Ecosystem Description Database (REDD, version
13.1).

The map is 730,000 polygons covering the whole state, mapped at 1:100,000 (1:50,000 in the Wet Tropics and parts of
the south-east, 1:25,000 in Brisbane). Its metadata says "the positional accuracy of RE data, mapped at a scale of
1:100,000, is 100 metres", and that linework at a larger scale "should be used as a guide only". Unlike Victoria's
EVCs it maps cleared land too, as "non-remnant", and plantations and water by name; those say nothing about the
ground, so CLUM, NVIS and WorldCover decide there (`core.landcover`).

A polygon may hold up to five REs (`re` "12.8.19/12.8.7", with percentages `pc1`-`pc5`). The map can't say where in
the polygon each lies, so each cell takes the polygon's dominant RE (`re1`) and dominant BVG (`dbvg1m`). The grid
stores a number per (re1, dbvg1m) pair; the table beside it names both, with the dominant RE's description, structure
and wetland system from the REDD, and the BVG's description.

The State serves it from an ArcGIS MapServer (layer 2) and as a QSpatial download. A build never fetches it: mirror
it once with `scripts/mirror_qld_re.py`, which pages the MapServer, burns the polygons into a 10 m grid in GDA94 /
Australian Albers (EPSG:3577, one grid for a state three MGA zones wide), writes it as a COG, and writes the table as
a CSV beside it with the same name. Point `qld_re_source` at the COG. Only the corridor's blocks are read, as for
Victoria's EVCs, once a build for both the ground classes and the trees (`core.species.QldReMap`, which types trees
by each RE's description).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from mapcreator.providers.base import Attribution
from mapcreator.providers.vic import evc

# The licence and custodian as the publisher's records state them: the QSpatial record of "Biodiversity status of
# 2021 remnant regional ecosystems - Queensland" ("This material is licensed under a Creative Commons - Attribution
# 4.0 Australia licence", linking CC BY 4.0; "The Department of the Environment, Tourism, Science and Innovation
# requests attribution in the following manner: © The State of Queensland 2025"), and data.qld.gov.au's records of
# the series and of the REDD ("Creative Commons Attribution 4.0").
ATTRIBUTION = Attribution(
    dataset='"Biodiversity status of 2021 remnant regional ecosystems - Queensland" (version 13.1) and the Regional '
            'Ecosystem Description Database (version 13.1), Queensland Herbarium',
    holder="© The State of Queensland 2025 (Department of the Environment, Tourism, Science and Innovation)",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
)
SERVICE = "https://spatial-gis.information.qld.gov.au/arcgis/rest/services/Biota/RegionalEcosystemMapping/MapServer"
LAYER = 2  # Biodiversity status - remnant
BVG_TABLE = 34  # Broad vegetation group 1 million lookup table - remnant
# The REDD workbook is found through data.qld.gov.au's catalogue API by its dataset's name (its download address
# carries the catalogue's ids): the XLSX resource named for this version.
REDD_DATASET = "regional-ecosystem-description-database"
REDD_API = f"https://www.data.qld.gov.au/api/3/action/package_show?id={REDD_DATASET}"
METADATA = ("https://www.data.qld.gov.au/dataset/"
            "biodiversity-status-of-pre-clearing-and-2021-remnant-regional-ecosystems-queensland-series")
VERSION = "13.1"
EPSG = 3577  # GDA94 / Australian Albers: the map's own datum (GDA94), one grid across MGA zones 54 to 56
CELL_M = 10.0
NO_DATA = evc.NO_DATA  # 0: outside Queensland (the sea, other states); the EVC reader fills with it
BLOCK = evc.BLOCK  # 512 cells a side: the EVC reader's blocks


@dataclass(frozen=True)
class RegionalEcosystem:
    re1: str  # the dominant RE, such as "12.8.19" or "12.8.14a", or a label: "non-remnant", "water", ...
    bvg: str  # the dominant broad vegetation group at 1:1M, such as "29b"
    description: str  # the RE's (or vegetation community's) description in the REDD; "" if it has none
    structure: str  # its structure in the REDD, such as "Open Forest"; "" for a vegetation community
    wetland: str  # its wetland system in the REDD, such as "Palustrine" or "Not a Wetland"


def read_table(path: str | Path) -> dict[int, RegionalEcosystem]:
    """Grid number -> its dominant RE and BVG with the REDD's words, from the mirror's CSV."""
    with open(path, encoding="utf-8", newline="") as f:
        return {int(r["id"]): RegionalEcosystem(r["re1"], r["dbvg1m"], r["description"], r["structure"], r["wetland"])
                for r in csv.DictReader(f)}


class RegionalEcosystems(evc.Evcs):
    """The RE numbers at points in a region's CRS, read from a local COG for one corridor (the EVC reader's blocks,
    with this map's CRS and table), with an optional halo (`load_corridor(..., halo_m)`) for the trees' search for
    the nearest typed RE, and `subset` to cut a smaller corridor from one read."""

    epsg = EPSG

    def __init__(self, source: str, region_epsg: int):
        from pyproj import Transformer

        self.source, self._region_epsg = source, region_epsg
        self.table = read_table(Path(source).with_suffix(".csv"))
        self._to_evc = Transformer.from_crs(region_epsg, EPSG, always_xy=True)
        self._blocks = None
        self.halo = 0

    def numbers(self, x, y):
        """The grid number at each point; NO_DATA outside Queensland or the loaded blocks."""
        return self.evcs(x, y)
