"""What every data provider declares, so attribution and licence checks are automatic."""

from __future__ import annotations

from dataclasses import dataclass

# Longitudes and latitudes from OSM and the map page are WGS84, which in Australia sits within decimetres of
# GDA2020 and about 1.5 m from GDA94. The work CRSs are GDA94 MGA zones (matching theLIST's DEM and
# footprints and GA's DEM-S), so lon/lat is treated as GDA2020: pyproj then applies the published
# GDA2020 -> GDA94 transformation (7 parameters, 0.01 m), where EPSG:4326 would get a null shift and put
# the road 1.5 m off the elevation and building data.
LONLAT_CRS = 7844


@dataclass(frozen=True)
class Attribution:
    dataset: str
    holder: str
    licence: str
    licence_url: str
    # Whether content derived from this source may ship inside a public track.
    redistributable: bool = True
    note: str = ""

    def line(self) -> str:
        text = f"{self.dataset}: {self.holder}, {self.licence} ({self.licence_url})"
        return f"{text}. {self.note}" if self.note else text


OSM = Attribution(
    dataset="Road centreline and tags",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
    note="The enriched centreline ships as centreline.geojson under ODbL.",
)

# Footprints from the local OSM index, extruded into scenery (a Produced Work, so attribution is enough).
OSM_BUILDINGS = Attribution(
    dataset="Building footprints",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Levels, heights and roof shapes from the local OSM index, put on another source's footprints (theLIST's): their
# attributes only, never their outlines (`core.buildings.join_osm`). A Produced Work, so attribution is enough.
OSM_BUILDING_HEIGHTS = Attribution(
    dataset="Building levels, heights and roof shapes",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Power lines from the local OSM index, built into towers, poles and wires. The lines used ship as power.geojson.
OSM_POWER = Attribution(
    dataset="Power lines",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
    note="The power lines used ship as power.geojson under ODbL.",
)

# Railways and paths from the local OSM index (or Overpass), built into footbridges, rail bridges and the lines under
# the route's bridges (`core.rail_and_paths`): a Produced Work, so attribution is enough.
OSM_LINES = Attribution(
    dataset="Railways and paths",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Rivers, lakes and dams from the local OSM index (`osm.waterways`), drawn as water: a Produced Work, so attribution is
# enough.
OSM_WATER = Attribution(
    dataset="Rivers, lakes and dams",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Silos, tanks, towers, masts and wind turbines from the local OSM index (`osm.landmarks`), built into models: a Produced
# Work, so attribution is enough.
OSM_LANDMARKS = Attribution(
    dataset="Silos, tanks, towers, masts and wind turbines",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Street lights from the local OSM index (`osm.street_lamps`), built into columns: a Produced Work, so attribution is enough.
OSM_STREET_LIGHTS = Attribution(
    dataset="Street lights",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Towns from the local OSM index (`osm.places`), on their name signs: a Produced Work, so attribution is enough.
OSM_PLACES = Attribution(
    dataset="Names of towns",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Fixed speed cameras from the local OSM index, for the on-screen app (`core.road_guide`).
OSM_SPEED_CAMERAS = Attribution(
    dataset="Speed cameras",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Petrol stations from the local OSM index, for their canopies and ground: a Produced Work, so attribution is enough.
OSM_FUEL = Attribution(
    dataset="Petrol stations",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Car parks from the local OSM index (`osm.car_parks`), paved and marked out: a Produced Work, so attribution is enough.
OSM_PARKING = Attribution(
    dataset="Car parks",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Sports grounds from the local OSM index (`osm.sports`), with their posts and lines: a Produced Work too.
OSM_SPORTS = Attribution(
    dataset="Sports grounds",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Playgrounds from the local OSM index (`osm.playgrounds`), with made-up equipment: a Produced Work too.
OSM_PLAYGROUNDS = Attribution(
    dataset="Playgrounds",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Benches, bins, post boxes and the like from the local OSM index (`osm.street_items`): a Produced Work too.
OSM_STREET_ITEMS = Attribution(
    dataset="Benches, bins, post boxes and phone boxes",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Railway and tram platforms from the local OSM index (`osm.platforms`): a Produced Work too.
OSM_PLATFORMS = Attribution(
    dataset="Railway and tram platforms",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Beaches and other sand from the local OSM index (`osm.sand`), drawn on the ground: a Produced Work too.
OSM_LAND_COVER = Attribution(
    dataset="Forest, scrub, swamps and towns",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

OSM_SAND = Attribution(
    dataset="Beaches and sand",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# The streets, driveways, tracks and paths beside the road (`osm.streets`), drawn on the ground: a Produced Work.
OSM_STREETS = Attribution(
    dataset="Streets, driveways, tracks and paths beside the road",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Fences, walls and hedges from the local OSM index (`osm.barriers`), built into models: a Produced Work.
OSM_BARRIERS = Attribution(
    dataset="Fences, walls and hedges",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Guard rails, concrete and wire rope barriers from the local OSM index (`osm.road_barriers`), built into models: a Produced
# Work too.
OSM_ROAD_BARRIERS = Attribution(
    dataset="Guard rails and other safety barriers",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Trees and rows of trees from the local OSM index (`osm.trees`).
OSM_TREES = Attribution(
    dataset="Trees and rows of trees",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Vineyards and orchards from the local OSM index (`osm.crops`), planted in rows: a Produced Work, so attribution is enough.
OSM_CROPS = Attribution(
    dataset="Vineyards and orchards",
    holder="© OpenStreetMap contributors",
    licence="ODbL 1.0",
    licence_url="https://www.openstreetmap.org/copyright",
)

# Tasmania's State DEM, credited as NRE Tas asked (Dec 2026: all of Tasmania's LiDAR data through ELVIS is CC BY 4.0).
# A build names the release it read (`tas_list.dem.attribution`: "Tasmania 2 m DEM (2026-08-07 release)"), which takes
# the place of this undated line in ATTRIBUTION.txt.
NRE_TAS_LIDAR_CREDIT = ("Tracks derived from LiDAR data from the Department of Natural Resources and Environment "
                        "Tasmania, © State of Tasmania.")
TAS_DEM = Attribution(
    dataset="Tasmania 2 m DEM",
    holder="© State of Tasmania",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note=NRE_TAS_LIDAR_CREDIT,
)
