"""Symmons Plains Raceway, Tasmania (OSM way 141008363)."""

# The finding of 2010 describes the track: only its facts are used.
CORONER = {"source": "Coroner's Court of Tasmania, a finding of 2010, sections 13.5 to 13.12",
           "licence": "none needed: a fact"}

FACTS = {
    "name": {"value": "Symmons Plains Raceway", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # OSM's way named "Pit Garages".
    "pit_buildings": [{"way": 347401152, "kind": "garages", "source": "OpenStreetMap", "licence": "ODbL 1.0",
                       "estimated": False}],
    # The bus stop, just after Turn 2, is the motorcycles' way round. It's 10 m wide between its two corners, and about
    # 8 m at its narrowest just past the second, which isn't built.
    "layouts": [{"way": 141008363, "key": "cars", "name": "Car circuit", "estimated": False, **CORONER},
                {"way": 219074167, "key": "bus_stop", "name": "Bus stop circuit", "width_m": 10.0, "estimated": False,
                 **CORONER}],
}
