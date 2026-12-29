"""Rouen-Les-Essarts, France (OSM way 1274792915, D 938): the first lap, of 1950 to 1954, on public roads.

It's driven clockwise: down from Les Essarts to the Nouveau Monde hairpin, up the climb to L'Étoile and back through
the forest (8W, forix.com). The published lap is 5.100 km (Wikipedia); the same roads come to 5.09 km in
OpenStreetMap today. The longer laps that followed used roads the motorway has cut. The pits and stands went in 1999.
"""

FACTS = {
    "name": {"value": "Rouen-Les-Essarts", "source": "The circuit's own name (Wikipedia)",
             "licence": "none needed: a fact", "estimated": False},
    # On the straight down from Les Essarts, before the first bends. Where on it is our estimate.
    "start_line": {"line": [[1.0107374, 49.3329084], [1.0106101, 49.3329429]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 7.5, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
