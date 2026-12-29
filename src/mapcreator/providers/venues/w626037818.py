"""Circuit de Lignières, Switzerland (OSM way 626037818, Hondakurve): today a driving centre of the Touring Club Suisse.

OpenStreetMap has it driven anticlockwise. Its published length is 1.3 km (TCS); OpenStreetMap's comes to 1.27 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit de Lignières", "source": "Touring Club Suisse", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the building OpenStreetMap calls "Boxen", the pits.
    "start_line": {"line": [[7.0752351, 47.0910337], [7.0751685, 47.0911115]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    # OpenStreetMap calls it "Boxen", 67 m by 7 m.
    "pit_buildings": [{"way": 624276560, "kind": "garages", "source": "OpenStreetMap; its use is our reading",
                       "licence": "ODbL 1.0", "estimated": True}],
    # The short cut between Hondakurve and the Zielkurve, by OpenStreetMap's name.
    "layouts": [{"way": 626037818, "key": "main", "name": "Full circuit", **OSM},
                {"way": 49048241, "key": "variante", "name": "Variante", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
