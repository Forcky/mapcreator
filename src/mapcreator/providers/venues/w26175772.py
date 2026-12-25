"""Queensland Raceway, Ipswich (OSM way 26175772): the Sportsman circuit, with the other four made of the roads across its
infield. OpenStreetMap names only "The Switchback", so which is which is told from descriptions of them, and their
lengths as built are within 7% of the published ones."""

FACT = {"licence": "none needed: a fact", "estimated": False}
REGULATIONS = "2026 GT4 Australia round 3 team managers' briefing"
LAYOUT = {"source": "OpenStreetMap; which is which from published descriptions and lengths", "licence": "ODbL 1.0",
          "estimated": True}

FACTS = {
    "name": {"value": "Queensland Raceway", "source": "The track's operator", **FACT},
    "width": {"value_m": 12.0, "source": "Wikipedia, Queensland Raceway", **FACT},
    # Pole is on the drivers' right. The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "right", "source": f"{REGULATIONS}; the spacing is Baskerville Raceway's",
                 "licence": "none needed: a fact", "estimated": True},
    # Published lengths: Sportsman 2.15 km, National 3.126, Clubman 2.11, Sprint 1.89, Switchback 2.5.
    "layouts": [{"way": 26175772, "key": "sportsman", "name": "Sportsman Circuit", **LAYOUT},
                {"way": 26175790, "key": "national", "name": "National Circuit", **LAYOUT},
                {"ways": [128038373, 26175790], "key": "clubman", "name": "Clubman Circuit", **LAYOUT},
                {"ways": [128038373, 1217054911, 26175790, 1217054910], "key": "sprint", "name": "Sprint Circuit",
                 **LAYOUT},
                {"ways": [128038373, 26175790, 1155940784, 26175790, 1217054910], "key": "switchback",
                 "name": "Switchback Circuit", **LAYOUT}],
}
