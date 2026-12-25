"""Morgan Park Raceway, Warwick, Queensland (OSM way 677545751): circuit K, with four of the others its links make.

The circuits go by letters, and OpenStreetMap gives few of them, so the letters are told from the published lengths,
which the built ones are within 1% of. The rest drive two links in one lap (C, D, G and I) or leave out the start (A)."""

LENGTHS = {"source": "OpenStreetMap; the letters from the circuits' published lengths", "licence": "ODbL 1.0",
           "estimated": True}
REGULATIONS = "Supplementary regulations of the 2023 Hi-Tec Oils Super Series round 4"

FACTS = {
    "name": {"value": "Morgan Park Raceway", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # The regulations put the control line on the main straight. Here it's in front of the timing building (OSM way
    # 909106019), its left end first; they give the direction, clockwise.
    "start_line": {"line": [[152.0364706, -28.2621257], [152.03637, -28.2621113]],
                   "source": f"{REGULATIONS}; the timing building's place from OpenStreetMap", "licence": "ODbL 1.0",
                   "estimated": True},
    # Pole is on the drivers' right. The rows' spacing isn't known: it's the grid's usual one.
    "car_grid": {"pole": "right", "source": f"{REGULATIONS}; the spacing is Baskerville Raceway's",
                 "licence": "none needed: a fact", "estimated": True},
    # Published lengths: K 2.967 km, J 3.094, H 2.376, E 2.1, B 1.2.
    "layouts": [{"way": 677545751, "key": "k", "name": "Circuit K", **LENGTHS},
                {"ways": [677545755, 677545756], "key": "j", "name": "Circuit J", **LENGTHS},
                {"way": 677545752, "key": "h", "name": "Circuit H", **LENGTHS},
                {"way": 677545755, "key": "e", "name": "Circuit E", **LENGTHS},
                {"ways": [677545755, 677545758, 677545759], "key": "b", "name": "Circuit B", **LENGTHS}],
}
