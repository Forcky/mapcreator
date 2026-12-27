"""Noosa Hillclimb, Gyndier Drive, Tewantin, Queensland (OSM way 84983277 and the short ones at each end).

The road is closed to cars the rest of the year. The climb is 1.5 km with fourteen corners (Noosa Council). Nothing we
found says where on the road's 2.9 km it starts, so it starts near the bottom here.
"""

COUNCIL = "Noosa Council: 1.5 km, fourteen corners"

FACTS = {
    "name": {"value": "Noosa Hillclimb", "source": "Noosa Council", "licence": "none needed: a fact", "estimated": False},
    "width": {"value_m": 6.0, "source": "Our estimate: we found no source for it", "licence": "none needed: our own",
              "estimated": True},
    # 50 m up from the road's foot, and 1,500 m on.
    "start_line": {"line": [[153.0034325, -26.3991592], [153.0033791, -26.3991342]], "source": "Our estimate",
                   "licence": "none needed: our own", "estimated": True},
    "finish_line": {"line": [[152.993911, -26.4059508], [152.9938618, -26.4059196]],
                    "source": f"Our estimate, from the climb's length ({COUNCIL})",
                    "licence": "none needed: a fact", "estimated": True},
}
