"""Symmons Plains Raceway, Tasmania (OSM way 141008363)."""

FACTS = {
    "name": {"value": "Symmons Plains Raceway", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # The hairpin's tarmac runs out to the trap behind it (OSM way 347401264). No open source gives its shape, so it's
    # worked out from the two (`core.race.run_off`).
    "sealed_run_off": [{"to_area": 347401264, "source": "supercars.com, 6 April 2017: the hairpin's tarmac run-off was "
                                                        "extended", "licence": "none needed: a fact", "estimated": True}],
}
