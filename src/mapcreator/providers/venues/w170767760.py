"""Ring Djursland, Denmark (OSM way 170767760).

OpenStreetMap has it driven clockwise. The published lap is 1.750 km (Wikipedia); OpenStreetMap's comes to 1.74 km.
"""

FACTS = {
    "name": {"value": "Ring Djursland", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On the longest straight, past the paddock's buildings. Where on it is our estimate.
    "start_line": {"line": [[10.6829019, 56.3372432], [10.6828815, 56.3371538]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
