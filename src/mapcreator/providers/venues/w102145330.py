"""Jyllandsringen, Denmark (OSM way 102145330): the full lap and the short one.

OpenStreetMap has it driven anticlockwise. The published laps are 2.300 and 1.475 km (Wikipedia); OpenStreetMap's
come to 2.27 and 1.48 km. Ours is 50 m longer on the short lap: only one link can be swapped in.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Jyllandsringen", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[9.660424, 56.1762461], [9.6604902, 56.1763282]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # OpenStreetMap's note says it's the pits.
    "pit_lane": {"ways": [102146041], **OSM},
    # Matched to the published laps by their lengths. The short lap also cuts the first bend after the link, which ours
    # doesn't.
    "layouts": [{"way": 102145330, "key": "full", "name": "Full circuit", **OSM},
                {"way": 338068115, "key": "short", "name": "Short circuit", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
