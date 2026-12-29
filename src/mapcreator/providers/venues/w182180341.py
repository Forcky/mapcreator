"""The Ridge Motorsports Park, Washington (OSM way 182180341): the full circuit, and the lap by the chicane on its front
straight.

OpenStreetMap has it driven anticlockwise. The published laps are 3.975 and 4.023 km (Wikipedia); OpenStreetMap's
come to 3.91 and 3.95 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "The Ridge Motorsports Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Between the two long buildings beside the pit lane. Where on the straight it is is our estimate.
    "start_line": {"line": [[-123.1935759, 47.2547591], [-123.1935771, 47.254669]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [182180936], **OSM},
    # Matched to the published laps by their lengths.
    "layouts": [{"way": 182180341, "key": "full", "name": "Full circuit", **OSM},
                {"way": 182180940, "key": "chicane", "name": "With the chicane", **OSM}],
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
