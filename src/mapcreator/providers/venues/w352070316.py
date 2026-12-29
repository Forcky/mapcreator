"""Daytona International Speedway, Florida (OSM way 352070316): the sports car course, on the infield road and most of
the oval.

OpenStreetMap has it driven anticlockwise. The published lap is 5.729 km (Wikipedia); OpenStreetMap's comes to 5.73
km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Daytona International Speedway: road course", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the middle of the main grandstand. Where on the front straight it is is our estimate.
    "start_line": {"line": [[-81.0728087, 29.18761], [-81.072893, 29.1876618]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [352067003], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The 1 m heights show the banking, and the road leans as they have it, up to this.
    "steep_banks": {"most_deg": 31, "source": "NASCAR's published banking (Wikipedia)", "licence": "none needed: a fact",
                    "estimated": False},
}
