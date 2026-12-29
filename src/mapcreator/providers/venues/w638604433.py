"""Bilster Berg, Germany (OSM way 638604433).

OpenStreetMap has it driven anticlockwise. The published lap is 4.2 km, 10 to 12 m wide (the operator);
OpenStreetMap's comes to 4.19 km. Its two loops, which are also driven on their own, turn off before the start line,
so they can't be layouts.
"""

FACTS = {
    "name": {"value": "Bilster Berg", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[9.0713476, 51.7936458], [9.0712264, 51.7935962]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 11, "source": "The operator: 10 to 12 m",
              "licence": "none needed: a fact", "estimated": False},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}
