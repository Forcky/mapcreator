"""Wakefield Park, near Goulburn, New South Wales (OSM way 243608030), as it was until it closed in 2022.

It reopened in 2024 as One Raceway, with a lap of 2.35 km instead of 2.2 km. OpenStreetMap still has the old one."""

FACTS = {
    "name": {"value": "Wakefield Park (before 2024)", "source": "OpenStreetMap", "licence": "ODbL 1.0",
             "estimated": False},
    # Raced clockwise. Nothing gives the line's place: here it's in front of race control (OSM way 243608045), its left
    # end first.
    "start_line": {"line": [[149.6853431, -34.8401112], [149.6854477, -34.8401372]],
                   "source": "A guess from race control's place in OpenStreetMap", "licence": "ODbL 1.0",
                   "estimated": True},
}
