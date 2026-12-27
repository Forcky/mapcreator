"""Raleigh International Raceway, near Coffs Harbour, New South Wales (OSM way 221417892).

OpenStreetMap's lap is 1.01 km. The track's owners say 1.05 km (visitnsw.com), and an event's regulations 1.1 km. The short
piece across the middle, for rallycross, isn't built."""

REGULATIONS = "Regulations of the 2024 Volkswagen Spectacular's event at Raleigh (volkswagenspectacular.com)"

FACTS = {
    "name": {"value": "Raleigh International Raceway", "source": "visitnsw.com", "licence": "none needed: a fact",
             "estimated": False},
    # The regulations give the direction, clockwise, but not the line's place. Here it's near the end of the longest
    # straight, its left end first.
    "start_line": {"line": [[152.9888284, -30.4292511], [152.9888548, -30.4293386]],
                   "source": f"{REGULATIONS}; the place is a guess from OpenStreetMap", "licence": "ODbL 1.0",
                   "estimated": True},
}
