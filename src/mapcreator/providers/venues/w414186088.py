"""Sydney Motorsport Park, New South Wales (OSM way 414186088): the Gardner circuit, with the layouts OpenStreetMap's links
make of it."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Sydney Motorsport Park", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish of the main straight (node 36419691), drawn square across the road, its left end
    # first.
    "start_line": {"line": [[150.8709147, -33.8038424], [150.8709472, -33.8037099]], **OSM},
    # OpenStreetMap's "Main Pit Building", along the pit lane.
    "pit_buildings": [{"way": 129283833, "kind": "garages", **OSM}],
    # Named by their lengths: the operator gives 3.93, 4.5 and 2.8 km. The Amaroo circuit starts on another straight, which
    # a layout can't.
    "layouts": [{"way": 414186088, "key": "gardner", "name": "Gardner Circuit", **OSM},
                {"way": 257358374, "key": "brabham", "name": "Brabham Circuit", **OSM},
                {"way": 129283819, "key": "druitt", "name": "Druitt Circuit", **OSM}],
}
