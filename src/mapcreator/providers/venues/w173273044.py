"""Lobethal, South Australia: the 13.92 km (8.65 mile) lap of public roads through Lobethal and Charleston that held the 1939
Australian Grand Prix, kept under way 173273044, the road south from its start.

It began at the junction of the Charleston and Mount Torrens roads, ran south through Charleston to the acute Kayannie
Corner, back to Lobethal, up its main street and home by the Mount Torrens road (Old Bike Australasia, "Lobethal: Big,
bad and plenty fast"). OpenStreetMap's roads today give 14.0 km. Kayannie Corner now has a roundabout, which the lap here
drives straight across."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "width": {"value_m": 8.0, "source": "Our estimate: two lanes and a sealed edge", "licence": "none needed: our own",
              "estimated": True},
    # OpenStreetMap's streets meet at a point; the circuit's corners take in the whole junction.
    "least_radius": {"value_m": 14.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "name": {"value": "Lobethal", "source": "Old Bike Australasia", "licence": "none needed: a fact", "estimated": False},
    # Past the hairpin where the two roads meet, by enough that the grid stands clear of it. Where the real one was isn't
    # published.
    "start_line": {"line": [[138.922048, -34.8911565], [138.921966, -34.8911312]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}

# Kayannie Corner as it was, a plain junction, in place of the roundabout there now.
JOINS = {
    **OSM,
    "ways": [{"way": 1106305518, "nodes": [
        (4941357023, 138.8905348, -34.928664), (4941357038, 138.8901779, -34.9286298)]}],
}
