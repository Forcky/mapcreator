"""Middle Ridge, Toowoomba, Queensland: the 4.2 km (2.6 mile) lap of public roads raced on in the Carnival of Flowers of 1958,
1960 and 1961, kept under way 155375974, Stenner Street.

It ran clockwise: Stenner, Mackenzie, Alderley and Rowbotham Streets (the Autosport forum's "Middle Ridge" and "Toowoomba race
events"). The curve that led from Stenner Street to Mackenzie Street is built over, so the lap here goes on to today's
corner, and OpenStreetMap's streets give 4.4 km."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "width": {"value_m": 8.0, "source": "Our estimate: two lanes and a sealed edge",
              "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's streets meet at a point; the circuit's corners take in the whole junction.
    "least_radius": {"value_m": 14.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "name": {"value": "Middle Ridge", "source": "the Autosport forum", "licence": "none needed: a fact", "estimated": False},
    # On Stenner Street's straight (the Autosport forum). Where on it is our guess.
    "start_line": {"line": [[151.9720817, -27.596519], [151.9720948, -27.5964476]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}

# Plain junctions, as they were, in place of today's roundabouts.
JOINS = {
    **OSM,
    "ways": [
        {"way": 173132009, "nodes": [
            (1831438962, 151.9696495, -27.5961555), (90173132009, 151.9695419, -27.5961408),
            (1839605275, 151.9695599, -27.5960325)]},
        {"way": 173135294, "nodes": [
            (6113368604, 151.9702069, -27.5920307), (90173135294, 151.9701953, -27.5919274),
            (1839637554, 151.9702183, -27.5918936)]},
        {"way": 173132013, "nodes": [
            (6115271860, 151.9709809, -27.587944), (90173132013, 151.9709991, -27.5878611),
            (6115271859, 151.9710944, -27.5878779)]},
        {"way": 173132008, "nodes": [
            (1839605251, 151.9834516, -27.589595), (90173132008, 151.9835488, -27.5896084),
            (1839605255, 151.9835349, -27.5896884)]},
    ],
}
