"""Victor Harbor, Fleurieu Peninsula, South Australia: the 12.55 km lap of public roads to Port Elliot and back that held the
South Australian Centenary Grand Prix of December 1936, counted since as the 1937 Australian Grand Prix, kept under way
192355328, Waterport Road.

It ran clockwise: Waterport Road, Seaview Corner, Port Elliot Road through Port Elliot and along the Chiton Straight, Hell
Bend, Adelaide Road, and right at Nangawooka back into Waterport Road (theracetorque.com, "Wrong Year, Wrong Name: The 1937
AGP"). OpenStreetMap's roads today give 12.8 km. Its back straight was dirt then; it's sealed
now."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "width": {"value_m": 8.0, "source": "Our estimate: two lanes and a sealed edge",
              "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's streets meet at a point; the circuit's corners take in the whole junction.
    "least_radius": {"value_m": 14.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "name": {"value": "Victor Harbor", "source": "theracetorque.com", "licence": "none needed: a fact", "estimated": False},
    # On Waterport Road after its left-hand kink, by the pits and grandstand (theracetorque.com). Where exactly is
    # our guess.
    "start_line": {"line": [[138.6474312, -35.52469], [138.6474478, -35.524761]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # From 200 km/h down to two bends of about 45 m radius on a road 8 m wide, where two cars side by side don't fit: 5 of
    # 10 such cars left it about 11,300 m round, and none of 10 at this pace, which costs a car alone 0.6 to 0.9 s (in game,
    # 31 Dec 2026).
    "ai_paces": [{"line": [[138.6341887, -35.5220355], [138.6346568, -35.5191743]], "pace": 0.85,
                  "source": "our own races against the game's AI", "licence": "none needed: our own", "estimated": True}],
}

# Plain junctions, as they were, in place of today's roundabouts.
JOINS = {
    **OSM,
    "ways": [
        {"way": 23075249, "nodes": [
            (249072725, 138.639299, -35.5365832), (90023075249, 138.6389258, -35.5366871),
            (249072723, 138.638951, -35.5363957)]},
        {"way": 489185635, "nodes": [
            (4814560058, 138.6337469, -35.519476), (4814560052, 138.6339747, -35.5190653)]},
    ],
    "gone": [23075195, 489185636, 542829858, 558791632],
}
