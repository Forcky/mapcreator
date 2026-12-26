"""Albert Park, Melbourne, Victoria: a circuit on public roads (OSM relation 280443, kept under way 15856988, Lakeside
Drive). This is the lap as it has been since 2022, 5.28 km.

The walls, fences and stands of the Grand Prix go up each year and come down again, so OpenStreetMap has none of them."""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    # The FIA's Appendix O asks at least this of a circuit cars race on. No source we may use gives the real width.
    "width": {"value_m": 12.0, "source": "Our estimate, from FIA Appendix O's least width for a circuit",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's streets meet at a point; the circuit's corners take in the whole junction.
    "least_radius": {"value_m": 16.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # Concrete walls with a debris fence stand along the whole lap for the race. How far from the road isn't published.
    "street_walls": {"straight_m": 2.5, "corner_m": 6.0, "source": "Our estimate", "licence": "none needed: our own",
                     "estimated": True},
    "name": {"value": "Albert Park Circuit", **OSM},
    # OpenStreetMap's start and finish (node 9123374386), drawn square across the road, its left end first: the relation
    # gives the lap in its order, clockwise.
    "start_line": {"line": [[144.9689439, -37.8500878], [144.9690247, -37.8500246]], **OSM},
    # OpenStreetMap maps it as a service road, and gives it the lap's `pit_lane` role.
    "pit_lane": {"ways": [28119448], **OSM},
}

# The pieces of the lap that a route isn't found on: raceways OpenStreetMap maps as disused, the aisle of a car park, and
# service roads cars are kept off. Each has its way's own nodes, as (id, longitude, latitude), so that it joins the roads.
JOINS = {
    **OSM,
    "ways": [
        {"way": 1070446542, "nodes": [
            (9823731206, 144.9627801, -37.8420034), (9649446757, 144.9629024, -37.8419873),
            (159360004, 144.9630962, -37.8419617)]},
        {"way": 784087846, "nodes": [
            (159360004, 144.9630962, -37.8419617), (9123374398, 144.9633714, -37.841923),
            (9649446754, 144.9634911, -37.8418993), (9123374397, 144.9635653, -37.8418787),
            (9649446755, 144.9636277, -37.8418457), (520248865, 144.9636783, -37.841801)]},
        {"way": 987030978, "nodes": [
            (520248865, 144.9636783, -37.841801), (9681584293, 144.963709, -37.8417534),
            (1667233241, 144.9637298, -37.8417144), (9649438671, 144.9637499, -37.841662),
            (9681584294, 144.963758, -37.841617), (520248863, 144.9637604, -37.8415735),
            (159359997, 144.9636942, -37.8402557)]},
        {"way": 987030982, "nodes": [
            (9649515932, 144.9658611, -37.8387436), (9681584287, 144.9658906, -37.8387232),
            (9681584288, 144.9659062, -37.8387128), (9681584289, 144.9659204, -37.8387037),
            (9681584290, 144.9659743, -37.8386866), (8017899862, 144.9660099, -37.8386728),
            (7324196055, 144.9665581, -37.8384959), (7324196079, 144.9667039, -37.8384491),
            (7324196090, 144.9668796, -37.8383915), (7324196043, 144.9670475, -37.8383327),
            (7324196106, 144.9672389, -37.8382535), (7324143937, 144.9673807, -37.8381915),
            (9652345525, 144.9675862, -37.8380925)]},
        {"way": 1050371045, "nodes": [
            (9652345525, 144.9675862, -37.8380925), (8017899864, 144.9677048, -37.8380353),
            (7324143969, 144.967789, -37.8379966)]},
        {"way": 1013633268, "nodes": [
            (7324143969, 144.967789, -37.8379966), (159337120, 144.9679594, -37.8379181)]},
        {"way": 979723480, "nodes": [
            (7324272228, 144.9751499, -37.8482665), (1667340786, 144.974859, -37.8480585),
            (1667340779, 144.9748397, -37.8480477), (1667340776, 144.9748159, -37.8480391),
            (1667340772, 144.9747921, -37.8480332), (1667340768, 144.9747472, -37.8480297),
            (1667340770, 144.9746991, -37.8480298), (1667340774, 144.9746326, -37.8480377),
            (1667340790, 144.9741322, -37.848093), (1667340803, 144.9739301, -37.8481171),
            (1667340811, 144.9735729, -37.848152), (1667340809, 144.9735127, -37.8481495),
            (1667340807, 144.9734546, -37.8481441), (1667340805, 144.9733927, -37.8481302),
            (1667340799, 144.9733468, -37.8481163), (1667340794, 144.9733002, -37.8480982),
            (1667340788, 144.9732543, -37.8480734), (1667340778, 144.9732146, -37.8480475),
            (7324143953, 144.9730204, -37.8479043)]},
    ],
}
