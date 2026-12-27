"""Longford, Tasmania: the lap of public roads that held the Australian Grand Prix in 1959 and 1965, from OpenStreetMap's
line of it (way 679757508).

OpenStreetMap's lap is 6.95 km; the published one is 7.24 km (4.5 miles). It ran clockwise from the water tower downhill
under the railway's brick viaduct, over the South Esk on King's Bridge, round the Country Club Hotel's corner, over the
railway, over the river again on Long Bridge, and home by the Flying Mile (Old Bike Australasia, "Longford: Fast, furious,
friendly"). Most of it is still a road. Both bridges are gone, and with them the ends of the roads that led to them: those
pieces come with the venue (JOINS), with the bridges put back where OpenStreetMap's line crosses the river.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "width": {"value_m": 8.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's roads meet at a point; the circuit's corners took in the whole junction.
    "least_radius": {"value_m": 14.0, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "name": {"value": "Longford", "source": "Old Bike Australasia", "licence": "none needed: a fact", "estimated": False},
    # The field set off beside the water tower, about a kilometre before the road drops to the viaduct (Old Bike
    # Australasia). The tower isn't in OpenStreetMap, so this is a kilometre back from the viaduct.
    "start_line": {"line": [[147.1371735, -41.579108], [147.1371007, -41.579061]],
                   "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # Earth moved since the last race in 1968, where the road goes straight on between the ground either side. The town's
    # flood levee, finished in 2007, crosses the lap after King's Bridge, with a pad of fill behind it. Further on the lap
    # crosses today's main road, on a bank of its own beside a roundabout.
    "raised_since": [
        {"line": [[147.1231743, -41.587829], [147.1214674, -41.5886672]],
         "source": "Northern Midlands Council, \"Longford Flood Levee\" (media release, 2019); its extent from Tasmania's "
                   "2 m heights", "licence": "none needed: a fact", "estimated": False},
        {"line": [[147.1167029, -41.5849578], [147.1153591, -41.5833579]],
         "source": "Motor Sport, \"Track visit: Longford\" (October 2005): the revised main road bisects the track; its "
                   "extent from Tasmania's 2 m heights", "licence": "none needed: a fact", "estimated": False}],
}

# The pieces that aren't a road today, the two bridges among them. Those with an 11-figure number have it from us.
JOINS = {
    **OSM,
    "ways": [
        # Today's road takes another line to the first corner.
        {"way": 679757508, "nodes": [(6364855641, 147.1406678, -41.5760194), (444187006, 147.1380133, -41.578372)]},
        # The old road under the railway, part of it a track today.
        {"way": 305851947, "nodes": [
            (244850513, 147.1276456, -41.5844432), (6364855642, 147.1275563, -41.5845165),
            (6364855643, 147.1274909, -41.584637), (3105389154, 147.1274844, -41.5847864),
            (3105389150, 147.1274844, -41.5849428), (3105389156, 147.1274517, -41.5850636),
            (3105389155, 147.1273021, -41.5852277), (3105389146, 147.1268353, -41.5854243),
            (6364855644, 147.1264075, -41.5856884), (6364855645, 147.1261623, -41.5858892),
            (6364855646, 147.1260222, -41.5860272), (6364855647, 147.125756, -41.5862455),
            (6364855648, 147.1255645, -41.5863992), (6364855649, 147.1252493, -41.5865686)]},
        # King's Bridge.
        {"way": 6797575081, "tags": {"bridge": "yes", "layer": "1"}, "nodes": [
            (6364855649, 147.1252493, -41.5865686), (6364855650, 147.1246049, -41.5870524)]},
        {"way": 6797575082, "nodes": [(6364855650, 147.1246049, -41.5870524), (418122157, 147.1244033, -41.5871903)]},
        {"way": 6797575083, "nodes": [(2460052611, 147.1167803, -41.5850182), (3002460372, 147.1153701, -41.5833687)]},
        # The old road to Long Bridge, a track today.
        {"way": 296447379, "nodes": [
            (3002460366, 147.1101304, -41.5759347), (3002458595, 147.1102576, -41.5757906),
            (6947760503, 147.1133365, -41.5741567), (6947760502, 147.1135327, -41.5738147),
            (6364855652, 147.1136654, -41.5735016)]},
        # Long Bridge.
        {"way": 6797575084, "tags": {"bridge": "yes", "layer": "1"}, "nodes": [
            (6364855652, 147.1136654, -41.5735016), (6364855653, 147.1137039, -41.5733581),
            (6364855654, 147.1137567, -41.5731391), (6364855655, 147.1140128, -41.5724943),
            (6364855656, 147.1140616, -41.5722966)]},
        {"way": 6797575085, "nodes": [
            (6364855656, 147.1140616, -41.5722966), (6364855657, 147.114021, -41.572102),
            (6364855658, 147.1139722, -41.5718647), (6364855659, 147.1139966, -41.5716214),
            (6364855660, 147.1141226, -41.5712777), (5652208284, 147.1142265, -41.5711026)]},
    ],
}
