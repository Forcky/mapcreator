"""Grand Prix of Long Beach, California (OSM way 561149115, the infield section, and relation 18052024): the street
circuit since 2000, round the fountain and the hairpin.

OpenStreetMap has it driven clockwise. The published lap is 3.167 km (Wikipedia); OpenStreetMap's comes to 3.26 km.
The walls, fences and stands go up for each event and come down again.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Grand Prix of Long Beach", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # On Shoreline Drive, along the start straight. Where on it is our estimate.
    "start_line": {"line": [[-118.1871861, 33.7622371], [-118.1872479, 33.762311]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # Concrete walls with a debris fence stand along the whole lap for the race. How far from the road isn't published.
    "street_walls": {"straight_m": 2.0, "corner_m": 5.0, "source": "Our estimate", "licence": "none needed: our own",
                     "estimated": True},
}

# The two pieces that only the race uses, which OpenStreetMap has as raceways closed to traffic, so no route is
# found on them. And the four short lengths of Seaside Way under buildings and walkways, 12 to 44 m long, which are
# open to the sky here.
JOINS = {
    **OSM,
    "ways": [
        {"way": 561149115, "nodes": [
            (5411470830, -118.1858883, 33.7656636), (5411470831, -118.1857721, 33.7656198),
            (5411470832, -118.1856899, 33.7655726), (5411470833, -118.1856264, 33.7655142),
            (7200208747, -118.1855987, 33.7654787), (5411470834, -118.185568, 33.7654321),
            (5411470835, -118.1855446, 33.7653593), (7200208724, -118.1855339, 33.7653013),
            (5411470836, -118.18553, 33.7652255), (7200208719, -118.1855453, 33.7651382),
            (5411470837, -118.1855533, 33.7649709), (5411470861, -118.1855629, 33.7648781),
            (7200208709, -118.1855656, 33.7648029), (5411470838, -118.1855625, 33.7647313),
            (7200146773, -118.1855572, 33.7646411), (5411470839, -118.185539, 33.7645503),
            (7200146776, -118.1855207, 33.7644711), (5411470840, -118.1854739, 33.7643796),
            (5411470841, -118.1854117, 33.7642946), (5411470842, -118.1853116, 33.7642131),
            (5411470843, -118.1852062, 33.7641648), (5411470844, -118.1850594, 33.7641186),
            (5411470845, -118.1849254, 33.764099), (5411470846, -118.1848115, 33.7640947),
            (5411470847, -118.1846905, 33.7641018), (5411470848, -118.1845559, 33.7641236),
            (5411470849, -118.1843852, 33.7641875)]},
        {"way": 983179937, "nodes": [
            (5411470851, -118.1842557, 33.7643197), (5411470853, -118.1842126, 33.7643375),
            (5411470854, -118.1841676, 33.7643344), (5411470855, -118.1841146, 33.764301),
            (5411470856, -118.1840972, 33.7642638), (299070906, -118.1841098, 33.764217)]},
        {"way": 398031751, "nodes": [
            (4008081537, -118.191754, 33.7658406), (4008081538, -118.1916248, 33.7658408)]},
        {"way": 351202547, "nodes": [
            (5411470821, -118.189843, 33.7658826), (5411470822, -118.1897328, 33.7658857)]},
        {"way": 561149109, "nodes": [
            (5411470824, -118.1896291, 33.765887), (5411470826, -118.1891568, 33.7658855)]},
        {"way": 561149112, "nodes": [
            (5411470825, -118.1890543, 33.7658844), (5411470823, -118.1889496, 33.7658822)]},
    ],
}
