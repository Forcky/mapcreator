"""Spa-Francorchamps, Belgium (OSM way 1091939386, Route de l'Eau Rouge): the old circuit by Burnenville, Malmedy, Masta
and Stavelot, raced until 1978.

It's driven clockwise, as today's is. The published lap is 14.1 km (Wikipedia); on today's roads it's 14.06 km. Two
thirds of it are public roads, and the rest is today's circuit.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Spa-Francorchamps: the old circuit", "source": "Wikipedia", "licence": "none needed: a fact",
             "estimated": False},
    # On the way down to Eau Rouge, beside the older pits. Where on it is our estimate.
    "start_line": {"line": [[5.9675579, 50.4447346], [5.9674549, 50.4446731]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 9, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}

# Pieces that aren't there any more: from the end of the Kemmel straight to the road down, over Les Combes'
# chicane; the road's last 230 m before Blanchimont; and the run by where the Bus Stop chicane is now. Then two
# short ones through today's junctions, and the old bend at Stavelot, which is a slip road now, with its ends
# eased. They're drawn between the roads at their ends.
JOINS = {
    **OSM,
    "ways": [
        {"way": 10919393861, "nodes": [
            (258602578, 5.977466, 50.431758), (1091939386101, 5.9775691, 50.4315248),
            (1091939386102, 5.9776415, 50.431287), (1858267043, 5.977658, 50.431047)]},
        {"way": 10919393862, "nodes": [
            (12100908326, 5.957871, 50.430079), (1091939386201, 5.9581832, 50.4302616),
            (1091939386202, 5.9585161, 50.4304318), (1091939386203, 5.95886, 50.4305952),
            (1091939386204, 5.9592051, 50.4307575), (1091939386205, 5.9595416, 50.4309243),
            (1091939386206, 5.9598598, 50.431101), (1091939386207, 5.9601499, 50.4312934),
            (258602608, 5.960402, 50.431507)]},
        {"way": 10919393863, "nodes": [
            (258602616, 5.966417, 50.441291), (1091939386301, 5.966396, 50.4415209),
            (1091939386302, 5.9663882, 50.4417548), (1091939386303, 5.966383, 50.4419901),
            (1091939386304, 5.9663699, 50.4422242), (1091939386305, 5.9663385, 50.4424546),
            (1091939386306, 5.966278, 50.4426787), (1091939386307, 5.966178, 50.442894),
            (258602621, 5.966028, 50.443098)]},
        {"way": 10919393864, "nodes": [
            (147753512, 5.9811816, 50.4281769), (1091939386401, 5.9817556, 50.4281322),
            (1091939386402, 5.9823298, 50.4280878), (3306208159, 5.9829038, 50.4280431)]},
        {"way": 10919393865, "nodes": [
            (252153712, 5.9915336, 50.4167778), (1091939386501, 5.9912326, 50.4166626),
            (1091939386502, 5.990932, 50.416547), (293238026, 5.9906332, 50.4164296)]},
        {"way": 10919393866, "nodes": [
            (3288182587, 5.952242, 50.4040997), (1091939386601, 5.9519667, 50.404121),
            (1091939386602, 5.9517016, 50.4041848), (1091939386603, 5.9514452, 50.404272),
            (395075175, 5.9511962, 50.4043633), (6572005803, 5.9509468, 50.4044502),
            (1123195464, 5.9507072, 50.4045507), (10094822225, 5.9505786, 50.4046143),
            (6804184472, 5.950436, 50.4046988), (395075174, 5.9502822, 50.4047974),
            (1123195386, 5.9500396, 50.4049922), (10094822224, 5.9499131, 50.4051015),
            (395075173, 5.9498078, 50.4052106), (10094822223, 5.9496971, 50.4053323),
            (10094822222, 5.9495936, 50.4054735), (395075172, 5.9494382, 50.4057471),
            (1091939386701, 5.9493658, 50.4060032), (1091939386702, 5.94933, 50.406264),
            (1091939386703, 5.9493282, 50.4065268), (1091939386704, 5.9493581, 50.4067896),
            (1091939386705, 5.9494172, 50.4070497), (147754082, 5.949503, 50.407305)]},
    ],
    # The lanes of today's junctions where the lap now goes straight through.
    "gone": [234705646, 1410048179, 1410048178, 294910454, 34403860],
}
