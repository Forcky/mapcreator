"""Oliver's Mount, Scarborough, England (OSM way 891528712, Start/Finish Straight): the motorcycles' road circuit on
public roads, with the bends at the farm that came in 1991.

Its one right-hand hairpin has it driven anticlockwise (devittinsurance.com, "Oliver's Mount Course Guide"). The
published lap is 2.43 miles, 3.91 km (racingcircuits.info); OpenStreetMap's comes to 3.92 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Oliver's Mount", "source": "OpenStreetMap", "licence": "none needed: a fact",
             "estimated": False},
    # On the piece of road OpenStreetMap calls "Start/Finish Straight". Where on it is our estimate.
    "start_line": {"line": [[-0.4095277, 54.2593858], [-0.4096735, 54.2594145]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 6.5, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}

# Hell Drop and the way into Mountainside Hairpin: OpenStreetMap's line runs up to 5 m up the slope from the road's
# own ledge, which shows in the 1 m heights. The points between are on the ledge.
JOINS = {
    **OSM,
    "ways": [
        {"way": 891528721, "nodes": [
            (8286500119, -0.4058276, 54.2641639), (107748198, -0.4058318, 54.2643193),
            (107748202, -0.4059005, 54.264991), (107748204, -0.4059778, 54.2653419),
            (89152872100, -0.4061155, 54.2656217), (89152872101, -0.4062079, 54.2657261),
            (89152872102, -0.4062946, 54.2658312), (89152872103, -0.4063793, 54.2659369),
            (89152872104, -0.4064656, 54.2660419), (89152872105, -0.4065505, 54.266146),
            (89152872106, -0.4066408, 54.2662473), (89152872107, -0.406737, 54.2663471),
            (89152872108, -0.4068321, 54.2664477), (89152872109, -0.4069401, 54.2665442),
            (89152872110, -0.4070493, 54.2666416), (89152872111, -0.4071602, 54.2667386),
            (89152872112, -0.4072737, 54.2668341), (89152872113, -0.4073952, 54.2669257),
            (89152872114, -0.4075213, 54.2670155), (89152872115, -0.4076479, 54.2671049),
            (89152872116, -0.407779, 54.2671916), (8286500120, -0.4078876, 54.2672544)]},
        {"way": 891528722, "nodes": [
            (8286500120, -0.4078876, 54.2672544), (89152872200, -0.4079961, 54.2673176),
            (89152872201, -0.4081432, 54.2674025), (89152872202, -0.40829, 54.267487),
            (89152872203, -0.4084354, 54.2675705), (89152872204, -0.408571, 54.2676516),
            (107748223, -0.4086981, 54.2677273), (11114148722, -0.408726, 54.2677232),
            (11114148721, -0.4087454, 54.2677086), (107748224, -0.4087498, 54.2676807),
            (11114148724, -0.4087449, 54.2676595), (11114148723, -0.4087309, 54.2676369),
            (107748226, -0.4087021, 54.2676084), (107748230, -0.4085347, 54.267488),
            (11114148720, -0.4083861, 54.2673775), (107748232, -0.4082147, 54.2672428)]},
    ],
}
