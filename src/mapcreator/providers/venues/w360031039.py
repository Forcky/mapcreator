"""Solitude, Germany (OSM way 360031039, Mahdentalstraße): the 11.4 km lap of 1935 to 1965, on public roads.

It's driven anticlockwise: from the start by Glemseck up to Frauenkreuz, past Büsnau to Schatten and back down the
Mahdental. The published lap is 11.4086 km (Wikipedia); this one comes to 11.38 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Solitude", "source": "Wikipedia", "licence": "none needed: a fact",
             "estimated": False},
    # At the old start and finish tower, which still stands.
    "start_line": {"line": [[9.0470002, 48.7681012], [9.0470176, 48.7681905]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 8, "source": "Our estimate, from the widths of 7.1 to 10.5 m OpenStreetMap has",
              "licence": "none needed: a fact", "estimated": True},
    "pit_lane": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The road down the Mahdental stands on a bank beside the roundabout at Schatten. How high the old bend was isn't
    # known, so it's drawn straight from one road to the other.
    "raised_since": [{"line": [[9.0911236, 48.7557492], [9.090634, 48.7564701]],
                      "source": "Our estimate, from the 1 m heights either side", "licence": "none needed: our own",
                      "estimated": True}],
}

# Two pieces that aren't there any more: the old road at Frauenkreuz, whose bed still shows in the 1 m heights, as
# the crossroads has moved 600 m south since; and the bend at Schatten, beside the roundabout that's there now.
JOINS = {
    **OSM,
    "ways": [
        {"way": 3600310391, "nodes": [
            (3507335178, 9.0369795, 48.7523705), (360031039101, 9.0369512, 48.7521879),
            (360031039102, 9.0369783, 48.751999), (360031039103, 9.0370869, 48.7517921),
            (360031039104, 9.0372501, 48.7516121), (360031039105, 9.0374404, 48.7514411),
            (360031039106, 9.0376579, 48.7512521), (360031039107, 9.0379027, 48.7510631),
            (360031039108, 9.0381882, 48.7508921), (360031039109, 9.0385282, 48.7507211),
            (360031039110, 9.0388274, 48.750604), (360031039111, 9.0391266, 48.750505),
            (360031039112, 9.0396435, 48.7503878), (360031039113, 9.0401876, 48.7502887),
            (360031039114, 9.0407317, 48.7502165), (360031039115, 9.0410853, 48.7501534),
            (360031039116, 9.0414389, 48.7500634), (360031039117, 9.0418197, 48.7499193),
            (360031039118, 9.0421189, 48.7498022), (360031039119, 9.0424317, 48.7496672),
            (360031039120, 9.0427445, 48.7495231), (360031039121, 9.0430845, 48.7493971),
            (360031039122, 9.0434925, 48.7493159), (360031039123, 9.0439414, 48.7492978),
            (360031039124, 9.0444312, 48.7493606), (258893648, 9.0449377, 48.7494485)]},
        {"way": 3600310392, "nodes": [
            (13406450411, 9.0907681, 48.7552877), (360031039201, 9.0908825, 48.7553921),
            (360031039202, 9.0909868, 48.7555158), (360031039203, 9.0910752, 48.7556522),
            (360031039204, 9.0911416, 48.7557948), (360031039205, 9.0911802, 48.7559369),
            (360031039206, 9.091185, 48.756072), (360031039207, 9.0911501, 48.7561933),
            (360031039208, 9.0910696, 48.7562944), (3144552262, 9.0909376, 48.7563686)]},
    ],
}
