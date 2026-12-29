"""Norisring, Nuremberg, Germany (OSM way 1424840996, Zeppelinstraße): the street circuit round the Zeppelin grandstand.

It's driven anticlockwise: the Grundig hairpin, at the south-eastern end, is the first corner after the long start
and finish straight (the FIA). The published lap is 2.300 km (the same); OpenStreetMap's comes to 2.25 km.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Norisring", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish point.
    "start_line": {"line": [[11.1261967, 49.4305655], [11.1261229, 49.4304895]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 12, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap describes it as the "Norisring Pit Lane".
    "pit_lane": {"ways": [128738913], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
}

# The start and finish straight, a private road that no route is found on, and the pit lane beside it.
# OpenStreetMap has them both; the pit lane's last 25 m, back to the track, are ours.
JOINS = {
    **OSM,
    "ways": [
        {"way": 1424841000, "nodes": [
            (13096787673, 11.1212869, 49.4332159), (13096787674, 11.121302, 49.4331818),
            (11237259742, 11.1214941, 49.4327243), (1533304388, 11.1215189, 49.4326729),
            (11237238134, 11.1215504, 49.4326158), (1533304384, 11.1216086, 49.4325311),
            (11237238133, 11.1216405, 49.4324934), (11237238129, 11.12168, 49.4324528),
            (1533304381, 11.1217469, 49.4323981), (11237238128, 11.1218243, 49.4323476),
            (1533304376, 11.1219153, 49.4322931), (1533304372, 11.1221771, 49.4321624)]},
        {"way": 139933007, "nodes": [
            (1533304372, 11.1221771, 49.4321624), (1421406329, 11.1223557, 49.4320829),
            (12037503466, 11.1261598, 49.4305275), (13944502152, 11.1266334, 49.4303301),
            (1421406326, 11.1268929, 49.430222), (959576445, 11.1271574, 49.430114)]},
    ],
    "beside": [
        {"way": 128738913, "tags": {"name": "Pit lane", "oneway": "yes"}, "nodes": [
            (1533304372, 11.1221771, 49.4321624), (12039858096, 11.1222252, 49.4320292),
            (1421830590, 11.1222728, 49.4320021), (11237259770, 11.1223772, 49.4319502),
            (1421830588, 11.1228329, 49.4317619), (1421830586, 11.1240756, 49.4312567),
            (13944502153, 11.1242922, 49.4311681), (1421830580, 11.1263404, 49.43033),
            (1421830581, 11.1267967, 49.4301448), (1421830577, 11.1270068, 49.4300616),
            (249440486, 11.1273149, 49.430007)]},
    ],
}
