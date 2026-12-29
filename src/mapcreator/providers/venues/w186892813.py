"""Harewood Speed Hillclimb, West Yorkshire, England (fourteen OSM ways, start to finish).

It's 1,448 m long, with four left-hand and seven right-hand corners (BARC Yorkshire Centre's regulations, 2020).
OpenStreetMap has the first 1,295 m. The rest, round Quarry Corner to the finish, is read off the Environment
Agency's 1 m heights, where the road shows as a ledge in the hillside.
"""

HEIGHTS = {"source": "The road's shape in the Environment Agency's 1 m heights",
           "licence": "Open Government Licence v3.0", "estimated": True}

FACTS = {
    "name": {"value": "Harewood Hillclimb", "source": "The hill's organisers", "licence": "none needed: a fact",
             "estimated": False},
    "width": {"value_m": 4.0, "source": "Our estimate: Motorsport UK asks for 3.5 m at least (Circuits and Venues, 2022)",
              "licence": "none needed: a fact", "estimated": True},
    # 5 m down OpenStreetMap's climb, which starts downhill, and 1,448 m on.
    "start_line": {"line": [[-1.4914577, 53.9057146], [-1.4914874, 53.905775]], "source": "Our estimate",
                   "licence": "none needed: our own", "estimated": True},
    "finish_line": {"line": [[-1.4865519, 53.9036832], [-1.4865913, 53.9037417]],
                    "source": "Our estimate, from the distance between them (BARC Yorkshire Centre's regulations, 2020)",
                    "licence": "none needed: a fact", "estimated": True},
}

# Quarry Corner, the finish and the way back to the paddock, which OpenStreetMap hasn't got.
JOINS = {
    **HEIGHTS,
    "ways": [
        {"way": 6186892813, "nodes": [
            (1887506524, -1.4877404, 53.904412), (6000186892813000, -1.4874168, 53.904398),
            (6000186892813001, -1.4871434, 53.9043811), (6000186892813002, -1.4869314, 53.9043515),
            (6000186892813003, -1.4867805, 53.9043136), (6000186892813004, -1.4866454, 53.9042625),
            (6000186892813005, -1.486511, 53.9041889), (6000186892813006, -1.4863926, 53.9040975),
            (6000186892813007, -1.4862976, 53.9039884), (6000186892813008, -1.4862552, 53.903898),
            (6000186892813009, -1.4862809, 53.9038174), (6000186892813010, -1.4864051, 53.9037516),
            (6000186892813011, -1.4866047, 53.9037046), (6000186892813012, -1.4868345, 53.9036626),
            (6000186892813013, -1.4871712, 53.9036129), (6000186892813014, -1.4875383, 53.9035636),
        ]},
    ],
}
