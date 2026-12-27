"""The Thunderdome at Calder Park, Victoria (OSM way 295452676): a banked oval of 1.8 km, opened in 1987 and out of use
since 2001. Racing Circuits (racingcircuits.info) has its history and its banking, and its owner's own page the same 24
degrees. Where a stretch of banking starts and ends is read from Geoscience Australia's 5 m heights, which show it.

NASCAR's cars raced round it anticlockwise, the usual way; the Australian AUSCAR class, with the driver on the right, went
clockwise."""

SAID = {"source": "Racing Circuits, \"Calder Park\"; ends of each stretch from Geoscience Australia's 5 m heights",
        "licence": "none needed: a fact", "estimated": True}
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}

WALL = [
    [144.7601212, -37.6730566], [144.7601424, -37.6728297], [144.760155, -37.6726108], [144.7601569, -37.6723811],
    [144.760142, -37.6721589], [144.7601032, -37.6719279], [144.7600411, -37.6717013], [144.7599661, -37.6714892],
    [144.7598796, -37.6712726], [144.7597934, -37.6710668], [144.7597012, -37.6708526], [144.7596023, -37.6706383],
    [144.7594936, -37.6704337], [144.7593558, -37.6702259], [144.7591905, -37.6700382], [144.7589765, -37.6698656],
    [144.7587205, -37.6697301], [144.7584464, -37.6696439], [144.758146, -37.6696009], [144.7578534, -37.669603],
    [144.7575541, -37.6696506], [144.7572719, -37.669744], [144.7570279, -37.6698738], [144.7568116, -37.6700464],
    [144.7566511, -37.6702445], [144.7565459, -37.6704748], [144.7564974, -37.6707092], [144.7564762, -37.6709288],
    [144.7564609, -37.6711543], [144.7564456, -37.6713694], [144.7564269, -37.6715932], [144.7564062, -37.6718176],
    [144.7563864, -37.6720336], [144.7563674, -37.6722588], [144.7563504, -37.6724749], [144.756333, -37.6726996],
    [144.7563156, -37.672915], [144.7562961, -37.6731393], [144.756276, -37.6733639], [144.7562571, -37.67358],
    [144.7562388, -37.6738052], [144.7562225, -37.6740213], [144.7562049, -37.6742454], [144.7561846, -37.674469],
    [144.7561631, -37.6746847], [144.7561453, -37.6749128], [144.7561453, -37.6751372], [144.7561828, -37.6753747],
    [144.7562731, -37.6756059], [144.7564096, -37.6758113], [144.7565999, -37.6760014], [144.7568288, -37.6761514],
    [144.7571028, -37.6762619], [144.7573964, -37.6763266], [144.7576873, -37.676347], [144.7579915, -37.6763232],
    [144.758274, -37.6762527], [144.7585408, -37.6761285], [144.7587653, -37.6759645], [144.7589427, -37.6757857],
    [144.759099, -37.675589], [144.7592327, -37.6753968], [144.7593649, -37.6751968], [144.7594966, -37.674998],
    [144.7596241, -37.6748065], [144.7597535, -37.674602], [144.7598639, -37.6743953], [144.7599476, -37.674168],
    [144.7599989, -37.6739393], [144.7600338, -37.6737224], [144.7600655, -37.6734979], [144.7600943, -37.6732822],
    [144.7601212, -37.6730566],
]

FACTS = {
    "name": {"value": "Calder Park Thunderdome", "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    # Its outer wall is mapped 9 to 12 m from the road's middle, all the way round.
    "width": {"value_m": 18.0, **OWN},
    # The middle of the front straight, which is the side with the pit lane inside it.
    "start_line": {"line": [[144.7599096, -37.6729972], [144.760113, -37.6730104]], **OWN},
    # In the order the lap has them: the front straight, with a bend at each end of it, bends one and two, the back
    # straight, bends three and four.
    "banking": {**SAID, "stretches": [
        {"line": [[144.7594215, -37.6749153], [144.759724, -37.6711899]], "deg": 4.0},
        {"line": [[144.7590573, -37.670055], [144.7566452, -37.6705405]], "deg": 24.0},
        {"line": [[144.7564988, -37.6720669], [144.756336, -37.6740447]], "deg": 6.0},
        {"line": [[144.7563053, -37.675391], [144.7585846, -37.6759802]], "deg": 24.0}]},
    # The lap that goes on round the road circuit takes the oval clockwise.
    "layouts": [{"ways": [45249213, 295452674, 405585803], "built": False, **OWN}],
    # OpenStreetMap maps the wall round the outside for just over half the lap (way 485604989). This one follows the
    # road all the way, a metre from its edge, with a fence above it, as oval walls have.
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", "instead_of": [485604989], **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
