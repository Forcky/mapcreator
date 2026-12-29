"""Circuit de Monaco (OSM relation 148194): the Grand Prix's street circuit since 2015, up to the Casino, down round the
hairpin, through the tunnel and back along the harbour.

It's driven clockwise. The published lap is 3.337 km (Wikipedia); OpenStreetMap's comes to 3.32 km. The rails, fences
and stands go up for each event and come down again.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

FACTS = {
    "name": {"value": "Circuit de Monaco", "source": "OpenStreetMap", "licence": "none needed: a fact",
             "estimated": False},
    # OpenStreetMap's start and finish line, on Boulevard Albert 1er.
    "start_line": {"line": [[7.4212033, 43.7350225], [7.4213271, 43.7350313]],
                   "source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False},
    "width": {"value_m": 10, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # OpenStreetMap's "Voie des stands".
    "pit_lane": {"ways": [850261588], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # Steel rails with a debris fence stand along the whole lap for the race (formula1.com: "around 21 kilometres of safety
    # rails"). How far from the road isn't published.
    "street_walls": {"kind": "rail", "straight_m": 1.0, "corner_m": 1.5, "source": "Our estimate",
                     "licence": "none needed: our own", "estimated": True},
}

# Four pieces of the lap that OpenStreetMap has as service roads: Avenue de Monte-Carlo and Place du Casino, and
# the harbour front either side of the chicane. Sainte Dévote, along OpenStreetMap's own line of the race, clear of
# the roundabout that stands there the rest of the year. And the bend at Massenet, from Avenue d'Ostende into
# Avenue de Monte-Carlo, which it has as two roads that meet at a corner.
JOINS = {
    **OSM,
    "ways": [
        {"way": 161752645, "nodes": [
            (25240075, 7.4274184, 43.739188), (6485591468, 7.4275679, 43.7390917),
            (1737146935, 7.4276022, 43.7390682), (7568749016, 7.4276779, 43.7390344)]},
        {"way": 4229658, "nodes": [
            (21913117, 7.4271748, 43.7394883), (9416149019, 7.4271756, 43.7394592),
            (9416149021, 7.4271769, 43.7394456), (1204288436, 7.4271787, 43.7394313),
            (9416149023, 7.427185, 43.7394146), (9416149017, 7.4271921, 43.7393985),
            (25240073, 7.4272017, 43.7393795), (6485591471, 7.4272177, 43.739352),
            (1737146995, 7.4272412, 43.7393211), (9416149014, 7.4272599, 43.739302),
            (9416149012, 7.4272737, 43.73929), (21913159, 7.4273089, 43.7392609),
            (6485591470, 7.4273444, 43.7392366), (25240075, 7.4274184, 43.739188)]},
        {"way": 348019480, "nodes": [
            (2422123083, 7.4254466, 43.7371178), (6340961575, 7.4254431, 43.7371657),
            (6696346981, 7.4254477, 43.7371826), (6340961574, 7.4254563, 43.7372038),
            (6485591925, 7.4254806, 43.7372286)]},
        {"way": 485746484, "nodes": [
            (25193217, 7.4230269, 43.7368624), (6444966428, 7.4232502, 43.736892),
            (6485591934, 7.4232964, 43.7368973), (1738369856, 7.4233282, 43.736901),
            (6444966427, 7.4236136, 43.7369294), (1738369858, 7.4238442, 43.7369523),
            (1079751503, 7.42397, 43.7369648), (6444966426, 7.4240415, 43.7369718),
            (6444966425, 7.4243136, 43.7369986), (6485591933, 7.4244761, 43.7370146),
            (6444966424, 7.4245365, 43.7370205), (1737389192, 7.4246856, 43.7370352)]},
        {"way": 10814016151, "nodes": [
            (918118157, 7.4264265, 43.7378776), (1081401615101, 7.426508, 43.737892),
            (1081401615102, 7.4265885, 43.7379022), (1081401615103, 7.4266691, 43.7379069),
            (1081401615104, 7.4267497, 43.737908), (1081401615105, 7.4268242, 43.7379099),
            (21912962, 7.4269003, 43.7379155)]},
        {"way": 1081401616, "nodes": [
            (6444966511, 7.4214168, 43.7365583), (108140161601, 7.4214331, 43.7366029),
            (108140161602, 7.421443, 43.736649), (108140161603, 7.421456, 43.7367212),
            (108140161604, 7.4214837, 43.7368494), (108140161605, 7.4214929, 43.7368784),
            (108140161606, 7.4215047, 43.736902), (108140161607, 7.4215299, 43.7369338),
            (108140161608, 7.4215641, 43.7369568), (108140161609, 7.4215998, 43.736969),
            (108140161610, 7.421643, 43.7369768), (1690130866, 7.4221175, 43.7370216)]},
    ],
}
