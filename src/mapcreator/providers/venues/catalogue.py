"""The race tracks and hillclimbs the map page offers by name, so nobody has to know where one is or put points round it.

Each has the points a job for it goes through, chosen by us on OpenStreetMap's own line, and in `laps` the lap those
points give, routed ahead of time by `scripts/make_race_track_laps.py`. So the page can show and build one without a raceway
index (docs/deploy.md), which the car router's previews need for any other circuit.

A hillclimb (`climb`) runs from its foot to its top, so its points don't come round to the first again. One with a road
of its own is built as a race track; one on a public road is built as that road, closed.

To add a track: an entry here, then run the script. Build it and look at it first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

from mapcreator.job import Waypoint
from mapcreator.providers.venues.laps import LAPS

SIMPLER_DEG = 0.00001  # about a metre: the lap as the page draws it before the track is chosen

NOT_DRIVEN = "We haven't driven this one in the game yet."
STREETS = "It's on public streets, so where its walls stand and how wide it is are estimates."
HUMP = "The height data puts a hump on one straight, and we don't think the real track has one."
NO_PITS = "It has no pit lane: the map data doesn't show one."


@dataclass(frozen=True)
class Track:
    key: str  # names it in the page's address (#track=baskerville): never changed once published
    name: str
    place: str
    state: str
    points: tuple[tuple[float, float], ...]  # longitude and latitude, in the order it's raced, without the first again
    also: tuple[str, ...] = ()  # other names people look for it by
    note: str = ""  # what to know before building it
    climb: bool = False  # a hillclimb, bottom to top, rather than a lap

    @property
    def waypoints(self) -> list[Waypoint]:
        """The job's: a lap's end at its first again."""
        return [Waypoint(lon=lon, lat=lat) for lon, lat in (self.points if self.climb else (*self.points, self.points[0]))]

    @property
    def preview(self) -> dict:
        """What the route preview answers for its points (`service.routing.RoutePreview`)."""
        return LAPS[self.key]

    def listed(self) -> dict:
        """The track as `GET /api/race-tracks` gives it."""
        lap = self.preview
        line = shapely.LineString(np.asarray(lap["coordinates"])).simplify(SIMPLER_DEG)
        return {"key": self.key, "name": self.name, "place": self.place, "state": self.state, "also": list(self.also),
                "note": self.note, "climb": self.climb, "length_m": lap["length_m"],
                "layouts": lap.get("race_track", {}).get("layouts", []),
                "waypoints": [w.model_dump() for w in self.waypoints], "lap": [list(p) for p in line.coords]}


TRACKS: tuple[Track, ...] = (
    Track("baskerville", "Baskerville Raceway", "near Hobart", "Tasmania", (
        (147.2956068, -42.7455124), (147.2971522, -42.7460962), (147.2973051, -42.7470899), (147.2975799, -42.7438498),
    )),
    Track("symmons-plains", "Symmons Plains Raceway", "near Launceston", "Tasmania", (
        (147.2500984, -41.6580373), (147.2510125, -41.6595341), (147.2569299, -41.66328), (147.2518133, -41.6557668),
    )),
    Track("mount-panorama", "Mount Panorama", "Bathurst", "New South Wales", (
        (149.5588033, -33.439344), (149.5552908, -33.4410508), (149.554339, -33.4456266), (149.5521158, -33.4488313),
        (149.5495063, -33.4493528), (149.5467707, -33.4530872), (149.5505126, -33.4556976), (149.5553476, -33.4573247),
        (149.5582128, -33.4558193), (149.5590597, -33.4512293), (149.559986, -33.4466591), (149.5606454, -33.4424024),
    ), also=("Bathurst 1000",)),
    Track("sydney-motorsport-park", "Sydney Motorsport Park", "Eastern Creek, Sydney", "New South Wales", (
        (150.8727132, -33.8050396), (150.8758852, -33.8057342), (150.8760589, -33.8046365), (150.8726088, -33.8040597),
        (150.8691607, -33.803474), (150.8661092, -33.8042996), (150.8651511, -33.8071019), (150.8669173, -33.805593),
        (150.8701783, -33.8061648), (150.8710219, -33.8083635), (150.8737259, -33.8080312), (150.8724968, -33.8058008),
    ), also=("Eastern Creek Raceway",)),
    Track("wakefield-park", "Wakefield Park (before 2024)", "near Goulburn", "New South Wales", (
        (149.6855944, -34.8395841), (149.6866371, -34.838218), (149.6881433, -34.8388114), (149.6889883, -34.8403007),
        (149.6900796, -34.8414193), (149.6883912, -34.8414155), (149.6876854, -34.8399037), (149.6866475, -34.8403918),
        (149.6867202, -34.8418894), (149.6852463, -34.8430092), (149.6843738, -34.8427266), (149.685003, -34.8411605),
    ), also=("One Raceway",), note="It's the lap as it was before the track was rebuilt as One Raceway."),
    Track("phillip-island", "Phillip Island Grand Prix Circuit", "Phillip Island", "Victoria", (
        (145.2320733, -38.4973639), (145.2310267, -38.5001073), (145.2323895, -38.5032701), (145.2337642, -38.5064295),
        (145.2317717, -38.508985), (145.2331061, -38.5102537), (145.2356811, -38.507634), (145.2356877, -38.5045606),
        (145.2381401, -38.5059201), (145.2372242, -38.5027194), (145.2379027, -38.4995281), (145.2347782, -38.4986165),
    ), also=("Cowes",)),
    Track("sandown", "Sandown Raceway", "Springvale, Melbourne", "Victoria", (
        (145.1642887, -37.9486495), (145.1644113, -37.9510112), (145.1645222, -37.9533732), (145.1648501, -37.9556668),
        (145.167503, -37.9564184), (145.1686967, -37.9552214), (145.1689804, -37.9528885), (145.1695879, -37.9505739),
        (145.170222, -37.9482637), (145.1697642, -37.9460738), (145.1679677, -37.9457258), (145.1655326, -37.9470473),
    )),
    Track("winton", "Winton Motor Raceway", "near Benalla", "Victoria", (
        (146.0872529, -36.5190978), (146.0852287, -36.5178909), (146.083517, -36.516128), (146.0851087, -36.5152436),
        (146.0868179, -36.5169876), (146.0887027, -36.5158039), (146.0894387, -36.5165428), (146.0904295, -36.517209),
        (146.0879313, -36.5182222), (146.0893092, -36.5198294), (146.0909132, -36.5214679), (146.0889524, -36.5208843),
    )),
    Track("queensland-raceway", "Queensland Raceway", "Willowbank, near Ipswich", "Queensland", (
        (152.6531033, -27.694072), (152.6513205, -27.694122), (152.6509724, -27.6926335), (152.6512618, -27.6910249),
        (152.65157, -27.6894191), (152.6518782, -27.6878132), (152.6528028, -27.6872193), (152.6536667, -27.6882226),
        (152.6546684, -27.6883799), (152.654639, -27.6900086), (152.6546095, -27.6916372), (152.6545513, -27.693264),
    ), also=("Ipswich",)),
    Track("morgan-park", "Morgan Park Raceway", "near Warwick", "Queensland", (
        (152.0353789, -28.2644673), (152.0335138, -28.2632865), (152.0312521, -28.2642739), (152.031116, -28.2629127),
        (152.0310949, -28.2609614), (152.0331323, -28.261248), (152.034632, -28.2594633), (152.0352227, -28.2573113),
        (152.0374869, -28.2565021), (152.0377063, -28.2584761), (152.0367388, -28.2603967), (152.0363362, -28.2625989),
    ), note=NO_PITS),
    Track("the-bend-west", "The Bend Motorsport Park: West", "Tailem Bend", "South Australia", (
        (139.5124713, -35.3079791), (139.5136512, -35.3098339), (139.5139083, -35.3120763), (139.5117895, -35.3121205),
        (139.5109658, -35.3103361), (139.5111486, -35.3080888), (139.5113374, -35.3058417), (139.5115348, -35.3035953),
        (139.5129101, -35.3022487), (139.5144942, -35.3021762), (139.5139107, -35.3043374), (139.5144922, -35.3064114),
    ), also=("Shell V-Power Motorsport Park",)),
    Track("the-bend-gt", "The Bend Motorsport Park: GT", "Tailem Bend", "South Australia", (
        (139.5159206, -35.306122), (139.5187012, -35.3029151), (139.5210884, -35.3029657), (139.5219743, -35.3080995),
        (139.5201497, -35.3131533), (139.5163875, -35.3101696), (139.5183629, -35.3088855), (139.5131278, -35.3074958),
        (139.51375, -35.3125875), (139.5111215, -35.308449), (139.5116045, -35.3026474), (139.5139061, -35.3043442),
    ), also=("Shell V-Power Motorsport Park",)),
    Track("mallala", "Mallala Motorsport Park", "near Adelaide", "South Australia", (
        (138.5068058, -34.415261), (138.5044849, -34.4152587), (138.5026629, -34.4143092), (138.5028188, -34.4158217),
        (138.503985, -34.4174769), (138.5026188, -34.4171892), (138.50152, -34.4155048), (138.5016396, -34.4136558),
        (138.5028224, -34.4120084), (138.5037962, -34.4133793), (138.5060141, -34.4137855), (138.5081535, -34.4140055),
    ), note=NO_PITS),
    Track("wanneroo", "Wanneroo Raceway", "Neerabup, near Perth", "Western Australia", (
        (115.789094, -31.6664573), (115.7869277, -31.6664612), (115.7863604, -31.6649518), (115.7863946, -31.6631083),
        (115.7873555, -31.6619954), (115.7881289, -31.6636805), (115.7884027, -31.6654089), (115.7902216, -31.664767),
        (115.7923771, -31.6648648), (115.7944629, -31.6652304), (115.7934238, -31.6664191), (115.7912603, -31.6664554),
    ), also=("Barbagallo Raceway", "CARCO.com.au Raceway",)),
    Track("hidden-valley", "Hidden Valley Raceway", "Darwin", "Northern Territory", (
        (130.9066388, -12.4454501), (130.9063247, -12.4474427), (130.9042283, -12.4477528), (130.9030848, -12.4490472),
        (130.9041413, -12.4499559), (130.9061405, -12.4490583), (130.9081412, -12.4481637), (130.9101451, -12.4472762),
        (130.9121383, -12.446366), (130.9111489, -12.4460854), (130.9092667, -12.44705), (130.9072428, -12.4474036),
    )),
    Track("calder-park", "Calder Park Raceway", "Keilor, Melbourne", "Victoria", (
        (144.7534774, -37.672887), (144.7522454, -37.6713325), (144.7510232, -37.6697746), (144.751356, -37.668188),
        (144.7521666, -37.6673938), (144.7529686, -37.6691156), (144.7537706, -37.6708374), (144.7545726, -37.6725592),
        (144.755371, -37.6742821), (144.7561308, -37.6760158), (144.7550769, -37.6760581), (144.7544832, -37.6744946),
    ), also=("Thunderdome",),
          note="The Thunderdome's banked oval isn't built."),
    Track("broadford", "Broadford Road Circuit", "Broadford", "Victoria", (
        (145.0823354, -37.2136866), (145.0832715, -37.2151258), (145.0843441, -37.2165046), (145.0851086, -37.2180077),
        (145.0837694, -37.2190033), (145.082044, -37.2185009), (145.0812898, -37.217015), (145.082495, -37.2175245),
        (145.0837003, -37.2179003), (145.0828106, -37.2164758), (145.0817178, -37.2151071), (145.0807945, -37.2136958),
    ), also=("State Motorcycle Sports Complex",),
          note="It's a motorcycle circuit."),
    Track("albert-park", "Albert Park Circuit", "Melbourne", "Victoria", (
        (144.9676309, -37.8489709), (144.9660223, -37.8475125), (144.9654323, -37.8457846), (144.9637176, -37.8443312),
        (144.9623622, -37.8426591), (144.9637533, -37.8416429), (144.9638781, -37.8397115), (144.9660014, -37.8386761),
        (144.9681579, -37.8381286), (144.9704664, -37.8387883), (144.9716068, -37.8404779), (144.9714715, -37.8424223),
        (144.9706433, -37.8442961), (144.9710544, -37.8462281), (144.9727211, -37.8476971), (144.974977, -37.8481428),
        (144.9768838, -37.8494416), (144.9779607, -37.8512074), (144.9786022, -37.8531293), (144.976511, -37.853793),
        (144.9747596, -37.8527746), (144.973137, -37.8528126), (144.9711728, -37.8518001), (144.9693997, -37.8503872),
    ), also=("Australian Grand Prix", "Formula 1",),
          note=STREETS),
    Track("lakeside", "Lakeside Park", "north of Brisbane", "Queensland", (
        (152.9648794, -27.2284821), (152.9632539, -27.2280975), (152.961609, -27.2283749), (152.9600554, -27.2283613),
        (152.9608773, -27.2275364), (152.9625206, -27.2274836), (152.9641293, -27.2271073), (152.965562, -27.2278245),
        (152.9670662, -27.2284466), (152.9684033, -27.227935), (152.969544, -27.2272125), (152.969425, -27.2285824),
        (152.9681208, -27.2292887), (152.966494, -27.2289059),
    ), also=("Lakeside International Raceway",)),
    Track("reid-park", "Reid Park Street Circuit", "Townsville", "Queensland", (
        (146.8083435, -19.270234), (146.8094708, -19.2701658), (146.8105896, -19.2701497), (146.8117606, -19.2704937),
        (146.8128145, -19.2702713), (146.813632, -19.2710465), (146.8136653, -19.272153), (146.8131079, -19.2731875),
        (146.8124605, -19.2741091), (146.8122598, -19.2730789), (146.8130077, -19.2721578), (146.8126172, -19.2717577),
        (146.8114101, -19.2719774), (146.810205, -19.2722071), (146.8090005, -19.2724397), (146.8077932, -19.2726576),
        (146.8065715, -19.2726306), (146.8053506, -19.2724938), (146.8049712, -19.2718273), (146.8056484, -19.2708664),
        (146.8060512, -19.26977), (146.8071907, -19.2698613),
    ), also=("Townsville 500",),
          note=STREETS),
    Track("adelaide-parklands", "Adelaide Parklands Circuit", "Adelaide", "South Australia", (
        (138.6203958, -34.9288923), (138.6213292, -34.9298281), (138.6222013, -34.9307838), (138.6221284, -34.9319564),
        (138.6211536, -34.9310901), (138.6202522, -34.9301093), (138.6193508, -34.9291284), (138.6183278, -34.9283423),
        (138.6170139, -34.9277871), (138.6155207, -34.9278625), (138.6140252, -34.9279279), (138.6137159, -34.9269071),
        (138.6126613, -34.9265179), (138.6119323, -34.9260283), (138.6123053, -34.92512), (138.6138018, -34.9250981),
        (138.6152998, -34.9250993), (138.6167977, -34.9251008), (138.6182954, -34.9251137), (138.619667, -34.9254997),
        (138.6207956, -34.9263073), (138.6219184, -34.9271202), (138.6218544, -34.9276734), (138.6204642, -34.927884),
    ), also=("Adelaide Street Circuit", "Adelaide 500",),
          note=STREETS),
    Track("adelaide-international", "Adelaide International Raceway", "Virginia, Adelaide", "South Australia", (
        (138.5677821, -34.6993845), (138.5659386, -34.6998112), (138.5640943, -34.7002358), (138.5622501, -34.7006605),
        (138.5604049, -34.7010788), (138.5591518, -34.7001059), (138.560394, -34.6994199), (138.562238, -34.6998253),
        (138.5641062, -34.6995166), (138.5659879, -34.6995014), (138.5667665, -34.6983737), (138.5683704, -34.6976588),
        (138.5701506, -34.6977183), (138.5696212, -34.6989451),
    ), also=("AIR",),
          note=HUMP),
    Track("mcnamara-park", "McNamara Park", "Mount Gambier", "South Australia", (
        (140.6504, -37.832813), (140.6481189, -37.8327976), (140.6484794, -37.8332827), (140.6498339, -37.8345913),
        (140.6477658, -37.8339481), (140.6459674, -37.833031), (140.6466738, -37.8314946), (140.6489415, -37.8314471),
        (140.6512125, -37.831258), (140.6534992, -37.8313001), (140.653934, -37.8328165), (140.6518699, -37.8323653),
    ), also=("Mac Park",),
          note=NO_PITS),
    Track("collie", "Collie Motorplex", "Collie", "Western Australia", (
        (116.245524, -33.429973), (116.2448326, -33.4288989), (116.2438408, -33.4295253), (116.2429412, -33.4304859),
        (116.2427703, -33.4315572), (116.2429823, -33.4326762), (116.2428681, -33.4338893), (116.2439504, -33.4345848),
        (116.2451292, -33.4346054), (116.2456425, -33.4334698), (116.2456154, -33.4322511), (116.245576, -33.4310324),
    ),
          note=NO_PITS),
)
