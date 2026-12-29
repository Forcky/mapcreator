"""Facts about particular race tracks that OpenStreetMap doesn't hold: where the start line is painted, how wide the
road is, which side pole starts from.

One module per track, `w<id>.py`, named for the OSM way of its circuit (`highway=raceway`), with a `FACTS` dict. They are
modules rather than data files so an installed copy has them. Each fact is a dict, or a list of them, that says where it
came from:

    "start_line": {"line": [[lon, lat], [lon, lat]], "width_m": 0.3,
                   "source": "...", "licence": "CC BY 3.0 AU", "estimated": False}

Coordinates are longitude and latitude, under `line` (a line), `outline` (an area's ring), `lonlat` (either) or `at` (one
point). `load` gives each beside them in the region's metres, as `xy`. Only sources whose licence lets a track be
shipped are used, and nothing is measured from another person's game track. An `estimated` fact is our own judgement, or
a rule's, and says so.

A few circuits are public roads the rest of the year, which OpenStreetMap rightly maps as roads. `ROAD_CIRCUITS` lists
them: a circuit driven round one is built as a race track (`pipeline.race_track.as_raceways`). `OTHER_LAPS` has the laps
that share a track's roads but not its start line.
"""

from __future__ import annotations

import importlib
import importlib.util

import numpy as np

from mapcreator.core import keep_right
from mapcreator.providers.base import Attribution

COORDINATES = ("lonlat", "line", "outline", "at")

# The ways of each circuit on public roads, by the one its module is named for.
ROAD_CIRCUITS = {
    # Mount Panorama, Bathurst, NSW: the seventeen ways of the 6.2 km lap (OSM relation 6942508).
    30111085: frozenset({306192512, 1115461019, 414156370, 30111085, 30111102, 306192500, 306192503, 414156376,
                         306192504, 414156366, 306192501, 306192502, 30111107, 306192513, 306192514, 306192511,
                         414156373}),
    # Albert Park, Melbourne, Victoria: the 5.28 km lap (OSM relation 280443).
    15856988: frozenset({987030977, 784076843, 784076839, 987030969, 1070446542, 784087846, 987030978, 987030966,
                         784083210, 987030982, 1050371045, 1013633268, 1013633269, 1050342733, 1021617920, 1021617874,
                         15856988, 979723480, 987030968, 784071296, 979723479, 979723477, 1253159342, 979723478,
                         1126808201, 987030972, 987030985, 987030974, 987030973, 784076847}),
    # Adelaide Parklands, South Australia: the 3.22 km lap (OSM relation 3121459), a third of it on raceways.
    405395973: frozenset({965172247, 965172244, 821075070, 1545678434, 232447345, 293388353, 567979078, 182071420,
                          173773531, 786258692, 767664444, 821075074, 119406549, 232447330, 786258694, 821075072,
                          7817706, 196416596, 80332886, 965172249, 405395973}),
    # Reid Park, Townsville, Queensland: the 2.86 km lap. OpenStreetMap has no relation for it.
    170745937: frozenset({1091992617, 170745936, 1091992616, 170745935, 170745937, 1132132006, 308753777, 186238469,
                          308753778, 135744264, 204370861}),
    # Surfers Paradise, Gold Coast, Queensland: the 2.96 km lap (OSM relation 9325885).
    22915200: frozenset({22915022, 22915039, 22915040, 22915126, 22915200, 22915201, 24314788, 24314826, 27768096,
                         252989001, 258848231, 520180668, 670483883, 670483885, 670483887, 670483895, 737489998,
                         737489999, 1452178841, 1452178842, 1452178843, 1452193831, 1452193841, 1452193842}),
    # Canberra: the 3.9 km lap of 2000 to 2002, from the streets it ran on. OpenStreetMap has no relation for it.
    23035339: frozenset({4364698, 4941888, 5640616, 5640620, 22272341, 22272343, 23035339, 23043833, 23043835, 51798997,
                         73739108, 213444937, 215982278, 307292449, 307292450, 307690652, 402932300, 439002528,
                         546709141, 546709204, 572902340, 666675189, 668442650, 668442652, 668488697, 668488698,
                         668488699, 668488700, 668488701, 668488704, 723526777, 738342502, 738345369, 754137824,
                         770017484, 770017485, 784277207, 784277208, 784279862, 1017660295, 1017660296, 1123061429,
                         1123203469, 1216129067, 1216129069, 1287326428, 1287326429, 1546658624, 1548848610}),
    # Gnoo Blas, Orange, NSW: the 6.0 km lap of the 1950s, from the roads it ran on.
    1526686533: frozenset({13129570, 76845339, 87966671, 87966672, 230000856, 230000857, 230000859, 230000872,
                           720210611, 720210613, 724556267, 783216230, 783216232, 783216248, 783216251, 783216256,
                           783216260, 785302049, 785302050, 1180444611, 1371662297, 1371662313, 1371662314,
                           1526686533}),
    # Lobethal, South Australia: the 14 km lap of the 1930s and 1940s, from the roads it ran on.
    173273044: frozenset({173273040, 173273042, 173273043, 173273044, 173273045, 173273046, 178628048, 179283194,
                          179295031, 179295039, 179295047, 179414588, 179414591, 179415468, 198024984, 198025191,
                          204208624, 475093207, 494333285, 503890085, 519093145, 519093147, 519093148, 722977304,
                          734321528, 739919269, 739919270, 765548923, 773886276, 790024608, 822262132, 822262136,
                          822383029, 1106305518, 1181539242, 1181539243, 1453455590, 1529544445, 1529544446,
                          1529544447}),
    # Longford, Tasmania: the 7 km lap of the 1950s and 1960s, in today's roads and the venue's own pieces between them.
    679757508: frozenset({
        679757508, 712165997, 305851947, 6797575081, 6797575082, 271439233, 1304935961, 554131949, 784079892, 6797575083,
        682631099, 296447379, 6797575084, 6797575085, 305852054, 37860795}),
    # Port Wakefield, South Australia: the 2 km lap of the 1950s, all of it the venue's own piece.
    868515069: frozenset({868515069}),
    # Adelaide's two circuits from 2027, for motorcycles and for Supercars: each lap all the venue's own piece.
    4053959731: frozenset({4053959731}),
    4053959732: frozenset({4053959732}),
    # Nuriootpa, South Australia: the 4.6 km lap of 1949 and 1950, from the roads it ran on.
    98872170: frozenset({23336116, 25847575, 98872130, 98872170, 98872260, 98872267, 101940254, 101940258, 101940270,
                         101940291, 118892243, 218268839, 218268840, 218550734, 218550735, 219403271, 219403272,
                         219403273, 219403274, 279024554, 377881075, 584287153, 739888455, 740432144, 797503463,
                         797503464, 1529548979}),
    # Southport, Gold Coast, Queensland: the 9 km lap of 1954 and 1955, from the roads it ran on.
    742989622: frozenset({19594759, 19595049, 19595348, 19597254, 41444486, 51433046, 51434071, 51434124, 56237955,
                          122527277, 122527278, 179781497, 180075078, 180075087, 180075092, 319408528, 354707372,
                          354707377, 354707381, 354707780, 354707783, 354735452, 571409736, 571409744, 576101803,
                          576102496, 739611754, 740401781, 740814966, 740846342, 742657247, 742989622, 743081643,
                          743378654, 769474321, 769997935, 769997937, 770015039, 775192252, 784738754, 784744093,
                          786278170, 786278171, 786596079, 788671777, 794386311, 794386312, 1168873200, 1168873213,
                          1168873214, 1168873218, 1168873223, 1168873224, 1168873228, 1168873232, 1168873234,
                          1212186385, 1212186386, 1212186397, 1212186398, 1212186401, 1429645357, 1429645358,
                          1493867416, 1493867433, 1493867455, 1493867457, 1494157407, 1494198487, 1494247380,
                          1495966882, 1495966908, 1495966912, 1495966925, 1495967050}),
    # Victor Harbor, South Australia: the 12.8 km lap of December 1936, from the roads it ran on.
    192355328: frozenset({23075193, 23075199, 23075249, 33914362, 33914367, 33914368, 53706687, 53706689, 74654896,
                          173449379, 173449380, 192355328, 388250466, 489185635, 542602112, 542602116, 542602117,
                          601834298, 637187576, 637195515, 1551446249, 1551446250}),
    # Applecross, Perth, Western Australia: the 4 km lap of 1940, from the streets it ran on.
    241460156: frozenset({25521758, 25521951, 25521989, 25522158, 31094197, 179131934, 179131995, 179132004, 241460156,
                          261710014, 261710015, 261710017, 499577482, 499577490, 499577498, 539589119, 657499087,
                          668219188, 668219195, 668219197, 668219198, 668824438, 668824443, 668824447, 668824454,
                          668825245, 668825248}),
    # Middle Ridge, Toowoomba, Queensland: the 4.4 km lap of 1958 to 1961, from the streets it ran on.
    155375974: frozenset({143202195, 143202507, 143202509, 154996562, 155375974, 173131993, 173132008, 173132009,
                          173132013, 173135284, 173135294, 652004370, 652004374, 1185177050, 1291597672}),
    # Woodside, South Australia: the 4.7 km lap of 1947 to 1951, from the roads it ran on.
    10045930: frozenset({10045894, 10045930, 173273041, 173273047, 181690925, 181915807, 181915808, 198031631,
                         393290873, 475101540, 703968779, 740805910, 740807110, 741002057, 790385227, 1181348529,
                         1181348530, 1181348531}),
    # Norisring, Nuremberg, Germany: the 2.3 km lap round the Zeppelin grandstand (OSM relation 1889538).
    1424840996: frozenset({23104480, 1560539877, 105838900, 1560542302, 23104476, 23104475, 37437741, 1424840996, 59273473, 129581802,
                          139931045, 1424841000, 139933007, 139933006, 23104478, 23104479}),
    # Schleizer Dreieck, Germany: the 3.8 km lap raced since 2004 (OSM relation 2346173), a third of it on raceways.
    175715666: frozenset({141937175, 175715684, 435706027, 34403240, 1348026968, 1348026967, 470218224, 175715666, 34403277, 445315727,
                         633919325, 141937193}),
    # The 24 Hours' lap at Le Mans, France: 13.6 km, from Tertre Rouge to the Porsche Curves on public roads (OSM relation
    # 2126739).
    1505387934: frozenset({257319131, 226901650, 226901647, 1011729893, 34405909, 158840033, 1011729891, 231829814, 231829816,
                          1011729892, 1505387929, 1505387930, 121230938, 1505387935, 1505387934, 1494893860,
                          256130500, 1505387926, 158840027, 1505387925, 256130501, 159588880, 34405893,
                          25245509, 34405892, 1358131505, 159588882, 255699444, 158840041, 624045671,
                          624045670, 226901631, 226901643, 34405868, 1101935457, 773623627, 773623626,
                          1101935455, 773623628, 773623629, 258242164, 226901639, 226901626, 226901635}),
    # Pau, France: the 2.8 km street circuit (OSM relation 9954713).
    26179227: frozenset({26448279, 891866216, 1117219656, 366535062, 1238841185, 1189382137, 692596734, 1238841183, 1124561521,
                          1136961829, 26179117, 667875106, 26179225, 301149043, 813230148, 26218646,
                          28012895, 813230149, 151504728, 780311404, 26179227}),
    # Vila Real, Portugal: the 4.8 km street circuit (OSM relation 18281191).
    36782547: frozenset({89818823, 817319387, 1333332517, 87975935, 817319383, 817319384, 95196838, 36782546, 75945259,
                        75945244, 36782547, 383699482, 37600655, 37600686, 109924802, 109891643, 1417558584,
                        1333332513, 806259197, 817638970, 88874635, 1054161621, 88510629, 813421063, 813421060,
                        818617498}),
    # Rouen-Les-Essarts, France: the first lap, of 1950 to 1954, 5.1 km on today's roads.
    1274792915: frozenset({1274792915, 1159328744, 34543345, 1236840707, 218368598, 218368599, 1571165557}),
    # Trois-Rivières, Quebec: the 2.43 km lap round the fairground, its corners on raceways of their own.
    126116698: frozenset({126116698, 1232569920, 43089954, 1232088340, 1232088339, 1232088345, 43089537, 1232200889,
                          1232200885, 1232200882, 1232088332, 422971177, 1232088335}),
    # Las Vegas, Nevada: the 6.21 km lap down the Strip (OSM relation 16696508), a seventh of it on raceways of its own.
    1238536330: frozenset({1238536330, 1456078477, 1456078476, 1223479151, 1456078475, 1224841829, 999044776,
                           999044779, 1016805774, 601671174, 601671136, 1032613489, 1032789814, 847458816, 847458817,
                           601666023, 1030280930, 600520431, 14323635, 1456078474, 1456078473, 1364789152, 601645722,
                           1454797801, 601644239, 1456078472, 1101647963, 1101647964, 1101647965, 1101647962,
                           1101647966, 1101647967, 1009061534, 1417454723, 1009061533, 601644233, 1071482657,
                           1071482658, 1071482659, 1071482660, 1547082474, 1071482661, 1071482662, 600023001,
                           1071482663, 1043551491, 1059801988, 674621867, 423689767, 1486896083, 423686460, 1362569857,
                           1032776580, 421265955, 1043464439, 742140361, 1119837129, 1016480470, 1016480469,
                           1030067968, 423686234, 1036842429, 1033820973, 1436769040, 1030066598, 1030066599,
                           1381561592, 1030290852, 1456078471, 1030290854, 1030290855, 281237566, 1030290856,
                           1594274449, 600519166, 435490976, 1595479140, 1595479139, 1436762463, 435490978, 601666019,
                           1456078478, 1456078470}),
    # Long Beach, California: the 3.26 km lap round the fountain and the hairpin (OSM relation 18052024).
    561149115: frozenset({561149115, 144928364, 397980014, 27248456, 1315971771, 1054964326, 27248467, 1054964329,
                          551063704, 397977607, 125415817, 397977606, 397980025, 397980024, 397980017, 967780507,
                          607819369, 375502671, 398028511, 398028513, 398028512, 398028505, 398028509, 398031760,
                          398031751, 398031769, 398031755, 13352560, 398031742, 351202547, 398031747, 561149109,
                          561149111, 561149112, 561149114, 398031764, 398031781, 398031774, 1315971767, 1315971769,
                          983179937, 659566229, 1315971772, 382627475, 382627473, 607819368, 397980026, 397980021}),
    # Detroit, Michigan: the 2.69 km lap round the Renaissance Center since 2023 (OSM relation 17665938).
    107561927: frozenset({107561927, 44667419, 270520094, 8734150, 507295710, 68304728, 782534927, 782534926,
                          1324281406, 1446468572, 1446468573, 107606558, 107606556, 8740420, 475334648, 8734148,
                          120432126, 8752315, 59511849, 119410892, 118727178, 8732681, 118727224, 552920202,
                          188307569, 742989462, 68309429, 672409594, 637351951, 90546623, 219846872, 119410886,
                          46380295}),
    # St Petersburg, Florida: the 2.90 km lap by the runway (OSM relation 8668325), which comes with the venue.
    480523720: frozenset({480523720, 512696306}),
    # Solitude, Leonberg and Stuttgart, Germany: the 11.4 km lap of 1935 to 1965.
    360031039: frozenset({360031039, 360032474, 360032473, 360032471, 360032472, 34707118, 5020475, 360201804,
                          360201805, 643345427, 110568351, 110568345, 1490673047, 25885555, 25885550, 1262054381,
                          1505947161, 1505947159, 25885546, 328134874, 3600310391, 24767887, 392274550, 1560155276,
                          1560155277, 24767880, 24767871, 255234984, 761519841, 25762159, 651653454, 255234985,
                          651653456, 651653457, 1531033794, 5020476, 1531033793, 651683310, 651653458, 1461639332,
                          1461639333, 3600310392, 824816434, 824816436, 824816435, 965602413, 1323388275, 404738495,
                          1323388274, 965602414, 824812410, 221629820, 643337497, 643337502}),
    # Pirita-Kose-Kloostrimetsa, Tallinn, Estonia: the lap raced until 2006, 5.9 km on today's roads.
    129226643: frozenset({129226643, 978408496, 1348670292, 1348670291, 390142338, 1383501822, 48877491, 1162749244,
                          48877492, 1383501823, 1383501824, 1383501825, 1383501826, 48877490, 1383501828, 1383501827,
                          25902049, 1383501829, 631911259, 49824661, 1383501832, 1471622907, 1383501830, 958261362,
                          979867659, 1437087574, 1345261815, 639727811, 134209093, 1345261812, 134209087, 48877488,
                          973298029, 1292266431, 271795968, 958374374, 271795969, 1383501833, 8017045, 1383501819}),
    # Chimay, Belgium: today's 4.5 km lap, with its four chicanes.
    504181443: frozenset({504181443, 1107791518, 88830517, 88830522, 88830518, 285739988, 677354101, 857190770,
                          857190771, 857190775, 857190777, 95136499, 863283627}),
    # Reims, France: the 1952 lap, 7.0 km on today's roads.
    74531759: frozenset({74531759, 1495758923, 1495758924, 745317591, 1495758930, 1495758931, 74533797, 1495759192,
                         1021004423, 1495759191, 1021004422, 745317592, 106942605, 1495333251, 1495333181, 1088535601,
                         745317593}),
    # Circuit de Monaco: the Grand Prix's lap since 2015.
    1081401615: frozenset({1081401615, 39839529, 214636589, 1081401614, 503475642, 485746484, 1081401613, 348019480,
                           1451501763, 4229536, 161775592, 1082515450, 161752645, 4229658, 4230009, 4230006,
                           434567309, 166399501, 568187257, 4230007, 1148675745, 1470365906, 1470365907, 1148199871,
                           41929969, 4230891, 1230247123, 160004393, 1081401617, 168681959, 60767229, 4226740,
                           1019174508, 166399479, 1453878835, 1081401616, 157719644, 254596486, 10814016151}),
    # Oliver's Mount, Scarborough, England: the 3.9 km lap with its farm bends.
    891528712: frozenset({18385485, 1018259043, 1018259044, 27712067, 891528715, 891528717, 891528718, 891528719,
                          891528720, 891528721, 891528722, 129021736, 666273634, 891528712,
                          891528713, 891528714}),
    # Watkins Glen, New York, USA: the first circuit, 1948 to 1952, 10.4 km through the village and round the gorge.
    20166461: frozenset({236760429, 475013838, 236760428, 98955663, 98955660, 20166211, 20166775, 826589583,
                         1213066768, 1213066769, 20166192, 20166461, 826589580, 826589579,
                         441051540, 441051542, 20166462, 20166090, 20166369, 20166078,
                         20167002, 739098935, 739098936, 439802036}),
}

# A place's other laps: each shares road with the track that's named for its longest way, but goes round without that
# track's start line, so it can't be one of its layouts (`core.race.layouts`) and is a race track of its own. By the way
# its module is named for: all the ways it's driven on, and the ones that tell it from the place's other laps, all of
# which it drives. Which way round it goes is its start line's to say: some of these ways are driven the other way by
# another lap.
OTHER_LAPS: dict[int, tuple[frozenset[int], frozenset[int]]] = {
    # The Bend's East Circuit, South Australia: the GT Circuit's eastern half, back along the International's link.
    1091735177: (frozenset({542888895, 542888894, 1091735177, 1091735178}), frozenset({1091735177, 1091735178})),
    # The Bend's North Circuit: the top of the West Plus Circuit.
    1091735175: (frozenset({542888897, 1092252218, 1091735176, 1091735175}), frozenset({1091735175, 1091735176})),
    # The Bend's South West Circuit: the bottom of the West Circuit.
    1327036502: (frozenset({542888897, 1327036502}), frozenset({1327036502})),
    # The Bend's stadium, where its drift events run: the way round the outside of the kart track's roads.
    1177244958: (frozenset({1177244954, 1177244955, 1177244958}), frozenset({1177244955, 1177244958})),
    # Paul Ricard's lap with the chicane on the Mistral straight, France: 1C-V2, as Formula One drove it.
    229454180: (frozenset({686700844, 686705495, 686705498, 686705499, 1209342415, 790806550, 790806552, 686705508, 686705513,
                           686705515, 686705517, 1209342418, 686705519, 23463089, 1282557464, 1282552677,
                           686700676, 686700678, 686700682, 686700685, 686700689, 1568166487, 229454180}),
                frozenset({1568166487, 229454180})),
    # Lausitzring's two-mile oval, Germany: the Superspeedway, on the straights the Grand Prix lap shares.
    115077607: (frozenset({766115999, 115077605, 766116408, 115077607, 907565349}), frozenset({766116408, 115077607})),
    # The Nürburgring's lap for the 24 hours, Germany: the Grand Prix circuit without its first loop, and the Nordschleife.
    26543901: (frozenset({1149161210, 1149161208, 1443047846, 1443047847, 1079809244, 820679447, 820679448, 820679446, 1113009623,
                          820679445, 820330155, 820330154, 1113009624, 820330153, 820330152, 1079809245, 1443047845, 1443047844,
                          27852990, 820679450, 31010602, 26543901, 27852583, 41395670, 41395673, 41395668, 41395652,
                          41395647, 1009142894, 1009142895, 799394496, 799394497, 41395681, 41395684, 799394498, 799394499,
                          799394500, 799394501, 799394502, 799394503, 799394504, 799394505, 799394506, 799394507, 683061813,
                          683061814, 683006908, 245166664, 799394508, 799394509, 683061804, 799394510, 799394511, 799394512,
                          799394513, 414785755, 414785756, 799394515, 799394514, 799394516, 799394517, 799394518, 799394519,
                          799394520, 799394521, 799394522, 799394523, 799394524, 683303211, 683303210, 683303209, 683303208,
                          41792406, 1571450724, 799394494, 799394495}),
               frozenset({31010602, 26543901, 27852583})),
    # Daytona's oval, Florida, which shares most of its road with the road course.
    11371365: (frozenset({11371365, 352067004, 352070311, 352070309, 352070316}), frozenset({11371365})),
    # Spa-Francorchamps' old circuit, Belgium: by Burnenville, Malmedy, Masta and Stavelot on public roads, and today's
    # circuit from Blanchimont to Les Combes.
    1091939386: (frozenset({1091939386, 126835638, 10919393861, 1091939389, 1430527775, 1244919093, 1216260796,
                            361258584, 302991738, 1215532444, 302991740, 361258588, 234705647, 234705648, 361258576,
                            605277280, 1414723228, 292751079, 696845197, 696845196, 1561293917, 307301920, 1310659291,
                            361258563, 1310659292, 361258564, 1215524896, 307301921, 293213855, 701693304, 293184960,
                            1429187347, 1429187348, 293184959, 338488302, 415329539, 10919393862, 126807114,
                            176133745, 178964809, 126807105, 10919393863, 613486590, 126807099, 175178443, 175178448,
                            126807110, 126835639, 126835637, 10919393864, 10919393865, 10919393866}),
                 frozenset({1091939386, 1244919093})),
    # Charade's old circuit, France: round the Puy de Gravenoire on public roads, and back on today's circuit.
    9719180: (frozenset({9719180, 34405294, 137391846, 97191801, 465255993, 1454742222, 465255994, 374838399,
                         66265999, 66266012, 34405318}),
              frozenset({9719180, 66265999})),
}

# The ways of each hillclimb with a road of its own, or one closed to cars, bottom to top, by the one its module is named
# for: the climb itself (`highway=raceway`), and with it the lane that leads to its start and the one on from its finish,
# where OpenStreetMap has them. A run up one is built as a race track all the way (`pipeline.race_track.with_lanes`). A
# hillclimb on a public road is built as that road, and isn't here.
HILLCLIMBS: dict[int, tuple[int, ...]] = {
    # Rob Roy, Christmas Hills, Victoria: the climb, and Rob Roy Road on from its top.
    370401713: (370401713, 370401715, 628895593),
    # Collingrove, near Angaston, South Australia: the paddock's lane, the climb in six pieces, and the return road.
    1423017738: (1423017734, 1423017738, 1423017742, 1423017739, 1423017740, 1423017733, 1423017741, 1423017736),
    # Noosa, Queensland: Gyndier Drive, closed to cars the rest of the year.
    84983277: (895076722, 84983277, 895076723),
    # Shelsley Walsh, Worcestershire, England: the paddock's lane, the climb in two pieces, and the loop where cars
    # turn at its top.
    306501331: (306501326, 661290386, 306501331, 661290385),
    # Prescott, Gloucestershire, England: the paddock's lane, the climb, and the road on past its finish.
    300949284: (300949285, 300949282, 300949284, 6300949284),
    # Harewood, West Yorkshire, England: the paddock's lane, the climb in fourteen pieces, and its last corner with the
    # road on from there.
    186892813: (178402228, 186889916, 186892846, 186892837, 186892830, 186892848, 186892836, 186892825, 186892835,
                186892847, 186892813, 186892811, 186892833, 186892819, 186892822, 6186892813),
    # Gurston Down, Wiltshire, England: the farm's lane, and the climb.
    581020630: (206188745, 581020630),
    # Loton Park, Shropshire, England: the paddock's lane, and the climb with the road on past its finish.
    377112802: (852343297, 377112802),
    # Goodwood House, West Sussex, England: the estate's drives that the Festival of Speed runs on.
    61093898: (36834888, 61093898),
    # Mount Washington, New Hampshire: the Auto Road from the toll house to the car park at the summit.
    1211919720: (290550832, 1211919720, 1211919721, 1211919723, 1211919719, 828959300, 962675648, 962675647, 1322664023,
                 828959301, 828959299, 18848737, 1063340734),
}

# Tasmania's 2024 aerial photo mosaic, which facts are measured from by eye: no pixels of it are in a track. The 2020 and
# 2022 mosaics are under the same terms; theLIST's other imagery isn't, and is never measured (docs/data-sources.md).
THELIST_PHOTOS = Attribution(
    dataset="Track details measured from theLIST aerial photographs (AerialPhoto2020, 2022 and 2024)",
    holder="© State of Tasmania",
    licence="CC BY 3.0 AU",
    licence_url="https://creativecommons.org/licenses/by/3.0/au/",
)

# The South Australian government's map of Adelaide's circuits from 2027 (`adelaide.py`), which their laps, walls, run-off
# and pits are traced from. Its page's terms ask that nothing suggest the department endorses the use.
ADELAIDE_MAP = Attribution(
    dataset="The circuit's lap, walls, run-off and pits, traced from \"Circuit maps\" (30 August 2026)",
    holder="© Government of South Australia, Department for Infrastructure and Transport",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="From https://dit.sa.gov.au/__data/assets/pdf_file/0009/1643985/circuit-maps.pdf, changed: placed on"
         " OpenStreetMap's streets, and simplified. The department doesn't endorse this track.",
)


def circuit(way_id: int) -> int:
    """The way the track's module is named for, from any way of a circuit on public roads or of a hillclimb; any other way
    as it is."""
    return next((key for places in (ROAD_CIRCUITS, HILLCLIMBS) for key, ways in places.items() if way_id in ways), way_id)


def joins(way_id: int) -> list[dict]:
    """The pieces of a circuit on public roads that no route is found on (a raceway mapped as disused, a cycleway): each
    a `way` and its `nodes`, as (id, longitude, latitude), from its module's `JOINS`. None for most."""
    return _joins(way_id).get("ways", [])


def beside(way_id: int) -> list[dict]:
    """The other roads that come with a circuit where OpenStreetMap hasn't got them, each as `joins` has them: its pit
    lane, and the public roads that end at its walls. From its module's `JOINS` too."""
    return _joins(way_id).get("beside", [])


def gone(way_id: int) -> frozenset[int]:
    """The ways left out beside a circuit on public roads: the rest of a roundabout that one of its `joins` goes straight
    across, where OpenStreetMap has it in pieces, or whatever stands where a circuit will be built. From its module's
    `JOINS` too."""
    return frozenset(_joins(way_id).get("gone", ()))


def _joins(way_id: int) -> dict:
    name = f"{__name__}.w{int(way_id)}"
    if importlib.util.find_spec(name) is None:
        return {}
    return getattr(importlib.import_module(name), "JOINS", {})


def load(way_id: int, to_xy=None) -> dict:
    """The facts kept for the track whose circuit is OSM way `way_id`, by name; none for most. `to_xy`: a transformer from
    lon/lat to the region's metres, for each fact's `xy`. Where those are a plan in a mirror, as a country's are that
    drives on the right (`core.keep_right`), what the facts say of left and right is changed over."""
    name = f"{__name__}.w{int(way_id)}"
    if importlib.util.find_spec(name) is None:
        return {}
    facts = importlib.import_module(name).FACTS
    if to_xy is not None and keep_right.is_plan(to_xy.target_crs):
        facts = _mirrored(facts)
    return {k: _placed(v, to_xy) for k, v in facts.items()}


def _mirrored(facts: dict) -> dict:
    """The facts as they are in a mirror: pole on the other side, and the start line's other end first, as the driver's
    left comes first and so says which way the track is raced."""
    out = dict(facts)
    for key in ("start_line", "finish_line"):
        if "line" in (out.get(key) or {}):
            out[key] = out[key] | {"line": out[key]["line"][::-1]}
    cars, bikes = out.get("car_grid") or {}, out.get("motorcycle_grid") or {}
    if cars.get("pole") in keep_right.OTHER:
        out["car_grid"] = cars | {"pole": keep_right.OTHER[cars["pole"]]}
    if "offsets_m" in bikes:
        out["motorcycle_grid"] = bikes | {"offsets_m": [[-x for x in row] for row in bikes["offsets_m"]]}
    return out


def _placed(v, to_xy):
    if isinstance(v, dict):
        out = {k: _placed(x, to_xy) for k, x in v.items() if k not in COORDINATES}
        for k in COORDINATES:
            if k in v:
                out[k] = v[k]
                if to_xy is not None:
                    p = np.asarray(v[k], dtype=float).reshape(-1, 2)
                    xy = np.round(np.column_stack(to_xy.transform(p[:, 0], p[:, 1])), 3).tolist()
                    out["xy"] = xy[0] if k == "at" else xy
        return out
    return [_placed(x, to_xy) for x in v] if isinstance(v, (list, tuple)) else v


def attributions(facts: dict) -> list[Attribution]:
    """The credits the facts' sources ask for."""
    def sources(v):
        if isinstance(v, dict):
            yield str(v.get("source") or "")
            v = v.values()
        elif not isinstance(v, (list, tuple)):
            return
        for x in v:
            yield from sources(x)

    said = list(sources(facts))
    return [a for a, words in ((THELIST_PHOTOS, "AerialPhoto"), (ADELAIDE_MAP, '"Circuit maps"')) if any(words in s for s in said)]
