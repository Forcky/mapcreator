"""What a country's own rules change beside the road: its marker posts, its speed signs and which made-up signs stand.

AUSTRALIA is what every module drew before there was a second country, so it changes nothing. NEW_ZEALAND's figures are
from the NZ Transport Agency Waka Kotahi's own documents, read 27 Dec 2026:
- Edge marker posts (Traffic Control Devices Manual, part 5): the top 0.9 m above the edge of the lane, pairs 100 m apart
  on a straight, at most 3 m from the lane. A driver sees white on the left and yellow on the right; a training site
  for drivers, not the Agency, describes the faces: red strips either side of the white, a red band behind the yellow.
  The Agency's table of spacing in curves couldn't be read, so a curve's posts close up as Australia's do.
- Speed limit signs (R1-1): round, white with a red border and black figures. The gazetted sign for a variable limit is
  0.75 m across, taken for the fixed one too. At a change they stand on both sides, which the manual asks for over 500
  vehicles a day; no open record gives a road's traffic everywhere, so ours always do.
- Curve chevrons are black on yellow, and warranted where the advisory speed is 15 km/h or more under the speed driven:
  the same as Australia's.

Whose stop, give way, no entry and one way signs a country has (`signs`) is drawn by `core.signs`, and Europe's by
`core.european_signs`.

BRITAIN's are from the Department for Transport's own documents, read 29 Dec 2026, and the Highway Code:
- Speed limit signs in miles an hour, round, 0.6 m across for the usual ones, on both sides where a limit starts. The
  national limit's is white with a black stripe: 60 mph, and 70 on a dual carriageway. Curve chevrons are white on black.
  There are no marker posts along ordinary roads.
- Lines (Traffic Signs Manual, chapter 5): dashes and gaps come to 6 m at 40 mph or less and 9 m over it (2.4.3). The
  centre line's are a third dash, and the warning line's two thirds, painted where a driver sees less than table 2-4's
  distances. Two lines, one or both unbroken, where they see less than its shorter ones, and not on a road narrower than
  6.1 m (3.1.4). None on a rural road narrower than 5.5 m (2.2.6).
- A give way line is two rows of 0.6 m dashes, 0.3 m apart (diagram 1003 of the Traffic Signs Regulations and General
  Directions 2016), at the mouth of every side road.

CYPRUS marks and signs its roads as Britain does, in kilometres an hour: 50 in towns, 80 outside and 100 on motorways
(europa.eu, "Road rules and safety: Cyprus", read 29 Dec 2026). Its signs are the Vienna Convention's, red round white,
which it joined in 2016. Its own manual of line lengths isn't published, so they're Britain's.

SWITZERLAND, AUSTRIA and SLOVENIA drive on the right, and are as each country's own documents have them, read 29 Dec 2026:
- **Limits,** which are only drawn where they're mapped: 50 km/h in towns, and outside 80 in Switzerland (Verkehrsregeln-
  verordnung, article 4a), 100 in Austria and 90 in Slovenia (europa.eu, "Road rules and safety"). Signs are round, on the
  right. 0.6 m across is an estimate.
- **Swiss lines** (canton of Lucerne, guideline 653 201): 3 m dashes and 3 m gaps in towns and 6 m gaps outside, 15 cm wide;
  4 m and 2 m before an unbroken line, outside towns only.
- **Austrian lines** (Bodenmarkierungsverordnung): 3 and 3 m in towns, 6 and 9 outside, 6 and 1.5 as a warning, at least
  10 cm wide; one unbroken line where drivers see less than the table there gives for their speed. Neither of the others'
  tables could be read, so theirs is Austria's.
- **Slovenian lines** (TSC 02.401:2010): 3 and 3 m, 5 and 10 outside towns, 10 and 5 as a warning. Which goes on which road
  isn't in the text we could read.
- **Give way:** a row of triangles in Switzerland (Signalisationsverordnung, article 75) and Slovenia, whose are 0.5 m across,
  0.5 m apart and 0.6 m tall; 0.6 m dashes 0.3 m apart in Austria. Between two roads of one class whoever comes from the
  right goes first, so there's no line.
- **Posts:** Swiss ones have a tall white reflector on the right and two round ones on the left, 50 m apart on a straight
  (canton of Schwyz, D18.01); Austria's have a red one on the right and a white one on the left (Strassenverkehrsordnung,
  section 57). Slovenia's couldn't be read, so they're Austria's.
- **Curve boards** are white arrows on black.
- **Pedestrian crossings** are yellow in Switzerland (Signalisationsverordnung, article 77; the city of Bern's drawing
  2-10-19), and white in the others.
- **Street names** are white on dark blue in Vienna, and white on red-brown in Postojna (its decree of 2008). Every town there
  has its own, so those stand for its country, and Switzerland's blue is by eye.
- **The bumps at a dropped kerb** are buff in Britain (Department for Transport, guidance on tactile paving, 1.5.4: red at
  crossings with signals, which isn't drawn) and yellow in Australia. In the Alps they're pale grey, by eye.

NORWAY, BELGIUM, LUXEMBOURG and SLOVAKIA drive on the right too, and are from these, read 29 Dec 2026:
- **Limits:** outside towns 80 km/h in Norway (Road Traffic Act, section 6), 70 in Flanders and 90 in Wallonia, Luxembourg
  and Slovakia, 50 in towns. Only mapped ones are drawn.
- **Norwegian lines** (the road administration's N302, draft of 2015: the one in force couldn't be read): the one down the
  middle is yellow. 1 m dashes and 3 m gaps up to 50 km/h, 3 and 9 above it; 3 and 1, 9 and 3 where drivers don't see far;
  unbroken only on a road of 7.5 m or more. On one narrower than 6 m there's none, and the edges have 3 m dashes 3 m apart.
- **Belgian lines** (decree of 11 October 1976, in Flanders' circular MOW/AWV/2025/7 and Wallonia's Sécurothèque): 2.5 m
  dashes and 10 m gaps, 15 cm wide, where each lane has 2.75 m; 1 m and 1.5 m before an unbroken line.
- **Slovak lines** (TP 118 of 2023): 3 m dashes and 6 m gaps in towns and 4 and 8 outside, 12 cm wide; 3 and 1.5, 4 and 2 before
  an unbroken line. From 5 m to 6 the road has only broken edge lines, 1.5 m and 1.5 m, and nothing under that.
- **Luxembourg's** aren't published where we could find them: they're Germany's, from a guide of 2014, as a guess.
- **Give way:** a row of triangles in all four, 0.7 m tall and 0.5 m across in Belgium, 0.5 m tall and up to 0.75 m across in
  Slovakia. Norway's size wasn't in what we read, so it's Switzerland's; Luxembourg's is Belgium's.
- **Posts:** Norway has them on its busiest roads only (N300, part 2): one tall white reflector on the right, two round ones on
  the left. Belgium's and Slovakia's are orange on the right and white on the left (Qualiroutes, chapter L; TP 105).
  Luxembourg's weren't found, so it has none.
- **Curve boards** are yellow on black in Norway (N300). The other three's colours weren't in the texts: red on white, from
  memory.
- **Street names** are black on white in Norway (Store norske leksikon). The others' white on blue is by eye.

GERMANY drives on the right as well. Its rule books are sold, not published, so its figures are from what quotes them, read 29
Dec 2026:
- **Limits:** 50 km/h in towns, 100 outside, none on motorways (europa.eu, "Your Europe"). Where one ends there stands the
  sign that ends them all (sign 282 of the road traffic act, annex 2). Motorways' own are in `core.motorways`.
- **Lines** (a guide of the Deutscher Verkehrssicherheitsrat): 3 m dashes and 6 m gaps in towns, 4 and 8 outside, 3 and 1.5, 4 and
  2 before an unbroken line, 12 cm wide. A road of 5.5 m or more has a centre line and two unbroken edge lines (the Federal
  Highway Research Institute, BASt, report V249). The centre line is unbroken where drivers see less than twice the distance
  they stop in (its report V282). How long the warning before it is wasn't found: 110 m, as Slovakia's.
- **Give way:** blocks half a metre square, a quarter of one apart.
- **Posts** 1 m high and 50 m apart, one tall white reflector on the right and two round ones on the left, beside every
  classified road out of town.
- **Curve boards** are red arrows on white, from memory: the law doesn't name the colours.

FRANCE drives on the right too. Its figures are from the State's own instruction on road signs, read 29 Dec 2026: part 7 for
lines (4 April 2025), part 1 for posts and boards (September 2025):
- **Limits:** 50 km/h in towns, 80 outside, where 52 departments have signed some of their roads back up to 90.
- **Lines:** a road of 5.2 m or more has a centre line: 3 m dashes and 10 m gaps (1.5 and 5 in towns here, which it allows), 3 and 1.33
  for 39 to 234 m before an unbroken line, by speed. That's where drivers see less than 40 to 200 m. Edge lines are broken as well,
  3 m dashes and 3.5 m gaps, and thicker. They're optional: main roads have them here, from memory.
- **Give way:** blocks half a metre square, half a metre apart.
- **Posts** stand on the outside of bends alone, thick and white with a reflecting band. None every so many metres.
- **Curve boards** are white arrows on blue.

PORTUGAL, DENMARK, SWEDEN, ESTONIA and POLAND drive on the right as well. From these, read 29 Dec 2026:
- **Limits:** 50 km/h in towns. Outside, 90 in Portugal, Estonia and Poland, 80 in Denmark, 70 in Sweden where no other is signed.
- **Portuguese lines** (the transport institute's "Marcas Rodoviárias: Características Dimensionais"): 4 m dashes and 10 m gaps from
  60 km/h, 2 and 5 under it; 5 and 2, 2.5 and 1 before an unbroken line; edges unbroken, 15 cm wide. How narrow a road has none
  and how far drivers must see weren't in it, so they're guesses, the second France's.
- **Danish lines** (the road directorate's "Dimensioner" of 2020, BEK 426/2023): 5 m dashes and 10 m gaps, 2.5 and 5 in towns; 10 and 5, 5
  and 2.5 for 100 m or 50 before an unbroken line, which stands where drivers see less than 80 m at 40 km/h to 230 at 80. A road
  needs 2.8 m a lane. Narrower ones may have broken edge lines, 4 m and 4.
- **Swedish lines** (TSFS 2010:171): 3 m dashes and 9 m gaps, 3 and 3 in towns; 9 and 3 where drivers don't see far, and unbroken there
  only from 6.5 m; edges broken, 1 m and 2. How far they must see wasn't in it: it's Denmark's.
- **Estonian lines** (the road office's guide for State roads, 2023): one down the middle from 7 m. The dashes are in a standard that's
  sold, so they're Sweden's, as a guess.
- **Polish lines** (the ordinance on road signs of 2003, annex 2): none down the middle under 5.8 m. The dashes are only in its
  drawings: 4 m and 8 m, 2 and 4 up to 70 km/h, and 4 and 2 before an unbroken line are from memory.
- **Give way:** a row of blocks in Portugal, 0.4 m by 0.3 with gaps of 0.3; triangles in the other four, 0.7 m tall, 0.5 across and
  half a metre apart in Sweden. Estonia's and Poland's sizes weren't found: they're Sweden's and Slovakia's.
- **Posts:** as Germany's in Portugal, Sweden and Estonia; with a red band, and yellow on the driver's own side, in Denmark; red there in
  Poland. Main roads have them, in Sweden only those signed 90 km/h or more, which its trunk roads stand for here.
- **Curve boards:** red on white in Denmark and Poland, yellow on blue in Sweden (the blue is from memory). Portugal's, white on black,
  and Estonia's, red on white, are from memory altogether.
- **Post boxes** (Wikipedia, "Post box"): red in Portugal, Denmark and Poland, orange in Estonia, yellow in Sweden.

THE UNITED STATES drive on the right, in miles an hour. From the Manual on Uniform Traffic Control Devices, 11th edition, part 3
and chapters 2B and 2C, read 29 Dec 2026. States add to it, and theirs aren't in here:
- **Limits:** each State's own, 50 to 75 mph outside towns, and nearly every road is signed: SPEED LIMIT over the number, black on
  white, 0.61 by 0.76 m, on the driver's own side. Only mapped ones are drawn.
- **Lines:** yellow between the two ways, white at the edges. Dashes of 10 ft and gaps of 30 (3.05 and 9.14 m), and no longer ones
  before an unbroken line. That's on the side of those who see less than 450 ft at 25 mph to 1,200 at 70 (137 to 366 m), and on
  both where neither does, so a winding road has two all the way. Two such stretches less than 400 ft apart are one. A road
  of four lanes has two all along, and a lane both ways turn from has one and dashes inside it on either side.
- **Side roads stop.** The manual leaves which ones to an engineer; here every one that isn't mapped with a sign, or at traffic
  signals, has a STOP sign and a line 0.3 m wide. A yield line is triangles, 0.3 to 0.6 m across and half as deep again.
- **Posts:** only motorways must have them. Other roads have none here.
- **Curve boards:** black on yellow, as all its warnings.
- **Street names:** white on green. **Post boxes:** blue, from memory.

THE NETHERLANDS drive on the right. From its road owners' guidelines (CROW's of 2024, "Richtlijnen voor de bebakening en
markering van wegen", and its design manual) and what quotes them, read 29 Dec 2026:
- **Limits:** 50 km/h in towns, where many streets are signed 30, 80 outside and 60 on small roads there.
- **The lines say which.** At 80 there are two down the middle, 15 cm wide: unbroken where nobody may pass, 9 m dashes and 3 m gaps
  where they may. They're 0.45 m apart here, of the 0.2 to 1.1 found. The edges have 3 m dashes and 3 m gaps. At 60 nothing's in
  the middle, and the edges have 1 m dashes and 3 m gaps, 10 cm wide, on a road wide enough. In towns one line of 1 m dashes and 3 m
  gaps on main streets, and none at 30.
- **Give way:** triangles 0.5 to 0.7 m long.
- **Posts** every 50 m on roads signed 80, red on the driver's own side and white on the other.
- **Curve boards:** white on red, from memory. **Street names:** white on blue. **Post boxes:** orange (Wikipedia, "Post box").

CANADA drives on the right, in kilometres an hour. Each province has a manual of its own, all close to a national one that's sold.
From Ontario's (book 11), Alberta's (its pavement marking guide of 2003 and its design guide, table B-2-5a) and Québec's
("Manuel technique de marquage routier"), read 29 Dec 2026:
- **Limits:** 50 km/h in towns, 80 outside, 90 in Manitoba and Québec. MAXIMUM over the number, black on white, 0.6 by 0.75 m, from
  memory. Only mapped ones are drawn.
- **Lines** as in the United States, but with dashes of 3 m and gaps of 6. One is unbroken where drivers see less than 240 m at
  70 km/h to 475 from 100; for less than 70 it's the United States' figure. Two such stretches less than 100 m apart are one.
  Which roads have a centre line goes by traffic: from 5 to 6 m in Ontario if they're busy, from 6 in British Columbia and
  from 7 in Alberta's counties. Here it's 5.9.
- **Québec's** lines are 12 cm wide, not 10. Drivers must see 350 m at 90 km/h there (from one road's study).
- **Side roads stop,** by the same guess. **Posts:** none.
- **Curve boards:** black on yellow, and white on red in Québec.
- **Street names:** white on green, by eye.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from mapcreator.core import motorways, usual_roads, zebra_marks
from mapcreator.core.motorways import MotorwayRules
from mapcreator.core.usual_roads import MILE_KM as MILE_KM
from mapcreator.core.usual_roads import UsualRoads


@dataclass(frozen=True)
class GiveWay:
    """A country's give way line (`core.hold_lines`), metres. `everywhere`: at the mouth of every public side road, not only
    where a sign is mapped."""

    width_m: float = 0.3
    segment_m: float = 0.6
    gap_m: float = 0.6
    rows: int = 1
    apart_m: float = 0.0  # between two rows
    everywhere: bool = False
    # A row of triangles, `segment_m` across their feet and `width_m` tall, their points to the driver who gives way.
    triangles: bool = False
    # With `everywhere`: only where the side road is of a lower class. Elsewhere the car from the right goes first.
    lower_only: bool = False
    # With `everywhere`: those with no sign mapped stop, at a line and a STOP sign we make up (`core.signs`).
    stop: bool = False


@dataclass(frozen=True)
class LineRules:
    """A country's centre lines (`core.centre_lines`): marks and gaps in metres at 40 mph or less and over it, and how far
    drivers must see, by speed."""

    slow_to_kmh: float
    ordinary: tuple[tuple[float, float], tuple[float, float]]
    warning: tuple[tuple[float, float], tuple[float, float]]
    lane: tuple[tuple[float, float], tuple[float, float]]
    warn_m: tuple[tuple[float, float], ...]  # (up to km/h, metres), slowest first
    solid_m: tuple[tuple[float, float], ...]
    solid_from_m: float  # the narrowest road with two lines
    solid_from_kmh: float
    width_m: float = 0.10
    apart_m: float = 0.10  # half the way between the two lines' middles
    one_solid: bool = False  # whether a line neither way may cross is one unbroken line, not two
    # Whether how far drivers must see goes by the speed the bends allow (`centre_lines.driven`), where that's under the limit.
    by_bends: bool = False
    # What the line down the middle is painted in: "" for white, or "yellow".
    colour: str = ""
    # The broken edge lines of a road too narrow for a centre line (`usual_roads.BROKEN`), and whether those beside one are
    # broken the same way (`usual_roads.EDGED`), not unbroken.
    edge: tuple[float, float] = (3.0, 3.0)
    edge_width_m: float = 0.10
    edges_broken: bool = False
    minor_too: bool = False  # whether the lesser roads with a line have two where nobody may pass (`centre_lines.major`)
    lanes_twin: bool = False  # whether the line between the two ways has another beside it on a road of three lanes or more
    twin: bool = False  # whether a broken line over `slow_to_kmh` is two side by side, as an unbroken one is
    # The broken edge lines beside a centre line, and their width, where they aren't `edge`'s.
    lined_edge: tuple[float, float] | None = None
    lined_edge_width_m: float = 0.15
    least_m: float = 60.0  # two unbroken lines closer than this are joined, and none is under half as long


@dataclass(frozen=True)
class RoadRules:
    post_height_m: float = 1.0
    post_straight_m: float = 150.0  # the furthest apart guide posts stand
    # What the driver sees on the left's posts and on the right's: the post's face and its reflector (`furniture.atlas`).
    post_left: tuple[str, str] = ("post", "reflector_red")
    post_right: tuple[str, str] = ("post", "reflector_white")
    post_band: tuple[int, int, int] = (20, 20, 20)  # the colour of the band near a "post" face's top
    disc_m: float = 0.0  # across a round speed sign; 0: the limit is a ring on a rectangular board
    # The words over the number on a limit's board, in place of a ring round it, and the board's width and height.
    limit_words: tuple[str, ...] = ()
    limit_board_m: tuple[float, float] = (0.45, 0.6)
    both_sides: bool = False  # whether a new limit's sign stands on the right as well
    posts: bool = True  # whether marker posts stand along a road at all
    post_roads: tuple[str, ...] = ()  # the classes of road they stand along; () for every one
    posts_from_kmh: float = 0.0  # and none on a road signed lower than this
    bollards: bool = False  # whether they stand on the outside of bends alone, thick and with a band round them (`furniture.BOLLARD`)
    mph: bool = False  # whether limits are in miles an hour
    # Limits (as signed) that the sign for the country's own limit stands for, a white disc with a black stripe, unless the
    # map says a road was given that number.
    national_limits: tuple[int, ...] = ()
    # Whether a road mapped with no limit (`maxspeed=none`) has the sign that ends them all: a white disc, five thin stripes.
    no_limit: bool = False
    chevron: tuple[tuple[int, int, int], tuple[int, int, int]] = ((250, 210, 0), (15, 15, 15))  # its board, its arrow
    # The made-up signs that are drawn to Australian standards (`core.town_names`, `core.distance_signs`,
    # `core.school_zones`, `core.bus_stops`, `core.police_car`) and stand in Australia only.
    australian_signs: bool = True
    # How wide its roads usually are and which lines they have, where that isn't Australia's (`core.usual_roads`).
    usual: UsualRoads | None = None
    centre: LineRules | None = None  # its own centre lines (`core.centre_lines`)
    give_way: GiveWay = GiveWay()
    signs: str = ""  # whose stop, give way, no entry and one way signs: "" Australia's (`core.signs`, `core.european_signs`)
    zebra: tuple[int, int, int] = (212, 212, 205)  # the colour of a pedestrian crossing's stripes
    crossing: zebra_marks.Crossing = zebra_marks.Crossing()  # what else a zebra crossing has
    street_names: tuple[tuple[int, int, int], tuple[int, int, int]] = ((246, 246, 242), (12, 12, 12))  # a plate, its letters
    tactile: str = "tgsi"  # the bumps at a dropped kerb (`textures.tgsi`)
    bus_words: tuple[str, ...] = ("BUS", "STOP")  # on a bus stop's sign; () for a bus and no words
    closed_words: str = "ROAD CLOSED"  # on the sign across a closed side road (`core.closures`)
    # On the notice tied to its tape: four lines on the front, and what's to be filled in on the back.
    closed_notice: tuple[str, ...] = ("DANGER", "HIGH SPEED", "CAR RALLY", "IN PROGRESS", "DATE", "TIME", "PHONE")
    street_paints: tuple[tuple[str, tuple[int, int, int]], ...] = ()  # its post and phone boxes (`core.street_items.COLOURS`)
    channels: bool = True  # whether a kerb has a concrete channel along its foot
    chevrons_unlined: bool = True  # whether curve markers stand on a road with no centre line
    motorway: MotorwayRules | None = None  # a motorway's own cross-section and lines (`core.motorways`)
    # Whether they drive on the right. Such a road is built in a mirror (`core.keep_right`), where they drive on the left, so
    # everything else here is as it is in the mirror: `post_left` is the post on the driver's own side.
    right: bool = False


AUSTRALIA = RoadRules()
NEW_ZEALAND = RoadRules(post_height_m=0.9, post_straight_m=100.0, post_left=("post_left", "reflector_white"),
                        post_right=("post_right", "reflector_yellow"), disc_m=0.75, both_sides=True,
                        australian_signs=False, crossing=zebra_marks.NEW_ZEALAND)
BRITAIN = RoadRules(posts=False, disc_m=0.6, both_sides=True, mph=True, national_limits=(60, 70),
                    chevron=((15, 15, 15), (250, 250, 250)), australian_signs=False, usual=usual_roads.BRITAIN,
                    centre=LineRules(
                        slow_to_kmh=65.0, ordinary=((2.0, 4.0), (3.0, 6.0)), warning=((4.0, 2.0), (6.0, 3.0)),
                        lane=((1.0, 5.0), (2.0, 7.0)),
                        warn_m=((49.0, 115.0), (65.0, 160.0), (81.0, 195.0), (97.0, 240.0), (999.0, 275.0)),
                        solid_m=((49.0, 75.0), (65.0, 95.0), (81.0, 120.0), (97.0, 150.0), (999.0, 175.0)),
                        solid_from_m=6.1, solid_from_kmh=80.0),
                    give_way=GiveWay(0.2, 0.6, 0.3, 2, 0.3, True), signs="british", channels=False, tactile="tgsi_buff",
                    chevrons_unlined=False, crossing=zebra_marks.BRITAIN, street_paints=(("phone", (172, 34, 38)), ("band", (172, 34, 38))))
_YELLOW_BOX = (("red", (232, 184, 24)), ("slot", (232, 184, 24)))  # Norway's and Belgium's are red (Wikipedia, "Post box")
CYPRUS = replace(BRITAIN, mph=False, national_limits=(), usual=usual_roads.CYPRUS, street_paints=_YELLOW_BOX,
                 crossing=zebra_marks.Crossing())
_SIGHT = ((31.0, 40.0), (41.0, 60.0), (51.0, 85.0), (61.0, 115.0), (71.0, 150.0), (81.0, 190.0), (91.0, 230.0), (101.0, 280.0),
          (111.0, 335.0), (121.0, 390.0), (999.0, 450.0))
_WARNED = tuple((speed, 0.0 if speed < 60.0 else far + 75.0) for speed, far in _SIGHT)  # ten dashes before the unbroken line
SWITZERLAND = RoadRules(
    right=True, signs="european", bus_words=(), street_paints=_YELLOW_BOX, zebra=(222, 176, 24),
    street_names=((24, 52, 116), (246, 246, 242)),
    tactile="tgsi_grey",
    post_straight_m=50.0, post_left=("post", "reflector_white"),
    post_right=("post", "reflector_twin"), disc_m=0.6, chevron=((15, 15, 15), (250, 250, 250)), australian_signs=False,
    usual=usual_roads.ALPS, channels=False, chevrons_unlined=False,
    centre=LineRules(slow_to_kmh=65.0, ordinary=((3.0, 3.0), (3.0, 6.0)), warning=((3.0, 3.0), (4.0, 2.0)),
                     lane=((3.0, 3.0), (3.0, 6.0)), warn_m=_WARNED, solid_m=_SIGHT, solid_from_m=5.8, solid_from_kmh=60.0,
                     width_m=0.15, one_solid=True, by_bends=True),
    give_way=GiveWay(0.6, 0.5, 0.25, everywhere=True, triangles=True, lower_only=True))
AUSTRIA = replace(
    SWITZERLAND, usual=usual_roads.AUSTRIA, zebra=AUSTRALIA.zebra, post_left=("post", "reflector_red"),
    post_right=("post", "reflector_white"),
    centre=replace(SWITZERLAND.centre, ordinary=((3.0, 3.0), (6.0, 9.0)), warning=((1.5, 1.5), (6.0, 1.5)),
                   lane=((3.0, 3.0), (6.0, 12.0)), width_m=0.12),
    give_way=GiveWay(0.3, 0.6, 0.3, everywhere=True, lower_only=True))
SLOVENIA = replace(
    AUSTRIA, usual=usual_roads.SLOVENIA, street_names=((142, 30, 24), (246, 246, 242)),
    centre=replace(SWITZERLAND.centre, ordinary=((3.0, 3.0), (5.0, 10.0)), warning=((3.0, 3.0), (10.0, 5.0)),
                   lane=((3.0, 3.0), (6.0, 12.0)), width_m=0.12, solid_from_m=5.5),
    give_way=GiveWay(0.6, 0.5, 0.5, everywhere=True, triangles=True, lower_only=True))
_RED_BOARD = ((250, 250, 250), (200, 24, 32))
NORWAY = replace(
    SWITZERLAND, usual=usual_roads.NORWAY, street_paints=(), zebra=AUSTRALIA.zebra, street_names=((246, 246, 242), (12, 12, 12)),
    chevron=((15, 15, 15), (250, 200, 0)), post_height_m=1.1, post_roads=("motorway", "trunk"),
    centre=LineRules(slow_to_kmh=55.0, ordinary=((1.0, 3.0), (3.0, 9.0)), warning=((3.0, 1.0), (9.0, 3.0)),
                     lane=((1.0, 3.0), (3.0, 9.0)), warn_m=_SIGHT, solid_m=_SIGHT, solid_from_m=7.5, solid_from_kmh=60.0,
                     width_m=0.12, one_solid=True, by_bends=True, colour="yellow", edge=(3.0, 3.0)),
    give_way=GiveWay(0.6, 0.5, 0.25, everywhere=True, triangles=True, lower_only=True))
BELGIUM = replace(
    NORWAY, usual=usual_roads.BELGIUM, street_names=SWITZERLAND.street_names, chevron=_RED_BOARD,
    post_height_m=1.0, post_left=("post", "reflector_orange"), post_right=("post", "reflector_white"),
    post_roads=("motorway", "trunk", "primary", "secondary"),
    centre=LineRules(slow_to_kmh=65.0, ordinary=((2.5, 10.0), (2.5, 10.0)), warning=((1.0, 1.5), (1.0, 1.5)),
                     lane=((2.5, 10.0), (2.5, 10.0)), warn_m=_WARNED, solid_m=_SIGHT, solid_from_m=5.5, solid_from_kmh=60.0,
                     width_m=0.15, apart_m=0.125, one_solid=True, by_bends=True),
    give_way=GiveWay(0.7, 0.5, 0.2, everywhere=True, triangles=True, lower_only=True))
LUXEMBOURG = replace(
    BELGIUM, usual=usual_roads.LUXEMBOURG, posts=False, street_paints=_YELLOW_BOX,
    centre=replace(BELGIUM.centre, ordinary=((3.0, 6.0), (4.0, 8.0)), warning=((3.0, 1.5), (4.0, 2.0)),
                   lane=((3.0, 6.0), (4.0, 8.0)), width_m=0.12, apart_m=0.12))
SLOVAKIA = replace(
    BELGIUM, usual=usual_roads.SLOVAKIA, street_paints=_YELLOW_BOX, post_height_m=1.05, post_roads=(),
    centre=replace(LUXEMBOURG.centre, solid_from_m=6.0, edge=(1.5, 1.5), edge_width_m=0.12),
    give_way=GiveWay(0.5, 0.6, 0.25, everywhere=True, triangles=True, lower_only=True))
_GERMAN_SIGHT = ((41.0, 40.0), (51.0, 60.0), (61.0, 90.0), (71.0, 125.0), (81.0, 170.0), (91.0, 225.0), (999.0, 280.0))
GERMANY = replace(
    SLOVAKIA, usual=usual_roads.GERMANY, post_height_m=1.0, post_left=SWITZERLAND.post_left, post_right=SWITZERLAND.post_right,
    post_roads=("motorway", "trunk", "primary", "secondary", "tertiary"),
    centre=replace(LUXEMBOURG.centre, warn_m=tuple((v, 0.0 if v < 60.0 else far + 110.0) for v, far in _GERMAN_SIGHT),
                   solid_m=_GERMAN_SIGHT),
    give_way=GiveWay(0.5, 0.5, 0.25, everywhere=True, lower_only=True), closed_words="GESPERRT",
    closed_notice=("ACHTUNG", "RALLYE", "STRECKE", "GESPERRT", "DATUM", "ZEIT", "TEL."), motorway=motorways.GERMANY, no_limit=True)
_FRENCH_SIGHT = ((41.0, 40.0), (51.0, 60.0), (61.0, 90.0), (71.0, 120.0), (81.0, 160.0), (999.0, 200.0))
_FRENCH_DASHES = (39.0, 78.0, 117.0, 156.0, 195.0, 234.0)  # how long the dashes before an unbroken line go on
FRANCE = replace(
    GERMANY, usual=usual_roads.FRANCE, chevron=((20, 72, 160), (250, 250, 250)), post_height_m=1.3, bollards=True,
    post_left=("white", "reflector_white"), post_right=("white", "reflector_white"),
    centre=replace(GERMANY.centre, slow_to_kmh=55.0, ordinary=((1.5, 5.0), (3.0, 10.0)), warning=((3.0, 1.33), (3.0, 1.33)),
                   lane=((1.5, 5.0), (3.0, 10.0)), solid_m=_FRENCH_SIGHT,
                   warn_m=tuple((v, 0.0 if v < 60.0 else far + dashes)
                                for (v, far), dashes in zip(_FRENCH_SIGHT, _FRENCH_DASHES)),
                   solid_from_m=5.2, edge=(3.0, 3.5), edge_width_m=0.15, edges_broken=True),
    give_way=GiveWay(0.5, 0.5, 0.5, everywhere=True, lower_only=True), closed_words=AUSTRALIA.closed_words,
    closed_notice=AUSTRALIA.closed_notice, motorway=None, no_limit=False)
_RED = ("post", "reflector_red")
PORTUGAL = replace(
    GERMANY, usual=usual_roads.PORTUGAL, street_paints=(), chevron=BRITAIN.chevron,
    post_roads=("motorway", "trunk", "primary", "secondary"),
    centre=replace(GERMANY.centre, ordinary=((2.0, 5.0), (4.0, 10.0)), warning=((2.5, 1.0), (5.0, 2.0)),
                   lane=((2.0, 5.0), (4.0, 10.0)), solid_m=_FRENCH_SIGHT,
                   warn_m=tuple((v, 0.0 if v < 60.0 else far + 84.0) for v, far in _FRENCH_SIGHT), solid_from_m=5.5,
                   edge_width_m=0.15),
    give_way=GiveWay(0.3, 0.4, 0.3, everywhere=True, lower_only=True), closed_words=AUSTRALIA.closed_words,
    closed_notice=AUSTRALIA.closed_notice, motorway=None, no_limit=False)
_DANISH_SIGHT = ((41.0, 80.0), (51.0, 110.0), (61.0, 150.0), (71.0, 180.0), (81.0, 230.0), (91.0, 280.0), (999.0, 330.0))
DENMARK = replace(
    BELGIUM, usual=usual_roads.DENMARK, post_height_m=1.05, post_straight_m=100.0, post_band=(196, 30, 34),
    post_left=("post", "reflector_yellow"), post_right=("post", "reflector_white"),
    centre=LineRules(slow_to_kmh=65.0, ordinary=((2.5, 5.0), (5.0, 10.0)), warning=((5.0, 2.5), (10.0, 5.0)),
                     lane=((2.5, 5.0), (5.0, 10.0)), solid_m=_DANISH_SIGHT,
                     warn_m=tuple((v, 0.0 if v < 60.0 else far + (50.0 if v < 65.0 else 100.0)) for v, far in _DANISH_SIGHT),
                     solid_from_m=5.6, solid_from_kmh=60.0, one_solid=True, by_bends=True, edge=(4.0, 4.0), edge_width_m=0.10),
    give_way=GiveWay(0.6, 0.5, 0.25, everywhere=True, triangles=True, lower_only=True))
SWEDEN = replace(
    NORWAY, usual=usual_roads.SWEDEN, street_paints=_YELLOW_BOX, street_names=SWITZERLAND.street_names,
    chevron=((20, 72, 160), (250, 200, 0)), post_height_m=1.0,
    centre=LineRules(slow_to_kmh=55.0, ordinary=((3.0, 3.0), (3.0, 9.0)), warning=((3.0, 1.0), (9.0, 3.0)),
                     lane=((3.0, 3.0), (3.0, 9.0)), solid_m=_DANISH_SIGHT, warn_m=DENMARK.centre.warn_m, solid_from_m=6.5,
                     solid_from_kmh=60.0, width_m=0.12, by_bends=True, edge=(1.0, 2.0), edge_width_m=0.12, edges_broken=True),
    give_way=GiveWay(0.7, 0.5, 0.5, everywhere=True, triangles=True, lower_only=True))
ESTONIA = replace(
    SWEDEN, usual=usual_roads.ESTONIA, street_paints=(("red", (236, 112, 28)), ("slot", (236, 112, 28))), chevron=_RED_BOARD,
    post_height_m=0.95, post_roads=("motorway", "trunk", "primary", "secondary"),
    centre=replace(SWEDEN.centre, one_solid=True, solid_from_m=7.0, edges_broken=False))
POLAND = replace(
    SLOVAKIA, usual=usual_roads.POLAND, street_paints=(), post_height_m=1.0, post_straight_m=100.0, post_left=_RED,
    post_right=("post", "reflector_white"), post_roads=("motorway", "trunk", "primary", "secondary"),
    centre=replace(SLOVAKIA.centre, slow_to_kmh=75.0, ordinary=((2.0, 4.0), (4.0, 8.0)), warning=((4.0, 2.0), (4.0, 2.0)),
                   lane=((2.0, 4.0), (4.0, 8.0)), solid_from_m=5.8))
_AMERICAN_SIGHT = ((41.0, 137.0), (49.0, 152.0), (57.0, 168.0), (65.0, 183.0), (73.0, 213.0), (81.0, 244.0), (89.0, 274.0),
                   (97.0, 305.0), (105.0, 335.0), (999.0, 366.0))
_AMERICAN_DASHES = ((3.05, 9.14), (3.05, 9.14))
_BLUE_BOX = (("red", (24, 60, 124)), ("slot", (24, 60, 124)))
USA = RoadRules(
    right=True, signs="american", posts=False, mph=True, limit_words=("SPEED", "LIMIT"), limit_board_m=(0.61, 0.76),
    australian_signs=False, usual=usual_roads.USA, street_names=((0, 98, 62), (246, 246, 242)), street_paints=_BLUE_BOX,
    centre=LineRules(slow_to_kmh=65.0, ordinary=_AMERICAN_DASHES, warning=_AMERICAN_DASHES, lane=_AMERICAN_DASHES,
                     warn_m=((999.0, 0.0),), solid_m=_AMERICAN_SIGHT, solid_from_m=4.9, solid_from_kmh=0.0, by_bends=True,
                     colour="yellow", minor_too=True, lanes_twin=True, least_m=122.0),
    give_way=GiveWay(0.68, 0.45, 0.2, everywhere=True, triangles=True, stop=True))

_CANADIAN_SIGHT = (*((v, far) for v, far in _AMERICAN_SIGHT if v < 70.0), (71.0, 240.0), (81.0, 275.0), (91.0, 330.0), (999.0, 475.0))
_CANADIAN_DASHES = ((3.0, 6.0), (3.0, 6.0))
CANADA = replace(
    USA, signs="canadian", mph=False, limit_words=("MAXIMUM",), limit_board_m=(0.6, 0.75), usual=usual_roads.CANADA, street_paints=(),
    centre=replace(USA.centre, ordinary=_CANADIAN_DASHES, warning=_CANADIAN_DASHES, lane=_CANADIAN_DASHES, solid_m=_CANADIAN_SIGHT,
                   solid_from_m=5.9, least_m=100.0))
QUEBEC = replace(
    CANADA, signs="quebec", chevron=((196, 24, 32), (246, 246, 242)), bus_words=(), usual=usual_roads.QUEBEC,
    centre=replace(CANADA.centre, solid_m=tuple((v, 350.0 if v == 91.0 else far) for v, far in _CANADIAN_SIGHT), width_m=0.12,
                   apart_m=0.12, edge_width_m=0.12))
# Where passing is allowed is settled for a whole road there, not bend by bend: hence so long a `least_m`. How far drivers must
# see is Germany's.
NETHERLANDS = replace(
    BELGIUM, usual=usual_roads.NETHERLANDS, chevron=((200, 24, 32), (250, 250, 250)), posts_from_kmh=75.0,
    street_paints=(("red", (236, 112, 28)), ("slot", (236, 112, 28))), post_left=_RED, post_right=("post", "reflector_white"),
    post_roads=("motorway", "trunk", "primary", "secondary", "tertiary"),
    centre=LineRules(slow_to_kmh=55.0, ordinary=((1.0, 3.0), (9.0, 3.0)), warning=((1.0, 3.0), (9.0, 3.0)),
                     lane=((1.0, 3.0), (3.0, 9.0)), warn_m=((999.0, 0.0),), solid_m=_GERMAN_SIGHT, solid_from_m=5.8, solid_from_kmh=60.0,
                     width_m=0.15, apart_m=0.3, twin=True, minor_too=True, edge=(1.0, 3.0), edge_width_m=0.10, edges_broken=True,
                     lined_edge=(3.0, 3.0), lined_edge_width_m=0.15, least_m=1000.0),
    give_way=GiveWay(0.6, 0.5, 0.25, everywhere=True, triangles=True, lower_only=True))
