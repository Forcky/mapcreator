# Race tracks

What a purpose-built circuit has that a public road doesn't. The first section covers the track itself (`pipeline/race_track.py`); each heading after it is one item beside the road, a module of `src/mapcreator/core/race/`.

## The track

- **Which routes are one.** A route with at least half its length on `highway=raceway` in OpenStreetMap. No job field says so: put a circuit's points on the raceway and it's built as a race track. A route may use a raceway whatever its `access` says (a circuit is private ground by nature), but not one for horses, dogs, bicycles or models (`sport`). A pit lane, known by its name (English, German or French), its tags or the venue's facts, costs more to drive than the circuit, so a lap doesn't cut through it. Nor does it cut across the infield: where every point is on a raceway, anything else costs four times as much (Mallala's service roads used to make a short cut).
- **Tracks offered by name.** `providers/venues/catalogue.py` lists the ones the map page offers: a name, a place, and the points a job takes, in the order the track is raced. To add one, build and check it, add its entry, then run `scripts/make_race_track_laps.py` with an OSM index that holds it, which writes its lap to `laps.py`. A hillclimb's entry says `climb`, and its points run from the bottom to the top. A track that hasn't been driven in the game says so on the page.
- **Tracks outside Australia** say their `country` in the catalogue, a key of `regions.COUNTRIES`. The page offers them once the service builds in that country; until then a job file can still ask for one. New Zealand's seven are Hampton Downs, Taupō, Manfeild, Ruapuna, Teretonga, Timaru and Pukekohe (December 2026). The 1 m heights show their roads as smooth bands in rougher ground, and every lap lies on its own. Britain's 21 circuits and six hillclimbs (`docs/britain.md`) wait for that country to open, and so do 62 tracks in Germany, France, Portugal, Denmark, Sweden, Estonia, Poland, Austria, Belgium, Slovakia, Norway, Luxembourg, Switzerland, Slovenia and Cyprus (`docs/alps.md`, `docs/europe.md`, `docs/cyprus.md`), 50 in the United States (`docs/usa.md`) and 14 in Canada (`docs/canada.md`), with 12 hillclimbs on public roads in the Alps, France, Germany, Portugal and Poland.
- **Where cars drive on the right** the country is built in the mirror and the finished files are turned over (`core/keep_right.py`), its race tracks too. A venue's facts are written as the place really is, left and right and all, and `providers.venues` turns them over as they're read. Whatever has words on it, such as a brake board or a sponsor's banner, says so in `Built.words`, so that they still read the right way round.
- **Circuits on public roads.** Mount Panorama is an ordinary road the rest of the year, and OpenStreetMap maps it as one. `providers.venues.ROAD_CIRCUITS` lists the ways of such tracks: a circuit whose points are all on one is built as a race track, closed to traffic, with none of the public road's junctions, signs or speed limits. Add one by listing its ways and giving it a facts module. Its walls and sand come from an OpenStreetMap index built since it was listed; an older index builds it without them. Of a lap that's partly on raceways of its own (Adelaide, Townsville), list those too. A piece no route is found on, such as a raceway mapped as disused or a cycleway, comes with the venue: its module's `JOINS` has its OpenStreetMap nodes, and a `bridge` tag where one is lost: Longford's two are drawn again where its old line crosses the river. A track that has gone altogether is all `JOINS` (Port Wakefield). So is a plain junction where there's a roundabout today: the lap goes straight across, and `gone` lists the rest of the roundabout, which is left out (Southport, Victor Harbor). No barrier stands on a road that goes under the track or over it. `least_radius` in the facts rounds the lap's corners (`core/rounded.py`), because streets on a map meet at a point and a race car uses the whole junction.
- **Hillclimbs** run from a start to a finish, one car at a time, so they're built as a road with two ends, not a circuit. There are two kinds:
  - One with a road of its own (`highway=raceway`) is a race track with two ends. `providers.venues.HILLCLIMBS` lists its ways with the lane that leads to its start and the one on from its finish, so there's room to line up and to stop. Its facts give the start and the finish (`start_line`, `finish_line`), where the game's gates stand and the lines are painted. It gets no grid boxes, start lights, or brake boards and ripple strips by rule. Tyres, rails and marshal posts are the same as a circuit's: the FIA's hill climb guidelines ask for posts that cover the whole course, and for barriers.
    A piece that OpenStreetMap hasn't got comes with the venue, as a circuit's does: Harewood's last corner and Prescott's road past the finish are in their `JOINS`, read off the 1 m heights, where a road across a hillside shows as a ledge.
  - One on a public road is built as that road, closed: nothing says what else the club puts out on the day. Its points are chosen so that the usual gates fall where the climb starts and finishes. The game calls it by the name in the catalogue ("Huntley Hillclimb"), as long as the job has the catalogue's own points; with a point moved, it's named for its road.
- **Laps that leave the main one out.** A layout is the main lap with one link swapped in, so it always has the main lap's start line. A circuit's other laps, which don't, are tracks of their own: `providers.venues.OTHER_LAPS` lists every way such a lap drives, and which of them are its own. A job is built as that lap where one of its points lies on a way of its own. The Bend's East, South West and North circuits are built like this, and so is its stadium. Each has its facts module, named after a way of its own, and its catalogue entry.
- **Circuits that aren't built yet.** Adelaide's from 2027 has a lap for motorcycles and another for Supercars: the walls, the gravel and three corners are moved between the two events. OpenStreetMap has neither, so all of each comes with the venue, traced from the South Australian government's "Circuit maps" (docs/data-sources.md): the lap and its 13 m width, the walls, the gravel, the sealed run-off, the pit lane with its wall and building, and the start line. The two maps place the walls differently, and a wall on the one stands in the gravel of the other, so each is a track of its own and not a layout. `providers/venues/adelaide.py` holds what they share, and says what's estimated: what the walls are made of, the debris fences, the pit building's look, and the ground, which is today's. The fact `planned` leaves out the barriers and sand that OpenStreetMap maps there now. `JOINS`' `beside` has the pit lane and the streets that end at the walls, and `gone` the streets inside them and the circuit used up to 2026, which is a track of its own too. The laps come to 4.12 and 4.16 km, against 4.13 published. The map puts the finish line 59 m before the start line; the game has one line for both. Where a job's points fit more than one track on public roads, it's the one they're nearest.
- **The Bend's stadium** is the paved ground that drifting, karts and rallycross share. Nobody publishes how its drift events are laid out, and they needn't follow a lap. So all its roads are sealed and join each other, and the lap goes round the outside, 1.1 km of it, to give the game something to count and its AI something to drive. The widths, the direction and the start line are estimates.
- **Kart tracks** (`providers/venues/karting.py` holds what their facts have in common). OpenStreetMap maps about a hundred in Australia. The ones offered are those whose mapped lap comes to within a few per cent of the length their owners publish, or whose lap is the only one there is, with a name and a direction from a source. A track raced both ways, or whose direction we couldn't find, says so (`either_way`), and the person picks. Their width is Karting Australia's 8 m where no source gives the track's own.
- **The road between walls** (`core/between_walls.py`). OpenStreetMap's line isn't always in the middle of the road, and few circuits say how wide they are. Where a wall or guard rail is mapped close by, the line moves sideways by as little as leaves the usual width and 0.75 m clear of it, and where two walls leave less than that the road takes the middle and is as narrow as they make it. Over the top of Mount Panorama that gives 7.5 to 9.5 m. A road with a `width` of its own keeps it.
- **What's known of the place** is written to `01_route/venue.json`:
  - OpenStreetMap's raceways and service roads within 300 m, each with a role: `circuit`, `pit_lane`, `link` (meets the circuit at both ends), `service` or `raceway`.
  - Its barriers, sand and gravel, and buildings within 300 m, the footpaths near the route and the footbridges over it.
  - The venue's own facts, `providers/venues/w<way id>.py`: things OpenStreetMap doesn't hold, each with its source and licence, and whether it's an estimate.
- **Start line.** The real one where a fact gives it (Baskerville's is measured from theLIST's AerialPhoto2024, CC BY 3.0 AU). The gate stands on it in both directions, even near a bridge or a pit lane: where its end would stand on a pit lane's way out, it reaches on past that, by up to 30 m. It does the same where the pit lane runs past the line, so a lap that ends in the pits counts: without it the game joined that lap to the next (seen at Symmons Plains, 26 Dec 2026). It also says which way the track is raced, as its left end comes first: a lap drawn the other way is turned round (OpenStreetMap has no `oneway` on some tracks, and on no public road). Otherwise the plainest straight beside the middle of the pit lane, or near the first point where there's no pit lane. Symmons Plains' is an estimate: someone who knows the track says it's directly outside the control tower, and OpenStreetMap shows where that stands, just south of the pit garages.
- **Grid.** Two abreast, from the venue's `car_grid`, pole on the side it says. The default is Baskerville's, as painted: 13 rows 15.93 m apart, columns 5.1 m apart, pole on the right. The game takes no more cars than there are pit boxes, so with fewer boxes than spots the grid is cut to match.
- **AI pace.** Where the game's AI needs holding back in one bend, the venue's `ai_paces` give two points on the road, as driven, and a pace, which goes into `ai_hints.ini` as a bend hint does (`ai_line.placed_hints`). A layout gets it only if it passes both points in that order. Only for what our own races show and no rule covers: one bend each at Wanneroo, The Bend's International Circuit, Adelaide International and Wakefield Park's short layout, and two each at Mount Panorama and Oakleigh's kart track. Three more kart tracks have one by a reckoning of the game's cars, not raced: they climb to a crest and tighten just past it, as Oakleigh does (`providers/venues/karting.py`).
- **Width.** OpenStreetMap's `width`, else the venue's, else 10 m (an estimate, between Baskerville's measured 10 m and the 12 m the FIA asks of a new circuit); 8 m for a kart track.
- **Paint.** A white line 0.15 m wide along each edge and none down the middle. It stops where the venue's `edge_gaps` say, for the pit lane's joins, and where another layout's road opens off it, and ends square there.
- **Left out:** kerbs and footpaths, speed signs, guide posts, guard rails found from the ground's slope, street lights, side roads' mouths and their closures, driveways and paddock fences.
- **Surfaces:** `KERB`, `SAND`, `RUNOFF`, `PITLANE`, `PADDOCK` and `ACCESS` (`docs/ac-format.md`), each only where the track has some.

Checked so far: Baskerville Raceway (1,979 m) and Symmons Plains Raceway (2,383 m) build from real data and pass validation. In game (CSP 0.2.11, 23 Dec 2026), 8 AI cars raced 4 laps of each: every lap was counted, none got stuck, and there's no jolt where the lap joins. 26 cars have raced at Symmons Plains. Baskerville's reverse layout has been raced; Symmons Plains' two haven't.

**Banking.** Public roads get at most 7% camber. A race track gets what the elevation data shows, up to 18% (`section.RACE_SUPERELEVATION`): the 2 m LiDAR reads up to 15% in Baskerville's corners and 17% at Symmons Plains' hairpin, always leaning into the bend. Driven on 24 Dec 2026: 8 AI cars finished 2 laps of each track without a crash or a spin, and there was no jolt where the banking starts or ends. That's only for heights in cells of 2 m or finer (`section.RACE_READ_AS_IS_M`). In the 5 m cells that Mount Panorama and other mainland circuits have, the bank beside a hillside road is under both of its edges: read as it was, a fifth of Mount Panorama's lap leant 5 points or more the wrong amount, and up to the 18% limit. So there the banks beside the road are left out and the camber changes slowly, as on any road (`section.not_the_road`, `road_beside`, `steady_camber`). On 1 m heights, which Mount Panorama can have (`docs/data-sources.md`, "NSW's 1 m LiDAR"), the road is read at nine places across, not at its two edges (`section.middle_fall`), so the foot of a wall under one edge doesn't tip it, and the camber changes slowly there too. The crown is read there as well (`section.middle_crown`) and kept at any camber. Mount Panorama's is typically 1.8%, and nearly nothing in some bends, where roads are otherwise given 2.5%. With 2.5%, the half of the road that turns over changed tilt by 8.3 points in 20 m about 3.4 km round; with its own it's 6.9. The survey itself has 11 there, so the build is still gentler than the road. In game (27 Dec 2026, 3 races of 8 cars and 2 laps each on both heights) every car finished, with one wall contact on 1 m heights and five on 5 m. The tilt on the AI's line changes by 7.7 points in 20 m at 3.43 km, just over the 7.5 we allow elsewhere, and left so because the road does more. In 3 of 48 laps a car ran wide at 2.96 km for up to a second, clear of the walls. On 5 m heights none did.

An oval's banking comes from its venue's facts instead (`banking`, `core/banking.py`): so many degrees from one point to another, always down to the inside of the lap, eased between one stretch and the next. Calder Park's Thunderdome has its published 24 degrees in the bends, 4 on the front straight and 6 on the back one. GA's 5 m heights show the bank but smear it into the ground behind the wall, so only the flat just inside the oval is read from them, and the road stands up from there. An oval has no ripple strips by rule. Driven on 28 Dec 2026: 8 AI cars finished 3 laps at 160 to 187 km/h, and none slid down the bank or touched the wall.

**Speedways on 1 m heights** need no such list: the heights show the bank itself, a plane with a kink at the apron and another at the wall. The venue's facts give the steepest banking published (`steep_banks`), and the road leans as the ground does up to that, not only to 18%. It isn't held to changing slowly either: Daytona goes from 3 degrees to 30 in 200 m. Two things need care on a bank. The line is often off the middle of the road, and on 31 degrees a metre to one side is 0.6 m up, so the lap first moves to where a road as wide as this one lies flattest, 4 m to either side at most (`core/on_the_bank.py`). As mapped, Daytona's line climbed and fell two metres through a bend that's level; as moved, 0.4 m. And a road that steep is otherwise taken for a hillside beside the road, with the road looked for at its foot (`profile.road_strip_heights`), so that's left out. Not driven yet (29 Dec 2026). A hollow bank, such as Montlhéry's, gets steeper towards its rim: only its middle is built, flat across, and the venue's own `width` then counts over OpenStreetMap's (`over_osm`).

A circuit whose link goes round such an oval names it in its facts' `ovals`, with its width and banking (`banking.Oval`). The oval is then cut into the ground whole, all the way round, before the link roads are, and they join it at its own height and lean as they do the loop. The link follows the oval's own smooth line and turns on and off it at a radius of 16 m (an estimate). Calder Park's Road and Oval is the one there is: 4.24 km as built, 4.216 as published. The oval's wall opens where the link roads come in. Driven on 28 Dec 2026: 8 AI cars finished 2 laps, and none ran wide on the ramps on to and off the bank (0.66 g at most there, but for one pass at 0.82).

**Ground built up since.** An old lap on public roads may have had earth banked across it after its last race. The venue's `raised_since` give the two ends of each such stretch, and the road goes straight on between them, whatever today's ground does. Longford has two: the town's flood levee of 2007, just after King's Bridge, and today's main road, which crosses the lap on a bank of its own. Its cars took them at about 1 g.

**Heights that aren't the road's.** A survey's ground model leaves out bridges, and sometimes the road over a tunnel with them, or keeps part of a footbridge as ground. Where the builder's own rules for those miss one, the venue's `straight_over` gives the two ends of it in the same way. Dijon's start straight has a hole 4 m deep over its tunnel, and the Nürburgring's a hole of 3 m.

**Verges** climb to a bank beside the road, by at most 25% (the most FIA's Appendix O gives for run-off), and fall away from the road everywhere else (`verge_climb` in `core/mesh.py`). A country road's verge always falls, which leaves a bank beside it as a step.

### Venues looked at and left out

Looked for on 27 December 2026, in OpenStreetMap's data of that week. Each needs better mapping, or a source we haven't found, before it can be offered:

- **The mapped line isn't the lap that was raced.** Newcastle's street circuit comes to 2.3 km against 2.6: its hairpin at Nobbys was laid over a car park. DriveIt NQ (Townsville) is only sketched.
- **Which way it went, or in what order, isn't known to us:** the Homebush street circuit (Sydney), whose roads have changed since, Narrogin, Northam, Albany's town circuit, Geraldton and Bunbury (Western Australia), Leyburn (Queensland), Wirlinga (Albury) and Parramatta Park (Sydney).
- **The lap uses the same road twice,** which the builder can't do: Mount Cotton hillclimb and Legend of the Lakes hillclimb (Mount Gambier).
- **The lap passes over itself on a bridge,** which the builder can't do yet: Highlands Motorsport Park (Cromwell, New Zealand). Nor can it build a lap that crosses itself on the level: Dunsfold's test track (Surrey).
- **Its grid has no room:** Anglesey's Club Circuit joins the pit straight beside the start line.
- **Not mapped as a track in Britain:** the hillclimbs at Wiscombe Park, Doune and Barbon Manor.
- **Not mapped, or its line, start or finish couldn't be confirmed:** the hillclimbs at Mountain View (Grafton), King Edward Park (Newcastle), Queens Domain (Hobart), Prince Henry Drive (Toowoomba), Jacks Hill, Mount Cooperabung and up the Esses at Mount Panorama, and the circuits at Oakburn Park, Ringwood Park, Caversham, Catalina Park, Fairbairn Park and Phillip Island's first road circuit.

Of those offered, the mapped lap is shorter than the published one at Manfeild (2.8 km against 3.03, though it lies on the road the heights show), Luddenham (1.3 km against 1.4), Pheasant Wood (1.4 against 1.6) and Norwell (1.8 against 2.1), and Surfers Paradise lacks the chicanes on its beach straight. In Britain it's shorter at Lydden Hill (1.46 km against 1.61), Mallory Park (2.03 against 2.17), Croft (3.29 against 3.38), Llandow (1.41 against 1.45) and Knockhill (2.04 against 2.09). The page says so beside those that are more than 5% short. Old laps on today's roads come within 5% of their published lengths, which were often rounded: Nuriootpa 4.6 km against 4.8, Middle Ridge 4.4 against 4.2, Victor Harbor 12.8 against 12.55, Southport 9.0 against 9.2.

## Paint and brake boards (`core/race/markings.py`)

Drawn 15 mm over the road, with no surface of its own. The road's edge lines are in its texture (above).

- **Start line:** one plain white line across the road, 0.3 m wide, at each layout's timing gate.
- **Grid:** a box for each of `car_grid`'s spots: a line 2.7 m wide across the front with short returns and a tick in the middle, as at Baskerville. No numbers: none can be seen there. `motorcycle_grid`, where the venue has one, adds the small brackets.
- **Pit entry and exit:** dashes 2 m long and 1 m apart wherever `edge_gaps` stops the edge line.
- **Pit lane:** the two speed limit lines, across all of the lane where the game's pit surface starts and stops, and the lines along it: the venue's `pit_lines`, else one between the fast lane and the working lane. Those along it are 0.1 m wide. Baskerville's own are the two in the middle of the lane, 0.9 m apart, and the edge on the garages' side; its limit lines are by rule, as none can be seen in the photo. The limit lines are 0.3 m, an estimate: in game 0.1 m broke up from about 20 m away, and 0.3 m shows whole from 23 m or more.
- **Brake boards:** white with a black number, 0.6 m square on a post, drawn only, so a car passes through. From `brake_boards`; else, as an estimate, 150, 100 and 50 m before each corner tighter than 80 m radius that follows at least 250 m without a corner, on the outside. We found no published standard for where they stand or their size.
- **Direction:** the boxes and boards are only in the layout driven the way the track is raced, from the `start_line` fact (its ends are the driver's left, then right) or the way's `oneway`. The other layout has the start line and the dashes.

Baskerville's are measured from theLIST's AerialPhoto2024 (CC BY 3.0 AU). The numbers on its two brake boards are our reading: the photo shows the boards but not their faces. Symmons Plains isn't in theLIST's CC BY photos, so all of its paint and boards are by these rules. Seen in game in still pictures (23 Dec 2026), not yet from a moving car.

## Start lights (`core/race/start_lights.py`)
Red start lights that the game lights before a race and puts out at the start.
- Baskerville's stand on a mast on the pit wall, 29 m past the start line, with an arm out over the track. That is measured from theLIST's 2024 aerial photo. Their height is an estimate.
- Anywhere else, and in the reverse direction, they hang from a gantry 20 to 30 m past the line, at least 4.5 m up (Motorsport Australia, *Track Control and Flag Signalling* 2025, 5.1). This is a rule, so it's marked `estimated`. Its posts stand clear of all tarmac and of other items. With room on one side only it's a mast, and with no room there are none.
- The game finds them by name: meshes `KS_START_LIGHT_0` to `KS_START_LIGHT_4`, and `data/startinglights.ini` for the colour. This comes from modders' accounts. In game (23 Dec 2026), the lamps came on before the start and were out within a second of it, on both tracks and in Baskerville's reverse direction. In a replay they stay dark, and why isn't known. Night hasn't been checked.

## Replay cameras (`core/race/cameras.py`)
Each layout gets `data/cameras.ini`, a set of trackside cameras for replays. All of their places are estimates.
- One stands by each corner (corners under 90 m apart share one), with more between them so that they're no more than 260 m apart.
- Of the places it could stand, each takes the one that sees most of its stretch past the ground and the venue's buildings. Trees aren't looked at.
- Their stretches are fractions of the AI line, end to end from 0 to 1. The camera over the start line is written twice, first and last.
- A race track with two ends, such as a hillclimb, gets any road's cameras instead (`docs/ac-format.md`, "Replay cameras").
- The file follows modders' guides. In game (23 Dec 2026), the game found one set for each layout and switched cameras where the file says.

### Adding an item

Add `core/race/<name>.py`, with its name in `race.ORDER`, and any of `patches`, `plan`, `build` and `layout`; the pipeline finds it. The package's notes say what each is given and returns. Records go to `04_mesh/race.json`. Mark a record `estimated` where no source gives it: `ATTRIBUTION.txt` then says the track has estimates. `layout` can also give data files (`Built.data`), written to that layout's `data/` folder.

What the pipeline does with each:

- **`patches`** are cut into the ground first (`core/ground_patches.py`), so a pit lane or a gravel trap is part of the ground, not laid over it. The pieces share every corner with the ground round them, so there's no gap to fall through. The ground eases to a patch's height over 6 m, and the road and its edge never move. A `drive_height` gives a trap whose stones are seen at one height and driven on a little lower. The later of two patches has the ground they share. A patch's texture repeats every `repeat_m`.
- **`Context.tarmac`** then includes the sealed patches (`RUNOFF`, `PITLANE`, `ROAD`), and **`Context.ground`** gives a patch's height. **`Context.road`** is always the road alone.
- **`zones`** and patches keep the ordinary scenery off: a building over one by more than 1 m² is left out, and so are trees and power poles on them. No tree stands between the tarmac and a barrier up to 30 m behind it, nor within 10 m of the tarmac where there's no barrier at all (our estimates: the tree maps show crowns from above and are a few metres out). The scenery stage waits for the mesh stage on a race track for this.
- **`AC_PIT_*` dummies** from `layout` replace the boxes beside the road, and the grid is cut to match if there are fewer. On `PITLANE` ground, validation asks for a `pit_lane.ai` that passes within 15 m of every box.
- **Colliders** named `1WALL_BARRIER_*` and `1WALL_MARSHAL_*` are checked to be unseen, clear of the road and 3 m from every spawn. A footbridge's `maxheight_m` is the clearance its deck is checked against.

### Adding a venue's facts

Mount Panorama, Phillip Island, Winton, Sandown and Sydney Motorsport Park have theirs from OpenStreetMap and published regulations alone: Victoria has no aerial photos we may trace, and those of New South Wales (CC BY) are still to be read. What isn't known there (widths, pole side, what the walls are made of) is a rule's or an estimate, and says so.

Add `providers/venues/w<id>.py`, named for the circuit's OpenStreetMap way, with a `FACTS` dict. Use only sources whose licence allows it: never another person's game track, and never imagery under a NoDerivatives licence.

**Sealed run-off** can come from what OpenStreetMap leaves bare. Where it maps the grass, the gravel and the fences all round a track, as at Silverstone, the bare ground between them and the road is the asphalt run-off. Silverstone's and Donington's `sealed_run_off` are those outlines, cut at the first fence and kept off the pit lanes. That it's asphalt is our reading, and at Donington only the parts beside a corner were kept.

**A pit lane OpenStreetMap hasn't got** can be drawn in the venue's `JOINS`, under `beside`, with its made-up way named in the fact `pit_lane`. Fine heights are enough to place one: with the broad shape of the ground taken away, the pit wall shows as a thin ridge along the main straight, and the banks behind the garages show where the lane runs. Manfeild's and Ruapuna's are read off LINZ's 1 m model this way. Where such a lane leaves and joins the track is an estimate.

## Pit lane

`core/race/pit_lane.py`. The lane is cut into the ground as patches. Its painted lines are drawn with the rest of the paint (above).

- **Where it is:** along the venue's `pit_lane` ways (the facts', else OpenStreetMap's), joined end to end from the track back to the track whatever order they come in. Of several ways through, the lane beside the start line is taken before another one (Sydney Motorsport Park has two), then the cars' exit before the motorcycles' (Phillip Island), then the longest. An "Old Pit Lane" or a disused one is left out (Winton). Beside a pit wall, the facts' `pit_wall` or one OpenStreetMap maps between the lane and the track, the drive line keeps close to the wall, where Motorsport Australia's circuit race regulations put the fast lane. Nothing is built where the ways don't meet.
- **Working lane:** paved areas OpenStreetMap maps as part of the pit lane (Symmons Plains' concrete apron), or the ground between the facts' `pit_wall` and `pit_lane_outer_edge` (Baskerville, measured from theLIST's AerialPhoto2024). With neither, enough to make the whole lane 12 m wide (an estimate).
- **Heights:** the ground's along the lane, smoothed over 8 m, and level across it. A notch at least 0.6 m deep that rises again within 30 m is carried straight over: it's a tunnel's mouth, which heights measured from the air see into (Hampton Downs has one under its first pit boxes).
- **Speed limit:** the ground between the two limit lines is `PITLANE`, and the entry and exit are `ROAD`. The lines stand 10 m past the working lane's ends (an estimate), or at the facts' `pit_limits`. The boards say 40 km/h, Motorsport Australia's limit; the game's own limiter works at 80 km/h.
- **Pit boxes:** one `AC_PIT_<k>` per parked car, at least 7 m apart, up to 26, the first 12 m before the working lane ends so that a car can pull out, none where the lane bends tighter than 60 m. Where one row holds fewer than 26 and the working lane is wide enough for two cars side by side, a second row stands outside it, each car beside a gap. Both tracks take 26: Symmons Plains in one row, Baskerville in two (14 and 12), so its whole painted grid can race. Neither track's own boxes are known.
- **AI line:** `ai/pit_lane.ai` follows the racing line to 25 m before the entry, then the drive line at 40 km/h, and is back on the racing line 70 m past the exit. Where the straight way between them would swing wide of a bend (Cadwell Park's Club Circuit has a hairpin just past the pits), it follows the racing line round and closes on it evenly. On a layout whose own lap misses an end of the lane, as Cadwell Park's Club Circuit does its entry, the way between them is the main lap's road, at 120 km/h at the most. The build fails where the line leaves the tarmac for more than 40 m in one go, or a step is in its way (30 cm in a metre, and 15 cm in 25 cm along a lap). Where another layout's road crosses the lane, as at Rockingham, the lane comes to its height over 20 m.
- **Wall:** a slab 1 m high along `pit_wall`. Its real height isn't known.
- **Direction:** the real one only. A reversed layout gets no pit boxes or AI line from here.
- **Seen in game** (December 2026):
  - Symmons Plains, a race with 26 cars low on fuel: all came in on the same lap, stopped 3 to 11 cm from the middle of their own box, stood 5 to 25 s and raced on. None hit the wall or the garages, or used the lane as a short cut.
  - One car driven in and out at both tracks: no bump at the entry or the exit, and the pit status starts and ends within 5 m of the limit lines.
  - When nearly all leave at once, cars pass through each other in the lane and part of the way down the exit road. The game seems to switch car collisions off there.
  - At Baskerville no AI car left its box in 3 minutes of practice. Nor did any at one of the game's own tracks in the same test, so it isn't this track.
  - Baskerville, a race with 26 cars low on fuel, its boxes in two rows: all came in, stopped within 0.18 m of their box's middle, stood 11 to 30 s and left, the outer row as well as the inner. Outer cars leave through the parked car beside them. On the way in, 20 cars had two wheels on the grass for a moment at the entry.
  - In longer races an AI car can stay in its box for good (26 Dec 2026). At Symmons Plains it happened to cars the game refilled by exactly what they had started with, 10.66 L, in boxes before the start line, with the game's own fuel use too. Those past the line drove off and stopped again every lap. Cars given any other amount left after 12 to 20 s. Imola, one of the game's own tracks, does the same, so it's most likely the game's AI, and moving our boxes to one side of the line didn't cure it.
  - With five cars in that state at once, set up on purpose by a test script, the game's physics froze in 5 of 10 races at Symmons Plains, inside CSP's own code: with the start line, timing gate and pit boxes as they are now, and as they were before. With the game's own fuel use it didn't, in two races. The cause isn't known.
  - Out of the first box at both tracks no wheel leaves the lane.

## Pit buildings

`core/race/pit_buildings.py`.

- **Which:** buildings the facts' `pit_buildings` name as `garages` or `tower`, or whose name in OpenStreetMap says so, within 60 m of the pit lane.
- **Garages:** a roller door every 6 m or so on the walls facing the lane (an estimate: no source gives the number of garages at Symmons Plains). Each door goes down to its own ground, as a long row stands on a slope.
- **Tower:** glazed all round its top storey. Two storeys where no source says (Baskerville's is such an estimate).

## Layouts

`core/race/layouts.py`. A race track can be driven more than one way: Symmons Plains' motorcycles take the bus stop, 122 m that replaces 100 m of the car circuit just after Turn 2. Each way is a layout of the one installed track, picked in the game.

- **Which there are:** the route is the main loop. A raceway in OpenStreetMap with both ends on the loop (role `link`) makes one more layout, with the link driven instead of the piece between its ends; one link is swapped in at a time. Kart tracks beside a circuit for cars, paved areas and disused pieces make none. Each layout is a whole track file, so there are at most four links: those the facts name, then the longest. A link that can't be driven in the loop's direction, or that would leave out the start line, makes none.
- **Links in several pieces** (`pipeline/race_links.py`). A short cut is often mapped as two or three ways end to end, or as a cross road between two links. The raceways are followed from node to node, the way each `oneway` allows and round no sharper than 90 degrees where they meet, and every such road from the loop to the loop is a link too. Queensland Raceway gets its Clubman, Sprint and Switchback circuits this way, and Morgan Park its B and J. Pieces that share no node stay apart: Winton's old short circuit has a 37 m gap in OpenStreetMap. A venue's facts name such a link by its `ways`, in the order they're driven, and `built: False` leaves out one that's no circuit.
- **Links that make no layout.** `other_links: {"built": False}` in a venue's facts leaves out every link its `layouts` don't name: The Bend and the kart tracks have short cuts for laps nobody runs, or none we can name. Their roads are still there: `other_roads`, with a width, seals every raceway no layout drives, where it's more than 2 m off the lap's own line, as ground of the paddock's kind (`core/race/paddock.py`). The painted edge line stops at their mouths. `pit_lane: {"built": False}` leaves out a pit lane that serves another lap.
- **Links that share ground:** it belongs to the one that is a single way in OpenStreetMap, or the longest, so that a road is graded from end to end as one (in game, a 32 m bit left between two other links made a 20 cm dip on Queensland Raceway's National circuit). The others leave and join it at its height with no step. The cones close every stretch a layout doesn't drive, and stand on none that it does.
- **Edge lines:** 0.15 m wide down each side of a link, from the loop's own line to the loop's own line (an estimate: OpenStreetMap doesn't say what's painted). Each layout has its own, so no line crosses the road it drives where links meet, and the loop's line stops where the link's begins.
- **Direction:** as the track is raced. The other way round is added only for a job that asks for both directions.
- **Names, ids and a link's width** come from the venue's facts (`layouts`: `way`, `key`, `name`, `width_m`), else a layout has its link's own name in OpenStreetMap, or a number. An id is at most 11 characters, so that with `_rev` it stays within the 15 that validation allows.
- **The line:** away from its link a layout's stations are the loop's own to the last bit, so its gates and grid stand where the loop's do. Within 25 m of the link it's smoothed from one onto the other. As mapped, Symmons Plains comes out at 2,383 m, and 2,403 m with the bus stop, whose tightest bend is 19 m in radius.
- **The piece not used** (`pieces`): from where its tarmac parts from the layout's to where they meet again. Between there and the link's ends the two share their tarmac.
- **Mouths** (`mouths`): the stretches of the loop's edge that lie on the link's tarmac, where its painted edge line has to stop. The link's tarmac takes in all of the loop that the layout smooths, so its edges part from the loop's little by little and the lines meet with no jog.
- **Cones (an estimate):** nothing we may read records what closes the unused piece, so a row of 0.7 m cones, 1.5 m apart, stands across each end of it. They have no collider and are in that layout's KN5 alone. In game, a car drives through them without slowing.
- **The link's road** is cut into the ground (`patches`). It leaves and joins the loop at the loop's own height and slopes, going to its own over the next 16 m (between two stretches of the loop less than that apart, as at Cadwell Park's Club Hairpin, evenly from one's edge to the other's), and takes no notice of the dip of the verge there: in game, a car went light where the bus stop's first version climbed out of it onto the loop. Along the link the heights are made smoother until no crest or dip away from the loop is tighter than 300 m, or they're as smooth as they may be: where the ground rises to the loop in a few metres, every car went light at Sydney's Druitt layout. Where a link has only a few metres of its own between two others, those are graded again to come nearer each other in height there (Queensland Raceway's Sprint). No open data says how a link leans, and heights in 5 m cells can't show it, so it's a rule: 2.5% down to the inside of its bends, turning over from one bend to the next in about 40 m (the FIA's Appendix O of 2025, 7.5, has 1.5 to 3% across a straight, up to 10% in a bend, and none outwards). It has its own surface, `LINK`: the road's values, but not valid track in a layout that doesn't drive it. So taking the bus stop in the car circuit counts as cutting. The piece of loop it replaces is `BYPASS`, which isn't valid track in the layout with the link, so driving straight on counts too. On a track with several links, taking the wrong one isn't caught in a layout that drives any of them, and the bypassed pieces stay `ROAD`: only the cones mark them.
- **In the game** each layout has its own folder, KN5, AI line, map and lap (`race_track.drives`). "Both directions" adds each layout the other way round (`_rev`). A track with one layout keeps `forward` and `reverse`.
- **On the map page:** a circuit's preview that's a race track names it and lists its layouts (`race_track.layouts_on`, the build's own rule), and the page then picks "The way it's raced only" in place of "Both directions", so the other way round is only built when somebody asks for it. A choice the person has made stays. A job sent straight to the API without `layouts` still gets both. Only the build's own router knows raceways, so with GraphHopper this needs the raceway index (`docs/deploy.md`).

## Footbridges

`core/race/footbridges.py` draws a footbridge over a race track: a level steel deck with framed sides, stairs from a landing at each end, posts, and a board on each side. (A public road's footbridge is `core/rail_and_paths.py`'s: concrete, with ramps.)

- **Where:** OpenStreetMap's bridge ways (`highway=footway`, `path` and so on, `bridge=yes`) crossing over the route. Where the way bends by more than 40° the deck ends, and the legs beyond are its stairs. Baskerville's is way 1030896559 (24 m, its stairs not mapped) and Symmons Plains' is 347401144 (stairs, a 30 m deck and stairs).
- **Height:** no published height was found for either, and the bare-earth elevation data doesn't show a deck. The underside clears the highest tarmac under it, pit lane included, by the venue's own figure, else a signed one, else **4.6 m (estimate)**. The FIA's Appendix O asks for at least 4.5 m under structures over a track, and the validator holds every deck to 4.6 m.
- **Ends:** landings and posts stand 1.5 m or more off any tarmac and 1 m behind a barrier. An end mapped short of that is carried on by up to 6 m, or the bridge is left out with its reason. Posts stand between the ends only where the deck is over 35 m, and never on tarmac.
- **Stairs (estimates):** 175 mm risers, 280 mm treads and a landing every 18 risers, within the National Construction Code's range for public stairs. They follow the venue's facts, else the mapped leg, else the mapped path, else straight on, and turn if that would meet tarmac or a barrier. Stairs whose place is mapped or measured stay there as long as they're 0.5 m off the tarmac.
- **Boards** carry this project's name, never a real sponsor's.
- **Into a pit building:** an end that OpenStreetMap maps inside the pits' building goes in upstairs, with no posts or stairs there, and a building with no mapped storeys is taken to have two (The Bend's garages).
- **In game:** the deck, sides, stairs and boards are visual only (`FOOTBRIDGE_<n>_DECK`, `_STEEL`, `_BOARD`). The posts (`1WALL_PIER_FB<n>`) and the feet of the stairs (`1WALL_ABUT_FB<n>`) are solid.

A venue's facts may hold `footbridges`, one entry per bridge: `way` (OSM id), and any of `clearance_m`, `width_m`, `colour` (`galvanised`, `dark` or `pale`), `board` (false for none) and `stairs` (`end`, "start" or "end" of the way, and a line `lonlat` from the deck to the foot).

## Flag marshal posts (`core/race/marshal_posts.py`)

A small white hut at each flag marshal post, with its number on the side approaching cars see and two fire extinguishers. The huts are solid (`1WALL_MARSHAL_k`). Two made-up marshals stand in each (`MARSHALS_k`), one looking up the track and one down it.

Where they stand comes from the first of these that knows:

1. **The venue's facts** (`marshal_posts`): real places are kept, moved only off the tarmac or by up to 1.5 m out of a barrier as drawn. A fact with `on_road` gives just the corner a post belongs to, so its place is an estimate.
2. **OpenStreetMap's buildings** named "Marshal Point 5.2", "Flag Point" and the like.
3. **A rule**, always an estimate: one inside each corner, then more until none is over 500 m from the next and each sees the next.

| Rule | Value | From |
| --- | --- | --- |
| Spacing | 500 m at most, each in sight of the next | FIA Appendix H (2024), 2.4.2 |
| Behind the first barrier | the hut stands past it | Motorsport Australia 8.25 (2025), 3.1 |
| Sign | 400 x 300 mm, black on white, facing the approach | Motorsport Australia 8.25, 3.3 |
| Number | 0.0 at the start line, 2.0 at turn 2, 2.5 half way to turn 3 | Motorsport Australia 8.25, 3.3 |
| Which side, and 35 m before the corner's tightest place | inside | ours, fitted to Baskerville's huts on theLIST's 2024 aerial photo. Mount Panorama's posts in OpenStreetMap mostly stand outside |
| Marshals' clothes | navy overalls: not a flag's colour | FIA Appendix H, 2.5; the navy is our choice, and so is two to a hut |
| The hut's height, openings and extinguishers | | guesses; its 2.4 m square plan is from the same photo |

The two standards were read as summaries, so check their wording before quoting them.

An estimated post also keeps off the pit lane, service roads and buildings OpenStreetMap has, whether or not they're built. Where the ground under it would fall more than a metre from one corner of the hut to another, it stands on fairly level ground up to 30 m along instead, if there is any.

Seen in game at both tracks (23 Dec 2026): the numbers read the right way round, no hut stands on the road or has anything through it, and Baskerville's post 5 stopped a car at 39 km/h. Whether a number can be read in headlights isn't known, and the marshals were added after that test. Baskerville's seven huts stand where they were measured, but for three that move 0.7 to 1.5 m out of the tyre walls where those are built too. All are clear of the road, and each sees the next over the ground. Symmons Plains' seven are estimates: from 3 to 4 is 614 m and from 4 to 5 is 689 m, over the FIA's 500 m, and 3 doesn't see 4. They're left so because the club that races there numbers only seven points.

**Flags** (`core/marshal_flags.py`). With Custom Shaders Patch, a track Lua script (`extension/marshals.lua`) has the marshal at a post wave:

| Flag | When | Where |
| --- | --- | --- |
| Yellow | a car that has been racing drops under 15 km/h for 3 s, out of the pits | the last post before it |
| Green | with a yellow | the post after the car |
| Blue | in a race, a car a lap up is within 80 m behind | the post the slower car is coming to, within 200 m |

Which flag goes where follows FIA Appendix H, 2.5, again read as a summary. The numbers are ours. A post shows one flag at a time, yellow before green before blue, and keeps yellow and green out for 5 s after the reason has gone. It's for show: the game's own flags, penalties and AI don't change. The flags are turned by up to 25° to face a driver 60 m before the post. Every flag is in the KN5 as six frames of a wave, hidden (`Mesh.visible`), so without the patch there are marshals but no flags. The tests run the script against a stand-in for CSP. **In game** (24 Dec 2026, Baskerville): the script loads without an error, all three colours come out where they should, and none shows at rest or at a race start. The turn towards the driver was added after that. Not checked: the flags at night.

`plan`'s records say where each post's place came from (`from`), whether it is `estimated`, how far it is to the next and whether it sees it.

## Ripple strips

`core/race/ripple_strips.py`: the painted concrete kerbs along the edges of a corner.

**Where they are.** From the venue's facts (`ripple_strips`) where they've been traced. Otherwise from a rule, with each record marked `estimated`:

| | Inside of the corner | Outside, on the way out |
|---|---|---|
| Length | 22 m about the tightest place; 65% of a corner turning 150° or more | 70 m, from 15 m past the tightest place |
| Width | 1.0 m | 1.1 m |
| Painted blocks | 2.5 m | 0.95 m |
| Rise at the back | 50 mm | 25 mm |
| Ends | rise over 2 m | rise over 8 m |
| Colours | red and white | red and white |

A strip on the way out stops 5 m short of the next one on its side. None is put on the way in, nor at a corner the venue's `no_ripple_strips` facts name. Symmons Plains' hairpin is one: someone who knows the track recalls a wall round the outside of the exit and an inside banked too steeply to cut. That's a recollection, not a measurement. A strip is cut where a pit lane or link road meets the road, and one placed by the rule also stops where a barrier mapped in OpenStreetMap stands within 0.5 m of its back. A link road's own corners have the rule's strips too, wherever the link is a road of its own. Where the ground beside the road climbs like a bank (more than 30%), the strip narrows, to 0.4 m at the least, and stops short of it.

**What that rests on.**

- Baskerville Raceway's 13 strips were traced from theLIST's AerialPhoto2024 (CC BY 3.0 AU, © State of Tasmania). They're sky blue and white, 0.8-1.2 m wide as far as the photo shows. Along the road's centreline, inside strips are 14-34 m long, and 82 m at one long corner; those on the way out are 61-86 m. The rule's lengths, positions, widths and blocks come from these, so they're one track's habits, not a standard.
- The FIA's circuit drawing format (2024) names the kerb types: 50 or 100 mm up at the back for the inside, 25 or 50 mm down at the back for exits. A photo can't show height, so **every height here is an estimate**. Exit strips rise instead of sinking, because the verge lies under them.
- Red and white is the usual pair, not a finding about any one track.

**How they drive.** `1KERB_###` is drawn and driven as one mesh with the `KERB` surface, so AC gives its kerb sound and vibration. It starts level at the road's edge, tucked 5 mm under it, and its back, bare concrete, slopes down to the verge at 1 in 5. No face is a step: a street kerb's 150 mm rise at 1 in 4 threw cars, and an inside strip here rises at 1 in 20. The painted blocks aren't ridges in the mesh. The AI line stays inside the road's edge, so AI cars don't aim for the strips.

**In game** (23 Dec 2026, one car at Baskerville). Crossing an inside strip gave -0.18 to +0.25 g at 60 km/h, inside the plain road's own range, and -0.45 to +0.41 g at 100 km/h, with no wheel off the ground. The wheels on it read `KERB` and none counted as off the track. Coming back from the grass over a strip's back is a hard knock: the wheel climbs about 3 cm in one frame, with 16,500 N on it at 60 km/h. That's the `GRASS` surface, whose `SIN_HEIGHT` of 0.03 holds the tyre 3 cm down: at 0 the climb was gone and the load was 8,300 N. The game's own grass has the same value, so it stays.

**Tracing another track.** The photo needs pixels of about 30 cm or finer. At Baskerville, colour alternating along the edge found all 13 strips in both the 2024 photo (about 11 cm) and the 2022 one (about 22 cm). It also gave false runs (5 and 2), and its threshold was set on the same track, so check each run by eye.

## Lips (`core/race/lips.py`)

A lip is the steep edge up to the grass on the inside of a corner, which stops cars cutting it. There's no rule for one: only a venue's `inside_lips` facts make it, each with a place on the corner (`at`) and how far it runs before and after there. Symmons Plains' hairpin has one.

The seal turns up 0.18 m over 0.4 m beside the road's edge. The grass behind it climbs another 0.25 m over 1.6 m, then eases down to the ground. These are estimates: 2 m elevation data can't show an edge this narrow. The seal is run-off, which isn't valid track, and the bank is grass.

## Gravel traps

`core/race/run_off.py`: gravel traps and sealed run-off.

- **Where.** OSM areas tagged `natural=sand` or `shingle`, or with a sand or gravel `surface`, within 30 m of the route's centreline (an estimate; Symmons Plains' furthest is 21 m), and the venue's own `gravel_traps` facts. **A track with neither gets no traps**: Baskerville has one trap among all its bends, so a guess at every corner would mostly be wrong.
- **Symmons Plains:** eight OSM areas. All eight were checked by eye against theLIST's reference photo, which is NC-ND, so nothing was traced from it.
- **Baskerville:** one trap, outside the bend 745 m along OSM's line, 88 m by 26 m. OSM doesn't have it. Its outline is traced from theLIST's AerialPhoto2024 (CC BY 3.0 AU).
- **Trimmed:** 1 m of verge stays beside the tarmac (the FIA's Appendix O, 2025, 7.6: usually 1 to 5 m), traps stop 1 m short of a mapped barrier, and the part of an outline behind a barrier goes. Every corner of an outline is curved over 5 m each way: mapped points joined by straight lines look cut with a ruler.
- **Sealed run-off:** the `sealed_run_off` facts. `to_area` fills the ground between the road and an OSM trap, always as an estimate. Symmons Plains' hairpin has one, because no open source gives its shape. The run-off and the trap behind it are graded as one surface. It leaves the road at the road's own height and slope, rises no more than 10% (the most the FIM's circuit standard gives a run-off), and rounds off into the ground. The ground itself won't do: the road is smoother than it, and the hairpin's edge is 0.5 to 0.8 m below it, so the first version dipped, and the second climbed to a crest at the gravel that threw a car into the air at 55 km/h. Along that car's line at 60 km/h the built heights now give a lift of about 0.1 g at the gravel's edge, where they gave 1.45 g. The bank beyond the trap's valley side is real ground and stays.
- **Height.** The FIM's circuit standard (2024) has gravel 25 cm deep and its top 1 to 2 cm below the track's edge. The drawn top is 2 cm below the ground around it. Wheels in Assetto Corsa never sink into a surface, so the car drives on an unseen one 8 cm lower, reached over 3 m (estimates). Both start level with the ground at the edge, so there's no step.
- **Surfaces:** `SAND` for traps, off the track, and `RUNOFF` for sealed run-off, with the road's grip but off the track. `SAND`'s other values are estimates. The aim is about 0.5 g: UK tests of cars in rounded gravel measured 0.45 to 0.6 g, hardly depending on speed (cited in Arizona DOT report AZ280).
- **Checked:** both circuits build from real data with their traps and pass validation.
- **In game** (23 Dec 2026, one car at Symmons Plains, in neutral, averages down to 5 km/h with the road's own 0.06 g left in):

  | From | `DAMPING=0.10` | `DAMPING=0.15` |
  |---|---|---|
  | 97 km/h | 0.42 g, 90 m | 0.61 g, 62 m |
  | 58 km/h | 0.26 g, 54 m | 0.38 g, 37 m |
  | 29 km/h | 0.15 g, 26 m | 0.22 g, 17 m |

  The slowing grows with speed, where real gravel's hardly does, so no one value gives 0.5 g at every speed. **0.15 is used:** right from high speed, and 0.10 was weak from lower ones. Full throttle in first gear still drives out (29 km/h after 10 s). At both tracks no grass shows through, and wheels look neither on top of the gravel nor sunk in it.
- **The hairpin's run-off** was driven on 24 Dec 2026. At about 50 km/h cars stay on the ground all the way through. At 84 to 89 km/h they lift briefly: 6 cm at the gravel's edge, and 27 cm at the crest before the rail. The tyres and the rail held at every speed tried. **Not yet tried in game:** what AI cars do after going into a trap.

## Paddock and access roads (`core/race/paddock.py`)

- **Where.** OpenStreetMap's service roads and paved areas within 300 m, and what the venue's facts add. A track with none mapped gets none.
- **The facts:** `paved_areas`, each an `outline` and a `surface`, for ground OpenStreetMap has only a line through. `access_roads`, each either a `way` (an OpenStreetMap road whose `width_m` or `surface` it puts right) or a `line` of its own.
- **Width and surface** are OpenStreetMap's. With no width, a road is 3 m a lane, or 4.5 m. With no surface, it takes that of a mapped road or yard it touches, else gravel. Both are estimates, and its record says so. Grass isn't built.
- **Height.** The ground's own, averaged over about 4 m each way, as a made surface has no sharp dips: one 0.25 m deep in the elevation data beside Symmons Plains gave 2.5 g at 43 km/h in game. It comes to the pit lane's or another layout's road over 6 m. Those keep their own shapes, because their patches are cut later.
- **Surfaces:** `PADDOCK` (sealed) has the road's grip, and `ACCESS` (loose) has gravel's. Neither is valid track.
- **Baskerville:** the yard, the workshop's yard, the concrete pad, the gravel by the sheds and the dirt track along the bank are traced from theLIST's AerialPhoto2024 (CC BY 3.0 AU). **Symmons Plains** has OpenStreetMap's only.

## Grandstands and the crowd (`core/race/stands.py`, `core/race/crowd.py`)

**Grandstands** are built only where OpenStreetMap has one (`building=grandstand`, within 120 m of the track), in place of its ordinary building, or where the venue's `stands` facts say a building is one (Las Vegas, Richmond and Pocono). The rows (0.8 m deep, 0.4 m high, as many as its footprint holds and 60 at most) and the roof's height are estimates. Where OpenStreetMap has the stand's height, the rows climb to it: Daytona's to 42.6 m, and [its top row is published as 146 feet up](https://vault.si.com/vault/2016/02/15/brave-new-world), 44.5 m. A roof is built where OpenStreetMap says it's covered. Neither Tasmanian track has one. The six mapped beside Mount Panorama have been built from their footprints and looked at in drawings, not in game: 13 to 19 rows, all facing the road. Sandown's is mapped as an ordinary building named Grandstand, so it stays one.

A stand whose outline fills less than 85% of its box, or whose box lies over the track, bends with it: a speedway's is often one outline up to 1.3 km long. It's built in straight pieces along its front, each at most 60 m long and within a metre of the outline, as lines straight out from the road meet it every 2 m. Each piece is as deep as the outline is there, without the stair towers behind it, and starts 1.5 m behind the track's own barrier. Neighbours share an end. A stand behind another starts where that one ends.

**The crowd** is there only where the job asks for spectators (`"spectators": true`, the build page's tick box, off by default). The figures are the rally spectators' (`docs/ac-format.md`). Where people may stand follows from what's mapped:

- in a grandstand, on the venue's `viewing_areas` (each an `outline`), or within 40 m of a public footpath with no barrier or building between. That's how a spectator bank shows on the map. **A track with none of these gets no crowd;**
- and, but in a stand, behind a barrier as built, 10 m or more from any tarmac, no more than 0.5 m below the road, on a slope under 35%, off the yards and access roads, and clear of trees, bushes and everything built.

Of those places, the ones that see most of the road near them over the ground, barriers and trees are taken first, and more so near the front, by a corner or in a viewing area. Knots of 3 to 9 people stand 9 m or more apart, 240 people at most, and a stand is 30% full, 160 people at most. How many there are and how they gather are our choices, and `ATTRIBUTION.txt` says the crowd is made up. The same crowd is in every layout. Cars pass through it, but it's always behind a barrier.

Baskerville's viewing area is the levelled strip along the bank by the start straight, traced from the 2024 photo. The Hobart Sporting Car Club's history of the track tells of wooden viewing platforms from Longford there. The photo doesn't show any, and someone who knows the track says they're gone, so none are built.

## The rubbered line (`core/race/rubber.py`)

A dark band 3.6 m wide along each layout's AI line, 10 mm over the road and under the paint. It's darkest where the line's speeds ask most of the tyres (braking, cornering and driving out) and faint on the straights. It's drawn only: the grip is the road's, and the game's own `data/groove.ini` adds a session's rubber. The line is worked out from the road and the darkness is our choice, so it's an estimate everywhere.

## Corner names (`core/race/corner_names.py`)

Each layout gets `data/sections.ini`, which gives the corners' names, only where the venue's `corner_names` facts have some: a `name` and a point (`at`) each. A name covers the corner within 60 m of its point, else 40 m each way from it. Baskerville has two (Skyline and Calvins), placed by the flag points a club manual names them at. Symmons Plains has its turn numbers and The Hairpin.

The format is as in the game's own tracks: `[SECTION_0]` and on, each with `IN` and `OUT` (fractions of the lap) and `TEXT`. Not yet seen working in game.

## Barriers (`core/race/barriers.py`)

Guard rail, concrete walls, tyre walls, debris fences and spectator fences.

- **Where they come from**, in order:
  1. The venue's facts: `barriers` (id, `line`, `kind`, `rows`, `backing`), `barrier_kinds` (what an OSM wall is made of, by way id), `debris_fences` (lines along a barrier that carries one) and `roadside_barriers` (round the outside of the corner at `at`, known by how far the face stands from the road's edge and how far along the road it runs). A rail can have `paint`.
  2. OpenStreetMap's `barrier` ways: `wall`, `guard_rail`, `jersey_barrier`, `fence`. Its `material` says what it's made of where it's given (concrete, tyres, metal). A wall nobody describes is drawn as guard rail and marked `estimated`.
  3. A rule, wherever neither has a barrier within 60 m of the tarmac on that side. `barriers_complete` in the facts turns it off.
- **The rule is an estimate:** rail 8 m beyond the tarmac on straights, 25 m outside corners, or about 3 m behind a run-off area (the path the FIM's 2024 circuit standard asks for). Behind a gravel trap it follows the trap's edge and comes back to the road where the trap ends. Where the ground falls 1 m or more within 4 m, it stands at the top of that bank instead, a few metres from the tarmac, or 1 m behind the trap: at Symmons Plains' hairpin a car flew off one in game. Nothing inside corners. Tyres three rows deep stand in front of the rail where cars leaving the road would meet it at 45 degrees or more, taken as the median over 25 m of barrier.
- **Tyres in front of mapped walls (an estimate):** OpenStreetMap maps the walls of most circuits and seldom says where the tyres are. So the same rule puts tyres in front of a mapped rail, or of a wall nobody describes, wherever cars would meet it at 45 degrees or more: three rows, or two or one where there's less room before the tarmac. The rail stays where it's mapped, as their backing. None are added at a venue whose own tyres are mapped or known (Sandown, Baskerville), or to a wall the facts name the make of. Where a layout drives a link road, both rules look along that road too.
- **Street circuits:** the `street_walls` fact has concrete walls with a debris fence stand along both sides of the lap, inside its corners too, `straight_m` from the tarmac and `corner_m` outside a corner, with tyres where cars would meet them head on. Albert Park, Adelaide and Townsville have it: their walls go up for each event, so no map has them. The distances are our estimate. They run on past car parks, paths and a park's own fences, and open only where the pit lane leaves and joins.
- **Why 45 degrees:** FIA Safety Bulletin 41 asks for tyres above 20, but at Baskerville the bare outside rails are mostly met at about 28 degrees and the tyre walls at 52 to 77. It's fitted to that one circuit.
- **Baskerville Raceway:** 22 lines traced by eye from theLIST's AerialPhoto2024 (CC BY 3.0 AU). Positions and rows are read off the photo; heights aren't visible and are the model's.
- **Symmons Plains Raceway:** positions from OpenStreetMap. What each wall is made of comes from news reports matched to the mapped walls, so all of it is `estimated`, as is the length of the debris fence at Turn 2. Nothing is mapped outside the hairpin. White rail stands 1.5 m from the edge round its way out, judged by eye from photos shown by someone who knows the track, and the rule fills in the rest. The rail between the straights is white too.
- **Sizes:** rail 1.05 m (three 0.31 m beams, 4 cm gaps), concrete 1.0 m (estimated), tyres five high at 1.05 m, debris fence 3.5 m (FIA standard 3502-2018), spectator fence 1.8 m (estimated).
- **Ends:** a rail placed by the rule curls away from the track at an open end, on a 4 m radius through 75 degrees (an estimate), so a car meets its side and not a square end. Where a mapped barrier's end is within 6 m, it goes to that instead, so no gap is left. A mapped rail's end within 6 m of the road curls away too, unless another barrier goes on from it. Mapped walls end as mapped.
- **Openings:** a barrier is cut wherever tarmac passes, a pit lane or another layout included. A line mapped up to 3 m over the tarmac's edge is moved off it instead. One that an earlier item builds itself (its record names it as `barrier`) is left to that item.
- **Collision:** one unseen wall round each barrier, `1WALL_BARRIER_*`, smooth along its face and as high as what's drawn. Tyres are as hard as concrete, because soft walls need CSP's extended track physics, which stops the original game from loading the track.
- **Cost:** Baskerville's barriers come to about 95,000 drawn vertices in 30 meshes, most of them tyres; Symmons Plains' to 100,000 in 77. Each stack of tyres is one ten-sided drum.
- **In game** (December 2026): a car slides along rail (met at 93 km/h and 25 degrees, 15% of its speed lost in the first 0.1 s) and along concrete (97 km/h and 12 degrees, 9%), and tyres stop one head-on at 55 km/h on its wheels, with a bounce back. Wire mesh reads as a fine haze from the road. Whole tracks ran at a median of about 120 frames a second; the barriers' own share wasn't measured. Tyres are very dark on their shaded side.
