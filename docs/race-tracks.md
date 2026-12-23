# Race tracks

What a purpose-built circuit has that a public road doesn't. The first section covers the track itself (`pipeline/race_track.py`); each heading after it is one item beside the road, a module of `src/mapcreator/core/race/`.

## The track

- **Which routes are one.** A route with at least half its length on `highway=raceway` in OpenStreetMap. No job field says so: put a circuit's points on the raceway and it's built as a race track. A route may use a raceway whatever its `access` says (a circuit is private ground by nature), but not one for horses, dogs, bicycles or models (`sport`). A pit lane, known by its name, its tags or the venue's facts, costs more to drive than the circuit, so a lap doesn't cut through it.
- **What's known of the place** is written to `01_route/venue.json`:
  - OpenStreetMap's raceways and service roads within 300 m, each with a role: `circuit`, `pit_lane`, `link` (meets the circuit at both ends), `service` or `raceway`.
  - Its barriers, sand and gravel, and buildings within 300 m, and the footbridges over the route.
  - The venue's own facts, `providers/venues/w<way id>.py`: things OpenStreetMap doesn't hold, each with its source and licence, and whether it's an estimate.
- **Start line.** The real one where a fact gives it (Baskerville's is measured from theLIST's AerialPhoto2024, CC BY 3.0 AU). The gate stands on it in both directions, even near a bridge or a pit lane. Otherwise the plainest straight near the first point, as on any circuit. Symmons Plains' current line isn't in any source we may use, so its place is a guess for now.
- **Grid.** Two abreast, from the venue's `car_grid`, pole on the side it says. The default is Baskerville's, as painted: 13 rows 15.93 m apart, columns 5.1 m apart, pole on the right. The game takes no more cars than there are pit boxes, so with fewer boxes than spots the grid is cut to match.
- **Width.** OpenStreetMap's `width`, else the venue's, else 10 m (an estimate, between Baskerville's measured 10 m and the 12 m the FIA asks of a new circuit); 8 m for a kart track.
- **Paint.** A white line 0.15 m wide along each edge and none down the middle. It stops where the venue's `edge_gaps` say, for the pit lane's joins.
- **Left out:** kerbs and footpaths, speed signs, guide posts, guard rails found from the ground's slope, street lights, side roads' mouths and their closures, driveways and paddock fences.
- **Surfaces:** `KERB`, `SAND`, `RUNOFF` and `PITLANE` (`docs/ac-format.md`), each only where the track has some.

Checked so far: Baskerville Raceway (1,979 m) and Symmons Plains Raceway (2,383 m) build from real data and pass validation. In game (CSP 0.2.11, 23 Dec 2026, before the parts below), 8 AI cars raced 4 laps of each: every lap was counted, none got stuck, and there's no jolt where the lap joins. The reverse layouts, a full grid and the parts below haven't been driven yet.

## Paint and brake boards (`core/race/markings.py`)

Drawn 15 mm over the road, with no surface of its own. The road's edge lines are in its texture (above).

- **Start line:** one plain white line across the road, 0.3 m wide, at each layout's timing gate.
- **Grid:** a box for each of `car_grid`'s spots: a line 2.7 m wide across the front with short returns and a tick in the middle, as at Baskerville. No numbers: none can be seen there. `motorcycle_grid`, where the venue has one, adds the small brackets.
- **Pit entry and exit:** dashes 2 m long and 1 m apart wherever `edge_gaps` stops the edge line.
- **Pit lane:** the two speed limit lines, across all of the lane where the game's pit surface starts and stops, and the lines along it: the venue's `pit_lines`, else one between the fast lane and the working lane. All 0.1 m wide. Baskerville's are the two in the middle of the lane, 0.9 m apart, and the edge on the garages' side; its limit lines are by rule, as none can be seen in the photo.
- **Brake boards:** white with a black number, 0.6 m square on a post, drawn only, so a car passes through. From `brake_boards`; else, as an estimate, 150, 100 and 50 m before each corner tighter than 80 m radius that follows at least 250 m without a corner, on the outside. We found no published standard for where they stand or their size.
- **Direction:** the boxes and boards are only in the layout driven the way the track is raced, from the `start_line` fact (its ends are the driver's left, then right) or the way's `oneway`. The other layout has the start line and the dashes.

Baskerville's are measured from theLIST's AerialPhoto2024 (CC BY 3.0 AU). The numbers on its two brake boards are our reading: the photo shows the boards but not their faces. Symmons Plains isn't in theLIST's CC BY photos, so all of its paint and boards are by these rules. Seen in game in still pictures (23 Dec 2026), not yet from a moving car.

### Adding an item

Add `core/race/<name>.py`, with its name in `race.ORDER`, and any of `patches`, `plan`, `build` and `layout`; the pipeline finds it. The package's notes say what each is given and returns. Records go to `04_mesh/race.json`. Mark a record `estimated` where no source gives it: `ATTRIBUTION.txt` then says the track has estimates.

What the pipeline does with each:

- **`patches`** are cut into the ground first (`core/ground_patches.py`), so a pit lane or a gravel trap is part of the ground, not laid over it. The pieces share every corner with the ground round them, so there's no gap to fall through. The ground eases to a patch's height over 6 m, and the road and its edge never move. A `drive_height` gives a trap whose stones are seen at one height and driven on a little lower. The later of two patches has the ground they share. A patch's texture repeats every `repeat_m`.
- **`Context.tarmac`** then includes the sealed patches (`RUNOFF`, `PITLANE`, `ROAD`), and **`Context.ground`** gives a patch's height. **`Context.road`** is always the road alone.
- **`zones`** and patches keep the ordinary scenery off: a building over one by more than 1 m² is left out, and so are trees and power poles on them. The scenery stage waits for the mesh stage on a race track for this.
- **`AC_PIT_*` dummies** from `layout` replace the boxes beside the road, and the grid is cut to match if there are fewer. On `PITLANE` ground, validation asks for a `pit_lane.ai` that passes within 15 m of every box.
- **Colliders** named `1WALL_BARRIER_*` and `1WALL_MARSHAL_*` are checked to be unseen, clear of the road and 3 m from every spawn. A footbridge's `maxheight_m` is the clearance its deck is checked against.

### Adding a venue's facts

Add `providers/venues/w<id>.py`, named for the circuit's OpenStreetMap way, with a `FACTS` dict. Use only sources whose licence allows it: never another person's game track, and never imagery under a NoDerivatives licence.

## Pit lane

`core/race/pit_lane.py`. The lane is cut into the ground as patches. **Nothing here has been tried in game yet.** Its painted lines are drawn with the rest of the paint (above).

- **Where it is:** the venue's `pit_lane` ways, in the facts' order where they give one, else OpenStreetMap's. Beside a mapped `pit_wall` the drive line keeps close to the wall, where Motorsport Australia's circuit race regulations put the fast lane. Nothing is built where the ways don't run from the track back to the track.
- **Working lane:** paved areas OpenStreetMap maps as part of the pit lane (Symmons Plains' concrete apron), or the ground between the facts' `pit_wall` and `pit_lane_outer_edge` (Baskerville, measured from theLIST's AerialPhoto2024). With neither, enough to make the whole lane 12 m wide (an estimate).
- **Speed limit:** the ground between the two limit lines is `PITLANE`, and the entry and exit are `ROAD`. The lines stand 10 m past the working lane's ends (an estimate), or at the facts' `pit_limits`. The boards say 40 km/h, Motorsport Australia's limit; the game's own limiter works at 80 km/h.
- **Pit boxes:** one `AC_PIT_<k>` per parked car, at least 7 m apart, up to 26, the first 12 m before the working lane ends so that a car can pull out, none where the lane bends tighter than 60 m. Symmons Plains takes 26 and Baskerville 14. Neither track's own boxes are known.
- **AI line:** `ai/pit_lane.ai` follows the racing line to 25 m before the entry, then the drive line at 40 km/h, and is back on the racing line 70 m past the exit.
- **Wall:** a slab 1 m high along `pit_wall`. Its real height isn't known.
- **Direction:** the real one only. A reversed layout gets no pit boxes or AI line from here.

## Pit buildings

`core/race/pit_buildings.py`.

- **Which:** buildings the facts' `pit_buildings` name as `garages` or `tower`, or whose name in OpenStreetMap says so, within 60 m of the pit lane.
- **Garages:** a roller door every 6 m or so on the walls facing the lane (an estimate: no source gives the number of garages at Symmons Plains). Each door goes down to its own ground, as a long row stands on a slope.
- **Tower:** glazed all round its top storey. Two storeys where no source says (Baskerville's is such an estimate).

## Layouts

`core/race/layouts.py`. A race track can be driven more than one way: Symmons Plains' motorcycles take the bus stop, 122 m that replaces 100 m of the car circuit just after Turn 2. Each way is a layout of the one installed track, picked in the game.

- **Which there are:** the route is the main loop. A raceway in OpenStreetMap with both ends on the loop (role `link`) makes one more layout, with the link driven instead of the piece between its ends; one link is swapped in at a time. A link that can't be driven in the loop's direction, or that would leave out the start line, makes none.
- **Direction:** as the track is raced. The other way round is added only for a job that asks for both directions.
- **Names, ids and a link's width** come from the venue's facts (`layouts`: `way`, `key`, `name`, `width_m`). An id is at most 11 characters, so that with `_rev` it stays within the 15 that validation allows.
- **The line:** away from its link a layout's stations are the loop's own to the last bit, so its gates and grid stand where the loop's do. Within 25 m of the link it's smoothed from one onto the other. As mapped, Symmons Plains comes out at 2,383 m, and 2,403 m with the bus stop, whose tightest bend is 19 m in radius.
- **The piece not used** (`pieces`): from where its tarmac parts from the layout's to where they meet again. Between there and the link's ends the two share their tarmac.
- **Mouths** (`mouths`): the stretches of the loop's edge that lie on the link's tarmac, where its painted edge line has to stop.
- **Cones (an estimate):** nothing we may read records what closes the unused piece, so a row of 0.7 m cones, 1.5 m apart, stands across each end of it. They have no collider and are in that layout's KN5 alone. **To confirm in game.**
- **The link's road** is cut into the ground (`patches`) with its own surface, `LINK`: the road's values, but not valid track in a layout that doesn't drive it. So taking the bus stop in the car circuit counts as cutting. The piece of loop it replaces is `BYPASS`, which isn't valid track in the layout with the link, so driving straight on counts too. On a track with several links the bypassed pieces stay `ROAD`, and only the cones mark them.
- **In the game** each layout has its own folder, KN5, AI line, map and lap (`race_track.drives`). "Both directions" adds each layout the other way round (`_rev`). A track with one layout keeps `forward` and `reverse`.
