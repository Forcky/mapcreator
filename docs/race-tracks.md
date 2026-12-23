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

Checked so far: Baskerville Raceway (1,979 m) and Symmons Plains Raceway (2,383 m) build from real data and pass validation. **Not yet driven in game.**

### Adding an item

Add `core/race/<name>.py`, with its name in `race.ORDER`, and any of `patches`, `plan`, `build` and `layout`; the pipeline finds it. The package's notes say what each is given and returns. Records go to `04_mesh/race.json`. `patches` isn't called yet.

### Adding a venue's facts

Add `providers/venues/w<id>.py`, named for the circuit's OpenStreetMap way, with a `FACTS` dict. Use only sources whose licence allows it: never another person's game track, and never imagery under a NoDerivatives licence.

## Pit lane

`core/race/pit_lane.py`. **The pit lane's ground isn't built yet** (`patches` isn't called), and nothing here has been tried in game.

- **Where it is:** the venue's `pit_lane` ways, in the facts' order where they give one, else OpenStreetMap's. Beside a mapped `pit_wall` the drive line keeps close to the wall, where Motorsport Australia's circuit race regulations put the fast lane. Nothing is built where the ways don't run from the track back to the track.
- **Working lane:** paved areas OpenStreetMap maps as part of the pit lane (Symmons Plains' concrete apron), or the ground between the facts' `pit_wall` and `pit_lane_outer_edge` (Baskerville, measured from theLIST's AerialPhoto2024). With neither, enough to make the whole lane 12 m wide (an estimate).
- **Speed limit:** the ground between the two limit lines is `PITLANE`, and the entry and exit are `ROAD`. The lines stand 10 m past the working lane's ends (an estimate), or at the facts' `pit_limits`. The boards say 40 km/h, Motorsport Australia's limit; the game's own limiter works at 80 km/h.
- **Pit boxes:** one `AC_PIT_<k>` per parked car, at least 7 m apart, up to 26, none where the lane bends tighter than 60 m. Symmons Plains takes 26 and Baskerville 15. Neither track's own boxes are known.
- **AI line:** `ai/pit_lane.ai` follows the racing line to 25 m before the entry, then the drive line at 40 km/h, and is back on the racing line 70 m past the exit.
- **Wall:** a slab 1 m high along `pit_wall`. Its real height isn't known.
- **Direction:** the real one only. A reversed layout gets no pit boxes or AI line from here.

## Pit buildings

`core/race/pit_buildings.py`.

- **Which:** buildings the facts' `pit_buildings` name as `garages` or `tower`, or whose name in OpenStreetMap says so, within 60 m of the pit lane.
- **Garages:** a roller door every 6 m or so on the walls facing the lane (an estimate: no source gives the number of garages at Symmons Plains).
- **Tower:** glazed all round its top storey. Two storeys where no source says (Baskerville's is such an estimate).
