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

## Layouts

`core/race/layouts.py`. A race track can be driven more than one way: Symmons Plains' motorcycles take the bus stop, 122 m that replaces 100 m of the car circuit just after Turn 2. Each way is a layout of the one installed track, picked in the game.

- **Which there are:** the route is the main loop. A raceway in OpenStreetMap with both ends on the loop (role `link`) makes one more layout, with the link driven instead of the piece between its ends; one link is swapped in at a time. A link that can't be driven in the loop's direction, or that would leave out the start line, makes none.
- **Direction:** as the track is raced. The other way round is added only for a job that asks for both directions.
- **Names, ids and a link's width** come from the venue's facts (`layouts`: `way`, `key`, `name`, `width_m`). An id is at most 11 characters, so that with `_rev` it stays within the 15 that validation allows.
- **The line:** away from its link a layout's stations are the loop's own to the last bit, so its gates and grid stand where the loop's do. Within 25 m of the link it's smoothed from one onto the other. As mapped, Symmons Plains comes out at 2,383 m, and 2,403 m with the bus stop, whose tightest bend is 19 m in radius.
- **The piece not used** (`pieces`): from where its tarmac parts from the layout's to where they meet again. Between there and the link's ends the two share their tarmac.
- **Mouths** (`mouths`): the stretches of the loop's edge that lie on the link's tarmac, where its painted edge line has to stop.
- **Cones (an estimate):** nothing we may read records what closes the unused piece, so a row of 0.7 m cones, 1.5 m apart, stands across each end of it. They have no collider and are in that layout's KN5 alone. **To confirm in game.**

The pipeline builds the main loop alone for now: its stages don't go through the layouts yet.
