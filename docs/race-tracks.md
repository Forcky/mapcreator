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

## Paint and brake boards (`core/race/markings.py`)

Drawn 15 mm over the road, with no surface of its own. The road's edge lines are in its texture (above).

- **Start line:** one plain white line across the road, 0.3 m wide, at each layout's timing gate.
- **Grid:** a box for each of `car_grid`'s spots: a line 2.7 m wide across the front with short returns and a tick in the middle, as at Baskerville. No numbers: none can be seen there. `motorcycle_grid`, where the venue has one, adds the small brackets.
- **Pit entry and exit:** dashes 2 m long and 1 m apart wherever `edge_gaps` stops the edge line.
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
- The file follows modders' guides. In game (23 Dec 2026), the game found one set for each layout and switched cameras where the file says.

### Adding an item

Add `core/race/<name>.py`, with its name in `race.ORDER`, and any of `patches`, `plan`, `build` and `layout`; the pipeline finds it. The package's notes say what each is given and returns. Records go to `04_mesh/race.json`. `patches` isn't called yet. `layout` can also give data files (`Built.data`), written to that layout's `data/` folder.

### Adding a venue's facts

Add `providers/venues/w<id>.py`, named for the circuit's OpenStreetMap way, with a `FACTS` dict. Use only sources whose licence allows it: never another person's game track, and never imagery under a NoDerivatives licence.
