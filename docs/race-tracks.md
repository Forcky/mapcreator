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

## Barriers (`core/race/barriers.py`)

Guard rail, concrete walls, tyre walls, debris fences and spectator fences.

- **Where they come from**, in order:
  1. The venue's facts: `barriers` (id, `line`, `kind`, `rows`, `backing`), `barrier_kinds` (what an OSM wall is made of, by way id) and `debris_fences` (lines along a barrier that carries one).
  2. OpenStreetMap's `barrier` ways: `wall`, `guard_rail`, `jersey_barrier`, `fence`. A wall nobody describes is drawn as guard rail and marked `estimated`.
  3. A rule, wherever neither has a barrier within 60 m of the tarmac on that side. `barriers_complete` in the facts turns it off.
- **The rule is an estimate:** rail 8 m beyond the tarmac on straights, 25 m outside corners, or about 3 m behind a run-off area (the path the FIM's 2024 circuit standard asks for). Nothing inside corners. Tyres three rows deep stand in front of the rail where cars leaving the road would meet it at 45 degrees or more, taken as the median over 25 m of barrier.
- **Why 45 degrees:** FIA Safety Bulletin 41 asks for tyres above 20, but at Baskerville the bare outside rails are mostly met at about 28 degrees and the tyre walls at 52 to 77. It's fitted to that one circuit.
- **Baskerville Raceway:** 22 lines traced by eye from theLIST's AerialPhoto2024 (CC BY 3.0 AU). Positions and rows are read off the photo; heights aren't visible and are the model's.
- **Symmons Plains Raceway:** positions from OpenStreetMap. What each wall is made of comes from news reports matched to the mapped walls, so all of it is `estimated`, as is the length of the debris fence at Turn 2. Nothing is mapped outside the hairpin, so the rule fills that in.
- **Sizes:** rail 1.05 m (three 0.31 m beams, 4 cm gaps), concrete 1.0 m (estimated), tyres five high at 1.05 m, debris fence 3.5 m (FIA standard 3502-2018), spectator fence 1.8 m (estimated).
- **Openings:** a barrier is cut wherever tarmac passes, a pit lane or another layout included. A line mapped up to 3 m over the tarmac's edge is moved off it instead. One that an earlier item builds itself (its record names it as `barrier`) is left to that item.
- **Collision:** one unseen wall round each barrier, `1WALL_BARRIER_*`, smooth along its face and as high as what's drawn. Tyres are as hard as concrete, because soft walls need CSP's extended track physics, which stops the original game from loading the track.
- **Cost:** Baskerville's barriers come to about 95,000 drawn vertices in 30 meshes, most of them tyres; Symmons Plains' to 100,000 in 77. Each stack of tyres is one ten-sided drum.
- **Not yet seen in game:** the look, sliding along a wall, wire mesh at a distance, and the frame rate.
