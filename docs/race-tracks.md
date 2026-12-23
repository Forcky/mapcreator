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

## Flag marshal posts (`core/race/marshal_posts.py`)

A small white hut at each flag marshal post, with its number on the side approaching cars see and two fire extinguishers. The huts are solid (`1WALL_MARSHAL_k`). There are no marshals or flags yet.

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
| The hut's height, openings and extinguishers | | guesses; its 2.4 m square plan is from the same photo |

The two standards were read as summaries, so check their wording before quoting them.

An estimated post also keeps off the pit lane, service roads and buildings OpenStreetMap has, whether or not they're built.

Checked in builds of both tracks, which pass validation, but **not in game**. Baskerville's seven huts stand where they were measured, but for three that move 0.7 to 1.5 m out of the tyre walls as drawn. All are clear of the road, and each sees the next over the ground. Symmons Plains' seven are estimates: from 3 to 4 is 614 m and from 4 to 5 is 689 m, over the FIA's 500 m, and 3 doesn't see 4. They're left so because the club that races there numbers only seven points.

`plan`'s records say where each post's place came from (`from`), whether it is `estimated`, how far it is to the next and whether it sees it.
