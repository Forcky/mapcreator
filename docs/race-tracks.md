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

Checked in builds of both tracks, which pass validation, but **not in game**. Baskerville's seven huts stand where they were measured, but for three that move 0.7 to 1.5 m out of the tyre walls where those are built too. All are clear of the road, and each sees the next over the ground. Symmons Plains' seven are estimates: from 3 to 4 is 614 m and from 4 to 5 is 689 m, over the FIA's 500 m, and 3 doesn't see 4. They're left so because the club that races there numbers only seven points.

`plan`'s records say where each post's place came from (`from`), whether it is `estimated`, how far it is to the next and whether it sees it.
