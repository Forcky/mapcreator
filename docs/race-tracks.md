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

## Footbridges

`core/race/footbridges.py` draws a footbridge over a race track: a level steel deck with framed sides, stairs from a landing at each end, posts, and a board on each side. (A public road's footbridge is `core/rail_and_paths.py`'s: concrete, with ramps.)

- **Where:** OpenStreetMap's bridge ways (`highway=footway`, `path` and so on, `bridge=yes`) crossing over the route. Where the way bends by more than 40° the deck ends, and the legs beyond are its stairs. Baskerville's is way 1030896559 (24 m, its stairs not mapped) and Symmons Plains' is 347401144 (stairs, a 30 m deck and stairs).
- **Height:** no published height was found for either, and the bare-earth elevation data doesn't show a deck. The underside clears the highest tarmac under it, pit lane included, by the venue's own figure, else a signed one, else **4.6 m (estimate)**. The FIA's Appendix O asks for at least 4.5 m under structures over a track, and the validator holds every deck to 4.6 m.
- **Ends:** landings and posts stand 1.5 m or more off any tarmac and 1 m behind a barrier. An end mapped short of that is carried on by up to 6 m, or the bridge is left out with its reason. Posts stand between the ends only where the deck is over 35 m, and never on tarmac.
- **Stairs (estimates):** 175 mm risers, 280 mm treads and a landing every 18 risers, within the National Construction Code's range for public stairs. They follow the venue's facts, else the mapped leg, else the mapped path, else straight on, and turn if that would meet tarmac or a barrier. Stairs whose place is mapped or measured stay there as long as they're 0.5 m off the tarmac.
- **Boards** carry this project's name, never a real sponsor's.
- **In game:** the deck, sides, stairs and boards are visual only (`FOOTBRIDGE_<n>_DECK`, `_STEEL`, `_BOARD`). The posts (`1WALL_PIER_FB<n>`) and the feet of the stairs (`1WALL_ABUT_FB<n>`) are solid.

A venue's facts may hold `footbridges`, one entry per bridge: `way` (OSM id), and any of `clearance_m`, `width_m`, `colour` (`galvanised`, `dark` or `pale`), `board` (false for none) and `stairs` (`end`, "start" or "end" of the way, and a line `lonlat` from the deck to the foot).
