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

A strip on the way out stops 5 m short of the next one on its side. None is put on the way in. A strip is cut where a pit lane or link road meets the road, and one placed by the rule also stops where a barrier mapped in OpenStreetMap stands within 0.5 m of its back.

**What that rests on.**

- Baskerville Raceway's 13 strips were traced from theLIST's AerialPhoto2024 (CC BY 3.0 AU, © State of Tasmania). They're sky blue and white, 0.8-1.2 m wide as far as the photo shows. Along the road's centreline, inside strips are 14-34 m long, and 82 m at one long corner; those on the way out are 61-86 m. The rule's lengths, positions, widths and blocks come from these, so they're one track's habits, not a standard.
- The FIA's circuit drawing format (2024) names the kerb types: 50 or 100 mm up at the back for the inside, 25 or 50 mm down at the back for exits. A photo can't show height, so **every height here is an estimate**. Exit strips rise instead of sinking, because the verge lies under them.
- Red and white is the usual pair, not a finding about any one track.

**How they drive.** `1KERB_###` is drawn and driven as one mesh with the `KERB` surface, so AC gives its kerb sound and vibration. It starts level at the road's edge, tucked 5 mm under it, and its back, bare concrete, slopes down to the verge at 1 in 5. No face is a step: a street kerb's 150 mm rise at 1 in 4 threw cars, and an inside strip here rises at 1 in 20. At Symmons Plains' hairpin the ground itself falls away within 2 m of the inside edge, and the back there is up to 1 in 1.8. The painted blocks aren't ridges in the mesh. **To confirm in game.** The AI line stays inside the road's edge, so AI cars don't aim for the strips.

**Tracing another track.** The photo needs pixels of about 30 cm or finer. At Baskerville, colour alternating along the edge found all 13 strips in both the 2024 photo (about 11 cm) and the 2022 one (about 22 cm). It also gave false runs (5 and 2), and its threshold was set on the same track, so check each run by eye.
