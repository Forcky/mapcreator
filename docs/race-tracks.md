# Race tracks

What a purpose-built circuit has that a public road doesn't. Each item is one module in `src/mapcreator/core/race/`.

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

A strip on the way out stops 5 m short of the next one on its side. None is put on the way in. A strip is cut where a pit lane or link road meets the road.

**What that rests on.**

- Baskerville Raceway's 13 strips were traced from theLIST's AerialPhoto2024 (CC BY 3.0 AU, © State of Tasmania). They're sky blue and white, 0.8-1.2 m wide as far as the photo shows. Inside strips are 14-34 m long, and 82 m at the longest corner; those on the way out are 61-86 m. The rule's lengths, positions, widths and blocks come from these, so they're one track's habits, not a standard.
- The FIA's circuit drawing format (2024) names the kerb types: 50 or 100 mm up at the back for the inside, 25 or 50 mm down at the back for exits. A photo can't show height, so **every height here is an estimate**. Exit strips rise instead of sinking, because the verge lies under them.
- Red and white is the usual pair, not a finding about any one track.

**How they drive.** `1KERB_###` is drawn and driven as one mesh with the `KERB` surface, so AC gives its kerb sound and vibration. It starts level at the road's edge, tucked 5 mm under it, and its back slopes down to the verge at about 1 in 5. No face is a step: a street kerb's 150 mm rise at 1 in 4 threw cars, and an inside strip here rises at 1 in 20. The painted blocks aren't ridges in the mesh. **To confirm in game.** The AI line stays inside the road's edge, so AI cars don't aim for the strips.

**Tracing another track.** The photo needs pixels of about 30 cm or finer. At Baskerville, colour alternating along the edge found all 13 strips in both the 2024 photo (about 11 cm) and the 2022 one (about 22 cm). It also gave false runs (5 and 2), and its threshold was set on the same track, so check each run by eye.
