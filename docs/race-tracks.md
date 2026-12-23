# Race tracks

What a purpose-built circuit has beside its road, one module per item in `core/race/`.

## Flag marshal posts (`core/race/marshal_posts.py`)

A small white hut at each flag marshal post, with its number on the side approaching cars see and two fire extinguishers. The huts are solid (`1WALL_MARSHAL_k`). There are no marshals or flags yet.

Where they stand comes from the first of these that knows:

1. **The venue's facts** (`marshal_posts`): real places are kept, and moved only off the tarmac. A fact with `on_road` gives just the corner a post belongs to, so its place is an estimate.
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

`plan`'s records say where each post's place came from (`from`), whether it is `estimated`, how far it is to the next and whether it sees it.
