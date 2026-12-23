# Race tracks

What a purpose-built circuit has beside its tarmac, one heading per module of `core/race`.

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
- **Cost:** Baskerville's barriers come to about 89,000 drawn vertices in 29 meshes, 60,000 of them tyres (counted on flat ground). Each stack of tyres is one ten-sided drum.
- **Not yet seen in game:** the look, sliding along a wall, wire mesh at a distance, and the frame rate.
