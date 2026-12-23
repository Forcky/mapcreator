# Race tracks

## Footbridges

`core/race/footbridges.py` draws a footbridge over a race track: a level steel deck with framed sides, stairs from a landing at each end, posts, and a board on each side. (A public road's footbridge is `core/rail_and_paths.py`'s: concrete, with ramps.)

- **Where:** OpenStreetMap's bridge ways (`highway=footway`, `path` and so on, `bridge=yes`) crossing over the route. Where the way bends by more than 40° the deck ends, and the legs beyond are its stairs. Baskerville's is way 1030896559 (24 m, its stairs not mapped) and Symmons Plains' is 347401144 (stairs, a 30 m deck and stairs).
- **Height:** no published height was found for either, and the bare-earth elevation data doesn't show a deck. The underside clears the highest tarmac under it, pit lane included, by the venue's own figure, else a signed one, else **4.6 m (estimate)**. The FIA's Appendix O asks for at least 4.5 m under structures over a track, and the validator holds every deck to 4.6 m.
- **Ends:** landings and posts stand 1.5 m or more off any tarmac and 1 m behind a barrier. An end mapped short of that is carried on by up to 6 m, or the bridge is left out with its reason. Posts stand between the ends only where the deck is over 35 m, and never on tarmac.
- **Stairs (estimates):** 175 mm risers, 280 mm treads and a landing every 18 risers, within the National Construction Code's range for public stairs. They follow the venue's facts, else the mapped leg, else the mapped path, else straight on, and turn if that would meet tarmac or a barrier.
- **Boards** carry this project's name, never a real sponsor's.
- **In game:** the deck, sides, stairs and boards are visual only (`FOOTBRIDGE_<n>_DECK`, `_STEEL`, `_BOARD`). The posts (`1WALL_PIER_FB<n>`) and the feet of the stairs (`1WALL_ABUT_FB<n>`) are solid.

A venue's facts may hold `footbridges`, one entry per bridge: `way` (OSM id), and any of `clearance_m`, `width_m`, `colour` (`galvanised`, `dark` or `pale`), `board` (false for none) and `stairs` (`end`, "start" or "end" of the way, and a line `xy` from the deck to the foot).
