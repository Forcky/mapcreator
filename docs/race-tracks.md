# Race tracks

What a purpose-built circuit has beside its road. Each item is one module in `src/mapcreator/core/race/`.

## Gravel traps

`core/race/run_off.py`: gravel traps and sealed run-off.

- **Where.** OSM areas tagged `natural=sand` or `shingle`, or with a sand or gravel `surface`, within 30 m of the route's centreline (an estimate; Symmons Plains' furthest is 21 m), and the venue's own `gravel_traps` facts. **A track with neither gets no traps**: Baskerville has one trap among all its bends, so a guess at every corner would mostly be wrong.
- **Symmons Plains:** eight OSM areas. All eight were checked by eye against theLIST's reference photo, which is NC-ND, so nothing was traced from it.
- **Baskerville:** one trap, outside the bend 745 m along OSM's line, 88 m by 26 m. OSM doesn't have it. Its outline is traced from theLIST's AerialPhoto2024 (CC BY 3.0 AU).
- **Trimmed:** 1 m of verge stays beside the tarmac (the FIA's Appendix O, 2025, 7.6: usually 1 to 5 m), traps stop 1 m short of a mapped barrier, and the part of an outline behind a barrier goes.
- **Sealed run-off:** the `sealed_run_off` facts. `to_area` fills the ground between the road and an OSM trap, always as an estimate. Symmons Plains' hairpin has one, because no open source gives its shape.
- **Height.** The FIM's circuit standard (2024) has gravel 25 cm deep and its top 1 to 2 cm below the track's edge. The drawn top is 2 cm below the ground around it. Wheels in Assetto Corsa never sink into a surface, so the car drives on an unseen one 8 cm lower, reached over 3 m (estimates). Both start level with the ground at the edge, so there's no step.
- **Surfaces:** `SAND` for traps, off the track, and `RUNOFF` for sealed run-off, with the road's grip but off the track. `SAND`'s values are **estimates to tune in game**. The aim is about 0.5 g: UK tests of cars in rounded gravel measured 0.45 to 0.6 g, hardly depending on speed (cited in Arizona DOT report AZ280).
- **Not done yet:** nothing here has been driven in game.
