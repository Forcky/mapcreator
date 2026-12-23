# Race tracks

## Layouts

`core/race/layouts.py`. A race track can be driven more than one way: Symmons Plains' motorcycles take the bus stop, 122 m that replaces 100 m of the car circuit just after Turn 2. Each way is a layout of the one installed track, picked in the game.

- **Which there are:** the route is the main loop. A raceway in OpenStreetMap with both ends on the loop (role `link`) makes one more layout, with the link driven instead of the piece between its ends; one link is swapped in at a time. A link that can't be driven in the loop's direction, or that would leave out the start line, makes none.
- **Direction:** as the track is raced. The other way round is added only for a job that asks for both directions.
- **Names, ids and a link's width** come from the venue's facts (`layouts`: `way`, `key`, `name`, `width_m`). An id is at most 11 characters, so that with `_rev` it stays within the 15 that validation allows.
- **The line:** away from its link a layout's stations are the loop's own to the last bit, so its gates and grid stand where the loop's do. Within 25 m of the link it's smoothed from one onto the other. As mapped, Symmons Plains comes out at 2,383 m, and 2,403 m with the bus stop, whose tightest bend is 19 m in radius.
- **The piece not used** (`pieces`): from where its tarmac parts from the layout's to where they meet again. Between there and the link's ends the two share their tarmac.
- **Cones (an estimate):** nothing we may read records what closes the unused piece, so a row of 0.7 m cones, 1.5 m apart, stands across each end of it. They have no collider and are in that layout's KN5 alone. **To confirm in game.**
