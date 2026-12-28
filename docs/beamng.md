# BeamNG.drive: a trial

`scripts/beamng_level.py` turns a finished track into a level for a second game, BeamNG.drive. It's a trial of one road, to
judge whether a second game is worth building for. No build runs it, the website doesn't offer it, and an ordinary track is
the same to the byte with or without it.

```
mapcreator build examples/grasstree_hill_south.json
python scripts/beamng_level.py WORK_FOLDER OUT_FOLDER
```

`OUT_FOLDER/<name>.zip` goes in the `mods` folder of the game's user folder, as it is. The script then checks the level's
files against each other (`core/beamng/check.py`) and says what it found.

**It opens in the game** (version 0.41, 28 December 2026). The files follow the game's public documentation. What that leaves
open was settled by reading how the levels that come with the game are written, and by trying it.

## What it's made from

The writer reads what the mesh, scenery and track stages left in the work folder (`core/scene.py`), so the road, the houses
and the trees are the ones the Assetto Corsa track has.

| Part | In the level |
|---|---|
| Ground | One terrain with a height every metre. Within 40 m of the road it's the track's own ground, with its cuttings and banks; past 90 m it's the height data; between, one gives way to the other. |
| Road, verges, kerbs, footpaths, guard rails, houses | The track's own meshes, as Collada shapes in 500 m squares. A car feels them. |
| Guide posts, signs, fences, letterboxes, wires | The same, but a car drives through them. |
| Trees | Our own tree models with their three levels of detail, as the game's forest. The trunk is solid. They don't sway yet. |
| Grass | Our own grass pieces, coloured from the ground they grow on, as the game's ground cover. |
| Side roads | OpenStreetMap's roads in the terrain's square, drawn on the ground. A car can turn off and drive on: nothing is closed. |
| Traffic | The route and the side roads carry lanes, for the game's own traffic. Cars keep left. |
| Water | The track's ponds as a shiny surface. It has no depth yet: a car doesn't float or get wet. |
| Far hills | The track's far ground outside the terrain, out to 40 km. |

Left out: the closures and tape across side roads, the police cars, the invisible walls, the street lights and the rally
boards.

## Size

The terrain is a square with a power of two posts a side. With a post every metre the largest is 4096 m across, so a road
fits when it spans under about 4 km from corner to corner of the map. A longer one gets a post every second metre
(`ground.fitting`), which is coarser beside the road; the road itself is a mesh and stays as fine.

The road and its verges lie over the terrain, which is sunk under them (`ground.heights`): 3 cm at the first post in from
their edge, then 15 cm, then 30 cm. The first post outside is never higher than the verge would be there, carried on that far;
otherwise a bank that rises straight from the verge comes up through it in a jagged line. Measured on Grasstree Hill Road at
480,000 points, the ground comes through the road nowhere, and through the verges at one point in 10,000. In the game, the first
thing a wheel meets is within 7 mm of the road's height.

The verges are a mesh, where the game grows no grass, so their picture is tinted towards the ground beside them.

## Licences

- **The game's terms** let players make levels and share them free of charge. They don't allow the game's own files to be
  passed on. A level from here has none: every shape and texture is ours. It only names things the game has, such as its
  ground models (`ASPHALT`, `GRASS`).
- **The name** is used to say which game a level is for. We don't use its logo, and `ATTRIBUTION.txt` says we have nothing to
  do with its maker.
- **OpenStreetMap:** `centreline.geojson` and `side_roads.geojson` go with every level under the ODbL.

## The formats, and where they're from

From [documentation.beamng.com](https://documentation.beamng.com/), read in December 2026. What's marked † isn't there: it's
how the game's own levels do it.

- **Axes:** z is up and y is north, in metres. `core.beamng.from_ac` turns our axes; it's a rotation, so triangles keep their
  winding.
- **`theTerrain.ter`, version 9:** a byte of version, four of size, the heights (two bytes a post), the layers (one byte a
  post), then the materials' names, each after its length in one byte †. The first row is the south edge. A height in metres
  is the stored one times `maxHeight` over 65,536.
- **`main/.../items.level.json`:** one JSON object a line. A `SimGroup` loads the folder of its name.
- **Materials:** version 1.5. A terrain material needs all fifteen of its pictures, and each must have exactly the size the
  level's texture set gives.
- **Collada:** `base00/start01`, then meshes whose names end in the height in pixels they're drawn from. `Colmesh-1` is felt
  and not seen. An empty `bb_autobillboard<pixels>` in `base00`, before `start01`, asks for the far picture of a tree †.
- **`rotationMatrix`** goes column by column: where the object's own x, y and z axes point, one after the other †. A car's front
  is its start's own -y †.
- **`GroundCover`:** a list of `Types`, one object a kind of plant †.
- **`collisionType`:** `Visible Mesh Final` for a shape a car feels as it's drawn †. `groundType` in a mesh's material says how it
  feels under a tyre †.
- **`TimeOfDay`** needs `"enableStartTimeFallBack": false`; without it the game takes a quarter of a day off the start time †.
- **`region`** in `info.json` is one of the game's own (`asiaPacific`): it picks the cars for its traffic by it †.
- **`subSurface`** on a material (not in its `Stages`) lets light through grass and leaves. Without it they're nearly black
  against the sun †.

## What the game showed

- The starts face along the road, in the left lane, with the car standing on it.
- The game's own driver took all 7.3 km without leaving the road or stopping, at 61 km/h on average.
- Five of the game's traffic cars drove the route and its side road, and kept left.
- 42 to 50 frames a second at 2560 × 1440 with a graphics card at the least the game asks for (6 GB). Ten times the grass cost at
  most 7% of that.

Still to do: trees don't sway, water has no depth, the sky has no clouds, and a tuft here and there grows at a paved edge.
