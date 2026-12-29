# Switzerland, Liechtenstein, Austria and Slovenia

For now a road there is built from a job file only, as in Britain (`docs/britain.md`, which says how a country is filled in and what offering one takes). Each country has a file of its own under `regions/`, and `regions/alps.py` holds what they share.

Thirty-one roads were built on 29 Dec 2026 and pass their checks. Nine are passes: the Furka, Susten, Klausen and Tremola in Switzerland, the Grossglockner, Hahntennjoch, Furkajoch and Sölk in Austria, and the Vršič in Slovenia. The others were picked at random: towns, main roads and lanes in all three. Each took 45 s to 3 minutes and 0.7 to 1.5 GB of memory. **None has been driven in the game yet.**

They're the first countries in it that drive on the right. `core/keep_right.py` says how that's built: in a mirror, where cars keep left as in Australia, and turned over at the end.

| | From |
|---|---|
| Heights, Switzerland and Liechtenstein | swisstopo's swissALTI3D, half a metre apart, over all of both |
| Heights, Austria | the national mapping office's laser survey and four states' own, 1 m apart, over all of it |
| Heights, Slovenia | the Environment Agency's laser survey, 1 m apart, over all of it |
| Everything else | as in Britain: OpenStreetMap, ESA WorldCover and Copernicus GLO-30 |

All the heights are read from Mapterhorn's tiles, which have the ground within 0.6 m of its true place. Licences are in `docs/data-sources.md`, "Switzerland, Austria and Slovenia". Coordinates are in WGS 84 / UTM zone 32N (EPSG:32632) for Switzerland and zone 33N (EPSG:32633) for the other two; a road in Austria's far west comes out 0.17% too long for it.

**Which country a road is in** can't be told from a box round each, as islands' can. `regions/borders.py` has their borders, within 120 m, made from OpenStreetMap's by `scripts/make_borders.py`.

## Their rules of the road

`core/road_rules.py` has each country's, with the document each came from: how long and wide lines are, how far drivers must see before the line down the middle is unbroken, marker posts, give way lines, signs, and the colours of zebra crossings and street names: Swiss crossings are yellow, and street names there are white on blue. The speed a driver is taken to do is what the bends allow (`core/centre_lines.driven`), or a pass signed at 80 would have an unbroken line from end to end.

`core/usual_roads.py` has how wide roads are, from the widths OpenStreetMap maps. Swiss ones are the widest: 7, 6.5 and 6 m for main, secondary and minor roads with two lanes. Slovenia's minor roads are 4 to 4.5 m.

## What grows and stands there

`regions/alps.py` has a rough line round the mountains, drawn by eye.

- **In the mountains:** spruce and larch, houses of render, or of dark timber over a rendered ground floor, under low, broad roofs, and from 1,800 m up open land is alpine meadow, with grey scree and rock.
- **Cobbles** are drawn where they're mapped (`core/cobbles.py`), as on the old road up the Gotthard, the Tremola. They drive like asphalt.
- **Outside them:** mixed woods, green fields, and rendered houses under steep tiled roofs.

Shares and shapes are estimates. There's no snow outside the game's own winter, though the high passes are shut under it for half the year.

## Race tracks

Five are in the catalogue by name (`providers/venues/catalogue.py`, `docs/race-tracks.md`), and the page offers each once its country is on: the Red Bull Ring (4.31 km, with the Südschleife and the motorcycles' chicane) and the Salzburgring (4.22 km, with and without its first chicane) in Austria, Lignières (1.27 km, two laps) and Wohlen's kart track (0.81 km) in Switzerland, and Krško's kart track (0.97 km) in Slovenia. Their job files are in `examples/`. All are built and looked over, and none has been driven yet.

## What isn't drawn

- The stone blocks and concrete posts at the edge of old pass roads. They have steel guard rail, or none.
- The open side of an avalanche gallery. It's a closed tunnel here.
