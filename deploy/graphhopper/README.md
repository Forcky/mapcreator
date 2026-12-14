# Route-preview router (GraphHopper, car profile)

The map page's route previews come from this. Builds don't use it: the worker routes on its own OSM index, and the page sends points along the preview so both follow the same road.

`mapcreator_car.json` is the whole car model, in place of GraphHopper's built-in `car.json` (custom models only add rules, so `car.json`'s blanket "no `car_access`, no route" couldn't be listed and then relaxed). It routes what the build's own router routes (`providers/osm/graph.py`), so previews and builds agree:

- **Public service roads only** (the maintainer's decision, 11 Dec 2026): `highway=service` with no `service=*` subtype, as the build routes them. GraphHopper 11 has no encoded value that reads the `service` tag (`road_class` reads `highway` alone, and `car_access` and `car_average_speed` treat a driveway as a plain service road, bar `service=emergency_access`), so the custom model can't tell them apart. The routing copy of the extract leaves the others out instead ("Prepare the extract").
- **Access:** what GraphHopper's car profile allows (`car_access`), and also roads and service roads whose first access key a car obeys says `forestry`, `agricultural` or `delivery`. `private` and `no` stay refused, on every class.
- **Tracks of every grade** (phase 2 of the forestry research): GraphHopper's `car_access` refuses tracks graded 4 or 5 (`CarAccessParser`: grade1-3 or none), so on a track the model reads `road_access` instead of `car_access` and refuses only `private` and `no`, as the build does.
- **No `4wd_only=yes`:** no encoded value reads it, so the routing copy of the extract leaves those ways out too.
- **Weights:** tracks and service roads at a fifth of the priority (the build's class factor of 5), residential streets 0.8 and living streets 0.5, so a route between sparse points keeps to the main road and takes a track or service road only where a point is on it.
- **Details for the notes:** `track_type` and `surface` are encoded so the preview can say where a route runs on a soft track, which the build draws as loose dirt.

What it can't match: `permit`, which GraphHopper reads as `private` (`RoadAccess.find`), so the preview refuses a permit road the build would take; a one-way track, which the preview drives either way while the build keeps to its direction, because on a track the model no longer reads `car_access` (which carries the direction); and a forestry road closed to other motor vehicles (`access=forestry` with `motor_vehicle=no`), which the build routes: `road_access` takes the first key, `no`, and no other encoded value keeps `forestry` (`foot_road_access` and `bike_road_access` read it as `yes`), so only a custom tag parser, or an extract with the `no` dropped on those ways, would let the preview through. A gate tagged `access=no` on a road or track still stops the preview (its barrier edge is closed and its `road_access` is `no`), while the build, which reads no node tags, drives through it; private gates are opened in the extract (above) so both drive through them.

## Build the image

```sh
docker build -t mapcreator-router:local deploy/graphhopper
```

## Prepare the extract (before each import)

GraphHopper imports `osm/australia-routing.osm.pbf`: the Geofabrik extract less the ways no route may use and no encoded value can tell apart, service roads with a `service=*` subtype and `4wd_only=yes` ways. With osmium-tool (`apt install osmium-tool`), in `<data dir>/osm`:

```sh
osmium tags-filter -R australia-latest.osm.pbf w/highway=service -o svc.osm.pbf
osmium tags-filter -R svc.osm.pbf w/service -o drop-svc.osm.pbf
osmium tags-filter -R australia-latest.osm.pbf w/4wd_only=yes -o drop-4wd.osm.pbf
osmium merge drop-svc.osm.pbf drop-4wd.osm.pbf -o drop.osm.pbf
osmium removeid australia-latest.osm.pbf -I drop.osm.pbf -o routing-gated.osm.pbf
osmium tags-filter -R routing-gated.osm.pbf n/barrier -o barriers.osm.pbf
python3 open_private_gates.py barriers.osm.pbf open-gates.osc
osmium apply-changes routing-gated.osm.pbf open-gates.osc -o australia-routing.osm.pbf
rm svc.osm.pbf drop-svc.osm.pbf drop-4wd.osm.pbf drop.osm.pbf routing-gated.osm.pbf barriers.osm.pbf open-gates.osc
```

`open_private_gates.py` (beside this file; it needs pyosmium, `apt install python3-pyosmium`) opens the private gates (the maintainer's decision of 14 Dec 2026: a private gate shouldn't block a route). GraphHopper makes each barrier node an edge of its own, closed to cars where the node's first access value is `private` or `permit` or it's `locked=yes`, and that edge's `road_access` is the node's, which the model refuses. The script writes a change taking the access keys and `locked` off each such gate, and osmium applies it. Gates tagged `access=no`, and physical barriers such as bollards, still block.

`tags-filter` matches any one of its expressions, so the two service filters are chained to match ways with both tags; `-R` keeps their nodes out of the drop list, so only the ways go. A route then can't snap to a driveway or car park: a point on one snaps to the nearest road, as before. Importing the unfiltered extract would let previews run up driveways at a fifth of the priority.

## Import a graph (once, then after each extract refresh)

Import on any machine with about 3 GB of RAM free, then copy `graph-car/` to the router host. For Australia this takes over an hour. Changing `config.yml` or `mapcreator_car.json`, or the filter above, means importing again.

```sh
sudo install -d -o 10001 -g 10001 <data dir>     # the image runs as uid 10001 and writes here
docker run --rm -e GH_COMMAND=import -e JAVA_OPTS="-Xmx2600m" --memory 3g \
  -v <data dir>:/data mapcreator-router:local
```

`<data dir>` must contain `osm/australia-routing.osm.pbf` ("Prepare the extract"), readable by uid 10001. The graph is written to `<data dir>/graph-car/`.

GraphHopper refuses to start on a graph imported with other encoded values or another model, so after changing `config.yml` or `mapcreator_car.json` import into a fresh `<data dir>` (or move the old `graph-car/` aside) and swap the new graph in whole. Keep the old one until the new one has answered a preview.

Once the new graph is served, check it the same way every time:
- a route along a graded track, with a point on it, comes back, at a fifth of the priority: `curl -s -XPOST <router>/route -H 'content-type: application/json' -d '{"profile":"car","points":[[<lon>,<lat>],[<lon>,<lat>]],"points_encoded":false,"details":["road_class","road_access","track_type"]}'` shows `track` in `road_class`;
- a route along a grade 4 track, with a point on it, comes back, and `track_type` shows `grade4`;
- a route along a public service road (no `service=*`), with a point on it, comes back, with `service` in `road_class`;
- a point on a driveway, a car park or an `access=private` road snaps to the nearest other road (or answers `PointNotFoundException`);
- a route between two points on a main road stays on it, as before.

## Serve

```sh
docker run -d --read-only -e JAVA_OPTS="-Xmx700m" --memory 1g -v <data dir>:/data mapcreator-router:local
```

The data mount stays writable: GraphHopper keeps a lock file beside the graph. Keep the router on a network only the web app can reach. It needs no internet access and publishes no ports. See `deploy/examples/compose.web.yaml`.
