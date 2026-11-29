# Route-preview router (GraphHopper, car profile)

The map page's route previews come from this. Builds don't use it: the worker routes on its own OSM index, and the page sends points along the preview so both follow the same road.

`mapcreator_car.json` is the whole car model, in place of GraphHopper's built-in `car.json` (custom models only add rules, so `car.json`'s blanket "no `car_access`, no route" couldn't be listed and then relaxed). It routes what the build's own router routes (`providers/osm/graph.py`), so previews and builds agree:

- **Never `highway=service`.** The build doesn't route on service roads, so neither does the preview.
- **Access:** what GraphHopper's car profile allows (`car_access`), and also roads and tracks whose first access key a car obeys says `forestry`, `agricultural` or `delivery`. `private` and `no` stay refused, on every class.
- **Tracks:** graded 1 to 3 or not graded (`track_type`, the one encoded value this needs beyond GraphHopper's defaults). Grade 4 and 5 are refused.
- **Weights:** tracks at a fifth of the priority (the build's class factor of 5), service roads gone, residential streets 0.8 and living streets 0.5, so a route between sparse points keeps to the main road and takes a track only where a point is on it.

What it can't match, because GraphHopper has no encoded value for it: `4wd_only=yes` (the build refuses it; 179 km in Tasmania), and `permit`, which GraphHopper reads as `private` (`RoadAccess.find`), so the preview refuses a permit road the build would take; and a forestry road closed to other motor vehicles (`access=forestry` with `motor_vehicle=no`), which the build routes: `road_access` takes the first key, `no`, and no other encoded value keeps `forestry` (`foot_road_access` and `bike_road_access` read it as `yes`), so only a custom tag parser, or an extract with the `no` dropped on those ways, would let the preview through. A gate tagged `access=private` on a track's node stops the preview, and the build, which has no node tags for tracks, drives through it.

## Build the image

```sh
docker build -t mapcreator-router:local deploy/graphhopper
```

## Import a graph (once, then after each extract refresh)

Import on any machine with about 3 GB of RAM free, then copy `graph-car/` to the router host. For Australia this takes over an hour. Changing `config.yml` or `mapcreator_car.json` means importing again.

```sh
sudo install -d -o 10001 -g 10001 <data dir>     # the image runs as uid 10001 and writes here
docker run --rm -e GH_COMMAND=import -e JAVA_OPTS="-Xmx2600m" --memory 3g \
  -v <data dir>:/data mapcreator-router:local
```

`<data dir>` must contain `osm/australia-latest.osm.pbf`, readable by uid 10001. The graph is written to `<data dir>/graph-car/`.

GraphHopper refuses to start on a graph imported with other encoded values or another model, so after changing `config.yml` or `mapcreator_car.json` import into a fresh `<data dir>` (or move the old `graph-car/` aside) and swap the new graph in whole. Keep the old one until the new one has answered a preview.

Once the new graph is served, check it the same way every time:
- a route along a graded track, with a point on it, comes back, at a fifth of the priority: `curl -s -XPOST <router>/route -H 'content-type: application/json' -d '{"profile":"car","points":[[<lon>,<lat>],[<lon>,<lat>]],"points_encoded":false,"details":["road_class","road_access","track_type"]}'` shows `track` in `road_class`;
- a point on a `service` road or an `access=private` road snaps to the nearest other road (or answers `PointNotFoundException`);
- a route between two points on a main road stays on it, as before.

## Serve

```sh
docker run -d --read-only -e JAVA_OPTS="-Xmx700m" --memory 1g -v <data dir>:/data mapcreator-router:local
```

The data mount stays writable: GraphHopper keeps a lock file beside the graph. Keep the router on a network only the web app can reach. It needs no internet access and publishes no ports. See `deploy/examples/compose.web.yaml`.
