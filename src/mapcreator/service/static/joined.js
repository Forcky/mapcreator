/*
 * Several joined roads in one track: those drawn before the one being drawn now, on the map and in a list.
 * Loaded before app.js, which makes one of these, checks each road with the server and sends them.
 *
 * A road here is { points: [{ lng, lat }, ...], waypoints: [{ lon, lat }, ...], line: [[lon, lat], ...], length_m, name }:
 * its points for drawing it again and for a link, and those the build goes by (`jobWaypoints` in app.js).
 */
"use strict";

window.joinedRoads = ({ state, formatKm, remove }) => {
  const SOURCE = "joined-roads";

  const $ = (id) => document.getElementById(id);
  const el = { panel: $("roads-panel"), list: $("roads"), total: $("roads-total") };

  let roads = [];
  let markers = [];
  let shown = true; // out of sight while a race track or a twisty road is chosen

  // What a road is called in the list: "Huon Road", or by its number alone.
  function called(road, i) {
    return road.name || `Road ${i + 1}`;
  }

  function lengthM() {
    return roads.reduce((sum, road) => sum + road.length_m, 0);
  }

  // ----- the map -----

  function badge(i) {
    const node = document.createElement("span");
    node.className = "road-badge";
    node.textContent = String(i + 1);
    return node;
  }

  // The middle of a line, by distance.
  function middle(line) {
    const at = [0];
    for (let i = 1; i < line.length; i++) at.push(at[i - 1] + Math.hypot(line[i][0] - line[i - 1][0], line[i][1] - line[i - 1][1]));
    return line[at.findIndex((d) => d >= at[at.length - 1] / 2)];
  }

  function draw() {
    if (!state.mapReady) return;
    const data = { type: "FeatureCollection", features: shown ? roads.map((road) => (
      { type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: road.line } })) : [] };
    const source = state.map.getSource(SOURCE);
    if (source) {
      source.setData(data);
    } else {
      state.map.addSource(SOURCE, { type: "geojson", data });
      const layout = { "line-join": "round", "line-cap": "round" };
      // Under the road being drawn, which starts and ends on them.
      state.map.addLayer({ id: "joined-casing", type: "line", source: SOURCE, layout,
        paint: { "line-color": "#ffffff", "line-width": 8 } }, "route-casing");
      state.map.addLayer({ id: "joined-line", type: "line", source: SOURCE, layout,
        paint: { "line-color": "#3949ab", "line-width": 4.5 } }, "route-casing");
    }
    markers.forEach((marker) => marker.remove());
    markers = shown ? roads.map((road, i) => new maplibregl.Marker({ element: badge(i), anchor: "center" })
      .setLngLat(middle(road.line)).addTo(state.map)) : [];
  }

  // ----- the list -----

  function render() {
    el.panel.hidden = roads.length === 0;
    el.list.replaceChildren(...roads.map((road, i) => {
      const item = document.createElement("li");
      item.className = "point";
      const mark = badge(i);
      mark.classList.add("point-badge");
      mark.setAttribute("aria-hidden", "true");
      const name = document.createElement("span");
      name.className = "point-name";
      name.textContent = called(road, i);
      const about = document.createElement("span");
      about.className = "point-coords";
      about.textContent = formatKm(road.length_m);
      const button = document.createElement("button");
      button.type = "button";
      button.className = "button button-small button-quiet";
      button.textContent = "Remove";
      button.setAttribute("aria-label", `Remove road ${i + 1}, ${called(road, i)}`);
      button.addEventListener("click", () => remove(i));
      item.append(mark, name, about, button);
      return item;
    }));
    total(null);
  }

  // How far they go in all and how many there are, with the road being drawn if it can be built: `drawingM` metres long.
  function total(drawingM) {
    const limit = state.config.joined_roads;
    const n = roads.length + (drawingM === null ? 0 : 1);
    el.total.textContent = limit ? `${formatKm(lengthM() + (drawingM || 0))} of ${limit.max_length_km} km, and ` +
      `${n} of ${limit.max_roads} roads${drawingM === null ? "" : `, counting road ${n} below`}.` : "";
  }

  // ----- what app.js calls -----

  function set(next) {
    roads = next;
    render();
    draw();
  }

  function show(visible) {
    shown = visible;
    draw();
  }

  return { all: () => roads, called, lengthM, total, set, show, draw };
};
