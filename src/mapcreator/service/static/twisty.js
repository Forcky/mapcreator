/*
 * The map of twisty roads: every road in the countries we build that turns enough to be worth driving. Click one and
 * its points go on the map, ready to build. Loaded before app.js, which makes one of these.
 *
 * The roads are plain files on this site (`COUNTRIES`, written by scripts/make_twisty_roads.py), fetched when the map of
 * them is first opened, and only those of countries the service offers. A road's score is the degrees it turns in its bends in each kilometre.
 */
"use strict";

const twistyFile = (() => {
  // How twisty, the twistiest first: what the key and the lists call it.
  const LEVELS = [
    { least: 300, name: "Very twisty", about: "a bend every 150 m or so" },
    { least: 200, name: "Twisty", about: "every 250 m or so" },
    { least: 0, name: "Winding", about: "every 300 m or so" },
  ];
  const STATES = { NSW: "New South Wales", VIC: "Victoria", QLD: "Queensland", TAS: "Tasmania", SA: "South Australia",
    WA: "Western Australia", ACT: "Australian Capital Territory", NT: "Northern Territory", NZ: "New Zealand" };
  const COUNTRIES = [
    { name: "Australia", box: [[112.5, -44], [154, -10]], file: "vendor/osm-twisty/roads.json" },
    { name: "New Zealand", box: [[166.2, -47.4], [178.7, -34.3]], file: "vendor/osm-twisty/roads.json" },
    { name: "Britain", box: [[-8.7, 49.8], [1.8, 60.9]], file: "vendor/osm-twisty-gb/roads.json" },
    { name: "Germany", box: [[5.8, 47.2], [15.1, 55.1]], file: "vendor/osm-twisty-de/roads.json" },
  ];

  function inside([[west, south], [east, north]], lon, lat) {
    return lon >= west && lon <= east && lat >= south && lat <= north;
  }

  // The countries that a region of the service's (its box is [west, south, east, north]) is in.
  function offered(boxes) {
    return COUNTRIES.filter(({ box }) => boxes.some(([w, s, e, n]) => inside(box, (w + e) / 2, (s + n) / 2)));
  }

  // The one of them a spot on the map is in, or else the nearest to it.
  function nearest(countries, lon, lat) {
    const away = ({ box: [[w, s], [e, n]] }) => Math.hypot(Math.max(w - lon, 0, lon - e), Math.max(s - lat, 0, lat - n));
    return countries.reduce((best, country) => (away(country) < away(best) ? country : best));
  }

  // Whole numbers of a small part of a degree, the first point in full and then steps, as [[lon, lat], ...].
  function readLine(numbers, perDegree) {
    const line = [];
    let lon = 0;
    let lat = 0;
    for (let i = 0; i < numbers.length; i += 2) {
      lon += numbers[i];
      lat += numbers[i + 1];
      line.push([lon / perDegree, lat / perDegree]);
    }
    return line;
  }

  // The same rule as `words` in names.js.
  function words(text) {
    return text.normalize("NFKD").replace(/[\u0300-\u036f'’‘`]/g, "").toLowerCase().match(/[a-z0-9]+/g) || [];
  }

  // The rows of one or more files, the twistiest first, as the page uses them.
  function read(...files) {
    const rows = files.flatMap((data) => data.roads);
    if (files.length > 1) rows.sort((a, b) => b[2] - a[2]);
    return rows.map(([name, where, score, bends, km, wholeKm, points, line], i) => {
      const states = where.split(" ").map((word) => STATES[word] || "").join(" ");
      return { i, name, where, score, bends, km, wholeKm, points: readLine(points, 1e5), line: readLine(line, 1e4),
        level: LEVELS.findIndex((level) => score >= level.least), words: words(`${name} ${where} ${states}`) };
    });
  }

  // The roads with every word typed in their name, place or state.
  function find(roads, text) {
    const typed = words(text);
    return roads.filter((road) => typed.every((word) => road.words.some((w) => w.startsWith(word))));
  }

  function formatKm(km) {
    return `${km.toFixed(1)}\u00a0km`;
  }

  // A road in one line: "Montville QLD · 8.0 km · 41 bends".
  function about(road) {
    return `${road.where} · ${formatKm(road.km)} · ${road.bends}\u00a0bends`;
  }

  return { LEVELS, offered, nearest, read, find, formatKm, about };
})();

if (typeof module !== "undefined") module.exports = twistyFile; // for tests/test_make_twisty_roads.py

/*
 * The map and list of them on the page. `choose(road)` puts a road's points on the map; `listItem` makes a row of a list.
 */
if (typeof window !== "undefined") window.twistyRoads = ({ state, listItem, choose }) => {
  const DOTS_TO = 9.5; // zoomed in further than this a road is its line alone
  const LINES_FROM = 7;
  const NEAR_PX = 9; // a click this near a road is on it
  const SHOWN = 50;
  const ONE_PLACE = 8; // zoomed in this far, someone has a place in mind: the map stays there
  const TOUCH = window.matchMedia("(hover: none)"); // a finger has nothing to hover with
  // One hue, darker the twistier: LEVELS from last to first.
  const COLOURS = ["#a98be0", "#7640c4", "#35127d"];

  const $ = (id) => document.getElementById(id);
  const el = {
    map: $("map"),
    panel: $("twisty-panel"),
    title: $("twisty-title"),
    countries: $("twisty-countries"),
    search: $("twisty-search"),
    status: $("twisty-status"),
    list: $("twisty-list"),
    key: $("twisty-key"),
  };

  let roads = null; // those in the places the service offers, the twistiest first
  let loading = null;
  let active = false;
  let view = null; // the map as it was when a road was chosen, for the way back
  let popup = null;

  // ----- the files -----

  function countries() {
    return twistyFile.offered(state.config.regions.map((region) => region.bbox));
  }

  function load() {
    if (!loading) {
      loading = (async () => {
        const files = await Promise.all([...new Set(countries().map((country) => country.file))].map(async (file) => {
          const response = await fetch(file);
          if (!response.ok) throw new Error(`${file}: ${response.status}`);
          return response.json();
        }));
        const boxes = state.config.regions.map((region) => region.bbox);
        roads = twistyFile.read(...files).filter((road) => road.points.every(([lon, lat]) => (
          boxes.some(([west, south, east, north]) => lon >= west && lon <= east && lat >= south && lat <= north))));
      })();
      loading.catch(() => { loading = null; });
    }
    return loading;
  }

  // ----- the map -----

  function byLevel(values) {
    const steps = twistyFile.LEVELS.slice(0, -1).reverse().flatMap((level, i) => [level.least, values[i + 1]]);
    return ["step", ["get", "score"], values[0], ...steps];
  }

  function middle(line) {
    return line[Math.floor(line.length / 2)];
  }

  function addLayers() {
    const map = state.map;
    const feature = (road, type, coordinates) => (
      { type: "Feature", properties: { i: road.i, score: road.score }, geometry: { type, coordinates } });
    const collection = (features) => ({ type: "geojson", data: { type: "FeatureCollection", features } });
    map.addSource("twisty-lines", collection(roads.map((road) => feature(road, "LineString", road.line))));
    map.addSource("twisty-dots", collection(roads.map((road) => feature(road, "Point", middle(road.line)))));
    const layout = { "line-join": "round", "line-cap": "round", "line-sort-key": ["get", "score"] };
    const wider = (low, high) => ["interpolate", ["linear"], ["zoom"], LINES_FROM, low, 12, high];
    map.addLayer({ id: "twisty-casing", type: "line", source: "twisty-lines", minzoom: LINES_FROM, layout,
      paint: { "line-color": "#ffffff", "line-width": wider(4, 9) } });
    map.addLayer({ id: "twisty-lines", type: "line", source: "twisty-lines", minzoom: LINES_FROM, layout,
      paint: { "line-color": byLevel(COLOURS), "line-width": wider(2.5, 5.5) } });
    map.addLayer({ id: "twisty-dots", type: "circle", source: "twisty-dots", maxzoom: DOTS_TO,
      layout: { "circle-sort-key": ["get", "score"] },
      paint: { "circle-color": byLevel(COLOURS), "circle-stroke-color": "#ffffff", "circle-stroke-width": 1,
        "circle-radius": ["interpolate", ["linear"], ["zoom"], 3, byLevel([3, 4, 5]), 8, byLevel([5, 6.5, 8])] } });
  }

  function draw() {
    if (!state.mapReady || !roads) return;
    if (!state.map.getSource("twisty-lines")) addLayers();
    for (const id of ["twisty-casing", "twisty-lines", "twisty-dots"]) {
      state.map.setLayoutProperty(id, "visibility", active ? "visible" : "none");
    }
  }

  // The roads at a spot on the map's canvas, the nearest first.
  function at(point) {
    if (!active || !state.map.getSource("twisty-lines")) return [];
    const box = [[point.x - NEAR_PX, point.y - NEAR_PX], [point.x + NEAR_PX, point.y + NEAR_PX]];
    const drawn = state.map.queryRenderedFeatures(box, { layers: ["twisty-dots", "twisty-lines"] });
    const near = new Map();
    for (const feature of drawn) {
      const road = roads.find((r) => r.i === feature.properties.i);
      const line = feature.layer.id === "twisty-dots" ? [middle(road.line)] : road.line;
      const d = distance(point, line.map((p) => state.map.project(p)));
      if (!near.has(road) || d < near.get(road)) near.set(road, d);
    }
    return [...near].sort((a, b) => a[1] - b[1]).map(([road]) => road);
  }

  // From a spot to a line, both on the canvas.
  function distance(point, line) {
    let best = Math.hypot(line[0].x - point.x, line[0].y - point.y);
    for (let i = 1; i < line.length; i++) {
      const dx = line[i].x - line[i - 1].x;
      const dy = line[i].y - line[i - 1].y;
      const along = ((point.x - line[i - 1].x) * dx + (point.y - line[i - 1].y) * dy) / (dx * dx + dy * dy || 1);
      const f = Math.min(1, Math.max(0, along));
      best = Math.min(best, Math.hypot(line[i - 1].x + f * dx - point.x, line[i - 1].y + f * dy - point.y));
    }
    return best;
  }

  function bounds(some) {
    const all = some.flatMap((road) => road.line);
    const [lons, lats] = [all.map((p) => p[0]), all.map((p) => p[1])];
    return [[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]];
  }

  // A click on the map: the road there, or a closer look where there are several. Returns whether it was for us.
  function click(event) {
    if (!active) return false;
    const found = at(event.point);
    if (!found.length) return true;
    const closer = state.map.cameraForBounds(bounds(found), { padding: 60, maxZoom: 12 });
    if (found.length > 1 && closer && closer.zoom > state.map.getZoom() + 0.5) state.map.easeTo(closer);
    else pick(found[0]);
    return true;
  }

  function hover(event) {
    if (!active || TOUCH.matches) return;
    const [road] = at(event.point);
    state.map.getCanvas().style.cursor = road ? "pointer" : "";
    if (!road) {
      forget();
      return;
    }
    if (!popup) {
      popup = new maplibregl.Popup({ closeButton: false, closeOnClick: false, offset: 12, className: "twisty-popup" });
    }
    const words = document.createElement("div");
    for (const [part, text] of [["name", road.name], ["about", twistyFile.about(road)]]) {
      const line = document.createElement("span");
      line.className = `track-item-${part}`;
      line.textContent = text;
      words.append(line);
    }
    popup.setLngLat(event.lngLat).setDOMContent(words).addTo(state.map);
  }

  function forget() {
    if (popup) popup.remove();
  }

  // ----- the list -----

  function onTheMap() {
    const seen = state.map.getBounds();
    return roads.filter((road) => {
      const [[west, south], [east, north]] = bounds([road]);
      return west <= seen.getEast() && east >= seen.getWest() && south <= seen.getNorth() && north >= seen.getSouth();
    });
  }

  function render() {
    if (!active || !roads) return;
    const typed = el.search.value.trim() !== "";
    const found = typed ? twistyFile.find(roads, el.search.value) : onTheMap();
    el.list.replaceChildren(...found.slice(0, SHOWN).map((road) => {
      const item = listItem(road.name, twistyFile.about(road), () => pick(road));
      const dot = document.createElement("span");
      dot.className = `twisty-dot twisty-dot-${road.level}`;
      dot.title = twistyFile.LEVELS[road.level].name;
      dot.setAttribute("role", "img");
      dot.setAttribute("aria-label", dot.title);
      item.firstChild.classList.add("twisty-item");
      item.firstChild.prepend(dot);
      return item;
    }));
    const n = found.length;
    const roadsText = `${n.toLocaleString("en-AU")} road${n === 1 ? "" : "s"}`;
    if (!n) {
      el.status.textContent = typed ? "None of these roads has that name or place."
        : "None on this part of the map. Move it or zoom out.";
    } else {
      el.status.textContent = `${roadsText} ${typed ? "found" : "on the map"}, the twistiest first.` +
        (n > SHOWN ? ` These are the first ${SHOWN}: ${typed ? "type more" : "zoom in"} to see the others.` : "");
    }
  }

  // ----- opening, choosing and closing -----

  function pick(road) {
    view = { center: state.map.getCenter(), zoom: state.map.getZoom() };
    choose(road);
  }

  function showCountry(country, animate) {
    state.map.fitBounds(country.box, { padding: 16, animate });
  }

  function countryButtons() {
    const all = countries();
    el.countries.hidden = all.length < 2;
    el.countries.replaceChildren(...all.map((country) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "button button-small button-quiet";
      button.textContent = `Show ${country.name}`;
      button.addEventListener("click", () => showCountry(country, true));
      return button;
    }));
  }

  // Show the roads. `again` goes back to the map as it was when one was chosen.
  async function open(again) {
    active = true;
    el.panel.hidden = false;
    el.map.classList.add("map-twisty");
    countryButtons();
    if (again && view) state.map.jumpTo(view);
    el.status.textContent = "Fetching the roads…";
    try {
      await load();
    } catch (_) {
      if (active) el.status.textContent = "The list of roads isn't loading right now. Reload the page to try again.";
      return;
    }
    if (!active) return;
    draw();
    if (!(again && view) && (state.map.getZoom() < ONE_PLACE || !onTheMap().length)) {
      const { lng, lat } = state.map.getCenter();
      showCountry(twistyFile.nearest(countries(), lng, lat), false);
    }
    render();
  }

  function close() {
    if (!active) return;
    active = false;
    el.panel.hidden = true;
    el.map.classList.remove("map-twisty");
    state.map.getCanvas().style.cursor = "";
    forget();
    draw();
  }

  // Wire it up, once there's a map.
  function offer() {
    el.key.replaceChildren(...twistyFile.LEVELS.map((level, i) => {
      const item = document.createElement("li");
      const dot = document.createElement("span");
      dot.className = `twisty-dot twisty-dot-${i}`;
      const name = document.createElement("strong");
      name.textContent = level.name;
      item.append(dot, name, `: ${level.about}`);
      return item;
    }));
    el.search.addEventListener("input", render);
    el.search.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      const buttons = el.list.querySelectorAll("button");
      if (buttons.length === 1) buttons[0].click();
    });
    state.map.on("moveend", render);
    state.map.on("mousemove", hover);
    state.map.on("mouseout", forget);
  }

  return { open, close, click, draw, offer, focus: () => el.title.focus({ preventScroll: true }) };
};
