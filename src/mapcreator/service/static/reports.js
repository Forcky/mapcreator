/*
 * The list of faults people reported, for whoever holds its key (MAPCREATOR_REPORTS_TOKEN on the server).
 *
 * The page itself is empty: everything on it comes from /api/reports, which answers only to the key. The key is kept
 * in this tab until it's closed, never in the address and never in a cookie.
 */
"use strict";

(() => {
  const STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";
  const AUSTRALIA = [[112.5, -44], [154, -10]];
  const KEPT = "reports-key";

  const $ = (id) => document.getElementById(id);
  const el = {
    form: $("key-form"),
    key: $("key"),
    error: $("error"),
    reports: $("reports"),
    week: $("week"),
    weekKinds: $("week-kinds"),
    map: $("map"),
    refresh: $("refresh"),
    empty: $("empty"),
    list: $("list"),
  };

  let key = "";
  let shown = []; // the reports on the page
  let map = null;
  let mapReady = false;

  function keep(value) {
    key = value;
    try {
      if (value) sessionStorage.setItem(KEPT, value);
      else sessionStorage.removeItem(KEPT);
    } catch (_) {
      /* asked for again on a reload, then */
    }
  }

  function kept() {
    try {
      return sessionStorage.getItem(KEPT) || "";
    } catch (_) {
      return "";
    }
  }

  function showError(message) {
    el.error.textContent = message;
    el.error.hidden = !message;
  }

  async function api(path, body) {
    const init = { headers: { Accept: "application/json", Authorization: `Bearer ${key}` } };
    if (body !== undefined) {
      init.method = "POST";
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(body);
    }
    let response;
    try {
      response = await fetch(path, init);
    } catch (_) {
      throw new Error("Couldn't reach the server. Check your connection and try again.");
    }
    if (response.status === 401 || response.status === 403) {
      keep("");
      el.reports.hidden = true;
      el.form.hidden = false;
      throw new Error("That key isn't right.");
    }
    const data = await response.json().catch(() => null);
    if (!response.ok) throw new Error((data && data.detail) || `Something went wrong (error ${response.status}).`);
    return data;
  }

  // ----- the map -----

  function spots() {
    return { type: "FeatureCollection", features: shown.map((r) => (
      { type: "Feature", properties: { id: r.id }, geometry: { type: "Point", coordinates: [r.lon, r.lat] } })) };
  }

  function startMap() {
    if (map || typeof maplibregl === "undefined") return;
    try {
      map = new maplibregl.Map({ container: el.map, style: STYLE_URL, bounds: AUSTRALIA, dragRotate: false,
        attributionControl: { compact: true } });
    } catch (_) {
      return; // no WebGL: the list still works
    }
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    map.on("load", () => {
      map.addSource("reports", { type: "geojson", data: spots() });
      map.addLayer({ id: "reports", type: "circle", source: "reports", paint: { "circle-radius": 8,
        "circle-color": "#b71c1c", "circle-stroke-color": "#ffffff", "circle-stroke-width": 2 } });
      map.on("click", "reports", (event) => choose(event.features[0].properties.id, false));
      mapReady = true;
      drawSpots();
    });
  }

  function drawSpots() {
    if (!mapReady) return;
    map.getSource("reports").setData(spots());
    if (!shown.length) return;
    const lons = shown.map((r) => r.lon);
    const lats = shown.map((r) => r.lat);
    map.fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]],
      { padding: 48, maxZoom: 15 });
  }

  // One report, marked in the list; from the list, the map goes to its spot, and from the map, the list does.
  function choose(id, fromList) {
    for (const item of el.list.children) {
      const chosen = item.dataset.id === String(id);
      item.classList.toggle("chosen", chosen);
      if (chosen && !fromList) item.scrollIntoView({ block: "center", behavior: "smooth" });
    }
    const report = shown.find((r) => r.id === id);
    if (!fromList || !report || !map) return;
    map.flyTo({ center: [report.lon, report.lat], zoom: 17 });
    el.map.scrollIntoView({ block: "center", behavior: "smooth" });
  }

  // ----- the list -----

  function when(iso) {
    return new Date(iso).toLocaleString("en-AU", { day: "numeric", month: "long", hour: "numeric", minute: "2-digit" });
  }

  function button(text, act) {
    const node = document.createElement("button");
    node.type = "button";
    node.className = "button button-small button-quiet";
    node.textContent = text;
    node.addEventListener("click", act);
    return node;
  }

  function link(text, href) {
    const node = document.createElement("a");
    node.href = href;
    node.target = "_blank";
    node.rel = "noopener";
    node.textContent = text;
    return node;
  }

  function item(report) {
    const node = document.createElement("li");
    node.className = "report-item";
    node.dataset.id = String(report.id);
    const what = document.createElement("h3");
    what.className = "report-what";
    what.textContent = report.what;
    const about = document.createElement("p");
    about.className = "report-about";
    about.textContent = [
      report.road ? report.road + (report.ready_made ? " (ready-made track)" : "") : "The track's page has gone",
      ...(typeof report.along_m === "number" ? [`${(report.along_m / 1000).toFixed(1)} km from the start`] : []),
      `sent ${when(report.created_at)}`,
      ...(report.build ? [`built by ${report.build}`] : []),
    ].join(" · ");
    const row = document.createElement("div");
    row.className = "row";
    row.append(
      button("Show on the map", () => choose(report.id, true)),
      ...(report.job_id ? [link("The track's page", `./#job=${encodeURIComponent(report.job_id)}`)] : []),
      link("OpenStreetMap", `https://www.openstreetmap.org/?mlat=${report.lat}&mlon=${report.lon}` +
        `#map=18/${report.lat}/${report.lon}`),
      button(report.closed_at ? "Put back" : "Done", () => setDone(report)),
    );
    node.append(what, about, row);
    return node;
  }

  async function setDone(report) {
    showError("");
    try {
      await api(`/api/reports/${report.id}`, { done: !report.closed_at });
      await load();
    } catch (err) {
      showError(err.message);
    }
  }

  async function load() {
    const done = document.querySelector('input[name="view"]:checked').value === "done";
    const data = await api(`/api/reports${done ? "?done=true" : ""}`);
    const before = JSON.stringify(spots());
    shown = data.reports;
    el.form.hidden = true;
    el.reports.hidden = false;
    el.week.textContent = `${data.new} new in the last 7 days, ${data.open} to look at in all`;
    el.weekKinds.replaceChildren(...data.kinds.map(({ what, count }) => {
      const kind = document.createElement("li");
      kind.textContent = `${what}: ${count}`;
      return kind;
    }));
    el.empty.textContent = done ? "None marked done yet." : "Nothing to look at.";
    el.empty.hidden = shown.length > 0;
    el.list.replaceChildren(...shown.map(item));
    startMap();
    if (JSON.stringify(spots()) !== before) drawSpots();
  }

  async function refresh() {
    showError("");
    try {
      await load();
    } catch (err) {
      showError(err.message);
    }
  }

  el.form.addEventListener("submit", (event) => {
    event.preventDefault();
    keep(el.key.value.trim());
    el.key.value = "";
    refresh();
  });
  el.refresh.addEventListener("click", refresh);
  for (const radio of document.querySelectorAll('input[name="view"]')) radio.addEventListener("change", refresh);
  if (kept()) {
    key = kept();
    refresh();
  }
})();
