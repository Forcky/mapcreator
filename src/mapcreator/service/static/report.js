/*
 * Reporting a fault on a finished track: a spot clicked on the map, and one choice from the server's list.
 * Loaded before app.js, which makes one of these and tells it about each job and each click on the map.
 *
 * Nothing is typed, and nothing is sent until the person presses Send.
 */
"use strict";

window.faultReport = ({ api, state, mapElement }) => {
  const $ = (id) => document.getElementById(id);
  const el = {
    section: $("report"),
    open: $("report-open"),
    form: $("report-form"),
    title: $("report-title"),
    prompt: $("report-prompt"),
    spot: $("report-spot"),
    centre: $("report-centre"),
    kind: $("report-kind"),
    check: $("report-check"),
    send: $("report-send"),
    close: $("report-close"),
    status: $("report-status"),
    error: $("report-error"),
  };
  const SOURCE = "report-road";
  const PHONE = window.matchMedia("(max-width: 899px)"); // the map is above the panel, not beside it (style.css)

  let job = null; // the finished track on the page: { id, road }
  let lines = null; // its road, or each of its joined roads, [[lon, lat], ...]
  let at = null; // the spot marked, { lng, lat }
  let marker = null;
  let active = false;
  let sending = false;
  let token = null;
  let widget = null;

  // ----- the track's road on the map -----

  // The race track offered by name that this job's points are, whose lap the page already has.
  function named(points) {
    const same = (a, b) => Math.abs(a.lon - b.lon) < 5e-6 && Math.abs(a.lat - b.lat) < 5e-6;
    return state.tracks.find((t) => t.waypoints.length === points.length && t.waypoints.every((p, i) => same(p, points[i])));
  }

  // The road as the build found it: the lap we have, or a fresh preview, or failing both the points in the job. Joined
  // roads are drawn from the job: its points are close together, and one preview each is a lot to ask.
  async function findLines(road) {
    if (road.joined && road.joined.length) return [road.line, ...road.joined];
    const track = named(road.waypoints);
    if (track) return [track.lap];
    try {
      const body = { waypoints: road.waypoints };
      if (road.circuit) body.circuit = true;
      const preview = await api("/api/route-preview", { body });
      if (preview.coordinates.length > 1) return [preview.coordinates];
    } catch (_) {
      /* no preview just now */
    }
    return [road.line];
  }

  function draw() {
    if (!state.mapReady) return;
    const features = active && lines ? lines.map((line) => (
      { type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: line } })) : [];
    const data = { type: "FeatureCollection", features };
    const source = state.map.getSource(SOURCE);
    if (source) {
      source.setData(data);
      return;
    }
    state.map.addSource(SOURCE, { type: "geojson", data });
    const layout = { "line-join": "round", "line-cap": "round" };
    state.map.addLayer({ id: "report-road-casing", type: "line", source: SOURCE, layout,
      paint: { "line-color": "#ffffff", "line-width": 9 } });
    state.map.addLayer({ id: "report-road", type: "line", source: SOURCE, layout,
      paint: { "line-color": "#1565c0", "line-width": 5 } });
  }

  function showRoad() {
    if (!state.map || !lines) return;
    const lons = lines.flat().map((p) => p[0]);
    const lats = lines.flat().map((p) => p[1]);
    state.map.fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]],
      { padding: 48, maxZoom: 17, duration: 500 });
  }

  // ----- the spot -----

  function mark(lngLat) {
    at = lngLat && lngLat.wrap(); // the map repeats sideways, and a longitude past 180 isn't one
    if (marker) marker.remove();
    marker = null;
    if (at) {
      const node = document.createElement("span");
      node.className = "marker-bend marker-turn";
      node.textContent = "!";
      node.title = "The spot you're reporting";
      marker = new maplibregl.Marker({ element: node, anchor: "center" }).setLngLat(at).addTo(state.map);
    }
    el.prompt.hidden = !active || Boolean(at);
    el.spot.textContent = at ? "The spot is marked with ! on the map. Click again to move it."
      : "Click the spot on the map. Zoom in to place it closely.";
    update();
  }

  // A click on the map while a report is open marks the spot. Returns whether it was one.
  function click(lngLat) {
    if (!active) return false;
    if (sending) return true;
    say("");
    mark(lngLat);
    if (PHONE.matches) el.form.scrollIntoView({ block: "start", behavior: "smooth" });
    return true;
  }

  // ----- the form -----

  function update() {
    const waiting = Boolean(state.config.turnstile_site_key) && !token;
    el.send.disabled = sending || !at || !el.kind.value || waiting;
    el.send.textContent = sending ? "Sending…" : "Send the report";
  }

  function say(message, problem = "") {
    el.status.textContent = message;
    el.status.hidden = !message;
    el.error.textContent = problem;
    el.error.hidden = !problem;
    if (message || problem) (problem ? el.error : el.status).scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  // An anti-robot check of its own: a token is good for one use, and the one above belongs to the build button.
  function loadCheck() {
    if (!state.config.turnstile_site_key || widget !== null || !active) return;
    if (!window.turnstile) {
      setTimeout(loadCheck, 500);
      return;
    }
    const set = (value) => {
      token = value;
      update();
    };
    widget = window.turnstile.render(el.check, {
      sitekey: state.config.turnstile_site_key,
      callback: set,
      "expired-callback": () => set(null),
      "error-callback": () => set(null),
    });
    el.check.hidden = false;
  }

  async function open() {
    const id = job.id;
    active = true;
    el.open.hidden = true;
    el.form.hidden = false;
    mapElement.classList.add("map-report");
    say("");
    mark(null);
    loadCheck();
    el.title.focus({ preventScroll: true });
    // What's needed next: the map on a phone, the whole form beside it on a wider screen.
    if (PHONE.matches) mapElement.scrollIntoView({ block: "start", behavior: "smooth" });
    else el.form.scrollIntoView({ block: "nearest", behavior: "smooth" });
    const found = lines || await findLines(job.road);
    if (!job || job.id !== id) return;
    lines = found;
    if (!active) return;
    draw();
    showRoad();
  }

  function close() {
    if (!active) return;
    active = false;
    mark(null);
    el.form.hidden = true;
    el.open.hidden = false;
    mapElement.classList.remove("map-report");
    draw();
  }

  async function send(event) {
    event.preventDefault();
    if (el.send.disabled) return;
    const id = job.id;
    const body = { kind: el.kind.value, lon: at.lng, lat: at.lat };
    if (state.config.turnstile_site_key) body.turnstile_token = token;
    sending = true;
    say("");
    update();
    try {
      await api(`/api/jobs/${encodeURIComponent(id)}/reports`, { body });
      if (!job || job.id !== id) return;
      const what = el.kind.selectedOptions[0].textContent;
      el.kind.value = "";
      mark(null);
      say(`Thanks, that's sent: “${what}”. If there's another fault, click its spot.`);
    } catch (err) {
      say("", err.message);
    } finally {
      sending = false;
      if (widget !== null) {
        token = null;
        window.turnstile.reset(widget);
      }
      update();
    }
  }

  // ----- what app.js calls -----

  // The job on the page now. Only a finished track can have a fault, and only while the server takes reports.
  function show(status) {
    const ready = Boolean(status) && status.status === "done" && Boolean(status.road) && Boolean(state.config.report_kinds)
      && Boolean(state.map);
    if (!ready || !job || job.id !== status.id) {
      close();
      lines = null;
    }
    job = ready ? { id: status.id, road: status.road } : null;
    el.section.hidden = !ready;
  }

  function offer(kinds) {
    el.kind.append(...kinds.map(({ key, what }) => {
      const option = document.createElement("option");
      option.value = key;
      option.textContent = what;
      return option;
    }));
  }

  el.open.addEventListener("click", open);
  el.close.addEventListener("click", () => {
    close();
    el.open.focus();
  });
  el.centre.addEventListener("click", () => {
    if (state.map) click(state.map.getCenter());
  });
  el.kind.addEventListener("change", update);
  el.form.addEventListener("submit", send);

  return { show, click, offer };
};
