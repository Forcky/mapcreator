/*
 * mapcreator map page.
 *
 * Runs under a strict content security policy: no inline script or style,
 * so everything is wired up here and styled by class from style.css. Text
 * from the API is only ever set with textContent, never parsed as HTML.
 */
"use strict";

(() => {
  const STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";
  const THELIST_TOPO_TILES =
    "https://services.thelist.tas.gov.au/arcgis/rest/services/Basemaps/Topographic/MapServer/tile/{z}/{y}/{x}";
  const THELIST_TOPO_ATTRIBUTION = "Topographic Basemap from theLIST © State of Tasmania, CC BY 3.0 AU";
  const TASMANIA = [[143.8, -43.7], [148.5, -39.5]];
  const TURNSTILE_SCRIPT = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
  const PREVIEW_DELAY_MS = 400;
  const POLL_MS = 5000;
  const JOB_HASH = /^#job=([A-Za-z0-9_-]{16,64})$/;
  const TRACK_HASH = /^#track=([a-z0-9-]{1,40})$/; // a race track by name, for links to it
  const RACE_HASH = "#race-tracks"; // the list of them
  const TWISTY_HASH = "#twisty-roads"; // the map of them
  // A road's points, for sending to someone: each one's latitude and longitude, all in a row. Only digits, dots, commas
  // and minus signs, so that no chat app cuts the link short.
  const ROUTE_HASH = /^#(road|circuit)=([-0-9.,]{1,900})$/;
  const ROUTE_ADDRESS = /^#(roads?|circuit)=/;
  const ROADS_HASH = /^#roads=([-0-9.,]{1,6000})$/; // several joined roads, two commas between them
  const PLACE_DELAY_MS = 150;
  const PLACES_SHOWN = 30;
  const LOCAL_ZOOM = 9; // zoomed in this far, what's on the map comes first in a search
  const AUSTRALIA = [[112.5, -44], [154, -10]];
  const ON_TRACK_M = 40; // a point this near a race track's lap was meant for it
  // What each build stage does, in words (the API reports the stage's name, number and count).
  const STAGE_TEXT = {
    route: "finding the road",
    profile: "measuring the hills",
    section: "shaping the road surface",
    mesh: "building the road and terrain",
    scenery: "placing trees and buildings",
    track: "packaging the track",
    validate: "checking the track",
  };

  // A drawn point this close to where a build found the problem is the one to move: it gets a ring.
  const PROBLEM_POINT_M = 30;
  // Failures that say nothing about the road (ours, or unknown): the same road can be sent again.
  const RETRYABLE = new Set(["internal", null, undefined]);

  const $ = (id) => document.getElementById(id);
  const el = {
    map: $("map"),
    mapError: $("map-error"),
    addCentre: $("add-centre"),
    topo: $("topo-toggle"),
    circuit: $("circuit-toggle"),
    circuitHint: $("circuit-hint"),
    circuitChoice: $("circuit-choice"),
    examplesLink: $("examples-link"),
    circuitInvite: $("circuit-invite"),
    humps: $("humps-toggle"),
    humpsChoice: $("humps-choice"),
    lighter: $("lighter-toggle"),
    lighterChoice: $("lighter-choice"),
    gameChoice: $("game-choice"),
    joinedLayouts: $("joined-layouts"),
    joinedBeamng: $("joined-beamng"),
    beamngHint: $("beamng-hint"),
    seasonChoice: $("season-choice"),
    beamngInstall: $("beamng-install"),
    acInstall: $("ac-install"),
    acByHand: $("ac-by-hand"),
    spectators: $("spectators-toggle"),
    spectatorsChoice: $("spectators-choice"),
    forwardLabel: $("forward-label"),
    reverseLabel: $("reverse-label"),
    modeChoice: $("mode-choice"),
    mapTools: $("map-tools"),
    roadPanel: $("road-panel"),
    racePanel: $("race-panel"),
    pointsPanel: $("points-panel"),
    twistyOpen: $("twisty-open"),
    twistyClose: $("twisty-close"),
    twistyCard: $("twisty-card"),
    twistyName: $("twisty-name"),
    twistyPlace: $("twisty-place"),
    twistyAbout: $("twisty-about"),
    twistyBuild: $("twisty-build"),
    twistyChange: $("twisty-change"),
    drawHelp: $("draw-help"),
    placeFinder: $("place-finder"),
    placeSearch: $("place-search"),
    placeStatus: $("place-status"),
    placeList: $("place-list"),
    share: $("share"),
    shareCopy: $("share-copy"),
    shareLink: $("share-link"),
    shareStatus: $("share-status"),
    trackPicker: $("track-picker"),
    trackSearch: $("track-search"),
    trackList: $("track-list"),
    trackNone: $("track-none"),
    trackOther: $("track-other"),
    trackByHand: $("track-by-hand"),
    trackCard: $("track-card"),
    trackTitle: $("track-title"),
    trackPlace: $("track-place"),
    trackLap: $("track-lap"),
    trackLapLabel: $("track-lap-label"),
    trackLayouts: $("track-layouts"),
    trackNote: $("track-note"),
    trackChange: $("track-change"),
    knownTrack: $("known-track"),
    knownTrackText: $("known-track-text"),
    knownTrackButton: $("known-track-button"),
    layoutsLegend: $("layouts-legend"),
    layoutsChoice: $("layouts-choice"),
    joinedNote: $("joined-note"),
    join: $("join"),
    joinAdd: $("join-add"),
    joinHint: $("join-hint"),
    joinBack: $("join-back"),
    pointsTitle: $("points-title"),
    widthChoice: $("width-choice"),
    signalsChoice: $("signals-choice"),
    points: $("points"),
    pointsEmpty: $("points-empty"),
    clear: $("clear-points"),
    routeInfo: $("route-info"),
    form: $("job-form"),
    trackName: $("track-name"),
    trackId: $("track-id"),
    turnstile: $("turnstile"),
    submit: $("submit"),
    job: $("job"),
    jobStatus: $("job-status"),
    builderOffline: $("builder-offline"),
    summary: $("job-summary"),
    download: $("download"),
    downloadLink: $("download-link"),
    contentManagerLink: $("cm-link"),
    roadsAppLink: $("roads-app-link"),
    roadsAppNote: $("roads-app-note"),
    override: $("override"),
    overrideButton: $("override-button"),
    bendNote: $("bend-note"),
    problem: $("problem"),
    problemTitle: $("problem-title"),
    problemFix: $("problem-fix"),
    problemWhere: $("problem-where"),
    problemMessage: $("problem-message"),
    error: $("error"),
  };

  const state = {
    config: { max_waypoints: 25, max_length_km: 64, turnstile_site_key: null },
    map: null,
    mapReady: false,
    tracks: [], // the race tracks offered by name, as /api/race-tracks lists them
    race: false, // choosing a race track by name, rather than drawing a road; the road's points are kept meanwhile
    track: null, // the race track chosen
    looking: false, // at the map of twisty roads; the road's points are kept meanwhile, too
    twisty: null, // the road chosen from it
    loadingRoads: null, // the drawing of several from a link, or again without one of them, while it goes on
    placeTimer: null,
    placeSeq: 0,
    placeMarker: null, // the name on the map of the road or place found by it
    points: [], // { lng, lat, marker, node }
    route: null, // [[lon, lat], ...] of the latest preview
    routeName: null, // the road most of it is on
    routeM: 0, // its length
    routeUsable: false, // the preview found a route within the length limit, or the preview service is down
    previewTimer: null,
    previewSeq: 0,
    previewAbort: null,
    turnstileToken: null,
    turnstileWidget: null,
    submitting: false,
    jobId: null,
    pollTimer: null,
    retryJob: null, // the job that builds a failed road anyway, when the build offers it
    bendMarker: null, // where a failed build's problem is (a bend, a point, a turn)
    sentPoints: null, // the drawn points of the road last sent, as pointsKey() gave them
    refusedPoints: null, // the drawn points of a road the build refused as drawn: sending them again is pointless
    raceTrack: null, // the latest preview's note on a race track, null on any other road
    layoutsPicked: false, // the person has chosen which directions to build
    turnMarker: null, // where the previewed route goes back over its own road
    fallbackId: "track_" + randomSuffix(6),
  };
  const report = window.faultReport({ api, state, mapElement: el.map }); // faults on a finished track (report.js)
  const twisty = window.twistyRoads({ state, listItem, choose: chooseTwisty }); // the map of twisty roads (twisty.js)
  const joined = window.joinedRoads({ state, formatKm, remove: removeRoad }); // the roads drawn before this one (joined.js)

  // ----- talking to the API -----

  const FALLBACK_MESSAGES = {
    403: "The request was refused. Reload the page and try again.",
    404: "That job doesn't exist any more.",
    413: "The request was too large.",
    422: "Something about that request wasn't valid.",
    429: "Too many requests. Wait a little and try again.",
    503: "The service is busy right now. Try again shortly.",
  };

  class ApiError extends Error {
    constructor(status, message) {
      super(message);
      this.status = status;
    }
  }

  async function api(path, { body, signal } = {}) {
    const init = { method: "GET", headers: { Accept: "application/json" }, signal };
    if (body !== undefined) {
      init.method = "POST";
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(body);
    }
    let response;
    try {
      response = await fetch(path, init);
    } catch (err) {
      if (err.name === "AbortError") throw err;
      throw new ApiError(0, "Couldn't reach the server. Check your connection and try again.");
    }
    let data = null;
    try {
      data = await response.json();
    } catch (_) {
      data = null;
    }
    if (!response.ok) {
      const detail = data && typeof data.detail === "string" ? data.detail : "";
      const message = detail || FALLBACK_MESSAGES[response.status] || `Something went wrong (error ${response.status}).`;
      throw new ApiError(response.status, message);
    }
    return data;
  }

  // ----- small helpers -----

  function randomSuffix(length) {
    const bytes = new Uint8Array(length);
    crypto.getRandomValues(bytes);
    return Array.from(bytes, (b) => (b % 36).toString(36)).join("");
  }

  // The folder name AC uses: a-z, 0-9 and underscore, at most 32 characters. The server checks it again.
  function slugify(name) {
    return name
      .normalize("NFKD")
      .replace(/[̀-ͯ]/g, "")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_+/, "")
      .slice(0, 32)
      .replace(/_+$/, "");
  }

  function trackId() {
    const chosen = state.race && state.track ? slugify(state.track.name)
      : !state.race && state.twisty ? slugify(state.twisty.name) : "";
    return slugify(el.trackName.value) || chosen || state.fallbackId;
  }

  function round6(x) {
    return Math.round(x * 1e6) / 1e6;
  }

  function formatKm(metres) {
    return (metres / 1000).toLocaleString("en-AU", { maximumFractionDigits: 1, minimumFractionDigits: 1 }) + " km";
  }

  function checkedInput(name) {
    return el.form.querySelector(`input[name="${name}"]:checked`);
  }

  function checkedValue(name) {
    const input = checkedInput(name);
    return input ? input.value : undefined;
  }

  // The API's download URL as an absolute http(s) URL, or null if it is anything else.
  function downloadUrl(raw) {
    if (typeof raw !== "string") return null;
    let url;
    try {
      url = new URL(raw, window.location.href);
    } catch (_) {
      return null;
    }
    return url.protocol === "https:" || url.protocol === "http:" ? url.href : null;
  }

  // Content Manager downloads the zip from this URL itself, and asks before it installs anything.
  function contentManagerLink(url) {
    return `acmanager://install?url=${encodeURIComponent(url)}`;
  }

  function showError(message) {
    el.error.textContent = message;
    el.error.hidden = false;
  }

  function clearError() {
    el.error.hidden = true;
    el.error.textContent = "";
  }

  // ----- the map -----

  function initMap() {
    if (typeof maplibregl === "undefined") {
      showMapError("The map didn't load. Reload the page to try again.");
      return null;
    }
    let map;
    try {
      map = new maplibregl.Map({
        container: el.map,
        style: STYLE_URL,
        bounds: TASMANIA,
        fitBoundsOptions: { padding: 16 },
        attributionControl: { compact: true },
        dragRotate: false,
        pitchWithRotate: false,
        touchPitch: false,
      });
    } catch (_) {
      showMapError("Your browser couldn't start the map. It needs WebGL switched on.");
      return null;
    }
    map.touchZoomRotate.disableRotation();
    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "top-right");
    map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");
    map.on("load", () => {
      addLayers(map);
      state.mapReady = true;
      drawRoute();
      joined.draw();
      twisty.draw();
    });
    map.on("click", (event) => {
      // Clicks on (or the end of a drag of) a marker are not new points.
      const target = event.originalEvent && event.originalEvent.target;
      if (target instanceof Element && target.closest(".maplibregl-marker")) return;
      if (report.click(event.lngLat)) return;
      if (twisty.click(event)) return;
      if (state.race) {
        const near = trackNear(event.lngLat);
        if (near) chooseTrack(near);
        return;
      }
      addPoint(event.lngLat);
    });
    return map;
  }

  function showMapError(message) {
    el.mapError.textContent = message;
    el.mapError.hidden = false;
    el.addCentre.disabled = true;
    el.topo.disabled = true;
  }

  function addLayers(map) {
    map.addSource("thelist-topo", {
      type: "raster",
      tiles: [THELIST_TOPO_TILES],
      tileSize: 256,
      maxzoom: 18,
      attribution: THELIST_TOPO_ATTRIBUTION,
    });
    map.addLayer({
      id: "thelist-topo",
      type: "raster",
      source: "thelist-topo",
      layout: { visibility: el.topo.checked ? "visible" : "none" },
    });
    map.addSource("race-tracks", { type: "geojson", data: tracksGeoJson() });
    map.addLayer({ id: "race-tracks", type: "line", source: "race-tracks", minzoom: 10,
      layout: { "line-join": "round", "line-cap": "round" }, paint: { "line-color": "#18232c", "line-width": 3 } });
    map.addSource("route", { type: "geojson", data: routeGeoJson() });
    const lineLayout = { "line-join": "round", "line-cap": "round" };
    map.addLayer({ id: "route-casing", type: "line", source: "route", layout: lineLayout,
      paint: { "line-color": "#ffffff", "line-width": 8 } });
    map.addLayer({ id: "route-line", type: "line", source: "route", layout: lineLayout,
      paint: { "line-color": "#c2185b", "line-width": 4.5 } });
  }

  function routeGeoJson() {
    const features = state.route && state.route.length > 1
      ? [{ type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: state.route } }]
      : [];
    return { type: "FeatureCollection", features };
  }

  function drawRoute() {
    if (!state.mapReady) return;
    const source = state.map.getSource("route");
    if (source) source.setData(routeGeoJson());
  }

  // ----- race tracks chosen by name -----

  function tracksGeoJson() {
    return { type: "FeatureCollection", features: state.tracks.map((t) => (
      { type: "Feature", properties: {}, geometry: { type: "LineString", coordinates: t.lap } })) };
  }

  // The race track whose lap passes within ON_TRACK_M of a place, or null.
  function trackNear(lngLat) {
    const k = 111195;
    const kx = k * Math.cos((lngLat.lat * Math.PI) / 180);
    let best = null;
    for (const track of state.tracks) {
      for (let i = 1; i < track.lap.length; i++) {
        const ax = (track.lap[i - 1][0] - lngLat.lng) * kx;
        const ay = (track.lap[i - 1][1] - lngLat.lat) * k;
        const dx = (track.lap[i][0] - lngLat.lng) * kx - ax;
        const dy = (track.lap[i][1] - lngLat.lat) * k - ay;
        const f = Math.min(1, Math.max(0, -(ax * dx + ay * dy) / (dx * dx + dy * dy || 1)));
        const d = Math.hypot(ax + f * dx, ay + f * dy);
        if (d <= ON_TRACK_M && (!best || d < best.d)) best = { d, track };
      }
    }
    return best && best.track;
  }

  function setHash(hash) {
    try {
      history.replaceState(null, "", hash || window.location.pathname + window.location.search);
    } catch (_) {
      /* an address to share is a nicety */
    }
  }

  function setTracks(tracks) {
    state.tracks = tracks.sort((a, b) => a.name.localeCompare(b.name));
    if (state.map) {
      for (const track of tracks) {
        const flag = document.createElement("button");
        flag.type = "button";
        flag.className = "track-flag";
        flag.title = track.name;
        flag.setAttribute("aria-label", `Choose ${track.name}`);
        flag.addEventListener("click", () => chooseTrack(track));
        new maplibregl.Marker({ element: flag, anchor: "bottom-left" })
          .setLngLat([track.waypoints[0].lon, track.waypoints[0].lat])
          .addTo(state.map);
      }
      const source = state.mapReady && state.map.getSource("race-tracks");
      if (source) source.setData(tracksGeoJson());
    }
    renderTracks();
  }

  // Small letters without their accents, so that "taupo" finds Taupō.
  function plain(text) {
    return text.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  }

  function renderTracks() {
    const words = plain(el.trackSearch.value).split(/\s+/).filter(Boolean);
    const found = state.tracks.filter((t) => {
      const text = plain([t.name, t.place, t.state, t.climb ? "hillclimb" : t.kart ? "kart track" : "", ...t.also].join(" "));
      return words.every((word) => text.includes(word));
    });
    el.trackList.replaceChildren(...found.map((track) => listItem(track.name,
      [track.place, track.state, formatKm(track.length_m).replace(" ", "\u00a0"),
        ...(track.climb ? ["hillclimb"] : track.kart ? ["kart track"] : [])].join(" · "), () => chooseTrack(track))));
    el.trackNone.hidden = found.length > 0;
  }

  // Switch between drawing a road, choosing a race track, and looking at the map of twisty roads. The road's points
  // stay, out of sight, for the way back.
  function setMode(race, looking = false) {
    state.race = race;
    state.looking = looking;
    if (!looking) twisty.close();
    document.querySelector(`input[name="mode"][value="${race ? "race" : "road"}"]`).checked = true;
    el.racePanel.hidden = !race;
    el.roadPanel.hidden = el.pointsPanel.hidden = el.mapTools.hidden = race || looking;
    joined.show(!race && !looking);
    // What only a public road has. A race track is built as it is.
    el.widthChoice.hidden = race;
    showGameChoices();
    el.layoutsLegend.textContent = race ? "Direction" : "Layouts";
    el.map.classList.toggle("map-race", race);
    showTrack();
    labelLayouts();
    updateTrackId();
    clearError();
    schedulePreview();
  }

  function pickMode(race) {
    setMode(race);
    setHash(race ? (state.track ? `#track=${state.track.key}` : RACE_HASH) : "");
    if (race && !state.track) showAllTracks();
  }

  function showAllTracks() {
    if (!state.map) return;
    const all = new maplibregl.LngLatBounds();
    for (const track of state.tracks) all.extend([track.waypoints[0].lon, track.waypoints[0].lat]);
    state.map.fitBounds(all.isEmpty() ? AUSTRALIA : all, { padding: 32 });
  }

  function showTrack() {
    const track = state.track;
    el.trackPicker.hidden = Boolean(track);
    el.trackCard.hidden = !track;
    el.form.hidden = state.looking || (state.race && !track); // nothing to choose about a road until there is one
    if (!track) return;
    el.trackTitle.textContent = track.name;
    el.trackPlace.textContent = `${track.place}, ${track.state}`;
    el.trackLapLabel.textContent = track.climb ? "Road" : "Lap";
    el.trackLap.textContent = formatKm(track.length_m);
    el.trackLayouts.textContent = track.layouts.length
      ? `${track.layouts.join(", ")}. You get them all, and pick one in the game.` : "One";
    el.trackNote.textContent = track.note;
    el.trackNote.hidden = !track.note;
  }

  function chooseTrack(track) {
    state.track = track;
    setMode(true);
    setHash(`#track=${track.key}`);
    fitMap(track.lap);
    // The button pressed is gone from the page, so the focus goes to what it opened.
    el.trackTitle.focus({ preventScroll: true });
  }

  function changeTrack() {
    state.track = null;
    setMode(true);
    setHash(RACE_HASH);
    showAllTracks();
    el.trackSearch.focus();
  }

  // A race track that isn't in the list: points round it, as for any circuit.
  function trackByHand() {
    setMode(false);
    setHash("");
    if (!el.circuit.checked) {
      el.circuit.checked = true;
      toggleCircuit();
    }
    el.circuit.focus();
  }

  // Someone putting a road's points on a race track we know is offered the track itself.
  function offerKnownTrack() {
    const found = state.config.circuits ? state.points.map(trackNear) : [];
    const track = found.length && found.every((t) => t && t === found[0]) ? found[0] : null;
    el.knownTrack.hidden = !track;
    if (!track) return;
    el.knownTrackText.textContent = `That's ${track.name}. You don't need to place points for it.`;
    el.knownTrackButton.onclick = () => chooseTrack(track);
  }

  // ----- twisty roads (twisty.js) -----

  // `again` is for another one, after a first was chosen.
  function showTwisty(again) {
    setMode(false, true);
    setHash(TWISTY_HASH);
    twisty.open(again);
    twisty.focus();
  }

  function chooseTwisty(road) {
    setRoute(road.points.map(([lng, lat]) => ({ lng, lat })), false);
    showTwistyCard(road);
    fitMap(road.line);
    setHash(routeHash());
    el.twistyName.focus();
    el.map.scrollIntoView({ block: "nearest", behavior: "smooth" }); // on a phone the list is far below it
  }

  // There has to be a map to choose from, and the service says which countries' roads can be built.
  function offersTwisty() {
    return Boolean(state.map && state.config.regions);
  }

  // What was chosen, above the form; or the way to choose one.
  function showTwistyCard(road) {
    state.twisty = road;
    el.twistyCard.hidden = !road;
    el.twistyOpen.hidden = Boolean(road) || !offersTwisty() || joined.all().length > 0;
    el.drawHelp.hidden = Boolean(road); // there's a road already, and Build is nearer without it
    updateTrackId();
    if (!road) return;
    el.twistyName.textContent = road.name;
    el.twistyPlace.textContent = road.where;
    el.twistyAbout.textContent = `${twistyFile.formatKm(road.km)} with ${road.bends} bends` +
      `${road.wholeKm - road.km >= 1 ? `, part of a ${twistyFile.formatKm(road.wholeKm)} road` : ""}. ` +
      "Build it as it is, or drag its points on the map to change it. Each click on the map adds a point.";
  }

  // The page as its address says: someone's route, a race track, the list of them, twisty roads, or none of these.
  function openAddress() {
    const hash = window.location.hash.replace(/%2C/gi, ","); // as some apps write a comma
    if (hash.startsWith("#roads=")) {
      openRoads(ROADS_HASH.exec(hash));
      return;
    }
    if (/^#(road|circuit)=/.test(hash)) {
      openRoute(ROUTE_HASH.exec(hash));
      return;
    }
    if (hash === TWISTY_HASH) {
      if (offersTwisty()) showTwisty(false);
      return;
    }
    if (!state.tracks.length) return;
    const named = TRACK_HASH.exec(hash);
    const track = named && state.tracks.find((t) => t.key === named[1]);
    if (track) chooseTrack(track);
    else if (named || hash === RACE_HASH) pickMode(true);
  }

  // ----- a route sent as a link -----

  // What the page's address would be with this route in it, or this race track.
  function routeHash() {
    if (state.race) return `#track=${state.track.key}`;
    if (joined.all().length) return roadsHash(drawnRoads());
    return `#${el.circuit.checked ? "circuit" : "road"}=${state.points.map((p) => `${p.lat},${p.lng}`).join(",")}`;
  }

  // These roads as an address, but for one with only a point yet: a road by itself is a link to one road.
  function roadsHash(roads) {
    const whole = roads.filter((points) => points.length > 1);
    return `#road${whole.length > 1 ? "s" : ""}=` +
      whole.map((points) => points.map((p) => `${p.lat},${p.lng}`).join(",")).join(",,");
  }

  const BAD_LINK = "That link doesn't hold a route this page can read. Ask for it to be copied again.";

  // The points in a link's numbers, or null where they don't make a road.
  function linkPoints(text, circuit) {
    const numbers = text.split(",").map((n) => (n === "" ? NaN : Number(n)));
    const points = [];
    for (let i = 0; i + 1 < numbers.length; i += 2) points.push({ lat: numbers[i], lng: numbers[i + 1] });
    // Any place a road can be built: the service says which countries it offers.
    const offered = state.config.regions.map((region) => region.bbox);
    const good = numbers.length % 2 === 0 && points.length >= (circuit ? 3 : 2) &&
      points.length <= state.config.max_waypoints - (circuit ? 1 : 0) &&
      points.every((p) => offered.some(([west, south, east, north]) => (
        p.lng >= west && p.lng <= east && p.lat >= south && p.lat <= north)));
    return good ? points : null;
  }

  // Put the points of a link on the map. `parts` is what ROUTE_HASH made of the address, or null.
  function openRoute(parts) {
    const circuit = Boolean(parts) && parts[1] === "circuit" && Boolean(state.config.circuits);
    const points = parts && linkPoints(parts[2], circuit);
    if (!points) {
      showError(BAD_LINK);
      return;
    }
    joined.set([]);
    setRoute(points, circuit);
    showTwistyCard(null);
    fitMap(points.map((p) => [p.lng, p.lat]));
  }

  // ----- several joined roads in one track (joined.js) -----

  // Each road's points, in order: those joined so far, then the one being drawn, if it's there.
  function drawnRoads() {
    const now = state.easedPoints ? state.easedPoints.map((p) => ({ lng: p.lon, lat: p.lat })) : state.points;
    return [...joined.all().map((road) => road.points), ...(state.points.length ? [now] : [])];
  }

  // The road being drawn, as `joined` holds one, from its preview.
  function thisRoad() {
    const points = state.easedPoints ? state.easedPoints.map((p) => ({ lng: p.lon, lat: p.lat }))
      : state.points.map((p) => ({ lng: p.lng, lat: p.lat }));
    return { points, waypoints: jobWaypoints(), line: state.route, length_m: state.routeM, name: state.routeName };
  }

  function addRoad() {
    if (el.join.hidden || el.joinAdd.disabled) return;
    joined.set([...joined.all(), thisRoad()]);
    setPoints([]);
    showTwistyCard(null);
    schedulePreview();
    el.pointsTitle.focus({ preventScroll: true });
    el.pointsPanel.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }

  // Take up the last road again, in place of the one that hasn't been started: to change it, or to build without another.
  function backToRoad() {
    const roads = joined.all();
    if (!roads.length || state.points.length) return;
    joined.set(roads.slice(0, -1));
    setPoints(roads[roads.length - 1].points);
    schedulePreview();
    el.pointsTitle.focus({ preventScroll: true });
  }

  // Take a road out. Those after it may have joined the others only through it, so each is checked again.
  function removeRoad(i) {
    const roads = drawnRoads();
    const drawing = state.points.length > 0;
    roads.splice(i, 1);
    if (ROUTE_ADDRESS.test(window.location.hash)) setHash(roadsHash(roads));
    loadRoads(roads, drawing);
  }

  function openRoads(parts) {
    const roads = parts ? parts[1].split(",,").map((text) => linkPoints(text, false)) : [];
    const limit = state.config.joined_roads;
    if (!limit || roads.length < 2 || roads.length > limit.max_roads || roads.some((points) => !points)) {
      showError(parts && !limit ? "That link holds several joined roads, which can't be built right now. Try again later." : BAD_LINK);
      return;
    }
    fitMap(roads.flat().map((p) => [p.lng, p.lat]));
    loadRoads(roads, true);
  }

  // Draw these roads, checking each against those before it. The last is left as the one being drawn where `drawing`, or
  // else the first that no longer joins the others. The page's address stays as it is until they're all there, so
  // opening it again, or trying a link again whose roads couldn't be checked, brings them back.
  async function loadRoads(roads, drawing) {
    const loading = {};
    state.loadingRoads = loading; // a click on the map now would be a point of whichever road is being checked
    const done = () => {
      if (state.loadingRoads === loading) state.loadingRoads = null;
    };
    showTwistyCard(null);
    joined.set([]);
    setRoute([], false);
    const seq = state.previewSeq;
    el.routeInfo.textContent = "Finding the roads…";
    const last = drawing ? roads.length - 1 : roads.length;
    for (let i = 0; i < last; i++) {
      setPoints(roads[i]);
      state.routeUsable = false;
      await runPreview(); // one after another: each road joins those before it
      if (seq !== state.previewSeq) { // something else has been drawn meanwhile
        done();
        updateShare();
        return;
      }
      if (!state.routeUsable || !state.route) {
        // What the server refused is in the error already, and what the road itself lacks is beside its points.
        const why = el.error.hidden ? `Road ${i + 1} needs changing: see below its points.` : `Road ${i + 1}: ${el.error.textContent}`;
        showError(why + (i + 1 < roads.length ? " The roads after it were left out." : ""));
        done();
        updateRoads();
        return;
      }
      joined.set([...joined.all(), thisRoad()]);
    }
    done();
    setPoints(drawing ? roads[last] : []);
    schedulePreview();
  }

  // Everything on the page that depends on whether there are roads already: what this one is called, and the choices that
  // only a single road has.
  function updateRoads() {
    const limit = state.config.joined_roads;
    const roads = joined.all();
    const n = roads.length;
    const many = n > 0 && !state.race;
    el.pointsTitle.textContent = many ? `Road ${n + 1}` : "Points";
    el.pointsEmpty.textContent = !many ? "No points yet."
      : `Put the start or the finish of road ${n + 1} on a road you've already drawn, where a side street leaves it, and the other end up that street. It's cut to the junction for you.`;
    el.circuitChoice.hidden = !state.config.circuits || many;
    el.twistyOpen.hidden = Boolean(state.twisty) || !offersTwisty() || many;
    el.gameChoice.hidden = !state.config.beamng;
    showGameChoices();
    el.joinedNote.hidden = !many;
    joined.total(state.routeUsable ? state.routeM : null);
    const room = limit && limit.max_length_km * 1000 - joined.lengthM() - state.routeM;
    el.join.hidden = !limit || state.race || state.looking || el.circuit.checked || Boolean(state.raceTrack) ||
      !state.routeUsable || !state.route || n + 1 >= limit.max_roads || !(room > 0);
    el.joinAdd.textContent = many ? "Add another road" : "Add a road that joins this one";
    el.joinHint.hidden = many;
    el.joinBack.hidden = !many || state.points.length > 0 || Boolean(state.loadingRoads);
    el.joinBack.textContent = `Go back to road ${n}`;
  }

  // Draw these points, in place of any there are.
  function setRoute(points, circuit) {
    clearError();
    el.circuit.checked = circuit;
    el.circuitHint.hidden = !circuit;
    setPoints(points);
    setMode(false); // finds the route, too
  }

  function setPoints(points) {
    state.points.forEach((p) => p.marker && p.marker.remove());
    state.points = [];
    points.forEach(placePoint);
    renderPoints();
  }

  function fitMap(coordinates) {
    if (!state.map) return;
    const lons = coordinates.map((p) => p[0]);
    const lats = coordinates.map((p) => p[1]);
    state.map.fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]],
      { padding: 48, maxZoom: 16 });
  }

  // Offer the link once there's a route to send. The address keeps up with the points only if it holds a route already:
  // it may hold a job, and nobody should send their own street on by copying the page's address.
  function updateShare() {
    if (state.loadingRoads) {
      el.share.hidden = true;
      return;
    }
    const some = isDrawn() || (!state.race && !state.looking && joined.all().length > 0);
    el.share.hidden = !some;
    el.shareCopy.textContent = `Copy a link to ${state.race ? "this race track"
      : joined.all().length + (isDrawn() ? 1 : 0) > 1 ? "these roads" : "this route"}`;
    el.shareLink.hidden = true;
    el.shareStatus.textContent = "";
    if (!state.race && ROUTE_ADDRESS.test(window.location.hash)) setHash(some ? routeHash() : "");
  }

  async function copyLink() {
    const link = window.location.href.split("#")[0] + routeHash();
    try {
      await navigator.clipboard.writeText(link);
      el.shareStatus.textContent = state.race ? "Copied. Whoever opens it sees this race track, ready to build."
        : `Copied. Whoever opens it sees these ${joined.all().length ? "roads" : "points"} on the map, ready to build.`;
    } catch (_) {
      el.shareLink.value = link; // the browser won't copy for us: the person can
      el.shareLink.hidden = false;
      el.shareLink.select();
      el.shareStatus.textContent = "Copy the link above and send it.";
    }
  }

  // ----- finding a road or a place by name (names.js) -----

  function onTheMap() {
    if (!state.map || state.map.getZoom() < LOCAL_ZOOM) return null;
    const bounds = state.map.getBounds();
    return (row) => bounds.contains([row.lon, row.lat]);
  }

  // What's on the map, as [west, south, east, north].
  function mapBox() {
    const bounds = state.map && state.map.getBounds();
    return bounds ? [bounds.getWest(), bounds.getSouth(), bounds.getEast(), bounds.getNorth()] : null;
  }

  function clearPlaces() {
    clearTimeout(state.placeTimer);
    state.placeSeq += 1;
    el.placeList.replaceChildren();
    el.placeStatus.textContent = "";
  }

  function removePlaceMarker() {
    if (state.placeMarker) state.placeMarker.remove();
    state.placeMarker = null;
  }

  // Look up what's typed. Resolves to what was found, or null if more has been typed since or there's nothing to show.
  async function findPlaces() {
    const text = el.placeSearch.value;
    if (placeNames.words(text).join("").length < 2) {
      clearPlaces();
      return null;
    }
    clearTimeout(state.placeTimer);
    state.placeSeq += 1; // what's listed stays until there's something newer to list
    const seq = state.placeSeq;
    let found;
    try {
      found = await placeNames.search(text, onTheMap(), mapBox());
    } catch (_) {
      if (seq === state.placeSeq) {
        clearPlaces();
        el.placeStatus.textContent = "The search isn't working right now. You can still find the road on the map.";
      }
      return null;
    }
    if (seq !== state.placeSeq) return null;
    const n = found.rows.length;
    el.placeList.replaceChildren(...found.rows.slice(0, PLACES_SHOWN).map((row) => (
      listItem(row.name, row.where, () => showPlace(row)))));
    if (n > PLACES_SHOWN) {
      el.placeStatus.textContent = `The first ${PLACES_SHOWN} of ${n.toLocaleString("en-AU")}${found.more ? " or more" : ""}. ` +
        "Add the suburb or town to narrow it down.";
    } else if (found.more) {
      el.placeStatus.textContent = n ? "Keep typing to find more." : "Keep typing.";
    } else if (!n && placeNames.lacks(mapBox())) {
      el.placeStatus.textContent = "There's no list of names for this part of the map yet. You can still find the road on the map.";
    } else {
      el.placeStatus.textContent = n ? "" : "No road, suburb or town has that name on OpenStreetMap. It may be spelled another way.";
    }
    return found.rows;
  }

  function showPlace(row) {
    clearPlaces();
    removePlaceMarker();
    el.placeSearch.value = row.name;
    el.placeStatus.textContent = `On the map now: ${row.name}, ${row.where}.`;
    const up = row.reach_m / 111195;
    const across = up / Math.cos((row.lat * Math.PI) / 180);
    fitMap([[row.lon - across, row.lat - up], [row.lon + across, row.lat + up]]);
    const node = document.createElement("div");
    node.className = "found";
    node.textContent = row.name;
    state.placeMarker = new maplibregl.Marker({ element: node, anchor: "bottom", offset: [0, -10] })
      .setLngLat([row.lon, row.lat])
      .addTo(state.map);
    // On a phone the map is above the panel. The button pressed is gone, so the focus goes to the map, which the arrow
    // keys move.
    el.map.scrollIntoView({ block: "nearest", behavior: "smooth" });
    state.map.getCanvas().focus({ preventScroll: true });
  }

  // A button in a list: a name, and a line about it.
  function listItem(name, about, choose) {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "track-item";
    for (const [part, text] of [["name", name], ["about", about]]) {
      const line = document.createElement("span");
      line.className = `track-item-${part}`;
      line.textContent = text;
      button.append(line);
    }
    button.addEventListener("click", choose);
    item.append(button);
    return item;
  }

  // Whether a hillclimb is chosen from the list: it runs from bottom to top, and has no laps.
  function isClimb() {
    return Boolean(state.race && state.track && state.track.climb);
  }

  // Whether the map is for BeamNG.drive: only offered once the builder can make one.
  function isBeamng() {
    return !el.gameChoice.hidden && checkedValue("game") === "beamng";
  }

  // The choices that go with the game.
  function showGameChoices() {
    const beamng = isBeamng();
    el.beamngHint.hidden = !beamng;
    el.joinedLayouts.hidden = beamng;
    el.joinedBeamng.hidden = !beamng;
    el.seasonChoice.hidden = !beamng;
    el.layoutsChoice.hidden = beamng || (joined.all().length > 0 && !state.race);
    el.signalsChoice.hidden = beamng || Boolean(state.race);
    el.lighterChoice.hidden = !state.config.lighter_trees;
  }

  // Whether what's drawn is a circuit: a race track, or points joined round a loop.
  function isCircuit() {
    return state.race ? !isClimb() : el.circuit.checked;
  }

  // Whether there's enough to make a road of.
  function isDrawn() {
    if (state.looking) return false;
    return state.race ? Boolean(state.track) : state.points.length >= minPoints();
  }

  // Whether the roads joined so far are the whole track, with no other begun.
  function isJoined() {
    return !state.race && !state.looking && joined.all().length > 1 && state.points.length === 0;
  }

  // ----- route points -----

  function pointRole(i, n) {
    if (i === 0) return "start";
    if (el.circuit.checked) return "via"; // a loop has no finish of its own
    return i === n - 1 ? "finish" : "via";
  }

  function pointLabel(i, n) {
    const role = pointRole(i, n);
    if (role === "start") return el.circuit.checked ? "Start/finish" : "Start";
    if (role === "finish") return "Finish";
    return `Point ${i + 1}`;
  }

  // How many points the person may draw: a circuit's first is sent again as its last.
  function maxPoints() {
    return state.config.max_waypoints - (el.circuit.checked ? 1 : 0);
  }

  // The fewest points that make a road: two ends, or three round a loop.
  function minPoints() {
    return el.circuit.checked ? 3 : 2;
  }

  function addPoint(lngLat) {
    if (state.loadingRoads) return;
    if (state.points.length >= maxPoints()) {
      showError(`A ${el.circuit.checked ? "circuit" : "route"} can have at most ${maxPoints()} points.`);
      return;
    }
    clearError();
    removePlaceMarker(); // found, and used
    placePoint(lngLat);
    renderPoints();
    schedulePreview();
  }

  // One more point on the map and in the list, which `renderPoints` then shows.
  function placePoint(lngLat) {
    const point = { lng: round6(lngLat.lng), lat: round6(lngLat.lat), marker: null, node: null };
    if (state.map) {
      const node = document.createElement("div");
      node.className = "marker";
      const marker = new maplibregl.Marker({ element: node, draggable: true, anchor: "center" })
        .setLngLat([point.lng, point.lat])
        .addTo(state.map);
      marker.on("dragend", () => {
        const at = marker.getLngLat();
        point.lng = round6(at.lng);
        point.lat = round6(at.lat);
        renderPoints();
        schedulePreview();
      });
      point.marker = marker;
      point.node = node;
    }
    state.points.push(point);
  }

  function removePoint(index) {
    const [point] = state.points.splice(index, 1);
    if (point && point.marker) point.marker.remove();
    renderPoints();
    schedulePreview();
    // Keep keyboard focus somewhere sensible after the button disappears.
    const buttons = el.points.querySelectorAll("button");
    if (buttons.length) buttons[Math.min(index, buttons.length - 1)].focus();
    else el.addCentre.focus();
  }

  function clearPoints() {
    setPoints([]);
    showTwistyCard(null);
    schedulePreview();
    el.addCentre.focus();
  }

  function renderPoints() {
    const n = state.points.length;
    const items = state.points.map((point, i) => {
      const role = pointRole(i, n);
      const label = pointLabel(i, n);
      if (point.node) {
        // classList, not className: MapLibre keeps its own classes on the marker element.
        point.node.classList.remove("marker-start", "marker-via", "marker-finish");
        point.node.classList.add(`marker-${role}`);
        point.node.textContent = role === "start" ? "S" : role === "finish" ? "F" : String(i + 1);
        point.node.setAttribute("aria-label", `${label} point`);
        point.node.title = `${label}. Drag to move.`;
      }
      const item = document.createElement("li");
      item.className = "point";
      const badge = document.createElement("span");
      badge.className = `point-badge marker-${role}`;
      badge.setAttribute("aria-hidden", "true");
      badge.textContent = role === "start" ? "S" : role === "finish" ? "F" : String(i + 1);
      const name = document.createElement("span");
      name.className = "point-name";
      name.textContent = label;
      const coords = document.createElement("span");
      coords.className = "point-coords";
      coords.textContent = `${point.lat.toFixed(5)}, ${point.lng.toFixed(5)}`;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "button button-small button-quiet";
      remove.textContent = "Remove";
      remove.setAttribute("aria-label", `Remove the ${label.toLowerCase()} point`);
      remove.addEventListener("click", () => removePoint(i));
      item.append(badge, name, coords, remove);
      return item;
    });
    el.points.replaceChildren(...items);
    el.pointsEmpty.hidden = n > 0;
    el.clear.disabled = n === 0;
    offerKnownTrack();
  }

  // The points as sent: a circuit's go round the loop and end at the first again.
  function waypoints() {
    if (state.race) return state.track ? state.track.waypoints : [];
    const out = state.points.map((p) => ({ lon: p.lng, lat: p.lat }));
    if (el.circuit.checked && out.length) out.push({ ...out[0] });
    return out;
  }

  // Spectators are offered for a road with two ends and for a race track, once the builder can add them. A circuit on
  // public roads has no safe rule for where they'd stand. Speed humps are for any public road.
  function showSpectatorsChoice() {
    el.spectatorsChoice.hidden = !state.config.spectators || (isCircuit() && !state.raceTrack);
    el.humpsChoice.hidden = !state.config.speed_humps || Boolean(state.raceTrack);
  }

  function labelLayouts() {
    const circuit = isCircuit();
    const raced = circuit && state.raceTrack && state.raceTrack.one_way;
    el.forwardLabel.textContent = raced ? "The way it's raced only"
      : circuit && state.track ? "One way round only"
      : circuit ? "In the order of the points only" : "Start to finish only";
    el.reverseLabel.textContent = circuit ? "The other way round only" : "Finish to start only";
    if (isClimb()) {
      el.forwardLabel.textContent = "Up the hill only, as it's raced";
      el.reverseLabel.textContent = "Down the hill only";
    }
  }

  // A race track is raced one way, so it's built the other way round only when asked for: until the person has picked a
  // direction themselves, a race track or a hillclimb is one way and any other road both. `raceTrack` is the preview's
  // note, or null.
  function setRaceTrack(raceTrack) {
    state.raceTrack = raceTrack;
    if (!state.layoutsPicked) {
      const oneWay = raceTrack || isClimb();
      document.querySelector(`input[name="layouts"][value="${oneWay ? "forward" : "both"}"]`).checked = true;
    }
    labelLayouts();
    showSpectatorsChoice();
  }

  // Switch between a road with two ends and a circuit.
  function toggleCircuit() {
    if (state.points.length > maxPoints()) {
      el.circuit.checked = false;
      showError(`A circuit can have at most ${maxPoints() - 1} points. Remove one first.`);
      return;
    }
    const circuit = el.circuit.checked;
    el.circuitHint.hidden = !circuit;
    showSpectatorsChoice();
    labelLayouts();
    clearError();
    renderPoints();
    schedulePreview();
  }

  // The build routes on its own copy of OpenStreetMap, which can choose a different road from the
  // preview's router. Points sampled along the previewed line, sent as extra waypoints, make the
  // build follow the line the person saw. Only a preview of the current points is used.
  const SHAPE_SPACING_M = 1000;
  const LOOP_SPACING_M = 250; // round a loop there's always a shorter way back: keep the points closer

  function metresBetween(a, b) {
    const k = Math.PI / 180;
    const lat = ((a[1] + b[1]) / 2) * k;
    return 6371000 * Math.hypot((b[0] - a[0]) * k * Math.cos(lat), (b[1] - a[1]) * k);
  }

  function jobWaypoints() {
    // A point the preview moved or passed by (`eased`) is built as previewed, not as clicked.
    if (state.race) return waypoints(); // its own points, which the server knows the lap of
    const user = state.easedPoints || waypoints();
    const line = state.routeUsable ? state.route : null;
    if (!line || line.length < 2 || user.length < 2) return user;
    const cum = [0];
    for (let i = 1; i < line.length; i++) cum.push(cum[i - 1] + metresBetween(line[i - 1], line[i]));
    const total = cum[cum.length - 1];
    const spacing = el.circuit.checked ? LOOP_SPACING_M : SHAPE_SPACING_M;
    const count = Math.min(state.config.max_waypoints - 2, Math.floor(total / spacing));
    // A circuit needs two points besides its first, or it wouldn't be a loop.
    if (count < (el.circuit.checked ? 2 : 1)) return user;
    const out = [user[0]];
    let j = 1;
    for (let k = 1; k <= count; k++) {
      const target = (total * k) / (count + 1);
      while (j < line.length - 1 && cum[j] < target) j++;
      const a = line[j - 1];
      const b = line[j];
      const f = (target - cum[j - 1]) / (cum[j] - cum[j - 1] || 1);
      out.push({ lon: round6(a[0] + (b[0] - a[0]) * f), lat: round6(a[1] + (b[1] - a[1]) * f) });
    }
    out.push(user[user.length - 1]);
    return out;
  }

  // ----- route preview -----

  function schedulePreview() {
    clearTimeout(state.previewTimer);
    if (state.previewAbort) state.previewAbort.abort();
    state.previewSeq += 1;
    state.routeUsable = false;
    state.easedPoints = null;
    state.routeName = null;
    state.routeM = 0;
    showTurnBack(null);
    updateShare();
    // A point has moved: the ring round the one a build refused no longer marks the spot.
    state.points.forEach((p) => p.node && p.node.classList.remove("marker-problem"));
    if (!isDrawn()) {
      state.route = null;
      setRaceTrack(null);
      drawRoute();
      const n = state.points.length;
      updateRoads();
      el.routeInfo.textContent = n === 0 || state.race || state.looking ? ""
        : !el.circuit.checked ? "Now add a finish point."
          : n === 1 ? "Now add two more points round the loop." : "Now add another point round the loop.";
      updateSubmit();
      return;
    }
    el.routeInfo.textContent = "Finding the route…";
    updateRoads();
    updateSubmit();
    state.previewTimer = setTimeout(runPreview, state.race ? 0 : PREVIEW_DELAY_MS);
  }

  async function runPreview() {
    const seq = state.previewSeq;
    const abort = new AbortController();
    state.previewAbort = abort;
    try {
      const body = { waypoints: waypoints() };
      if (isCircuit()) body.circuit = true;
      const before = state.race ? [] : joined.all();
      if (before.length) body.joins = before.map((road) => road.waypoints);
      const preview = await api("/api/route-preview", { body, signal: abort.signal });
      if (seq !== state.previewSeq) return;
      state.route = preview.coordinates;
      state.routeName = preview.name || null;
      state.routeM = preview.length_m;
      state.easedPoints = preview.waypoints || null;
      setRaceTrack(preview.race_track || null);
      const limitM = state.config.max_length_km * 1000;
      const refused = preview.too_short || preview.turns_back || preview.not_joined;
      if (preview.too_short) {
        // Too short for the start and finish gates: no build accepts it, so say so in the build's own words.
        el.routeInfo.textContent = preview.too_short.message;
      } else if (preview.turns_back) {
        // No build accepts a route that drives road twice: say where, in the build's own words.
        el.routeInfo.textContent = preview.turns_back.message;
        showTurnBack(preview.turns_back);
      } else if (preview.not_joined) {
        // It isn't a road of this track as it's drawn: why, and where.
        el.routeInfo.textContent = preview.not_joined.message;
        showTurnBack(preview.not_joined, "The two roads can't join here");
      } else if (before.length && joined.lengthM() + preview.length_m > state.config.joined_roads.max_length_km * 1000) {
        el.routeInfo.textContent = `The roads are ${formatKm(joined.lengthM() + preview.length_m)} long together, more than ` +
          `the ${state.config.joined_roads.max_length_km} km limit. Make this one shorter.`;
      } else if (before.length) {
        el.routeInfo.textContent = joinsText(preview, before);
        state.routeUsable = true;
      } else if (preview.length_m > limitM) {
        el.routeInfo.textContent = `The route is ${formatKm(preview.length_m)}, longer than the ` +
          `${state.config.max_length_km} km limit. Move the points closer together.`;
      } else {
        el.routeInfo.textContent = state.race ? "" : `${el.circuit.checked ? "Lap" : "Route"} length: ${formatKm(preview.length_m)}. ` +
          "The build checks the route again against the latest road data.";
        state.routeUsable = true;
      }
      if (!refused && preview.race_track && !state.race) {
        // The layouts of it that are built, so nobody looks for them on this page.
        el.routeInfo.textContent += " " + preview.race_track.message;
      }
      if (!refused && preview.eased) {
        // The route doesn't touch every point exactly: say which, and why.
        el.routeInfo.textContent += " " + preview.eased.join(" ");
      }
      if (!refused && preview.roundabouts && preview.roundabouts.length) {
        // A small roundabout: the route's path round it may bend tighter than a build accepts. Say so before the
        // person builds; the build still decides, and offers to generate it anyway.
        el.routeInfo.textContent += " " + preview.roundabouts.map((r) => r.message).join(" ");
      }
      if (!refused && preview.tunnels && preview.tunnels.length) {
        // A tunnel isn't covered yet: say so, so nobody expects a roof. It doesn't stop the build.
        el.routeInfo.textContent += " " + preview.tunnels.map((t) => t.message).join(" ");
      }
      if (!refused && preview.tracks && preview.tracks.length) {
        // On a track or a forestry, permit or farm road: say so, stretch by stretch, and how gates and fords
        // are drawn. It doesn't stop the build.
        el.routeInfo.textContent += " " + preview.tracks.map((t) => t.message).join(" ");
      }
      clearError();
    } catch (err) {
      if (err.name === "AbortError" || seq !== state.previewSeq) return;
      state.route = null;
      setRaceTrack(null);
      if (err.status === 0 || err.status === 503) {
        // The preview service is down, not the road: let people build anyway. The build checks the route itself,
        // and a route it refuses, like any failed build, doesn't count towards the daily limit (`db.submit`).
        el.routeInfo.textContent = "The route preview isn't available right now, so this route hasn't been checked. " +
          "You can still build it; if it's refused, it won't count towards your daily limit.";
        state.routeUsable = true;
      } else {
        el.routeInfo.textContent = "";
        showError(err.message);
      }
    }
    drawRoute();
    updateRoads();
    updateSubmit();
  }

  // Where a road joins those before it, in words: "Road 2, Strickland Avenue: 5.4 km, starting on road 1 (Huon Road)."
  function joinsText(preview, before) {
    const n = before.length + 1;
    const at = preview.joins.map((join) => {
      const { name } = before[join.road];
      return `${join.end === "start" ? "starting" : "finishing"} on road ${join.road + 1}${name ? ` (${name})` : ""}`;
    });
    return `Road ${n}${preview.name ? `, ${preview.name}` : ""}: ${formatKm(preview.length_m)}, ${at.join(" and ")}. ` +
      "The build checks each junction again, and may find one it can't draw.";
  }

  // ----- submitting and tracking a job -----

  // The drawn points, as a string to compare: a road refused as drawn isn't sent again unchanged.
  function pointsKey() {
    if (state.race) return state.track ? `track=${state.track.key}` : "";
    return JSON.stringify([el.circuit.checked, ...state.points.map((p) => [p.lng, p.lat]),
      ...joined.all().map((road) => road.points.map((p) => [p.lng, p.lat]))]);
  }

  function updateSubmit() {
    const needsChallenge = Boolean(state.config.turnstile_site_key);
    const unchanged = state.refusedPoints !== null && state.refusedPoints === pointsKey();
    el.submit.disabled = state.submitting || !(isJoined() || (isDrawn() && state.routeUsable)) || unchanged ||
      (needsChallenge && !state.turnstileToken);
    if (!state.submitting) el.submit.textContent = unchanged
      ? (state.race ? "This race track can't be built right now" : "Move the marked point to try again")
      : joined.all().length && !state.race ? "Build these roads as one track" : "Build my track";
    el.overrideButton.disabled = state.submitting || !state.retryJob || (needsChallenge && !state.turnstileToken);
  }

  function updateTrackId() {
    el.trackId.textContent = trackId();
  }

  async function submitJob(event) {
    event.preventDefault();
    if (el.submit.disabled) return;
    state.sentPoints = pointsKey();
    const roads = state.race ? [] : [...joined.all().map((road) => road.waypoints), ...(isDrawn() ? [jobWaypoints()] : [])];
    const job = {
      track_id: trackId(),
      waypoints: roads.length ? roads[0] : jobWaypoints(),
      width: checkedValue("width"),
      layouts: checkedValue("layouts"),
      signals: checkedValue("signals"),
    };
    if (isCircuit()) job.circuit = true;
    if (roads.length > 1) {
      job.joined = roads.slice(1).map((points) => ({ waypoints: points }));
      job.layouts = "forward"; // each road is a layout of its own
    }
    if (state.race) {
      // The choices only a road has are out of sight: whatever was ticked for one doesn't reach a race track.
      delete job.width;
      delete job.signals;
    }
    if (el.spectators.checked && !el.spectatorsChoice.hidden) job.spectators = true;
    if (el.humps.checked && !el.humpsChoice.hidden) job.speed_humps = true;
    if (el.lighter.checked && !el.lighterChoice.hidden) job.lighter_trees = true;
    if (isBeamng()) {
      // A map is one place that's driven either way, and its traffic lights always change, because the game's traffic obeys
      // them: neither choice is on show.
      job.beamng = true;
      job.season = checkedValue("season");
      job.layouts = state.raceTrack || isClimb() || roads.length > 1 ? "forward" : "both";
      if (!state.race) job.signals = "cycling";
    }
    await send(job, el.submit, "Build my track");
  }

  // The same road again, built with its tight bend: a new job, so a fresh anti-robot token and the usual limits.
  async function buildAnyway() {
    if (el.overrideButton.disabled || !state.retryJob) return;
    await send(state.retryJob, el.overrideButton, "Generate anyway");
  }

  async function send(job, button, label) {
    clearError();
    const body = { job };
    if (state.config.turnstile_site_key) body.turnstile_token = state.turnstileToken;
    state.submitting = true;
    button.textContent = "Sending…";
    updateSubmit();
    try {
      const created = await api("/api/jobs", { body });
      trackJob(created.id);
    } catch (err) {
      showError(err.message);
    } finally {
      state.submitting = false;
      button.textContent = label;
      resetTurnstile();
      updateSubmit();
    }
  }

  function trackJob(id) {
    state.jobId = id;
    clearTimeout(state.pollTimer);
    setHash(`#job=${id}`);
    el.job.hidden = false;
    el.download.hidden = true;
    el.summary.hidden = true;
    state.retryJob = null;
    el.override.hidden = true;
    el.bendNote.hidden = true;
    showProblem(null);
    report.show(null);
    el.jobStatus.textContent = "Checking on your track…";
    // The job section sits below the form: bring it into view, or a new or resumed job looks like nothing.
    el.job.scrollIntoView({ block: "start", behavior: "smooth" });
    pollJob();
  }

  async function pollJob() {
    const id = state.jobId;
    try {
      const job = await api(`/api/jobs/${encodeURIComponent(id)}`);
      if (id !== state.jobId) return;
      showJob(job);
      if (job.status === "queued" || job.status === "running") state.pollTimer = setTimeout(pollJob, POLL_MS);
    } catch (err) {
      if (id !== state.jobId) return;
      if (err.status === 404) {
        el.job.hidden = true;
        showError(err.message);
        return;
      }
      el.jobStatus.textContent = "Couldn't check on the build just now. Trying again…";
      state.pollTimer = setTimeout(pollJob, POLL_MS * 2);
    }
  }

  function showJob(job) {
    const offline = job.builder_online === false
      ? " The track builder is offline right now, so it will start when the builder is back."
      : "";
    const stage = job.stage && STAGE_TEXT[job.stage.name]
      ? ` Step ${job.stage.number} of ${job.stage.of}: ${STAGE_TEXT[job.stage.name]}.`
      : " This usually takes a few minutes.";
    const wait = Number.isInteger(job.estimated_wait_minutes) && job.estimated_wait_minutes > 0
      ? ` Ready in about ${job.estimated_wait_minutes} minute${job.estimated_wait_minutes === 1 ? "" : "s"}.`
      : "";
    const messages = {
      queued: (job.queue_position
        ? `Waiting in the queue: number ${job.queue_position}.`
        : "Waiting in the queue.") + wait + offline,
      running: `Building your track.${stage}${offline}`,
      done: "Your track is ready.",
      failed: `The build failed. ${job.error || ""}`.trim(),
    };
    const problem = job.status === "failed" && job.problem && job.problem.title ? job.problem : null;
    el.jobStatus.textContent = problem
      ? "The build couldn't make this road into a track."
      : messages[job.status] || "Unknown status.";
    showProblem(problem);
    // The same road, unchanged, would be refused the same way: hold the build button until a point moves.
    if (job.status === "failed" && problem && !RETRYABLE.has(problem.kind) && state.sentPoints !== null) {
      state.refusedPoints = state.sentPoints;
    }
    const failure = job.status === "failed" && job.failure && job.failure.code === "tight_bend" ? job.failure : null;
    state.retryJob = failure && job.can_override && job.retry_job ? job.retry_job : null;
    el.override.hidden = !state.retryJob;
    updateSubmit();
    const built = job.status === "done" && job.summary && job.summary.tight_bend;
    if (built && typeof built.radius_m === "number" && typeof built.along_m === "number") {
      el.bendNote.textContent = `Built with a ${built.radius_m} m bend about ${(built.along_m / 1000).toFixed(1)} km ` +
        `into ${Number.isInteger(built.road) ? `road ${built.road}` : "it"}. Some cars can't turn that tightly, and AI cars may stop there.`;
      el.bendNote.hidden = false;
    } else {
      el.bendNote.hidden = true;
    }
    const url = job.status === "done" ? downloadUrl(job.download_url) : null;
    if (url) {
      el.downloadLink.href = url;
      const beamng = Boolean(job.summary && job.summary.game === "beamng");
      el.downloadLink.textContent = beamng ? "Download the map (.zip)" : "Download the track (.zip)";
      el.downloadLink.classList.toggle("button-primary", beamng);
      el.contentManagerLink.hidden = el.acInstall.hidden = el.acByHand.hidden = beamng;
      el.beamngInstall.hidden = !beamng;
      el.contentManagerLink.href = contentManagerLink(url);
      el.roadsAppLink.href = contentManagerLink(new URL("vendor/roads-app/MapCreatorRoads.zip", window.location.href).href);
      el.roadsAppNote.hidden = Boolean(job.summary && job.summary.roads > 1); // it shows nothing on joined roads yet
      el.download.hidden = false;
      showSummary(job.summary || {});
    }
    report.show(job);
  }

  // Say why a build failed, how to fix it, and mark where on the map; or clear all that. The words are the
  // server's (`refusals.explain`), set as text.
  function showProblem(problem) {
    if (state.bendMarker) {
      state.bendMarker.remove();
      state.bendMarker = null;
    }
    state.points.forEach((p) => p.node && p.node.classList.remove("marker-problem"));
    el.problem.hidden = !problem;
    if (!problem) return;
    el.problemTitle.textContent = problem.title;
    // A race track chosen by name has no points to move: the fault is ours to fix.
    const named = state.race && state.track && state.sentPoints === pointsKey();
    el.problemFix.textContent = named && !RETRYABLE.has(problem.kind)
      ? "There's nothing for you to change: this one is ours to fix. Try another race track for now." : problem.fix || "";
    el.problemMessage.textContent = problem.message || "";
    const at = Number.isFinite(problem.lon) && Number.isFinite(problem.lat) ? [problem.lon, problem.lat] : null;
    // The drawn point nearest the spot, if it's close: that's the one to drag.
    let near = null;
    if (at && !state.race) {
      state.points.forEach((p, i) => {
        const d = metresBetween([p.lng, p.lat], at);
        if (d <= PROBLEM_POINT_M && (!near || d < near.d)) near = { d, i, p };
      });
    }
    const where = [];
    if (near) {
      const role = pointRole(near.i, state.points.length);
      const name = role === "via" ? `point ${near.i + 1}` : `the ${role} point`;
      where.push(`It's at ${name}, ringed in red on the map.`);
    }
    else if (at) where.push("The spot is marked with ! on the map.");
    if (typeof problem.km === "number") where.push(`About ${problem.km} km along the route.`);
    el.problemWhere.textContent = where.join(" ");
    el.problemWhere.hidden = where.length === 0;
    if (!at || !state.map || typeof maplibregl === "undefined") return;
    if (near && near.p.node) near.p.node.classList.add("marker-problem");
    const node = document.createElement("span");
    node.className = "marker-bend marker-turn";
    node.textContent = "!";
    node.title = problem.title;
    // Beside the spot, not on it, when a point is there: the point has to stay visible and draggable.
    state.bendMarker = new maplibregl.Marker(near
      ? { element: node, anchor: "bottom-left", offset: [6, -6] }
      : { element: node, anchor: "center" })
      .setLngLat(at)
      .addTo(state.map);
    state.map.flyTo({ center: at, zoom: Math.max(state.map.getZoom(), 15) });
  }

  // Mark where the previewed route turns back on itself, or can't join another road; or clear the mark.
  function showTurnBack(turn, title = "The route turns back here") {
    if (state.turnMarker) {
      state.turnMarker.remove();
      state.turnMarker = null;
    }
    const ok = turn && Number.isFinite(turn.lon) && Number.isFinite(turn.lat);
    if (!ok || !state.map || typeof maplibregl === "undefined") return;
    // A badge beside the spot, not on it: the turn is often at a point, which has to stay visible and draggable.
    const node = document.createElement("span");
    node.className = "marker-bend marker-turn";
    node.textContent = "!";
    node.title = title;
    state.turnMarker = new maplibregl.Marker({ element: node, anchor: "bottom-left", offset: [6, -6] })
      .setLngLat([turn.lon, turn.lat])
      .addTo(state.map);
    // Take the person there, as for a tight bend: the spot is often a short way down a side street.
    state.map.flyTo({ center: [turn.lon, turn.lat], zoom: Math.max(state.map.getZoom(), 15) });
  }

  // Warn before anyone submits if no builder has been heard from lately. Nothing to say if this fails.
  async function checkBuilder() {
    try {
      const status = await api("/api/status");
      el.builderOffline.hidden = status.builder_online !== false;
    } catch (_) {
      el.builderOffline.hidden = true;
    }
  }

  function showSummary(summary) {
    const rows = [];
    if (typeof summary.title === "string") rows.push(["Road", summary.title]);
    if (typeof summary.length_m === "number") rows.push(["Length", formatKm(summary.length_m)]);
    if (summary.game === "beamng") {
      rows.push(["Game", "BeamNG.drive"]);
      if (typeof summary.season === "string") rows.push(["Season", summary.season[0].toUpperCase() + summary.season.slice(1)]);
    } else if (Array.isArray(summary.layouts)) {
      const names = summary.layouts.map((l) => l && l.name).filter((name) => typeof name === "string");
      if (names.length) rows.push(["Layouts", names.join("; ")]);
    }
    if (typeof summary.zip_mb === "number") rows.push(["Download size", `${summary.zip_mb} MB`]);
    el.summary.replaceChildren(...rows.flatMap(([term, value]) => {
      const dt = document.createElement("dt");
      dt.textContent = term;
      const dd = document.createElement("dd");
      dd.textContent = value;
      return [dt, dd];
    }));
    el.summary.hidden = rows.length === 0;
  }

  // ----- Cloudflare Turnstile (only when the server has it switched on) -----

  function loadTurnstile(siteKey) {
    el.turnstile.hidden = false;
    const script = document.createElement("script");
    script.src = TURNSTILE_SCRIPT;
    script.async = true;
    script.addEventListener("load", () => {
      if (!window.turnstile) return;
      state.turnstileWidget = window.turnstile.render(el.turnstile, {
        sitekey: siteKey,
        callback: (token) => {
          state.turnstileToken = token;
          updateSubmit();
        },
        "expired-callback": () => {
          state.turnstileToken = null;
          updateSubmit();
        },
        "error-callback": () => {
          state.turnstileToken = null;
          updateSubmit();
        },
      });
    });
    script.addEventListener("error", () => {
      showError("The anti-robot check couldn't load. Reload the page to try again.");
    });
    document.head.appendChild(script);
  }

  function resetTurnstile() {
    if (state.turnstileWidget !== null && window.turnstile) {
      state.turnstileToken = null;
      window.turnstile.reset(state.turnstileWidget);
    }
  }

  // ----- start -----

  async function init() {
    el.addCentre.addEventListener("click", () => {
      if (state.map) addPoint(state.map.getCenter());
    });
    el.topo.addEventListener("change", () => {
      if (state.mapReady) {
        state.map.setLayoutProperty("thelist-topo", "visibility", el.topo.checked ? "visible" : "none");
      }
    });
    el.clear.addEventListener("click", clearPoints);
    el.joinAdd.addEventListener("click", addRoad);
    el.joinBack.addEventListener("click", backToRoad);
    el.circuit.addEventListener("change", toggleCircuit);
    for (const radio of document.querySelectorAll('input[name="layouts"]')) {
      radio.addEventListener("change", () => { state.layoutsPicked = true; });
    }
    for (const radio of document.querySelectorAll('input[name="game"]')) {
      radio.checked = radio.value === "assetto_corsa"; // a reload can keep the last choice
      radio.addEventListener("change", showGameChoices);
    }
    for (const radio of document.querySelectorAll('input[name="mode"]')) {
      radio.checked = radio.value === "road"; // as with the boxes below: a reload can keep the last choice
      radio.addEventListener("change", () => pickMode(radio.value === "race"));
    }
    el.trackSearch.addEventListener("input", renderTracks);
    el.trackSearch.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      const buttons = el.trackList.querySelectorAll("button");
      if (buttons.length === 1) buttons[0].click();
    });
    el.trackChange.addEventListener("click", changeTrack);
    el.placeSearch.addEventListener("focus", () => {
      placeNames.open(mapBox()).catch(() => {}); // ready by the first letters
      // On a phone, with the panel under the map, leave room for what's found above the keyboard.
      if (window.matchMedia("(max-width: 899px)").matches) {
        el.placeFinder.scrollIntoView({ block: "start", behavior: "smooth" });
      }
    });
    el.placeSearch.addEventListener("input", () => {
      clearTimeout(state.placeTimer);
      state.placeTimer = setTimeout(findPlaces, PLACE_DELAY_MS);
    });
    el.placeSearch.addEventListener("keydown", async (event) => {
      if (event.key !== "Enter") return;
      const rows = await findPlaces();
      if (rows && rows.length) showPlace(rows[0]);
    });
    el.shareCopy.addEventListener("click", copyLink);
    el.trackByHand.addEventListener("click", trackByHand);
    el.twistyOpen.addEventListener("click", () => showTwisty(false));
    el.twistyChange.addEventListener("click", () => showTwisty(true));
    el.twistyBuild.addEventListener("click", () => {
      el.form.scrollIntoView({ block: "start", behavior: "smooth" });
      checkedInput("width").focus({ preventScroll: true });
    });
    el.twistyClose.addEventListener("click", () => {
      setMode(false);
      setHash(state.twisty ? routeHash() : "");
      (el.twistyCard.hidden ? el.twistyOpen : el.twistyChange).focus();
    });
    el.trackName.addEventListener("input", updateTrackId);
    el.form.addEventListener("submit", submitJob);
    el.overrideButton.addEventListener("click", buildAnyway);

    updateTrackId();
    el.circuit.checked = false; // a reload can keep the box ticked, before the page knows circuits can be built
    el.spectators.checked = false;
    el.humps.checked = false;
    el.lighter.checked = false;
    renderPoints();
    updateSubmit();
    state.map = initMap();
    el.placeFinder.hidden = !state.map || typeof placeNames === "undefined";
    if (state.map) twisty.offer();

    try {
      Object.assign(state.config, await api("/api/config"));
      if (typeof placeNames !== "undefined") placeNames.offer(state.config.regions.map((region) => region.bbox), state.config.names);
    } catch (err) {
      showError(err.message);
    }
    el.twistyOpen.hidden = !offersTwisty();
    el.circuitChoice.hidden = el.circuitInvite.hidden = !state.config.circuits;
    el.trackOther.hidden = !state.config.raceways;
    el.examplesLink.hidden = !state.config.example_tracks;
    updateRoads();
    showSpectatorsChoice();
    if (state.config.circuits) {
      try {
        setTracks(await api("/api/race-tracks"));
        el.modeChoice.hidden = false;
      } catch (_) {
        /* the page still builds roads */
      }
    }
    if (state.config.report_kinds) report.offer(state.config.report_kinds);
    openAddress();
    window.addEventListener("hashchange", openAddress);
    if (state.config.turnstile_site_key) loadTurnstile(state.config.turnstile_site_key);
    updateSubmit();
    checkBuilder();

    const resumed = JOB_HASH.exec(window.location.hash);
    if (resumed) trackJob(resumed[1]);
  }

  init();
})();
