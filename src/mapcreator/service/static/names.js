/*
 * Finds roads, suburbs and towns by name, for the map page's search box.
 *
 * The names are plain files on this site (vendor/osm-names, written by scripts/make_place_names.py), so no search
 * company sees what people look up. They're in order of the words in the names, like the volumes of an encyclopaedia,
 * and index.json has the first word of each: a search fetches the few that hold the words typed.
 */
"use strict";

const placeNames = (() => {
  const FOLDER = "vendor/osm-names/";
  const MAX_FILES = 3; // for one word: the rest come as more of it is typed
  const MAX_WORDS = 8;
  const LONG_ROAD = 20; // hundreds of metres from its middle to its end: past this it's "Torquay to Lorne"
  // As `PLACES` in the script that writes the files, the most important first.
  const KINDS = ["City", "Town", "Town", "Suburb", "Place", "Place"];
  // What people write short, or OpenStreetMap does.
  const SHORT = {
    ave: ["avenue"], av: ["avenue"], bch: ["beach"], blvd: ["boulevard"], bvd: ["boulevard"], cct: ["circuit"],
    ck: ["creek"], cl: ["close"], cr: ["crescent"], cres: ["crescent"], crt: ["court"], ct: ["court"], dr: ["drive"],
    e: ["east"], esp: ["esplanade"], fwy: ["freeway"], gr: ["grove"], hts: ["heights"], hwy: ["highway"], ln: ["lane"],
    mt: ["mount"], mtn: ["mountain"], mwy: ["motorway"], n: ["north"], nth: ["north"], pde: ["parade"],
    pkwy: ["parkway"], pl: ["place"], pt: ["point", "port"], rd: ["road"], s: ["south"], sq: ["square"],
    st: ["street", "saint"], sth: ["south"], tce: ["terrace"], tk: ["track"], trk: ["track"], w: ["west"],
    mount: ["mt"], saint: ["st"], street: ["st"], tasmania: ["tas"], queensland: ["qld"], victoria: ["vic"],
  };
  const STATES = [["new south wales", "nsw"], ["western australia", "wa"], ["south australia", "sa"],
    ["northern territory", "nt"], ["australian capital territory", "act"], ["new zealand", "nz"]];

  let index = null; // the promise of index.json
  const files = new Map(); // number -> the promise of its rows

  // The same rule as `words` in the script that writes the files.
  function words(text) {
    return text.normalize("NFKD").replace(/[\u0300-\u036f'’‘`]/g, "").toLowerCase().match(/[a-z0-9]+/g) || [];
  }

  async function fetchJson(name) {
    const response = await fetch(FOLDER + name);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    return response.json();
  }

  // Fetch the index ahead of the first search, or again after it failed.
  function open() {
    if (!index) {
      index = fetchJson("index.json").then((data) => (
        { first: data.first, suburbs: data.suburbs.map(([label, city]) => (
          { label, words: words(label), city: city === undefined ? [] : words(data.cities[city]) })) }));
      index.catch(() => { index = null; });
    }
    return index;
  }

  function openFile(i, suburbs) {
    if (!files.has(i)) {
      const rows = fetchJson(`${String(i).padStart(3, "0")}.json`).then((data) => readRows(data, suburbs));
      files.set(i, rows);
      rows.catch(() => files.delete(i));
    }
    return files.get(i);
  }

  // A road's suburbs in words: "Launceston TAS", "Fitzroy, Carlton VIC", "Torquay to Lorne VIC", "Albury NSW to Wodonga VIC".
  function roadWhere(suburbs, reach) {
    const long = reach >= LONG_ROAD && suburbs.length > 1;
    const shown = suburbs.slice(0, long ? 2 : 3).map((s) => s.label);
    const state = (label) => label.slice(label.lastIndexOf(" ") + 1);
    const same = shown.every((label) => state(label) === state(shown[0]));
    return shown.map((label, i) => (same && i < shown.length - 1 ? label.slice(0, label.lastIndexOf(" ")) : label))
      .join(long ? " to " : ", ");
  }

  function readRows(data, suburbs) {
    const rows = data.places.map(([name, kind, lon, lat, reach, state, near]) => (
      { name, words: words(name), road: false, kind, lon: lon / 1e4, lat: lat / 1e4, reach_m: reach * 100,
        where: `${KINDS[kind]}${near ? ` near ${near}` : ""}, ${state}`, near: [words(`${near} ${state}`)], city: [] }));
    for (const [name, ...roads] of data.roads) {
      const its = words(name);
      for (const [lon, lat, reach, ...passes] of roads) {
        const through = passes.map((i) => suburbs[i]);
        rows.push({ name, words: its, road: true, kind: KINDS.length, lon: lon / 1e4, lat: lat / 1e4,
          reach_m: reach * 100, where: roadWhere(through, reach), near: through.map((s) => s.words),
          city: through.map((s) => s.city) });
      }
    }
    return rows;
  }

  // Which files hold the words starting with `word`: numbers, first to last.
  function filesWith(word, first) {
    const from = Math.max(0, first.findLastIndex((w) => w <= word));
    let to = from;
    while (to + 1 < first.length && first[to + 1].startsWith(word)) to++;
    return Array.from({ length: to - from + 1 }, (_, i) => from + i);
  }

  // Whether any word in these lists starts with one of `forms`.
  function starts(lists, forms) {
    return lists.some((ws) => ws.some((w) => forms.some((form) => w.startsWith(form))));
  }

  // How well a row fits, as numbers to sort by, the lowest first; or null if a word typed is nowhere in it.
  function fit(row, asked, inView) {
    const used = new Set();
    let last = -1;
    let jumbled = 0;
    let unfinished = 0;
    let elsewhere = 0; // words that aren't the name's but its suburb's, or its city's
    for (const forms of asked) {
      let at = row.words.findIndex((w, i) => !used.has(i) && forms.includes(w));
      if (at < 0) {
        at = row.words.findIndex((w, i) => !used.has(i) && forms.some((form) => w.startsWith(form)));
        if (at >= 0) unfinished++;
      }
      if (at >= 0) {
        used.add(at);
        if (at < last) jumbled = 1;
        last = at;
      } else if (starts(row.near, forms)) elsewhere += 1;
      else if (starts(row.city, forms)) elsewhere += 2;
      else return null;
    }
    // Every road in Launceston isn't an answer to "Launceston": some of what's typed must be the name's own.
    if (!used.size) return null;
    return [row.words.length - used.size, elsewhere, jumbled, unfinished, inView && inView(row) ? 0 : 1, row.kind, -row.reach_m];
  }

  function compare(a, b) {
    for (let i = 0; i < a.fit.length; i++) if (a.fit[i] !== b.fit[i]) return a.fit[i] - b.fit[i];
    return a.row.name.localeCompare(b.row.name) || a.row.where.localeCompare(b.row.where);
  }

  // What's called that, the best first. `inView(row)` says whether a place is on the map as it stands: of two that fit
  // as well, that one comes first. `more` means that there may be others once more is typed.
  async function search(text, inView) {
    const { first, suburbs } = await open();
    let plain = ` ${words(text).join(" ")} `;
    for (const [state, code] of STATES) plain = plain.replace(` ${state} `, ` ${code} `);
    const typed = plain.trim().split(" ").filter(Boolean).slice(0, MAX_WORDS);
    let more = false;
    const wanted = new Set();
    for (const word of typed) {
      if (SHORT[word] && word.length < 5 && typed.length > 1) continue; // "St Kilda" is found by its other word
      const holding = filesWith(word, first);
      const few = holding.slice(0, word.length > 2 ? MAX_FILES : 1);
      more = more || few.length < holding.length;
      few.forEach((i) => wanted.add(i));
    }
    const asked = typed.map((word) => [word, ...(SHORT[word] || [])]);
    const found = new Map(); // what has two of the words is in two files
    for (const rows of await Promise.all([...wanted].map((i) => openFile(i, suburbs)))) {
      for (const row of rows) {
        const how = fit(row, asked, inView);
        if (how) found.set(`${row.name}|${row.kind}|${row.lon}|${row.lat}`, { row, fit: how });
      }
    }
    return { rows: [...found.values()].sort(compare).map((f) => f.row), more };
  }

  return { open, search, words };
})();

if (typeof module !== "undefined") module.exports = placeNames; // for tests/test_place_names.py
