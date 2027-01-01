/*
 * Finds roads, suburbs and towns by name, for the map page's search box.
 *
 * The names are plain files on this site (vendor/osm-names, written by scripts/make_place_names.py, and names/ for the
 * countries whose files are too big for the repository: a service keeps those itself), so no search
 * company sees what people look up. They're in order of the words in the names, like the volumes of an encyclopaedia,
 * and index.json has the first word of each: a search fetches the few that hold the words typed. A part of the world has a
 * folder of its own (`SETS`), so that nobody fetches another's.
 */
"use strict";

const placeNames = (() => {
  // The files, and the box they're for: [west, south, east, north]. `held`: as the service names a list it keeps itself.
  const SETS = [
    { folder: "vendor/osm-names/", box: [112, -48, 179, -9] },
    { folder: "vendor/osm-names-gb/", box: [-8.7, 49.8, 1.8, 60.9], village: "Village" },
    { folder: "names/osm-names-de/", held: "osm-names-de", box: [5.8, 47.2, 15.1, 55.1], village: "Village", umlauts: true },
  ];
  const MAX_FILES = 3; // for one word: the rest come as more of it is typed
  const MAX_WORDS = 8;
  const LONG_ROAD = 20; // hundreds of metres from its middle to its end: past this it's "Torquay to Lorne"
  // As `PLACES` in the script that writes the files, the most important first.
  const KINDS = ["City", "Town", "Town", "Suburb", "Place", "Place"];
  const VILLAGE = 2;
  // What people write short, or OpenStreetMap does.
  const SHORT = {
    ave: ["avenue"], av: ["avenue"], bch: ["beach"], blvd: ["boulevard"], bvd: ["boulevard"], cct: ["circuit"],
    ck: ["creek"], cl: ["close"], cr: ["crescent"], cres: ["crescent"], crt: ["court"], ct: ["court"], dr: ["drive"],
    e: ["east"], esp: ["esplanade"], fwy: ["freeway"], gdns: ["gardens"], gr: ["grove"], hts: ["heights"],
    hwy: ["highway"], ln: ["lane"],
    mt: ["mount"], mtn: ["mountain"], mwy: ["motorway"], n: ["north"], nth: ["north"], pde: ["parade"],
    pkwy: ["parkway"], pl: ["place"], pt: ["point", "port"], rd: ["road"], s: ["south"], sq: ["square"],
    st: ["street", "saint"], sth: ["south"], tce: ["terrace"], tk: ["track"], trk: ["track"], w: ["west"],
    mount: ["mt"], saint: ["st"], street: ["st"], tasmania: ["tas"], queensland: ["qld"], victoria: ["vic"],
  };
  const STATES = [["new south wales", "nsw"], ["western australia", "wa"], ["south australia", "sa"],
    ["northern territory", "nt"], ["australian capital territory", "act"], ["new zealand", "nz"]];

  let offered = SETS.slice(0, 1); // those for the places the service builds in (`offer`)
  let missing = []; // and those of them it hasn't got

  // Letters that are no plain letter with an accent, as people without them on the keyboard type them.
  const LETTERS = { ø: "o", æ: "ae", œ: "oe", ß: "ss", ł: "l", đ: "d", ð: "d", þ: "th", ı: "i", ς: "σ" };

  // The same rule as `words` in the script that writes the files.
  function words(text) {
    return text.normalize("NFKD").replace(/[\u0300-\u036f'’‘`]/g, "").toLowerCase()
      .replace(/[øæœßłđðþıς]/g, (letter) => LETTERS[letter]).match(/[a-z0-9α-ω]+/g) || [];
  }

  function meet(a, b) {
    return a[0] <= b[2] && a[2] >= b[0] && a[1] <= b[3] && a[3] >= b[1];
  }

  // Say where the service builds roads, as boxes: nothing is looked up anywhere else. `held`: the lists it keeps itself.
  function offer(boxes, held = []) {
    const wanted = SETS.filter((set) => boxes.some((box) => meet(box, set.box)));
    offered = wanted.filter((set) => !set.held || held.includes(set.held));
    missing = wanted.filter((set) => !offered.includes(set));
  }

  // Whether what's on the map is a country whose names the service hasn't got.
  function lacks(view) {
    return Boolean(view) && missing.some((set) => meet(view, set.box)) && !offered.some((set) => meet(view, set.box));
  }

  // The sets for what's on the map (a box, or null for anywhere), and the others.
  function sorted(view) {
    const seen = offered.filter((set) => !view || meet(view, set.box));
    return seen.length ? [seen, offered.filter((set) => !seen.includes(set))] : [offered, []];
  }

  async function fetchJson(name) {
    const response = await fetch(name);
    if (!response.ok) throw new Error(`${name}: ${response.status}`);
    return response.json();
  }

  // Fetch a set's index: the promise of it, asked for again after it failed.
  function openSet(set) {
    if (!set.index) {
      set.files = new Map(); // number -> the promise of its rows
      set.index = fetchJson(`${set.folder}index.json`).then((data) => (
        { first: data.first, suburbs: data.suburbs.map(([label, city]) => (
          { label, words: words(label), city: city === undefined ? [] : words(data.cities[city]) })) }));
      set.index.catch(() => { set.index = null; });
    }
    return set.index;
  }

  // Ahead of the first search.
  function open(view) {
    return Promise.all(sorted(view)[0].map(openSet));
  }

  function openFile(set, i, suburbs) {
    if (!set.files.has(i)) {
      const rows = fetchJson(`${set.folder}${String(i).padStart(3, "0")}.json`).then((data) => readRows(data, suburbs, set));
      set.files.set(i, rows);
      rows.catch(() => set.files.delete(i));
    }
    return set.files.get(i);
  }

  // A suburb's label in two: its name, and its state's code, or its county after a comma.
  function parts(label) {
    const comma = label.lastIndexOf(", ");
    const space = label.lastIndexOf(" ");
    return comma > 0 ? [label.slice(0, comma), label.slice(comma + 2)] : [label.slice(0, space), label.slice(space + 1)];
  }

  // A road's suburbs in words: "Launceston TAS", "Fitzroy, Carlton VIC", "Torquay to Lorne VIC", "Albury NSW to Wodonga VIC",
  // "Glossop to Bamford, Derbyshire".
  function roadWhere(suburbs, reach) {
    const long = reach >= LONG_ROAD && suburbs.length > 1;
    const shown = suburbs.slice(0, long ? 2 : 3).map((s) => s.label);
    const same = shown.every((label) => parts(label)[1] === parts(shown[0])[1]);
    return shown.map((label, i) => (same && i < shown.length - 1 ? parts(label)[0] : label))
      .join(long ? " to " : ", ");
  }

  function readRows(data, suburbs, set) {
    const kinds = KINDS.map((kind, i) => ((i === VILLAGE && set.village) || kind));
    const rows = data.places.map(([name, kind, lon, lat, reach, state, near]) => (
      { name, words: words(name), road: false, kind, lon: lon / 1e4, lat: lat / 1e4, reach_m: reach * 100,
        where: `${kinds[kind]}${near ? ` near ${near}` : ""}, ${state}`, near: [words(`${near} ${state}`)], city: [] }));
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
  // as well, that one comes first. `view` is what's on the map, as a box: another part of the world is looked in only
  // where nothing here fits. `more` means that there may be others once more is typed.
  async function search(text, inView, view) {
    const found = new Map(); // what has two of the words is in two files
    let more = false;
    for (const sets of sorted(view)) {
      if (found.size || more) break;
      for (const held of await Promise.all(sets.map((set) => look(set, text, inView, found)))) more = more || held;
    }
    return { rows: [...found.values()].sort(compare).map((f) => f.row), more };
  }

  // Put what a set has of that in `found`; whether it may have more.
  async function look(set, text, inView, found) {
    const { first, suburbs } = await openSet(set);
    let plain = ` ${words(text).join(" ")} `;
    for (const [state, code] of STATES) plain = plain.replace(` ${state} `, ` ${code} `);
    // "A 57" is the A57 too: the map writes a road's number in one piece, but "D 189 Track" in two.
    const joined = plain.replace(/ ([a-z]) (?=\d{1,4} )/g, " $1");
    // Without an umlaut on the keyboard, "Münchner" is typed "Muenchner".
    const bare = set.umlauts ? joined.replace(/([aou])e/g, "$1") : joined;
    const ways = [...new Set([plain, joined, bare])].map((way) => way.trim().split(" ").filter(Boolean).slice(0, MAX_WORDS));
    let more = false;
    const wanted = new Set();
    for (const typed of ways) {
      for (const word of typed) {
        if (SHORT[word] && word.length < 5 && typed.length > 1) continue; // "St Kilda" is found by its other word
        const holding = filesWith(word, first);
        const few = holding.slice(0, word.length > 2 ? MAX_FILES : 1);
        more = more || few.length < holding.length;
        few.forEach((i) => wanted.add(i));
      }
    }
    const asked = ways.map((typed) => typed.map((word) => [word, ...(SHORT[word] || [])]));
    for (const rows of await Promise.all([...wanted].map((i) => openFile(set, i, suburbs)))) {
      for (const row of rows) {
        const how = asked.map((way) => fit(row, way, inView)).find(Boolean);
        if (how) found.set(`${row.name}|${row.kind}|${row.lon}|${row.lat}`, { row, fit: how });
      }
    }
    return more;
  }

  return { lacks, offer, open, search, words };
})();

if (typeof module !== "undefined") module.exports = placeNames; // for tests/test_place_names.py
