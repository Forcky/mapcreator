import hashlib
import re
from pathlib import Path

from fastapi.testclient import TestClient

import mapcreator.service
from mapcreator.service.api import create_app
from mapcreator.service.settings import ServiceSettings

STATIC = Path(mapcreator.service.__file__).parent / "static"
VENDOR = STATIC / "vendor"

# Must match THIRD_PARTY_NOTICES.md. A change here means the vendored library changed.
MAPLIBRE_SHA256 = {
    "maplibre-gl.js": "8b2c6bfadb8cc2d720aea2816ac368e51ab75dbb81ee3fac2f8b97256ebd1585",
    "maplibre-gl.css": "ab1e70d59ec40465bae7e7030da2f3ccf28133fd502e62bd598eefbadfd7a732",
    "LICENSE.txt": "ee5fc05a0677eaf69601d2c7db0d9ecd6cc27c3abc1d0733bc9ed34707cf8ef2",
}


def test_vendored_files_have_no_source_map_links():
    """Source maps aren't shipped, and a dangling link makes browsers fetch a file that 404s."""
    files = [p for p in VENDOR.rglob("*") if p.is_file()]
    assert files, "nothing vendored"
    assert [p.name for p in files if b"sourceMappingURL" in p.read_bytes()] == []


def test_maplibre_is_the_recorded_release_with_its_licence():
    folder = VENDOR / "maplibre-gl"
    assert {p.name for p in folder.iterdir()} == set(MAPLIBRE_SHA256)
    for name, digest in MAPLIBRE_SHA256.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name


INDEX = STATIC / "index.html"


def test_page_has_no_inline_script_or_style():
    """The CSP forbids inline script and style, so the page must not depend on any."""
    html = INDEX.read_text(encoding="utf-8")
    scripts = re.findall(r"<script\b([^>]*)>(.*?)</script>", html, flags=re.S | re.I)
    assert scripts and all('src="' in attrs and body.strip() == "" for attrs, body in scripts)
    assert not re.search(r"<style\b", html, re.I)
    assert not re.search(r"\sstyle\s*=", html, re.I)
    assert not re.search(r"\son[a-z]+\s*=", html, re.I)  # onclick= and friends
    assert "javascript:" not in html.lower()


def test_every_choice_on_the_form_is_a_job_option_the_script_sends():
    """Each radio group is a Job field, each value one it accepts, the checked one its default, and app.js sends it."""
    from mapcreator.job import Job

    html = INDEX.read_text(encoding="utf-8")
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    radios = re.findall(r'<input type="radio" name="([a-z_]+)" value="([a-z_0-9]+)"( checked)?>', html)
    groups: dict[str, list] = {}
    for name, value, checked in radios:
        groups.setdefault(name, []).append((value, bool(checked)))
    groups.pop("mode")  # a road or a race track: which part of the page shows, not a job option
    groups.pop("game", None)  # sent as `beamng` (below)
    groups.pop("season", None)  # sent with it
    assert {"width", "layouts", "signals"} <= set(groups)
    for name, values in groups.items():
        default = Job.model_fields[name].default
        assert [v for v, checked in values if checked] == [default.value]
        for value, _ in values:
            Job.model_validate({"track_id": "t", "waypoints": [{"lon": 147.3, "lat": -42.8},
                                                                {"lon": 147.31, "lat": -42.8}], name: value})
        assert f'{name}: checkedValue("{name}")' in script


def test_page_references_only_files_that_exist():
    html = INDEX.read_text(encoding="utf-8")
    local = [ref for ref in re.findall(r'(?:src|href)="([^"]+)"', html)
             if not ref.startswith(("https://", "#", "data:"))]
    assert local
    assert [ref for ref in local if not (STATIC / ref.partition("#")[0]).is_file()] == []
    for page, _, place in (ref.partition("#") for ref in local):
        assert not place or f'id="{place}"' in (STATIC / page).read_text(encoding="utf-8"), place


def test_script_never_parses_api_text_as_html():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert risky not in js, risky


def test_when_the_preview_is_down_the_page_still_lets_people_build_and_says_what_that_means():
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    start = js.index("if (err.status === 0 || err.status === 503) {")
    branch = js[start:js.index("} else {", start)]
    assert "state.routeUsable = true;" in branch
    # It says the route wasn't checked, and that a refusal won't count (`db.is_route_refusal`).
    for words in ("this route hasn't been checked", "if it's refused, it won't count towards your daily limit"):
        assert words in branch, words


def test_every_element_the_script_looks_up_is_on_the_page():
    html = INDEX.read_text(encoding="utf-8")
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'\$\("([a-z0-9-]+)"\)', script))
    assert {"problem", "problem-title", "problem-fix", "problem-message"} <= ids
    assert [i for i in sorted(ids) if f'id="{i}"' not in html] == []


def test_a_refused_road_isnt_sent_again_unchanged():
    """A road the build refused as drawn holds the build button until a point moves (21 Dec 2026: one road was sent
    five times in three minutes), and the page shows the server's title, fix and spot for the failure."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "state.refusedPoints = state.sentPoints" in script
    assert "state.refusedPoints === pointsKey()" in script
    assert "job.problem" in script and "problem.fix" in script and "marker-problem" in script


def test_static_files_are_served_with_the_security_headers(tmp_path):
    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads", ip_salt="s")
    client = TestClient(create_app(settings, router=object()))
    page = client.get("/")
    assert page.status_code == 200 and '<div id="map"' in page.text
    assert page.headers["content-type"].startswith("text/html")
    csp = page.headers["Content-Security-Policy"]
    assert "script-src 'self';" in csp and "unsafe-inline" not in csp and "frame-ancestors 'none'" in csp
    assert page.headers["X-Content-Type-Options"] == "nosniff"
    for path, kind in (("/app.js", "javascript"), ("/style.css", "text/css"),
                       ("/vendor/maplibre-gl/maplibre-gl.js", "javascript")):
        r = client.get(path)
        assert r.status_code == 200 and kind in r.headers["content-type"], path
        assert r.headers["Content-Security-Policy"] == csp


ABOUT = STATIC / "about.html"


def test_about_page_runs_no_script_and_links_only_to_what_exists():
    html = ABOUT.read_text(encoding="utf-8")
    assert not re.search(r"<script\b|<style\b|\sstyle\s*=|\son[a-z]+\s*=", html, re.I)
    assert "javascript:" not in html.lower()
    local = [ref for ref in re.findall(r'(?:src|href)="([^"]+)"', html)
             if not ref.startswith(("https://", "#", "data:")) and not ref.partition("#")[0].endswith("/")]
    assert local and [ref for ref in local if not (STATIC / ref).is_file()] == []
    # The map page links to it, and it says what is kept about people.
    assert 'href="about.html"' in INDEX.read_text(encoding="utf-8")
    for promise in ("no cookies", "30 days", "two days", "Kunos"):
        assert promise in html, promise


def test_about_page_is_served_with_the_security_headers(tmp_path):
    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads", ip_salt="s")
    client = TestClient(create_app(settings, router=object()))
    page = client.get("/about.html")
    assert page.status_code == 200 and "Privacy" in page.text
    assert "unsafe-inline" not in page.headers["Content-Security-Policy"]


def test_pages_are_never_cached_and_name_assets_by_their_contents(tmp_path):
    import hashlib
    import re as _re

    from fastapi.testclient import TestClient

    from mapcreator.service.api import IMMUTABLE, create_app
    from mapcreator.service.settings import ServiceSettings

    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "dl", download_base="/dl",
                               worker_token="w" * 40, ip_salt="s")
    client = TestClient(create_app(settings, router=object()))
    static = Path(__file__).parents[1] / "src" / "mapcreator" / "service" / "static"
    v = hashlib.sha256((static / "app.js").read_bytes()).hexdigest()[:10]
    for path in ("/", "/index.html"):
        r = client.get(path)
        assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
        assert f'src="app.js?v={v}"' in r.text and _re.search(r'href="style\.css\?v=[0-9a-f]{10}"', r.text)
        assert _re.search(r'src="vendor/maplibre-gl/maplibre-gl\.js\?v=[0-9a-f]{10}"', r.text)
    about = client.get("/about.html")
    assert about.headers["cache-control"] == "no-cache" and "style.css?v=" in about.text
    assert "Content-Security-Policy" in about.headers  # the security headers still apply
    assert client.get(f"/app.js?v={v}").headers["cache-control"] == IMMUTABLE
    assert client.get("/app.js").headers["cache-control"] == "no-cache"  # unversioned: always revalidated
    assert client.get("/app.js?v=0000000000").headers["cache-control"] == "no-cache"  # an old name
    assert client.get("/api/health").headers["cache-control"] == "no-store"


def test_pages_name_their_public_address_as_canonical_when_it_is_known(tmp_path):
    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads", ip_salt="s",
                               public_url="https://app.example.org")
    client = TestClient(create_app(settings, router=object()))
    for path in ("/", "/index.html"):
        assert '<link rel="canonical" href="https://app.example.org/">' in client.get(path).text, path
    assert '<link rel="canonical" href="https://app.example.org/about.html">' in client.get("/about.html").text
    # Without a public address the pages carry none, rather than a guess.
    bare = TestClient(create_app(ServiceSettings(db_path=tmp_path / "b.sqlite3", storage_dir=tmp_path / "d2",
                                                 ip_salt="s"), router=object()))
    assert 'rel="canonical"' not in bare.get("/").text


def test_robots_and_sitemap_list_the_pages_at_the_public_address(tmp_path):
    settings = ServiceSettings(db_path=tmp_path / "jobs.sqlite3", storage_dir=tmp_path / "downloads", ip_salt="s",
                               public_url="https://app.example.org/")
    client = TestClient(create_app(settings, router=object()))
    robots = client.get("/robots.txt")
    assert robots.status_code == 200 and robots.headers["content-type"].startswith("text/plain")
    assert "Disallow" not in robots.text and "Sitemap: https://app.example.org/sitemap.xml" in robots.text
    sitemap = client.get("/sitemap.xml")
    assert sitemap.status_code == 200 and sitemap.headers["content-type"].startswith("application/xml")
    import xml.etree.ElementTree as ET
    ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    locs = [e.text for e in ET.fromstring(sitemap.content).findall("s:url/s:loc", ns)]
    assert locs == ["https://app.example.org/", "https://app.example.org/about.html"]
    # Every page in the sitemap is one the app serves.
    for loc in locs:
        assert client.get(loc.removeprefix("https://app.example.org")).status_code == 200


def test_pages_have_a_title_description_and_icon_for_search_results():
    for page in (INDEX, ABOUT):
        html = page.read_text(encoding="utf-8")
        title = re.search(r"<title>(.*?)</title>", html).group(1)
        desc = re.search(r'<meta name="description" content="([^"]+)">', html).group(1)
        assert "Assetto Corsa" in title and 50 <= len(desc) <= 160, page.name
        assert 'href="favicon.svg"' in html and (STATIC / "favicon.svg").is_file()


def test_a_race_track_is_built_the_other_way_round_only_when_asked_for():
    """The page's own default is both directions; a preview with a race track ticks the raced one alone, unless the
    person has picked for themselves."""
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    start = script.index("function setRaceTrack(")
    body = script[start:script.index("\n  }\n", start)]
    assert "!state.layoutsPicked" in body and 'oneWay ? "forward" : "both"' in body
    assert "const oneWay = raceTrack || isClimb();" in body
    assert "setRaceTrack(preview.race_track || null)" in script and "state.layoutsPicked = true" in script


def test_spectators_are_offered_on_a_race_track_but_not_another_circuit():
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "!state.config.spectators || (isCircuit() && !state.raceTrack)" in script
    body = script[script.index("function setRaceTrack"):]
    assert "showSpectatorsChoice()" in body[:body.index("\n  }\n")]


def test_lighter_trees_are_offered_for_any_track_once_the_builder_can_build_them():
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "el.lighterChoice.hidden = !state.config.lighter_trees;" in script
    assert "if (el.lighter.checked && !el.lighterChoice.hidden) job.lighter_trees = true;" in script
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    assert '<fieldset id="lighter-choice" hidden>' in html and 'id="lighter-toggle"' in html


def test_beamng_is_offered_once_the_builder_can_build_it_and_hides_the_other_games_choices():
    from mapcreator.job import Season

    html, script = INDEX.read_text(encoding="utf-8"), (STATIC / "app.js").read_text(encoding="utf-8")
    assert '<fieldset id="game-choice" hidden>' in html and "el.gameChoice.hidden = !state.config.beamng;" in script
    assert re.findall(r'name="game" value="([a-z_]+)"( checked)?', html) == [("assetto_corsa", " checked"), ("beamng", "")]
    sent = script[script.index("if (isBeamng()) {"):]
    sent = sent[:sent.index("\n    }\n")]
    seasons = re.findall(r'name="season" value="([a-z_]+)"( checked)?', html)
    assert [s for s, _ in seasons] == list(Season) and [s for s, checked in seasons if checked] == [Season.SUMMER]
    assert '<fieldset id="season-choice" hidden' in html and "el.seasonChoice.hidden = !beamng;" in script
    assert 'job.season = checkedValue("season");' in sent
    assert "job.beamng = true;" in sent and 'job.signals = "cycling";' in sent and "job.layouts = " in sent
    roads = script[script.index("function updateRoads("):]
    roads = roads[:roads.index("\n  }\n")]
    assert "showGameChoices();" in roads and "roads.length > 1" in sent  # roads joined in one map are driven one way each
    assert '<p id="joined-beamng" hidden>' in html and "el.joinedLayouts.hidden = beamng;" in script
    # What's made for one game says nothing of the other's installer.
    assert "el.contentManagerLink.hidden = el.acInstall.hidden = el.acByHand.hidden = beamng;" in script
    steps = html[html.index('<div id="beamng-install" hidden>'):html.index('<div id="ac-install">')]
    assert "Manage User Folder" in steps and "mods" in steps and "Content Manager" not in steps


def test_a_race_track_chosen_by_name_sends_its_own_points_and_none_of_a_roads_choices():
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    sampled = script[script.index("function jobWaypoints("):]
    assert "if (state.race) return waypoints();" in sampled[:sampled.index("const cum")]
    submit = script[script.index("async function submitJob("):]
    submit = submit[:submit.index("await send(")]
    assert "delete job.width" in submit and "delete job.signals" in submit and "isCircuit()" in submit
