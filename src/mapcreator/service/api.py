"""The public web API, the worker API and the map page, in one FastAPI app.

The public side accepts a `mapcreator.job.Job` (numbers, enums and booleans)
and nothing else, so nobody on the internet can hand the worker a URL, a path
or free text. Abuse controls sit in front of the queue: a Turnstile challenge,
a global queue cap, a per-IP daily limit, and de-duplication, so asking twice
for the same road returns the first job rather than building it again.

The worker side is guarded by a bearer token in ASGI middleware, ahead of
routing, so a caller without the token learns nothing about it, not even the
request shapes that FastAPI's validation errors would describe. With no token
configured the worker API answers 404 like any unknown path. The list of the
faults people report (`reports`) is guarded the same way, by a key of its own.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import math
import logging
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi import Path as PathParam
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from mapcreator import __version__, buildinfo
from mapcreator.job import (MAX_JOINED_KM, MAX_JOINED_ROADS, MAX_SNAP_M, MAX_WAYPOINTS, Job, JoinedRoad, Waypoint,
                            check_circuit, public_track_id, straight_line_m)
from mapcreator.pipeline import STAGE_NAMES
from mapcreator.providers.venues import catalogue
from mapcreator.regions import REGIONS
from mapcreator.service import example_tracks, joined, refusals, reports, road_of_the_week
from mapcreator.service.db import JobRecord, JobStore, track_hash
from mapcreator.service.routing import (CatalogueRouter, CircuitRouter, DevRouter, GraphHopperRouter, OutOfArea,
                                        RoutePreview, Router, RouterUnavailable, RoutingError, check_region)
from mapcreator.service.routing import guide as routing_guide
from mapcreator.service.routing import line_ends, on_preview
from mapcreator.service.settings import ServiceSettings
from mapcreator.service.storage import LocalStorage, Storage, check_key, download_headers, storage_for
from mapcreator.service.turnstile import MAX_TOKEN_LENGTH, CloudflareTurnstile, Verifier

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
JOB_ID = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
WORKER_PREFIX = "/api/worker"
REPORTS_PREFIX = "/api/reports"  # the maintainer's list; people send theirs to /api/jobs/<id>/reports
# A job is a few hundred bytes; anything near this is not a job.
MAX_BODY_BYTES = 64 * 1024
MAX_ERROR_CHARS = 500
MAX_SUMMARY_BYTES = 16 * 1024
# An idle worker asks for work every 15 s and a busy one heartbeats every 30 s, so a worker that hasn't
# been heard from in this long is offline (stopped, or its machine or network is down).
BUILDER_ONLINE_S = 120.0

# Hosts the map page loads from: the OpenFreeMap style, tiles, glyphs and sprites, and theLIST's
# topographic tiles. Listed by name so nothing else can be fetched, even by injected markup.
MAP_HOSTS = ("https://tiles.openfreemap.org", "https://services.thelist.tas.gov.au")
TURNSTILE_HOST = "https://challenges.cloudflare.com"


# ----- request bodies -----

class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job: Job
    turnstile_token: str | None = Field(default=None, max_length=MAX_TOKEN_LENGTH)


class PreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    waypoints: list[Waypoint] = Field(min_length=2, max_length=MAX_WAYPOINTS)
    circuit: bool = False  # the points go round a loop, the last the first again (`Job.circuit`)
    # The roads drawn before this one, which it's to join (`Job.joined`): each one's points, as its own preview gave them.
    joins: list[Annotated[list[Waypoint], Field(min_length=2, max_length=MAX_WAYPOINTS)]] | None = Field(
        default=None, min_length=1, max_length=MAX_JOINED_ROADS - 1)

    @model_validator(mode="after")
    def _circuit_closes(self) -> PreviewRequest:
        if self.circuit:
            check_circuit(self.waypoints)
            if self.joins:
                raise ValueError("a circuit can't join other roads")
        return self


class ReportRequest(BaseModel):
    """A fault on a finished track (`reports`): a spot and a choice from the list, and nothing typed."""
    model_config = ConfigDict(extra="forbid")

    kind: Literal[tuple(reports.KINDS)]
    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=90)
    turnstile_token: str | None = Field(default=None, max_length=MAX_TOKEN_LENGTH)


class ReportUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    done: bool


class WorkerLease(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker_id: str = Field(pattern=r"^[A-Za-z0-9_-]{16,64}$")


class ClaimRequest(BaseModel):
    """What the worker asking for a job can build beyond a plain road with two ends (`worker.BUILDS`). A worker from before
    circuits says nothing, and one newer than the web app may name things it doesn't know."""

    builds: list[Annotated[str, Field(max_length=32)]] = Field(default_factory=list, max_length=32)


class HeartbeatRequest(WorkerLease):
    stage: Literal[STAGE_NAMES] | None = None  # the build stage now running


class JobResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str
    summary: dict[str, Any] = Field(default_factory=dict)

    @field_validator("key")
    @classmethod
    def _key(cls, key: str) -> str:
        return check_key(key)

    @field_validator("summary")
    @classmethod
    def _small(cls, summary: dict[str, Any]) -> dict[str, Any]:
        if len(json.dumps(summary)) > MAX_SUMMARY_BYTES:
            raise ValueError("summary is too large")
        return summary


class CompleteRequest(WorkerLease):
    result: JobResult


class TightBendDetail(BaseModel):
    model_config = ConfigDict(extra="forbid")

    radius_m: float = Field(ge=0, le=1000)
    along_m: float = Field(ge=0, le=100_000)
    lon: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=90)
    overridable: bool


class RouteRefusalDetail(BaseModel):
    """Which refusal of the route as drawn (`refusals.TEXT`), the job's waypoint it's about, and where."""
    model_config = ConfigDict(extra="forbid")

    kind: str = Field(max_length=40)
    point: int | None = Field(default=None, ge=0, le=MAX_WAYPOINTS)
    point_end: Literal["start", "finish", "both"] | None = None
    along_m: float | None = Field(default=None, ge=0, le=100_000)
    lon: float | None = Field(default=None, ge=-180, le=180)
    lat: float | None = Field(default=None, ge=-90, le=90)

    @field_validator("kind")
    @classmethod
    def _known(cls, kind: str) -> str:
        if kind not in refusals.DETAIL_KINDS:
            raise ValueError("unknown refusal")
        return kind


class FailRequest(WorkerLease):
    error: str = Field(max_length=20_000)
    # A failure the page can act on: a bend too tight to drive, or the route refused as drawn, and where.
    code: Literal["tight_bend", "route"] | None = None
    detail: TightBendDetail | RouteRefusalDetail | None = None

    @model_validator(mode="after")
    def _detail_fits_code(self) -> FailRequest:
        want = {"tight_bend": TightBendDetail, "route": RouteRefusalDetail}.get(self.code or "")
        if self.detail is not None and not isinstance(self.detail, want or ()):
            raise ValueError("the detail doesn't go with the code")
        return self


# ----- helpers -----

def _iso(t: float | None) -> str | None:
    if t is None:
        return None
    return datetime.fromtimestamp(t, UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


HOSTED_ID = re.compile(r"^mc_(?P<base>[a-z0-9_]*?)_[0-9a-f]{8}$")


def _retry_job(job: dict) -> dict:
    """The job to submit to build a failed road anyway: the same road and options, the name it was given."""
    m = HOSTED_ID.match(job.get("track_id", ""))
    name = (m.group("base") if m else job.get("track_id", "")) or "road"
    if job.get("joined"):  # without the roads' paths, which are ours to find again: they'd be too much to send
        job = {k: v for k, v in job.items() if k != "guide"}
        job["joined"] = [{"waypoints": road["waypoints"]} for road in job["joined"]]
    return {**job, "track_id": name, "allow_tight_bends": True}


def _clean_error(text: str) -> str:
    """One line of plain text, short enough to show on the page."""
    text = " ".join(text.split())
    return text if len(text) <= MAX_ERROR_CHARS else text[:MAX_ERROR_CHARS - 1] + "…"


def describe_validation_errors(errors: Sequence[dict]) -> str:
    """Pydantic's errors as one readable sentence, without echoing the submitted values back."""
    parts = []
    for err in errors[:3]:
        where = ".".join(str(p) for p in err.get("loc", ()) if p != "body")
        msg = str(err.get("msg", "invalid value"))
        parts.append(f"{where}: {msg}" if where else msg)
    more = f" (and {len(errors) - 3} more)" if len(errors) > 3 else ""
    return "The request wasn't valid. " + "; ".join(parts) + more + "."


class ShownRoutes:
    """The previews lately shown, so a job is built along the very line the person saw. Asked again through the
    points the page sampled along that line, the router can take another road between them, or put one of them on the
    wrong side of a divided road and turn round there. Kept in memory for an hour, never written or logged; without
    one (the web app restarted, or runs as several processes) the router is asked again."""

    MAX_ROUTES = 500
    KEEP_S = 3600.0

    def __init__(self, *, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._shown: dict[tuple, tuple[float, list[Waypoint], RoutePreview]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _key(points: Sequence[Waypoint], circuit: bool) -> tuple:
        return circuit, *((round(p.lon, 6), round(p.lat, 6)) for p in (points[0], points[-1]))

    def add(self, asked: Sequence[Waypoint], preview: RoutePreview, *, circuit: bool = False) -> None:
        if "too_short" in preview or "turns_back" in preview:
            return
        points = [Waypoint(**w) for w in preview["waypoints"]] if "waypoints" in preview else list(asked)
        now = self._clock()
        with self._lock:
            self._shown.pop(self._key(points, circuit), None)
            self._shown[self._key(points, circuit)] = (now, points, preview)
            for key in [k for k, (t, _, _) in self._shown.items() if now - t > self.KEEP_S]:
                del self._shown[key]
            while len(self._shown) > self.MAX_ROUTES:
                del self._shown[next(iter(self._shown))]

    def find(self, waypoints: Sequence[Waypoint], *, circuit: bool = False) -> RoutePreview | None:
        """The preview a job's points were taken from: the same ends, and the rest its own points or on its line."""
        with self._lock:
            found = self._shown.get(self._key(waypoints, circuit))
        if found is None or self._clock() - found[0] > self.KEEP_S:
            return None
        _, points, preview = found
        if list(waypoints) == points or on_preview(preview, waypoints):
            return {k: v for k, v in preview.items() if k != "waypoints"}
        return None


class RateLimiter:
    """A sliding-window count per key, kept in memory.

    The web app is meant to run as one process. If it ever runs as several,
    each keeps its own count, which only loosens the limit.
    """

    MAX_KEYS = 10_000

    def __init__(self, limit: int, window_s: float, *, clock: Callable[[], float] = time.monotonic):
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self._clock()
        cutoff = now - self.window_s
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            if len(self._hits) > self.MAX_KEYS:
                self._hits = {k: q for k, q in self._hits.items() if q and q[-1] > cutoff}
                if len(self._hits) > self.MAX_KEYS // 2:
                    # A flood of distinct addresses inside one window: keep the most recent half. Forgotten
                    # keys start afresh, which loosens the limit only while the flood lasts, and the next
                    # sweep is half the cap away, so the cost per request stays small.
                    newest = sorted(self._hits.items(), key=lambda kv: kv[1][-1])[-(self.MAX_KEYS // 2):]
                    self._hits = dict(newest)
            return True


class ClientIdentity:
    """Who is asking, as a keyed hash of their address. Raw addresses are never stored.

    The address is the socket peer, unless the peer is a configured trusted
    proxy, in which case the configured header names the client (its last
    entry, which is the one that proxy added). IPv6 clients are counted per
    /64, since one connection usually has a whole /64 to rotate through.

    A wrong trusted-proxy address fails quietly: every client then looks like
    the proxy, and the per-client limits become one limit for everyone. So the
    first time the header arrives from a private address that isn't trusted,
    that address is logged as the likely proxy.
    """

    def __init__(self, settings: ServiceSettings):
        self._proxies = [ipaddress.ip_network(p, strict=False) for p in settings.trusted_proxies]
        self._header = settings.client_ip_header
        self._salt = settings.ip_salt.encode()
        self._warned = False

    def address(self, request: Request) -> str:
        peer = request.client.host if request.client else ""
        if self._header and self._is_trusted(peer):
            # The last entry of the last copy is the proxy's own: some proxies append a separate header line
            # rather than extend the client's, and the client's copy then comes first.
            copies = request.headers.getlist(self._header)
            claimed = copies[-1].split(",")[-1].strip() if copies else ""
            try:
                return str(ipaddress.ip_address(claimed))
            except ValueError:
                pass
        elif self._header and not self._warned and request.headers.get(self._header):
            self._warn_untrusted(peer)
        return peer

    def _warn_untrusted(self, peer: str) -> None:
        try:
            private = ipaddress.ip_address(peer).is_private
        except ValueError:
            return
        if private:
            self._warned = True
            log.warning("requests from %s carry %s, but %s isn't in MAPCREATOR_TRUSTED_PROXIES, so every client "
                        "behind it counts as one for the rate limits. If it's your reverse proxy, add it.",
                        peer, self._header, peer)

    def _is_trusted(self, peer: str) -> bool:
        try:
            addr = ipaddress.ip_address(peer)
        except ValueError:
            return False
        return any(addr in net for net in self._proxies)

    def key(self, request: Request) -> str:
        raw = self.address(request)
        try:
            addr = ipaddress.ip_address(raw)
        except ValueError:
            subject = raw
        else:
            if addr.version == 6 and addr.ipv4_mapped is not None:
                addr = addr.ipv4_mapped
            subject = str(ipaddress.ip_network(f"{addr}/64", strict=False)) if addr.version == 6 else str(addr)
        return hmac.new(self._salt, subject.encode(), hashlib.sha256).hexdigest()[:32]


# ----- middleware -----

def content_security_policy(*, turnstile: bool) -> str:
    """No inline script or style anywhere; MapLibre's workers start from blob: URLs."""
    challenge = f" {TURNSTILE_HOST}" if turnstile else ""
    frames = TURNSTILE_HOST if turnstile else "'none'"
    hosts = " ".join(MAP_HOSTS)
    return "; ".join([
        "default-src 'none'",
        f"script-src 'self'{challenge}",
        "style-src 'self'",
        f"img-src 'self' data: blob: {hosts}",
        f"connect-src 'self' {hosts}",
        "font-src 'self'",
        "worker-src 'self' blob:",
        "child-src blob:",
        f"frame-src {frames}",
        "frame-ancestors 'none'",
        "base-uri 'none'",
        "form-action 'self'",
        "manifest-src 'self'",
    ])


class SecurityHeaders:
    """Adds the security headers to every response, including errors and static files."""

    def __init__(self, app: ASGIApp, *, csp: str):
        self.app = app
        self.headers = {
            "Content-Security-Policy": csp,
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "geolocation=(), camera=(), microphone=(), payment=(), usb=()",
            "X-Frame-Options": "DENY",
            "Cross-Origin-Opener-Policy": "same-origin",
        }

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        is_api = scope["path"].startswith("/api/")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in self.headers.items():
                    headers[name] = value
                if is_api and "cache-control" not in headers:
                    headers["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, send_with_headers)


# Pages are never cached, so a deploy is seen at once. They name each script and stylesheet with a hash of
# its contents (app.js?v=1a2b3c4d), and a request carrying the current hash may be cached for a year: a new
# deploy changes the name, so no one runs an old script against a new API. Anything else gets no-cache,
# which Cloudflare doesn't cache either.
PAGES = ("index.html", "about.html")
TRACKS_PAGE = "tracks.html"  # the ready-made tracks, filled in for each request
REPORTS_PAGE = "reports.html"  # the faults people reported, for whoever holds the key
ASSET_REF = re.compile(r'(?P<attr>(?:src|href)=")(?P<path>(?:vendor/)?[A-Za-z0-9_./-]+\.(?:js|css))(?=")')
IMMUTABLE = "public, max-age=31536000, immutable"


def asset_versions(static_dir: Path) -> dict[str, str]:
    """Each script and stylesheet under `static_dir` (by its path there) -> a short hash of its contents."""
    out = {}
    for p in sorted(static_dir.rglob("*")):
        if p.suffix in (".js", ".css") and p.is_file():
            out[p.relative_to(static_dir).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()[:10]
    return out


def name_sets(names_dir: Path | None) -> dict[str, Path]:
    """The search box's lists kept on this server (`ServiceSettings.names_dir`), by their folder's name."""
    if names_dir is None:
        return {}
    found = {p.parent.name: p.parent for p in names_dir.glob("osm-names-??/index.json")}
    if not found:
        log.warning("MAPCREATOR_NAMES_DIR holds no lists of names: the search box finds nothing in the countries that need one")
    return found


def versioned_page(html: str, versions: dict[str, str]) -> str:
    """The page with each local script and stylesheet reference carrying its hash."""
    def tag(m: re.Match) -> str:
        v = versions.get(m.group("path"))
        return m.group("attr") + m.group("path") + (f"?v={v}" if v else "")

    return ASSET_REF.sub(tag, html)


def canonical_page(html: str, public_url: str | None, name: str) -> str:
    """The page with a canonical link to its public address, when the service knows it (MAPCREATOR_PUBLIC_URL).

    Search engines then index one address per page, whatever host or path (/ or /index.html) they found it by."""
    if not public_url:
        return html
    url = public_url.rstrip("/") + "/" + ("" if name == "index.html" else name)
    return html.replace("</head>", f'  <link rel="canonical" href="{escape(url, quote=True)}">\n</head>', 1)


def robots_txt(root: str) -> str:
    """Crawlers may read everything. The API isn't blocked: a crawler that renders the map page needs /api/config."""
    return ("User-agent: *\n"
            "Allow: /\n"
            "\n"
            f"Sitemap: {root}sitemap.xml\n")


def sitemap_xml(root: str, paths: Sequence[str] = ("", "about.html")) -> str:
    urls = "".join(f"  <url><loc>{escape(root + path)}</loc></url>\n" for path in paths)
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + urls + "</urlset>\n")


class CacheHeaders:
    """Cache-Control for the static files: immutable for a script or stylesheet named with its current hash,
    no-cache for everything else that doesn't set its own."""

    def __init__(self, app: ASGIApp, *, versions: dict[str, str]):
        self.app = app
        self.versions = versions

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"].startswith("/api/"):
            await self.app(scope, receive, send)
            return
        path = scope["path"].lstrip("/")
        query = scope.get("query_string", b"").decode("latin-1")
        current = path in self.versions and query == f"v={self.versions[path]}"

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                ok = 200 <= message["status"] < 300
                if current and ok:
                    headers["Cache-Control"] = IMMUTABLE
                elif "cache-control" not in headers:
                    headers["Cache-Control"] = "no-cache"
            await send(message)

        await self.app(scope, receive, send_with_headers)


class RequestGuard:
    """Refuses oversized bodies, and anything under a guarded path (/api/worker, /api/reports) without its token."""

    def __init__(self, app: ASGIApp, *, tokens: Mapping[str, str | None]):
        self.app = app
        self._tokens = {prefix: token.encode() if token else None for prefix, token in tokens.items()}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            refusal = self._body_refusal(headers) or self._token_refusal(scope["path"], headers)
            if refusal is not None:
                await refusal(scope, receive, send)
                return
            if "content-length" not in headers and scope["method"] not in ("GET", "HEAD"):
                # A chunked body has no length to check up front: read it here, up to the limit, so an
                # endless one can't be buffered and parsed by the app.
                body = await self._read_capped(receive)
                if body is None:
                    await JSONResponse({"detail": "The request is too large."}, status_code=413)(scope, receive, send)
                    return
                receive = self._replay(body, receive)
        await self.app(scope, receive, send)

    @staticmethod
    async def _read_capped(receive: Receive) -> bytes | None:
        chunks, size = [], 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                return b""  # the client went away; the app will see the disconnect
            chunk = message.get("body", b"")
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                return None
            chunks.append(chunk)
            if not message.get("more_body", False):
                return b"".join(chunks)

    @staticmethod
    def _replay(body: bytes, receive: Receive) -> Receive:
        sent = False

        async def replay() -> Message:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        return replay

    @staticmethod
    def _body_refusal(headers: Headers) -> Response | None:
        length = headers.get("content-length")
        if length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
            return JSONResponse({"detail": "The request is too large."}, status_code=413)
        return None

    def _token_refusal(self, path: str, headers: Headers) -> Response | None:
        prefix = next((p for p in self._tokens if path == p or path.startswith(p + "/")), None)
        if prefix is None:
            return None
        token = self._tokens[prefix]
        if token is None:
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        scheme, _, value = headers.get("authorization", "").partition(" ")
        if scheme.lower() != "bearer" or not value.strip():
            return JSONResponse({"detail": "Missing bearer token."}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
        if not hmac.compare_digest(value.strip().encode(), token):
            return JSONResponse({"detail": "Forbidden."}, status_code=403)
        return None


# ----- the app -----

def _default_router(settings: ServiceSettings) -> Router:
    router = GraphHopperRouter(settings.graphhopper_url) if settings.router == "graphhopper" else DevRouter()
    return CircuitRouter(router, settings.raceway_index) if settings.raceway_index else router


PRUNE_EVERY_S = 3600.0


def create_app(settings: ServiceSettings, *, router: Router | None = None, turnstile: Verifier | None = None,
               storage: Storage | None = None) -> FastAPI:
    store = JobStore(settings.db_path)
    router = CatalogueRouter(router or _default_router(settings))
    if turnstile is None and settings.turnstile_secret:
        turnstile = CloudflareTurnstile(settings.turnstile_secret,
                                        hostname=urlsplit(settings.public_url).hostname if settings.public_url else None)
    storage = storage or storage_for(settings)
    identity = ClientIdentity(settings)
    shown = ShownRoutes()
    previews = RateLimiter(settings.previews_per_ip_per_minute, 60.0)
    max_length_km = Job.model_fields["max_length_km"].default
    last_prune = [float("-inf")]
    example_jobs = {e.name: e.job() for e in example_tracks.EXAMPLES}
    names = name_sets(settings.names_dir)

    def maybe_prune() -> None:
        """Retention, at most hourly, piggy-backed on traffic so no scheduler is needed."""
        now = store.clock()
        if now - last_prune[0] < PRUNE_EVERY_S:
            return
        last_prune[0] = now
        day = 86400.0
        for result in store.prune(settings.keep_days * day, settings.ip_hash_days * day):
            key = result.get("key")
            if not key:
                continue
            try:
                storage.delete(key)
            except Exception:  # an object store lifecycle rule is the backstop; never fail a request on this
                log.warning("could not delete download %s", key)
        if settings.reports_token and store.report_week_due():
            counts = store.report_counts()
            log.info("%s", reports.week_line(counts["new"], counts["open"], counts["kinds"]))

    app = FastAPI(title="mapcreator", version=__version__, docs_url=None, redoc_url=None,
                  openapi_url="/api/openapi.json")
    app.state.store = store
    # Added innermost first: the security headers wrap everything, including the guard's refusals.
    app.add_middleware(RequestGuard, tokens={WORKER_PREFIX: settings.worker_token,
                                             REPORTS_PREFIX: settings.reports_token})
    app.add_middleware(SecurityHeaders, csp=content_security_policy(turnstile=turnstile is not None))

    @app.exception_handler(RequestValidationError)
    async def _invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"detail": describe_validation_errors(exc.errors())}, status_code=422)

    # ----- public -----

    def builder_online() -> bool:
        seen = store.worker_last_seen()
        return seen is not None and store.clock() - seen < BUILDER_ONLINE_S

    @app.get("/api/health")
    def health() -> dict:
        store.count_queued()  # proves the database answers
        return {"status": "ok"}

    def typical_minutes() -> int | None:
        took = store.typical_build_s()
        return max(1, math.ceil(took / 60)) if took is not None else None

    @app.get("/api/status")
    def service_status() -> dict:
        """Whether tracks are being built right now, for the page to warn before someone submits."""
        return {"builder_online": builder_online(), "queued": store.count_queued(),
                "typical_build_minutes": typical_minutes()}

    @app.get("/api/metrics", response_class=PlainTextResponse)
    def metrics() -> PlainTextResponse:
        """The queue as Prometheus gauges, for a dashboard to graph builds waiting over time.

        Only what `/api/status` already tells anyone, plus the number being built: no job ids, roads or
        client data. Finished and failed jobs aren't counted here, because retention deletes them, so their
        totals would fall for no reason; the worker's log counts those."""
        counts = store.counts()
        lines = [
            "# HELP mapcreator_jobs_queued Jobs waiting for a worker.",
            "# TYPE mapcreator_jobs_queued gauge",
            f"mapcreator_jobs_queued {counts['queued']}",
            "# HELP mapcreator_jobs_running Jobs a worker is building now.",
            "# TYPE mapcreator_jobs_running gauge",
            f"mapcreator_jobs_running {counts['running']}",
            "# HELP mapcreator_builder_online 1 if a worker was heard from in the last two minutes.",
            "# TYPE mapcreator_builder_online gauge",
            f"mapcreator_builder_online {int(builder_online())}",
        ]
        return PlainTextResponse("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/api/config")
    def client_config() -> dict:
        """What the map page needs to know before it starts."""
        return {
            "regions": [{"key": r.key, "name": r.name, "bbox": list(r.bbox)} for r in REGIONS],
            "max_waypoints": MAX_WAYPOINTS,
            "max_length_km": max_length_km,
            "names": sorted(names),  # the search box's lists kept on this server, by folder (`names.js`)
            # Each off until a worker that builds them asks for work: the web app can be updated before the worker.
            "circuits": store.builds("circuit"),
            # Whether a circuit's points can go on any raceway in OpenStreetMap, not only the tracks offered by name.
            "raceways": settings.raceway_index is not None or settings.router == "dev",
            "spectators": store.builds("spectators"),
            "speed_humps": store.builds("speed_humps"),
            "lighter_trees": store.builds("lighter_trees"),
            "beamng": store.builds("beamng"),
            # Several joined roads in one track: how many, and how far in all; or null.
            "joined_roads": {"max_roads": MAX_JOINED_ROADS, "max_length_km": MAX_JOINED_KM}
            if store.builds("joined") else None,
            "example_tracks": settings.example_tracks,  # whether tracks.html is there to link to
            # What can be reported on a finished track, or null where reports aren't taken.
            "report_kinds": [{"key": k, "what": what} for k, what in reports.KINDS.items()]
            if settings.reports_token else None,
            "turnstile_site_key": settings.turnstile_site_key if turnstile is not None else None,
        }

    race_tracks = [t.listed() for t in catalogue.TRACKS]

    @app.get("/api/race-tracks")
    def race_track_list() -> list[dict]:
        """The race tracks the page offers by name: what each is, the points a job for it takes and its lap to draw."""
        return race_tracks

    def preview_of(waypoints: list[Waypoint], circuit: bool) -> RoutePreview:
        return router.preview(waypoints, circuit=True) if circuit else router.preview(waypoints)

    def guided(waypoints: list[Waypoint],
               circuit: bool = False) -> tuple[list[Waypoint], list[list[Waypoint]] | None, float | None]:
        """A road's points to build it from, the preview's path to follow (`routing.guide`) and its length, refusing as
        the page does a route no build accepts. The points are as the preview eased them, if it did, and start and finish
        where the path does (`routing.line_ends`). Without an answer from the router, no guide: the build routes through
        the points alone, as it always has."""
        try:
            preview = shown.find(waypoints, circuit=circuit) or preview_of(waypoints, circuit)
        except (RoutingError, OutOfArea) as e:
            log.info("job not guided: the router gave no route (%s)", type(e).__name__)
            return waypoints, None, None
        for kind in ("too_short", "turns_back"):
            if kind in preview:
                raise HTTPException(422, preview[kind]["message"])
        points = [Waypoint(**w) for w in preview["waypoints"]] if "waypoints" in preview else waypoints
        points = line_ends(preview, points)
        return points, routing_guide(preview, points), preview["length_m"]

    def all_guided(job: Job) -> Job:
        """`job` with each of its roads as the page showed it (`guided`)."""
        points, path, length_m = guided(job.waypoints, job.circuit)
        changed: dict[str, Any] = {"waypoints": points, "guide": path}
        if job.joined:
            changed["joined"] = []
            for road in job.joined:
                points, path, more_m = guided(road.waypoints)
                changed["joined"].append(JoinedRoad(waypoints=points, guide=path))
                length_m = None if length_m is None or more_m is None else length_m + more_m
            if length_m is not None and length_m > MAX_JOINED_KM * 1000:
                raise HTTPException(422, f"The roads are {length_m / 1000:.1f} km long together; the limit is "
                                         f"{MAX_JOINED_KM:g} km. Leave one out, or make them shorter.")
        return job.model_copy(update=changed)

    @app.post("/api/jobs", status_code=201)
    def submit_job(body: JobRequest, request: Request, response: Response) -> dict:
        maybe_prune()
        if body.job.max_length_km > max_length_km:
            raise HTTPException(422, f"Roads are limited to {max_length_km:g} km.")
        if body.job.circuit and not store.builds("circuit"):
            raise HTTPException(503, "Circuits can't be built right now. Please try again later.")
        if body.job.spectators and not store.builds("spectators"):
            raise HTTPException(503, "Spectators can't be added right now. Untick them, or try again later.")
        if body.job.speed_humps and not store.builds("speed_humps"):
            raise HTTPException(503, "Speed humps can't be added right now. Untick them, or try again later.")
        if body.job.lighter_trees and not store.builds("lighter_trees"):
            raise HTTPException(503, "Lighter trees can't be built right now. Untick them, or try again later.")
        if body.job.beamng and not store.builds("beamng"):
            raise HTTPException(503, "Maps for BeamNG.drive can't be built right now. Please try again later.")
        if body.job.joined and not store.builds("joined"):
            raise HTTPException(503, "Joined roads can't be built right now. Please try again later.")
        if turnstile is not None and not turnstile.verify(body.turnstile_token or ""):
            raise HTTPException(403, "The anti-robot check didn't pass. Reload the page and try again.")
        try:
            check_region([w for road in (body.job, *(body.job.joined or ())) for w in road.waypoints])
        except OutOfArea as e:
            raise HTTPException(422, str(e)) from None

        # The road the preview showed, for the build to follow (`routing.guide`); only ever ours, never the page's.
        job = body.job.model_copy(update={"guide": None})
        if job.joined:
            job.joined = [JoinedRoad(waypoints=road.waypoints) for road in job.joined]
        if settings.route_guide:
            job = all_guided(job)
        # One transaction: the same road with the same options is the same track (hand back the existing
        # job), then the queue cap, then the per-client daily limit.
        job = job.model_copy(update={"track_id": public_track_id(job.track_id, track_hash(job))})
        outcome, record = store.submit(job, ip_hash=identity.key(request), max_queued=settings.max_queued_jobs,
                                       per_ip_per_day=settings.jobs_per_ip_per_day, build=buildinfo.version())
        if outcome == "queue_full":
            raise HTTPException(503, "The build queue is full right now. Please try again later.",
                                headers={"Retry-After": "900"})
        if outcome == "ip_limit":
            raise HTTPException(429, f"You've reached the limit of {settings.jobs_per_ip_per_day} tracks a day. "
                                     "Please try again tomorrow.", headers={"Retry-After": "3600"})
        if outcome == "existing":
            response.status_code = 200
        else:
            log.info("job %s queued", record.id)
        return {"id": record.id, "status": record.status}

    def absolute(url: str, request: Request) -> str:
        """Download links leave the page (Content Manager fetches them itself), so they must be absolute."""
        if not url.startswith("/"):
            return url
        return (settings.public_url or str(request.base_url)).rstrip("/") + url

    def download_url(record: JobRecord, request: Request) -> str:
        # The build's time in the link: a track rebuilt in place (`mapcreator-admin requeue --done`) gets a
        # new link, so a CDN's copy of the old zip is never served for it. Storage ignores the query.
        built = f"?v={int(record.finished_at)}" if record.finished_at else ""
        return absolute(storage.url(record.result["key"]), request) + built

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str, request: Request) -> dict:
        record = store.get(job_id) if JOB_ID.match(job_id) else None
        if record is None:
            raise HTTPException(404, "There's no job with that id.")
        out: dict[str, Any] = {
            "id": record.id,
            "status": record.status,
            "created_at": _iso(record.created_at),
            "started_at": _iso(record.started_at),
            "finished_at": _iso(record.finished_at),
            "queue_position": store.queue_position(record),
            "stage": None,
            "builder_online": None,
            "estimated_wait_minutes": None,
            "summary": None,
            "download_url": None,
            "error": None,
            "failure": None,
            "can_override": False,
            "retry_job": None,
            "problem": None,
            "road": None,
        }
        if record.status == "running" and record.stage in STAGE_NAMES:
            out["stage"] = {"name": record.stage, "number": STAGE_NAMES.index(record.stage) + 1,
                            "of": len(STAGE_NAMES)}
        if record.status in ("queued", "running"):
            out["builder_online"] = builder_online()
        typical = typical_minutes() if out["builder_online"] else None
        if typical is not None and out["queue_position"]:
            # One builder: everything ahead of this job, then this job itself.
            out["estimated_wait_minutes"] = typical * out["queue_position"]
        if record.status == "done" and record.result:
            out["summary"] = record.result.get("summary") or {}
            out["download_url"] = download_url(record, request)
            if settings.reports_token:
                # For the page to draw, so a fault's spot can be put on it: the points to preview it through again, and
                # the line as the job has it, for when there's no preview.
                out["road"] = {"waypoints": record.job["waypoints"], "circuit": bool(record.job.get("circuit")),
                               "line": reports.road_points(record.job),
                               "joined": [reports.road_points(road) for road in record.job.get("joined") or ()]}
        elif record.status == "failed":
            out["error"] = record.error or "The build failed."
            failure = record.failure or {}
            # What went wrong in words for the person, how to fix it, and where (`refusals.explain`).
            out["problem"] = refusals.explain(out["error"], failure, record.job, internal_error=refusals.INTERNAL_ERROR)
            if failure.get("code") == "tight_bend":
                out["failure"] = {"code": "tight_bend", "radius_m": failure["radius_m"],
                                  "km": round(failure["along_m"] / 1000, 1), "lon": failure["lon"],
                                  "lat": failure["lat"]}
                # Offered once: a road built anyway that still fails is below the floor, or broken.
                if failure.get("overridable") and not record.job.get("allow_tight_bends"):
                    out["can_override"] = True
                    out["retry_job"] = _retry_job(record.job)
        return out

    @app.post("/api/jobs/{job_id}/reports", status_code=201)
    def report_fault(job_id: str, body: ReportRequest, request: Request) -> dict:
        """A fault somebody found on a finished track: where, and which of the listed things it is."""
        if not settings.reports_token:
            raise HTTPException(404, "Reports aren't taken here.")
        record = store.get(job_id) if JOB_ID.match(job_id) else None
        if record is None or record.status != "done":
            raise HTTPException(404, "There's no finished track with that id.")
        near, along_m = reports.place_on_road(record.job, body.lon, body.lat)
        if not near:
            raise HTTPException(422, "That spot is too far from this track's road. Click on the blue line, or close to it.")
        if turnstile is not None and not turnstile.verify(body.turnstile_token or ""):
            raise HTTPException(403, "The anti-robot check didn't pass. Reload the page and try again.")
        outcome = store.add_report(record, kind=body.kind, lon=body.lon, lat=body.lat, along_m=along_m,
                                   ip_hash=identity.key(request))
        if outcome == "ip_limit":
            raise HTTPException(429, f"You've sent {reports.PER_CLIENT_PER_DAY} reports today, which is the limit. "
                                     "Thank you! Please send any more tomorrow.", headers={"Retry-After": "3600"})
        if outcome == "full":
            raise HTTPException(503, "There have been too many reports today. Please try again tomorrow.",
                                headers={"Retry-After": "3600"})
        return {"status": "received"}

    @app.post("/api/route-preview")
    def route_preview(body: PreviewRequest, request: Request) -> RoutePreview:
        if not previews.allow(identity.key(request)):
            raise HTTPException(429, "That's a lot of route previews. Wait a minute and try again.",
                                headers={"Retry-After": "60"})
        # The router could answer, but no job could be built from it: say so without asking.
        if any(straight_line_m(road) > max_length_km * 1000 + 2 * MAX_SNAP_M * (len(road) - 1)
               for road in (body.waypoints, *(body.joins or ()))):
            raise HTTPException(422, f"The points are too far apart for a road of at most {max_length_km:g} km. "
                                     "Move them closer together.")
        try:
            if body.joins:
                before = [shown.find(road) or preview_of(road, False) for road in body.joins]
                preview = joined.preview(lambda points: preview_of(points, False), body.waypoints, before)
            else:
                preview = preview_of(body.waypoints, body.circuit)
            shown.add(body.waypoints, preview, circuit=body.circuit)
            return preview
        except OutOfArea as e:
            raise HTTPException(422, str(e)) from None
        except RouterUnavailable as e:
            raise HTTPException(503, str(e)) from None
        except RoutingError as e:
            raise HTTPException(422, str(e)) from None

    # ----- the maintainer's list of reports (RequestGuard has already checked the key) -----

    @app.get(REPORTS_PREFIX, include_in_schema=False)
    def report_list(done: bool = False) -> dict:
        """The reports still to look at, or the ones marked done, and the last week's by what was wrong."""
        def what(kind: str) -> str:
            return reports.KINDS.get(kind, kind)

        counts = store.report_counts()
        return {"new": counts["new"], "open": counts["open"],
                "kinds": [{"what": what(kind), "count": n} for kind, n in counts["kinds"].items()],
                "reports": [{**r, "what": what(r["kind"]), "created_at": _iso(r["created_at"]),
                             "closed_at": _iso(r["closed_at"])} for r in store.list_reports(closed=done)]}

    @app.post(REPORTS_PREFIX + "/{report_id}", include_in_schema=False)
    def report_done(report_id: Annotated[int, PathParam(ge=1, le=2**53)], body: ReportUpdate) -> dict:
        if not store.close_report(report_id, body.done):
            raise HTTPException(404, "There's no report with that number. Reports are deleted after 90 days.")
        return {"ok": True}

    # ----- workers (RequestGuard has already checked the token) -----

    @app.post(WORKER_PREFIX + "/claim", include_in_schema=False, response_model=None)
    def worker_claim(body: ClaimRequest | None = None) -> Response | dict:
        builds = body.builds if body is not None else ()
        store.worker_seen()
        store.set_builds(builds)
        maybe_prune()
        store.requeue_stale(settings.stale_after_minutes * 60)
        record = store.claim_next(builds=builds)
        if record is None and settings.example_tracks:
            due = {**road_of_the_week.jobs(store.good_examples(), store.clock()), **example_jobs}
            example = store.queue_due_example(due, rebuild_s=example_tracks.REBUILD_S,
                                              retry_s=example_tracks.RETRY_S, builds=builds)
            if example is not None:
                log.info("job %s queued: rebuilding the ready-made track %s", example.id, store.example_name(example.id))
                record = store.claim_next(builds=builds)
        if record is None:
            return Response(status_code=204)
        log.info("job %s claimed (attempt %d)", record.id, record.attempts)
        return {"id": record.id, "worker_id": record.worker_id, "attempt": record.attempts, "job": record.job}

    def _lost() -> HTTPException:
        return HTTPException(409, "This worker no longer holds the job.")

    @app.post(WORKER_PREFIX + "/jobs/{job_id}/heartbeat", include_in_schema=False)
    def worker_heartbeat(job_id: str, body: HeartbeatRequest) -> dict:
        store.worker_seen()
        if not store.heartbeat(job_id, body.worker_id, body.stage):
            raise _lost()
        return {"ok": True}

    @app.post(WORKER_PREFIX + "/jobs/{job_id}/complete", include_in_schema=False)
    def worker_complete(job_id: str, body: CompleteRequest) -> dict:
        store.worker_seen()
        if not store.complete(job_id, body.worker_id, body.result.model_dump()):
            raise _lost()
        log.info("job %s done", job_id)
        return {"ok": True}

    @app.post(WORKER_PREFIX + "/jobs/{job_id}/fail", include_in_schema=False)
    def worker_fail(job_id: str, body: FailRequest) -> dict:
        store.worker_seen()
        failure = {"code": body.code, **body.detail.model_dump()} if body.code and body.detail else None
        if not store.fail(job_id, body.worker_id, _clean_error(body.error), failure):
            raise _lost()
        log.info("job %s failed", job_id)
        example = store.example_name(job_id)
        if example is not None:  # nobody is watching this one, so it goes where the operator's alerts look
            log.error("the ready-made track %s didn't build (job %s): %s", example, job_id, _clean_error(body.error))
        return {"ok": True}

    # ----- files -----

    if settings.serves_downloads:
        downloads = settings.storage_dir.resolve()
        downloads.mkdir(parents=True, exist_ok=True)

        @app.api_route(settings.download_base.rstrip("/") + "/{key:path}", methods=["GET", "HEAD"],
                       include_in_schema=False)
        def download(key: str) -> FileResponse:
            """A finished track, as an attachment Content Manager will install. Range requests work."""
            try:
                headers = download_headers(key)
            except ValueError:
                raise HTTPException(404, "There's no download here.") from None
            path = downloads / key
            if not path.is_file():
                raise HTTPException(404, "There's no download here. It may have expired.")
            return FileResponse(path, media_type=headers.pop("Content-Type"), headers=headers)

    versions = asset_versions(STATIC_DIR)
    pages = {name: canonical_page(versioned_page((STATIC_DIR / name).read_text(encoding="utf-8"), versions),
                                  settings.public_url, name) for name in (*PAGES, TRACKS_PAGE)}
    reports_page = versioned_page((STATIC_DIR / REPORTS_PAGE).read_text(encoding="utf-8"), versions)

    def site_root(request: Request) -> str:
        return (settings.public_url or str(request.base_url)).rstrip("/") + "/"

    @app.api_route("/robots.txt", methods=["GET", "HEAD"], include_in_schema=False)
    def robots(request: Request) -> PlainTextResponse:
        return PlainTextResponse(robots_txt(site_root(request)), headers={"Cache-Control": "no-cache"})

    listed = ("", "about.html", *([TRACKS_PAGE] if settings.example_tracks else ()))

    @app.api_route("/sitemap.xml", methods=["GET", "HEAD"], include_in_schema=False)
    def sitemap(request: Request) -> Response:
        return Response(sitemap_xml(site_root(request), listed), media_type="application/xml",
                        headers={"Cache-Control": "no-cache"})

    def page(name: str):
        def serve() -> HTMLResponse:
            return HTMLResponse(pages[name], headers={"Cache-Control": "no-cache"})
        return serve

    app.add_api_route("/", page("index.html"), methods=["GET", "HEAD"], include_in_schema=False)
    for name in PAGES:
        app.add_api_route(f"/{name}", page(name), methods=["GET", "HEAD"], include_in_schema=False)

    @app.api_route(f"/{TRACKS_PAGE}", methods=["GET", "HEAD"], include_in_schema=False)
    def tracks_page(request: Request) -> HTMLResponse:
        if not settings.example_tracks:
            raise HTTPException(404)
        html = example_tracks.render(pages[TRACKS_PAGE], store.good_examples(), lambda r: download_url(r, request),
                                     store.clock(), reports=settings.reports_token is not None)
        return HTMLResponse(html, headers={"Cache-Control": "no-cache"})

    @app.api_route(f"/{REPORTS_PAGE}", methods=["GET", "HEAD"], include_in_schema=False)
    def reports_list_page() -> HTMLResponse:
        """An empty page until its script has the key: what's on it comes from `REPORTS_PREFIX`."""
        if not settings.reports_token:
            raise HTTPException(404)
        return HTMLResponse(reports_page, headers={"Cache-Control": "no-cache", "X-Robots-Tag": "noindex"})

    for name, folder in names.items():
        app.mount(f"/names/{name}", StaticFiles(directory=folder), name=name)
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    app.add_middleware(CacheHeaders, versions=versions)
    return app


def main(argv: list[str] | None = None) -> int:
    """`mapcreator-web`: serve the map page and API with uvicorn."""
    ap = argparse.ArgumentParser(prog="mapcreator-web", description="Run the mapcreator web front end and job API.")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default: %(default)s)")
    ap.add_argument("--port", type=int, default=8000, help="port to listen on (default: %(default)s)")
    ap.add_argument("--access-log", action="store_true",
                    help="log every request; off by default because access logs record client addresses")
    args = ap.parse_args(argv)

    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = create_app(ServiceSettings.from_env())
    # proxy_headers=False: client addresses come only from ClientIdentity's trusted-proxy rule.
    uvicorn.run(app, host=args.host, port=args.port, proxy_headers=False, server_header=False,
                access_log=args.access_log, log_level="info")
    return 0
