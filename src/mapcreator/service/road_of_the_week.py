"""The road of the week: one of Australia's twistiest sealed roads, a new one every Monday, at the top of `tracks.html`.

Nobody picks it by hand. `weekly_roads.ROADS` is a list whose roads were checked one by one, and each week takes the next.
The site builds it through the queue the ready-made tracks use (`example_tracks`), so nobody waits longer for a road of
their own:

- From `EARLY_S` before its Monday, the week's road is built when a worker has nothing else to do. If the build fails
  it's tried again a day later, as a site it needs may have been down.
- In the last `SPARE_S`, or once the week has begun, two spares are tried as well: the roads half and a quarter of the
  list further on. So a road that can't be built is replaced before anyone sees it, and has its turn again next time round.
- The page shows the newest week whose road was built. If all three fail, last week's stays up until one succeeds.

A build is remembered under its week and its road (`name`), so a change to the list never swaps the road that is up,
unless that road is taken off it: then the week gets another. A road isn't built again in its week, and it stays on the
page as an earlier one until its download expires (`keep_days`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime, timedelta, timezone
from html import escape
from urllib.parse import quote

from mapcreator.job import Job, public_track_id
from mapcreator.service.db import JobRecord, route_hash
from mapcreator.service.weekly_roads import ROADS, WeeklyRoad

DAY_S = 86400.0
WEEK_S = 7 * DAY_S
EARLY_S = 3 * DAY_S
SPARE_S = DAY_S
# Weeks begin on Monday in eastern Australia's standard time. A fixed offset: the slim image has no time zone files.
AEST = timezone(timedelta(hours=10))
FIRST = datetime(2026, 12, 28, tzinfo=AEST)  # the first road's Monday
EARLIER = 3  # how many earlier roads the page lists
MARK = "<!-- road of the week -->"  # where the page takes it


def week_of(now: float) -> int:
    """The week a time is in, counted from the first road's."""
    return int((now - FIRST.timestamp()) // WEEK_S)


def monday(week: int) -> date:
    return FIRST.date() + timedelta(weeks=week)


def candidates(week: int, roads: Sequence[WeeklyRoad] | None = None) -> list[WeeklyRoad]:
    """The week's road, then its spares."""
    roads = ROADS if roads is None else roads
    n = len(roads)
    return [roads[k] for k in dict.fromkeys((week + step) % n for step in (0, n // 2, n // 4))]


def name(week: int, road: WeeklyRoad) -> str:
    """What the job store calls this road's build for this week (`JobStore.queue_due_example`)."""
    return f"{monday(week).isoformat()} {road.key}"


def _built(good: Mapping[str, JobRecord]) -> list[tuple[int, WeeklyRoad, JobRecord]]:
    """The good builds that are a week's road, newest week first: not the ready-made tracks, whose names have no week in
    them, nor a road since taken off the list."""
    roads, found = {road.key: road for road in ROADS}, []
    for text, record in good.items():
        day, _, key = text.partition(" ")
        if key in roads:
            found.append(((date.fromisoformat(day) - FIRST.date()).days // 7, roads[key], record))
    return sorted(found, key=lambda b: (b[0], b[2].finished_at or 0.0), reverse=True)


def job(road: WeeklyRoad) -> Job:
    """The road as the hosted service builds it: as wide as it's mapped, with a layout for each direction."""
    built = Job.model_validate({"track_id": road.key, "waypoints": [{"lon": x, "lat": y} for x, y in road.points]})
    return built.model_copy(update={"track_id": public_track_id(road.key, route_hash(built))})


def jobs(good: Mapping[str, JobRecord], now: float) -> dict[str, Job]:
    """The builds that would give this week a road, or next week once it's close: none when each has one. `good` has the
    newest good build of each name (`JobStore.good_examples`)."""
    built = {week for week, _, _ in _built(good)}
    wanted = {}
    for week in (week_of(now), week_of(now + EARLY_S)):
        if week < 0 or week in built:
            continue
        soon = FIRST.timestamp() + week * WEEK_S - now <= SPARE_S
        for road in candidates(week)[:None if soon else 1]:
            wanted[name(week, road)] = job(road)
    return wanted


def _outline(road: WeeklyRoad) -> str:
    """The road from above, north up, as a drawing the size of the page's pictures."""
    wide, high, margin = 1280, 720, 90
    line = road.line_m()
    x0, y0, x1, y1 = (f(p[k] for p in line) for f in (min, max) for k in (0, 1))
    scale = min((wide - 2 * margin) / max(x1 - x0, 1.0), (high - 2 * margin) / max(y1 - y0, 1.0))
    points = [(round(wide / 2 + (x - (x0 + x1) / 2) * scale), round(high / 2 - (y - (y0 + y1) / 2) * scale))
              for x, y in line]
    path = "M" + "L".join(f"{x} {y}" for x, y in points)
    (ax, ay), (bx, by) = points[0], points[-1]
    return (f'<svg class="week-line" viewBox="0 0 {wide} {high}" role="img" '
            f'aria-label="The shape of {escape(road.title)} from above, with north at the top.">'
            f'<path d="{path}"/><circle class="from" cx="{ax}" cy="{ay}" r="16"/>'
            f'<circle class="to" cx="{bx}" cy="{by}" r="16"/></svg>')


def _date(day: date) -> str:
    return f"{day.day} {day:%B %Y}"


def render(html: str, good: Mapping[str, JobRecord], link: Callable[[JobRecord], str],
           facts: Callable[[JobRecord], list[tuple[str, str]]], now: float, *, reports: bool = False) -> str:
    """The page with the road of the week in it, and the ones before it: nothing until the first has been built. With
    `reports`, it links to the build's own page, where a fault can be reported (`service.reports`)."""
    up = [b for b in _built(good) if b[0] <= week_of(now)]
    if not up:
        return html.replace(MARK, "", 1)
    week, road, record = up[0]
    title, url = escape(road.title), link(record)
    install = "acmanager://install?url=" + quote(url, safe="")
    out = ['<section class="week" id="road-of-the-week">', _outline(road), '<div class="example-body">',
           f'<p class="week-label">Road of the week, {_date(monday(week))}</p>', f"<h2>{title}</h2>",
           f'<p class="example-kind">{escape(road.place)}</p>',
           f"<p>{road.bends} bends in {road.km:.0f} km, between {road.low_m:,} m and {road.high_m:,} m above sea level.</p>",
           '<dl class="summary">' + "".join(f"<dt>{k}</dt><dd>{escape(v)}</dd>" for k, v in facts(record)) + "</dl>",
           f'<div class="downloads"><a class="button button-primary" href="{escape(install)}" '
           f'aria-label="Install {title} with Content Manager">Install with Content Manager</a>'
           f'<a class="button" href="{escape(url)}" aria-label="Download {title} as a zip" download>'
           "Download the zip</a></div>",
           '<p class="hint">A new road goes up every Monday, from a list of twisty sealed roads in every state. The site '
           "builds them by itself, so nobody has test driven this one. It's a track for a game: the real road has speed "
           "limits, traffic and people living along it.</p>"]
    if reports:
        out.append(f'<p class="hint">Something wrong on this track? <a href="./#job={record.id}" '
                   f'aria-label="Report a fault on {title}">Show us where</a>.</p>')
    if len(up) > 1:
        before = ", ".join(f'<a href="{escape(link(r))}" download>{escape(w.title)}</a>' for _, w, r in up[1:1 + EARLIER])
        out.append(f'<p class="hint">Earlier roads you can still download: {before}.</p>')
    return html.replace(MARK, "\n".join([*out, "</div>", "</section>"]), 1)
