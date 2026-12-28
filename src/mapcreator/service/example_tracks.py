"""The ready-made tracks: a few well-known ones that anyone can download from `tracks.html` without building anything.

The site builds them itself, through the same queue and worker as everyone's, so nothing is uploaded by hand. When a
worker asks for a job and nobody is waiting, the web app gives it an example whose last good build is `REBUILD_S` old
(`db.JobStore.queue_due_example`), so new features reach these tracks within a week of going live. The page always
links to the newest build that succeeded: one that fails, validation included, changes nothing on the page, and is
tried again after `RETRY_S`. A good build is kept for `keep_days` like any other, so a track that hasn't built for that
long says so rather than linking to a download that has gone.

To add a track: put its job in `examples/<name>.json`, copy it here (the web image holds only the package; a test
compares the two), and add its picture as `static/examples/<name>.jpg`: 1280 x 720, no metadata, made from the track
itself. Add only a track someone has looked at in the game.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from html import escape
from urllib.parse import quote

from mapcreator.job import Job, public_track_id
from mapcreator.service import road_of_the_week
from mapcreator.service.db import JobRecord, route_hash

DAY_S = 86400.0
REBUILD_S = 7 * DAY_S
RETRY_S = DAY_S
# Build dates are shown in eastern Australia's standard time. A fixed offset: the slim image has no time zone files.
AEST = timezone(timedelta(hours=10))
MARK = "<!-- tracks -->"  # where the page takes the tracks


@dataclass(frozen=True)
class Example:
    name: str  # the job's track_id, its file in `examples/` and its picture's name
    title: str
    kind: str
    text: str
    picture: str  # what the picture shows, for people who can't see it
    points: tuple[tuple[float, float], ...]  # lon, lat
    options: tuple[tuple[str, object], ...] = ()  # the job's other fields
    picker: str = ""  # its key in `providers.venues.catalogue`, if the map page offers it by name

    def job(self) -> Job:
        """The job as the hosted service builds it, under an id that stays the same at every rebuild, so Content
        Manager takes a newer download as an update."""
        job = Job.model_validate({"track_id": self.name, **dict(self.options),
                                  "waypoints": [{"lon": lon, "lat": lat} for lon, lat in self.points]})
        return job.model_copy(update={"track_id": public_track_id(self.name, route_hash(job))})


RACE_TRACK = (("layouts", "forward"), ("spectators", True), ("circuit", True))
ROAD = (("width", "as_mapped"), ("layouts", "both"))

EXAMPLES: tuple[Example, ...] = (
    Example(
        name="baskerville", title="Baskerville Raceway", kind="Race track, north of Hobart, Tasmania",
        text="A short, hilly lap, driven anticlockwise. It has its pit lane, a painted grid for 26 cars, start "
             "lights, marshal posts, tyre walls and the footbridge over the track.",
        picture="The run onto Baskerville's main straight: the painted grid, tyre walls, the pit building and "
                "spectators on the bank.",
        points=((147.2956068, -42.7455124), (147.2971522, -42.7460962), (147.2973051, -42.7470899),
                (147.2975799, -42.7438498), (147.2956068, -42.7455124)),
        options=RACE_TRACK, picker="baskerville"),
    Example(
        name="symmons_plains", title="Symmons Plains Raceway", kind="Race track, south of Launceston, Tasmania",
        text="Long straights joined by a tight hairpin, driven anticlockwise. It comes with two layouts: the car "
             "circuit, and the one with the bus stop that motorcycles use. Both have the pit lane and a grid for 26 "
             "cars.",
        picture="Symmons Plains: ripple strips and a gravel trap, with the footbridge ahead and spectators on the "
                "bank.",
        points=((147.2500984, -41.6580373), (147.2510125, -41.6595341), (147.2569299, -41.66328),
                (147.2518133, -41.6557668), (147.2500984, -41.6580373)),
        options=RACE_TRACK, picker="symmons-plains"),
    Example(
        name="mount_panorama", title="Mount Panorama", kind="Race track, Bathurst, New South Wales",
        text="A lap of public road, driven anticlockwise. It climbs the mountain, winds across the top between concrete "
             "walls and drops back to the long run down Conrod Straight. It has its pit lane, a painted grid for 26 "
             "cars, start lights, marshal posts and grandstands.",
        picture="The road over the top of Mount Panorama, bending downhill between concrete walls, with ripple strips "
                "and the plains beyond.",
        points=((149.5588033, -33.439344), (149.5552908, -33.4410508), (149.554339, -33.4456266),
                (149.5521158, -33.4488313), (149.5495063, -33.4493528), (149.5467707, -33.4530872),
                (149.5505126, -33.4556976), (149.5553476, -33.4573247), (149.5582128, -33.4558193),
                (149.5590597, -33.4512293), (149.559986, -33.4466591), (149.5606454, -33.4424024),
                (149.5588033, -33.439344)),
        options=RACE_TRACK, picker="mount-panorama"),
    Example(
        name="great_ocean_road", title="Great Ocean Road", kind="Sealed road, Lorne to Wye River, Victoria",
        text="The coast road from Lorne to Wye River, cut into the hillside above the sea, with bends round every "
             "point and creek. It has a layout for each direction.",
        picture="The Great Ocean Road above a bay, with a tall cutting on the right and the sea below on the left.",
        points=((143.97893, -38.543965), (143.975368, -38.562205), (143.949166, -38.575003),
                (143.923433, -38.59179), (143.91282, -38.616759), (143.891773, -38.637017)), options=ROAD),
    Example(
        name="royal_national_park", title="Royal National Park and Sea Cliff Bridge",
        kind="Sealed road, Waterfall to Coalcliff, New South Wales",
        text="McKell Avenue drops into the national park south of Sydney, then Lady Wakehurst Drive winds through "
             "rainforest and tall eucalypts up to the lookout at Bald Hill. From there the road falls to the coast and "
             "runs out over the sea on Sea Cliff Bridge. Parts of the forest road are damp and a little slippery, and "
             "a dry version comes with it. It has layouts for each direction.",
        picture="Sea Cliff Bridge curving away along the foot of the cliffs, on piers beside the sea.",
        points=((150.994779, -34.135219), (151.028409, -34.152035), (151.017629, -34.169779),
                (151.013267, -34.18292), (151.006414, -34.214458), (150.994922, -34.22335),
                (150.985258, -34.233962), (150.974021, -34.245912), (150.9705, -34.259)), options=ROAD),
    Example(
        name="gorge_road", title="Gorge Road", kind="Sealed road, Athelstone to Cudlee Creek, South Australia",
        text="The road up the Torrens gorge in the Adelaide Hills, winding beside the river, then climbing past the "
             "Kangaroo Creek dam and along its reservoir. It has a layout for each direction.",
        picture="Gorge Road running beside a reservoir, with a steep cutting on the left.",
        points=((138.703877, -34.869464), (138.731248, -34.856497), (138.751733, -34.867612),
                (138.779822, -34.864083), (138.799095, -34.848006), (138.81511, -34.840272)), options=ROAD),
    Example(
        name="mundaring_weir", title="Mundaring Weir Road",
        kind="Sealed road, Perth Hills, Western Australia",
        text="From Mundaring Weir through jarrah forest and past the orchards of Piesse Brook to Kalamunda. It has a "
             "layout for each direction.",
        picture="Mundaring Weir Road below a wooded bank, with an orchard and a dam on the right.",
        points=((116.163275, -31.954094), (116.154533, -31.968069), (116.129397, -31.973527),
                (116.102785, -31.971888), (116.085976, -31.983335), (116.061583, -31.973803)), options=ROAD),
    Example(
        name="paddys_river", title="Paddys River Road",
        kind="Sealed road, Cotter to Tidbinbilla, Australian Capital Territory",
        text="Bends and crests through forest and open valleys west of Canberra. It has a layout for each direction.",
        picture="Paddys River Road bending right and climbing past a stand of eucalypts, with an open valley on "
                "the left.",
        points=((148.939947, -35.324408), (148.933185, -35.348495), (148.951161, -35.366858),
                (148.964648, -35.386809), (148.94718, -35.410213), (148.946086, -35.434902)), options=ROAD),
    Example(
        name="litchfield", title="Litchfield Park Road",
        kind="Sealed road, Litchfield National Park, Northern Territory",
        text="Up the range and across the plateau through tropical savanna: long sight lines, easy bends and one steep "
             "climb. It has a layout for each direction.",
        picture="Litchfield Park Road climbing through savanna, with a red and yellow cutting on the right.",
        points=((130.845754, -13.101584), (130.822302, -13.121295), (130.798911, -13.135885),
                (130.771361, -13.153624), (130.748361, -13.176211), (130.722366, -13.186891)), options=ROAD),
    Example(
        name="grasstree_hill", title="Grasstree Hill Road", kind="Sealed road, Risdon Vale to Richmond, Tasmania",
        text="A flowing road over the hills north-east of Hobart, from Risdon Vale through bushland and out into the "
             "paddocks near Richmond. Part of it was a stage of the 2025 Targa Tasmania rally. This track covers the "
             "whole road, with a layout for each direction.",
        picture="Grasstree Hill Road curving through eucalypts, with a cutting on the left and a guard rail on the "
                "right.",
        points=((147.335987, -42.810979), (147.393220, -42.764900), (147.420060, -42.742901)),
        options=ROAD),
    Example(
        name="the_sideling", title="The Sideling", kind="Sealed road, Tasman Highway near Scottsdale, Tasmania",
        text="A winding climb and descent through tall forest on the Tasman Highway, with tight bends and a hairpin in "
             "open country near the end. It was a stage of the 2025 Targa Tasmania rally, and has a layout for each "
             "direction.",
        picture="The Sideling's hairpin in open country, with guard rails and yellow bend markers.",
        points=((147.38195, -41.275283), (147.455233, -41.2333)), options=(*ROAD, ("follow_road", True))),
    Example(
        name="hellyer_gorge", title="Hellyer Gorge", kind="Sealed road, Murchison Highway, Tasmania",
        text="The highway drops through tall wet forest to the Hellyer River and climbs out the other side. In the "
             "shade the road is damp and a little slippery, and a dry version comes with it. It was a stage of the "
             "2025 Targa Tasmania rally, and has layouts for each direction.",
        picture="The Murchison Highway bending through tall wet forest, with tree ferns on the bank and a guard rail "
                "on the outside.",
        points=((145.64895, -41.193283), (145.591917, -41.299067)), options=ROAD),
    Example(
        name="cethana", title="Cethana", kind="Sealed road, Mersey valley to the Forth, Tasmania",
        text="Mersey Forest, Olivers and Cethana Roads, joined into one long mountain drive. It drops steeply into the "
             "gorge at Cethana and climbs out through hairpins. It was a stage of the 2025 Targa Tasmania rally, and "
             "is the longest road here, with a layout for each direction.",
        picture="A narrow bend through tall forest, with tree ferns on the bank and a guard rail above the drop.",
        points=((146.256533, -41.559333), (146.224831, -41.584292), (146.182763, -41.540947),
                (146.160102, -41.474836), (146.096267, -41.475083)), options=ROAD),
)


def _km(metres: float) -> str:
    return f"{metres / 1000:.1f} km" if metres >= 10_000 else f"{metres / 1000:.2f} km"


def _facts(record: JobRecord) -> list[tuple[str, str]]:
    summary = (record.result or {}).get("summary") or {}
    layouts = [v for v in summary.get("layouts") or [] if v.get("name") and v.get("length_m")]
    facts = []
    if len(layouts) > 1:
        # A layout is named "<track>: <layout>" for the game's list; here the track's name is right above.
        track = f"{summary.get('title')}: "
        facts.append(("Layouts", "; ".join(f"{v['name'].removeprefix(track)}, {_km(v['length_m'])}" for v in layouts)))
    elif summary.get("length_m"):
        facts.append(("Length", _km(summary["length_m"])))
    if summary.get("zip_mb"):
        facts.append(("Download", f"{summary['zip_mb']:.0f} MB"))
    if record.finished_at:
        built = datetime.fromtimestamp(record.finished_at, AEST)
        facts.append(("Last built", f"{built.day} {built:%B %Y}"))
    return facts


def _card(example: Example, record: JobRecord | None, link: Callable[[JobRecord], str], reports: bool) -> str:
    name, title = escape(example.name), escape(example.title)
    out = [f'<article class="example" id="{name}">',
           f'<img src="examples/{name}.jpg" width="1280" height="720" loading="lazy" alt="{escape(example.picture)}">',
           '<div class="example-body">', f"<h2>{title}</h2>", f'<p class="example-kind">{escape(example.kind)}</p>',
           f"<p>{escape(example.text)}</p>"]
    if record is None:
        out.append('<p class="notice">This track is waiting to be built. Please look again later.</p>')
    else:
        url = link(record)
        install = "acmanager://install?url=" + quote(url, safe="")
        out.append('<dl class="summary">'
                   + "".join(f"<dt>{k}</dt><dd>{escape(v)}</dd>" for k, v in _facts(record)) + "</dl>")
        out.append('<div class="downloads">'
                   f'<a class="button button-primary" href="{escape(install)}" '
                   f'aria-label="Install {title} with Content Manager">Install with Content Manager</a>'
                   f'<a class="button" href="{escape(url)}" aria-label="Download {title} as a zip" download>'
                   "Download the zip</a></div>")
        if reports:
            out.append(f'<p class="hint">Something wrong on this track? <a href="./#job={record.id}" '
                       f'aria-label="Report a fault on {title}">Show us where</a>.</p>')
    if example.picker:
        out.append(f'<p class="hint"><a href="./#track={example.picker}">Build your own version</a> to choose its width '
                   "and options.</p>")
    return "\n".join([*out, "</div>", "</article>"])


def render(html: str, good: dict[str, JobRecord], link: Callable[[JobRecord], str], now: float | None = None, *,
           reports: bool = False) -> str:
    """The page with the road of the week and every example in it. `good` has each one's newest good build, `link` gives
    a build's download, `now` is the time (this moment's, if not given). With `reports`, each links to its build's own
    page, where a fault can be reported (`service.reports`)."""
    html = road_of_the_week.render(html, good, link, _facts, time.time() if now is None else now, reports=reports)
    return html.replace(MARK, "\n".join(_card(e, good.get(e.name), link, reports) for e in EXAMPLES), 1)
