"""ONLINE.txt, in every track's folder: how many cars each layout takes, and what a server needs to run it.

An online server lets in no more cars than the layout has pit boxes (`layout.grid`, `core.pit_boxes`), so that's the
number a person hosting it has to know. Of the track itself the server reads only the files it compares with each
player's: the layout's `surfaces.ini`, and its `models_<layout>.ini` where the track has layouts. The sources are in
`docs/online.md`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

FILE = "ONLINE.txt"

# Where the cars stand before they set off, by the kind of road.
ON_THE_ROAD = ("Each player starts from a place of their own on the road behind the start line, in practice too. To leave",
               "from the back, drive out down the middle, or on a narrow road past the others on the {far}.")
OFF_THE_ROAD = ("In practice each player starts from a place of their own beside the road or in the pits. A race starts from",
                "the grid behind the line.")


@dataclass(frozen=True)
class Host:
    """A layout as a server names it."""

    name: str  # as the game's menus have it
    key: str  # its folder; "" for a track with one layout
    cars: int


def notes(title: str, track_id: str, hosts: Sequence[Host], *, off_road: bool = False, right: bool = False) -> str:
    """ONLINE.txt's text. `off_road`: the pit boxes stand off the road, as a circuit's do where there's room. `right`: they
    drive on the right there."""
    lines = [
        f"{title}: racing online",
        "",
        "The most cars it takes, which is the most an online server may let in:",
        *[f"  {h.name}: {h.cars}" for h in hosts],
        "",
        "Everyone needs the same copy of this track, the server too: one built again can have a slightly different road.",
        "",
        "With Content Manager: make a preset under Server, choose this track and its layout, add the cars, keep the",
        "capacity to the number above, and press Pack. The pack has all the server needs.",
        "",
        "By hand, in the server's cfg/server_cfg.ini:",
        *[x for h in hosts for x in (*([f"  {h.name}"] if len(hosts) > 1 else []), f"    TRACK={track_id}",
                                     f"    CONFIG_TRACK={h.key}", f"    MAX_CLIENTS={h.cars}")],
        "and in its cfg/entry_list.ini at least as many cars, from [CAR_0] on with no number left out.",
        "",
        "The server needs these files of the track, in the same folders as in the game:",
        *[f"    content/tracks/{track_id}/{f}" for h in hosts for f in files(h.key)],
        "Players need the whole track, and Custom Shaders Patch.",
        "",
        *(x.format(far="left" if right else "right") for x in (OFF_THE_ROAD if off_road else ON_THE_ROAD)),
        "",
    ]
    return "\r\n".join(lines)


def files(key: str) -> tuple[str, ...]:
    """The files of a layout the server compares with each player's, from the track's folder."""
    return (f"models_{key}.ini", f"{key}/data/surfaces.ini") if key else ("data/surfaces.ini",)
