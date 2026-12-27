"""What the kart tracks' modules (`w<id>.py`) have in common. Each gives its name, how long its owners say the lap is and
which way it's raced, where that's known, with a source for them; and a place for its start line, which none of them
publishes.

**The width** is the 8 m karting asks of a straight over 80 m, unless a source gives the track's own. It asks for 7 m
elsewhere, and as little as 6 m of an older track (Karting Australia, "Circuit Regulations and Guidelines", November
2024, section B, 5(e)).

**The rest of its roads.** Most kart tracks have short cuts and loops for other laps, which nobody publishes in a form we
may use. They're sealed ground, with no lap of their own.

**The start line** is a guess: on the longest straight, 80 m before its end where there's room, as section B, 5(c) asks.
A track raced either way, or one whose direction we couldn't find, says so (`either_way`), and the person picks.
"""

from __future__ import annotations

REGULATIONS = 'Karting Australia, "Circuit Regulations and Guidelines" (November 2024)'
WIDTH_M = 8.0
NOTHING_TO_LICENSE = "none needed: a fact"
OURS = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}


def facts(name: str, source: str, line: list[list[float]], *, width_m: float | None = None, either_way: bool = False,
          **more) -> dict:
    """A kart track's FACTS. `line` is its start line, the driver's left end first; `source` is where its name, length
    and direction were read; `width_m` is its own published width; `more` are any other facts."""
    return {
        "name": {"value": name, "source": source, "licence": NOTHING_TO_LICENSE, "estimated": False},
        "karts": {"value": True, "source": source, "licence": NOTHING_TO_LICENSE, "estimated": False},
        "width": {"value_m": width_m or WIDTH_M, "source": source if width_m else f"Our estimate, by {REGULATIONS}",
                  "licence": NOTHING_TO_LICENSE, "estimated": width_m is None},
        "start_line": {"line": line, **({"either_way": True} if either_way else {}),
                       "source": ("Our guess, on OpenStreetMap's line" if either_way else
                                  f"The direction: {source}. The place is our guess, on OpenStreetMap's line"),
                       "licence": "ODbL 1.0", "estimated": True},
        "other_links": {"built": False, **OURS},
        "other_roads": {"width_m": width_m or WIDTH_M, **OURS},
        **more}
