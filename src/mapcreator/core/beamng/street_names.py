"""Street names on the game's small map, for a BeamNG.drive level: `city.sites.json`.

The game shows the name of the zone the player is in, and the level's own title in none. A zone is a shape on the ground: here
one a street, or several along a long or a bent one.

Format: documentation.beamng.com, "Sites", read December 2026. What it leaves out, how the game's own levels do it: a zone's
`customFields` name each value in `names`, `types` and `values`, or it's dropped; where zones overlap the highest `priority`
counts; a name may come more than once; and the corners go either way round, the first one not repeated.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import shapely

FILE = "city.sites.json"
MOST_ZONES = 250  # about twice as many as the game's own levels have: the streets nearest the road
MOST_POINTS = 10  # along one zone, so it has at most about twice as many corners
NEAR_M = 4.0  # a street's own line, simplified, stays this near it


@dataclass
class Street:
    name: str
    line: shapely.LineString  # in the level's axes
    half_m: float  # from its middle to the side of its zone
    rank: int  # the higher counts where two overlap


def _shapes(street: Street) -> list[np.ndarray]:
    line = np.asarray(street.line.simplify(NEAR_M).coords)[:, :2]
    out = []
    for i in range(0, len(line) - 1, MOST_POINTS - 1):
        shape = shapely.LineString(line[i:i + MOST_POINTS]).buffer(street.half_m, cap_style="square", join_style="mitre", mitre_limit=2.0)
        out.append(np.asarray(shape.simplify(0.1).exterior.coords)[:-1])
    return out


def sites(level: str, streets: Sequence[Street], bays: Sequence[dict] = ()) -> dict:
    """`city.sites.json` for `streets`, the ones that matter most first, and `bays` for parked cars (`freeroam.bays`)."""
    zones = []
    for street in streets:
        for corners in _shapes(street):
            if len(zones) < MOST_ZONES:
                zones.append({
                    "name": street.name, "oldId": 1000 + len(zones), "color": [1, 1, 1],
                    "vertices": [[round(float(x), 2), round(float(y), 2), 0] for x, y in corners],
                    "top": {"active": False, "pos": [0, 0, 10], "normal": [0, 0, 1]},
                    "bot": {"active": False, "pos": [0, 0, -10], "normal": [0, 0, -1]},
                    "customFields": {"names": ["priority"], "types": {"priority": "number"}, "values": {"priority": street.rank}, "tags": []}})
    return {"name": "city", "description": "", "dir": f"/levels/{level}/", "filename": FILE, "locations": [], "parkingSpots": list(bays), "zones": zones}
