"""The banking of an oval, from what its venue's facts say of it (`banking`): Calder Park's Thunderdome leans 24 degrees in
its bends, where the road rules (`core.section`) stop at 10, and 5 m heights smear the bank into the wall behind it.

The fact's `stretches` each lean by `deg` from one end of their `line` to the other, always down to the inside of the lap.
Between two of them the road turns from one lean to the next, eased at both ends.

    camber(s, xy, stretches) -> slope       the road's rise to its left per metre across, + or -, at each station
    level_beside(xy, heading, slope, half, sample) -> z    the ground on the flat inside the track

An oval's heights are read there, not under the road: a metre sideways on the bank is half a metre up, and a mapped line
is easily that far off. The road's middle then stands above it by half its width at the bank's own slope.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

INSIDE_M = (2.0, 4.0, 6.0, 8.0, 10.0)  # how far in from the track's inside edge the flat is read; the lowest counts


def camber(s: np.ndarray, xy: np.ndarray, stretches: Sequence[dict]) -> np.ndarray:
    """The road's lean at each station of a closed lap (`xy`, its last the first again): its rise to the left per metre
    across, so above 0 where the lap's inside is on the right."""
    s, xy = np.asarray(s, dtype=float), np.asarray(xy, dtype=float)
    lap = float(s[-1])
    known = []
    for part in stretches:
        a, b = (float(s[int(np.argmin(np.hypot(*(xy - p).T)))]) for p in np.asarray(part["xy"], dtype=float)[[0, -1]])
        if (b - a) % lap > lap / 2:  # driven the other way round
            a, b = b, a
        known.append((a % lap, (b - a) % lap, np.tan(np.radians(float(part["deg"])))))
    known.sort()
    if not known:
        return np.zeros(len(s))
    out = np.full(len(s), known[0][2])
    for (a, long, lean), (after, _, then) in zip(known, [*known[1:], known[0]]):
        gap = (after - a - long) % lap or lap
        on = (s - a) % lap
        x = np.clip((on - long) / gap, 0.0, 1.0)
        here = on < long + gap
        out[here] = (lean + (then - lean) * x**3 * (10 - 15 * x + 6 * x**2))[here]
    x, y = xy[:-1].T
    left_inside = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) > 0
    return -out if left_inside else out


def level_beside(xy: np.ndarray, heading: np.ndarray, slope: np.ndarray, half: np.ndarray,
                 sample: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
    """The height of the flat just inside the track at each station (`slope` as `camber` gives it)."""
    inside = np.where(slope < 0, 1.0, -1.0)[:, None] * np.column_stack([-np.sin(heading), np.cos(heading)])
    at = xy[:, None] + inside[:, None] * (half[:, None] + np.asarray(INSIDE_M))[..., None]
    z = np.asarray(sample(at[..., 0].ravel(), at[..., 1].ravel()), dtype=float).reshape(at.shape[:2])
    return np.min(z, axis=1)
