"""The number plates of a level's cars (`core.beamng.plates`)."""

import json
import re

import pytest

from mapcreator.core import police_car
from mapcreator.core.beamng import plates, turn_over

STATES = [name.title() for name in police_car.STATE_NAMES]


def longest(pattern, sets):
    return len(re.sub(r"\{(\w+)\}", lambda m: max(sets[m[1]], key=len), pattern))


@pytest.mark.parametrize("place", [*STATES, "New Zealand", "Britain", "Norway"])
def test_a_plate_can_be_drawn_from_its_file(place):
    made = json.loads(plates.sheet(place))
    number = made["vars"]["plate"]
    assert made["type"] == "licenseplate" and made["version"] == 3 and set(made["format"]) == {"30-15", "52-11"}
    for pattern in number["default"]:
        assert set(re.findall(r"\{(\w+)\}", pattern)) <= set(number["charsets"])
        assert 6 <= longest(pattern, number["charsets"]) <= number["maxLength"] == 8
    assert not set("AEIOU") & set(number["charsets"]["c"])
    for one in made["format"].values():
        wide, high = one["size"]
        drawn = one["root"]["children"]
        assert [n["text"] for n in drawn[1:]] == ["{plate}"] + ([place.upper() if place != "Australian Capital Territory" else "CANBERRA"] if place in STATES else [])
        for n in drawn:
            at = n["style"]
            assert 0 < at["left"] and at["left"] + at["width"] < wide and 0 < at["top"] and at["top"] + at["height"] < high
        for upper, lower in zip(drawn[1:], drawn[2:]):
            assert upper["style"]["top"] + upper["style"]["height"] <= lower["style"]["top"]


def test_a_level_turned_over_keeps_its_plates():
    made = plates.sheet("Norway")
    assert json.loads(turn_over.turned(plates.BESIDE.format("here"), made)) == json.loads(made)
