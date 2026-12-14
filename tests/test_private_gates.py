"""The routing copy of the extract opens private gates (`deploy/graphhopper/open_private_gates.py`): the maintainer's
decision of 14 Dec 2026 that a private gate shouldn't block a route, as the build, which reads no node tags, doesn't."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "graphhopper" / "open_private_gates.py"
spec = importlib.util.spec_from_file_location("open_private_gates", SCRIPT)
gates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gates)


@pytest.mark.parametrize("tags,expect", [
    ({"barrier": "gate", "access": "private"}, {"barrier": "gate"}),
    ({"barrier": "gate", "access": "private", "locked": "yes", "name": "Top Gate"}, {"barrier": "gate", "name": "Top Gate"}),
    ({"barrier": "lift_gate", "motor_vehicle": "permit", "access": "yes"}, {"barrier": "lift_gate"}),
    ({"barrier": "gate", "access": "private;no"}, {"barrier": "gate"}),
])
def test_a_private_gate_loses_its_access_and_lock(tags, expect):
    assert gates.opened(tags) == expect


@pytest.mark.parametrize("tags", [
    {"barrier": "gate", "access": "no"},  # still blocks
    {"barrier": "gate"},
    {"barrier": "gate", "access": "yes", "motor_vehicle": "no"},
    {"barrier": "gate", "motor_vehicle": "no", "access": "private"},  # its first key a car reads says no
    {"barrier": "bollard", "access": "no"},
    {"access": "private"},  # not a barrier: GraphHopper makes no edge of it
])
def test_other_nodes_are_left_alone(tags):
    assert gates.opened(tags) is None


def test_the_readme_runs_it_before_the_import():
    readme = (SCRIPT.parent / "README.md").read_text()
    assert "open_private_gates.py barriers.osm.pbf open-gates.osc" in readme
    assert "-o australia-routing.osm.pbf" in readme.split("open_private_gates.py barriers")[1]
