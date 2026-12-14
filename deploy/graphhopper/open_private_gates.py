"""Open the private gates in the routing copy of the extract, so route previews drive through them as builds do.

The maintainer's decision of 14 Dec 2026: a private gate shouldn't block a route. GraphHopper 11 makes every node with a
`barrier` tag an edge of its own, closes it to cars where the node's first access value is `private` or `permit`
(`AbstractAccessParser.isBarrier`), or where it's `locked=yes`, and gives that edge the node's access in `road_access`
(`OSMRoadAccessParser`), which the custom model refuses. The build reads no node tags, so it drives through. This drops
the access keys and `locked` from each such gate, before the import; the gate itself, and any other barrier (a
bollard, a gate tagged `access=no`), is left as it is.

Only the barrier nodes go through Python; osmium-tool applies the change to the whole extract (README.md, "Prepare
the extract"):

    osmium tags-filter -R australia-routing.osm.pbf n/barrier -o barriers.osm.pbf
    python3 open_private_gates.py barriers.osm.pbf open-gates.osc
    osmium apply-changes australia-routing.osm.pbf open-gates.osc -o australia-routing-open.osm.pbf

Needs pyosmium (`apt install python3-pyosmium`, or `pip install osmium`).
"""

from __future__ import annotations

import sys

# The keys GraphHopper's car reads, first to last (`OSMRoadAccessParser.toOSMRestrictions(CAR)`).
RESTRICTIONS = ("motorcar", "motor_vehicle", "vehicle", "access")
PRIVATE = {"private", "permit"}


def opened(tags: dict[str, str]) -> dict[str, str] | None:
    """A barrier node's tags with its private access taken off, or None where it's left as it is: not a barrier, or
    its first access value isn't private (a public gate, one tagged `no`)."""
    if "barrier" not in tags:
        return None
    first = next((tags[k] for k in RESTRICTIONS if k in tags), None)
    if first is None or first.split(";")[0].strip() not in PRIVATE:
        return None
    return {k: v for k, v in tags.items() if k not in RESTRICTIONS and k != "locked"}


def main(src: str, dst: str) -> int:
    """Write an OSM change file (`dst`, .osc) modifying each private gate among the nodes in `src`: its tags opened, its
    version one higher, so `osmium apply-changes` puts it in place of the original."""
    import osmium

    class Gates(osmium.SimpleHandler):
        def __init__(self, writer):
            super().__init__()
            self.writer, self.count = writer, 0

        def node(self, n):
            tags = opened({t.k: t.v for t in n.tags})
            if tags is not None:
                self.writer.add_node(n.replace(tags=tags, version=n.version + 1))
                self.count += 1

    writer = osmium.SimpleWriter(dst)
    try:
        handler = Gates(writer)
        handler.apply_file(src)
    finally:
        writer.close()
    print(f"opened {handler.count} private gates")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
