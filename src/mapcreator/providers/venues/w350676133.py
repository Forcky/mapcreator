"""Dover Motor Speedway, Delaware (OSM way 350676133): the oval.

It's driven anticlockwise. The published lap is 1 mile, 1.609 km (Wikipedia); OpenStreetMap's comes to 1.66 km. Its
bends lean 24 degrees, and the straights 9.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-75.531787, 39.187491], [-75.5316576, 39.1873073], [-75.5314931, 39.1871409], [-75.5312982, 39.1869962],
    [-75.5310684, 39.1868708], [-75.5308297, 39.1867763], [-75.5305773, 39.1867074], [-75.5303154, 39.1866649],
    [-75.5300483, 39.1866498], [-75.5297808, 39.1866631], [-75.5295064, 39.1867076], [-75.5292542, 39.1867785],
    [-75.5290171, 39.1868756], [-75.5287991, 39.1869965], [-75.5286038, 39.1871392], [-75.5284352, 39.1873015],
    [-75.5282921, 39.1874898], [-75.5281917, 39.1876842], [-75.5281296, 39.1878878], [-75.5281047, 39.1880951],
    [-75.5281119, 39.1883014], [-75.5281427, 39.1885038], [-75.5281899, 39.1887109], [-75.5282404, 39.1889059],
    [-75.52829, 39.1890995], [-75.5283358, 39.1892932], [-75.5283779, 39.1894877], [-75.5284182, 39.1896832],
    [-75.5284589, 39.1898793], [-75.5285035, 39.1900843], [-75.5285473, 39.1902797], [-75.5285903, 39.1904745],
    [-75.5286306, 39.1906693], [-75.5286681, 39.1908647], [-75.5287052, 39.1910613], [-75.5287501, 39.1912685],
    [-75.5288074, 39.1914671], [-75.5288879, 39.1916636], [-75.528999, 39.191853], [-75.5291444, 39.1920294],
    [-75.5293232, 39.1921866], [-75.5295407, 39.1923259], [-75.5297712, 39.192433], [-75.5300178, 39.1925142],
    [-75.5302759, 39.1925693], [-75.5305411, 39.1925973], [-75.5308089, 39.1925976], [-75.5310863, 39.1925678],
    [-75.5313441, 39.1925108], [-75.5315895, 39.1924274], [-75.5318183, 39.1923192], [-75.5320265, 39.1921881],
    [-75.5322101, 39.1920359], [-75.5323643, 39.1918643], [-75.5324881, 39.1916671], [-75.5325666, 39.1914665],
    [-75.5326063, 39.1912601], [-75.532612, 39.1910532], [-75.5325912, 39.1908492], [-75.5325531, 39.1906491],
    [-75.5325037, 39.1904437], [-75.5324545, 39.1902493], [-75.5324074, 39.1900555], [-75.5323639, 39.1898612],
    [-75.5323229, 39.1896661], [-75.5322825, 39.1894703], [-75.5322393, 39.1892654], [-75.5321968, 39.1890696],
    [-75.5321541, 39.1888744], [-75.5321129, 39.1886794], [-75.5320742, 39.1884842], [-75.5320371, 39.1882883],
    [-75.531996, 39.188082], [-75.5319478, 39.1878836], [-75.5318815, 39.1876853], [-75.531787, 39.187491],
]

FACTS = {
    "name": {"value": "Dover Motor Speedway", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside the stand OpenStreetMap calls "Frontstretch Grandstand". Where on the straight it is is our estimate.
    "start_line": {"line": [[-75.5286533, 39.1900316], [-75.5285389, 39.1900464]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 15, "source": "Read from the 1 m heights: how far the banking reaches",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [395874675], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # The 1 m heights show the banking, and the road leans as they have it, up to this.
    "steep_banks": {"most_deg": 24, "source": "NASCAR's published banking (Wikipedia)", "licence": "none needed: a fact",
                    "estimated": False},
    # The heights keep part of the Monster Bridge, whose seats are over the third turn (racingcircuits.info), as ground: a
    # metre high and 16 m long, straight up and down at both ends.
    "straight_over": [{"line": [[-75.5322889, 39.1899681], [-75.5322251, 39.1896658]],
                       "source": "The USGS's 1 m heights", "licence": "none needed: a fact", "estimated": False}],
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
