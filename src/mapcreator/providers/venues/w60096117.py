"""New Hampshire Motor Speedway, New Hampshire (OSM way 60096117): the oval.

It's driven anticlockwise. The published lap is 1.058 miles, 1.703 km (Wikipedia); OpenStreetMap's comes to 1.67 km.
Its bends lean 2 to 7 degrees.
"""

OSM = {"source": "OpenStreetMap", "licence": "ODbL 1.0", "estimated": False}

# The concrete wall round the outside, with a fence above it, as NASCAR's tracks have. A metre from the road's edge is our
# estimate.
OWN = {"source": "Our estimate", "licence": "none needed: our own", "estimated": True}
WALL = [
    [-71.4630598, 43.3608646], [-71.4630364, 43.3606515], [-71.4629583, 43.3604455], [-71.4628242, 43.3602459],
    [-71.4626532, 43.3600746], [-71.4624464, 43.359926], [-71.4622085, 43.3598041], [-71.4619328, 43.3597099],
    [-71.4616512, 43.3596553], [-71.4613613, 43.3596367], [-71.4610718, 43.3596537], [-71.4607899, 43.3597054],
    [-71.4605118, 43.3597963], [-71.4602712, 43.3599178], [-71.4600656, 43.3600696], [-71.4599006, 43.3602434],
    [-71.4597673, 43.3604376], [-71.4596661, 43.3606276], [-71.4595795, 43.3608182], [-71.4594986, 43.3610078],
    [-71.459414, 43.3612046], [-71.4593303, 43.3613917], [-71.4592433, 43.3615783], [-71.459154, 43.3617648],
    [-71.4590639, 43.3619516], [-71.45897, 43.3621472], [-71.4588809, 43.3623344], [-71.4587925, 43.3625218],
    [-71.4587045, 43.3627092], [-71.4586126, 43.3629051], [-71.458525, 43.3630927], [-71.4584379, 43.3632803],
    [-71.4583511, 43.3634679], [-71.4582637, 43.3636548], [-71.4581698, 43.363849], [-71.4580783, 43.3640369],
    [-71.4579972, 43.3642333], [-71.4579474, 43.3644407], [-71.4579461, 43.3646632], [-71.4579991, 43.3648731],
    [-71.458103, 43.3650722], [-71.4582524, 43.3652545], [-71.4584506, 43.3654224], [-71.4586748, 43.3655573],
    [-71.4589275, 43.3656629], [-71.4592014, 43.3657352], [-71.459488, 43.3657722], [-71.4597918, 43.3657728],
    [-71.4600782, 43.3657376], [-71.460353, 43.3656681], [-71.4606081, 43.3655647], [-71.4608434, 43.3654222],
    [-71.4610296, 43.3652583], [-71.4611745, 43.3650761], [-71.4612856, 43.3648875], [-71.4613799, 43.3646992],
    [-71.4614737, 43.3645036], [-71.4615636, 43.3643172], [-71.4616549, 43.3641312], [-71.4617471, 43.363945],
    [-71.4618433, 43.3637499], [-71.4619337, 43.3635625], [-71.462022, 43.3633745], [-71.4621083, 43.3631862],
    [-71.4621974, 43.3629896], [-71.4622829, 43.362802], [-71.4623697, 43.362615], [-71.462458, 43.3624283],
    [-71.4625474, 43.3622414], [-71.4626406, 43.3620455], [-71.4627281, 43.3618572], [-71.462813, 43.3616681],
    [-71.4628945, 43.3614778], [-71.4629734, 43.3612754], [-71.4630332, 43.3610744], [-71.4630598, 43.3608646],
]

FACTS = {
    "name": {"value": "New Hampshire Motor Speedway: oval", "source": "The track's operator", "licence": "none needed: a fact",
             "estimated": False},
    # Beside Victory Lane, by the front straight. Where on it is our estimate.
    "start_line": {"line": [[-71.4619408, 43.3631298], [-71.4620581, 43.363158]],
                   "source": "Our estimate, on OpenStreetMap's line", "licence": "ODbL 1.0", "estimated": True},
    "width": {"value_m": 17, "source": "Read from the 1 m heights: how far the banking reaches",
              "licence": "none needed: a fact", "estimated": True},
    # OpenStreetMap's name.
    "pit_lane": {"ways": [78277613], **OSM},
    "other_links": {"built": False, "source": "Our estimate", "licence": "none needed: our own", "estimated": True},
    # An oval has no ripple strips by rule.
    "oval": {"value": True, "source": "NASCAR's list of its tracks (Wikipedia)", "licence": "none needed: a fact", "estimated": False},
    "barriers_complete": {"value": True, **OWN},
    "barriers": [{"id": "outside", "kind": "concrete", "instead_of": [122432363, 122432366], **OWN, "line": WALL}],
    "debris_fences": [{"id": "outside_fence", **OWN, "line": WALL}],
}
