"""The sheets NSW Spatial Services' 5 m DEM is downloaded by: which half-degree square each covers, and its name.

Read from the Spatial Collaboration Portal's index of them on 26 Dec 2026 (`Hosted/Elevation_Index_Public/
FeatureServer/0`, fields `zone` and `dems5mid`): 343 sheets of NSW's 1:100,000 map series, the ACT among them. The
index has hardly changed since 2022, so it's kept here and a build doesn't ask for it.
"""

from __future__ import annotations

import re
from functools import lru_cache

SHEET_DEG = 0.5


@lru_cache(maxsize=1)
def sheets() -> dict[tuple[int, int], tuple[int, str]]:
    """(west edge, south edge), in half degrees of GDA94 -> (MGA zone, the sheet's file name without its .zip)."""
    out = {}
    for run in re.finditer(r"(\d+) (-\d+)((?:\s+[A-Za-z]\S*)+)", _TABLE):
        for col, name in enumerate(run[3].split(), int(run[1])):
            zone = 54 if col < 288 else 55 if col < 300 else 56
            out[col, int(run[2])] = (zone, f"{name}-DEM-AHD_{zone}_5m")
    return out


# Runs of neighbouring sheets, west to east: the first one's west edge and the run's south edge, then their names.
_TABLE = """
304 -57 Warwick MountLindesay Murwillumbah TweedHeads
297 -58 Thallon Burrenbar Boomi Goondiwindi Yetman Texas Stanthorpe Drake Bonalbo Lismore Ballina
282 -59 FortGrey OliveDowns Tibooburra Tongowoko ThurlooDowns BerawinniaDowns Talyealye Brindingabba Yantabulla
Enngonia Gerara Weilmoringle Goodooga LightningRidge Dunumbral MogilMogil Bunarba Moree CroppaCreek Yallaroi Ashford
Clive Tenterfield Coaldale Woodburn
282 -60 HawkerGate Milparinka Yantara CliftonBore Urella Urisino Wanaaring Tinchelooka FordsBridge LowerLila
Warraweena Brewarrina Narran Cumborah Dungalear Collarenebri BunnaBunna Bellata Gravesend Bingara Inverell GlenInnes
NewtonBoyd Grafton BarePoint
282 -61 Smithville MountArrowsmith CobhamLake Yancannia Monolon Tongo Kango UtahLake Toorale Bourke MountOxley
Gongolgon Geera Carinda Walgett Pilliga WeeWaa Narrabri Horton Cobbadah Bundarra Guyra Ebor Dorrigo CoffsHarbour
282 -62 Teilta Bancannia Wonnaminta Kayrunnera WhiteCliffs Yantabangee Thoolabool Winbar Louth Gunderbooka Byrock
Glenariff Hermidon Quambone Coonamble Gwabegar Baradine BaanBaa Boggabri Manilla Bendemeer Armidale Carrai
Macksville Nambucca
282 -63 Corona FowlersGap Nuchea Grasmere MenaMurtee Callindra Nelyambo Innesowen Booroondarra Cobar Sussex Coolabah
Canonba MountHarris Gulargambone Tenandra Coonabarabran TambarSprings Curlewis Tamworth Nundle Yarrowitch Cowarral
Kempsey KorogoroPoint
282 -64 BrokenHill Taltingan Topar Bunda Wilcannia Murtee Woolakulkra Barnato TheMeadows Wrightville Canbelego
Hermidale Nyngan Warren Bundemar Gilgandra Mendooran Coolah Blackville Murrurundi Ellerston UpperManning Wingham
CamdenHaven
282 -65 Thackaringa Redan Menindee Nartooka Teryawynia Manara BadenPark Neckarboo Keewong LachlanDowns Nymagee
Bobadah Tottenham Dandaloo Narromine Dubbo Cobbora Gulgong Merriwa Muswellbrook Camberwell Dungog Bulahdelah Forster
282 -66 Buckalow MiddleCamp LakeTandou Bono Boolaboolka Darnick Ivanhoe Conoble Coombie MountAllen Kilparney
Gindoono BoonaMount Tullamore PeakHill Wellington Euchareena Mudgee MountPomany HowesValley Cessnock Newcastle
PortStephens
282 -67 Scotia Popiltah Cuthero Pooncarie Mulurulu Manfred Kilfera Mossgiel Willandra Hillston Cargelligo
Tullibigeal Condobolin BoganGate Parkes Molong Orange Bathurst Wallerawang StAlbans Gosford LakeMacquarie
282 -68 LakeVictoria Bunnerungee Para Arumpo Turlee Hatfield Culpataro Booligal Muckerumba Merriwagga RankinsSprings
Ungarie Wyalong Marsden Grenfell Cowra Blayney Oberon Katoomba Penrith Sydney
282 -69 Lindsay Wentworth Mildura WildDog Bidura Paika Oxley OneTree Gunbar Kooroongal Griffith Ardlethan Barmedman
Temora Young Boorowa Crookwell Taralga Burragorang Wollongong PortHacking
284 -70 Nowingi Robinvale Weimby Balranald DryLake Hay Moggumbill Coleambally Yanco Narrandera Coolamon Junee
Cootamundra Yass Gunning Goulburn MossVale Kiama
286 -71 Nyah SwanHill Moulamein Wanganella Conargo Jerilderie Urana Lockhart WaggaWagga Tarcutta Tumut Brindabella
Canberra Braidwood Ulladulla JervisBay
287 -72 Kerang Cohuna Mathoura Tuppal Berrigan Buraja Walbundrie Holbrook Rosewood Yarrangobilly Tantangara
Michelago Araluen BatemansBay
289 -73 Echuca
291 -73 Dookie Wangaratta Albury Tallangatta Corryong Kosciusko Berridale Cooma Cobargo Narooma
296 -74 JacobsRiver Numbla Bombala Bega GoalenPoint
297 -75 Bendoc Craigie Eden GreenCape
"""
