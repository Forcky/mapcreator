"""Western Australia's timber road bridges: which bridges on its roads are timber, from Main Roads WA's "Structures"
(CC BY 4.0; `providers.wa.main_roads`), read from its GeoJSON on 26 Dec 2026 (the catalogue's date: 24 Dec 2026).

State, council and other public roads alike. The dataset is small and rarely changes, so what a build needs of it is
kept here, as the rail crossings' is: each bridge's longitude, latitude, length in metres, whether it's timber, and what
it crosses. A bridge counts as timber where its superstructure is (round or sawn logs, or laminated timber), 742 of
them; one with timber piers under concrete or steel doesn't. The others within 120 m of a timber one are listed too, so
that a new bridge beside an old one stays concrete (`core.timber_bridges.styles` takes the nearest). Bridges Main Roads
says aren't in use or are demolished are left out, as are footbridges and rail bridges.
https://catalogue.data.wa.gov.au/dataset/mrwa-structures
"""

from __future__ import annotations

from functools import lru_cache

from mapcreator.providers.wa import main_roads

SOURCE = "Main Roads WA's structures"
ATTRIBUTION = main_roads.attribution(
    "Structures", note="Used only for which of the route's bridges are timber.")


@lru_cache(maxsize=1)
def _all() -> tuple[tuple[float, float, float | None, bool, str | None], ...]:
    rows = (row.split("|") for row in _TABLE.strip().splitlines())
    return tuple((float(lon), float(lat), float(length) or None, kind == "T", name or None)
                 for lon, lat, length, kind, name in rows)


def bridges(bbox: tuple[float, float, float, float]) -> list[dict]:
    """The bridges in a box (west, south, east, north): `{"lon", "lat", "timber", "length_m", "name", "source"}`."""
    w, s, e, n = bbox
    return [{"lon": lon, "lat": lat, "timber": timber, "length_m": length, "name": name, "source": SOURCE}
            for lon, lat, length, timber, name in _all() if w <= lon <= e and s <= lat <= n]


# longitude|latitude|length in metres|T timber, O another material|what it crosses
_TABLE = """
114.74196|-28.94855|26.6|T|Greenough River
115.01624|-33.94965|31.3|T|Margaret River
115.01810|-33.86692|13.32|T|Cowaramup Brook
115.02874|-34.01148|13.43|T|Boodjidup Brook
115.02881|-34.04009|8.4|T|Calgardup Brook
115.03023|-33.90780|10.22|T|Ellen Brook
115.03081|-33.66813|13|T|Gunyulgup Brook
115.03120|-33.79476|28.7|T|Wilyabrup Brook
115.03420|-29.23546|103.4|T|Irwin R (Mountain Bridge)
115.04903|-33.82370|12.75|T|Willyabrup Brook
115.06780|-33.93383|12.36|T|Big Brook
115.06970|-33.82428|8.07|T|Wilyabrup Brook
115.07372|-33.94559|23.2|T|Margaret River
115.08507|-33.90967|13.3|T|Bramley Brook
115.11420|-34.13018|13.34|T|McLeod Creek
115.12493|-33.62879|25.6|T|Toby Inlet
115.14165|-34.28792|15.45|T|West Bay Creek-Dev.Of M007
115.14910|-34.07725|17.08|T|Chapman River
115.15955|-33.74125|13.5|T|Island Brook (Yelverton Brg)
115.16300|-34.21762|12.6|T|Glenarty Creek
115.16589|-33.84161|14.7|T|Carbunup Brook
115.16882|-33.69732|13.5|T|Mary Brook
115.17149|-33.84182|14.57|T|Carbunup River
115.17900|-33.64340|18.8|T|Station Gully Drain
115.18829|-34.07397|37.8|T|Chapman Brook (Upper)
115.18942|-33.74831|19.2|T|Carbunup River
115.18952|-34.02304|17.4|T|Upper Chapman River
115.18977|-33.69854|31.5|T|Carbunup River
115.19270|-33.64768|7|T|Marybrook Drain
115.19396|-34.16352|111.83|T|Blackwood River
115.19417|-30.30254|61.8|T|Hill River
115.20135|-33.67588|13.39|T|Carbunup River
115.20489|-33.65212|35.41|T|Lennox River Drain
115.20692|-33.92176|37.5|T|Margaret River
115.21608|-34.09297|92.45|T|Blackwood River
115.23025|-33.75158|16.47|T|Buayanyup River
115.23200|-33.65744|13|T|Lockes Swamp Drain
115.24293|-33.77426|8.22|T|Ironstone Gully
115.24571|-34.20418|11.8|T|Glenarty Creek
115.24602|-33.71889|27.2|T|Buayanyup River
115.24706|-33.65953|30.2|T|Buayanyup Main Drain
115.24766|-33.68493|24.8|T|Buayanup Main Drain
115.24771|-33.67790|26.1|T|Buayanyup Main Drain
115.25556|-33.77424|8.12|T|Pwd.Drain
115.26683|-29.21780|49.6|T|Irwin R.(Strawberry Brg.)
115.27041|-34.26014|19.3|T|Scott River
115.29429|-33.71634|16.46|T|Buayanyup B Drain
115.32398|-33.65591|36.1|T|Vasse River Diversion Channel
115.32448|-33.68353|6.2|T|Vasse Sub A Drain
115.33996|-34.06898|4.5|T|Adelaide Brook (Lh466287)
115.34586|-33.65372|7.03|T|Vasse River
115.35070|-33.65892|12.9|T|Vasse River
115.35692|-34.06651|3.7|T|Lh482291
115.35879|-33.72564|19.22|T|Vasse River-Chapman Hill Brg.
115.36183|-34.03332|3.85|T|Lh486327
115.39199|-34.07672|97.1|T|Blackwood River
115.40008|-34.29264|18.4|T|Scott River
115.41008|-33.65282|20.37|T|Sabina River
115.42009|-33.61652|54|T|Wonnerup Estuary - Vasse River
115.42595|-33.61330|32.46|T|Wonnerup Estuary-Island Brg.
115.44115|-33.65364|26.07|T|Abba River
115.47040|-30.26860|50.7|T|Boothendarra Creek
115.47104|-30.33702|24.9|T|Hill River
115.47924|-33.60168|24.8|T|Ludlow River
115.48082|-33.60365|18.4|T|Ludlow River
115.50387|-33.69984|13.82|T|Abba River
115.50774|-30.71315|49.17|T|Minyulo Brook
115.51425|-33.71434|8.7|T|Abba River
115.55555|-31.30401|41.52|T|Moore River
115.55676|-33.60988|18.8|T|Ludlow River
115.55809|-30.74845|12.15|T|Cataby Brook (Oliver's Bridge)
115.56430|-33.55094|62|T|Capel River
115.56764|-34.09805|16.29|T|Milyeannup Brook
115.57233|-33.51869|18.96|T|Gynudup Brook
115.57256|-33.51864|18.78|O|Gynudup Brook
115.57743|-33.51113|8.22|T|Gynudup Brook
115.58187|-33.50122|13.2|T|Gynudup Brook
115.60608|-34.08192|55.7|T|Blackwood River (Robert's Brg)
115.60714|-31.30242|24.6|T|Gingin Brook (Junction Bridge)
115.62048|-34.07186|19.58|T|Red Gully
115.62316|-33.49937|11.07|T|Gynudup Brook
115.63143|-30.89414|31.08|T|Caren Caren Brook
115.63194|-33.50989|37.2|T|Gynudup Brook
115.66421|-33.80140|16.27|T|Mill Brook
115.67780|-33.35051|76.2|T|Preston River
115.68671|-33.95807|37.65|T|St John Brook
115.69403|-33.82335|35.48|T|St John Brook
115.70223|-33.35370|30.4|T|Ferguson River
115.70439|-33.65216|15.23|T|Ironstone Gully
115.70644|-30.98736|43.6|T|Moore R.(Regans Ford)
115.70721|-34.28175|19.7|T|Barlee Brook
115.72246|-33.10758|21.5|O|Harvey Diversion Drain
115.72304|-33.10748|23.6|T|Harvey River Diversion Drain
115.72482|-33.36771|19.15|T|Ferguson R - Seven Mile Bdg
115.73198|-33.27438|48.6|T|Brunswick River
115.73373|-33.47932|67.9|T|Preston River
115.73424|-33.49213|12.5|T|Joshua Brook
115.73518|-33.82257|6.35|T|Padbury Brook
115.73621|-32.81675|43.55|T|Harvey River
115.73644|-33.32201|13.1|T|Vindictive Drain
115.73747|-33.31957|11.98|T|Vindictive Drain
115.74280|-33.50989|31|T|Preston River
115.75660|-33.65339|18.72|T|Capel River South
115.75835|-33.43568|6.72|T|Crooked Brook
115.76008|-33.38657|23.57|T|Ferguson River
115.76026|-33.99951|18.77|T|Carlotta Brook
115.76075|-33.99869|20.5|T|Nannup Brook
115.76230|-34.22788|23.5|T|Barlee Brook
115.76443|-34.23126|11.95|T|Iffley Brook
115.76597|-32.86849|35.4|T|Harvey River Main Drain
115.76633|-33.97723|12.36|T|Dry Brook
115.76655|-33.97489|128.5|T|Blackwood River
115.76763|-33.64419|18.85|T|Capel River North
115.76775|-33.53981|31.51|T|Preston River-Argyle Bridge
115.76847|-34.02362|14.35|T|Carlotta Brook
115.76920|-34.03866|10.5|T|Carlotta Brook
115.77021|-31.98283|31.65|T|Railway (Congdon St)
115.77129|-33.32832|12.5|T|Paradise Creek
115.77145|-33.32843|12|O|Victory Main Drain
115.77579|-34.08144|9.5|T|Carlotta Creek
115.77684|-34.32957|43|T|Donnelly River
115.77692|-33.22455|18.3|T|Wellesley River
115.77710|-33.39284|18.9|T|Ferguson River
115.78096|-34.22929|13|T|Iffley Brook
115.78419|-33.21131|29.4|T|Wellesley River (Kemerton)
115.78505|-32.50865|45.2|T|Serpentine R-Stake Hill
115.78696|-33.20546|26|T|Wellesley River
115.78765|-33.56060|24.94|T|Preston River(Bendall's Brg)
115.78839|-33.45073|6.35|T|Crooked Brook
115.79198|-33.39346|24.46|T|Ferguson River
115.81154|-33.40523|24|T|Ferguson River
115.81171|-33.32071|18.3|T|Henty Brook
115.81183|-34.03407|13.83|T|Long Gully
115.81190|-34.41459|12.96|T|Carey Brook
115.81240|-33.92063|8|T|Ellis Creek
115.81267|-33.56150|50.15|T|Preston River
115.81344|-33.20173|14|T|Mornington River
115.82228|-33.25417|24.66|T|Brunswick River
115.82373|-33.41043|25.46|T|Ferguson River
115.82544|-32.52282|17.52|T|Nambeelup Brook
115.82561|-33.57126|52.35|T|Preston River
115.82565|-32.58612|3.6|O|Buchanans Drain
115.82608|-32.58536|89.2|O|Murray River (Ravenswood)
115.82626|-32.58526|85.4|T|Murray R. (Ravenswood)
115.82750|-33.72869|13|T|Capel River-South Branch
115.83808|-33.44156|12.96|T|Ferguson River
115.85310|-33.55789|31.8|T|Preston River
115.85315|-32.01096|144.6|T|Canning Bdg(Canning R-D/Strm)
115.85317|-32.01104|144.6|T|Canning Bdg(Canning R-U/Strm)
115.85334|-32.90483|11.92|T|Drain
115.85741|-33.44934|14.92|T|Kerr's Bridge - Ferguson River
115.85936|-32.51105|13.29|T|Nambeelup Brook
115.86247|-33.99696|8.9|T|Nannup Brook
115.86620|-33.02841|13.4|T|Harvey River
115.86675|-33.86116|61.4|T|Blackwood River - Maidments
115.87746|-32.62725|97.9|T|Murray River - Pinjarra
115.87937|-33.05354|19.4|T|Harvey River Diversion Drain
115.88038|-32.64427|26.7|T|Oakley Brook
115.88193|-32.58539|31.5|T|Dandalup River
115.88212|-33.56443|25.9|T|Thomson Brook
115.88408|-33.58956|13.33|T|Thomson Brook
115.89120|-33.60755|19.4|T|Thomson Brook
115.89413|-33.56012|19.1|T|Charley Creek
115.89659|-34.40116|7.7|T|Beedalup Brook (Lg984926)
115.89718|-33.56739|13.82|T|Charleys Creek
115.89908|-32.90542|9.13|T|Yalup Brook
115.90063|-32.33373|20|T|Serpentine River
115.90139|-32.85227|12.33|T|Harvey Water's Waroona Main Channel
115.90163|-32.02762|102.3|T|Canning R.(Riverton Brg)
115.90466|-31.34778|9.7|T|Gingin Brook
115.90738|-33.86664|7.9|T|Running Brook
115.90974|-33.07644|23.56|T|Harvey River
115.91254|-31.38018|7.3|T|Lennard Brook
115.91426|-33.61748|18.7|T|Thomson Brook
115.91570|-31.93136|237.7|T|Swan R.(Garratt Rd)Downstream
115.91604|-31.93134|236.4|T|Swan River (Garratt Rd.)
115.91913|-32.73275|7.1|T|Crows Creek
115.91944|-32.73655|7|T|Unknown Creek
115.91990|-33.84548|86|T|Blackwood River-Wrights Brg.
115.92620|-33.82600|19.2|T|Balingup Brook
115.92798|-33.61860|18.53|T|Thomson Brook
115.93330|-32.51717|19.6|T|North Dandalup River
115.93362|-32.25424|17.5|T|Berriga Drain
115.93387|-33.53623|21.9|T|Preston River
115.93626|-32.51577|19.55|T|North Dandalup River
115.93801|-33.37674|6.49|T|Stones Brook
115.93833|-32.69079|25.7|T|Marinup Brook
115.93855|-33.38911|7.5|T|Unknown
115.93893|-33.38459|38|T|Collie River
115.94113|-32.02942|84|O|Canning River Dnstream Bridge
115.94135|-34.21372|31.1|T|Donnelly River(One Tree Brg)
115.94144|-32.02943|64.3|T|Canning River Upstream Bridge
115.94720|-33.53581|22|T|Preston River
115.95026|-32.27528|11.25|T|Oaklands M.D.
115.95026|-33.79491|31.23|T|Balingup Brook
115.95196|-32.25867|12.8|T|Oaklands M.D.
115.95412|-33.79836|31.5|T|Balingup Brook
115.95658|-32.62101|5.45|T|Unknown
115.95828|-31.87565|6.83|T|Bennett Brook (Benara Rd)
115.95930|-33.78351|37.65|T|Balingup Brook
115.96137|-31.90018|140|T|Guildford Road Bridge (Swan R)
115.96466|-33.40008|7.1|T|Unknown
115.96611|-32.04339|79.45|T|Canning River (Royal St Bdg)
115.96866|-31.90627|92.95|T|Helena River
115.96921|-32.16536|36|T|Wungong River
115.96989|-33.52844|25.38|T|Preston River
115.97162|-34.59443|7.95|T|Dombakup Creek
115.97165|-31.89477|142.35|T|Swan River (Barkers Bridge)
115.97675|-34.61759|6|T|Creek
115.97682|-34.60206|5|T|Dombakup Brook
115.97826|-33.78508|18.47|T|Balingup Brook
115.97836|-34.60228|5.2|T|Dombakup Cr
115.97989|-34.10119|18.95|T|Donnelly River
115.98376|-33.78258|37.1|T|Balingup Brook
115.98734|-33.53316|13.53|T|Preston River
115.98867|-32.20648|4.3|T|Oaklands Main Drain
115.99126|-33.21286|12.7|T|Brunswick River
115.99158|-32.36312|44.3|T|Serpentine River
115.99251|-34.50667|53.3|T|Warren River
115.99500|-32.17885|16.51|T|Wungong River
115.99692|-32.69665|8|T|Marinup Brook
115.99708|-33.77996|12.32|T|Balingup Brook
115.99886|-30.63966|35.55|T|Moore R.Hospital Bridge
115.99918|-32.06641|69|O|Canning River
115.99923|-32.06640|80|T|Canning River
116.00179|-34.49691|12.3|T|Treen Brook - Trout Farm
116.00380|-31.78971|53.52|T|Ellen Brook
116.00389|-30.63052|8.45|T|Moore River (Near Clarke St.)
116.00526|-30.63702|50|T|Moore River(Near Moore St.)
116.00934|-31.64835|21.47|T|Ellen Brook
116.01261|-30.66267|18.35|T|Yadgena Brook
116.01388|-31.86279|12.35|T|Jane Brook(Sweeting Bridge)
116.01389|-31.86321|6.55|O|Jane Brook
116.01399|-31.86278|11.99|O|Jane Brook
116.01478|-30.81478|24.43|T|Moore River N.B.
116.01596|-31.90505|55.92|T|Helena River
116.01695|-32.11377|57|T|Canning River
116.01700|-32.09190|31.8|T|Canning River
116.02237|-31.78211|151.69|T|Swan River
116.02333|-34.45243|23.6|T|Lefroy Brook
116.02494|-34.44364|25|T|Lefroy Brook
116.02576|-34.44301|23.8|T|Lefroy Brook
116.02591|-30.66024|37.4|T|Yadgena Brook
116.02636|-33.93579|84.8|T|Blackwood River
116.02732|-32.61908|43.9|T|South Dandalup River
116.03089|-34.47567|34.35|T|Raper's Bridge - Lefroy Brook
116.03260|-34.10621|18.75|T|Donnelly River
116.03564|-29.91575|13.37|T|Salt Creek
116.03582|-30.47313|18|T|Prye Brook
116.04068|-32.34082|7.4|T|Gooralong Brook (Mk095212)
116.04248|-31.03351|84.2|T|Moore River (Mogumber Bridge)
116.04322|-30.93257|15.51|T|Moore River(Gillingarra Brg)
116.04340|-34.36073|19.7|T|Lefroy Brook
116.04426|-30.42569|14.75|T|Unknown Crossing
116.04774|-31.92031|44|T|Helena River
116.05251|-34.49457|19.83|T|Lefroy Brook (Big Brg)
116.05312|-29.93584|19.7|T|Salt Creek
116.05313|-33.07278|11.93|T|Harvey River (Five Mile Brg)
116.05501|-34.00168|7.75|T|Mokerdillup Brook
116.05724|-33.99588|18.72|T|Quagamirup Brook
116.05798|-32.37408|30.67|T|Serpentine River
116.06176|-34.45163|9.1|T|East Brook (Mg136872)
116.06746|-34.58113|11.25|T|Dombakup Brook
116.06792|-33.75375|11.93|T|Bypassed By B/No. 6048
116.07054|-31.63292|5.2|T|Brockman River Tributary
116.07622|-32.76207|55.1|T|Murray River (Nanga Brg)
116.09045|-34.42661|6|T|Eastbrook
116.09061|-34.42731|8.87|O|East Brook
116.09094|-31.98470|9.8|T|Piesse Gully
116.09601|-34.41542|24.7|T|East Brook
116.09921|-32.12779|33.15|T|Canning River
116.10342|-31.57036|19.58|T|Brockman River
116.10456|-32.80128|6.55|T|Nanga Brook
116.10638|-33.90586|50.8|T|Hester Brook
116.10648|-33.50701|6.74|T|Preston River
116.10874|-31.56605|25|T|Brockman River
116.11301|-31.51230|6.7|T|Brockman River
116.11430|-33.88872|18.6|T|Dalgarup Brook
116.11438|-33.52669|62.6|T|Preston River
116.11554|-31.49472|38.4|T|Brockman River
116.11676|-33.83668|19.5|T|Hester Brk(Facci's Brg)
116.11834|-33.85910|19.75|T|Hester Brook
116.12170|-32.14888|45|T|Canning River
116.12689|-33.37876|48.1|T|Collie River(Bussell's Brg)
116.13102|-31.87811|7.35|T|Jane Brook
116.13383|-33.96762|129.6|T|Blackwood River
116.14014|-33.80758|13.3|T|Doyes Bridge - Hester Brook
116.14085|-34.63277|12.4|T|Gardner River
116.14677|-34.61266|13.25|T|Gardner River
116.14755|-31.55861|24|T|Brockman R-Replaces 4829
116.15252|-32.11828|23.9|T|Kangaroo Gully
116.15402|-33.36677|61.4|T|Collie River
116.15555|-34.47053|43.44|T|Warren River (Mg222852)
116.15707|-33.35665|62.1|T|Collie River
116.15738|-34.67634|12.35|T|Unknown
116.15939|-32.22726|4.32|T|Canning River Tributary (Mk207339)
116.16343|-33.38688|30.1|T|Collie River South
116.16425|-33.36083|68.14|T|Collie River
116.16804|-34.67219|13.8|T|Palm Creek
116.16831|-31.97388|6.45|T|Hay Creek (Mk212619)
116.17207|-34.32931|12.87|T|Smith Brook
116.17287|-34.34430|13.2|T|Smith's Brook
116.17301|-34.42474|43.6|T|Warren River
116.17396|-33.82537|12.7|T|Hester Brook
116.17908|-34.07591|18.66|T|Donnelly River
116.18109|-34.42775|9.1|T|Snake Gully
116.18113|-34.49343|14.9|T|Big Hill Brook
116.18765|-31.98075|7.3|T|Pickering Brook (Mk231613)
116.18948|-31.74903|23.6|T|Wooroloo Brook
116.18973|-31.74181|14.8|T|Wooroloo Brook
116.19205|-33.39440|12.6|T|Collie River S.B.
116.19413|-32.24535|9.95|T|Canning River (F.D)
116.19644|-33.40381|44.2|T|Collie River S.B.
116.19857|-32.15422|14|T|Poison Gully (White Well)
116.20586|-34.21535|55.93|T|Wilgarrup River
116.20647|-34.36585|12.65|T|Smith Brook
116.20915|-30.98135|74.53|T|Moore River East
116.21355|-31.95994|7.7|T|Manns Gully
116.21706|-34.68585|12.5|T|Boorara Brook
116.21770|-34.41821|42.5|T|Warren River
116.22086|-34.61289|11.95|T|Gardner River-Boorara Brk
116.22200|-33.30943|66|T|Collie River
116.22385|-33.99524|62.08|T|Blackwood River
116.22406|-31.76187|24.55|T|Wooroloo Brook
116.22811|-34.64704|12.5|T|Boorara Brook
116.23290|-34.26229|12.56|T|Wilgarrup River
116.23906|-30.89041|24.7|T|Capapora Brook
116.24527|-30.91771|26.08|T|Moore River E.B-Glentromie Brg
116.26288|-33.50485|7.5|T|Collie River South Tributary
116.26746|-32.37174|5.6|T|Mk309179
116.27434|-32.04854|12.1|T|Darkin River (Mk312537)
116.28317|-34.37543|61.3|T|Warren River (Upper)
116.28611|-34.64336|12.4|T|Canterbury River
116.28674|-33.52374|30.65|T|Collie River-S.B.
116.28937|-34.61236|13.43|T|Canterbury River
116.30200|-34.81801|6.6|T|Shannon Watershed
116.30576|-31.77514|13.36|T|Wooroloo Brook
116.30993|-33.96059|25.55|T|Waterhole Gully
116.31818|-33.38871|37.51|T|Collie River East
116.31838|-34.32184|20.4|T|Wilgarup River
116.32003|-32.08997|6|T|Beraking Brook
116.32431|-33.57833|6.76|T|Collie River (South East)
116.32497|-33.58879|23.5|T|Collie R. McAlinden Bridge
116.35532|-32.37880|7|T|Canning River
116.36576|-34.32108|11.79|T|Wilgarup River
116.37025|-34.83881|18.78|T|Shannon River
116.37039|-32.40543|6.04|T|Canning River (Mk406142)
116.37458|-34.33146|30.3|T|Wilgarrup River
116.38529|-33.82608|46.6|T|Boyup Brook
116.39819|-32.86568|68.73|T|Hotham River
116.39890|-33.84118|80.98|T|Blackwood River
116.40451|-33.95581|18.48|T|Tweed River
116.40461|-34.39037|31.25|T|Warren River
116.40630|-34.58879|36.9|T|Shannon River
116.40643|-33.91287|86.1|T|Blackwood River
116.41261|-30.99477|7.35|T|Pidgeoning Creek
116.41568|-31.61741|18.4|T|Jimperding Brook
116.41908|-33.91631|13.35|T|Gnowergerup Brk-Aeger's Brg.
116.41929|-31.53043|121.6|T|Avon River (West Toodyay Bdg)
116.42137|-32.88160|17.28|T|Marradong Brook
116.42509|-32.98818|79.5|T|Williams River
116.42577|-34.38927|25.4|T|Perup River (Deeside)
116.42607|-34.86352|10.6|T|Fourth River
116.42943|-34.64226|9.4|T|Fish Creek
116.42985|-33.97738|18.5|T|Tweed River
116.43297|-31.01399|6.2|T|Greendale Creek
116.43402|-31.45933|23|T|Toodyay Brook
116.44982|-33.92901|24.2|T|Gnowergerup Brook
116.45172|-31.50809|7.34|T|Waters Brook
116.45216|-32.87068|18.4|T|Marradong Brook
116.45490|-34.25744|14.6|T|Perup River
116.45773|-31.11516|12.04|T|Scully Brook
116.45833|-34.40390|40.5|T|Tone River
116.46081|-34.31972|25.38|T|Perup River
116.46881|-33.93142|32.55|T|Gnowergerup Brook
116.47651|-33.80257|17.9|T|4 Mile Gully-Campbells Brg.
116.47698|-31.41211|14.55|T|Toodyay Brook
116.47820|-32.79695|81.7|T|Hotham River
116.48181|-32.76643|67.5|T|Bannister River
116.48740|-33.80750|91.6|T|Blackwood River
116.49075|-34.00719|36.73|T|Tweed River
116.50363|-31.49259|14.47|T|Boyagerring Brk(Black Brg)
116.50556|-31.28038|22|T|Bolgart Brook
116.50645|-31.26610|13.25|T|Bolgart Brook
116.51090|-31.88277|23.95|T|Wundabiniring Brook
116.51354|-31.48504|5.25|T|Boyagerring Brook
116.51502|-33.04615|18.77|T|Coolakin Creek
116.51613|-31.57167|165|T|Avon R(Dumbarton)Sinclair Cros
116.51789|-31.32634|18.67|T|Toodyay Brook
116.51877|-32.67817|32.3|T|Bannister River
116.52048|-32.69813|8.2|T|Wessel's Brook
116.52182|-31.72061|123.6|T|Clackline Bdg (Clackline Brk)
116.52526|-31.71096|12.2|T|Nanamullen Brook
116.52552|-31.34054|13.3|T|Connor Brook
116.53498|-31.72473|7.5|T|Clackline Brook
116.54231|-33.81022|37.3|T|Dinninup Brook
116.55437|-34.40913|49.8|T|Tone River
116.55595|-32.79047|19.75|T|Crossman River
116.56086|-31.74205|6.87|T|Spencers Brook
116.56323|-31.62399|18.64|T|Mistake Creek
116.56361|-33.03295|17.25|T|Warrening Brook
116.56753|-33.04405|119.15|T|Williams River
116.56953|-34.91821|11.7|T|Inlet River
116.57179|-33.74281|18.77|T|Boree Gully
116.57950|-33.37947|27.2|T|Collie R.East-James Crossing
116.59435|-34.81696|54|T|Fernhook Falls (Mg627472)
116.59764|-33.67540|86|T|Blackwood River-Trigwells Brg.
116.60324|-32.61288|20.28|T|Bannister River
116.61055|-31.69885|4.1|T|Spencers Brook Tributary
116.61520|-31.70727|24.35|T|Spencers Brook (Hailstone Bdg)
116.61523|-32.32838|26.95|T|Dale River
116.61873|-31.48764|4.3|T|Wongamine Brook
116.61918|-31.48386|16.07|T|Wongamine Brook
116.63136|-34.98532|43.2|T|Deep River
116.63396|-31.57751|37.9|T|Wongamine Creek
116.64097|-31.54456|10.23|T|Wongamine Brook
116.64158|-35.00506|13.7|T|Deep River
116.65444|-31.56533|29|T|Mortlock R(North Branch)
116.66309|-32.29499|18.4|T|Kettle Rock Gully
116.66476|-33.87357|18.57|T|Dinninup Brook
116.66518|-31.91009|7.87|T|Mulyininjin Spring Bridge
116.66654|-31.65554|153.3|T|Avon River-Gairdner Street
116.66689|-30.93982|12.4|T|Mortlock River
116.66924|-32.01603|4.66|T|Talbot Brook
116.67100|-32.34582|12.75|T|Sherlock Gully
116.67496|-31.64680|73.4|T|Mortlock River
116.68094|-32.36526|11.63|T|Sherlock Gully
116.68102|-32.69829|13.04|T|Wandering Brook
116.68541|-32.75168|16.8|T|Wandering Brook
116.68645|-31.54091|13.38|T|Mortlock River
116.68784|-34.46385|11.15|T|Blake Stream
116.68873|-32.30064|30.6|T|Dale River
116.69054|-31.60904|86.6|T|Mortlock R Nth (Noggojerring)
116.69187|-31.60806|7.18|T|Mallabine Creek
116.69703|-31.64290|65.8|T|Mortlock River-Sth.Branch
116.70300|-31.77097|18|T|Heal Brook (Hamersley)
116.70796|-32.06848|20.77|T|Talbot Brook
116.71239|-34.97447|21.15|T|Walpole River
116.71632|-31.48675|43.5|T|Mortlock River
116.71774|-31.44089|24.83|T|Mortlock River
116.71922|-33.10200|111.5|T|Williams River (Borawing)
116.72344|-32.77900|37.3|T|14 Mile Brook
116.72548|-34.85774|19.36|T|Elsie Brook
116.72920|-34.86430|6.17|T|Elsie Brook (Mg750417)
116.73036|-32.75621|74.98|T|Hotham River (Old Rly Bridge)
116.73064|-31.67106|34.78|T|Mortlock River (Mortlock Bdg)
116.73457|-32.28638|32.15|T|Dale R.(Hobbs Brg)
116.74061|-30.93305|6.6|T|Hornsby Creek South
116.74220|-32.24872|12.9|T|Coverdale Creek
116.74393|-33.62878|7.55|T|Boyup Brook
116.74427|-33.63288|81|T|Arthur River
116.75194|-34.85246|7.55|T|Wedding Brook (Mg771432)
116.75294|-31.25452|25|T|Mortlock River
116.75377|-31.49208|39.45|T|Southern Brook
116.75600|-31.74303|7.52|T|Karabine Bridge
116.75768|-33.70420|43.7|T|Balgarup River (Wongarup)
116.75801|-30.98069|13|T|Kalguddering Creek
116.75916|-31.63227|15.4|T|Unknown
116.76522|-32.26499|38.2|T|Dale River (North)
116.76716|-31.02508|25.7|T|Gabbyquoiquoi Creek
116.76793|-32.12193|19.15|T|Talbot Brook
116.76817|-31.77484|7.24|T|Revelstoke Creek
116.76998|-31.89756|7.7|T|Bland Brook
116.76998|-31.89643|19.95|T|Bland's Brook
116.77102|-31.88879|59.5|T|Avon River - Middle Bridge
116.77169|-31.89197|180.2|T|Avon River
116.77881|-31.78703|8.93|T|Wooregong Brook
116.77982|-33.25486|18.65|T|Hillman River
116.78059|-31.89606|6.6|T|Tomney Bridge
116.78773|-32.26633|30.6|T|Dale River-Boyadine Bdg (West)
116.78785|-31.90275|6|T|Unknown
116.78914|-32.26957|25.5|T|South Dale River
116.79094|-34.91854|47.2|T|Frankland River
116.79250|-31.63002|13.7|T|Unknown
116.79253|-31.80976|117.2|T|Avon River
116.79830|-31.80412|3.6|T|Burges Brook
116.79923|-32.67369|6.9|T|Correring Brook
116.80016|-31.86611|7.23|T|Unknown
116.80123|-32.71888|7.1|T|Carabin Creek
116.80216|-32.01453|8.65|T|Gilgering Creek (Oakover Bdg)
116.80261|-31.80780|20.1|T|Unknown
116.80509|-31.97920|14.1|T|Gwambygine Ck (Wittenoom Bdg)
116.80541|-33.52063|56.7|T|Arthur River
116.80550|-33.47008|17.57|T|3 Mile Gully
116.80558|-32.46614|20.15|T|Mokine Brook
116.80711|-32.03923|7.7|T|Fleay's Bridge
116.80728|-31.86264|7.25|T|Graves Brook
116.80749|-31.96405|7.12|T|Cave Hill Bridge
116.80813|-33.30604|55.5|T|Hillman River
116.80916|-32.46464|13.85|T|Dale River
116.81119|-32.43473|24.8|T|South Dale River
116.81130|-33.29977|32.62|T|Daradine Gully
116.81137|-34.99459|69.1|T|Frankland River
116.81210|-33.47379|50.2|T|Arthur River
116.81210|-31.85735|14.25|T|Warawong Creek
116.81219|-33.74093|18.81|T|Balgarup River
116.81252|-31.82835|7.4|T|Hawkhurst Creek
116.81277|-31.82337|5.7|T|Ironbark Creek
116.81332|-33.59842|62.8|T|Arthur R.(Mudiarrup Brg)
116.81463|-31.94013|37.4|T|Mackie River
116.81532|-32.05448|14.7|T|Unknown
116.81574|-32.05603|4.9|T|Andrews Brook
116.81651|-33.35114|18.77|T|Darkan Gully
116.81837|-32.72427|20.13|T|Carabin Creek
116.81887|-33.31490|18.9|T|Hillman River
116.82203|-32.66143|12.26|T|Codjatotine Brook
116.82324|-32.19147|80.4|T|Dale River
116.82455|-33.60921|32.08|T|Kojonup Brook
116.83105|-32.39678|48.5|T|Dale River (South)
116.83390|-32.07496|111.57|T|Dale River
116.84073|-33.35574|23.6|T|Hillman River
116.84691|-33.23816|18.6|T|Dardadine Gully
116.85387|-33.86988|7.85|T|Dinninup Brook
116.85574|-33.05361|74.3|T|Williams River
116.86295|-33.41062|37.8|T|Arthur River
116.86475|-34.06350|19.03|T|Tone River
116.87403|-32.40034|28.5|T|Boyagin Brook
116.88028|-32.65312|18.3|T|Biberkine Brook
116.88172|-32.83265|25.75|T|14 Mile Brook
116.88536|-31.75227|19.8|T|Mortlock River
116.88572|-31.75208|7.4|O|Mortlock River
116.88716|-33.02889|13.58|T|Macdermott Brook
116.88869|-33.77547|55.7|T|Balgarup River
116.89037|-33.50922|55.8|T|Beaufort River
116.90161|-33.01316|32.45|T|Williams River
116.90190|-34.47805|55.35|T|Frankland R-Muirs Brg.
116.90394|-32.66254|49.68|T|Hotham River
116.91358|-34.94937|5.5|T|Unknown
116.91724|-34.94955|7.35|T|(Valley of Giants)
116.91747|-33.01635|6.2|T|Walkers Creek
116.92302|-33.72664|18.96|T|Kojonup Brook
116.92638|-33.01331|6.5|T|Fitts Creek
116.92973|-32.10722|88.5|T|Avon River
116.93040|-31.78123|26.7|T|Mortlock River
116.93942|-33.36837|108.8|T|Arthur River (Browns Bridge)
116.95335|-34.96780|36.85|T|Bow River
116.95485|-31.92752|30.75|T|Balley Balley Brook
116.95772|-32.31161|20.18|T|Mangading Brook
116.95906|-32.18598|11.85|T|Kellerberin Brook
116.96178|-31.71897|11.77|T|Unknown
116.96697|-32.03971|13.03|T|Correring Brook (West)
116.97315|-33.84626|13.3|T|Balgarup River (Near Murradup)
116.97587|-32.52469|4.6|T|Madderberring Brook
116.97701|-32.63985|32.23|T|Hotham River
116.97734|-34.30549|61.8|T|Frankland R-Riversdale Brg.
116.97862|-32.21026|113.35|T|Avon River
116.98512|-33.84153|32.1|T|Balgarup River
116.99139|-31.96528|14.3|T|Boomull Brook
116.99149|-34.96692|13.2|T|Karri Creek
116.99335|-33.21050|7.46|T|Tarwonga Brook
116.99505|-34.23902|43.76|T|Frankland River
116.99643|-31.72629|6|T|Pinkerton Gully
116.99705|-33.00626|13.15|T|Williams River
116.99724|-34.83042|6.3|T|Nile Creek
117.00008|-31.99848|26.01|T|Mungerding Creek
117.00235|-31.99381|26.1|T|Mackie River
117.00584|-31.62308|24.85|T|Mortlock River
117.00614|-32.41527|14.17|T|Glenester Brook
117.00618|-32.28078|62.9|T|Avon River (South)
117.00618|-33.24719|25.47|T|Tarwonga Brook
117.00936|-32.04578|17|T|Correring Brook (East)
117.00971|-31.65597|13.6|T|Mordinany Creek
117.01303|-32.36448|38.42|T|South Avon River
117.01367|-32.22286|30.65|T|Avon River(Jurakine Pool)
117.01489|-34.35758|55.85|T|Frankland River
117.01740|-33.27559|62.4|T|Arthur River
117.02107|-32.39058|5.47|T|Wabbing Creek
117.02498|-32.61768|5.33|T|Boonadgin Brook
117.02802|-32.37558|37.85|T|Sth Avon R. (Old Rustic Bdge)
117.02817|-31.19823|12.2|T|Tin Dog Creek - 104 Mile Brg.
117.02821|-32.40340|13.1|T|Glenester Brook
117.02970|-32.61798|35.7|T|Hotham River
117.04065|-34.95927|38|T|Kent River
117.04188|-33.36260|25|T|Quabing Gully
117.04362|-33.77456|19.24|T|Tarup Brook
117.04404|-32.44577|6.06|T|Keelocking Creek
117.04946|-32.45948|36.4|T|South Avon River
117.05158|-33.88198|24.7|T|Balgarup River
117.05573|-33.14436|24.6|T|Wangelling Gully
117.05740|-32.48772|3.1|T|South Avon River
117.05846|-31.79341|13|T|Mortlock River
117.07301|-32.81348|32.5|T|14 Mile Brook
117.07640|-34.35792|7.7|T|Unknown
117.08178|-32.56670|10.98|T|Mongebin Gully
117.08261|-32.58950|13.25|T|Thompson Brook
117.08376|-31.82369|13.55|T|Mortlock River
117.08505|-31.97885|20.83|T|Unknown
117.09101|-32.13798|7.5|T|Monjerducking Gully
117.09273|-32.82746|13.38|T|Murramurrin Creek
117.09616|-33.18763|26.4|T|Wangelling Gully
117.10242|-32.60921|61.55|T|Hotham River (Kamping Brg)
117.10480|-34.88453|15|T|Styx River
117.11055|-32.98702|10.3|T|Torbling Brook
117.12631|-32.66020|54.6|T|Hotham River
117.13017|-33.89945|18.75|T|Balgarup River
117.13228|-34.19973|14.16|T|Cowenup Brook
117.13512|-31.61365|13.25|T|Salt River Flats
117.14797|-33.88526|12.6|T|Mandalup Brook
117.14825|-32.71256|15.5|T|Candy's Creek
117.15049|-31.86162|23.24|T|Mortlock R. - Doodenanning Bdg
117.15434|-32.85889|7.13|T|14 Mile Brook (Dowsett's Brg)
117.15568|-33.83481|13.3|T|Kojonup Creek
117.15715|-32.57591|18.35|T|North Hotham River
117.16361|-32.74450|25.3|T|South Hotham River
117.16397|-32.73315|37.3|T|Hotham River (South)
117.17323|-34.55657|44.02|T|Kent River
117.17566|-34.22331|66.5|T|Gordon River
117.17746|-33.94259|13.32|T|Balgarup River
117.17834|-33.91442|7.6|T|Unknown
117.18047|-32.78128|11.3|T|Watson's Brook
117.18052|-34.19745|33.59|T|Uannup Brook
117.18228|-32.28527|38.2|T|Avon River
117.18544|-32.94330|16.35|T|Narrogin Brook
117.19178|-33.94831|11|T|Balgarup River
117.19274|-32.73533|32.5|T|Hotham River
117.19418|-34.99408|13.2|T|Blake
117.20095|-32.44415|14.16|T|Nalyaring Gully
117.20904|-32.54420|12.9|T|Hotham R - Dhues Brg. (North)
117.22198|-32.29793|26|T|Avon River
117.22598|-34.68669|5.3|T|Cleerilup Creek
117.23153|-32.75588|50.6|T|Hotham River
117.23781|-32.31022|42.15|T|Avon River North-Mills Bridge
117.23949|-33.03674|23.1|T|Gibson Brook
117.24013|-33.08857|10.85|T|Narrakine Gully
117.25274|-34.23102|45.3|T|Gordon River
117.25440|-33.64920|31.5|T|Carrolup River
117.25440|-33.14027|78.6|T|Arthur River
117.25674|-33.80272|31|T|Jackaneedup Creek
117.26619|-33.38340|6.53|T|Quangallin Brook
117.27345|-34.92655|13.4|T|Scotsdale Brk(London Brg)
117.27839|-32.71139|25.45|T|Wurrungnulling Creek
117.28114|-32.36163|38.38|T|Avon River
117.28184|-32.80646|26.3|T|Hotham River
117.28235|-33.79202|37.3|T|Carlecatup Creek
117.28317|-32.37423|25.8|T|Petercarring Brook
117.28441|-32.82429|20|T|Hotham River
117.28728|-32.50344|7.35|T|Petercarring Brook
117.29149|-33.38066|13.15|T|Quangallin Brook
117.29183|-34.98586|12.6|T|Unknown
117.29812|-32.82428|18.5|T|Darring Brook
117.29885|-34.98619|13.33|T|Little River
117.30131|-34.92854|15|T|Scotsdale Brook
117.30291|-32.43221|18.9|T|Petercarring Brook
117.30369|-33.82997|31.9|T|Carlecatup Creek
117.30610|-33.08132|18.67|T|Arthur River
117.30880|-34.21696|37.5|T|Slab Hut Gully
117.31250|-34.92279|18.81|T|Scotsdale Brook (Mt Lindesay)
117.31257|-33.75502|31.61|T|Carlecatup River
117.31833|-32.03118|3.65|T|Dangin Spring
117.32004|-32.77345|18.6|T|Commodine Creek
117.32139|-32.82429|12.7|T|Wardering Brook
117.32950|-34.17030|21.9|T|Slabhut Gully
117.33459|-33.31006|13.82|T|Wagin Brook
117.33692|-33.82568|19.3|T|Carlecatup Creek
117.34295|-33.31647|7|T|Dorderyemunning Creek
117.34296|-34.93138|18.75|T|Scotsdale Brook (Pitts Bridge)
117.34297|-34.93204|6.4|T|Scotsdale Brook
117.34758|-33.76669|10.45|T|Dort Creek
117.34855|-34.95841|7.26|T|Millars Creek
117.35217|-34.89607|18.7|T|Denmark River
117.35317|-32.43075|3.35|T|Sandplain Creek
117.35649|-34.95895|49.2|T|Denmark River
117.35687|-33.36513|18.15|T|Parkeyerring Lake
117.36408|-32.36470|25.3|T|Avon River
117.37416|-34.15045|18.8|T|Slabhutt Gully(Ham's Brg)
117.37675|-34.91185|6.34|T|Quickip River
117.37998|-32.10922|49.64|T|Salt River
117.40050|-32.37781|25.2|T|Avon River
117.40640|-34.83372|18.88|T|Mitchell River
117.41000|-33.49826|31.5|T|Boyerine Creek
117.41276|-31.94719|9.2|T|Bajaling Creek
117.41833|-33.73908|12.2|T|Unknown
117.42580|-32.05766|5.6|T|Salt River (Channel)
117.42593|-33.56346|18.93|T|Boyerine Creek
117.42817|-32.05896|31.4|T|Salt River (Channel)
117.44127|-33.73010|26.27|T|Carrolup River
117.44246|-31.94848|7.77|T|Warralling Creek
117.44575|-33.67142|6.75|T|Unknown
117.44973|-34.25266|42.1|T|Gordon River
117.45817|-32.56285|11.98|T|Woodebulling Brook
117.46465|-34.96549|61.65|T|Hay River
117.47784|-34.23140|110.1|T|Gordon River
117.47813|-31.96174|10.4|T|Warralling Creek
117.48238|-33.71491|4.5|T|Unknown
117.48784|-31.97661|57|T|Salt River
117.48940|-34.75903|18.78|T|Sheepwash Creek
117.49094|-33.93810|40.3|T|Wadjekanup River
117.50381|-34.95834|14.13|T|Wc# 0152 - Sleeman Main Drain
117.50817|-34.28766|24.8|T|Pinjalup Creek
117.50906|-34.99423|13.6|T|Cuppup Creek
117.51919|-35.00132|13.34|T|Cuppup Creek
117.52583|-32.51563|19.85|T|Woodebulling Creek
117.52776|-34.31374|13.3|T|Pinjalup Creek
117.53966|-32.07464|8.15|T|(Minor Creek)
117.55664|-34.84311|19.33|T|Blue Gum Creek
117.56913|-33.29221|24.3|T|Ballaying Gully
117.56949|-32.93677|13.4|T|Arthur R(Toolibin Lake Outlet)
117.57392|-32.93708|12.58|T|Unknown
117.57720|-34.65350|25.9|T|Hay River
117.59224|-33.74124|7.08|T|Unknown
117.60915|-31.96212|7.04|T|Salt River Tributary
117.61011|-33.51147|7.1|T|Bellakin Brook
117.61707|-33.78997|19.2|T|Ewlyamartup Creek
117.61966|-32.59645|22.85|T|Yealering Lake Outlet
117.62170|-32.72446|8|T|Boyning Gully
117.63283|-35.05139|14.3|T|Hortons Drain
117.63407|-34.04224|73.85|T|Gordon River
117.63436|-35.02109|23.8|T|Wc# 0129 - Torbay Main Drain
117.63968|-33.94688|6.04|T|Peringillup South
117.64147|-34.04742|18.1|T|Jam Creek
117.64464|-33.93850|21.98|T|Peringillup North
117.65754|-35.02656|19.13|T|Undeyup Creek
117.65766|-33.90725|47.94|T|Boyininnup Creek
117.66621|-33.30479|19.87|T|Washpool Gully
117.66814|-33.30524|19.17|T|Meinmuggin Gully
117.69209|-33.88720|3.2|T|Boyaninnup Creek
117.70171|-33.61110|19.35|T|Daping Creek
117.70376|-33.84231|6.7|T|Unknown
117.71692|-31.59388|19.05|T|Mooranoppin Creek
117.71847|-34.98381|11.65|T|Unknown
117.72151|-34.98457|27.5|T|Marbellup Creek
117.72576|-33.39825|44.22|T|Coblinine River
117.72601|-35.01130|12|T|Wc# 0009 - Marbellup Main Drain
117.72717|-35.00806|18.9|T|Marbellup Creek
117.72991|-33.39947|18.8|T|Coblinine River
117.77565|-34.88680|13.56|T|Phillips Brook
117.77922|-34.99724|13.13|T|7 Mile Creek
117.80099|-34.99764|15.6|T|5 Mile Creek
117.82419|-33.35999|18.8|T|Dongolocking Creek
117.82424|-33.36022|11.9|T|Dongolocking Creek
117.87346|-33.96580|15.46|T|Pallinup River
117.88284|-31.91611|13.83|T|Salt River
117.90431|-34.93822|31.4|T|Upper King River
117.91966|-34.98808|13.33|T|Yakamia Creek
117.92220|-33.99205|31.68|T|Pallinup River
117.94845|-34.94412|67.8|T|King River (Lower)
117.96065|-34.83215|25.5|T|Napier Creek
117.97735|-34.94867|171.12|T|Kalgan River (Lower)
117.99529|-34.58198|43.86|T|Kalgan River (Upper)
118.00008|-34.89546|77.25|T|Kalgan River (Upper)
118.00158|-34.89574|60.4|T|Kalgan River(Upper)
118.01680|-33.94074|37.48|T|Gnowergerup Brook
118.08524|-34.95435|13.4|T|Coodga River (Black Cat Creek)
118.18151|-34.32785|14.35|T|Paper Collar Creek
118.23612|-34.16004|92.45|T|Pallinup River
118.24625|-32.55976|19.43|T|Hyden River
118.26487|-34.06936|61|T|Warperup Creek
118.38247|-34.00503|49.1|T|Warperup Creek
118.72910|-34.40622|122.5|T|Pallinup R(Welstead Crossing)
118.97459|-33.91964|31.06|T|Gairdner River
120.21913|-33.60130|33|T|Jerdacuttup River
120.66920|-33.67150|46.1|T|Oldfield River
120.87102|-33.70985|25|T|Munglinup River
"""
