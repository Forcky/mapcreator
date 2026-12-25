"""Where Australia's climate is dry, from SILO's rainfall and temperature grids (CC BY 4.0): the ground there is straw,
not green, for most of the year (`core.landcover`).

Dry is the arid group (B) of the Koppen-Geiger classification, its steppe (BS) as well as its desert: the mean year's
rain (1996-2025) falls short of a threshold that rises with the mean temperature and with the share of the rain that
falls in summer. `scripts/make_dry_country.py` has the rule and its source, and writes the table below: one bit for each
0.1 degree cell. A build needs nothing else, so none fetches SILO.
"""

from __future__ import annotations

import base64
import zlib
from functools import lru_cache

import numpy as np

from mapcreator.providers.base import Attribution

ATTRIBUTION = Attribution(
    dataset="SILO climate data (rainfall 1996-2025 and temperature), as a map of dry climates",
    holder="© State of Queensland",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="Modified: worked out from SILO's grids. https://www.longpaddock.qld.gov.au/silo/",
)


@lru_cache(maxsize=1)
def _grid() -> np.ndarray:
    bits = np.frombuffer(zlib.decompress(base64.b85decode("".join(_TABLE))), np.uint8)
    return np.unpackbits(bits, count=ROWS * COLS).reshape(ROWS, COLS).astype(bool)


def is_dry(lon: float, lat: float) -> bool:
    """Whether the climate at a place is dry; False off the grid (the sea, and anywhere outside Australia)."""
    row, col = int((NORTH - lat) // CELL), int((lon - WEST) // CELL)
    return 0 <= row < ROWS and 0 <= col < COLS and bool(_grid()[row, col])


# -- the table (`scripts/make_dry_country.py`)
WEST, NORTH, CELL = 111.975, -9.975, 0.1  # degrees
ROWS, COLS = 340, 420
_TABLE = (
    "c-rk+J#O4a7#)g&=|T{lPC%S+kDzn`Vql6KAV;u(6lqczaN_`hxrU2$ac<yaB!z*cVI)qsK0!ny2I6ihIKYmqS$-i`<Sv&xA31NLa$X}qtEczP`+"
    "kNy93ebBJUl!+JUl!+JUng^TBI;1DWpO<0TJa8<L>7oAu1tG_&SR!p#mbMWms`&if|&zYYxS~BSIwCB>K~y6H^17BSH=4fORcrML;FABvOEN8(3I"
    "=>*w{4El1m|Umb~~j*d;`#k4HMq{AV*qW+k4Ipa1=>g4>|<xn=7o0RtOevBl^fLw%EHbu~fwkm=iGOHr!VL*uGDA0wG==k8YMbGV_5JzLpZLlHWx"
    "`PI6NJ=n8L@$GdVvCzyQq0&V2S@=k%)<eWPMBey4v@0@X7A!5q0n4KL%~tC+zd-mWnE~l@ge8vjWkA=3~}hmIlbAVoTP&sU3qj0c~Idk8TRRvMsZ"
    "#M30mWl^loZzTj)qybo=(?AWO&sk2^wv_&&7Z>})iXSXptp<q+BU)*pFi(vH(D)?1M!M_Y~rcDC9ES6WTr9;TLE$E_%FSW)C4WX<W?V9nXi$YW_w"
    "YP}0y*>g5!cQ>^sWt*pS!fm(*2({f8F6=o346HrBV}P^q8{u3k2cf?*d_`@sh6txMTsjCvkdVuY8pE*_{pPTuMhIJx!i%A8io_vD0YaIRiwnxZ?#"
    "4PyNV^DS4npK2q)?$%YXguYEgPW#m<-cZBXkFtbkTEIs1!fU=@(cim+R;PWUqXbTvx*>;P=y~*VPaJi7kIj>2iuTU$x)8sGqgIz$$1}NB8YBf}0}"
    "x5*v^-sYnl(1kaN&acHFE14Q|EvTg}X=#TYg`OslBe3;>*IGQ;KeTC;0o8I*NS_pb(D4VHDcrkz*Uo%y~0#Xi>_}YfV!EYxUV!|s3e4<&p_^lj-="
    "nNHF%o^(up?5mU;1zu*4q&0OJ}N*f=tAJnTjl8;{K2mM-g1aP3kva#!}pfZMJPo(uNIo&E{M+@f)fioIHc?}eq_)Q3Z#Qj=pY1)RpoHdPy%OlrZb"
    "w<A-KrF1$!HmaPWKj|AYb;p#<%5B(bG%AmswD2IU}B3Wt-yT;NBLC35I}V?u$8P=XE<WA|w}(nfoJmrUB!kkFKIbLS-ga6gE6q`LcmvHtAQh~2&T"
    "6<1XmFQm8}C{}3Re)Q?E3*AU^zN`xF-O)CJS0kLjWKTHkT*roiHZHigVf{1oE7parkm{G!jJ11XL(yO6ifg0oigiB;7w3F*#u~X_*(DcT?`?up{r"
    "~j0VyiAN>-U6SnBQKj{%>EF+rGTY3~%eE7u0{hsN`%=sJ1%q$NZCKS5yntfgSe$RYr3*u`wB6naVuTLpd^CbO?1ouh~+K&9?%ikfj_bZ{yqZBBX!"
    "F)Gp2SArt9XB(szidSHG}pG8+6*@it}?pBFZK4XQL%P!TL3U)>O1&rgE>plJ&N`A(*5s$}*2`-d<&05Fe-fg-2H5t72<Z_V<xCR$<ttV`*)&Lj#B"
    "Dfa1B;+z+g4ROUJLp~?)DgReL&3GtLBTb92zI-%-b0oI-q)<NB;SEoJS!hAGLTcHc6kC{Kuz^0Fei926&@ZQ9v&VZ9v&VZ9v&Vyi2nfOMQp?"
)
