"""Where the British National Grid is, to a tenth of a metre.

Every British height model comes on the National Grid (EPSG:27700), and OpenStreetMap and this project's work CRS for
Britain (ETRS89 / UTM zone 30N, `EPSG`) are on ETRS89. Between the two, PROJ without extra files makes one shift for the
whole country (HELMERT below, its own seven numbers), which puts a place up to 5 m from where it is: 1.7 m in the middle
of England, 2 m in Glencoe, 3.6 m on Lewis. The Ordnance Survey's own transformation, OSTN15, is a grid of corrections.

The tables below hold OSTN15's difference from that shift every CELL_M: how far east and north of its true place PROJ
puts a point. Read between, they're within 0.1 m of OSTN15 over 99% of the land (0.27 m at worst), a tenth of a height
model's cell. `scripts/make_british_grid.py` writes them.

- `to_grid`: from another CRS to true National Grid coordinates, for a file that's on them.
- `to_drawn`: from another CRS to where a map made with PROJ's one shift drew the same ground. Mapterhorn's tiles are one
  (`providers.mapterhorn`): on five squares of the Borders its heights then match the Scottish Government's own files to
  0.01 m, where the true coordinates left 0.04 to 1.4 m (29 Dec 2026).
"""

from __future__ import annotations

import base64
import zlib
from functools import lru_cache

import numpy as np
from pyproj import Transformer

from mapcreator.providers.base import Attribution

EPSG = 25830  # ETRS89 / UTM zone 30N: all of Britain in one, at most 0.14% long at the Norfolk coast
# Written out, so that a computer with PROJ's own OSTN15 file gets this shift too, and not a second correction.
HELMERT = ("+proj=tmerc +lat_0=49 +lon_0=-2 +k=0.9996012717 +x_0=400000 +y_0=-100000 +ellps=airy "
           "+towgs84=446.448,-125.157,542.06,0.1502,0.247,0.8421,-20.4894 +units=m +no_defs")
ATTRIBUTION = Attribution(
    dataset="OSTN15 (where the National Grid lies)",
    holder="Derived from work by Ordnance Survey",
    licence="BSD-2-Clause",
    licence_url="https://opensource.org/licenses/bsd-license.php",
)


@lru_cache(maxsize=1)
def _table() -> np.ndarray:
    """(2, ROWS, COLS): how far east and north of the truth, in metres, from the south-west corner."""
    raw = np.frombuffer(zlib.decompress(base64.b85decode(_TABLE)), "<i2").reshape(2, ROWS, COLS)
    return np.cumsum(raw, axis=2, dtype=np.int64) / 100.0


def off(east, north) -> tuple[np.ndarray, np.ndarray]:
    """How far east and north of its true place PROJ's one shift puts a point of the National Grid."""
    col = np.clip(np.asarray(east, float) / CELL_M, 0, COLS - 1.000001)
    row = np.clip(np.asarray(north, float) / CELL_M, 0, ROWS - 1.000001)
    c, r = col.astype(np.int64), row.astype(np.int64)
    fc, fr = col - c, row - r
    t = _table()
    return tuple((a[r, c] * (1 - fc) + a[r, c + 1] * fc) * (1 - fr) + (a[r + 1, c] * (1 - fc) + a[r + 1, c + 1] * fc) * fr
                 for a in t)


class ToGrid:
    """Takes points of another CRS to the National Grid, and back: stands in for a pyproj `Transformer`."""

    def __init__(self, epsg: int = EPSG):
        self._there = Transformer.from_crs(epsg, HELMERT, always_xy=True)

    def transform(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        x, y = self._there.transform(np.asarray(x, float), np.asarray(y, float))
        east, north = off(x, y)  # it changes by a few hundredths of a metre a kilometre: 5 m to the side is no matter
        return x - east, y - north

    def back(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        x, y = np.asarray(x, float), np.asarray(y, float)
        east, north = off(x, y)
        return self._there.transform(x + east, y + north, direction="INVERSE")


class ToDrawn(ToGrid):
    """Takes points of another CRS to where a map in `drawn` (an EPSG number) has them, if it was made from National Grid
    data with PROJ's one shift."""

    def __init__(self, epsg: int = EPSG, drawn: int = 3857):
        super().__init__(epsg)
        self._on = Transformer.from_crs(HELMERT, drawn, always_xy=True)

    def transform(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        return self._on.transform(*super().transform(x, y))

    def back(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        return super().back(*self._on.transform(np.asarray(x, float), np.asarray(y, float), direction="INVERSE"))


# -- the table (`scripts/make_british_grid.py`)
CELL_M, COLS, ROWS = 10000, 67, 124
_TABLE = (
    "c-"
    "ozP4X|ukb=E$o`<(v&yZ65L=DnFAz|4>^gh7N7F%S(2lmvw$G10;lr9vzSBq_BhqcQkL7(g;Ws2Iy=Qd+5$L}Jv!XpH=nMJ0wvsIo|vApvIQ&6}A"
    "w^WM9E{oj4ga;<NzeSW%6-+RY<s=H73?LPZEYpuQZ+UsZUUrqlb{d@W<U30(U-bH=)Z{6Ra2i!B%aG!GTp-;Gn=@;CG=mYNal+us5-"
    "=cl@L+&dybRG9<_audG&kgyEC~(d-"
    "UE6hWv|ZhW{QM$!7ax0WN`KbvyU2ZsUeBL@fxgF$=}Yvz?$_zBx_?J6cfXNzT+j8hN8dGYwH80x+?HJPio42J+T-"
    "iUalnr&{Aq{(KjLG6qs#5~_~_!f$t_0w3&C)eA6MKZ{<OuP*BFHy@>=Ilh;H%m8%aNF-yd?t27f~^4ETQsz_5q*6~$HlR-"
    "6B~Zy4lPb^fGhNFp4g48;K-tqeuYaMbwsr$F(h^dFF1V_-"
    ";ncFivTrolMmF8BC+6UB(Xxo?!{<2iD%p=cS3p`p0M#{d{w1zObkxa4jD#pe=FhnyY*d*21!JN(-"
    "o?mI`Z&sV=}l;|5h;*2LT5Y_oJ!EhNUS{t;e^RsYHQ9O}8ljax(g=eKm7uRpvXII?aeAN+O^=@|!l;~$XX&O)3po5_3gBF(<_sA&G1Rn%P#1e6rO"
    "Gr`dr=KH_Vo-sj4~cK`bwn1g@%`V;uR@V;;nxGhAm48pPZ}AD9x%w!F-o)yLmiTL)g2p(-%k1)oEU7N=;QuIz$xwC4J`6#;r%}Db-"
    "*pjwL69(;`6R?W6uzHS|}w%=5HB_|B}9t`lZ&lQS>wZ@AEIOF<<WC>vzzL_JBgJ*ySsW`~-"
    "Hd5&uFd(aR{Iw1}Wht}<4S;&yVIst^n|P)Hx?v(z6jiap3g8@w8!$6Vz$n*6>2Y%3CtBU()G9%KlV7J|<~W>(};d?ne&P(=+vF+y*>7ZN+*cU`{b"
    "ecayj_&nq`F7w@qu2_-w)dNU!mw(-"
    "X25e_kT9aszL%Pifp5@2CNZ&~3p%9+$LswtnXKBCA)EM&F5R!2f8ry3)2NY|%27S^5NA@6F&ZSi2PXeadUHscyz;H-"
    "M^oL2e!1rBz>6q5qgS^ZA4S`B@k;vzeU+)4Ap+b|}obkOK@OPz;3D-"
    "n+SBydXaf2xuIYn?pr}VX?+;%mJHc&`A+BYu&M;DT!Js@T}y#V7+7s!rz#Op(I?SWPua7qv)kl_(?=Y$cQ&@tViN7A>`U?(*^3f173F;?v}hAYtQ"
    "F=G(<j6sb9{<H^VJ*IpUW9XV&9HOrbA(L|wT!OjAd>K=lW#f=m^jI=*=c8zXA0xCNT6qW*G8*+TGVX&{BWM-"
    "DK_u-q`Mwiw>3~0L@_Wa>h^?m(|1FtA31e8(jbyNcA4R@2`1+S^th>th+yEyU7#{|(0!HY&`xr^&7c!OyZb1`@`SWYQvCljqMwPI}TG4{rU-JLge"
    "Ed@S4ic{Q&ZI{S2^%`0?=`-"
    "+24A@k8BrbIfL736BR%CZxDfJxZgNW<AiRrdAsW*$IvLASn$wu&BH;JKRPC8|X4Py<tD+cz!$a2Kdl)O)EaxMBl~!ZWY6MA9dqm|SWcy)7A*_QDu"
    "I~78$hd?j6Gk{D={+w>+iv^lfV)K$LmUIx40~u#a5-r32=DHO+>2fvKwjlHF-xG_cat$T_^4yNyUBKA!-"
    "+gh`4H>jkJ9&&>a})e=atd)aMc0mKQb&=Af<KI3itAFLT=?6s3>E~ke{271L?yt-"
    "?LZ~L)f89l716Ie!GlA`iEFB??~5FMU7VJya7wI%hy*_VqxewBK@v|R@zxlX@et8^b*k{cbNC0&&9@CbFT@Z*#=C>XCSRz_nx%ls!^y_qK9(1hjt"
    "J6${nVE*LfQ1=-LE#E(6^GdUqfFQYbRz9&w4^ElEbzHTrLx@9h@Oy6*Y(qXk+t3$1$$EnII1yRU(>Hl$6c5*oL<z;O-"
    "wG{&eifEKNzPs=ry(3ppi#TN9&n6<@<=NIzJFQnHgZ@UF5_@iyQIf9(^ppnJWX<&>M`zs~UMVDad4WTWBd%~rL>9acIRPOsSUuQxc8%Ne82vX*ia"
    "P-&GR-"
    "x^734ynzW7xn=NJbM}=(~OBj2P_>AO+I<hTu~hmg)$4I>e|icX64Y1IY54<ax>nL`H<N@1%E=Z?nCDAkI)kxIeX1+NMLL)xLW^?yHVoD>7UIwfCS"
    "OJKTq4e$;}*O3&)BHWm9K<X?&=(H7e7D*Ya9V~DfX{cF#7*05Qi%FrHPdEeTKaL)~+mW*f8AB7uh5?v;GE#;QQ))7n-"
    "KJW4WL}HKA&IX2fqkVnW|Ht5QAFnM)rP#fqjn(pP@Fxl6ZOPV@TDmgAcFi^mcvS5}W<`&rEG5JvJI@14lxS2?!9RCRKeb_51(3)AG^l8=8jyDR8!"
    "NtZx!VvrQ|RZ+l21w6ZeW%m@{sU(jpd`}ew=>G<f4pV`?-zlwIJ`J4|V=1^R(L}a<if?S`uqd=G--"
    "=c?11>PF?gBk)SsEcL@7JxI4$#`UY^SQQ*U_XOW2nlncOt2JY~Ae8rT6{}WQ03f2XUm?t8A@|nm;7juL)bW{WzEaA~icqF6RTd28#U>6Gct<W>VF"
    "Y7iRyb2piW;rwTx)I-9%%6<V6H`#54#{YNL-Okoc4*9)9NtgpU(=T;Z@n5t-"
    "43~Ho!<qR+vsek2OiIuvdX0;qY%D0*i$v=l!RY9=>2s_m&!nhE6v%?_&IvKfWo(zpB0Y?_E}{2*1&aS{7#{N5{f{phEthyn58xOGjHPw!VsFjiM}"
    "Y*5e#$sNvfaIcJYwb9P9*bO(aS%$kn93MzDBl+?v>NLjM}mBy<66&Ms>zvB29l$B%KPDf99}6qdXzXQK(g6TuMLOh~MiC5iQt!gdq;Y5|E*TF5*|"
    "u1)+tX4`*Gmoe^my(GtszD!>w?_bIBgr!f4D5Q_3d_Qs~T3q_>7-N)UI>|M~o(&-t4pd1=<^$4ix{RU@3$<O6z^3~hwm+-e-"
    "+V9kw*=i|aK4UFPDUnar;SmHARU4yVr&WXWX``y(6gpMF@%2K><M3{+D41p)DT^pU>u$^51mPP4YH@&A%JB)ryjno_CJw~5rWV`ItX@f2eY)zet4"
    "t6kInXFcAI7h<e2jH1L#q?pAee5$$Xtr1Q`fnS55JY6}NsuHSjKhw63XHL5Ij>Y8yeZ<>J{C^sU+Gre2vQ(?WV+jQdTPUdK$0Ik>SR9kqlGQxaN5"
    "6&NDSyJ{7*-$o$M6WpVE$J*#AqN!#Wl~!om@w+*Rgvg(qiyX~CjWJd0=-537ok)e2w-My$B5^_s^$V$=IfP6sfniN@{|kN<8&{=u!Bm-miXz)}%*"
    "(uf@@QV`(hDL;L2bF)(0Lq9jP)Y5hmgY)$f9U-"
    ";q!#g1&jP&v~EI*pom4Ezh{FE$xb|pwG(DO%bNMnW_*`VkWga^dv?j3NWedlumztB&&Cv1w6D*9ibq9lA%7%iP~?beu82eC{&Q~m2DjuTW5s8p>u"
    "-Y&LWLR2#)|5dDC9~%0GnqML-"
    "8zs7K>qQQlXMBj|J#|LNZ3Ej!@}5hF3r+GlxXfc50=X`w6#1@7u<(jbp+XP9ggax?}|pgm7DW!wE^0WC6a&Xf~q>zA*(YT82BQ#PSG6BSlh8i~LN"
    "yP^bJzp@9+{3rMT#OVy7n_$Aa!qDWLea_XhDNsaGwZ*fcV$LdTR&oYK1Zeebi6M70GryMIFTY(qil{m)vZ6G^=L={n_plFWe1MZd1BUo-"
    "wrOcBxJ<TW%xrHVA!-B8=EUB*Z-%>3lR5_w4xFr5X(WWvB3&2MzVREp%KFc;>PK*3lZ{e8HGw@E1X#o_s`0N&XpMwq$pc_tLe-ho{Z>p}HLU#+20"
    "3)+LT!BYjcgy5rRe@wx!g0)ZegxTAFh%b0L)yIqSxxy<u?K}0DYV5cMkJbIOcUS`D#=+`KoXedJ#h7)s{P`TOT{yc<cN8F8z^QrvZ$t9Ku^pdGtw"
    "__gEuFJVT#w8$!%Cd5x9HZ-9T|3k~JjpCQv-hueU%0v2jlenrZ<JwcwU~Up+3N@H9DrG~`I`cmK`3*Lf5<p6%x`eFI+Wr<fAbUnh_c(I473rWnUm"
    "PcEQG=a8W?h9Y-@49QE}*nNj9W2nM0rzhz;eAZ7eXG9N)-k9?H6Ugy`-!GxbQ%3nLS{O6xDhzry2fY-"
    "@pL7oey&bezWil%L;RdAQHqTy8aVKLwX1L!u`p*&clZ<6|pdXgZv+-"
    "8jo7|Z|YrNXMHIS>)nLIgyOx)sEiD(F~Pk===!3j{E@>ONjP+3?)vz(1V&*Zn?<=zztZB@HfV-VdW@toUe@ixwm&_kw>ixa%gAqy*@k)CiHXWMOW"
    "qngs|+ylXz-3f4vNp1Zyj#H+rwtNUKJjt99nu`>k+PHE8-7tfUjt$wJ3(&!zy~*8nzi24rPM6R?IcFx!i9_7kZS>MZXbtHr3-"
    "rS&eknR*3F^!+(uf3|UXTuQ_I>Wv!MhEGKSUQMz%XNZ5IGog+oCJw5Ue-ROAm3+W79`7NThgIpP@hE&vvy~^~u}Zhl7`wP#lBLYR}%no!>^=qAle"
    "}xUb5nAbs;Dqx7<#Kxat|YD$mt?<QFr=TqcwxNn$rZXQ!$kh5FxnLopQ^@t=QJ%PlCu8`4f$<H&BOws2u&ipaIF2FOzQa+|z@89jdYA8Gw|2pCOe"
    "im|g3>qARJ5%W21^B;UT1+7+V~pEV%#9|jV;={t=0GCfJrBv>cE1yxR$w?mJ5O@!q8kn&Z?`b#Iz_KM#F%{>6cf1>nHG)Oa<}N~jBZgtq3826aQu"
    "Du-"
    "x<X=hEw!^>6Ie?hoHTVk0*#S33VhAc?=m{U{si4tbB@59B*M*WOUg^vY_|7OTkCncniZR(BH5ga+qm`31~CL_%5^LBUphm%#UTxk+ST56XV&u0)s"
    "!Fm5>DP{qEHLD>pGslVg$5=9E$7J!cARM<x@e7`;R)=Fp>J;W?gNELbLP;@4G_D1Yj)wA?>*`@wtN*hZ(E9@6`6@_jDQ_m1%GrHvN)%_&C3DL6L8"
    "*roouZ(<xdixTDYDUBG#OM};CC?@3l%Zw4+<kyt1c?=XXzneoRsvOO;`<dZ+jELBrrQ%|g$j|R_|H!>AxCb2Z59N($VI3<@5RI2##qJcC#*k3u{S"
    "?S$E_TZQ7b(2~y?S=b#ZMP>Kco2mU{ye%XD86rQ&?CNlan=OfhRU%o?<>Q12@JP(<e-"
    "eIV9)!IZ<LxFJ%;O3_ODT_1MO$Q{%dv&mn;)uxu744@!+=^p6np(PNA+7pH`rzta6<_Z`7x1H}pMQ#>zfH%_d@1#rzU7g?HBv%vTzcJ3Iq@CodZ="
    "R%1Ey_RY5&=!hA*idt5$OSAdwG!uM8!0WOm;o-"
    "$?w&%Io}y39FH8xwC|}PgE(Z(re2?PLH2)l*Ei>&fgDp12d_yGZ*!*~FjHYYoz}XId%s1LC&%EBuD3)e{FU)#80fs4_*WA_;EuK(<`H`R!|A>rai"
    "Ot>DW~DF8PA;~*tZZ3Z_a2BJWE78PD3)k(lA%a!R<lB%n8Qbs;J;$OKVv>jox88_y*1={dCrlbZD&4e=ibgJe$zGKpIc$(n!s96p2!?ndfpo77B="
    "TuKoTUIWdWN)ym@4IG3Alu@QnFg-g5Emhq;e@*gem!GvC#U?|x>p?7Ewy^`&XaDehk9(26HCZz2J=L?m^7xJmn}w)3+eWfVW`UgmNS-"
    "U3=tdqBjWAHr*wg72qjTfe&mts>-REg>l>WJjV8)51J^ciZ{d`xwPvaIbQSU0X-pnccVd<}N@1?_DAD)~pb*3lI-j*&T@F#_*|}*K+afrx?ZS-"
    "M5>kaf$1wM@r%@5@kFw-"
    "Y1Zj8lr#;AP^~P!k4rJ0+nz=)JkW;8YifFF21X~f9gKqUh7^66l?460b<TG#N&x&RsB^Wsp8QW`i#NpHN43!*c5Y8Z=&$Cp7}v*hGjPzdF}$mE8I"
    "1w+?bhk5PZlX;u|`m5WG`$_?rcVNQ2_&Bg<uh_UG0UwB_0bvFy8_W)v^x*Cg}Vt*v#{%Vf5^#_Q^ch%A9>g+p>IBA{4X&q%4<VpyO|HI}=9;$FVe"
    "%KDsAzs~=i!b`P=oi`?;u0;()_`KJo8E19muPwl@nMF=E+wzi-"
    "`+m#+zmHM;H1ey+5Ufla)*!orY=V)s1*vQzBW8+k5ae@78r_#1lO^UPyY4tYD{@KRzXT`-"
    "kn*&ELR)FW`!<39Du6}_k(WKU_>0aV>xgwrmf)Jg!o6;`T}2zk{0jF$MiE0Qmb5OQ=(q%Jhwd02RMo5vr!n@LBlGx*CrL9`6ADTcKMzHI_8Rvv<4"
    "8@mRVxV&$sClvq0zcLI?+b&Ze%o7ueU?gKFp#O&lSaYGlmbsS6I~f0Y*2)6T<JGnjAR93nS==0FgnZN$%bM|3UF4#_%vQfLB{%51IUFoSN)2hg^{"
    "sa-dXChn8z!j(%*nwj0Iw1I6R;-"
    "f#PzQ^aCbgLwa_L&R`^=u(cNo#}+<j>5SgVhj(vuTa?!zM^u}Cil|HbA;?T$!!V1E$P#3WEngc6vcP%WDFm2zh^PVP2b+yP*BN}-"
    "$lOIKD1~9<7tRIxu}35*pQ5~QM{Kie8_!vhkwyWY&3$QDB70sd4MdV7<oD&a?N9ltcF?K;VcBjPu~X=pRwrIawlgzHR3D-"
    "R`W_5c%1NTH$Z;fStxcP5$oc^jN;R0U|5=M5kUU(Jls)+LGmq5QD@M4&M4H<`5>eCu>0jRF{oA*YV=BV9h%M3K=zc#Mh{sC7ei6}t22U+@Z%TGMB"
    "vZcS<R1TT6ck<2^6B`+Lo1h9*VN9=lEKR;*%R~d)srKJ-"
    "3j5*C=4n8YWK*vA{Zrw|9Y~8b$Fh$8m`<$nleydCsy&@p;Z;%7dr}QChbODEh$Bv|J^X60Iuo8cy2|D%#G^p9c*8%zY<mF3C0$$%=T;#fX#!ne26"
    "q5`C*~Yi2Zwp;vp5)3OBa#_<3nkRzZgZkrMjTY@iP3^j|^2Bl1uoGX2dEDek<4P*;xg+-9HsN;{fNjBd-"
    "<UYz6KI*=hzQ~m^gxtCyc(Fx{SD7BqkElS8c9uaFn@;IlHqbVLA`-"
    "#)Dq#4i`(XO20!N%75DdBfwT&V~?wqGc+oZIWQKRX0At>|ayNniZOy6J}aon=U@U2!+;Vn_M7=tY&US2!Km8ManjoD1G<#PKv(uD5MyPp9qy6F!%"
    "iNC(s+Lz;j%pzae{LfV&@FQ*4>i#^AwxKGw?@<KShxGNWK=Cu~_mlUyB7z6mHeZ!6tT#|p;ZYn-%P-"
    "WLs(PvYAUnds>)RNC98V_?7Z5z?p1*}b<C9gAQAAWXP3G%bJE*Dhc5=9dLC@X+43D_|^k)kg?ybPEu0Rn~zH0!7RyYlzPlGct1Z-"
    "UhhDY3YrvKc%+%Q~o+Xz;eDS8yaPFnbL&Hdd&9(r78HK;s)A22-P-"
    "j)75&)WsV<w^|e3`KBG`}vvFVfB$AUEO{@w!Pnd%zd06pJZCRkue;&O$y}i$|%liKQwztD}xSp*jV`(^RS`#EYspIG5xBkpwGn~b{+zKmK@(M+v@"
    "p<wmHh{cNN3O+*9e#xi`4#*4G(|z~;~AweQDu@oltVC6{NX+Pa^=bPUDE-J|Iz+z-0y*8Q2kpNk*}Ex*zsx2~R9&Oyn?qpt^s;p6VB+*ALi+r<m-"
    "Px2^&a}fBvpTu(ZqHOM1Y~7#T3j`l`pK$++QT$!E3&F}pR8Q5amN&WK;4`dS_Ij-_i>+<EKEUnE@p1P*(oeFaRwJlFaW;}5<A=^(U1=U&+ju<We%"
    "5eYLVlf(q)AT8)0SCs+5G`qK)+89xG(Tn_Z7NHf5Ls9QN7mvDu45udkfD2_T0B|k9-"
    "lv&j~$6Px3=DBbFp}y)STIrmL(A?{)XX<0G|4OZXa=$SPl1?Ste8%`6%+Hw$!@MLK<aa|$2c7}0d0k7Pp}xO@1xpC7&=Ev2U!gFK#s2O>a4>s1^h"
    "cqKc?AJ6}^8bm1gLbosrXAXbo8ZiKk`}$0ig~e}Hc1Q+B$nC#?DbckGImviE0s^5%gkCW;3|Fkiyo(Xe|J7iNXfL{IRSRqQ854NCrxrmSBU&;+^k"
    "|Gc9HoWi$DGi&Fovr(hPF^iG&d9r(!Mz`S~TGU>Tb{?Ms=P_)QenVQ4Wt`j=X|ni)U*D_ax(nJU`3)pD@S2)!NsG_~dT_MQr0l9~gQ@i4JghYp0G"
    "XkDf{VJ^Z~*3=71Eju1PYAcAyg(KCm>c!+qFv#JA+BSZ}0Da14th19t0o4>YWwD4n+_;L4ajvcW5*)SBVOhOlkN%~`KQLHgy&7#AmmR&lhC|j{ZD"
    "`q5zrk-i*4x`YV>vjQ!a-)IT-"
    "I{Ua?Hd>t_ByfH_ObD1PE(81>By2GV!5{JlNc4^qBBp89|8Ow?X0SyYtpGXw+&Pl4Kw}zI`{4Hc$P7!Y#e1s###SK;fEI=<1O>~D2^s#HZ!YCaHi"
    "w@|GFiPsK;Rs^Izr2Pw}_5F=#}wh{8u}Ru-XJu#7rX!l*t{Kd9779HN>eMV4tDGpJ4pMIGMTu6f6l8b5Cs$_VC`o$7gVYCYI{8CLMV6Y}uqkj4l-"
    "^VDJqVt;G=uMfT2%VrB9Dl%)RkN2Li4%?rvaCys%k{<Ov<;da=Q;T&9B8iWQCJs<%MyQ?<30NRv6r(<OpXt)T$Qq%tE5_&&LdWf+_NRt=y`KAwTU"
    "H{_cb+HSKRg8@=Wf#7kO7qv$-"
    "V0$`?ro5!3<dtO+;|C7DB4M96XXz^;3hk>|<u9s}y|E&3AHSj{Jio%dJ~k9>M}q0I6D<!4r8K8MfNrQ{<>OP+g<-"
    "hB~A2YYMbYYc6@Lyc^Y&L!f!Yy~b7Z!^?)!V}(3}F{1k7m7h=zbxaAeB34=7NKudGK=;1W$^{+O2{Er0I3zWpGTPpQ8q2PG%vB>;WYka;OJqK17I"
    "VXCen5a3?rmr?u{5QMN-"
    "~w&pp>jRw6+Y5zIlt)vS^`3>@McV^HG7`b%(BuU=z*EH0Z*j?sHg_6Uzn=F5DrF7cJ3qwf0P;a0Droy#4@n>?`KN0x}aqw~M?gSGw*O-"
    "S@&in(sVRHWrqRGe<;A$9`#X4SklPCewSRJE#?m;m1fwtBdBy9&%VMCBXUsTA?_A7v%pIygv>jK@~NQ&|fBaFEVfnL=Jv8i8S7!Cg`pHaYD>n>zq"
    "Zm&cL&})#No0tLtE#9YB9}-S1X<027*(sBwf$5Y2&7y>-"
    "HU^(Gx*l$E@hChkGTlNIW#)>idO&|_N7c|={*>g_|v=^8I;@%=sb=XQ7_2{NZPpk!@6YgCe402xOPQBijtIxB#!wZ<pfi&N{*5(k$#^eHMABIwG#"
    "#d-!<H9%1OGU~*3#p3l<qNum6X5$1>u(W*cI$vFD`x=N&5NVB%^x`Jgiji1s4A0quB3rqrj&Z$*TJ!;M{mUJc2un4PQ^@ETy-q92G`g;LOIWu-"
    "D(FtBZL`7^BKCr+2Yq^k>O7I6HhiLW;7Dm?RV=U0+7D38wp|Y@T5^J%&SP3z)|6%@$Vji1+C<tfB5;09%FhteDDUpDo~nUsEl7mgBsHv=5xO78C-"
    "p4eQ*+_QEJnSEr;yMYII*zWwgj0gU8gH3#7^ts8klt~!GRj$)>_NEwtR$!RS$-"
    "?B7~g%ghhF_XHfbJzxIUBQdwmEWQuuIfVB(6t5rk2uv#@uRLg6n^W&_o$h=ZDtGthGUfp06(qCTX{!9gm9D&C{nWdvK^(Ff48hQRLr>lF^Q8g|js"
    "I1Cy0@)mcW;LggK3NYTfTgS%BrUAL6S_CE9t*elP(+~5QuV5N1!Nf?EAy|YT~Rj_fpNBp8KCC0wVcMyWAvIfDhIWdHddrc>22m&$Wb&36e!}Df)<"
    ")3vap)Ry4n1Me5t^CL5#K0PEmh&LUoIw1c->outH<2DQ{v$o520W5-"
    "*}m4z_V<?;xw8St6QRx9aRQVwwp?GO0psSkIkN9kx#!qrJnZ7C~nXP}ALnWYpYCcx(-`3d>yxnw9~wu-Nw$R0%ErAR(=+b-"
    "2e6_4ArLM93;j!7H^;>$a+0$D;P?!+#~@HL7gCj3ahh7fQ$;THBmJ^NePE|1ws!OoxW}eiL34;aiGoNU^tjwsu6m#)NpxUur$8aSkQqS#`wPG?rR"
    ";%8@3jaU0Ocb*FLfw(DBWa)>^bA||S<AIXX;ezlJPtI=KAYJVGnMx`_(V~rXvt;BTTM9pf~LsTHwF*3!lYip<}Uy-ihvBcOfGxfSz-"
    "z}RxJr8r%a*NGEe6Ue?)|zqAprXYRNQT^N%N=6{nkHhuI-2SlHv#4#gtZq$B7#h(wQPk+?>VS$yWGBiURX|_&-"
    "{xa^$m<&5xl;kjXYwT>dI4ftYDImtoF2o4G`LDlu70RyT25V+(iZd>@Ys+%tvdf+fFUcw)sU=Z^Wo_udyzuVXdMV`bpPwN-zeKWr!u1$;rBpIg09"
    "|h(&V=H3O1RpRLu=0qm9tIyT076mzpYHBN9~_1Z0<O{jRJbPp=p&%=?&ZZ$h<VQbwi;oGZYp4Nu<dkQ%b$-"
    "Cz6K!3@~IXz%V=`P6Y_VGX#w~x=j5@%=957Zl{vn`QCtrd=-8CIn8;RrpUgBhyVPJP(sRmXj$wl}fF73XV<yb?7nS8a-"
    "{Pl+^(ou@OBp^bqdWTlC9b+l(~9wO%=7w2&yKa=bFOw<`{{m@p7Ibm+dtBkhNGv??MP4q<vPr)VFZ0QyPIqt@)Lua*JKCin;h9aR3qS>+%P2H_5U"
    ")EtIqYf;I7W(7_t6qqmn^a;*=>DB;Z_+_u$#TUNM{H{*?IE9#Fc;9(X&SaVVhy8=#y4x3H*s4o&f`M)Y?&dLVoYn>np(%CD<BfQ2)a(C=m8m1Wj%"
    "m>tZS7cSeIV!+ewKkB$1nyXfegwMG;nH>7oBPrxurv-$T~-"
    "4R~0ZSVLeFgFm~3apWSBsZw#8VbJFVR(U+aI#LnV<*C8CXh1(TZT!~NV5;dL7SdIV)Nkv`Z7ee1IW+{n@?}9o*b!|!w=4=1VXn~tZvyD=j#*^Y$2"
    "~xKF}>NsY8t18U~Vf6G|?YbJL?!5U|iQcfHw3+w~+Z>b=+&~f?Nbk$K61s`hr$jeLvaidOF)7#FkW3M&>_iV2+rtUQvZb)_g3k<a8E_zWavxkH~y"
    "}Wc{@P?^$d%PY9~?U`43?U0gvUf6Y-GK)c6hBJm^5z+H!DKD7~fX;r#DQ@aK&Su-"
    "1851y0;&OPmt5=A_g6<y6%n=3!I^_Ot@5S|Q`@au>{Bxdb2T)u`w8*{ae<*)dd`YNkx@$+ntW|hfBRJoc?5r?d9rhZ_lG7;a7c$RujGg37o=ggwi"
    "9@~Vi8f1CbDV32dY>u}?AE`#*-"
    "+2@VRzaZgf>U@N7g<~=v~2AdTC0I<@_o15Sm!~jqBoIDHc;%w)4;k^a@Q04t<WX3xVdH{N61|d&~IgRNS_ax$G8>odIQCne4f==M`RK<Mz2UL-"
    "*0WJuGBGhgjoNphQ6{UwTG4zlo0qcXY%S%oWR$Sx3(L{Db?K4DuY+%OH$pCTJC(!)={g$&eBy&g3@Xi#k0VAyHfRO@N&D=^7|FMg%19gV?;ijqbw"
    "VDZQjJ#)&XldU6I3WwO)RwQX+MAHxN~+?Vy0ZYDGZJW&&fxCPJ$a@U)H0>+dkKYX09@2y%%{=#ZYY?9R~bLZTi4Z`119RhpR}*t<FT3K0h%-"
    "V)q%=OXa$PO!$x$})U4-"
    "dE;^&nBorZ?&^kRpwS(q_t*sV2#b=>5PMC^CN$EgnHn7{S7iC9!ni7IyN!iY8ftPy)DJ;E`c{;ZQRjyYijNkqufOh$m0+zL@X^ETOXP^sro|K-"
    ";80))xZ;-U9B)r*SX1pG!rK<pKWR*?Zptt^KH5bpV_Lk9*NIqi6IFM^uv~UL>rI>T_r1mEX-"
    "^*E3&#MLa#07hn<b(S$e{vq??ZfGS`8%(#|APy(TLfz?vdNN_=|>eDs8vjjyB#&N(!9=_dW3j1J}JHR#&2ijkI$(9ZHp1E5M#6*Y&)vx&MOk(DLn"
    "yq0;dYv*8)?3d4HcVB*18)OKpu@A|VIq-"
    "s<`7&$JOe&WVw07)tWh<?<s&B04RjX`Yk0<HV=07dVhOc@YpzrO$L)k=4nEH!k#n=PrOsQiRpUfC5I<M`w_0lSDWxBX6irk=Ir$45^ZKBXxQJG_C"
    ">{aK`I@8h_n#_&~aYK!~%uto)t8uC^_~)>Mf><_xiM~h;TZ=fyvbHgNh#bkTc^YGAX<eaKV^AswF=k6mNXi0v+q*DSVM%xt`CIh6W*ycG6w$mdhx"
    "ML^h%iNvz{sSt4hvH?gko7?jn>q>vE>!ssxahOR*d4c^aqsBgve0nnq)m&dAo&~ZUc65XckXk5q@X)v!-"
    "sgKIFwQ)N$`ODCDudI46tU+Bn;^j0w$ViEO3w2=mW+W??z2bPC{!)H;u|TiyJ0$teD3>bB;GvH4yj+<gm@5u3NajWw}7Us4-QG+yf9t08(W7^FJ-"
    "2K}3~QOY#Z_(ctC_xtSs0X_?$8(OgOTUJR#$T4WTB-"
    "7u{R^dGhL;1f`M)5JM1KrM6#ctc!(aH8TX_=2oC05t5*O`*$3$95cF1q#}6?(`;Fo>qPLH{IeZBWAJbG2<YA7O8VhFMX%Gm>UHMX;4bOGWS~YSs0"
    "{Fw`waC1M-r2K`v7EqV+wteLLuaipG_KJ=!}M2kLi)rBkYqK;^%TEV;JBHB6{Y>Ql{zntoROS%_R3)w?@v}_%JrN|y^9o?&<X%<gpYd}-"
    "B3SP3My`!CnuRu9s6yKe8?cTNJp7ZZ@-EduzR#xs;U(5jO*f-5r(r_zVRadhSkCB~m_R%iwSk-"
    "fP=y7^;dW*V+I-RcV60mPkEv5by>{JjVLO8_db=a9&H>>mSB_bxe$H?|kN2IP;mE<4KGA-Vp{tB|G2B>nBxRdVvvxoRw!}1aDwYHmh*R-"
    "{*Yi1uWpfwapvV|h9Y&$=@$+Y-"
    "X`fl2{U5EV6TzlB3p_BQ0huEn?_ZMiJw$R;v>b72`<|55V*UI)sx71o0MgGZCjN%W|KTQX=XPDn{qYIs&n%nQJAfrSdJtjtPjw~A?Fl(y@T^@o)t"
    ";)8yQRt^nFh{<WzQIuV46adD>(_>s=;5m3PrhXFC-HMT+jmIU!iX&MTk|ir_ZiyU^QZWq>ug_qE`2NME;}8pMSsOAax|l>hMcCl?X|Us*qnOJLd?"
    "|z%XmqtW)V!y)9UYRa}!MmC_a<EjdcGfmCrpyZCc1*7+N3c!KdBE&O?!nc0F64+2@Q$rX|$#)IXCJ#dl5S$P@Hy>0hUP?4Po4d%kFGPzyWHs0JO{"
    "7~`$3PL}nY*SSQN3*XK3L9eh=ST%wH#%w|Hsq~#Bdoqn|rxo=X*HH_r`(U+ge+fNnX8Np&=#b`Shh}BBZ6*0CiL9nZ4JbaH{s?t}KzFuLjWERbF5"
    "%81@T*}nlRi-Bjt=`7iaM-"
    "|$oB3#yML5v;m}9^Q~K9v1Zh+xn!CM^UCDI6te)+6(t%{|o2K_Un`>MBLDx?AGlpILGe7fKQWEL>&*@*GA$B`b91UbFD~1syv1?ky*Kzf%5>>UTu"
    "YMA{vu_z5XSZK|tbpRbrf;H=?RwL<5wm0a?nzc+zGIN?|I)LypSu{*B3OC4V!ZCa7iIOd7eg{<6xZqV>1#lXk?E_J*}Ga#co%k<8Q8vFx&nU#_F&"
    "7#80WN3ae&%X9XBqjH{~$}ivOK{8)%^@Ms8?!Mhh}3dl}{u-NsH<4QOx8iPBZob(gMww&z{%oROpWI0cG#ryrpl!wB-wv;BCQ*f*-"
    "Uvy|=tRJXZ%l&ys^fbRFZ|8*}+3AJ&q(__gdh7oqS%lp;9c1jv#yNv{nOlRx38kx3?v$6EzJP{k`IyKXqw247+^|GBB^WCHNtinK7aaM~i#ZE&5$"
    "kKBe(fgT=bDh4KRACs|{Ip1oAwJ!MzN2jIi#kwrtkOO*J#umBya`%-"
    "J*mc^&x+XZv$tpamqw1V_5c0MZdls2<!p;0f7f+S8j9gY+hs%p*f@g>!yd2^71#IfSe(qGXqD>ktEu2E{p;Y!*Nr2)kqpiD*)QOz75sEDY7mMznr"
    "CXPUWPz4<KsZ_wPbH6hWvGu?aDYZ3K8X=!j8?_S{aJo4&B);9n$L`2S>h^oZa>aIooaPrNutv*N6#V1!@Ghnd$INDwJFIXK?|=XrqPv{F-"
    "~2>tF}NF8V<kXI`fs*}S@Io~QE44Beea4IFu#<)T~J{)n~r%lOc_dOxc~8J1|4SFNk=XxKdA{PvY1fqM+Jcr0mD(Bi6l2pDu_DYYCtj&A9@b;F_i"
    "k;YclzD@n!#<M<B5)_ZqjU?Eh#9iFFVhAl?!eNXn;^-"
    "FoP;5ASo^>PJacdWXZnh`#no$Ujr;~(o1Xs|ypm@mgx^$nqVF81;KKdE<mh;l#_jrmoXi=m={@i8TL}_s=nUP-YvQa=Vywv3x5@OE{GrOmVqifo1"
    "1kb#)*<r){lH2qzwy(8#6JU6pjuKgG=2FH5d41632oiW_hOS?MLC;iPyH2?hWoyS&A;@d3^!3zeF;0%?p#p}NZB!=8a|{&SojAIgCUd4QV%y=iS9"
    "s)Y=dZ_*i|h1~^q5{&KyjZdQbEs}7)d&3;OJncKeXH+-GeCJy8F%+mODm^_p*JFqj-J+Lyn_mJC&Y|ql@)?f-"
    "IvXviU=23qvQ9i)XEmd^&xK9yAR1x=kwRna)<a7r@cA{kV0VDc@?2W)s)b^eAxLViflQ#WlB01%0SLqi6Wfk`Mn$g#GVE=c2g52n5GV=_!)Y;z|i"
    "a8A~riv6~7-90#a{Xj;~FRr_7&H5u0*1&SY|Cutw+6K-Sh51qC3FT@d{+hxQLbWg&wj<$Q$Xz?F-"
    "es*MQuvAk*QB?JkO$6#6y#y~<8<JFw!|%QsImPfe{U*QO+DQdnam?G`-"
    "GX%Q!XaKdjjQYxv_vQK&NT}=f!3VL=414EemuR^c99w`n+IH^uU@wAjbJDD;cY1&Ihw#dYP9%metmKWN7lBArJo6O&*g}E$l9oZ-"
    "NU)hw90eda}+6gT6~$$9<OLSr$(5~iuyY_;&sI(d{6nIJ9oFv$f;gi4|$CK9|%|EZ~"
)
