"""The United States' own heights, the U.S. Geological Survey's, from Mapterhorn's tiles (`providers.mapterhorn`).

**1 m**, from laser surveys, over 88% of the lower 48 states' land, and a **10 m** model of the ground everywhere. The tiles
fill what the first hasn't got from the second and don't say so, so where it is is kept here (`surveyed`), 2.5 km at a time,
as `scripts/make_usa_cover.py` wrote it from the surveys' outlines. `heights` gives the first where it is, and the second
stands in for Copernicus's 30 m model elsewhere (`coarse`): it's of the ground, not of the treetops.

Missing in big pieces: most of Oregon with north-east California and southern Washington, south-east Montana, central Idaho,
Death Valley and the Mojave, north-east Arizona, central North Carolina, and Colorado's mountains south-west of Denver.

**Where they are.** The heights are in the American datum, NAD83, and Mapterhorn takes them for GPS's, which puts them 1.1
to 1.6 m east and a little south of true. OpenStreetMap's roads there aren't quite where GPS has them either. Measured on
29 Dec 2026 on 9,000 places along the roads of each of ten areas, the road in the tiles lay 0 to 1.6 m from the map's, 0.75 m
in the middle, and moving the tiles by the datum's shift left 0.84 m. So nothing is moved.

Works of the U.S. Government, in the public domain.
"""

from __future__ import annotations

import base64
import zlib
from functools import lru_cache

import numpy as np

from mapcreator.config import Settings
from mapcreator.providers.base import Attribution
from mapcreator.providers.mapterhorn import Mapterhorn

_TERMS = {"holder": "U.S. Geological Survey, 3D Elevation Program", "licence": "Public domain (work of the U.S. Government)",
          "licence_url": "https://www.usgs.gov/information-policies-and-instructions/copyrights-and-credits"}
SURVEY = Attribution(dataset="1 meter Digital Elevation Models", **_TERMS)
MODEL = Attribution(dataset="1/3rd arc-second Digital Elevation Models", **_TERMS)
MODEL_ZOOM, MODEL_M = 13, 10.0
ALBERS = 5070  # the table's plan


def surveyed(x, y) -> np.ndarray:
    """Whether there are 1 m heights at places on the ALBERS plan."""
    col, row = np.floor((np.asarray(x, float) - X0) / CELL_M).astype(int), np.floor((np.asarray(y, float) - Y0) / CELL_M).astype(int)
    on = (row >= 0) & (row < ROWS) & (col >= 0) & (col < COLS)
    return on & _table()[np.where(on, row, 0), np.where(on, col, 0)]


def heights(settings: Settings, epsg: int | str) -> list:
    """As `regions.mapped.Country.fine`."""
    from pyproj import Transformer

    plan = Transformer.from_crs(epsg, ALBERS, always_xy=True)
    return [Mapterhorn(settings.cache_dir, epsg, name="usgs_1m", zoom=16, credit=SURVEY, user_agent=settings.user_agent,
                       cover=lambda x, y: surveyed(*plan.transform(x, y)))]


def coarse(settings: Settings, epsg: int | str) -> tuple[Mapterhorn, Attribution]:
    """As `regions.mapped.Country.coarse`."""
    return Mapterhorn(settings.cache_dir, epsg, name="usgs_10m", zoom=MODEL_ZOOM, credit=MODEL, resolution_m=MODEL_M,
                      user_agent=settings.user_agent), MODEL


@lru_cache(maxsize=1)
def _table() -> np.ndarray:
    packed = np.frombuffer(zlib.decompress(base64.b85decode("".join(_TABLE))), np.uint8).reshape(ROWS, -1)
    return np.unpackbits(packed, axis=1, count=COLS).astype(bool)


# -- the table (`scripts/make_usa_cover.py`)
CELL_M, X0, Y0, COLS, ROWS = 2500, -2360000, 270000, 1849, 1163
_TABLE = (
    "c-rmVPmJG6o*4F`_*Rr-ji|{OSUo)LD{X9GE(WZ{8W=5}BFb1GK2EMVjW%<b91J|cdl-$a6{%=3TEu^3zyadGj@!B9n#m~>WV21JHml1Zn%hp2&1-7gyKTVF"
    ")9le=nwqYz3hNKaB3UG>$l{Ou{aQa@W;9YafBdkDRp0s#z=zM;KVA$kiZi(&&g_CX@da^`=wiH~7sTn3_+nHo!39ZB|H3%q56+!(zP=Dpm%L6dMuEFZr*A#("
    "zUPq(;RLI62KJrK8l7Z@muZD<ZHLUzj)IR@SPRUNpzCvbvpB=mg}D9&al#AXyqCY8b2$BUZ7=7AaKgEq4qBBnoXxqe&P{TmoXH$HWo5C@T+Z*Vued$4?#!D&"
    "!I~=2V5am85rEO^Ue6hv1gvRvFqq3p2=<fJC8z!F)&oLbq!+-MU-MaZF`S3%ak_Il$$Fe&;j~@_5CrfK*TQtjoX+p9riUn))%nSvt}ff|&EZ^6gJnLavrcDV"
    "|IJT<^Tq0%`}QlWIRDS?JN?|~p02K1vHs-!{N4ObvN|W8!x>%xCqyf9y7M~8dAv5K^)BU*I>`la=0tLOL7YEdiPI~cwp)s97RGAQb3P}VRTF-2?v`^c{e6Dv"
    "w0%dARw-e&<4!jXE{5~uh`tHIS_ZV?Oiqs+(^zOV&Tu9t&nIz!SLaM-aAx7fa1yc-XVv^XyC6=>=^4y6YV*OV)hyd>r~kn@?NjzTT@dF*Nzaumj{M36an6;V"
    "WqtK#9nN2x%elX<^pu?GEa|xtr#F++{oq`>9Ljdt8O-GLE`~Ft&TO4di#=8jc}|_~9J2w|<s|EMV%w!qdO@7%f;h=%>v2}y@iy<sCG*Wn`ry=cTCC|Vh!d{b"
    "8Gmr@l+#{^La;h#a6z2X4Owhxug>YoPJ0craBWV1Cg=XjoN_T_F~B8jOV7_{aXPDWh8M(HV_Lf<cWutvgMVi&!1dSWtW_&V7sP2Vz%5Gg(;asfrCYL6XJXkI"
    "t;OlrovCFfjdSq|owfo$vNk8Ym`+Rg<dy>&{s-rB;jOi@vF2RGyzvIpQUxk%D|~myo#JgkH&^RSY&tPqi_>j7GpkOY)+^Z>o!Dx=g*)ynid!!ZX4&L%y3<Mv"
    "v}n9zKMCjA{BUA;YpEbApWgGeID?imwdr&dvJPk1a@wc`%0}&*^*V{wx8ZOd)4`lJ(?&!Dt(R<edrdw#r#Qg}=aSCMvJ<V;X(RGmo6}b~$p@$I=iXL0Q@hS="
    "t<LEQ5Y97)#jbO2ddB@c4cG5<rw1@05+zZ#k}w`BoQIQBfbTZRoWVL)x&A|i^JsDn>aETh66Ghd<xKr`tkUUl##7(=%DKO0XKKyq2CEp&CNnt`;Y`3fcID}C"
    "VtdY2oQdvsI48cKG~aq6=3BLM;s!l6Ct7oQrq-N6wr1zFMDTwOw#0cb?XtK!-)<GVF?wCjX_dQ+w#J#*a*~Iuc1}tKH!E6vsk@3W9(Fn>l^$N@1S@wUJ5CaZ"
    ">vj@L&Q&+drruu73D)h5FNkwW#X`4hhHKh%ayBO}oj=`aCqZyUz43j{Df!J^*{DOGv#0!UvTbwrFqIX{J#%NecBkqE4One6cp|nt%L@LPoT<_Yne*}boqnd#"
    "%<d|P3MX2>Q{J85H*|U=h8aI(uJ_|CKY7R{x=x}B`xDlE7aBMhYguDmXRN6H6V@F&v?KfqoKWA{Dsb~3PiW}skmE?#xm0)?$Zw39la?;IGXn13&|9}MCp2=h"
    "eFv#?cuaG7XDGjSp^+1EXJX`BXw<<umLtwyW-CyDd|pLn<ot4>C_&CjPQNo#cP6nd7T2Dhf$a49oy}M4<Ac(PwVew!S8Dg)UktSp4e}jm-sk^0-XZ7vW<lf?"
    "fB)Pd->%>Ju6d6lI)6#_2Je1pr&9~XhMah;(_6a!WUG%(YyYpuDd$cX70#!_skFGW9$NR8La(G66ed0@lK=Vooo=lhb^D#qs>;tNSy0TtBnQKd=cS!q&FK$1"
    "Nty7N5U79iOFMlN=Sk`0w+;3Cu$Oj16X*NV$;+#%)XLmM+ldw{Zp*i8!1<H1xFOr-tapeEM15aU=M!<)=SR}EgM&_g;W(lGdJQ{M03(sxe{n7~*oK_J!rk#k"
    "&c8g!Z!*9%hQfJ+{H+w<uiWX>@{*(D4B1v@2om?LK@l3vb>fmym>`@3VFF3n+4THo{d4!dL04tCY&SJDb9$8%lGi3feG5B-T3J8Pn?Mq$biUm)n?n^Y+f5yg"
    "b)J~b6<fNSy8h*4(3#O6I#YF!IjN>|i7>%Akex)!8IV5<$d6ld;<TMhgbD7x^pwM4CmjL|2@Xgc(gUL9v7uh4cet!mK3{K`DLGGC9f7@0pDbH_O5dLjGf75g"
    "LaUwGwm45UoGFdjSj_j<Y;x{A=O~PF5-leJ{t<Pums2ixf2i51xlEWa!Wl59*<|a*ci@I*&O~eix^>P^jGghAIgakqTPK*NXV~G~?~mpdcZS6Dld1mlTphKR"
    "RgJgwBt~<mdM)8;?!4E&da4-B*k&giU}`xt@}yC%oG-O?!kkX0TzXd)w`eJ+6{OE12Jl2tnZ)(iGh1qMpA9A^UC!g3a*~)ideYOE+X~z3jNG$4O~K<~=gC67"
    "CXO8^yNr(W-8MV@C@;2Ow!>C8EGkRi`d+$AIG-oEGY*wbo}m8HVS<sftFHBuJWN(O%SLs$6HYhvXtT82>5y%5;;w&iGmq|Z(eC3boSwDC?2Epihnde($s>v("
    "ja_nLsC1qeEPrvQoj3u9Z0I(3k|(WeCk<!3y-qPiO`TG2fm1r+4mvA`w_iAerF+2!$945Pj>^YY_R9Om#lM6*=sYHkuHmGSX;$jg8C|M!Yj{xp(G{J%N&QQf"
    "nUm@bJHKn-gv2>M7bTJRzW5h^E1c?)iQ_J39v-H(HcAZ0;$h#=@Ja@|oa$u|koY7I8u+WaUrZF+3TGT>MGByFlHX-TZl!y%0_VW6Lms$BT253%w2;k}&r=tk"
    "=`Gw^$M6aW^qg7Y{3Lh2p_5N^7pSeo=||AWng4Y1Yjh_iayDXEZG%o6G@PMs*vFiEblEHH96Vf)vk{E?2{|-z{&ze8iiZM<rJbnZ%xn8Y!}J8;3W&pXIfDUb"
    "?9#2qwZq$h{7YWN#9#DRv}<!F4ndBIb5B&IXIth3BsFyMXvp7Rl{0Kt5DjMtjGUytzNIU0TD%*q;mp8ot+C*;96BwWaI2i}Q=m1MDv`2B)aU&9N}OpU!=-wi"
    "4q40Tt|>iTMZyHF0Nv2p+Y(x4O93xzrzdPZe={dup%W_ZqwVyJoLO%<gw|25w4BJ;nRH!x!DhCev%6(>-bkkHaS}y2q|pLJ;8JnDxVNJ}T}QPduUswPPc5g*"
    "XOx$L-I|;lFCGS3@erohih!tAf@ob%t%TBaz7|f*(h`9+bth;5vL}6GYSnt)_mb18{mTlRnmw~RPX1<A&Q*0MOm;RCi@%?1b81aaz;_JC4*TQ8C7gPI%&Ie5"
    "XSK2uPR+GQZ%n5utj!rrckY{x?}PO^UlWU;56;D%>A$nbT%>y_)O5zdc00AFdTqB;cdlmE<2*KWF0!S71?RyQI6cjKLl*Px5>EKR*>Hv*oLk@wKR9_^cR`#P"
    "vHw}ZIe1T@eP_DDFd-eNPBL#toOgD@=?&jg^+(^5bAfK^!QP>?s$gS(d((3;Oejx}!}_uC3Z3D_a1OUVWv9EfPEX%Sw%O@_a4I^{x7P`coM0f<@2X>$sz1GS"
    "g!6gSo%{!@bb3|B35=3cBb%?t>GFA|W1Pd)Z35Tg%$a09Cti!wp}SV4roARbANuw<S>c$Cb#}acXJ*cH6U=amvr7>gIp^;;5i|EP!$G7$=gRtrpcrBw?X=Tb"
    "glA_q9;jn<Z|RmeJ#y4=x|?twZrJIyUl5bm4S;Ce#x}1u?3CskBIDwgI?+}*gW6z;VJXDop@-u-PB!cG<=IS#7eW{sI{h)ur<-(owFzB_GXt~q99exvetYa~"
    "zAEKi<BME^hTl$k1~J{~pV)EY&Agp_VFEI&BXZ}seZ(SfgU&|AaoJwGW_7!ljN5n$Y|z;X2uzvu1b}#?(^b?_8|v3HX3}g9ZjXwGHtB>TnFkH$m;yI;Hs_ok"
    "f1~`ZdTh%XEjElY+y_92gGL1kG1!=M^gvhDArh&JPOaXcjXC|v&dlj3QdX6o!Q^cFj%cOlb7gu4n{wLe2C(Oh*XC?2_!}(Hp6lh?xt#xnt@Iplo;}wqhvssA"
    "bwkcfm2)<jo}=qe+>B#_RXc$-Cp32^+vxNzhI24ZP&hMZa|33!%Aqmw(E6P?Y^2X9Cw4bCFgQ9&&~p~q+gsW>Dj>r92c*@n)Ss{YZFJIwWBZ0qpz2v78|%Ow"
    "<=i(fr&LZwy@FSkp66!PbUU44_aP)*PG>vQ)3gr>06$Qm$QE@d=sJD>LO4JDv>oZcB^wKH$2t#;mLw;ib~xY7@AQ%>&Vm`cnogi_o{-k|*7lt+n&LdGJCE1v"
    "3?ds17Ck5Ka)SAtqG%ggv7owhVAC25k;;ikD?eE;Z(Z@|##W#Qk~8uLoq5((^{lj<)*GPSwDhdyTP>%u1F6-mWWB)x?Km^q;+o*}TGz84@Buqc;3i<a)0x@n"
    "5Nl34>^AItyQh_&$a*nkC*NW{XFy)P(&}fh?eqsWayN5obc3m#(cI3!t`pdD66?j#W}PTdI%7C*An%ZMIA6`&<L8wj7O_#@j&>e(UeMnBi#0gO%+7!iTk()?"
    "zrLo^Zh>39SySWNY2!4(yiV7)(_N?2BlWW-COb!#+Gu7cwC0Q^IkTCa;Yyt8%+9K$oVsI&_4LG+iy`i0f0_^y;c4B#8B~qB*qx<m#fet!gyk)|)t9{-<$N^B"
    "`Q9UQ2DqW@#G)^1REdPLNzQX`&cM$hvJ>&+Wbvqbo#-U9I^CL69Gg3KJ5U-ZJQ?j&#Zh*PA%Y$k-C;hR9XrA44djJaM(Js<rOj{Z5HlyHPWp8tL-Ck(dE0cR"
    "R*NC>meqZbI<d2hPSG_iocU|&p-D~}71?xRtHqFT2KkM8|I8U%uZTrOdt>7aIHS{-uSbEG7=2`Vvc$6LBvy-|+<A$oZ6v~lC7fhNXOTZKDf`3R@!R#jA=W=u"
    "iy?l&V0WET5$6F>Gq@cy*q3o8R*RuB?BdQ8khOdgtHlug_?0u+&{RL2-W2OI#RK7VR^`kr7ehr&f0g2+9douLt=Q+zU@cB70TEO>LkxD)`MT~5vU!~Qi&db)"
    "DXqthZ*nJ`!TEe;PB@SAxxY4NI$`a7PjCHlPQQF{itX0oJGnEN$LTKZl$!bR-MqGmXK}uZg7rDaoKrBsc$bcP>5<hqp>&4%--1!;IoMbk=d>}~SnUL0mV7&S"
    "c*%UuaI;RbkTWFc8{%RwOJ}q;XFR=8wio@c;$p>WARwIHdh%^NnF&es>*8X?S_~jA>+Fn^&DUuj3WE!$JBM>zqjpjY)Zx>0HtYO+<4(a;ITIT*RMpOLh1-Nc"
    "q1;b0Zf2#z33tKib)T!|%$c6fW}TkA1L6C6zI8-L;yhiH8+AIheXia&A9-wJ2HYCb(>d>HbL^6{ud(OaS((%^gb=L6iDq@i<D%xRbB;VBYP55|r$qGdd`_@o"
    "C(&>QvpBs?I^AApHk%W#$C-em`J8CO&TGBZ=lYyuN0P2~_h7_D*w^PA+5JJU>~7NOcTa<g-C{n#ikxJ$6M^obfox8vw^?V}RXu`LI-{}9&gnt4Wjb4&AdhB*"
    "n{dACa^n0(@a{O{M?Fr|$hR+Mac(5v{_&lT*H21MV&6IT{Y=L?G3xrh>isPLYR{T81I{RC5{-@fIuDOgIQMNapJ(8b7mmyCw&UB<IYT$~iws<L!_B>(15REJ"
    "xyN%j?~QtVz`8T0&g-=2bB1BTXBl_`Hsoa6ow+>?3dkpd&e6)wo!J=Ym@qz+oNrVYoY8rR+zgDEaE+!pk>4)&Sz9J$(U3of^B3Ti`R|PxE+a$Efd5aJmIv_V"
    "Z>*iM?IYxkI%09O)2lhFx)hgAhse&<wdWl1f~Mo0NOH!3?DY9&W^`PX|NZ%El6=jM^W5E()4_bWjBY@TMQ)U4aYY{q=bOAD#Uh<w+e**p#6x4^kI_!Q=9DH!"
    "M0aU<oAGtM4@+la&6$mH#^art<UFaa_$uS+>CtQd9r2eh7jhm;PG}hVIhk;Vm9t*7L0VsVVs(dY=L-|3FNH(i1ZU=|oIYQ2Uvt`dKlA7M!eHKgwby>cCj^^2"
    "zryMg)a5+?pV+kvXB=8{5)&tooB<6PO`NRkx)OFd(_(-!s+#`sXNx$ixeN&n&z_EO0(dTEjDu!+ig&^-yL9b2&&D|&)2N6$AHw<z&?tw*McpEJa8k!cVE=Qz"
    "OQ3GdQ9ay*@4I4NyF6rxrkWH{IMZrkD&`Moy7SMU5|feML~{C5oQb1)`Jvo$p@&*q8}>bnSQE=PcBbs6MzqfEvmz!@eWP$j!uhszLMzTp-&svO<bx#UPM2RI"
    "QC=OEJrzMMJ*PY0eP1*Yv_5B&(;3&=b|ZGvZ@Zni9C)zkB>&oEr1xFr%tkx;W9oLIvKX@IWFe*Qiyl{tw0PiV=nQDEIOI&raiq5d-?FtT0J4mt>6D%<Zz!8N"
    "o%{mVUUfS;C@TBo-}3eD;fRy8Tc3TxxBby<i<R9R2%0<TY_H&Kz*)VXv;mi}P<OhM&c+|-3`ROdwhz_)@p5rXo#{f(GJ~TLy|@aeJf?)16IGq|h`+2Bo!`;!"
    "L+~f`R#Ru#?c~8jQcaGt=?vKu3}<&@?res8$vvqEWHa^S+Q1-p;?Poh>N~x0PS!W%<E9e<AJ(0X2@1BHs2sr2bUNdluG(3j6Wis?raOtLvtHGjIU#CfhqS)5"
    "A@Q4A;b!b7fHkK#(n-vmc_T-<<LpV}dXZoD3wtv-v5^ywbJFSpCbi#gEor6BL>dh~BWStwgpC(W(@FCqjOE`>TF$t1I^sP>meW(OU6!<iYNIY(SS#3LrIYq)"
    "=HK&B8kV!@)T>w&PSfFsUgv$EMMFU<N~c$BxFrfBYx!1hz$|U&+v(0gdfq;J=A>}GVOyf*&d^$V1|yxO!)B!Qetx6ojKyhYRUcq@Ka9M<mJ@EqN!reD*PJXP"
    "NBjrrm|^Y&VP?-6>Xx_OUMtTVuU$ERClz6@r2Bx>8DQ~1Qus1=KDOt)ZQ^8qIvLks@uW7L2z(sL$q)D{%Zv0=hhz@2>eQN!T{+W9PC3VWH7Bd$@_%{6dfnKb"
    "zxJH0e0!_aJyhIkJgx#AaI!7XSXuNv0gpq=&d|(R<@0!~GwO8ae|sYonI)tnT^5~RH*w|xc-Sa4$2(s(o%B_>QM?oZNvt|`0zXt#EAoKpIOp@y>B>%8)cRRf"
    "owL21U6O_S8+Qhz-T{%0a(d)#@mFu9>$5Joq=*II6iyWE*>dVsEYqFk({##uS8|fu^vah(-T6nvj`JPMdphY!Gt?c@aN=>!Oy&Gfi%L~Ei}%Bd^Od%fzEXwL"
    "pX9{gk*a7S4d=DOX=B;L%VKw3tw5m|ZE%cx6co<5-%0#3AhzSAMW0@YmIbYbTx4Dj9dqY<x^(7E+U<N{(;1%=(-mE8E-)PLe2w$yoGxU^v&U(-^K`F#JuEn1"
    "=UFcq;dDj>M8%|AM4cW#e?;Zv&*PLt(5}<)qyc(2pB9N@QV>D$>wgLE)Bl6}ozg7i11t3>J=odg=V=Udqnfhi=_cvpS_l<#XV&9Pid<%AXZXm>iIV!wXgfnW"
    "r#oWb|2}8=vE&SlP6DYHiX`!4quvB^wXkq!xN>Je3}gA??!)3SvDtz(C!W`7cCrg<_Gu+XrL71p^7eEB<abbVy7M@n=3gBcr>C(qs5$dI#By?d&$n5fZxx50"
    "4|Q+K&eW(FDxB%Yoo8mwWQ3FMbWy)R5O3PKcUB(kH<vS%r|#CBFUh8y5Yw(1(|qf+UfBMAcxgMt(g~GaP&Ma~^xqRd9uBa{O1jqjY3k(T7m;e(5@<fdXZD;f"
    "d2V#VRLhBUB7~MxIYBX+(dm$<*klg{JI>2G&S&HmvG$3>=OgMBr&YW6IuY>O<<_9{DYCf5Kmw19;)J+0#y9Ld$RredpPfX*Y4v0s>Wn5iqrph%AZ|M0#+{je"
    "j7^qC8awmbK8UJH1U~}cA=@I$?+Bd>=ZRG(rqcrSowz+V9S_f=mcm=iS0$;AA4%)ij_vL-;1i?rHXi4!b!|Tms0j`@6T8kAX3nH*>PWA%DxdLn5AdnAu%jt7"
    "i}Rek9+jSfz7yA-S0H%7oJ|D2GNUtPCjh%M=G$g{`;jkJ);AI9yiO1zaCy%9vk{xezL=TWa$cR^85%mJ^kK(eYxkNE^8O9&fKE!zdCM8j=JW$Yr<6W?BCS>*"
    "wP;S#l}FWF>i4aHuyPWcPB_BpNf&sc-`OW}!1YiXM9*3cys#=d?1g=77VtId{CS|$kdGVrFfC3^(ag3i?g^{qRk>44$eh#3%KSXuy34K`w5rxFXCPI2VXV{A"
    "t~+1ElCwB7q~)~NT%pg<p(E9y!ihaSXJSyRuwQZLWt?H>=hmHcYEq)*j2h)i{&J^gucvT&r8DVrhSr_*l5x|iJj)|$yl}Y_nZ2I*mj=?l_1U9p!cZ;stvh3$"
    "5#wetuG~Z=YNQYX-k`Jj{MargL3Inie57*P{7@$w*<*s{tElI62V2^$G9F4V32li!TdUKRoX${$>$i$Bk5r3U;-+(+^Ru&Vr!wERo_PcYy5zm~qoPi)(;3d="
    "^!YMqBWG>gVW1#_?Mpa*Qf3M2<Q-HUud}VdkBvw}g){1|S8Dx3J~nj%x8{U=%0&dMZ6u&_!dRrItK)3vt;jQTvPG|DoRH^*%U)D-`tvw%f-a}u?UeFX;+Q#6"
    "eOUki-}Km2A>8>w+i~8Y>)cdM(Bp*q&QRSARL($heeQgsXp~!Qu(&B*p9zKYSkvjtPbxGBZcC?IIscG7wrle`{nF{xomg38xARuYM!$@mWqMw6`ApD1p4Ax#"
    "KcWZOz;>~N`kbyk=S|`K!<n7e@~@;_{H<a~^@X^7_nDzH?Qp)F*ZC`NV!ArURTQtU=5&_t=R=n@Ui^8T;L7XV`6Cf4kfFW4ar<5}qegb=ES@TO;QoM~R{~=&"
    "XPf};T)F`XiZrjUaAHGeV`(<H&zxDc!Q(v6NA$vHy74n^*DDy@GijBzoPg!qv~tc8$AgD7xG{Fhv34@e8Fx7|n_zHTbS5}2b$%SF*5=+biicvA6F)4S)w&3q"
    "&L|O1_pO1mR@J7Xoct|B5JV2jYw%w!TkHO8PAK=kX*vA~&Pe|2%#R{Koz8LGD2Ad3R-G}s>qN6PWX&mZXX-u6V-$MiUYVZ7&s*9!p}1Paa$%yGNtDhfMo!Rh"
    "=2yE#ov8lv$ZokC-D2OFX$B!9oPp9QuJHEkDv12l%kG4z{`1Ig{|Wv#e8!eP!HG?rxORoZ?CRJ4!b`n>_g&I*T8$SlzcdOaIME2_RsPp+@D+%`<JVXG;?hx>"
    "Z|(M<Bt|_lD(8uTGYsny)eHQHu2;TWo$580lg8oD<cHhNOxuaBfg82z;}qW}*yS}c|NCMpIlAv!clwi@@AREnt9y((L)lry6VCF^S_U}Occ$&?hHm<ML+J$8"
    "o$e&(z_>%82#+P_ArZ5QaHARb+H%8XZYNX(eGMm~rBBmIEDt~!Ia8H08R3*>hv&BdpB5F4TP<r{GT$nX(2ewm1yiMyrE1}fiho(MycH&k&KLD;;gX^PCE=1z"
    "+;HZ9I*atjKT*#h3U~g8XqNsVQztKpD(CSz`AdW0>_I2EHOs)gX*?uur*a;m5CQ#mS)Vf%&UprUO-?2$8&-jokB6Mf{w39;O=lg@Hg}@NKBvf_|5nR6(+kSZ"
    "+A_<zk~1bh)SY6yw9~v3LUNuAghQ^f|5p{$y_<0Y(Z~!?b0(IYWX}0RmRjl-o#9%Y@d&5W8Ee6{G6%vwL#Ml1CIJ?m4%scIr*^KHX*A9&J6i`g{O(MVke$!a"
    "G-G`yS~GK;6B2pf)vfqsW8P1ia?y4<e_%43T6V5CBIxTf+Ii;#{Uvm@_1$>OoXJS%l!4q+%Z3+|!`nucC^_$pa~_b6l~Pke0N=J#+9ToLjEM@;7jzLLvh2L;"
    "2J@t+V{+hM?Im$vQ>|SmzOIwCq7hDS?6TwpxQU-xo<gs8_F!btttmO9QO<adr2<;cGqCkeqID}q(^AVbJ&|G8L0J2;1=929Mr&M2@zSFEM$R97?YP+tu<3NP"
    "9>y4FW_Gtfa*lY6d25Cqd##O6&^Tve=KKjiss(^_hOSSnGmtjQ$#a2kQvST+-xWT!-;=H7%tkqpp%aJ`*j<+6y#<^<9OaBgITLnrk@Y@at@kq-;dDnipVHOq"
    "d3YOJUr?A|anEYAtaQdBoX_(AwzD~-!ntqR8A(phAZO9^O!Fu6ehy~@9{a;3p}EuN|6}NkX%K03u}5XNvo2?SNYbM7mN%T{Mzh9+(=gv6epsrj*~KxUb>Ph5"
    "gajBn9dRP-(Jb%hu+waB6aM2687_cCd>a-xqcfPn8Jaq!>67nfaB4ISo{Vy4<DDlnIR|cFGtQ)PBKs8!)^Gx&ZWHcw#IG4UX(flCbtf9mw?j@x_2}I8?$3Ia"
    "G^@<*&tS+_>5S*ex3f4CL#I6UW`EQh4|h2|9OLvSIf?zqFB)t-#evD}q0$*oagrsR#LS6gCosxbGfs&c4niZNS#RYlKgu~*YVz{d>%Re`S&XGKGRwDU-id$N"
    ";8VoTfYa-921Xfcw&di58JuM=(Mp^eomDRfoPLkfu~{HaEp7+y=B3Hvvb8#ajx#a}<JqQm?WKW>JFgBD{<At?Z^%iv%9zE8w4BnO4zoKCq5&s1+7gyI{r2H~"
    "%Q_P_;4>*bRqw*;obf|{*qM!RW?FIFrkoh0x%0VoCltQ}&79tB>G>>g>J7Bsol(wItMwrrcLip5zO?TQ$2n(XvL*ko$v}K-?ksv+$XcAo!>{nrCfsUgqUUrr"
    "<Rm&yG}h@FI)g29x}qUu;KT;bc#ifsGIiq0>CEGd*5drOfiv@~eiKb6Sc@~%cV-W_)yX$W)^q01<o<e`siD&?oIt}Vf}qr(zi*!R6Bxz`lGEKHXJ+b*#XLRD"
    "d<#AbSCXEA+55@Q>CktAEpY}`oXJi*t7tEocichCiH*iT`H94uPPSEKN=)~RT!WMECaF2eon89yTyI|5vQE(L)EHigR^!Z|S%)9r)i%`}v}GG)tiky{3(PvI"
    "E2qx;maN73k_=5bQ95-O>Cj8N?^ob_YU;$LQ|I#Zh*vjViPI?X<BQLAx6(t`=v<?fIDaz6se9WoUCyxr=fTMI)a}%YeY$PN^3Kx%XZsNQu--E}RN_Lqoy01f"
    "$f&<BW$#_6`vnLhX9ej=qjF>r_6es!$0<ba^3F4lm^w|Tw;xbv8ZYZS^+^AMUT?CK?Nx!2Wu0Hn<2<jon_rkzMDv94=1$`sSc(8@NoVFCn>vq8zk_Y#j3+s>"
    "Np18qx=;8(div9yMT>h<ujIteh|h?zbL1yl(#h8-rUujdMt|Z!ztB*0zD;y`Ww+eiPP4uo%T9g>&zV8D<}%KBqBDU*=^5-qdWxO<4W=<}<b!QH!8)DDcD`My"
    "Go8nIzItag&52f;o{Au2lC#)2GFrP6Omzkq!kG;_gI#c<3*yW^IM;RZ#zbf8lC5y!$<FXXq-U}v>1oReF39@{c05i<w#PXsUnPD~oXzVzTGV+;(#<%N$qSL9"
    "DNgT#H~}3~=V9*Jo#_PU?`t`O(=B(>0gsE|%<?=L`QeZgk{xi0+Be&A=OYcLjq$Q{NoSr}?`S#CraRqboyDkPG<SL~=_J5KLeW1R>`!*U=?xXPJCL4{Pq;JN"
    "Z6}>z$ed{q&s(odcj75dLM}09(&r2;IOFLXO-@+LoDp<QIFlLT_!L$F=E6sUqI=94_c)#DIc<68c_y5xeP>mIt;Pv@oTKjWl%$DNQZMd&mhoAPww=$@T8*^0"
    "(=D8t!8AsV&-cN~oNOKd0<h0HB8-n}PO!KW+#Ym}3Wrwb<lBEg>2{7QZj*I6`OX$}i3Xa-xxbq9q|S3fzO?JiYDE}W{OoY<JR_FV^QAcB0<OmCR5{q9(?zwW"
    "PBiBRXqKF#=6Z{h*ouN^1x~NZ!8V=un@+f}GZ=IRqh9-3$hc!p3>z0KqlPPsJ41`kxZx}#sXeqFXFS=Nfi5Rm-YNB`O?9RKikypEPU!8FGp;#h+rrLh*cs|O"
    "i((bIYjdLVPd}O0`GTzEgKRqe^*ZrnXI2(H+0Hv%*||qn__5>U&4LU@e*7@lpW!ysa79i8pINx0H9I}wB-`gC=H(Ept>!pGki47z^rET#31|azlGDiz_VZ|J"
    "cRbp_8j$HuV#OJ5#`$Vt=j^?D!WmC^p7GS#37c`U=wpHtPj=$XIOz>VOQz?RI1>v_e^bs01^a`k-C*ekmKK&yU^_hnlMBENID?Dj3@tmuU3114#2M*2aoE}5"
    "*_hLbEISo7VitBb%Vu|G+&QJ9PIR3eXF_M2*-xB1-JN%GtaYcmPG_(IXVU51*kp?-&Ih{9&yI=BXoEXSY{Z##IB#uktZ0f;dv;%klO*BBoKt3(MN^#{{A|LB"
    "J4)5_%{sB&_*Rj2%bqS$I7hEQ+$JZvIL^qi?mW<TzS|fRkFKpdow$*v-Cftn-DW58b)E6%oM?0~J>7{mI6FKWJ=HbttUvw6H+Y?S$=RgSY4vlQk9Sg&*Z2l^"
    "1<q7)j0n_<JiDFG8_uBHseibI1!wcSKGxa*Ti1#DoY5wo&HFfs+)2*80q1#D)^Dr{nzUn>?1|QU6Kl3VoB4KM3OnPCIve#sdQWRKLf6@Iya-&>ncULKPP)#%"
    "<3*B<Ipg-dfm>R!gB>Sa%$e7BT0M?doExh^<7QvvdCZ){HxOw%o6l^2fi9w`>C6M92RhT&&c{2e&oNodiG*|LNuTLD(>1iSF;F=Fw$8Y847SecH1h3Dop~e4"
    "Ryi}3^Rdoy@?-sc+xolE!p>SFoS>D$I`j1O<34YV>4|l>wMfT0&lhl}tvLl)cfN3@IWCy3;r(noiT1qcMAsQE?@T(K!%Y^X=R|ARI6rC6;fk~;0`<&Kkos`5"
    "l{ypc32c#;v(?6Ab;`jK&QIjO`ZMhbrb*AT4qtMHYbl3nq+e+7mxO!fF;<sM)-a5ewg+dmD;9OeZDsdEvTi4^<Roi%hBG;j7jt?_=U_pEC!}Y%9_MiR@dr9i"
    "C4AE{Zqnn_D2Ozi=_+2>KIga>w8?5GaJV*SV8NNL<2aV29TH%J9qQ5!ClVuW=LBql(;e+B#&%z#wK+3a5zY0!NoVTFkNwVd;e48`&M9whspZ7#0ypF>Q|{Cp"
    "s#)4OoD{LrnHA3{>3Yl0R^W{EUeNP1Wz(#12F3fk+Vo5&6+}fB8CktEGgw5`?evSwduw$fO(z@FQ#rG=$O~(9LWQ%pAYzfLs(&b@rPE)RowoP7NFBow;<Rw4"
    "N@wr8mHCRu&nYfSf8u$ug^A5R1y;nHIunI6)!Yn$ophfn`fp2Tbl>_;wxW<Ub;kWpx4#=KR6Fx~Nq~HDb&N6UgEsG^$9J?wS-8_>Gl(bbvp(cBT~irNaysq7"
    "2bVoOANytSJKlL}+nK+Ik~7im?V%$ISTQab0~ZIS(^*e?<^`*qo{uyu7Fri!#eC}6J(3ze>vBq~7iFj4|DFCpGm>XckIe5hYwksg-^!lo?y^Jo{!iOZF|Bp2"
    "&Z06$Pjq*|qW`RNI<;G}>cpd*_1_XuM09sG1J1!0sNHQ6fm(ZDb<QH+hPnlA+OAl5L%mi%ZG{u|zbxVY63$PpI7y&=`bN^>3}mN9zx10$oN^<izram`Kj?NQ"
    "+RoI|UU55@bKv{;A}dbc*y)UWtAj45qt#4mIz!QK2(_J04e!{t6AU^ZcR1;_!&qyWW)05%)W8rtX*zM)Sq;KO%bECSap%BY?zNqW-vo0OJ-O!t&dk|_Gl;vL"
    "1LfLj{G{1UomS2~CUPPcBK12xFt1Y-mLVGLBylS}WhVxHM6Un_OS4U+XP<MZJ3VbV6Yy~n-i9O!*W+}WTLhULM}{7^ov?gA^Kx_+r(t8SbcUVI!3sQTI>p4r"
    "-1%upj`_Ac)|_Ni(2Ug&Cu&Vhgkziz>%NRxcXqe}r`vn$;eaz~Iz{sn0aw=<&+Q}{PB`F9o9%2+Iz{D}|JPHp0;f0Z)QL5Ov)qSAcJ2>4!&#ltu+ukmJ}I4^"
    "2m)$t+XbDzMJLQYEpkBYA<?*$8?4G#Jf7RBl+>3zdc)U{LIppqoRC$^vJ-<Pop6%#3;-!f-Sh^y${$<=5&d2HX!G{EbH+PN%$$B|#rfWBL-+&`*$IRbfiP`2"
    "+gtYG(iv>td17{ca{i^UQ*_q4KhB*lNAV8pYNnauJUw<&2RV*6;tYCg#NkVN^mdE*I{)RnE-hA(o4Z2Usn`jYJBhIqjwx@0{!X8POPtgFX`oz2-vzV)%3n@)"
    ">8c4GwVgCrdSSHn__&>kBURT(VmRaddBb^!J6(Q~d+AJp(wX}7pR`AV$IZKnEjUBca02j%{vCC?7?w^|9hSJP-a-0zoQ!u8>&}PFNn4<|J><x5y~644ncT5O"
    "XMO1Q(qO*Ln<Y-8c}9Q7W!G^tAcsv&r)N5|9F2B56P*XS6CAglq5u}o1azclwuza@8cvP%bh+uLt-M|gNW?&nf*a1f(!pEeJZHawThnk+tzt^l(N$jgY|IJz"
    "dqOnchy4^}t^Mtg+#`WIqDTZ+<E&oKgU(L*tmXXe!>h70>2_{ppHXF;5Oo}6(A_D}+GD`YV)+Uf^f+U0)z0&NXYC4|Q_*QHk-8gl26|3RI-RK38DP-s+`y(%"
    ">ZNa5=jfexKboeqduAkN!R^e*qmJ}cJ28?2_lC39l*^h<(Cb7CIN!87ww!hX@|`@+y9y!)HJrDHoWZ7@EO;Drrp)=icE6I#Id3?7UIXm=^B;cxx>epLZmUo!"
    "Z|q!hlBQEmPzM`0Y2`WhM*44zoK<?p{Z6;xjQff;>P-FFosD*OY~UnzoE{5uH{z7SK&MsdJIapCUT3`=dKmZhHc=;bH}4FmJH3W88FCV5BTh#S>&H1?)|`a3"
    "u8Yt2`kZ|8uxR%3R>K);I6>VR0jVD)>~ltZLVY;v%GcLCj;W1*wBJvta5n9=(9R>jS9A8fp9ycj&{4F*S@SI#bSifSZKWqn<t8>w&#E1eb)HvOY|@|Q&S$e`"
    "U8Kmj>Cnz*QQPTDzw}L-o_p1=XHl24=&hhD59fEv<!yeGt)+2c+Zi^mQg=pTk52KJ_#fCVtbu$8U%FwZ6c4GKfrc}zbsxy{cVCH46GyC;+^=`q_(fRlZq^Cg"
    "bBDb_XWDSe#n@|tlA;yUcn8WoqjTrXjcrs<Ft&$lGIV5M%lWYG{O{{dkv~wY?@&(9nVnhPiRtr=6=!f@IrFyUc_1!3{{_f1?iG<44rOPss8gyT>C&)Bu{TQw"
    "`<!tgXVowQ_W`&roJZvv@U=Nrn`X+BfRKjs5&(bg4jr8F-j#cEDV?6^mEW`z1Z3zO<@TU#%XuqL(JSAiPFU@Q*mTm2d=)O^%nKqswDEM?S?jr^&X4l{`O5e6"
    "^zzE`+eg(my{??OJf-#LCY-(;(sendeL)^KJF`F_x6MNU{v-Bw=D>U9n1fe2GycrbjTGDsXg641j?LV;*>tAeJv(KBX2@w)PI7o#%?|r5o>Akn^(~yD10J2F"
    "AlRpKr}8*Ho7agNfk5tzhI+70nzN%Dz3~r=Kl~>(Cw&y3vWtj94dve!u(?x9IJ-YpaPT1P8%26h^x0m&B8_Xi30oM(iY>4FHnw0t_-VLK=TYBy40C>hxD!@R"
    "`cu~$PQD94z@F7=oL#-Fsq&db<?je*RXr8XkacLrVzo;+qjDyvTMh-n=5P&j@`5jc>2*@fqdK4Sgs*cWr{7m**PU@#?bwdn&db8dyD#P+7Hp^I&+Ir~7Ei1-"
    "Tm!3q?$l?0K=V7Z5I3B-$LaOG<4q@iNIT+P(#*HM>}10ncmvMB#OZ1~>6l4g>PGC!?cq02rYF1Pug#xtStFvBP(4mZ+X;)z9JDVPR!)yUy8mVV^lUrh9%#o^"
    "+Iirf2x?u$qw~xDi1edPo&U+EJnK6{UFQRG7FQ3j)48!d?~rH1*`9=v{JOM%@Vlt_mKRQUQ%=m&)7Nx%y`YWXxe;W1N~#!CSUx>-XKdgEn$G-vh^t~KZaI0R"
    "M~kWr?Y)^-T{fI)YpSLbRnBO6Cy6%i^h)RE@~v>XJ!Oi{`<W_g$SP87JH>_GZ_o*oMmlZ8$$6)nbH>+_MulO)Syh>?bj8bV)9ELhbMkov)}3+NdCe>88pL@x"
    "z#BUbJrYj5H^rIsI>n#;=WnCJ$p;%Y(Nbxo=OiZrT~1GOhOhaxoxDD|%5uR5ovDKioUUFwyZS5HSzeoF^G!RkNKf=;f-`M9lOAU%#x2s>=Ydsgv@l<%K+v&{"
    ")6;d<7Uh&%LpPl7H{dLi2J`hb5Pe-I9tyOIAyB=s{#lua-Lh5<M0ZNYCK+$a$p%Awe5B#@h^aI9N$K?Wi}cK$JU?&HNuqnS3crTGqmgg*okhM4q8{hd`HP>1"
    "(*sZDar$)6EbjDz(i!ph*4d<!ek<@L=ZOBk?sCYDOD8PfiF@EWd(kxtq33p;Ui8?r=nTtT!8%4n&)<IGym^;sIwvp4lAMs;PT*?f+c8d8?&0Ja{DxQuGw7V&"
    "oT;3zJbFtH0&hY;b&oT4i+>LOU|%@D#((R~9lXiO-JWs7nfUWKow(fCIXDgLhfe)s01*M3&X^6qCRg3gzV%^e)^>_on4L}_oMGc|t;`>|MXSz)I-U5c*O4}3"
    "oYm&}4xP_i9qF9N)l>hvdEKSq`cC%X%6yyjIRC1)6UolF;dC{e{DD|>rp{u{U@$dpIsyA~uW<f&gcG$!%gWL$>2?lgTHr=nPSm~AOkCDXA}t(WBR%~w&Y<W;"
    "AkyI=;^Pkt*TgoRS8ImD9_LpyoqlzzDG2zJ`xPmj_-`GME8ajgmD+QnhV%IT^z^KpZd$C;2}tuC1c=o+SSs-!>b;+lmh)!KfGo^U@G56Udk<;@+n35gd!%&A"
    "h1%VzP7JE}N8jn{JB#u*b4bJK{@+je@A%66R*T1=t68dQbc6|~PCVr3JBxTIZ%j9w&i@wid(&{bdd^hKc}d&ZHJ+_-mPb1PsrkveXq^9@E}En31T~yM)A^3*"
    ")m2x^ugpd`v0_$D;f(xh{u?_U!#QMoe&<fC>R3}c&xV{D+ZzLiFOmv1oS&0{3a_kxip$&sl@s%A6b{*{bHr9RcRP74kP^*`MaLO4CmfCwz<2eWwNuR`=cnvX"
    "$L#n;+~F)ru)BQ2346}S$#3LFnJIgRvp?%=L)Dk{RR5=%p9<L@515lg)CoJCJnirBzdN<z1dsUK*kCw4uZFtLs+-BHoWH{6@EoMvNq1TBJDo6=oHo)k26vd#"
    ")ksf2)auxTvh$<LeuFxLJ?><?NqC)?;)A8vEIX?}p>KEvIQ!;KDUENi`fKk@lna^4S<T?>i@;iCm!nbnJd&J!-9!1+4yHKq74~+7XX5$BiU};`u5nIM49aK)"
    "emYJ$J^!%R363?LC#`%T-dRs<>|4Ab-B%j#RNrL!;2~Rw0Ec?1>E~~0I$h;4ue?wX<=+W9uk_HMf2cD(qpCp9m^0wcbeywU-sbH_)mqtvS6+LP2zEQK^hMN8"
    "pR?MbAgT&<oIR?X@qn{>{0BW9xU|0`1Ij^edI2aEcz(;t($NRt@fGzR75pyyoCnp)2`N2sM&D1!oPQpTbE4*I2ZfV%-`=Jdz`ag~Z(NaryVuoD)rl01^!!rg"
    "MD$d)8&J&8x8kI?(Ru@ZHBa`tJj|8ydef153D@($ujN#qz7m)JpY@y_tKLt9Veb4w&j}^xX|FR=G+u=h_LR42Am&x_K)zLBqai1Ia-rH8Q|Bw2PEYN;`tjaS"
    "dWO+}^QO`Xz?GnKs?w9-Jj8Oo0KYk0tJHh^4$Yi&;LQKH>Yr9SPiV%xMxB0*Q#7OzL>*2r>`a04Q~H~D&?(28N5;;xH<B|^Pw1s{k8$Y)O(zix!JT%yaL9Rn"
    "lsoq_K+q2cou1m6wSO*Eb)p^r6;f`w-Qi4yGxAv?9W<Sy5*y(pxf6Vj+`%BB5uc23{?utWT~%nsoji~a+s;hKDUR={Ir%2_|3esSIQOd{@>TahZ|+P~S%Dpr"
    "j--2QJL3TP*eji)B15jBQ<a|F34AXahDyIBIo~BMRIGBcd2U&+69jy`P&mbX)&?MYomax%cIxfx;Hn=RI1goKtE6_?PIhN>o=jTR_?P|mt+<6VlH#RF&i#6j"
    "aT%JV=i5<Ex|h;Pb#rZJR%F%4>2$`ei~#h~6SHf6`n_RhmHS`zIssA_VX`w;r>AhnHD}^B+BBn_JmEjRKf&2dzEtgeQ%}$K4*ZfcmV0w_o$0k+=Mn8O)yTG0"
    ";P*1mxjoLP+bR7@ySo4tU(s+njS;m@r=kb(w4R_ygUN?$>E~&Ezr9BKIlWcyv1KQgoWng2T25Fw-;Z*>B*lccsNV@<xp%JVblQy=EoYpU=dMP^EdxKNKDdK5"
    "f0OQdA$Ea{RMltcBvD#A8~wAr&XXahhv<6L+nP@7G`4NlbkZH4Q&-FRNZTnb1y9qV-p!C@zB`%$Zfgerpi^vtk>8GRDyJz{V-d-n^6Au_2uyJPj6OyDg9q7c"
    "&aiSiI!@f>%ru=@--anePUpBCSerN_c5Y@^v^4viH_GQ~;PkPcbFk1o9qSZ7=9ayxN@rFja;EK+W<dDW7EsiAJlgr0sZ*@%1+3#1vlCwRoZ?n)H~SAvoa56I"
    "nmWa5NQZB7drVuOFN!Sc^*O(s=uG=Y+mK$dsn`i!{o^+ZCltF5(QRS(3a8uW{OM$;Kfx({nWht0PJWziS_OU`-C&?L&;)KZ8~AN!B0GtO^L*Ip9+)^ioOneC"
    "CU+)PI3Ft}>Y$A{hX>4xibc~2N#gOl_?DP!7nAY@jTPzHcBV}yYK^nSN@vpTJnf%`A=QIfFfg~KxVy|NpEj>kNbz5NPCDY1NaMXNXV8(Je2iwO97;9%{P^Xv"
    "Z)rGLua{^Y1majLmX!Qq)tr0$U{~%$wG*;5oKo`oMH@8j9?aM12+Mz&zM&^j<99tNz{+o&uBqc4vE@D))vrUIL)c!x_<D~s0vgUk{tAZ5?l3(k@aeG~C*i=@"
    "een`W&Zkw11kLoske|?s#1yHCPP*@YT8l#tOJ|0OPR~hx4|#E!w46stuaig{r)TBh`RnqpyadYi+P6-PoI%4Gd(GL6(PO{-Dov-CC+N>w&g1rPe<C$Z^B40_"
    "a-Q;kD3dt-CBAnd?&|5*PESCckyr*LIdA%bp_6{e&q8&lp;QQE;0h#ZF(K%YLta;v7kn;KP99dNIprSU+8u+oGi^9M)+|bE!;TT~Vd>OkvU$YAPDH~5;FW*z"
    "#49^B!A-Z}Oxw<=3N@u41RBnO)txB6z&FlBw+9WTi#|1NXa1#sPKKP~u$jwM`E?+=!RXDp|MqU_d_Ul%+wQ|g`?$}Uglyd>O4;H)%qF-<d)G(d9?(uuJ!h@E"
    "+9$Fzy;C|*LaA^pfBZZ0KsX@UPF6<J9XIHPkWds&@^Kwc$#Y#N2>)Wx$p+Yyrt_`9IB|8q>8G&VS_(^Z#-&==HE|Mg-pLQ?f4%-c{yiz?v9ovW|8dAa)pmM#"
    "zhh#LRH=aaNmqU~siFE8=Dfz7A9=O*lB--b)9b8`L8I>sEyz4J(qA~)F9CR_?^JGuiyC=5QncvKij@C5WwVq8qQ$X3RR*}EbRv~AF6T)5QgKCY<zMqgj73y~"
    "ssGF)|61Rv>XXoMiX46g{8klw7fy%Z2k|r~lp;HFE9UoEI(;$3ji)%@H=J&t^P1WT9>o1~KTMoYieu(W=Vj63XyWvzIOA(q|2mSKfIFjsxpo6id0jz%y{pIK"
    "K1(P2F+(R9%C~MkX<YDa>BjuKzgjsn;VdS#_7w%X&iv>8%YQCvC3I9&SC?L}KN&f@mnx`B=u>IjDf4gs29iU4*y9XGI{)T>B|2D8P<6jUV<#|j-u2~ir|hQx"
    "*<V)ucrk#9edjOzHxKx2VputS0!%-?iIYClsx63bdS8?JL(*PnK-U(UI_bUq?FW2D8TPB9!ZUY*)^Xa(a)cirgv08zW*p-i?!Qc`^i0852b}%!5G@J3h;AwV"
    "DU_VIne&?jdvb3`G(AC;-4W%9l(@)%ILe*>;<oH84jEE7eR+Cqx6^Gn^S}Gu2fQG{&PUQyi$)}<hSMo0jpFd2$a~=x+Rc8s%D4TIm(;=1?F4maBF$TpX-;hJ"
    "gc{C|_%}j2-|dy;ybk<x4X1O;1Ltta=`@_Flo}(Fusy|VV9-K5SzmHyAox9S1KhY>jQgeiqa01AgB4D|oYgHMi_T_(V&$W#oG*$=Z2Px!XL_sGd9!>ou#|qw"
    "IEM!Zy()xG#5h^*{L?$&svDQ{fKmk%B5AC@-k(5^+%#~8Iunb{N+MO6jEhne6y;Fr{)Yryy#%TwR#Qb#i)sTcvJ>h!iFB#Nwlh{ZQIYb%E7H?@n*s0ppqL+X"
    "qMS@$jZ~#|Cw*ilPPhptBtH>1jxT@vT2M6mGvGXbn)W*DV|bDib~s7h8CS1PHre@kpYs;GzhZg<{`6rn6%(>Cp6H<fnK+Tk84Wn6zn@``lbvrBRL*<pZT^Br"
    "AG4K%(F56eRom%zbij2v-I<+!#+>E1p%XFpj>kwrG0x4M*Sc%whBN4MLdA$R!M2^RlBP4P7QV^OR{;D<>3mD?e!v+_a0b}+`&ld5ATFvw;XEvyfV_%|K$8vt"
    "hIEJ`lb2gqb;9X^La6P`^X;pXBD^85qoN0w4Fpi<d!pk^wVlYW6L&hl&dyCtE9di*;<m`^vZp$~>wnCgq|+Hsbo$es-z`>iDx6-^>6OmlJNdmI2`9cPoUxuW"
    ")N^7f_M99jz{UjCnlqD~9znl-RNmG%6S`%OaNZ5sFhS{beozlUYR;f@S_MI%aWZZBh$jaM@EAE=6$|SaD0?^a80fc;%OCojI{%e;QcoJrAnkS%RX=0-rq>3x"
    "W1CL$WvBBp@3s+Xv`^ll*Jb2M(=+^i;k*~(!b!WTeb%9?b|ygIS>-JYfkN=5+dEC!s{)+UV(w$aHzf*xD4c<qx|#5^GkcsVP;Plr#@ccHq~WTxj4eC6FG$Ey"
    "F_$&EPtO2$$nWv@7Kb7_{|lbYJ%!U5;gq&|B0rz%yqOiwpx2q_?xUi}I*GV55>8h*F?Z7RY!+@FF?S-Vz@6;$zx2v^J45MN7R~u<l!41-N5ixHFB~!UBb<K2"
    "=_;K^ZD*it^-s^Y;B!&9V84I9Cv_G@);kvaO3t^%_9r(*zV&pRMN1qHIxT!YFDI_`u9xuX(=UtWTY23ow#;zpSpM^3`;!4DFmlE=ouQr+(ix1UGjX#=4*Ap4"
    "`GVbL${TCtxk74Z*yAKMXKK|cz8Cd7!&-VKd78Q8Kon4i$#1Z`{8{B}mP1hK6pur4*48KBInq<?{?Ik=Jg7M%k1oDCj<_=h|G7Bd)*%MYa(l6sQ_MTD>iiw?"
    "t$#G=d|gfI&YdSNITE)QgNF=;dBm-9ir>7~aJq6HYB{aGphblh^*h<rA=ydx#Ma3K#zDgF9>XL4E+T#!1gZ69Hb)>doar1+Us;%Y)inO>Mm4*qIxq7&hA;C!"
    "6%}I9MJ*R7SrHBuJB%rvZqRa0Z+9x3p3(`chn<H8VeN-`KQ)H0%UvuEap|lDaB`K{cBayxQ+=J(49-mL46~wlDF3(rlhhI)38z=>*1>li#I~HNb!U)zVYk!y"
    ";}DZSs8-uYf$a2aPFLX!wVZCtiR?K)5z%ex_c?EeIB#ZF$r6<BRozM0R!+=`!vQB!IrG0Iv(%uXs`Aro%6uzUNi{mJKv{l#oZkzqIbo5W<*#IamGnA!gW4_D"
    "{syx+`A%AY22;Psc}eAD3wG(aA#DbSVk&y+3?yf$;q*lmGM7^<FNcZ$PT>??Gaof}Az<$(0zFPxY?r3*d^W4|vKRtOV5+#XaAx^!?~z8sF)GG$MLR=whVn{x"
    ")a7)E?0h$?lUFBsNCT5@XYxCBXIZ&D4A?O&%*k$-zo|j3<dmGT${7~}%B_J3i%xMubP&V0tt(&4zcTX)aIZOv(^ly1JtUPgs+{!m&^gIe+s5`dgV~*AKMvlu"
    "YUVGv^CkGHgIg<V*_-@B-q2AvX+B5|ov<~~6xnv>Zz$X5Uv@f}JMTGPv}PK`Wv6QvihfsiPnlEe4EVc^-#bK-(<L=0@4}wTS*&}F-555SLJsW^$_Tjz9(%1B"
    "RptJD4QKrhf2lo}IaGI3`(mBDD2H%pyNgIT*-?V1?j*m)7zw!f9g=;$al7T@iJG$+nT7_=3`$PVa@<!sy_in1l{1PPzR&;RNuEi)cl9BGmeU~(XH>P%2S0ID"
    "kC)EGoyVC1@4pVnY0Y^l$a7)*B+Tx+?;2+XVsV_1!`Cn;WtMLilu*MN$<Cs{a%fR!v!VTY;fx45uCIUz@=P250}{vXSyms@Y&ffA8RLvqP7tEvC?C7&$=As@"
    "g4=*ZCm6)wA2i-IEG9>I&D(7{eX;Y#D??{QomM~P2u~ijoh1z?`4Jrqi`!*N-0!UJ@jCq(<Qh7&swczN=d+>$Z?)g)(vgp7+Wf3tro{ZU@|t7eijDv}pUc#l"
    "h-p0*KjnD|D(9DMzYpAYz7ezcb)5MF>2)f~p_r|)ogv@yGpEvKS3}I4iZ#`I)_d*l63N{xK-|E@d1^BbYIMjaPV4p{cali%FfT_-F;F=Du5t0@onpZ3<x`cD"
    "h2_zcwzHZ}E=NFk#ZHl)Y_eCqxcz0}d?}rzSbi=wZ=Y=*@Tx2RHgcu_%;zL6=huYuxEP_A?=5XsHLMZV=_HFgKbM^K+xsg03t0Yr&G|fTI%9w(=dGeG5LaE6"
    "+RkJS=eNX{wVhXboTwQ(V3ug_8bi^}ehk`qei5g*Rko3N-Fc~W#;s5_Ze~X;|36$+!6Te#4rXz4DrZnkbTM_J`(-R7oN&mgoT)j3Gi^J;fHRSu^_Q@ySG*)1"
    "Znwmnbh0*l%bDlfKRK4qnUL-c%Fd)-rk2jw(3xz&`6p*8C*7<sX*uc4s6;B7tT}_3suk((PWKv4e=p|6RMM&f6E=$y4mzU|PB62xm0zy;1I{XmlT_{0=~s}Q"
    "F`Oyef}SwsvMZeFpp!J6d?)XFI?kl}39PxD_#|h$diIkpXR2_9?W}RH-pVD)1JbMXoXbc*2R+U}Oe8_A(2Y71KpIZibUv;-Q_$_C&^et%#~EE~L^LTgG@NP6"
    "`AEkZ70xW1(aCaK*5xdwP&ePNoOQnz&8752L0EJ)2&a=8ITJ9uGgLY~zJ>aJF<Y!rX1UG35OX0*rx(|qvC>%<Rq;|zz_%_v;=94N77X}mXPKTZjBBq)M+2>N"
    "Msqs9TRIhw^F%DMkHePJ`El+2ltbWRQMbH>k$7i&opUm!<0BN#;z*F#Z#liQXaBI_^hqN<<tgrIXU9U}d^M}{lO888XkLVTx8`~~+as^!)7lTJMGmOg!ONA#"
    "-OF{st8~)JHM<tbXPpVlUwKE~2q&9@3Z<<N%6yBY2R7^k8*)bK^o$?gYLCs*X^sDvI9{Da8iBOOP|N9&9w*+Qvtu%VOWqLdBw$Y!mcB#3UG~irBG3BqihKW?"
    "f1@e_qKd3`dh<GAkMr8M-jLM4508}2M_-jzN(9xiiL`XG!%m&r)w`WwQ%=>ty&>Rk93HBi*)5gRCqQzBRZY_AoVVK4ar!jBrp_0y-zuHpH{_Ksg)`YgCo5#Y"
    "fBan8Y(yeQBG}A?bTbr}mt#?{GX|Uc{Brku0=e`0*Kwbd_{~a!ZTeDl-*!1uu-Q+y)8Ul{_<IB^7U80+olbg+v2bQ;r=kJo%$$9{(eHdi-2awNervy;R|<l!"
    "sPuVLMd5^9FQgM)*^E<hxO5&3yg}~2$M+Sb2i9^T>BQ*%Xx&L}%pb>hIO&{d1kaH2<curDy9TwKLuHObvc=N#N3_o-IFD7%^4K8Ua{gyD-FO2Am*x4=&VY1{"
    "wL9c1dwG)nkB@+%6IV`DI@5)nu+s_X2>_Txe_!e3dwm2%n(!}PL%QjJOV;N6q{sQ3ZlV<3YdPtRcebdZy^Tl2gW9$;Sxb7hA9%P&(66%TCXHTAI#-<SC2(Ek"
    "e8_~UaC(}H%I9|aJ<bDyJ|?elrxUlw6C&Q7*>GwQ=5~Ii$4T(VD69`v%TBs^m@+7DI(6dMjislen;K;|{$5yLT_g8ws+@7t2{i}$oO!#ctH4_2yybk!oq?*n"
    "4ZEC0R;5~~IcPGs^KzdPxPQv;UG2o}gl;(X`(&M&8!%pXV=%y1UGXo<VJ<T4L|`o+x7!KvW2ZfaTa{ZO8gK?P=S3rD*zF`pI2-lKTMZ{$bRUEDrDvpaUWP<*"
    "qG6)xT+_$d?{wzPjq5BBXgXQ9c1kzC0Kci4Y_NUK1d?}qq>*a8n=|#B2V<Ac(DK?aE1&M}TaRJReDeLe<<A1)%(lsSFyKtv=LWFMoOP#Xu;D(->CPOJLbdZf"
    "Iq7k(jwx+@pmKUDXR+PajkZ%9OqHyTSxg+qN+<Hjd2_VvMKRln_0XxD8}Edk?)2&U#HJI-CWSLwA+re4)z0%bq&et-ok8a+Ki}w_#hg2xH>!?4e;b`apHtnT"
    "3AfP+`<#l;@0Vq)%86F%{G_W}Q|-jHO_*DOJX(8t>O1R)I)!36XlF0*T0Xv+Q##bKa{B8}&Z1*8)pphoJE{*2u9sP>Bs82-Ckkpg;}ttSV`nH_%=uWFRg<om"
    "S#)eBJzXjdXCOPBZ76Gbs=YOFCbWcBJ6FxjHA%1YxZhb-pz+F`Vf;IUoW)A#dsTXRwR{?qEqFPZhRv2%I30Q@cWn+MzDM_OaceVi!i`QxoY3J%Vo!aWPM%_4"
    "{fpYPwohr-voAZHjn2}W;{5+&??_oz=1<_#ZxwUFU{%zpoNLduOyjEKQU^Kz>cO5@^wyS6ua<AOph^)PVYEh6rH7L^N%(@Vd8oF6mEwoW8G)_%1nM(R<7*&z"
    "b}lv?YNu!AOtymw?mkhL#5q1VWNXj%g)>q*(UvefHg9t2?AbHE=IW37oDtaSkDGwt{5^H<XFpcu+lbenDcEu+a!HEV)VAWNk$T+AoZFLYJDrjH{wb?K>P}yF"
    "y4#*>>6X!a%hNFRQRFvjlG3^Dxt2Qpl)j8G^XXQ8MVkbYEoq^c<XqsM<IgH*T5E9bjMJy<Pw>s$`4jHE1C&RpZTlyPfP?p6BtH2fkoNi8H77kcCeNnNPRK8="
    "1@c(-ZaJN2`w>mQ-1)Q1+<8!2k^bWyasJbQIir{qXYL(u$>5k_wtdgm!NnO}EO)Hz<J=7=J!j+{iSN?A9}bpU(Kx^JjFvQSN%V*=Y=FC(oWNoGkDrkEdn67K"
    ">{=+l1NruU&g+%jxldxn!3W9iIQOYDj1S0DwsY4K>&G|qekQ;<rMsIvYj0T-?~W4%xl`;`({v)RLr%y}FlEl>l80!woF6%SFV(QU^ZD*LGsvdKM{NI+Z|-EB"
    "!dlr`kX-TE?qJ!?Ti-n0!4QFcyfZ$>E&5xz^W{I;)#Rkdc|P!{Daf7wsJXfL?tFamB4y5yWZ{|Q#9+sq`+5BSQvkk0w*ije?nQisleSax#QQd#k`jHgqsd8~"
    "Z`t`H&sl|eXGfEhI$yK3IR89P*bLm>(d6U>PeKpBq#K`sViSR6=bV51cUetIooNuK!EPoe@MBn>L7V<ENy6Ps&fLkzaH%u<b-tDU4kjmaMuiicN8xTJCv~#a"
    "V_Qc%E_3c+asof$$1U?MvR&4rknE!KFs!!kjjl%FZYC%2k9hLI|Cha>w7gAr(phxsg>MK()VY(%$+}F~AK+_(?}9kk&E%}MCxPA>x({CNXmVEDlR%HWPr$1k"
    ">qaO)Zqa*r-J>PYGXi$i$rI3d%$&QLoOHzpcV>_tK)9<+Hr<4M=+**}yTeXit+;7O&LaSJ*D3Pv56I5Gn>FXN+?njKQ&gYsDIx!Mm(x>ZR`=|PJO;b}aWj9X"
    "#yh*6*LG+&LifkpwSmBHXL>=L;9@wl3*w9}gcBg};q&41;j@O%{}1sky<Y"
)
