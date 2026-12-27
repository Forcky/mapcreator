"""How green the grass is in midsummer across Australia, from SILO's rainfall, evaporation and temperature grids
(CC BY 4.0): the colour of the verges and paddocks beside the road (`core.grass`, `core.landcover`).

Midsummer (January and February) because that's the date the game gives a track unless the player sets another, and the
season the trees are drawn in. South-western Australia, South Australia and western Victoria are straw by then; the
ranges and coast of New South Wales, Queensland's coast and western Tasmania are green; and Canberra, Hobart and
Victoria's surf coast are between. Where the climate is dry, the arid group (B) of the Koppen-Geiger classification, the
grass is straw for most of the year. The tropical savanna has its own rule (`core.savanna`).

`scripts/make_dry_country.py` has the rules, their sources and how they were checked against satellite pictures, and
writes the tables below: midsummer's, two bits for each 0.05 degree cell, and the whole year's, by month and a little
coarser (`year_grass`), for a player who sets the game's date (`core.grass_year`). A build needs nothing else, so none
fetches SILO.
"""

from __future__ import annotations

import base64
import zlib
from functools import lru_cache

import numpy as np

from mapcreator.providers.base import Attribution

ATTRIBUTION = Attribution(
    dataset="SILO climate data (rainfall 1996-2025, evaporation and temperature), as a map of how green grass is in summer",
    holder="© State of Queensland",
    licence="CC BY 4.0",
    licence_url="https://creativecommons.org/licenses/by/4.0/",
    note="Modified: worked out from SILO's grids. https://www.longpaddock.qld.gov.au/silo/",
)
GREEN, FADING, STRAW, DRY = range(4)  # as `core.grass`'s


def _unpacked(table: str, bits: int, rows: int, cols: int) -> np.ndarray:
    planes = np.frombuffer(zlib.decompress(base64.b85decode(table)), np.uint8).reshape(bits, -1)
    planes = np.unpackbits(planes, axis=1, count=rows * cols).reshape(bits, rows, cols)
    return sum(plane << b for b, plane in enumerate(planes))


@lru_cache(maxsize=1)
def _grid() -> np.ndarray:
    return _unpacked(_TABLE, 2, ROWS, COLS)


@lru_cache(maxsize=1)
def _year_grid() -> np.ndarray:
    return _unpacked(_YEAR_TABLE, (len(_YEARS) - 1).bit_length(), YEAR_ROWS, YEAR_COLS)


def summer_grass(lon: float, lat: float) -> int:
    """The grass in midsummer at a place: GREEN, FADING, STRAW, or DRY in a dry climate, where it's straw for most of the
    year. GREEN off the grid (the open sea, and anywhere outside Australia)."""
    row, col = int((NORTH - lat) // CELL), int((lon - WEST) // CELL)
    return int(_grid()[row, col]) if 0 <= row < ROWS and 0 <= col < COLS else GREEN


def is_dry(lon: float, lat: float) -> bool:
    """Whether a place's climate is arid or semi-arid."""
    return summer_grass(lon, lat) == DRY


def year_grass(lon: float, lat: float) -> tuple[int, ...]:
    """The grass at a place in each month, January first: GREEN, FADING or STRAW, in a dry climate too. GREEN all year off
    the grid."""
    row, col = int((NORTH - lat) // (CELL * YEAR_BLOCK)), int((lon - WEST) // (CELL * YEAR_BLOCK))
    if not (0 <= row < YEAR_ROWS and 0 <= col < YEAR_COLS):
        return (GREEN,) * 12
    return tuple(int(k) for k in _YEARS[_year_grid()[row, col]])


# -- the tables (`scripts/make_dry_country.py`)
WEST, NORTH, CELL = 111.975, -9.975, 0.05  # degrees
ROWS, COLS = 681, 841
_TABLE = (
    "c-rlq!H*orb;hf=DK-T$>{V>QM8s?_;Das(Ov6G<!vvc~j3B2Z|3DDld<h^131B9W*+mnOd{9Img}?|6_>!9m_+T4wysa?s`e0;zvw;ZSrm1*gM9"
    "|inhNi{ot(U6qnc3-?uGy}hdQY)X4=^P|-2F{eeebJRHQiN=`S9VxhYue<eE9I;!-o$aK79D_;lqayA3l8e@ZrOU4<9~!`0(MwhYue<eE9I;!-o$"
    "aK79P%#Y^~z07}LZAZQFo^*<;GK#&Ij0w0utJOHThK`GRcBO;z-G1o$<qeKM7d8{-LHz0`!ii%j!fP@BR1R%&N7EHvTGie(Q1i-=xN2}o`mKb0M_"
    "{J0jJbJo`*COo-)4o$(i6e5&C^DFfogbosMA8EN7|Z5BLMtA<iDTS{su3-aco(NdBUp&)Hj=)VKq-oghs&Vsw@9<=LdbN?k@UR~J2-Rg^UEY08;?"
    "3bKqEV(>LKj{IV$l&QJn&Eq=u->W&%F{au*1=tMPBD(ujpSBfuLZ?FL-eb5VyexEv(?+lBsJTSidn3?xBb-)0vB14z2G9jX51$N+MqhG{c?9UPlD"
    "E(YnsiR*mH404c337-}t#|K~z2cA>Re%W_dfOgmJykrEuV)SZ-VAo*whi7280ricFUEBQReUN-`y7rCHT0Q~RK?ag*`GQSgi(x(I8v?4RK!7dpwf"
    "b%lsGtIsRG^9q1Vjlttk8p@gB0=0_#iz<@nbtpWJ5sOSHsb<RX(LKFlED$T|Ol+G-V&zO&G&Kf^l{wvuaX22m~AIC+}Nj?m*BHXYsyO-wgz*UW-R"
    "oJ{}DORV+HR`UYbt2v|6_^6|l-2YQ)P5r71fRz5yd45~4o%4{avWGHA{`(%mib$a2(HK@XM?}@Qy7K0SP@G+`;gJX+M+fM@hQ+9aIL8I7Sb{7=!a"
    "E_`_;=W~Tw6JY&o3SDE?7Ilo33;RTh7uj55J}ok;A?`OvS&5u`{<xa%KqviIw;pu639!8WBJ_F9GWG<UbRXP+iT1aGu?gmv>kyPjLG#Iq#S(m=aI"
    "<~^uA`kj{QtqGWqJql(hlyNc}f(5K<d!3~!r2MWk%r1*p`ZZ^NMpBqB9{E<i#L^igKARwz{pJ$3;C4JxH+v6;yTTt<3a(17ksqa}pkHjJP<jzPHz"
    "^qOOkFoAX*gPxk|VAmipRrVv-AntYvVY`PHxd#b{n`cAz@Z5u>^OD<6cBy+%{^80lq>>#%-~Gh#V%)Yx?qyd}jgh2M9S{vsXN!UY0o0X9kwkC?c;"
    "EGE+_(!RD5j(CQ9=SOPv=;mf*@VH%>fHkx!a_(H3uwEP6ZMKwMq9NrBs822IBa$M7J8yKn1}B+vyExpo$6vME1QTyAX)ffCmy=H1-Wu`b`p71xWT"
    "uToqvNFekAF7#$Tfi8O9cN_dI1;0}1QgN6Oo46#W$^3<1gRt^bbi(a7u?a=6Z!C5i&-I`}ZpvojN5N0AtDiDx?I5sHj&^Jo?J>6CKfTGUVV%VSpQ"
    "JGz9qQC>CZ86}v>b>@igy*Vz+Jiy@(39F4IEj7Ft06!I34G9gGxg;(6B1OHX{-U@>r|ke$b;t95aSLKQNcAoo8xBe+-#1Uv2zBF+#-Pv`psflj0M"
    "UkvfIWUqwS^?l2@?Jj(w;3=Z~;KJX#buQc=vGSrj;utLAL-_=iAt)tvq1aa-UCR;I=ac86r&a@GQl{Y_s2Woz=ovWCksl-a!Ou&kkClNJf|udA{u"
    "Ysn66d6Z0+ew<>xtmA!r&`wL>h?U(w6{tO*Csd&LqXQ~Q3a*n4hX5Tkl^s4PC$fgAfhSZTGJQwrpo&U%l4_#(B_p!cJw~L415RW@qk>8ef)SZeNu"
    "`F0N(}`g@`eYDNDZ73si9y*Y7mS_4T5M#2#PC2gCs5y4N`TUYLL!Q4H75Xh@9JrM4rwoqW$l=?P6?S&8gHN7*WbfDm4I^8u&*}4aMvm%#VsU2r4y"
    "{MBk0gxm`$=u>n;g1yqTIUZBv=eJPb1Vk$M@*=j{*t2-^X!`636A-ks^j_eZTLCUFS^Eow)kPzefjT%ff9P7TDdt4(a(H!+&>v_AV!V=!mVG9&WE"
    "KmvUCkWv_mfL-{4NCX1k~M(VbE`3)E3`ooWLTiA^?+4`*P@i<aXXNg)Am!I^`nazs=J!CL0O42NFvSJ&(0@EDO-PjN%7Wi)>_AEHH?wEZUMxy4^R"
    "fF)U)?7!Q;|Z3=1zTVm*Qq!NU6uVTD5q7eTE0GS2E~33Tf-II_zYU)H~T4o7zB(y0I&DVFRc#jDIRUVcsXWh~HQi_Tzyo^XP`E28?$U;MYT^Qhwu"
    "dJG$S_!{h26bCol+3h-q31f`@Uj1>M;FtpuswtJ?2&OVni=>?3jGBtU<AZ`gcB&>m_?#d)M<^Yqg5>0{q)LBAa0HW7OQQ27f$XFj_z)=0U}C{R0T"
    "c)C<m_i9<Q!ji1=~tnFC<~fPOvZnxs<YBKmY}=k(iK5Ru1s3r6Yd!oV#kBH95ZS6lgo{IKDA(54yO0W~abE=&)p$Zn8+=pEy^tq-0Tve^{T;prFD"
    "(a;{MGg!=d#{Sdu^#ge_%bz-0UF@o@|uJi32tD#b$M@1LNu^RM7n)qrL$hF-mklgJ8xi%rK<GWpF$hwxDzKO5sJT(+yh4g-Qn4`<CsJm!fpsS&%y"
    "Qu1D(FNCLx41btiyi0I0NqE(CXPYI`yvv@9;85r1TCtR1<2Rn5y$q1ifw!ka>zTH6pq}wD*G7Z>D?Q{4t9NHVRovtQnUGk4p5Ji(|P~dgzFFf@UM"
    "3|K*gz_(PkiP&=~fuPx-AZy;p$_O_`LQR!!R^fdc5G*!QhZ-xZegR^I%+L+g~yE$1yhk#S*rcsjQ<kbE)}wjgP1Ak)v3Tb}t`o~&>V`hw!t5B97Z"
    "PI_SLj@1}dmIr`yTc6LTz1)>Z&z;_LeTS*KF&&E1>hh|>7WCe1%%#;JaoZJdG5dA0w>QXmaYXwK(S|b5_y72-or4sgIzD}iP1T}v`tO~;nu)$CD^"
    "@mK8r5?qd;#Fh*;MvbL&wS5^WQ<HCMVelxaz{QacAFUrzx)aJoC@r?3v|rq-*e3)4p?Ghg)sV_1=Nm?Qcpbga7!0sHZoaa!tk)v%W7MD!mF8b@bh"
    "5jB~g#<tn2ZHZJS2y2XOLSIU;BT#R6PCgKK*N`QO$#riU-9)o1MZtdRmFC?ZWX$#sdHW<6uYmiK!uT1~KJ>yjQziO!TkDu*jLd9wKgzb(^y8EIUL"
    "H*-FFOcbCvKMEvJ2uu$0KYR`0@haxj6Fa5E5FN3x=W2e9`)`yc5b#76{)GVP0Tk&_6M<Nr`>#%nAC77lfAEkTXC7-bW-`?jZTiTlq7}TS5dA2&C0"
    "X?$qb-)#r29=Uop&mDAC!XjO)Kqo!)o5tE{f|p`LaQQd;OCHx5!Vmq2i5e<f(D(Zla_f%c2~w=s5oCFpK5I4dv9oc7(XI#qWlbeqfi8o(8wGN1P3"
    "s_P1;<7mv-ME`NQ4=7m)nl!&MCQ@CgU0J2sYW9EG>4PL=6DZWb=+dfwpJ^atJqF3J;87Kqrk!8)voj5BtpZI2e#f{*%5>VU8sL)^9_ukkg%OnMeE"
    "?ww9nOX(SP7a8j`*~Bd6{>9k2LL#gP!;FM%rqWkUwT#UJ4e9RUXt26zVhOCr>FaXDrvBq-23GcDsoBUI;vy_BufiS)=bS3S+m6z;vtMaz~5ABs<Y"
    "Gncui+OhUo3o}d`&JAn(+!b*d-w~dJ;4B6Z@NHwU+3>#wVx8<g4;Ew`}YqjfpIaPeYwA%um`>J)k#B6SJ*AE-1_-E4=UpDvR{G#kwoLht5$qWmg6"
    "pD|Vy4|8Z>Jy8=P}|A6V`8hj;a7rc(-MhcF&6JT0;Qt%5)m5`DLS;dgnpHOH(z&%$dE`eI0CV&P3DDWkYuhRs~>dh-U4_T0Jtkq3f-6X=99^wa0N"
    ";XpvpBUhOzA03z3sqr*s91;J6b6lNLDx1$vE=nz!>Sce0bWJ3&R$B6s>uA?pGii>5_m=1vW~Yn!xEbNHwGS314a&<#?<_qq2nhag?cB;DJPfAc7D"
    "I7Uo?V#7CzV$UT=6-`lh9)Wlfe$HHm0hGS;JUr(3ppC3xtM)1eMA!)m6(w~G3JhX+okfLH5bK`#;8hlV!!0NqcY)Lxg}GZ$`a%~-50K-oOQO!TrJ"
    "9Uxx&_5-t1FMBE|lD6EDy5|)hTz{atjKU9lQn!(?)~Cq*b5;Rq}l=cTVcsI#IQya1KhB<qcPvyE4f1MF7)JYQ4?k$~h=nDj-w!=O=*S4w7of`J{e"
    "Kkvj*)3m}LO^ka(dK`lAxr+g2eKpum8eYcwQwpPcnZc*VLG@bwScQHR@`r)8ARErQm(^bVM0Q7#6@`|r1EeZq>n|<Ms=mw6J5JDVKBZo)XUgLiM{"
    "Wc4-3IkLp?O3GK-LJpW>n99QJxW#CJiea5#kw~cR+D4{+Rn=VtkE2+Nl!1;8|GKjUraXbP(TUni;a4dEP;3R*E)wNiKP0jj6~3Y<SoXou`eTm0ud"
    "DKPQ6<vuQT=q_WcYck#uZMiipE+=q=5Ee4%8xvH3C8lr&H8R>+_$=TuYTB6$nDMOXh$H6^+k^PAm|PdKadSg1f@c~(=dq9C>#`33qr!l10bgt~^<"
    "qA&7Cl5Mct_0fhYN8{v7W}s^F#>f*iP@uo9{};93Yp%76ax^J`cnq%xv&VvNV1ZOka&yE3zJZ)W`isP?N(KcsM@@iLk~jHt0~Hhk*XxM$N*3Fwpa"
    "AOc^v|-n+Z0jaj8rVH*S0V0-a>8B=egc7WcpnsiQ1&|IZKrcKIe4*)?lsabiK)uC7w)IGC6iG<tv`ecj@2y5rgQIN3$F)V%V7oTz=zXERSWf3r@d"
    "rF&6wO;LBV4os3C(j!iBzL)8Lr#;BGzrn-Z=yRKy{3XszXj_&3x(Zvt4F#sIoEROPAEdfzMFY8C7^|~CpMK6N5(tHhqY~Ig<uD3&#LmBcc0lEwhl"
    "=~2X3ayC{d)|XQuAl7u0k+j;?|oU+n@}k-D21`8C)j;-kT%m$Kdgp5N7SyZ()Aic9;Dh4V#v>-&#yUaObESV$QzmCFOeEiaO@S*R20gHB%_G{z4*"
    "R41r^vWnfji<22B)~m7B;QF)fWVWKcEpy&M-Lr@I@-qcolKBJ2glw4@8MR}|Safv_w6bo%R4<i4A|R28PUeHYI*O;X&VE1I<<!Of(T;xR&2!>k=4"
    "@=A6NbXei)yZGCQ8;vBczK<qt%EqX&ixsF5L0Y0tv!MbtW0O=FrtAU*YQ`p#DXJPWG0E8gd22N(rc(v-OcC&GGDsQrj_1_36Kqg2*$c|Bw^pYc>="
    "|}}5;gnY;eBjS*la=S=TLA#^&>p0T}Rks6ii;TDKqR+fAY4lOtE*RvpdaearcqG-eK9~In4cs*jp&m=g#vC*Batt@}$-E1Q!&E$(K7k#?^ONHj@N"
    "!<nJ$8Md95#ZZ$@P54zm=L%~QQCHQh@GXD{62u1MZ>m;B6%8I5*nYbO&3{sgyoC0+AYIsNjVi)v;L83d%$DLZ{$^)XDEg~9$U;Kw~m!$7vxbryQB"
    "mw0|B+eQ_aTzE^=~)n4_)i?DIFnWJ4p7J;k<mWMG<zZ2-y@mO<NGio0bTgB6iD=aeuD^fHcWsdk-{LkPg4usd10Rhw0&Q{>`oBpGPq9y+IZ<NA`("
    "!r`^mc$uFBZw%L5WuWq<f5=^jlb6el@R$pu851A+x+9gm4x#4b~T&Jor5>_SSzVc|WZ76oq+sg7-5CIV4$eE9I;!-o$aK79D_;lqayA3l8e@ZrOU"
    "4<9~!`0(MwhYue<eE9I;!-o$aK79D_;lqayA3l8e@ZrP9+VK)TBG9j@Clv4V>KD674haIt1A<FB^m%pifaDGQ^yChEtay&ae0CEl=II4-u21rcPp"
    "%-vil~SM4M;R+{^Nrnt5}ep++n|s1_C&_(bxS|%O_%h9pD=$SL{YlH}P7OpWOFdsIJ5jxn>lt>z#Lghz1g^n}c_LjAe5m+cy+HdK1UE51YGaPeQz"
    "l)1uMhP2bgRBz-S|QWO^tmqFQYk!IJ0km;Bs>3bn|aOT?Qmq|D_9(90#Ms`TmL)ry$RN{rAItAoN4N-Y=4#)YIyFiW(1eqNhAF*&}1bBlK)(58Y8"
    "U)=@I0Fg&yS9v=(iupCyuQsY1_qFHX*;q$4c!pjrN8|;I5u%y4AO-Y*ZGne<RFt0J}pL$55OD_Jg1obvhS_{?XKN<$q0JI=+z3ruEFdN&%kg4>Kh"
    "fiw)x5XAo<{Q?Hi-Dd;+Y43?$d`1)IPY!+Op)1XNLh09)Q`_1z#)K?N$QKou1Th!S>Kp$9_;DdLy$L3)tl$99^?hJduMhNEMvd`e+p%7&Jw(<U%9"
    "Wgpp17{fq<adsuMYEnE11RM3)z7;;`h_l%4)YyR_)oby{%EzODpo&F@R^MO@1py1kRz5x$^gu6jDguyT(#pq&ia|BzQ&u-4B||~u+9yk7uhR=Ru0"
    "a*9dryotvlyfRhL2I*8ys77+J0<qgCE{=&?vT--33KFoTDm~xNq4SEo|G{W^4#O`!0fYLf)vop+pBMM3VLs_?n=n>{$)^K00WUvcI~B4$AeE1o9H"
    "&SUxv3hh~YeSFIAn_8K$9On09>ZAah+V{-ilDF>hYd1P_~S>L3btqqdXJKBWFvU#Nb8#oB5jWve1O`sxDHtzydYS6dg&;$~Z8bB8yp$GaXGg&K?D"
    "uo`q0D%UT(zMvjWCSiFJuYZK#v2t<2*GU_L3bR3auet^#~@(>?K%cMHPykcL13!vN3KEK?GnOv4=-{L5)L=dhV0?F2TA88x1H=#_n`d4m0d_BJA}"
    "UbiQ~n%ZHwH?uA~|xNu@d<8luh?1qA}AE0H3J;0*A->(#h%7fMh}N8O`@1X`ZXu|Neux^|lb7N~N!NoQ*gSfHE=BnWDg?m<ea1_=$s@n?x{HK2hC"
    "f(f?M8_+-%6$pszdr5X75UBwVB(`Ym8>;l1B(4gO?31`Ez}{g_Vhu1lDrgdE+@6&15^2F5@MH%W5UF9o9a4;@bopI^*dij3Y<FFZ*dj80x0)1Uf("
    "ja2g(re2k&a8MjIFRivMZBNT9kFj4yF7~JGw5V8Y4`Qq;gdvkm{>%k+|x;wyom1>Rx;Gf(Lrs9wb!zp3m3-6;$AZ_LpWP)E1Ta)^NO(vX~y!debJ"
    "Ml3k1ns)!1%`9Z?X*tx#L&Dgo^C#)77FM0zO=-(Do76~M;FM_bfXp*26w%JM5Rr_syW3?#MhcC>3U7BGfP+GqpdVuVzs>|X>_2Ok4*;P4<M5TUrD"
    "Ud-q3oHFFTqTh0Td2f&=bZYNSCH*nB@l?MojHLcS;M=G-RAMUuOeB)lQ&t~1|ena@h@4D$1MZLnu>lGiKw-Mg0?V^%NkU0^c{ez?mF>L_?2DVq6+"
    "Xq51X|gM=v4A^`GA<C`!n=-6wR=RNx^xs3IvLm90L+UW-ljJWbgQyGakQ_5Jf{i>@Qf?r@S#70D7w`}jE;+5P()=NO3^-aLDTVr35SuMy3H84mB|"
    "jL3v?PGmxyWJ74a5JFZ12qHC{tYk60LC!BQ(bYh)Jy>P)AVf9jWuK(jOq20^B4K*NpSJd%Ftt6ONSK3k+}aXCPFYE{5qY8p?367?zL0GVQbILI5!"
    "E1tWP?OCC1I;UQmFyR)R0rDA*WJ9PNRn7Ienw5L1uz#rYNaqir1;Wvf8BrJ?2#U=J@&^FM!Z0p%0!w5zHkL-s9i;Jlz*>QP^ste*IO7MEWn?VFiJ"
    "{YsM`CTNPhbzkZXT053E3>(3GRccnq>I=<|xl%HWNr*JzS5<L-_Q$1RIljw~Nxk>aQ1rWV82Jlm&cdQoQz>KN-4soX7RG^&bwVJ)0NOli7&C80j9"
    "cgqE;#9AVajJJ@bE-E=3xc=woAQL})$9-NjcK%$WmIb5RImN!6sJ&h$}awW*SDb3x1c%^prlHqk|>d?TZ|@=<P}Dw@7Jk7)rWT~305L8szl;c6Gc"
    "v>?~Y@45+bw1(sxNEJ9&{xcAuv5??+T+@$w0>NcxtysOpo9sy<mV2P|9N7c{av*dJdfk=^5aOYVT<c11*Vc1#g1O|v*^D8eP(;kca$;2Mbu6|A~O"
    "GWQj1D<LtVoW)-wF`=9VS4ieQWk9cxlw7I|N=QmBWed-83fWae$KiILMTw#YPIDZt;ZWBUN8cpJcy@y#9DUP(j{lrW-|wygdbHkxx&Lg=(>2u)^i"
    "A~$A5>YVw%8nG4W)g?U1_eku(XB&FG>}yrw#gk(A?e@#h^2bxxHKEL-Z{N<aRM+q9{)UdVuQRC!cQX&RU?j=MdQpQ#k-s4spgI^-19j6k1doy=xg"
    "ukc<~UThE!Vvk(ew#<X7vJ+iI1#K2l+T)ks=5`4$W+EuTvlbKz{E;~t3^_yug*d<bjH*WS*_&vKs8eX66ZQAI&8oVqx-n07Aa_}t~Wn}fEV(@hZm"
    "EGM9V)*I)AGi9^HSSFLkrjxqaRWo=M~rQ>(9>A+wR^7TBC&7)id}<DmkEYLL9r#M*B}WCy&5m6>(h7A0#vO70*gLh4^;FwRk_wxh1|lunQPf)7$9"
    "Mh>LyUHxvz2n>N6#ctNto7-<+BbR6}IjqGX_dhqj<dW=<2y2ny;;8eug~^mj=kh+S;X(@AYteVHw2aw%=ProOAqXI86j(g`B51tm**iQ%o)m)q9E"
    "9ovFh`mX915=xd8>w!+)9h^2KSqaj^Dk9q%Dd=i)z*m9vu!_)nLqF>?-`RprEA4t+4&B^W9jsTM^a928Z(0r7K4p+xfy&KO2B{ZF4^J7|Z*iSTEy"
    "pN;*)_#>>$u1gq<c-S27Tj{I=ANq^|}l0TFZORSj!u%w;GOyfMUA_&AMQ0w}X4)cYSY-pLW5qZHoe1(BzXz+ZIhzsdv{+`p#T9<g06_syApt$ZT5"
    "_*n%dXY{vxp+3ICaf6yey@0(`WpRBIkAM^&XudLqT`qoOpN@fw6ZOt$f?4cbfwBDsT`HWVe)ys-})lZ&1X9ZeSZyj^yE<*dwLH8g@1p=3#z_x%K9"
    "D`No5>&VZWmGLniBvb4Dn7smHB&{=)v)E~zSmDA9;3^<NhBV0iy?O{JKm|j>ulS#8oGCfa_4IJX6L@u6Q>DV4-)S*Jtmxj^yu(Ti^w<Kf};1fx-G"
    "(O&#jo$1r8|0oyu2Dff5I_tOleOEvo?w6ced#3AE3NKo4^w5LVAE*(w?+q%nqNP_>CgS^yos%V?}&cf@F{;o%#MMBf#f1<mxm-*~sIXk_=JY>QFI"
    "E`@+I0@+CxGrUOW=ORo{JnugVUeC>|L9jSSY|{L9P+>tbNEOQj$skFFXAG@D8V6`)U3-w^k27E-gY+bYoF<d@Q9%Job+YKICCwlKs=nKcb4*Z#ws"
    "W#V4X9%@Kl!1KQL7X}1qE~8DRG9bJ6Vh3Eso!L?7}N46a{|gF?KNpfvY<<`Sv=&)?KaeU(~sa4AOFVukJ!*P^7P3R{wk@l?=J>_!AAf6azA7L$R7"
    "#g){7E3gR?J2ZasdI`iSfhYue<eE9I;!-o$aK7QZg1{LTE73cyLDB?t*ApgjzVcTb(4<A03;yjssQ-NZtc_J!^Kw(7$3V^EbP@e{vk4zGQl9CAY9"
    "F-c_Z7NVo1xl!77n6B|pz;PHeFvPXSf#4IgC7v7E<7dz1r?RNB^Bs46)2&S9o>5Q;R7PlmA8pNXUVG7XQ^f+MkR0`K79D_;lqcI|NrrS4ix^I"
)
YEAR_BLOCK, YEAR_ROWS, YEAR_COLS = 2, 340, 420
_YEARS = (  # January to December: GREEN, FADING or STRAW
    "000000000000", "111000000000", "000000011110", "000011111000", "111110110001", "222100000001", "222110000011",
    "100111112211", "111111111111", "222210000012", "000002222221", "000012222220", "222210000022", "000012222221",
    "222210000122", "000022222221", "222220000122", "000122222221", "000122222222", "100122222222", "222221001222",
    "111122222221", "222221111122", "101222222222", "222221111222", "111222222222", "222221112222", "211222222222",
    "222222112222", "212222222222", "222222122222", "222222222222",
)
_YEAR_TABLE = (
    "c-rlKU2G-Cm0mTQ!{)9iHVpw06;abvWUPV2SkZA}jp5PswKs_K5Ujm`_iX{uR<PcO0HR?dreQ9-$K&<*!7#N*fCz|V4zLfq*oVMDUIfGzo2FuF1I"
    "JX57XwzrrbpJygRyLyW3g#AyHfvM)wh36^~Qpc+yZRP%)NELs`FQ;s?Iru(4<Y;q)pmyUUT9Boi+#b2~z8!C7&p*VXj6vx9#H|W1QG_3Ngl(U8Y>"
    "pC$sEyjRIMY&O5{Qqr<G(iG$DjR9p)Cy3Z4~av&uRULTV^!q9+sQlimEMxXq?0FvS`+c!CvejzYNhx?={!UgiMF}k3S^gjLl$QYf|Cm2+81i6(s_"
    "&q?*4*7jS1@%>(UCk3Bzb~jDM@J@jr&G775V#U31(A-8>p>{`lxjvvpVHw=36x2oq8F%Y3TQv+nNigg&}G@fBCW+rL$Y42!zR6>Zbb~uPKo4E7r{"
    "N;M24u_wnS#1GLbVX`b<I{$<X*-ApZM4?v&N~jMzk+9-w-kQZc(-e#T~$N}zUnZ$?dI2yhp@$8Z=KT--(Psj)sx+Ja6~KHdk%UeZ0IV7yP^U@nR="
    "Od&Y!!p!XiiW)loC62=`(iww0SIXq!4#sL`p^WgnVw0}$U7B}<6UneF=vq28IW7H6a=CPH7h|>g9F<;zZbY1TxI?}*D&zs-4Z6+#?AF%kR^u3>C>"
    "K(gbpk0WxHw}gEn}Kk0E#wQC|3Dzx&`@58F1;yJH3t&b4nD*|2j8{-k7Z%?<7`!gp!n-5T|bT#>r6diC0vN{a&CsDy`*b6SO1+oecOM?)Rho7&&`"
    "sq*)Wc3&@ddSPG5BrBmtxgjQJR1Jg2uxNHS-a}-h)n_sFeNgm$6+opUtp<E(;w`w-X%WniN!Vr``&KF7F-7ypCp0@xwOjeTm;>YAV+9|pub<7U&I"
    "kf=sZ|6~y)sNcrh=2RuxLu|GZIr<lFlAU*5Wd^OSlrq&x4e24xUf`fW{~b?0I$g;dHKk83~)@$(WQ@<8+L=kaqv`l_9|>)QKNH855N2|n+Z|FO4M"
    "Y#t`^Siu0HtIWs{AJI{TD<lNs_m``|2USd*OYK6q~&DE4~#;O!ca6W{2=!DUzj+VrysLz+f9?+9;!`sn(HLyT>Kg1f*z8jw?Bdm!l8bRZYMOF+&L"
    "pkM$HilCjc0e$d*!D)*hoZK22;Df6yxCif33;{}khNPKE@IDojEP&K9Ye5Bkp4d}C5!_~Qir_YVv;&x5Gf+B!3V6Wa1ZN$qK7!sMwkLyY2b7NNbe"
    "tU%y*U7g(;>3#WGmgu4A}xD_B_%~9&F{#vQKF*b=v8W?cglwT?`P_^JI2_s5%4aJzBA6Y=H&<{d|B<l*yXCsQ!F$fKI$LKp2=2^4|^RiwBsK++OO"
    "4Gz=iagCRC(z}h0*rvaox(~-S7v7OS86)7LEE(;)c2$0q2wvj#1Wrpl+!`o<p2Y?0u6=(n%{(J}-h5&I-!%pnVs{_2WW9~z`(EaEUbxzg=lYm^x{"
    "d0^z_#Hbsko`L@Zdn0crcR2}Re`erBHjf;bKZ{SrjKgfhjV1L3!z_kx8r52tuOuNaz3T@%aGAAx8y1s*=)=U9_X-awIyYeGdpE<1R#jEVzv3@M$W"
    "Thl2Grp3TOvxO{+u24}fQ+0UbaMR#468Upxl{ax%~<thqysAjiEm()lT}Io9AbE0N9U_>5lA&v0j8K%Q|5`3wxm2p4jn1M%qN22igIjgy-g3ee#E"
    "qVJxw;nXBbkp;o!1wHKaU*C_%K?XfwSMsyymNtjWTnOSYu{gyRvv&pQ+@!&x6j8(ArV)}rH|q4JF-td_21ou+tb1-&lZFKOd7b?1J7nXwP~8U_c0"
    "X(48T-a{<S3e%qsyCYCi~q-5=XADwKJ5=Sa9|=DokBd7DxhxwevM59eM2lP3mi8c&xc8yMghq@1Ipa80#}KIsHpR7Un;oM29nYDyp_6W5i22x$n$"
    "W7lItH2(WQGNvCwr&?4tplFk#7^o5U_N6zSRE*BaVoRb>R40^bB>m1S>eS<chT=%paN#D3(bMSHf>UK)4l!+FTXsAiK8P<+%SGB9_wwv(1K%3F1T"
    "425QNFnbnAy)Uf8o6Pi_}6~Vj5MIBk+UQewF`(Wb5TXQ9Bsx+{XlcmZbiB<z4BVc^Y###WVO2Wc60RQq>{+?kffQ_O6vUh>U>4ij!2=%uY`X6=J%"
    "x>yHQ7^kegMEb-$5olHUR3Z&mbOdN|fBaC-=tQ)oa(Kh|z&N+E>}boUP`pwNqT10d{F1Kl^G3Mg4#*8D*F<xk+I3vqA1V(c|)zAJMTqlGQpNREw4"
    "g51S;q}jm&Erzwr9tpHp@#xcuVbWq}t7fy*O=EDZgu#i?Vg;1X1+{w{xlp<3(h1vrkT2%5(~bu8KL}M{tdnjgiqUF_0$&UoBc#s=7dVU2S}h`)Sm"
    "-&jSdH8_IlHoobXCY~E%cf$1qodjp5XufgE0rAK`qFjrYp~MikU;h!6=$;++#Efnx*j(^WsXIQHkaZ7dWnY7->_0Lq45^)!+Ym0nHlgPTUy96#q-"
    "N0t((9nfIfOniQSmyOkiizx-pgY>cki4sYYik8^gumChTER?-qmaaNHuy#4!es&grA4a`!%_UOs}eVzEu%dOE|3dk)#bhZnKpQi%3BZ-RN^h-#fe"
    "xRLT5FwWb6TQ*MYGZ`4-yMN#IIsNI@mUOtYIj+5o;;|`98hq7z(Rg<KB40e??8gu$t==9U9g<(gW~jk0wP0@@ZCHDMbC#hRn3gJ5&^!%hv0ODkao"
    "I31n}?_9H!4K6jgvryaNWJ0&ziwB6|7~nna*H<MN;FY-R8niPapx^E9xJ+BOxz&V$qz$UQy#hV_iXFHIp^pf9`v?NV(_PS#RzC*jzg{r4{+c$3uj"
    ";yG|1PkQXjUV`k%5M-_g&nMwzIJqQKE5JZ}F^yu!CPgOVyUl+dS^#<D;S69VVXLef;iQE)wcso#_)ES`>JugSA>DFY^r2I_NrNM828Y&P$mauWo0"
    "k=ScNEztF(oLxm)iAlhygFJSpvB+@{XpFbz5?56Tp_t1522=5)k(ywxk^;x@E>4l{m*Tr_G`25Lo841yp*X!XC)QsXdS_8Ss)lkbg$V7VOvoZAJs"
    "=y;amtJ0Mfa)QOgbIZn`kyu+K=l62he7nW+yvL`HouF~wXtF}OnZ5|~}jP$JgkUf~6*_$9_O9Z|ECf0qNr?GvX=L-A5`Ikr5v_s`rX6=E}e`-%V?"
    "Ebzzxlg9;fi{P5_B(++!M*(f(l8(~o6v4M9w4d%l)^i*?=!VAK>6Mm4**(6llB|iLVI06ZaD;KfZcWmn9~8Z8icb2X*1?o2<*q%_ZGy)971m=<^v"
    "MD)&NBB&8ytQ+z>zzGI(N3D6Z{8(2_^pmu0^5U_cOq6^M;wXaVF1KPf0IfW!&CT=79buGkt28xJ$VY^z&7B3)C^@tIc(mcS(l=v=?J26=&GMv-<|"
    "8G!uS(70rFVAVd%Q-TmQBV+_IxEL-$>Ieh2xpoa854MYsj2T7Pim{paTLBdBibo;naK@y9iy`!OO{t4O5)>Lh9tg-YgHvEYoNSWJFd(*rDwTvrNt"
    "6M}Esx2Ompd3p?gGh6m=dyO;Xtt`g#lD?DB!{qC~5Oj7`aQmRtbJDOu7@=SJ5&9k(&%GRA22^3P;|Es;>gBKLQ~=)y?~J-Adu}vP5i3fg&9)SGv?"
    "8M_&kq;#H>+J?a-_{)yCZB{*)ko|8352DHR7%!rjlO1pHm+&aPa%g-sN6DSh*B()O)ziUQ;7NTSPRt~UOwVU(K&A;CeJ<SLXEi7ZCn8pB$WyTfpG"
    "qFC?$l7Z#e^4wCW&Ly<0<@3usj=R50Ue6D`~m(&r~`R<AGr@PXIBAp^x2Hi!wHv*N`~B|+xlEo?5aLk?~&A1)jwDF@Lt>vB-7|WPDZx`0GfW3%st"
    "j<pYr&EMXzIUdr>V%^bQRhA#7b)?xwfe8F)+{Jm!AlZZc#ngyMw%g@pkUZS-3$gG+!83wEYQ6~_@4k4nd8+fL<YWq?np4RA7M<jL2|d9K61*8-H$"
    "Tiu)q@>TlHT~@k=S8n-H%SmFu=*u+5OX(Nanfh{xf3g|K$=IwP%9J`~ly<ywOSaUa;69u6HB?BWLPy6dx0G(P1hGgcnoAKBuCzhQ@?~o+Ksy*epR"
    "yf?48^Mqh1ag&CD#RMh)R_+lxOWGD>KbqrmXDk4kH{pFNH>ot_+-9>vAt5QSPAD_Is@Tc#_8{F4nsJ(*~gVsHJF`+YUrTv85`X`pS5)?=E)pZs%F"
    "Hzo=HGnbqrieQO?HVJlIHKjt<Q+?@QyPFAggIhqT%lisBWqe5FcWAvV82Ou&RN_t)(v2*99-{@(0wRLhun<QGAZN8>z%B+y2bB>N0eMmn1ZS&$;^"
    "h$$ptEns>AIW)b5f_ATe!kJT%?<_7DITwNPz3jmZWV2VBU^r7cNS!M$2aiTKaw=FD36_UvCkdpKUMDH;^W_KJ;Y$cOhoYgiX`Zd!YcEq>Ow2Gl()"
    "p$Pl9IH8AB+AsJKg4_u0nd2=TA8h|h|46z26Y`uDe*XprhdP0>ejA!RY9_nfsIkM!#uoIEOYszl+>NXJk}1KX15T#}Vr$Vd2srh1YEGRVBtXIr?G"
    "@5(NwwOj_RatqzC;a~7Ww16l@NIAAahw&4P|0dR4T&;4;hlSth)8nupb~0l7_Rx$+Ly3wT+og7JZd7hb$p5~{#66{wdMigy<nul;==Z*)36@#8C6"
    "^mLmQWBDR|rW`W@<LIb33zg%RMw5UP|^lS&*)Hva04050Yk7C~G;gj@Z`Z^fH;)MZWHqn^91WF08rEY$=bZhebZg3pOya)*jtHuN-T`^qk#FpWfX"
    "&=R!+4cb4)H$*@4tcBSYB&~&(W8OigH2&)Ql2qX7IuY9Vt@KB4wXK{R)@C3+m_E<F|-D-RKLg~xI3(_{okN;0?tDqUiW8JELpq^}@T`jkyjbvO+F"
    "8PFMmQGBIT(vAIqRCtk)@hfQ>^cy#+Lkn#>m(&q7}2ZzqG?6Z+MdqtjT_U*nUay=tw}niKGTEKi~yag<RDOO0Zap9eYukbCa_;ndSA$e4464eLkz"
    "qvA$EZU(2`hlgv|Z47l?K$L%q~OZ{?(tO7={`1B$@uz4<C~-Y@P@z*)CnL+Ep9lo@=z>;oF1nVFAdI?#UajEFj{KJ^N+nh}BcT`%0#CG`-H8}1~J"
    "@U_=z_2p_fxpw#zV%=Bh$W@M~5qg-5o!ej&8p)8;#a-lbKoi7|U!&Vpu1HYQW#6OQRL`n%OL>549Oyr?s@(F{3$KpU85}e<oZk^IMG0KVarV9ub#"
    "RU`vdG8Z`zHupA#*7#$X$Fer7jp_5*!H8(wE+Ir3DZ>O{BFOQwyL&288sgoDe;V2@nm;hUf6V!D8(AwGh;rTxQPQM3mqLS05p~iKZw}1}`^JQvY$"
    "4P9}x}{ha*%*H(DQ1=v3Rlz5eX@-cqN2&eaRw^NUuHbWJb29<AIM+FtTMKBN%w_CBlMQG^U!xjX;h8EA*!8^Dyi*-B9ZK_Q$)41>y1=<34Vr$;>g"
    "oJL6Ey&;?Z-<aD*vD`t5p%*0MoKsxsPE6kI|YkSjvmgqcz^LW7$|mr#DS*QLpZ&kP0$O>ZtcMt>wb&q1wAnI!J{h|BWh0QKJ_|S{Z6TrvT~vhoOV"
    "?3p5WDtEQ+v{bi+jD=z4%H1kd3`%q>Po_kz5_muCgE!=!xO3g`-V0N^4-$@T&Rx&|i$;m<=fa2Gkd*g`8lz&B${zJ>ac9h@z_e}qCFc`@%6a3u0w"
    "<_E0?+wdtZ|M4b2Ade2fwEI2u*_6lRtid_EJawHpxQPcH-37iEFZ0{x1Wvo-^(lFR51tTyTh`fLnud1TD$qX=yVwM(6(=~ET9%{x@(!#MQE|Cl{>"
    ")Xd{>Ad3-T54tc(E#|@@VYA<y)Qrd=t9RzO7Ym`HXh}H76<&!pjP%IjJ%(KJWY))DlN6_pe>%#JGC`nmVI$3&`%LQ+nl=7~~q4XrxtcnT9!q>8uR"
    "9pjtZ*@~2DBsNC|W=urr@R}FG6pf3X)0N1G8;>7MDK)5rba?3J$4}h(~vR=8x{SHJN9C|!kbs9k&>Lh&2u5t@|7Xgo~Dz`9q3t#RPT^A=!>&nILq"
    "6TEj-S~-I>EN~KMe~N)tm89s$9H1E1NXbF_eYdv^}$|T#BLb}aYvMwgJ<hVucPojD%ybJ68WpXS-FKOxO*8pN%KWjPX4e}s*obho;KYERqW%t05;"
    "m7vZqbi7UJXTnlv)bujr4CbrO|ZKF%I=O6z8+SVh5ELn#JUx#hoJ%E(qWrQ?d8jkPvd<(4w~nL2cSyym1fT%^q`1dKw}U1O*nV5PG`6VN~W@gdt_"
    "T-UgEuL9aTZUFK>>xi9`)=6sQWpcGK6Le**9>3|~yK;1Ikk57ua*LZRdPiWgO+JiuUJ@=`G+hnO)Wa&LqB{cU;6BmToss!{cHOm*)~v-NzxXqGoJ"
    "Z*BJ*Y{79FCzV&fzV=SmLJRB&bDch`%}}MQ3u4+uDl~Jym#LHGYtIk<IZM@e^thkH(?~GBUhz%1r$j9Y{^_#xC>y<){dXDHEMA>8n?i>fz$^wO@Q"
    "e-C9(9rrVR{r={wJ_-@vycsdb0V~t18jOB<u$x)1gWXwq#$tW}T7$;f%GLdrBP3xSSMpC+;jfxO0FKC~B^e23iP^aBvu>v|f-Or{SeISLei)__$Q"
    "RlEk(cixRp82^Sx5W<%zhKQPvv1eZXj}5k{U4y{n0tW{UMTC4`z<K|#LjcJdia%kGI~q2Vlc}ej-tn4`{=c1m8b(9Ei$til5xJ10dvG|xUqkM@zI"
    "Ey=MTrAK5oXsd<vpv;UzwS0bLE^*$|6ZB>W<*6OF-Qlyk5s0Sy@*nZ*t2(h|5&jewn&X%N>kTQX8)+ag^2HbTp=FZ=1V(3#QdxcIk47^TAaC+jmY"
    "aDV|upJ9W$Kac(dnuzWF6+Kf9aN#76?m{UsOGf73q8sunrNtAgKCRY4Pn02*TXYYkq>mF><ghVANJbgmg9AC@bjB%da@eBN%Z%&;LNB)HG}^quVv"
    "|=a`Xv1FI&>|7f+?1Q<EAz<3U5+l?-X`3;$2hw^gplgtouxdv3=s?={vr4pWx~jtc`<vboU#!edfbO>#?D=JNA7XG@vaG=@g@Pqoo7-%)eXHnMIQ"
    "}X_Gc-lQwDppS9&7of7LF4w|#?^W1>d+#gb&U`Xu*e~3?m2lVky26P%yNMw-nG(7}pb)t8ZHffVKX_Gc-lQwDpH=94ek#i~^IPB}LPUfnzUS6LIt"
    "?DDVTIN~L>2Q@Rt14j3_EkA?wMUy}@7@|ik-V;V^cM*G1}A?%lt15Fp2@}XS3Uj7=WfRAXm#<ino-#^A*_mR$<cYZDY>_50nWs)`qkxh59u6Sc<i"
    "OnX%$4mx_536Lmcz^{&%&j^Pcid4vU9L<=wdg+V4UN3dAyBeQW?-mYpn$SyeMng#inKbe2X**=rk)3Imor=#W)f5tx>c3AG#nhT1`JmXj1#>F#xA"
    "x5xr3zoSZ|ByvVYmvASv&QI!N9jP9)PzNd~Q1O(J!r<dhS!HEv2uq?;%aw3?fH2F$Ki?LWTlnt>6+xQh$H&X`(ZxeqxrK*M<4$^S(%inNs@$Tze4"
    "TWd1(sH$D!1_Gac~#Cr&xWZZLM+(lePeNNf7<)O0HFIq2akn_lyGi8Q#(=x6lM|E`o7~&AJ~He-vwfPs7aZ1R_K$ZmMTvxfJ{*=Ajcw``~Cfj6+Q"
    "}Fi+)fXRO218Y>`CHfKC2$FM)FS7H827T^vtcrw)57_P{uF4|ed%4L|)ymCvMe6vxcMy(_IFRlvjZKHyy+@g&)>jV<KxMu#7h%GDHWT9A9ui#dr%"
    "W)U!Xwt#+>6lCzwsO4F_^7Mbp4)_>XroOB&|EvW;Wf9{l#qiTC6Gl&17^ZNK$|XBkNcJL5eO)_(ANJ1R_QdvJ4#E5+XgD<OnLJc`Xhh<AQnQZm4$"
    "H&2-#TWmP*q71Tr{QxuyChp#FL&D!1HIg47?%;LFM_<pRJH_le<OQ{~gV%3gJh?(rAdim6p@F-5RZEzaWzpT(8DsFUlC7?p@tZh3aQ(n1wJbakV3"
    "DW{cNF7(PRs{0pTZQB)8m0K#Z(3T+g<&QOWnbs?}$d<`{NwD3h7E_{XT9AwZrS0WgXN~``wyv27=+>$ta|kOW{`V1$M)tC0b4$Y8c)&Q@=+Nu{Cz"
    ")M6U|`c18jus;7?UX$PRGo_oVy{yO+KUtmu~vm=duQu14Shv+$Z)#*=1LcMWdBlw0O2qc}>jkV46NpiMjYS{YOK5ni<<f{uYDFmZvN1U#U9X)PQK"
    "^mTE?e_#&C&OC5LYc)ZrgR3%oqMRDRGma@;9XE-I!t{%o0>TZOVOp`~(I<&ApQ(N4W2u0&Lf_!xDZS{h99jG~hm|mjg(^IvjEpF>0hcHXF^UH?O-"
    "N{?~$WMsl`#XjKeMcJf0Jn{fZ0!9ty-(s^uP^s{5;_y+Fhif$2bU|O(V9qogNUuSu8})eLFiFSN))lo;VbBasW!M+-jOxt#AMefd3P^T^u5^FeDP"
    "T7=ES9YF-@KIUqOp=#^y`BOx&8Wb%ql%vm~wbIYT03YNstTEFc^29QiYvZgQ*Hp07i9jR{flsyrGiYQW4}Yhn<4JS#@t-9$GW=!y0Tk@gW$!2B`M"
    "X@yB6anGDNzdIF{zOl^-?r!nO>=JDp^<<(i%u8SXOI(D5+<&_}LDkva`=;D-?_g1}w=XC0>c)rVQ;m@f?eEKk_3*(qPgoXO(4Uf*k^Su-T<Fg@=c"
    "AAGby|G_f8`nTz39h#Q(~R}onH-vivmrQ&%DQD^lu7XuaA2>A@nj~XgX>!AT4BgC_&+$zS&|x+JLSj_rj`j3tpj>PQyd1$}Q|AEP1qMRnkFNF>tO"
    "oSpqZakRyvaCj=<`w|XKN5Qr*nX$gc+ceG;>7*K%UM;uZcAX;A_iSWO(0b;Kd5EGZoT2yXHrw}dQl{gjxREk0lqZJFjrtU9wnE;A+SkT&P_iY3yb"
    "IPL~I><GP5-}(^`yd5cw3!hqo}+zVvfyip{9jQrpT;&kBARz5oE4}rl+zB+1dJ^hn<gCSzJ+DLKXh>!3Y~yUP=M3B+ynIBjK$@wNDc&-IU($PARc"
    "$H(DF-mMi|>@dFdTw;^BZ<aGiy0eRGBL$f8t7;(b5h!f*pjhJ1GYdG2ty8F+LttJla*X2B(5com~<%A*oYJL*UBGfgkE078$`A_%1Ko&^x%FY>yj"
    "g;^Cv!N{Hy%-9$?2l&sKv4dC2q1S!vw9zl%B1G$~GEXCdmowUpiPFw9GK6rgAWUL;OW|F3!4i7uxn@Og{saZ93KE`J0Eskl7sKne5PyMJz7638Vh"
    "VYX;sX3YP44(kGuVNv>@?ZsEwfXlJcI)+<ZQ=0=bwYg?Wq@~qPt*nugT<A4=h5-yb7NT&%s(=omAle2z83Jv!ZefY)-08?EMHTKWauU{(!~kV!8i"
    "+0;m!C0a6BWQOb~=1FBu@90cdcI2Q~r4}tcv>87LC5Z5oLAS{~F4ui@F2sDy?W_)&i3IUp36+?WMtd}P+wtBy{EQvsD{#PJ71BBLgq%7pbLT-Tu="
    "gqz@iIB*%xgO(4R@QGwAhJmS7)f@t^2}=zD2-T|@_sq>PL@)sdqf%>ko-h%y{e=;z^4I(tv(*fOB-6iI|~8Y8sN(x3ZM;I-Wvf17hd2(h>*KWMps"
    "Tny@Lyg@BQxuy|4Q>Y5kX8%DL3{{wqQ6WHDe~a-YnF<sSaFJe5VUtl+J&{%nj2KK^-FD5aRA5kzj)$)V1R;Pie)1$?=$-5Mmc;D@8h${NBy<P6XP"
    "8|bgxRefgM=qxiIcnc)g0wvt^NB>uqfV}3hLnVzJ<O@g7VXbltBR9@ekXGgr5|om&c_>Z=P>l+d+=>YP%nCg%6w`inifWmAPWIAab>35o8)IdG^5"
    "=<(EYaU%dnPIKM1yq>B;r*LIXd6Ffxh^Y6nV!HD_@g}^TLvDKO;p2y3fIja_LJ?6Yohf&riLNPS>x3mTp&-TL=}X8+@Y7v3~=tva5K^CdS9N%?od"
    "bikw&J9}kr|&axQ_#0nKUa;l%+!Y5m*a!W!vu%kbW;3w=Rkllf*2e8N{=(SK*ZuwjK0a2rBEzbz{mt*lRrCJWABO0C&NdcjiTgpo40z$3N()s!3-"
    "6WY__TLnbLhRw2)iRNlXexRgxrzB0rAJ2R9xEQ<B+#<n1208Smd-VN*Ni|2@NRbdP?GMc!oyYR7B>r#8!*b$mg{2Xu_u(&MOk!I-Dib2bCi95Jk-"
    "H0SDuUyq>_91c6q(}EDvITIU*MPr}{GLpy`{*#$0tyRYaZ+l#0qNhId4!JnyZ%Ajv>0w^X;CUh2oexc@=Z;)zQyfu6xdpnx1yI`~PZn`Y`yn4{Zo"
    "e^RJdLMylA>hf)gu$3+?MeV^k7w7ZQOdJUyTDj#=0=XB&D(qtX9d+AKU3B>8ugPFGTDb-1`fX%{kJr|yeKlmE^ol}MZpmromdZhKSiPuwi66grdD"
    "iq<9)w%TQ*x(VX4@4IwKh??hH~%wb?4}&vg$dl++qL~-f4>bq_}PdY;0VAn8?`^C*pkl70&=l{_)BhdNJ5HZ*-k_6uguWjbVI^_K^WZ2tzNB*2YR"
    "?IHybWrtXl2biI@L=Hn;Rx0(5^-=W9hQz>zRpI~u>^wo=4yVfhB#t01Gy(p)d(y+=cnlbU(!*SN4ou4M+*4vcIM_PkdoZz&4+qlit1J_#a!LM9|K"
    "U`Oy=^yIiAK|t)R-^xN`6`x|WofX34VSq28hi#VK8xgAqQyh!_;q7+&6nk?=+<`X^Y4_SC^#|v=+@|vkB~v7ymCwQpQ8o+lDjqX&<inpXE4I|{rp"
    "k=YtGB9v3+-mpIGq9E!fn}_I6_w5eLbqr-)(ZfP#Z!KXH!YfK_fGKnt)qaWb%JN1Q;yfXD)s$fCG3<`q<QB4lA!yId-92?BC6E)uMAOR%4S@;W17"
    "#%bjiKfmTd!ku_9krT7ZE!c|-*o;`f39H=lyJ$H`5V-kd)ufi)wR*ii<4=4Cu|*$hQli)bNO)z}<65DyPJ!ThK+Dkl)*Wak7A4}MB1R){^$oAsbQ"
    "APtVhrbI*Pw%=Z}H8sQulDeQ5W#uB|c6qNX@Nj`KAp^h1tHDT6N-{(^acJyo99XBkW;U$Z01TEGu>S1AyccT2}eT9^2-Zt;OA%nZ)*0cdSPj;M}e"
    "c4eXzfENc?c3<BR4h;B+E%RXp*wXMG0q)pnSP1>Zrn{7~uxN8IYxXFM{mcE8K<rx4J4j7%A4*&uugXsSB03ZjyOXPNjP~qV_13G<Th^Vd&5!E3;%"
    "M)8NX~XQuAcHkTRf~7aCP1y+j6NfvA>jsxpG?6r(VUnMNSxyYAbM|J<&iHN0ti9|`7(h>jS4|FnC=UgRpkU1l-nb7dP55!M@6$*0EK*e?5Q#U5P2"
    "5&9%AR}fq>XXynIBy*&9J5$TNc_e9-1UlFy2!g8C_FMv->95P*`lj4Rpxq7IcXRLAZi>^Q@SwsA3Bf>bh0gyD>pKprefH8N%tVJpVUM{x_Fcvn0M"
    "F~l^ORB%DZN3JP#5lDhU1IPmbd1e$949FB97?5uUL`A(4G>?oZ1u@p1+2nfIuN-UEGq6+x%EVa9KKAHuPsIW#?Ge&Ki<r)(XuP+FYI;<NlEJJ;cC"
    "=9VOi{l>DOlwe2anCDQ~T(+k^t8gwo@tS*Gsnns9fpRx(8vyj5?4)J<bH5R8>Jb^t=}E#CMZ^&oOb(6z<mp<Ti!W_06a;>M`nOQrM7`D1<QXH3>#"
    "cX4EZqwYaKMBVF8U66y-uHKV902F(Y~XsmKe2arM-tK8Ds$5AsHtK8B)xJ@ymhRQ8jALSY<x3pTwDUlAQO)u*Ok|}!{9cASf+@lbUm0OZ-g(za}@"
    "3L}B*&_;#m0PmqZf!MXLsV{=={5_Em0OCWOY>SPx1?Qi+ETd%cd@9ga!b}hg|^BqxPuC<m0Pk7DzsH@DcfYBt8z;#xjQPi6!86RRk<a#*xx#aTR7"
    "f2E4SF~ef^%LrH$XGAYauaX*nO+9viUAEw;OPTDb*!l=w%w0RTSPqL+nnK|s?ZUl(Z~1cc3P5hVV>!MU-CaEcf}VtinT8l;YRRA23aueQ%=)pQ=J"
    "UhD0b%QH>8Dn{_*_O)-7X+|)fTM#r!I1l;2h`#3PVLYaDO#y2xG{=j|86Nyv8(s5zj>Imy>VP4vJ3{lk_Cu}9ZH&(@3;yLa90N+J3A^9O6A|Qn)|"
    "6r~{*svApUV-}Ex6N}D1e$y4mzGcE|GkQc=`hC=U+FRt{C}Sg3uq*m3GtbN@<L*%j1S!O&VzBmX4@@I`9(;v3OgP2Hcrp@GE79Z)!k6cShBLVwHA"
    "!>6Ea9H=~X}D2FDej}VXAb`Y)U4C{IT2?(ep=GcV@kICOCU1{4BwT{j&y$;X5Ma*%wX4!|v(7WHT99)6Id_zePFu9I+#(QsAQJaM`md~awd#{d!>"
    "U7?Y2sA(wqt{n@>_}bgJe*x|8+V``j3rp>>o(M885FrIGzpyUO(`L7HbRR|yJ2RbMXViXk6=4;<MPIJ6x^}mE5=8+66Xh&KsizJrB7PUh}QZ_EJ>"
    "H5joCS5$D?w}Q@M%o4BAv3&Rg)vQ>&mw#&TE{g#tHM0Yz{i;+{-f3IpCzOSFY_lfm&iZa%!rul$5xciHG(@~^GQjemt+Mb=7==0@m_B~XffYz<VZ"
    "g5ownZiX!RdWqE&-f#ih%X*!_aY^{?mgB>|^if-&5)A-K2LNG9&!l!b5!jGnc7OoM;O%e#kZYsjPBO9uN>Q+63sfTKEU_hBh8`-cm3&Ip3bhc1d_"
    "_hSe-Ym4_RWL(VGjUF`e+tYI=lTXd-={)Jz5)&rVzV!8-f#ZPuY$R<F^Kk4o}(Je6`268C|&|N(NYP7M}?+xHhB9M0AKHlh6PrSz9imwDa~rDN5|"
    "6A$E~9y>al;0D235(1r}yE9{-8G)io}v<k?k(|I|7vpdP(L6f{8au*E%vKn1HfDG#V?ZC#1wD(Xd7sa<%bA(Rqseq<J3mY`R7edy)&?SD+9!OR0o"
    "q^NtY+LksHUoFcvzMgv6oZ9zOOYT4OL#7?6dkG>FjdNZSHFUQ0e$_o6$z9=fzIb;u?|*Z0!D>9kIQ>GDoJxdk=s$mBn2`lMN{%@FoKS5uTZtfSr8"
    "#a?v98A{E6~TV$kRcDgh&P83O~_!_~W>fhc0qf6kCqNog1;4SLkBFAI_w%KSmWfBl>xK}$%dw_j(+7+p%bekF>r*%*_`hB>C@_3^lINXJ=S==aqA"
    "c{b)iB`kG)oZOZD*{%VljW)f|?{@vX)XiNc2jQ5j$Jt>iYFV=%WREaJ>cF*VK5h+<lj@N%H!HPeHba4CHcMSlb1jxXWVefv+HS?#l2hFZl|~q{m+"
    "3|*HLuqr&6m-y(KdZe><aUyoR-FwvS0wE<kweu9EM-kuJ(UYvCVkmW0QPy3O!AjP}FWgpTX}us-2>xHK1ju+$X~8q_vCaf2Bm?4I_he!^bR<V$={"
    "saPRqQZPlNNbLm(!qKe};jD8s@pj^*6aW_0nE4LIuVI-E)#HR4}MWv4VYza|h<rd>^jXt}Phlh%EdPISr6MGVjbCuqc_%~HJ+iU0(+NZQo*OOzbI"
    "}3J?7oU?rg)<%L_o9I+3YHpl%jeOI0@_7-U4m(%WxHeNJv@;5u>%FPQawFUc}`o{3_zgIe4%1P0)0ikaiP0tS@e^`+?0d|$lpI!PT)d1-pR|K#r0"
    "TCzuZ(nPB0!Nl7;S`@l$iOn$hhFsFpVn()pnD+G0KSA;^{X#r5o{2&Ze~H{nt4;6SQ*HnUZ`mA_b@YKj4g!@ClwaEc$)WIt|>6LPVtp_jmNNPK!~"
    "eJM;s>cOH;B3cscJ?cOe1mw|B%~N5|61VtkU{nj;@CSlL+bL{x_+n42I)p_JAbqHe6j3T-=6qP<3ANs|?pnZ0TY>tp*GH%lvkgHA4R67hG$O%e@1"
    "y_&b{wY31RxtB1dR*|A{y-#Q$sKp0)gBta>Z)nf@7U-c=W<vRICS5!A<ZlB3`vE06%!M<YN(#|7kWjNQnj~#%aKYwHZPO#~xgwOikLW12wdq1=j~"
    "u{$6if=DMSPZL%gEJnk2OG|<?*Lilu2zh!_3L{LrWlhCNLl+B0NjD`YTb8i-*RvQk|h=ulUo(@P+U7S>@n6ycov`L$^Nt?7u`?a_G1NvMU4d}Eqq"
    "4lIq+N4d|q)pnSP1>YQ+N4d|q)nP-8(Knk&bE*DpLkIfi?)ogbxruHJPf!^H-vcfwr%^HKqOyqf7zmsdWFp9{?H!}WCc(T+uv^b<6*YFOm&-bo4V"
    "V)7R&}^t(SUDnOB`HDD@yTAP#=uV_VvVcpqDh&fS)EhAc*h@wbAO0O~fFWIW>XqK~yV-0r-!MzeF;8GYWup1x@9CZP8C^Eq1}TI%AYjT&xyNPSrJ"
    ">fBf-uT{_kP_#RY3Y}6B!b0R>ROr&(2$%qAs@;Im;Q^!bf$0Tca<>sY95A}RK<wC>MIkP%Cv?&@I;ZE2@5Wf7{?P5*ng&e<77&bHm%A8}FmR#AId"
    "xZVsoLM@T<WgeQi+iMidc8$ma5&;!$&bN9Y%i;FMz&<t%(Dua!Y+h1E=cbP`Pdq2QW}!B|PIm!GIaTQ^eu{eTo5t(}3U)-WT@N#`ya%L*HWdZF1`"
    "@?8rEie%<+agECuFdvYst=MDj~N>UxbS4D3tpk%;|iUFjPWU%6qlvOLBivcr|Kvwy^LRRg73R@mssL@#ogOpXPK7vVBIoJo-p0A~lRXcKXdfN%mF"
    "rZ`r5FP@Q+4EHZStvOz44B#SHNMm<A_HgRi?@tzfY6r?syf_Irutd<JzJnV>p`B|^7YmpW(h4;eBFpxl{h;A+Q;{1ZA~3%>xr!e!ua@&0YKkE_CW"
    "c_UM27l-Ln?&A$l}eVP8Z8=#2)@I~!nv$^pxSdav5vs)hqb_Zv%we2Cb^1H|sZ05bf@-gUyo0FOpJob&$<(2obK<@o^j)_8lt(#?+skj@<f6j+-r"
    "TcC6RP(ENgkqy|ystsvmKR7!w4A}px8U5OU(g8r_5FmLP<em>WXqXyO$<L;WCbB<pDF&RQX(vc<f@cf%M^&ZscRR52;Zzvek1m<B9$jI1=xxZUjW"
    "ne2dzR+GL4gwZwL}Y0Xe)DYdgo{Wy=|_W8p+)NwAV`oH2#ZzAGzyf$eXE|cHL1G&D1Owx`3EaZTAeWHvYI-s*0`~w75ll<JQ}-LVgx@%K}yN?Ye@"
    "A-w9iRoa)gm^~oIj`g!||0(>~e2tK9%&}6!WG!)|>Fra+9mEIoqFEKXX(Bo5z+pGzFCgd=7Q}<Gz>Qx5hwMtNM$!ne&RY_R6pd@Su5<jv~7kd50v"
    "+vY8z1e(i9N{|(sI12}c#Rjw-U&W;>j!*V{6ov7_S-9Ab&?2*k0Gk!-jaPTfzdk;;p|$q?i|AcP@>GasenpYOpRNh^`K3FS|eSMhg$jC7E+U-R2h"
    "JC;3Lo*Xh{K;F7T1_ShF;V#jCv16y+{FEK37|$H6JX;C^ZV(5ij(msPl3&|-l=oveZZhxGB9Z7PU(c0q?s98T?`8(lRvC$^gs`_m#EiCCc`wFIJz"
    "_P5!e?4kj0CPIPXw3F3%EcoQ4;>$sdteZRJ&HEuh&JZAfNIdTHB#wE~CT-FtZPF%f(k5-ve!VT8kYLg#ZPMD?{{iczMD+"
)
