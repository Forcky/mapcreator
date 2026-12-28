"""How green the grass is in midsummer across Australia, from SILO's rainfall, evaporation and temperature grids
(CC BY 4.0): the colour of the verges and paddocks beside the road (`core.grass`, `core.landcover`).

Midsummer (January and February) because that's the date the game gives a track unless the player sets another, and the
season the trees are drawn in. South-western Australia, South Australia and western Victoria are straw by then; the
ranges and coast of New South Wales, Queensland's coast and western Tasmania are green; and Canberra, Hobart and
Victoria's surf coast are between. Where the climate is dry, the arid group (B) of the Koppen-Geiger classification, the
grass is straw for most of the year. The tropical savanna has its own rule (`core.savanna`).

`scripts/make_dry_country.py` has the rules, their sources and how they were checked against satellite pictures, and
writes the table below: two bits for each 0.05 degree cell. A build needs nothing else, so none fetches SILO.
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


@lru_cache(maxsize=1)
def _grid() -> np.ndarray:
    bits = np.frombuffer(zlib.decompress(base64.b85decode("".join(_TABLE))), np.uint8).reshape(2, -1)
    low, high = np.unpackbits(bits, axis=1, count=ROWS * COLS).reshape(2, ROWS, COLS)
    return low + 2 * high


def summer_grass(lon: float, lat: float) -> int:
    """The grass in midsummer at a place: GREEN, FADING, STRAW, or DRY in a dry climate, where it's straw for most of the
    year. GREEN off the grid (the open sea, and anywhere outside Australia)."""
    row, col = int((NORTH - lat) // CELL), int((lon - WEST) // CELL)
    return int(_grid()[row, col]) if 0 <= row < ROWS and 0 <= col < COLS else GREEN


def is_dry(lon: float, lat: float) -> bool:
    """Whether a place's climate is arid or semi-arid."""
    return summer_grass(lon, lat) == DRY


# -- the table (`scripts/make_dry_country.py`)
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
