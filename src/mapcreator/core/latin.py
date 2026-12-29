"""Road names in letters the signs can be drawn in.

A road's name goes on its street sign (`core.signals`), in the track's title and in its guide. The sign font (`core.lettering`)
has the Latin letters of every European language, and Cyrillic, but no Greek and nothing from further east. Where a name has
such letters in it, OpenStreetMap nearly always has it in Latin ones too (all but 5% of Cyprus's), much as the signs there
are in both. A Greek name with no other is spelt out by Greece's own standard for signs and passports, ELOT 743.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping

_OTHER = re.compile(r"[^\u0000-\u024f\u0400-\u04ff\u1e00-\u1eff\u2000-\u206f\u2116]")  # any letter the font hasn't got
_GREEK = re.compile(r"[\u0370-\u03ff\u1f00-\u1fff]")
KEYS = ("int_name", "name:en", "name:el-Latn", "name:ja-Latn", "name:ja_rm")  # the signs' own letters, then an English name

_LETTERS = dict(zip("αβγδεζηθικλμνξοπρσςτυφχψω",
                    "a v g d e z i th i k l m n x o p r s s t y f ch ps o".split())) | {"\u0384": "'"}  # Α΄, the first
_PAIRS = {"αι": "ai", "ει": "ei", "οι": "oi", "ου": "ou", "υι": "yi", "γγ": "ng", "γξ": "nx", "γχ": "nch"}
_UPSILON = {"αυ": "a", "ευ": "e", "ηυ": "i"}  # and v, or f before one of these or at the end of a word
_VOICELESS = "θκξπσςτφχψ"


def names(data: dict) -> dict:
    """An answer of OpenStreetMap's (`providers.osm.roads`), its ways' names in letters the signs can be drawn in."""
    if not any(_OTHER.search((e.get("tags") or {}).get("name", "")) for e in data["elements"]):
        return data
    return {**data, "elements": [{**e, "tags": {**e["tags"], "name": name(e["tags"])}} if "name" in (e.get("tags") or {}) else e
                                 for e in data["elements"]]}


def name(tags: Mapping[str, str]) -> str:
    own = tags["name"]
    if not _OTHER.search(own):
        return own
    said = next((tags[k] for k in KEYS if tags.get(k) and not _OTHER.search(tags[k])), None)
    return said or (greek(own) if _GREEK.search(own) else own)


def greek(text: str) -> str:
    """Greek in Latin letters, as ELOT 743 spells it: "Λεωφόρος Ευαγόρου" is "Leoforos Evagorou"."""
    return re.sub(r"[\u0370-\u03ff\u1f00-\u1fff]+", lambda m: _word(m[0]), text)


def _word(word: str) -> str:
    # Each letter without its accent, and whether it has two dots over it, which keep it apart from the one before.
    parts = [unicodedata.normalize("NFD", c) for c in word]
    low, apart = "".join(p[0].lower() for p in parts), ["\u0308" in p for p in parts]
    # An accent on the first of two vowels keeps them apart too: "Μάιος" is "Maios" either way, but "άυλος" is "aylos".
    apart = [a or (i > 0 and "\u0301" in parts[i - 1] and low[i] in "ιυ") for i, a in enumerate(apart)]
    out, i, capitals = [], 0, len(word) > 1 and word == word.upper()
    while i < len(low):
        two = low[i:i + 2] if i + 1 < len(low) and not apart[i + 1] else ""
        if two == "μπ":
            to, n = "b" if i == 0 or i + 2 == len(low) else "mp", 2
        elif two in _UPSILON:
            to, n = _UPSILON[two] + ("f" if i + 2 == len(low) or low[i + 2] in _VOICELESS else "v"), 2
        elif two in _PAIRS:
            to, n = _PAIRS[two], 2
        else:
            to, n = _LETTERS.get(low[i], word[i]), 1
        out.append(to.upper() if capitals else to[:1].upper() + to[1:] if word[i] != low[i] and parts[i][0].isupper() else to)
        i += n
    return "".join(out)
