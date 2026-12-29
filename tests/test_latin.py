"""Road names in letters the signs can be drawn in (`core.latin`)."""

import pytest

from mapcreator.core import latin, lettering
from mapcreator.regions import cyprus


@pytest.mark.parametrize("name, spelt", [
    ("Λεωφόρος Ευαγόρου", "Leoforos Evagorou"), ("Γρηγόρη Αυξεντίου", "Grigori Afxentiou"), ("Αγγέλου", "Angelou"),
    ("Μπουμπουλίνας", "Boumpoulinas"), ("Καραϊσκάκη", "Karaiskaki"), ("Χαραλάμπους 12", "Charalampous 12"),
    ("ΘΗΣΕΩΣ", "THISEOS"), ("Ψαρών", "Psaron"), ("Λεοντίου Α΄", "Leontiou A'")])
def test_greek_is_spelt_as_signs_there_spell_it(name, spelt):
    assert latin.greek(name) == spelt


def test_the_maps_own_latin_name_comes_first():
    assert latin.name({"name": "Μακαρίου Γ΄", "int_name": "Makariou III", "name:en": "Makarios III Avenue"}) == "Makariou III"
    assert latin.name({"name": "Αθηνών", "name:en": "Athens Street"}) == "Athens Street"
    assert latin.name({"name": "Αθηνών", "int_name": "Αθηνών"}) == "Athinon"
    assert latin.name({"name": "Rue de l’Évêché", "int_name": "Bishop Street"}) == "Rue de l’Évêché"
    assert latin.name({"name": "東京"}) == "東京"  # nothing to spell it by


def test_every_letter_that_stays_is_in_the_sign_font():
    font = lettering.font(40)
    missing = font.getmask("\uffff").getbbox(), bytes(font.getmask("\uffff"))
    for name in ("Straße Zürich Đurđevac Łódź Ærø Šiška Çağ Nõmme ’", "Садовая"):
        assert latin.name({"name": name}) == name
        assert all((font.getmask(c).getbbox(), bytes(font.getmask(c))) != missing for c in name if c != " ")


def test_roads_are_read_with_names_a_sign_can_have():
    data = {"elements": [{"type": "node", "id": 1}, {"type": "way", "id": 2, "tags": {"highway": "residential", "name": "Αθηνών"}},
                         {"type": "way", "id": 3, "tags": {"highway": "residential"}}]}
    read = cyprus.CYPRUS.read(data)["elements"]
    assert read[1]["tags"]["name"] == "Athinon" and "name" not in read[2]["tags"] and read[0] == {"type": "node", "id": 1}
    plain = {"elements": data["elements"][::2]}
    assert latin.names(plain) is plain
