"""scripts/fetch_lidar.py: ordered LiDAR tiles are checked before they're laid out. No live service is used."""

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from mapcreator.providers.lidar_surveys import SURVEYS
from mapcreator.providers.nsw import lidar_1m

SCRIPT = Path(__file__).parents[1] / "scripts" / "fetch_lidar.py"
spec = importlib.util.spec_from_file_location("fetch_lidar", SCRIPT)
fetch_lidar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch_lidar)

TILE = "Bathurst_202302_LID1_AHD_1m_1km_55_7366294.tif"


def make_zip(path: Path, files: dict[str, bytes], day=(2026, 12, 26)) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(zipfile.ZipInfo(name, (*day, 9, 0, 0)), data)
    return path


def order(archive: Path, tmp_path: Path, surveys=("Bathurst_202302",)) -> dict:
    files, _ = fetch_lidar.unpack(archive, list(surveys), tmp_path / "measure")
    return {"place": "here", "job": 1, "bytes": archive.stat().st_size, "surveys": list(surveys), "files": len(files),
            "sha256": fetch_lidar.digest_of(files)}


@pytest.fixture
def source(tmp_path):
    return make_zip(tmp_path / "source.zip", {
        f"NSW/DEM/1 Metre/{TILE}": b"heights" * 1000, "NSW/metadata/Specs.pdf": b"not wanted",
        "NSW/metadata/55/Bathurst_202302_55_Elevation_Metadata.html": b"licence",
        "NSW/Elsewhere_2020_1.tif": b"not wanted"})


def test_tiles_are_checked_laid_out_and_not_fetched_twice(tmp_path, source, monkeypatch):
    root, job = tmp_path / "out", order(source, tmp_path)
    monkeypatch.setattr(fetch_lidar, "download", lambda url, to, size: to.write_bytes(source.read_bytes()))
    assert fetch_lidar.fetch(root, [job], extracted=True) == []
    assert sorted(p.name for p in (root / "Bathurst_202302").iterdir()) == [
        "Bathurst_202302_55_Elevation_Metadata.html", TILE, "source.json"]
    assert json.loads((root / "Bathurst_202302/source.json").read_text()) == {"extracted": "2026-12-26"}
    assert sorted(p.name for p in root.iterdir()) == ["Bathurst_202302", "fetched.json"]  # no zip left behind
    monkeypatch.setattr(fetch_lidar, "download", lambda *a: pytest.fail("fetched twice"))
    assert fetch_lidar.fetch(root, [job], extracted=True) == []


def test_changed_tiles_are_refused(tmp_path, source):
    job = order(source, tmp_path)
    zips = tmp_path / "zips"
    zips.mkdir()
    make_zip(zips / "a.zip", {f"x/{TILE}": b"other heights"})
    wrong = fetch_lidar.fetch(tmp_path / "out", [job], zips=zips)
    assert len(wrong) == 1 and wrong[0].startswith("here: ")
    assert not (tmp_path / "out/Bathurst_202302").exists()
    assert (zips / "a.zip").exists()  # someone's own copy is never deleted


def test_a_later_order_of_the_same_box_passes(tmp_path, source):
    """Its zip has another name, date and size; its tiles are the same."""
    job = order(source, tmp_path)
    zips = tmp_path / "zips"
    zips.mkdir()
    (zips / "0_damaged.zip").write_bytes(b"not a zip")
    with zipfile.ZipFile(source) as z:
        make_zip(zips / "DATA_2.zip", {"y/" + n.rsplit("/", 1)[1]: z.read(n) for n in z.namelist()}, day=(2027, 1, 5))
    assert fetch_lidar.fetch(tmp_path / "out", [job], zips=zips, extracted=True) == []
    assert json.loads((tmp_path / "out/Bathurst_202302/source.json").read_text()) == {"extracted": "2027-01-05"}


def test_names_in_a_zip_cannot_leave_the_folder(tmp_path):
    archive = make_zip(tmp_path / "bad.zip", {f"../../{TILE}": b"x", "/etc/Bathurst_202302_a.tif": b"y"})
    files, _ = fetch_lidar.unpack(archive, ["Bathurst_202302"], tmp_path / "into")
    assert {p.parent for p in tmp_path.rglob("*.tif")} == {tmp_path / "into/Bathurst_202302"} and len(files) == 2


def test_an_unfinished_download_is_carried_on(tmp_path, monkeypatch):
    data, asked = bytes(range(200)), []

    class Reply:
        status = 206

        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, _n=-1):
            out, self.body = self.body, b""
            return out

    def urlopen(ask, timeout):
        start = int(ask.headers["Range"][6:-1])
        asked.append(start)
        return Reply(data[start:start + 120])

    monkeypatch.setattr(fetch_lidar.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(fetch_lidar.time, "sleep", lambda s: None)
    fetch_lidar.download("https://example.invalid/a.zip", tmp_path / "a", len(data))
    assert (tmp_path / "a").read_bytes() == data and asked == [0, 120]


def test_a_link_that_has_gone_says_what_to_do(tmp_path, monkeypatch):
    def urlopen(ask, timeout):
        raise fetch_lidar.urllib.error.HTTPError(ask.full_url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(fetch_lidar.urllib.request, "urlopen", urlopen)
    with pytest.raises(fetch_lidar.Bad, match="new order"):
        fetch_lidar.download("https://example.invalid/a.zip", tmp_path / "a", 5)


def test_the_orders_hold_every_survey_builds_read():
    orders = json.loads(fetch_lidar.ORDERS.read_text())
    assert {s for o in orders["nsw"] for s in o["surveys"]} == {s.folder for s in lidar_1m.SURVEYS}
    assert {s for o in orders["surveys"] for s in o["surveys"]} == {s.folder for s in SURVEYS}
