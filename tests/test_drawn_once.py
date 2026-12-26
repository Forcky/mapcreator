"""The shared textures and trees kept between builds (`pipeline.drawn_once`)."""

import dataclasses
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from mapcreator import config
from mapcreator.core import treefx
from mapcreator.pipeline import drawn_once


@pytest.fixture
def settings(tmp_path):
    return dataclasses.replace(config.load(), cache_dir=tmp_path / "cache", work_dir=tmp_path / "work")


class Draw:
    """Counts its calls."""

    def __init__(self, data=b"texture"):
        self.data, self.calls = data, 0

    def __call__(self):
        self.calls += 1
        return self.data


def _folder(settings):
    return settings.cache_dir / drawn_once.FOLDER


def test_drawn_once_then_read(settings):
    draw = Draw()
    assert [drawn_once.kept(settings, "a.dds", draw) for _ in range(3)] == [b"texture"] * 3
    assert draw.calls == 1
    assert drawn_once.kept(settings, "b.dds", Draw(b"another")) == b"another"  # its own name, its own file


def test_without_settings_nothing_is_kept():
    draw = Draw()
    assert [drawn_once.kept(None, "a.dds", draw) for _ in range(2)] == [b"texture"] * 2
    assert draw.calls == 2


@pytest.mark.parametrize("harm", [lambda b: b[:-1], lambda b: b"", lambda b: b[:-1] + b"?", lambda b: b[:10]])
def test_a_damaged_file_is_drawn_again(settings, harm, caplog):
    draw = Draw()
    drawn_once.kept(settings, "a.dds", draw)
    (path,) = _folder(settings).rglob("a.dds")
    path.write_bytes(harm(path.read_bytes()))
    with caplog.at_level(logging.WARNING):
        assert drawn_once.kept(settings, "a.dds", draw) == b"texture"
    assert draw.calls == 2 and "damaged" in caplog.text
    assert drawn_once.kept(settings, "a.dds", draw) == b"texture"
    assert draw.calls == 2  # and mended


def test_a_cache_that_cannot_be_written_costs_only_time(settings, monkeypatch, caplog):
    def full(*_a, **_k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(drawn_once.cache, "write_bytes", full)
    draw = Draw()
    with caplog.at_level(logging.WARNING):
        assert [drawn_once.kept(settings, "a.dds", draw) for _ in range(2)] == [b"texture"] * 2
    assert draw.calls == 2 and "No space left" in caplog.text


def test_new_code_draws_again_and_only_the_newest_folders_stay(settings, monkeypatch):
    draw = Draw()
    for k, version in enumerate(["v1", "v2", "v3", "v4"]):
        monkeypatch.setattr(drawn_once, "_version", lambda version=version: version)
        drawn_once.kept(settings, "a.dds", draw)
        os.utime(_folder(settings) / version, (k, k))
    assert draw.calls == 4
    assert {p.name for p in _folder(settings).iterdir()} == {"v3", "v4"}


def test_builds_side_by_side_share_it_safely(settings):
    names = [f"{k}.dds" for k in range(4)] * 8
    start = threading.Barrier(8)

    def build(mine):
        start.wait()
        return [drawn_once.kept(settings, n, lambda n=n: n.encode() * 100_000) == n.encode() * 100_000 for n in mine]

    with ThreadPoolExecutor(8) as ex:
        assert all(all(r) for r in ex.map(build, [names] * 8))
    left = sorted(p.name for p in _folder(settings).rglob("*") if p.is_file())
    assert left == sorted(set(names))  # and no half-written file


def test_the_version_follows_the_code_and_the_libraries(monkeypatch):
    def version(code, library):
        monkeypatch.setattr(drawn_once.buildinfo, "version", lambda: code)
        monkeypatch.setattr(drawn_once, "installed", lambda name: library)
        return drawn_once._version.__wrapped__()

    assert version("a", "1") == version("a", "1")
    assert len({version("a", "1"), version("b", "1"), version("a", "2")}) == 3


@pytest.mark.parametrize("name, own", [("euc_tall_rough", dict), ("orchard_tree", dict),
                                       (treefx.TREE_FERN, treefx.fern_textures),
                                       (treefx.HEATH_SHRUB, treefx.shrub_textures),
                                       ("palm_feather", treefx.street_textures)])
def test_a_kept_tree_is_the_model_itself(settings, name, own):
    model = treefx.model(name)
    want = treefx.model_bin(model, treefx.texture_files() | own())
    for _ in range(2):  # drawn, then read back
        got = drawn_once.tree(settings, name)
        assert (got.name, got.box, got.trunk_radius) == (name, tuple(model.box), treefx.trunk_radius(model))
        assert got.data == want
