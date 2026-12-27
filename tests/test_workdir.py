"""A stage's arrays read once (`pipeline.workdir.Arrays`)."""

import numpy as np
import pytest

from mapcreator.pipeline.workdir import WorkDir


def test_the_arrays_are_those_numpy_loads_and_each_asking_gets_its_own(tmp_path):
    work = WorkDir(tmp_path)
    kept = {"s": np.arange(5.0), "xy": np.asfortranarray(np.arange(6.0).reshape(3, 2)), "at": np.array(2.5),
            "style": np.array([1, 0, 2], dtype=np.int8)}
    path = work.stage("02_profile") / "centreline.npz"
    np.savez_compressed(path, **kept)
    c = work.arrays("02_profile", "centreline.npz")
    path.unlink()  # read once, and closed
    with pytest.raises(KeyError):
        c["z"]
    assert "s" in c and "z" not in c and c.get("z") is None and list(c) == list(kept) and len(c) == 4
    for name, want in kept.items():
        got = c[name]
        assert got.dtype == want.dtype and np.array_equal(got, want)
        assert got.flags.f_contiguous == want.flags.f_contiguous
    c["s"][:] = 0.0
    assert (c["s"] == kept["s"]).all()
