"""Layout of a track's work folder. Every stage writes under its own subfolder."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mapcreator.job import Job


class Arrays(Mapping):
    """A `.npz` file's arrays by name. What `np.load` gives reads and unzips an array again each time it's asked for,
    and a stage asks for the road's hundreds of times; here the file is read once. Each asking still gets an array of
    its own, so changing one changes no other."""

    def __init__(self, path: Path):
        with np.load(path) as f:
            self._held = {k: f[k] for k in f.files}

    def __getitem__(self, name: str) -> np.ndarray:
        return self._held[name].copy(order="K")

    def __contains__(self, name: object) -> bool:
        return name in self._held

    def __iter__(self) -> Iterator[str]:
        return iter(self._held)

    def __len__(self) -> int:
        return len(self._held)


@dataclass(frozen=True)
class WorkDir:
    root: Path

    @classmethod
    def for_job(cls, base: Path, job: Job) -> "WorkDir":
        return cls(base / job.track_id)

    def stage(self, name: str) -> Path:
        p = self.root / name
        p.mkdir(parents=True, exist_ok=True)
        return p

    def write_json(self, stage: str, name: str, data) -> Path:
        path = self.stage(stage) / name
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return path

    def arrays(self, stage: str, name: str) -> Arrays:
        return Arrays(self.root / stage / name)

    def read_json(self, stage: str, name: str):
        return json.loads((self.root / stage / name).read_text(encoding="utf-8"))
