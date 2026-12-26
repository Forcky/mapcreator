"""Reading a large GeoJSON file as it downloads, for the operator's mirror jobs."""

from __future__ import annotations

import codecs
import json
import re
from collections.abc import Iterable, Iterator


def features(chunks: Iterable[bytes], what: str = "the GeoJSON file") -> Iterator[dict]:
    """A GeoJSON FeatureCollection's features one at a time from its bytes, so a file of hundreds of megabytes is never
    held whole. Raises ValueError where the file (`what`, in the message) ends before its list of features does (a
    download cut short)."""
    decode, parse = codecs.getincrementaldecoder("utf-8-sig")().decode, json.JSONDecoder().raw_decode
    buf, started = "", False
    for chunk in chunks:
        buf += decode(chunk)
        if not started:
            m = re.search(r'"features"\s*:\s*\[', buf)
            if m is None:
                continue
            buf, started = buf[m.end():], True
        at = 0
        while True:
            m = re.compile(r"[\s,]*").match(buf, at)
            at = m.end()
            if buf[at:at + 1] == "]":
                return
            try:
                f, at = parse(buf, at)
            except ValueError:
                break  # the rest of this feature is in the next chunk
            yield f
        buf = buf[at:]
    raise ValueError(f"{what}: the file ends before its features do")
