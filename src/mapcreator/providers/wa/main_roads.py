"""Main Roads Western Australia's open road asset data: its speed limits, signs, kerbs, rail crossings and structures,
each a dataset in the WA data catalogue, CC BY 4.0 (`providers.wa.speed_zones` and the others say which each reads).
This downloads one for the operator's mirror jobs; no build fetches it.

**Where a file comes from** (`download`): the dataset's record in the catalogue names its page on Main Roads' open data
portal, and the portal's download is a GeoJSON file of the whole dataset, in longitude and latitude, from ArcGIS Hub.
The map service behind the portal (gisservices.mainroads.wa.gov.au) turns some networks' requests away, so it isn't used.
A record whose licence is no longer CC BY 4.0 is refused.

Main Roads' notice with each dataset says it's for information only and may be out of date, and that the sign beside the
road is the only enforceable speed limit.
"""

from __future__ import annotations

import re
from collections.abc import Iterator

from mapcreator.providers import geojson
from mapcreator.providers.base import Attribution

CATALOGUE = "https://catalogue.data.wa.gov.au/"
RECORD = f"{CATALOGUE}api/3/action/package_show"
PORTAL = "https://portal-mainroads.opendata.arcgis.com/datasets/"
HUB = "https://hub.arcgis.com/api/v3/datasets/"
LICENCE = "CC BY 4.0"
LICENCE_URL = "https://creativecommons.org/licenses/by/4.0/"
LICENCE_TITLE = "Creative Commons Attribution 4.0"  # as the catalogue's records give it


def attribution(dataset: str, note: str = "") -> Attribution:
    """The credit for one dataset. Its licence notice names the Commissioner of Main Roads as its creator and owner."""
    return Attribution(dataset=f'"{dataset}" from Main Roads Western Australia',
                       holder="© Commissioner of Main Roads, Western Australia (creator and owner of the data)",
                       licence=LICENCE, licence_url=LICENCE_URL, note=note)


def page(name: str) -> str:
    """The dataset's page in the catalogue."""
    return f"{CATALOGUE}dataset/{name}"


def file_address(record: dict) -> tuple[str, str | None]:
    """The dataset's GeoJSON file from its record in the catalogue, and the day it was last updated (ISO) or None."""
    r = record.get("result") or {}
    if r.get("license_title") != LICENCE_TITLE:
        raise ValueError(f"Main Roads' {r.get('name')}: licence {r.get('license_title')!r}, not {LICENCE_TITLE!r}")
    m = re.fullmatch(re.escape(PORTAL) + r"([0-9a-f]{32}_\d+)/?", str(r.get("data_homepage") or ""))
    if m is None:
        raise ValueError(f"Main Roads' {r.get('name')}: the record names no dataset on its portal")
    return (f"{HUB}{m.group(1)}/downloads/data?format=geojson&spatialRefId=4326&where=1%3D1",
            str(r.get("last_updated_on") or "")[:10] or None)


def download(name: str, user_agent: str = "mapcreator mirror", client=None) -> tuple[str | None, Iterator[dict]]:
    """The day the catalogue's dataset `name` was last updated (or None), and its features as they arrive."""
    import httpx

    client = client or httpx.Client(timeout=120.0, headers={"User-Agent": user_agent}, follow_redirects=True)
    url, modified = file_address(client.get(RECORD, params={"id": name}).raise_for_status().json())

    def features():
        with client.stream("GET", url) as r:
            r.raise_for_status()
            if r.status_code != 200:  # 202: the portal is still preparing the file
                raise RuntimeError(f"Main Roads' {name}: the file isn't ready (HTTP {r.status_code}); try again later")
            yield from geojson.features(r.iter_bytes(1 << 20), f"Main Roads' {name}")

    return modified, features()
