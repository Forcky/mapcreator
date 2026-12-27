"""Telling a site this machine isn't allowed to reach from one that didn't answer.

A build machine can sit behind a proxy that lets it reach only the sites on a list. For any other site the proxy
answers "403 Forbidden" at once, and does so however often it's asked, so a provider that waits and asks again only
holds up the build: about half of a 75 s one on 27 Dec 2026, before New South Wales's site was on the list. A proxy that
couldn't get through answers with something else (502, 503, 504), and that is worth another try.
"""

from __future__ import annotations


def by_proxy(error: BaseException) -> bool:
    """Whether the proxy refused to connect to the site at all, so there's no use in asking again."""
    import httpx

    return isinstance(error, httpx.ProxyError) and str(error).startswith("403")
