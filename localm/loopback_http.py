# SPDX-License-Identifier: AGPL-3.0-or-later
"""Requests to this machine's own server and to peer instances on loopback."""

from __future__ import annotations

import requests

from localm.bindhost import is_this_machine


def direct(url: str) -> dict:
    """The keyword arguments a ``requests`` call to *url* needs to stay on this machine:
    ``proxies`` that turn every proxy of the environment and of the system's settings off
    when *url* leads to this machine (:func:`localm.bindhost.is_this_machine`), else none."""
    return {"proxies": {"http": None, "https": None, "all": None}} if is_this_machine(url) else {}


def local_request(method: str, url: str, *, timeout, **kwargs) -> requests.Response:
    """The one helper for requests to this machine's own server and to peer
    instances on loopback: ``requests`` with redirects off. A 3xx response is
    returned to the caller, never followed. Callers cannot pass
    ``allow_redirects``. An address of this machine is asked without a proxy
    (:func:`direct`)."""
    kwargs = {**direct(url), **kwargs, "allow_redirects": False}
    verb = method.upper()
    if verb == "GET":
        return requests.get(url, timeout=timeout, **kwargs)
    if verb == "POST":
        return requests.post(url, timeout=timeout, **kwargs)
    return requests.request(verb, url, timeout=timeout, **kwargs)
