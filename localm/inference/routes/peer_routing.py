# SPDX-License-Identifier: AGPL-3.0-or-later
"""Cross-instance model routing: discover a live peer that already has a
model loaded, and let the caller accept or clear a route to it. See
``localm.peer_routing`` for the state and forwarding this wraps, and
``routes/chat.py`` for where an accepted route is actually used.
"""

from __future__ import annotations

import requests
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel

import localm.inference.http_server as _hs
from localm import scopes
from localm.inference._threadpool_timeout import ThreadCallTimeout, run_in_threadpool_bounded

# Budget for run_in_threadpool_bounded() below. A peer lookup reads the
# listening ports in localm's range and then runs a /whoami probe per
# candidate at gpu_registry.list_gpu_peers' own 0.7s timeout, and a status
# probe that waits up to gpu_registry.VERIFIED_STATUS_TIMEOUT_S, so this sits
# well above the worst case for a realistic number of local instances.
_PEER_LOOKUP_TIMEOUT_S = 20.0


class PeerRouteAccept(BaseModel):
    """Body of ``POST /v1/models/{model_id}/peer-route`` - a JSON body, not
    query parameters, because ``api_key`` is a real credential and query
    strings end up in access logs. ``api_key`` is empty for a peer in open
    mode, which has no key."""
    instance_id: str
    api_key: str = ""


def _requires_key(peer: dict) -> bool:
    """Whether *peer* needs its own API key: False only when it answers an
    unauthenticated request, i.e. it is in open mode. Unreachable or refusing
    counts as needing one."""
    from localm import peer_routing
    try:
        peer_routing.verify_peer_credential(peer, None)
    except (peer_routing.PeerCredentialError, requests.RequestException):
        return True
    return False


def _resolve_requested_name(model_id: str) -> str:
    """Same resolution ``get_engine`` applies at the top of its own body: an
    empty or ``"localm"`` name resolves via ``_resolve_unnamed_model_name``."""
    name = (model_id or "").strip()
    if not name or name == "localm":
        name = _hs._resolve_unnamed_model_name() or ""
    return name


def register(app: FastAPI, ctx) -> None:
    require_scope = _hs.require_scope

    @app.get("/v1/models/{model_id}/peer-offer",
             dependencies=[Depends(require_scope(scopes.MODELS_READ))])
    async def peer_offer(model_id: str, request: Request):
        """Whether a live sibling instance already has this model loaded. If so,
        returns enough about that instance (never a credential; its project
        folder only to the local operator) for a client to
        offer routing to the user."""
        from localm import peer_routing
        from localm.config import load_registry
        name = _resolve_requested_name(model_id)
        if not name:
            return {"available": False, "peer": None}
        self_id = (_hs._gpu_coord or {}).get("instance_id") if _hs._gpu_coord else None

        def _lookup():
            registry = load_registry()
            canonical, aliases = peer_routing.registry_name_and_aliases(registry, name)
            peer = peer_routing.find_offer(
                canonical, aliases, exclude_self_id=self_id,
                identity=peer_routing.local_identity(registry, canonical))
            if peer is None:
                return None, None
            return peer, _requires_key(peer)

        try:
            peer, requires_key = await run_in_threadpool_bounded(
                _lookup, timeout=_PEER_LOOKUP_TIMEOUT_S)
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Looking for a peer with '{name}' loaded timed out: {e}") from e
        if peer is None:
            return {"available": False, "peer": None}
        operator = _hs.caller_is_operator(request)
        return {"available": True, "peer": {
            "instance_id": peer.get("instance_id"),
            "host": peer.get("host"),
            "port": peer.get("port"),
            "scheme": peer.get("scheme") or "http",
            "model": peer.get("matched_model") or peer.get("model"),
            "root_dir": (peer.get("root_dir") if operator and isinstance(peer.get("root_dir"), str)
                         else None),
            "requires_key": requires_key,
        }}

    @app.post("/v1/models/{model_id}/peer-route",
              dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def accept_peer_route(model_id: str, body: PeerRouteAccept):
        """Accept a peer offer: check that the named peer is still live and still
        advertises a matching model, then store the route. The offer the client
        saw is not trusted; the peer is checked again."""
        from localm import peer_routing
        from localm.config import load_registry
        name = _resolve_requested_name(model_id)
        if not name:
            raise HTTPException(400, "No model specified or configured to route")
        instance_id = body.instance_id
        api_key = body.api_key.strip()
        if not instance_id:
            raise HTTPException(400, "instance_id is required")
        if not peer_routing.api_key_is_sendable(api_key):
            raise HTTPException(
                400, "api_key may hold only printable ASCII characters without spaces")
        self_id = (_hs._gpu_coord or {}).get("instance_id") if _hs._gpu_coord else None

        # Verification only. run_in_threadpool_bounded ABANDONS the awaiting
        # caller at its deadline while the worker thread runs to completion, so
        # a set_route() in here would install the route after the client had
        # already been told 504.
        # See test_a_timed_out_accept_never_installs_a_route.
        def _verify():
            registry = load_registry()
            canonical, aliases = peer_routing.registry_name_and_aliases(registry, name)
            peer = peer_routing.find_offer(
                canonical, aliases, exclude_self_id=self_id,
                identity=peer_routing.local_identity(registry, canonical),
                instance_id=instance_id)
            if peer is None or peer.get("instance_id") != instance_id:
                return None, None, None
            try:
                peer_routing.verify_peer_credential(peer, api_key)
            except peer_routing.PeerCredentialError as e:
                return None, str(e), None
            except requests.RequestException as e:
                return None, f"the peer could not be reached ({type(e).__name__})", None
            try:
                peer_routing.ensure_peer_keeps_mode(peer, api_key, mode)
            except peer_routing.PeerUnreachable as e:
                return None, str(e), None
            except peer_routing.PeerWouldRecord as e:
                return None, None, str(e)
            return peer_routing.PeerRoute(
                model=name, instance_id=peer.get("instance_id"),
                host=peer.get("host"), port=int(peer.get("port")),
                scheme=peer.get("scheme") or "http", api_key=api_key,
                peer_model=peer.get("matched_model") or None), None, None

        mode = peer_routing.chat_route_mode()
        try:
            route, refused, would_record = await run_in_threadpool_bounded(
                _verify, timeout=_PEER_LOOKUP_TIMEOUT_S)
        except ThreadCallTimeout as e:
            raise HTTPException(504, f"Verifying peer '{instance_id}' timed out: {e}") from e
        if refused is not None:
            raise HTTPException(
                403, f"Peer instance '{instance_id}' refused the route: {refused}.")
        if would_record is not None:
            raise HTTPException(
                409, f"Chats with '{name}' are recorded in {mode.value} mode here, "
                f"and {would_record}, so the route was not set up. Accept it with "
                "that instance's owner key, or change \"What is kept\" in its settings.")
        if route is None:
            raise HTTPException(
                409, f"Peer instance '{instance_id}' is no longer live, no "
                f"longer has '{name}' loaded, or is not reachable at a "
                "loopback address over http or https; re-check available peers.")
        peer_routing.set_route(route)
        return {"status": "routed", "model": name, "peer": route.safe_dict()}

    @app.delete("/v1/models/{model_id}/peer-route",
               dependencies=[Depends(require_scope(scopes.MODELS_WRITE))])
    async def clear_peer_route(model_id: str):
        """Clear an active route for *model_id*, if any. Idempotent: clearing
        an unrouted model is a no-op success, not an error."""
        from localm import peer_routing
        name = _resolve_requested_name(model_id)
        removed = peer_routing.clear_route(name) if name else None
        return {"status": "unrouted", "model": name, "was_routed": removed is not None}
