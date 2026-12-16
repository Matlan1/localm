# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-request input files and workflow fields of the image, music and video routes."""

from __future__ import annotations

from typing import Optional

from fastapi import HTTPException

from localm.media import paths as media_paths
from localm.media.comfy_inputs import MAX_MEDIA_FILES, MAX_WORKFLOW_FIELDS


def confined_files(images: Optional[dict], named: dict, may_use) -> dict:
    """``{key: Path}`` from the request's *images* map plus *named* shorthands
    (``{"end_image": raw_path_or_None, ...}``), each path confined by
    :func:`localm.media.paths.confined_input_image`. Raises HTTP 400 for more than
    ``MAX_MEDIA_FILES`` files, a non-string key or path, or a key given twice."""
    files: dict = {}
    for key, raw in list((images or {}).items()) + [(k, v) for k, v in named.items() if v]:
        if not isinstance(key, str) or not key.strip() or not isinstance(raw, str):
            raise HTTPException(400, "images must map an input name to a file path.")
        if key.strip() in files:
            raise HTTPException(400, f"Two files were given for \"{key.strip()}\".")
        files[key.strip()] = media_paths.confined_input_image(raw, may_use)
    if len(files) > MAX_MEDIA_FILES:
        raise HTTPException(400, f"At most {MAX_MEDIA_FILES} input files per request.")
    return files


def check_workflow_inputs(values: Optional[dict]) -> Optional[dict]:
    """The request's ``workflow_inputs`` if its shape is ``{node_id: {input: value}}``
    with at most ``MAX_WORKFLOW_FIELDS`` fields; raises HTTP 400 otherwise. The
    values are checked against the workflow when the job runs."""
    if not values:
        return None
    if not isinstance(values, dict) or not all(
            isinstance(k, str) and isinstance(v, dict) for k, v in values.items()):
        raise HTTPException(400, "workflow_inputs must be {node id: {input: value}}.")
    if sum(len(v) for v in values.values()) > MAX_WORKFLOW_FIELDS:
        raise HTTPException(400, f"At most {MAX_WORKFLOW_FIELDS} workflow fields per request.")
    return values


def native_refusal(*, files: dict, workflow_inputs: Optional[dict],
                   start_keys: tuple = ("start_image",)) -> Optional[str]:
    """Why the native backend cannot take these inputs, or None: it reads no
    workflow, so workflow fields and any input file other than *start_keys* (the
    files that backend takes by role) are refused by name."""
    others = [k for k in files if k not in start_keys]
    if others:
        return ("The built-in backend takes no " + ", ".join(sorted(others)).replace("_", " ")
                + " input; these inputs need a ComfyUI workflow that has them.")
    if workflow_inputs:
        return "Workflow fields apply to a ComfyUI workflow, not to the built-in backend."
    return None
