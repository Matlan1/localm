# SPDX-License-Identifier: AGPL-3.0-or-later
"""The weight-scale refusal text and parser live in ``localm.model_manager.weight_scale``
(the integrity scan reads them too); this module keeps the names the backends import."""

from __future__ import annotations

from localm.model_manager.weight_scale import ScaleRefusal, refusal_message, weight_scale_refusal

__all__ = ["ScaleRefusal", "refusal_message", "weight_scale_refusal"]
