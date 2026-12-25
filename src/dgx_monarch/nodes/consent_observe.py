"""Node-side spelling of the refusal observer in ``dgx_monarch.consent_observe``.

`pending` reads this module at call time and the accuracy-waiver tests reach
`_already_granted` through it, so both spellings stay live.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..consent_observe import (  # noqa: F401  # Public consent_observe compatibility API.
    _already_granted,
    dispatch_capability_context,
    observe_refusal,
    refusal_text,
)
from ..consent_observe import observe_for_dispatch as _observe_for_dispatch
from ..consent_observe import observe_refusal as _base_observe_refusal


def observe_for_dispatch(
    exc: object,
    worker_args: object = None,
    *,
    residency_mode: str | None = None,
    capability_context: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Forward dispatch context while honoring test patches on either consent_observe spelling."""
    override = observe_refusal if observe_refusal is not _base_observe_refusal else None
    return _observe_for_dispatch(
        exc, worker_args, residency_mode=residency_mode,
        capability_context=capability_context, observer=override,
    )
