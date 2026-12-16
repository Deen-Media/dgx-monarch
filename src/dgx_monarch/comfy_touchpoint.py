"""The Touchpoint primitive shared by the ComfyUI compatibility manifests.

A leaf module so `comfy_surface.py` (the host manifest and its assertions) and
`comfy_forward_contracts.py` (the model-family forward contracts) can both
build touchpoints without an import cycle. `comfy_surface`, the public entry
point, re-exports it. The two error builders live here too, so a stock form's
selection (`comfy_forward_contracts.stock_form_touchpoints`) words its failure
as every other touchpoint's.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Touchpoint:
    """One required attribute and the exact call shape dgx-monarch uses."""

    module: str
    attribute: str
    positional: tuple[str, ...] = ()
    parameters: tuple[str, ...] = ()
    callable: bool = False

    @property
    def path(self) -> str:
        return f"{self.module}.{self.attribute}"


@dataclass(frozen=True)
class StockForm:
    """One construction of a stock model-family forward that an adapter follows.

    Where ComfyUI rebuilt a forward between releases this project supports, the
    adapter runs the construction the installed tree has. A module constant that
    only this construction defines, ``marker``, names it; ``touchpoints`` are the
    other names the adapter reads in it. The canary requires exactly one form's
    marker on a tree, and that form whole.
    """

    family: str
    form: str
    marker: Touchpoint
    touchpoints: tuple[Touchpoint, ...] = ()


def _missing(path: str) -> RuntimeError:
    return RuntimeError(f"Comfy touchpoint missing: {path}")


def _incompatible(path: str, detail: str) -> RuntimeError:
    return RuntimeError(f"Comfy touchpoint incompatible: {path} ({detail})")


def _call(
    module: str, attribute: str, *parameters: str, positional: tuple[str, ...] = ()
) -> Touchpoint:
    """Declare positional arity plus keyword names used by production calls."""
    return Touchpoint(module, attribute, positional, parameters, callable=True)


def _attr(module: str, attribute: str) -> Touchpoint:
    return Touchpoint(module, attribute)
