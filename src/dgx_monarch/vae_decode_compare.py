"""Compare two censuses of a VAE's code, the driver's and a Worker's. Leaf module: the standard library only."""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

# An entry that says where a difference may come from. It is not compared.
PYTHON = "python"
LABELS = (PYTHON,)


def digest(entries: Mapping[str, str]) -> str:
    """One short text for a whole census, as a reply echoes it; the label entries are left out."""
    payload = "\0".join(f"{name}={value}" for name, value in sorted(entries.items()) if name not in LABELS)
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def differences(driver: Any, here: Mapping[str, str]) -> list[str]:
    """The code entries on which this host's census is not the driver's, by name, classes last.

    An entry both sides hold comes before one only a side holds: a helper
    replaced by a function of another package names itself first, and the
    names only the stock helper read follow it.
    """
    if not isinstance(driver, Mapping):
        return ["the driver sent no readable census"]
    differing = (name for name in (set(driver) | set(here)) - set(LABELS) if driver.get(name) != here.get(name))
    return sorted(differing, key=lambda name: (name.startswith(("class ", "bases ")),
                                               name not in driver or name not in here, name))


def causes(differing: Sequence[str]) -> str:
    """Words for what may have made these entries differ."""
    options = sorted({name.rpartition(".args.")[2] for name in differing if name.startswith("data ") and ".args." in name})
    named = ", ".join("--" + option.replace("_", "-") for option in options)
    words = [f"ComfyUI's start option {named} is not the same on both hosts"] if options else []
    if any(".args." not in name for name in differing):
        words.append("a custom node changed it on one host only, or the hosts run different Python or ComfyUI code")
    return "; ".join(words)


def interpreters(driver: Any, here: Mapping[str, str]) -> str:
    """Words for a reason when the two hosts run different Pythons, else none."""
    theirs = driver.get(PYTHON) if isinstance(driver, Mapping) else None
    if theirs == here.get(PYTHON):
        return ""
    return f" (this host runs Python {here.get(PYTHON)}, the driver {theirs})"
