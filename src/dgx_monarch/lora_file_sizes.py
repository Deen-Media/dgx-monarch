"""Count each classic LoRA file read, even when several entries use the same file."""
from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping


class QuoteFiles:
    """Remember a successful size for each read in one slot of one quote.

    Path resolution still belongs to the caller. The later build and the
    next quote both start over. Settle missing sizes before the first charge
    so a clear cannot recover bytes that the original admission ignored.
    A partial observation cannot establish credit, even after a retry.
    """

    def __init__(self, resolve: Callable[[str], str]) -> None:
        self.resolve = resolve
        self.sizes: dict[tuple[int, str], int] = {}
        self.incomplete = False
        self.settled = False

    def __call__(self, name: str) -> str:
        return self.resolve(name)


def _sizes(stack: object, resolve: Callable[[str], str]) -> Iterator[int | None]:
    if stack is None:
        return
    if not isinstance(stack, (tuple, list)):
        yield None
        return
    quote = resolve if isinstance(resolve, QuoteFiles) else None
    for index, entry in enumerate(stack):
        try:
            name = entry.get("name") if isinstance(entry, Mapping) else None
            if not isinstance(name, str) or not name:
                yield None
                continue
            key = (index, name)
            if quote is not None and (quote.settled or key in quote.sizes):
                yield quote.sizes.get(key)
                continue
            size: int | None = os.path.getsize(resolve(name))
        except Exception:
            size = None
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            if quote is not None:
                quote.incomplete = True
            yield None
        else:
            if quote is not None:
                quote.sizes[key] = size
            yield size


def known_file_bytes(lora_stack: object, resolve_lora_path: Callable[[str], str]) -> int:
    """A lower bound on the reads. Never use it as evidence for a credit."""
    def observed() -> int:
        return sum(size for size in _sizes(lora_stack, resolve_lora_path) if size is not None)

    total = observed()
    if isinstance(resolve_lora_path, QuoteFiles) and not resolve_lora_path.settled:
        if resolve_lora_path.incomplete:
            total = observed()  # Only missing entries need another lookup.
        resolve_lora_path.settled = True
    return total


def complete_file_bytes(stack: object, resolve: Callable[[str], str]) -> int | None:
    """A credit against held bytes needs the entire stack's cost."""
    # Even after a miss, observe later reads for the same quote's cost.
    total = 0
    for size in _sizes(stack, resolve):
        if size is not None:
            total += size
        elif isinstance(resolve, QuoteFiles):
            resolve.incomplete = True
        else:
            return None
    return None if isinstance(resolve, QuoteFiles) and resolve.incomplete else total
