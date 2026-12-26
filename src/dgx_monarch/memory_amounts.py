"""Display a measured shortfall and the amount of memory needed to clear it."""

_GIB = 1 << 30


def reported_shortfall_gib(value: int) -> str:
    """Report a difference to the nearest tenth without showing a small deficit as zero."""
    return "less than 0.1" if 0 < 20 * value < _GIB else f"{value / _GIB:.1f}"


def refused_gap_gib(headroom_gib: float) -> str:
    """The gap of a refusal that carries its headroom in tenths only, where a zero stands for a small gap."""
    return str(abs(float(headroom_gib)) or "less than 0.1")


def shortfall_gib(value: int) -> str:
    """Round a suggested gain up so freeing the stated amount covers every byte."""
    if 20 * value < _GIB:
        return reported_shortfall_gib(value)
    tenths = (10 * value + _GIB - 1) // _GIB
    whole, digit = divmod(tenths, 10)
    return f"{whole}.{digit}"


def ceiling_gib(value: int) -> str:
    """Round an advertised artifact ceiling down so a file of that size fits."""
    if value <= 0:
        return "0.0"
    tenths = (10 * value + 9) // _GIB
    whole, digit = divmod(tenths, 10)
    return f"{whole}.{digit}"


def max_fitting_bytes(head: int, share: float, placement_ratio: float = 0.0) -> int:
    """Largest whole-byte file whose integer-truncated charge clears ``head``."""
    if head <= 0:
        return 0
    if share == 1.0 and placement_ratio == 0.0:
        return head

    def charge(size: int) -> int:
        weights = size if share == 1.0 else int(size * share)
        return weights + (int(placement_ratio * weights) if placement_ratio else 0)

    guess = max(int(head / (share * (1.0 + placement_ratio))), 0)
    while guess > 0 and charge(guess) > head:
        guess -= 1
    while charge(guess + 1) <= head:
        guess += 1
    return guess
