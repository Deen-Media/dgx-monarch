"""What a thread that stands in for a rank does before its first kernel."""
from __future__ import annotations

import torch


def take_torch_thread_count() -> None:
    """Give this thread torch's thread count; the first line of a rank thread's body.

    OpenMP keeps the count per thread, and a new thread starts at OpenMP's
    default. torch sets its own count in a thread at the thread's first
    parallel loop, or when the thread asks for the count. A library kernel that
    runs before either takes the default, and at another count it can split its
    rows, and so round them, in another way than on the thread that ran stock.
    """
    torch.get_num_threads()
