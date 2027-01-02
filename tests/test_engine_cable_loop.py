"""The step loop on the link of the cable: the tests of the loop that need several ranks, with the same digests."""
from __future__ import annotations

import pytest

from dgx_monarch.engine.link.nccl import ROUTE
from engine_cable_helpers import CABLE, LINK
from test_engine_loop import (  # noqa: F401  (pytest finds the tests and their fixtures here by these names)
    faults,
    runs,
    test_a_callback_that_fails_on_one_rank_stops_every_rank_at_once,
    test_a_clip_laid_out_for_four_is_refused_on_two,
    test_a_clip_stopped_after_step_9_ends_with_the_same_record,
    test_a_folder_fault_on_rank_0_stops_every_rank_at_once,
    test_a_forward_gets_the_plain_result_of_the_whole_clip,
    test_awkward_expert_loads_have_equal_bytes_on_every_split,
    test_every_step_has_equal_bytes_on_every_split,
    test_ranks_that_hold_different_latents_stop_unsaved,
    test_ranks_that_were_given_different_work_are_refused,
)


@pytest.fixture(scope="module", autouse=True)
def _over_the_cable():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(LINK, CABLE + ROUTE)
        yield
