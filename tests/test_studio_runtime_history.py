import base64
import json

import pytest

from dgx_monarch.studio.contracts import StudioError
from dgx_monarch.studio.history import page_artifacts, page_jobs
from dgx_monarch.studio.runtime_history import page_runtime
from dgx_monarch.studio.store import Store


def test_runtime_pages_preserve_all_render_identities_and_bind_cursor(tmp_path):
    store = Store(tmp_path / "state")
    store.create("jobs", {"id": "j1"})
    store.create("jobs", {"id": "j2"})
    for index in range(140):
        store.create("runtime_renders", {"id": str(index), "job_id": "j1", "created_at": index,
                                         "render_id": str(index), "status": "completed"})
    rows, cursor = [], None
    for _ in range(4):
        page = page_runtime(store, "j1", {"limit": "40", **({"cursor": cursor} if cursor else {})})
        rows.extend(page["items"])
        cursor = page["next_cursor"]
    assert len(rows) == 140 and len({row["render_id"] for row in rows}) == 140
    first = page_runtime(store, "j1", {"limit": "1"})
    with pytest.raises(StudioError, match="cursor"):
        page_runtime(store, "j2", {"cursor": first["next_cursor"]})
    assert page_runtime(store, "j2", {})["items"] == []
    store.close()


@pytest.mark.parametrize("fault", [{"time": 10**30}, {"time": -(2**63) - 1}, {"time": "1"}, {"time": None}, {"id": "\ud800"},
                                   {"id": 7}, {"updated": 10**30}, {"updated": 10**400}])
def test_a_cursor_sqlite_cannot_take_is_an_invalid_cursor(tmp_path, fault):
    """Studio never makes one, but a cursor comes from the client, and an error past the checks answered 500."""
    store = Store(tmp_path / "state")
    try:
        for index in range(2):
            store.create("jobs", {"id": f"j{index}", "created_at": index})
            store.create("artifacts", {"id": f"a{index}", "created_at": index})
            store.create("runtime_renders", {"id": f"r{index}", "job_id": "j0", "created_at": index})
        pages = [lambda query: page_artifacts(store, query)]
        if "updated" not in fault:
            pages += [lambda query: page_jobs(store, query), lambda query: page_runtime(store, "j0", query)]
        for page in pages:
            made = json.loads(base64.urlsafe_b64decode(page({"limit": "1"})["next_cursor"]))
            cursor = base64.urlsafe_b64encode(json.dumps({**made, **fault}).encode()).decode()
            with pytest.raises(StudioError, match=r"Invalid .*cursor"):
                page({"cursor": cursor})
    finally:
        store.close()
