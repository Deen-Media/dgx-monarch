"""A saved import review must still describe the decision the user is confirming."""

import pytest

from dgx_monarch.studio.contracts import RECORD_KINDS, StudioError, canonical, digest, timestamp
from dgx_monarch.studio.job_artifacts import import_artifacts
from test_studio_library_values import library as library


def _style(field, flag):
    row = {"id": "ink", "revision": 1, "data": {"name": "Ink"}}
    row[field] = {"nested": [{"flag": flag}]}
    return row


def _confirmation(plan):
    return {"preview_id": plan["id"], "digest": plan["digest"], "confirmed": True,
            "idempotency_key": "import-ink"}


def _retained_plan(library, incoming, *, action="skip", revision=1):
    """Reconstruct the stored format independently of the current preview builder.

    Both an automatic skip and a user choosing Keep saved just the action.
    The incoming fields survived, but neither the choice nor the original
    record was stored separately. The saved revision still matches here.
    """
    now = timestamp()
    sibling = {"kind": "projects", "id": "paper", "source_id": "paper", "revision": 0,
               "data": {"name": "Paper"}, "extensions": {}, "action": "create"}
    style = {"kind": "styles", "id": "ink", "source_id": "ink", "revision": revision,
             "data": incoming["data"], "action": action,
             "extensions": {k: v for k, v in incoming.items() if k not in {"id", "revision", "data"}}}
    plan = {
        "id": "retained", "mode": "merge", "changes": [sibling, style], "conflicts": [],
        "repair_list": [], "references": [], "metadata": {}, "metadata_rows": [],
        "project_ids": ["paper"], "id_mapping": {}, "typed_id_mapping": {kind: {} for kind in RECORD_KINDS},
        "ready": True, "created_at": now, "expires_at": now + 600,
    }
    plan["digest"] = digest(plan)
    library.store.create("library_previews", plan)
    return _confirmation(plan)


@pytest.mark.parametrize("field", ["data", "extension"])
@pytest.mark.parametrize(("before", "after"), [(True, 1), (1, True)])
def test_retained_ambiguous_skip_requires_review_before_any_write(library, field, before, after):
    original = _style(field, before)
    library.store.create("styles", original)
    request = _retained_plan(library, _style(field, after))
    events = library.store.events()
    with pytest.raises(StudioError) as refused:
        library.apply(request)
    assert refused.value.status == 409
    assert refused.value.code in {"library_preview", "revision_conflict"}
    assert canonical(library.store.get("styles", "ink")) == canonical(original)
    assert library.store.all("projects") == []
    assert library.store.events() == events
    assert library.store.all("library_imports") == []
    assert library.store.request("library_imports", request["idempotency_key"], request) is None


@pytest.mark.parametrize("action", ["skip", "replace"])
def test_retained_equal_skip_and_explicit_replace_remain_applicable(library, action):
    original = _style("extension", True)
    incoming = original if action == "skip" else _style("extension", 1)
    library.store.create("styles", original)
    result = library.apply(_retained_plan(library, incoming, action=action))
    assert result["imported"] == (1 if action == "skip" else 2)
    assert library.store.get("projects", "paper")["revision"] == 1
    expected = original if action == "skip" else {**incoming, "revision": 2}
    assert canonical(library.store.get("styles", "ink")) == canonical(expected)


def test_completed_retained_skip_returns_its_receipt_even_after_a_later_edit(library):
    store = library.store
    store.create("styles", _style("data", True))
    request = _retained_plan(library, _style("data", 1))
    # Model a previous process having committed the sibling and the receipt.
    # Do not use today's apply policy to manufacture yesterday's success.
    library.save("projects", "paper", {"name": "Paper"}, 0)
    receipt = {"id": "completed", "state": "succeeded", "created_at": timestamp(), "imported": 1,
               "repair_list": [], "id_mapping": {}, "typed_id_mapping": {kind: {} for kind in RECORD_KINDS}}
    store.reserve("library_imports", request["idempotency_key"], request, receipt)
    edited = library.save("styles", "ink", {"name": "Later"}, 1)
    events = store.events()
    assert library.apply(request) == receipt
    assert store.get("styles", "ink") == edited
    assert store.all("library_imports") == [receipt]
    with pytest.raises(StudioError) as refused:
        library.apply({**request, "digest": "different"})
    assert refused.value.code == "idempotency_conflict"
    assert store.events() == events


def _review(library, incoming, *, choice=None):
    body = {"library": {"schema_version": "1.0", "records": {"styles": [incoming]}}}
    if choice is not None:
        body["choices"] = {"styles:ink": choice}
    return library.preview(body)


@pytest.mark.parametrize("action", ["skip", "replace"])
def test_current_explicit_extension_choice_survives_storage_and_replay(library, action):
    original, incoming = _style("extension", True), _style("extension", 1)
    library.store.create("styles", original)
    unresolved = _review(library, incoming)
    assert not unresolved["ready"]
    conflict, = unresolved["conflicts"]
    plan = _review(library, incoming, choice={"action": action, "revision": conflict["revision"]})
    assert plan["ready"] and not plan["conflicts"]
    request = _confirmation(plan)
    receipt = library.apply(request)
    assert receipt["imported"] == (0 if action == "skip" else 1)
    assert library.apply(request) == receipt
    expected = original if action == "skip" else {**incoming, "revision": 2}
    assert canonical(library.store.get("styles", "ink")) == canonical(expected)


def test_extension_only_conflict_shows_both_typed_values_in_the_comparison(library):
    original, incoming = _style("extension", True), _style("extension", 1)
    library.store.create("styles", original)
    review = _review(library, incoming)
    assert not review["ready"]
    conflict, = review["conflicts"]
    assert conflict["key"] == "styles:ink"
    # These are the two values the comparison view renders. Allow an
    # extension group or the full record, but require the named field.
    for side, row in (("current", original), ("incoming", incoming)):
        detail = conflict[side]
        fields = detail.get("extensions", detail)
        assert canonical(fields.get("extension")) == canonical(row["extension"])


@pytest.mark.parametrize("revision", [True, 1.0])
def test_choice_requires_the_integer_revision_even_when_values_compare_equal(library, revision):
    library.store.create("styles", _style("extension", True))
    with pytest.raises(StudioError) as refused:
        _review(library, _style("extension", 1), choice={"action": "replace", "revision": revision})
    assert refused.value.code == "revision_conflict"
    assert library.store.all("library_previews") == []


@pytest.mark.parametrize("revision", [True, 1.0])
def test_apply_rejects_a_malformed_stored_revision_before_writing_the_sibling(library, revision):
    # A malformed plan is a separate case from a formerly valid skip.
    original = _style("extension", True)
    library.store.create("styles", original)
    request = _retained_plan(library, _style("extension", 1), action="replace", revision=revision)
    with pytest.raises(StudioError) as refused:
        library.apply(request)
    assert refused.value.code == "revision_conflict"
    assert canonical(library.store.get("styles", "ink")) == canonical(original)
    assert library.store.all("projects") == []
    assert library.store.all("library_imports") == []


@pytest.mark.parametrize("invalid", [False, "bad key"])
def test_mixed_membership_is_an_error_only_for_the_project_it_names(library, invalid):
    for project in ("p", "q"):
        library.save("projects", project, {"name": project}, 0)
    malformed = {"id": "legacy", "project_ids": ["p", invalid]}
    valid = {"id": "kept", "project_ids": ["q"]}
    library.store.create("artifacts", malformed)
    library.store.create("artifacts", valid)
    assert library.export("q")["artifact_references"] == [valid]
    with pytest.raises(StudioError) as refused:
        library.export("p")
    assert refused.value.code in {"project_membership", "invalid_key"}
    assert canonical(library.store.get("artifacts", "legacy")) == canonical(malformed)
    assert canonical(library.export()["artifact_references"]) == canonical([valid, malformed])


def test_explicit_empty_membership_overrides_legacy_and_draft_project(library):
    library.save("projects", "p", {"name": "Paper"}, 0)
    data = {"project_ids": [], "project_id": "p", "draft": {"project_id": "p"}}
    library.save("sessions", "empty", data, 0)
    library.store.create("artifacts", {"id": "empty", "project_id": "p", "project_ids": []})
    scoped = library.export("p")
    assert scoped["records"]["sessions"] == []
    assert scoped["artifact_references"] == []
    full = library.export()
    assert full["records"]["sessions"][0]["data"] == data
    assert full["artifact_references"][0]["project_ids"] == []


@pytest.mark.parametrize("invalid", [7, "bad key", False])
def test_output_of_malformed_legacy_job_is_available_without_assigning_it(library, invalid):
    library.save("projects", "p", {"name": "Paper"}, 0)
    job = {"id": "old", "state": "succeeded", "submission": {"project_id": invalid}}
    library.store.create("jobs", job)
    descriptors = {"1": {"images": [{"filename": "ink.png"}]}}
    import_artifacts(library.store, "old", descriptors)
    import_artifacts(library.store, "old", descriptors)
    artifact, = library.export()["artifact_references"]
    assert artifact["job_id"] == "old"
    assert artifact["project_id"] is None
    assert library.export("p")["artifact_references"] == []
    assert canonical(library.store.get("jobs", "old")) == canonical(job)
