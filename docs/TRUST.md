# Gate Trust Model

The identity gate authorizes specific runtime optimizations after testing
them. A `PASS` applies only to the tested combination, bounded artifact
fingerprints, ComfyUI commit, dgx-monarch gate protocol, package version,
canonical package-source manifest, and capability context. The ComfyUI commit
is the one each process loaded, read once while it starts: a later pull changes
neither the PASS rows that apply nor the commit a new row names until that
process starts again. It does not establish that every use of the checkpoint or
family is safe. The identity fields and lookup selectors are enforced in
[`gate_ledger.py:111-129`](../src/dgx_monarch/gate_ledger.py#L111-L129 "anchor:artifact_set_signature"),
[`gate_ledger.py:143-146`](../src/dgx_monarch/gate_ledger.py#L143-L146 "anchor:combo_key"),
[`gate_ledger.py:65-75`](../src/dgx_monarch/gate_ledger.py#L65-L75 "anchor:gate_verdict_token"), and
[`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity"), with
coverage in [`test_gate_ledger.py:29-33`](../tests/test_gate_ledger.py#L29-L33 "anchor:test_combo_key_ignores_lora_order_and_detects_name_change"),
[`test_gate_ledger.py:138-142`](../tests/test_gate_ledger.py#L138-L142 "anchor:test_artifact_set_signature_binds_every_entry_without_truncation"),
[`test_gate_ledger.py:145-150`](../tests/test_gate_ledger.py#L145-L150 "anchor:test_artifact_set_signature_is_an_explicit_copyable_value"),
[`test_gate_ledger.py:187-195`](../tests/test_gate_ledger.py#L187-L195 "anchor:test_lookup_accepts_complete_pre_upgrade_artifact_aggregate"),
[`test_gate_ledger.py:198-212`](../tests/test_gate_ledger.py#L198-L212 "anchor:test_incomplete_legacy_aggregate_preserves_fail_but_not_pass"),
[`test_gate_ledger.py:222-235`](../tests/test_gate_ledger.py#L222-L235 "anchor:test_lookup_semantics"),
[`test_gate_ledger.py:254-276`](../tests/test_gate_ledger.py#L254-L276 "anchor:test_pass_is_bound_to_protocol_version_and_capability_context"),
[`test_gate_ledger.py:320-352`](../tests/test_gate_ledger.py#L320-L352 "anchor:test_burned_v4_rows_read_stale_not_current_trust"),
[`test_gate_ledger.py:355-359`](../tests/test_gate_ledger.py#L355-L359 "anchor:test_recorded_unknown_commit_never_grants_pass"), and
[`test_gate_ledger.py:362-369`](../tests/test_gate_ledger.py#L362-L369 "anchor:test_contextual_pass_is_invalidated_by_package_version"),
[`test_gate_ledger.py:1122-1149`](../tests/test_gate_ledger.py#L1122-L1149 "anchor:test_contextual_authority_and_token_bind_exact_dgx_source"),
[`test_gate_ledger.py:1152-1179`](../tests/test_gate_ledger.py#L1152-L1179 "anchor:test_contextual_legacy_authority_without_dgx_source_reads_stale"), and
[`test_gate_ledger.py:1182-1224`](../tests/test_gate_ledger.py#L1182-L1224 "anchor:test_same_version_source_change_invalidates_after_process_cache_reset").

> **Re-verify these invariants when changing gate code.** Changes to the ledger,
> ceremony, artifact binding, slab proof, automatic gate, quarantine, Fleet
> authorization, or failed-load resource ownership must preserve all numbered
> invariants below. Update the cited implementation and regression together;
> do not infer a broader grant from a passing test for one context.

## Vocabulary and scope

- A **combination** is the checkpoint name, sorted loader-option entries, and
  sorted LoRA-name list. The production key construction is
  [`gate_ledger.py:143-146`](../src/dgx_monarch/gate_ledger.py#L143-L146 "anchor:combo_key") and
  [`gate.py:98-110`](../src/dgx_monarch/nodes/gate.py#L98-L110 "anchor:_combo_of"); ordering and
  name-change behavior are covered by
  [`test_gate_ledger.py:29-33`](../tests/test_gate_ledger.py#L29-L33 "anchor:test_combo_key_ignores_lora_order_and_detects_name_change").
  The key excludes latent noise masks. A first-use comparison may run with
  the request's mask. A PASS covers later renders of the combination with
  or without masks, so it cannot establish that a mask ran or that masked
  rows match stock. See the MiniMax H3 CPU checks and pending hardware runs in
  [VALIDATION](VALIDATION.md#minimax-h3-masked-rows).
- An **artifact identity** is a bounded practical fingerprint, not a whole-file
  cryptographic attestation. Each file contributes three sampled windows of up
  to 1 MiB each, at the start, middle, and end, and the aggregate binds every ordered
  signature without truncation. This is enforced by
  [`gate_artifacts.py:108-110`](../src/dgx_monarch/gate_artifacts.py#L108-L110 "anchor:artifact_signature") and
  [`gate_ledger.py:111-129`](../src/dgx_monarch/gate_ledger.py#L111-L129 "anchor:artifact_set_signature"), and
  covered by
  [`test_gate_ledger.py:54-65`](../tests/test_gate_ledger.py#L54-L65 "anchor:test_artifact_signature_tracks_bytes"),
  [`test_gate_ledger.py:68-99`](../tests/test_gate_ledger.py#L68-L99 "anchor:test_artifact_signature_bounds_io_to_sample_windows"),
  [`test_gate_ledger.py:113-135`](../tests/test_gate_ledger.py#L113-L135 "anchor:test_cached_signature_rechecks_path_after_atomic_replacement"),
  [`test_gate_ledger.py:138-142`](../tests/test_gate_ledger.py#L138-L142 "anchor:test_artifact_set_signature_binds_every_entry_without_truncation"),
  [`test_gate_ledger.py:145-150`](../tests/test_gate_ledger.py#L145-L150 "anchor:test_artifact_set_signature_is_an_explicit_copyable_value"),
  [`test_gate_ledger.py:187-195`](../tests/test_gate_ledger.py#L187-L195 "anchor:test_lookup_accepts_complete_pre_upgrade_artifact_aggregate"), and
  [`test_gate_ledger.py:198-212`](../tests/test_gate_ledger.py#L198-L212 "anchor:test_incomplete_legacy_aggregate_preserves_fail_but_not_pass").
- A **capability context** records the complete effective worker settings and
  physical/config identity used by a proof. The normal grant also binds
  topology, attention,
  and Ulysses synchronization; the separately scoped Fleet grant binds world-1
  storage behavior instead. The contexts are built at
  [`gate_identity.py:121-134`](../src/dgx_monarch/nodes/gate_identity.py#L121-L134 "anchor:resolve_effective_worker_args"),
  [`gate_identity.py:137-186`](../src/dgx_monarch/nodes/gate_identity.py#L137-L186 "anchor:gate_capability_context"), and
  [`gate_identity.py:189-207`](../src/dgx_monarch/nodes/gate_identity.py#L189-L207 "anchor:fleet_residency_capability_context") from the
  physical fields in
  [`mesh_residency.py:22-41`](../src/dgx_monarch/mesh_residency.py#L22-L41 "anchor:physical_capability_context"), and
  are covered by
  [`test_gate_orchestration.py:1028-1048`](../tests/test_gate_orchestration.py#L1028-L1048 "anchor:test_gate_context_merges_cluster_and_init_worker_args")
  and [`test_fleet.py:828-845`](../tests/test_fleet.py#L828-L845 "anchor:test_fleet_preserves_requested_policy_only_for_exact_context_pass").
  The physical fields include the driver's torch, CUDA and xFuser build, from
  [`gate_runtime.py:21-39`](../src/dgx_monarch/gate_runtime.py#L21-L39 "anchor:runtime_build_identity"),
  so a PASS proven under one build reads `stale` under another, and a
  row written before the field existed carries no build and never vouches, as
  [`test_gate_runtime.py:70-81`](../tests/test_gate_runtime.py#L70-L81 "anchor:test_a_torch_change_changes_the_token_and_the_pass_reads_stale")
  and
  [`test_gate_runtime.py:92-109`](../tests/test_gate_runtime.py#L92-L109 "anchor:test_a_row_without_the_runtime_field_is_read_and_never_vouches")
  show.
  Tokens and ledger rows use the same canonical context encoder. It accepts
  only finite JSON-native values and rejects opaque metadata, non-string
  mapping keys, tuples used as arrays, and non-finite numbers. It never
  substitutes `repr()`, which may contain process addresses. The boundary is
  implemented in
  [`gate_ledger.py:55-62`](../src/dgx_monarch/gate_ledger.py#L55-L62 "anchor:_canonical_capability_context")
  and covered by
  [`test_gate_ledger.py:858-881`](../tests/test_gate_ledger.py#L858-L881 "anchor:test_capability_token_and_ledger_share_strict_canonical_encoding"),
  [`test_gate_ledger.py:884-901`](../tests/test_gate_ledger.py#L884-L901 "anchor:test_capability_context_rejects_opaque_metadata_before_grant_or_record"),
  [`test_gate_ledger.py:904-916`](../tests/test_gate_ledger.py#L904-L916 "anchor:test_capability_context_rejects_non_finite_numbers"), and
  [`test_gate_ledger.py:919-930`](../tests/test_gate_ledger.py#L919-L930 "anchor:test_capability_context_rejects_non_json_container_shapes").
- A **dgx-monarch source identity** is the cached canonical SHA-256 manifest of
  the import-capable package tree. Each new process computes it once, ComfyUI as
  it loads the pack; it is a process identity, not a live filesystem monitor.
  Editable installs and branch updates can change that identity without changing
  `__version__`, so matching protocol and package versions alone cannot
  authorize reuse. Every contextual `PASS`, `INCONCLUSIVE`, and `RETESTING` row
  carries `dgx_source`, and the same digest is part of every process verdict
  token. An absent or different digest makes the row stale and prevents
  process-cached results from authorizing it. Context-free diagnostics remain
  readable. FAIL quarantine and permanent audit rows remain valid across source
  changes because neither authorizes execution. Inventory traversal errors are
  re-raised, so an unreadable included subtree cannot drop out of a trusted
  manifest unnoticed. If source identity cannot be computed, ordinary
  normal/Fleet authorization mints no grant and uses stock; FSDP or
  comfy-managed paths with no stock equivalent refuse instead. The
  canonical inventory, digest, token, writer, and selector are
  [`runtime_provenance.py:100-139`](../src/dgx_monarch/runtime_provenance.py#L100-L139 "anchor:_source_inventory"),
  [`runtime_provenance.py:228-231`](../src/dgx_monarch/runtime_provenance.py#L228-L231 "anchor:cached_dgx_source_manifest_sha256"),
  [`gate_ledger.py:65-75`](../src/dgx_monarch/gate_ledger.py#L65-L75 "anchor:gate_verdict_token"),
  [`gate_ledger.py:309-336`](../src/dgx_monarch/gate_ledger.py#L309-L336 "anchor:_entry"), and
  [`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity"), covered by
  [`test_gate_ledger.py:1122-1149`](../tests/test_gate_ledger.py#L1122-L1149 "anchor:test_contextual_authority_and_token_bind_exact_dgx_source"),
  [`test_gate_ledger.py:1152-1179`](../tests/test_gate_ledger.py#L1152-L1179 "anchor:test_contextual_legacy_authority_without_dgx_source_reads_stale"), and
  [`test_gate_ledger.py:1182-1224`](../tests/test_gate_ledger.py#L1182-L1224 "anchor:test_same_version_source_change_invalidates_after_process_cache_reset"),
  [`test_runtime_provenance.py:132-149`](../tests/test_runtime_provenance.py#L132-L149 "anchor:test_source_inventory_rejects_unreadable_included_subtree"),
  [`test_gate_orchestration.py:3600-3618`](../tests/test_gate_orchestration.py#L3600-L3618 "anchor:test_normal_render_source_manifest_failure_forces_stock_without_grant"), and
  [`test_fleet.py:1498-1526`](../tests/test_fleet.py#L1498-L1526 "anchor:test_fleet_source_manifest_failure_forces_stock_without_a_grant").

## Ledger row lifecycle

1. `record()` converts an `ArtifactSetSignature` to its current digest, attempts
   to write the verdict and detail, and stamps every contextual row with the
   current protocol, dgx-monarch version, and serialized capability context;
   contextual `PASS` and `INCONCLUSIVE` rows also carry the canonical
   package-source manifest. `begin_retest_required()` stamps `RETESTING` with
   the protocol, version, and manifest, and lists its blocked contexts. The
   implementation is
   [`gate_ledger.py:309-336`](../src/dgx_monarch/gate_ledger.py#L309-L336 "anchor:_entry") and
   [`gate_ledger.py:342-361`](../src/dgx_monarch/gate_ledger.py#L342-L361 "anchor:record");
   row normalization and stamps are covered by
   [`test_gate_ledger.py:215-219`](../tests/test_gate_ledger.py#L215-L219 "anchor:test_record_normalizes_explicit_artifact_set_to_current_digest"),
   [`test_gate_ledger.py:254-276`](../tests/test_gate_ledger.py#L254-L276 "anchor:test_pass_is_bound_to_protocol_version_and_capability_context") and
   [`test_gate_ledger.py:1122-1149`](../tests/test_gate_ledger.py#L1122-L1149 "anchor:test_contextual_authority_and_token_bind_exact_dgx_source").
   A write `OSError` is logged. The covered pre-open failure leaves no row;
   durable reuse depends only on what a later lookup finds on disk. The
   failure path is
   [`gate_ledger.py:342-361`](../src/dgx_monarch/gate_ledger.py#L342-L361 "anchor:record"),
   covered by
   [`test_gate_ledger.py:483-498`](../tests/test_gate_ledger.py#L483-L498 "anchor:test_record_write_failure_logs_and_leaves_no_durable_row").
2. On supported Linux systems, the append attempts one advisory lock around the
   complete JSONL row. A best-effort final `record()` verdict proceeds as an
   unlocked append if `fcntl` or locking is unavailable, but the
   trust-critical `RETESTING` transaction fails closed unless it obtains the
   advisory-lock primitive. Either append waits at most 30 s for a lock that
   another process holds (`file_lock.WRITE_DEADLINE_S`); after 2 s one log line
   names the file and the command that shows the holder, `fuser -v` with that
   file. When the time is up no row is written, and each writer does what it does
   after any other failed append: a first use refuses before its first proof
   render, a grant is refused, and a waived render or a bypass goes on while the
   log says that its row is missing
   ([`test_file_lock_deadline.py:106-111`](../tests/test_file_lock_deadline.py#L106-L111 "anchor:test_a_verdict_row_ends_as_an_unwritten_one"),
   [`test_file_lock_deadline.py:114-121`](../tests/test_file_lock_deadline.py#L114-L121 "anchor:test_a_first_use_does_not_start_without_its_row"),
   [`test_file_lock_deadline.py:124-147`](../tests/test_file_lock_deadline.py#L124-L147 "anchor:test_a_waived_render_goes_on_and_the_log_says_its_row_is_missing")).
   A torn prior tail is terminated before the new row,
   then the file is flushed and `fsync`ed. Once it holds the lock the writer
   checks that the path still names the file it locked, and opens the path
   again when it does not (3 tries, then the append fails with no row written).
   Every append then syncs the file's directory before the lock is released;
   the process keeps no memory of an earlier sync and no descriptor of the
   ledger, so a file deleted, moved or hard-linked away and back is synced like
   any other. A failed sync fails the append, though the row stays in the file
   and a later reader reads it: `record()` answers `NAME_NOT_DURABLE`, neither
   True nor False, its callers say the row is in the ledger and may not survive
   a power cut, a grant row so written refuses its grant
   ([`test_consent_endpoints.py:2005-2042`](../tests/test_consent_endpoints.py#L2005-L2042 "anchor:test_an_accept_whose_row_is_read_but_not_durable_is_refused_and_says_so")),
   and a revoke so answered still takes effect, since a revoke changes the memo
   first and writes its row as best it can: the standing auto-rescue toggle goes
   off whether its revoke row is not durable or not written at all, and one
   consent's revoke stands, each with a 200 whose `notice` says which
   ([`test_consent_endpoints.py:1527-1544`](../tests/test_consent_endpoints.py#L1527-L1544 "anchor:test_the_toggle_turns_off_when_its_revoke_row_is_read_but_its_directory_did_not_sync"),
   [`test_consent_endpoints.py:1598-1624`](../tests/test_consent_endpoints.py#L1598-L1624 "anchor:test_the_toggle_turns_off_when_its_revoke_row_is_not_written"),
   [`test_consent_endpoints.py:1627-1641`](../tests/test_consent_endpoints.py#L1627-L1641 "anchor:test_the_toggle_turns_off_before_its_revoke_row_and_on_after_its_grant_row"),
   [`test_consent_endpoints.py:1981-2002`](../tests/test_consent_endpoints.py#L1981-L2002 "anchor:test_a_revoke_whose_row_is_not_durable_or_not_written_is_revoked_and_says_so"));
   readers take the shared lock when a writer lets go of it within
   1.5 s (`gate_ledger_io.READ_LOCK_DEADLINE_S`), so a live writer's row is never
   read half written, and read without it past that bound, so a stopped writer
   never holds a render. The
   write path is
   [`gate_ledger_io.py:435-467`](../src/dgx_monarch/gate_ledger_io.py#L435-L467 "anchor:append_row");
   partial-record recovery, concurrent writers, and strict-lock refusal are
   covered by
   [`test_runtime_remediation.py:28-41`](../tests/test_runtime_remediation.py#L28-L41 "anchor:test_gate_ledger_ignores_only_torn_jsonl_record"),
   [`test_gate_ledger.py:461-480`](../tests/test_gate_ledger.py#L461-L480 "anchor:test_record_concurrent_writers_preserve_every_row"), and
   [`test_gate_ledger.py:754-768`](../tests/test_gate_ledger.py#L754-L768 "anchor:test_retest_guard_requires_lock_support_but_record_remains_best_effort").
3. `lookup_with_entry()` reads the ledger once and returns the state together
   with the exact row that produced it; `lookup()` only projects the state. This
   prevents a concurrent append from pairing one verdict with another row's
   quarantine levers. The single-read contract is
   [`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity")
   and [`gate_ledger.py:281-284`](../src/dgx_monarch/gate_ledger.py#L281-L284 "anchor:lookup"), and is
   covered by
   [`test_gate_ledger.py:380-396`](../tests/test_gate_ledger.py#L380-L396 "anchor:test_lookup_with_entry_pairs_state_with_its_exact_row")
   and [`test_gate_ledger.py:399-407`](../tests/test_gate_ledger.py#L399-L407 "anchor:test_lookup_delegates_to_single_read_implementation").
4. For the canonical writer outcomes, a missing combination is `unknown`. A
   known combination with no row matching its artifact and current contextual
   runtime identity, or a matching `PASS` or `INCONCLUSIVE` row with an unknown
   or changed ComfyUI commit, is `stale`. A current matching `FAIL` is `fail`;
   a current `RETESTING` guard is `inconclusive`; a known-commit `PASS` is
   `pass`; a known-commit `INCONCLUSIVE` is `inconclusive`.
   The state machine is
   [`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity") and is
   covered by
   [`test_gate_ledger.py:222-235`](../tests/test_gate_ledger.py#L222-L235 "anchor:test_lookup_semantics"),
   [`test_gate_ledger.py:355-359`](../tests/test_gate_ledger.py#L355-L359 "anchor:test_recorded_unknown_commit_never_grants_pass"),
   [`test_gate_ledger.py:362-369`](../tests/test_gate_ledger.py#L362-L369 "anchor:test_contextual_pass_is_invalidated_by_package_version"),
   [`test_gate_ledger.py:372-377`](../tests/test_gate_ledger.py#L372-L377 "anchor:test_fail_quarantine_is_sticky_across_commit_uncertainty"),
   [`test_gate_ledger.py:380-396`](../tests/test_gate_ledger.py#L380-L396 "anchor:test_lookup_with_entry_pairs_state_with_its_exact_row"), and
   [`test_gate_ledger.py:399-407`](../tests/test_gate_ledger.py#L399-L407 "anchor:test_lookup_delegates_to_single_read_implementation").

Before any ceremony re-tests existing authority, `begin_retest_required()`
appends and fsyncs one `RETESTING` row. Ordinary residency ceremonies include
the normal, Fleet, and every potential explicit-slab sibling context; a
ceremony on a topology that shards the weights (FSDP), LoRA or not, includes
only its own normal-render context, and a dual-model ceremony names no Fleet
context (its explicit-on Fleet sibling included), since Fleet never reads a
dual key. A PASS vouches for exactly the storage path its check exercised:
under FSDP that is the shards, not Fleet's world-1 path (whole-model slab and
lazy swaps) nor an explicit-on slab sibling, so such a ceremony neither revokes
nor writes those contexts (since 1.5; before, a LoRA check on an unvouched
family under FSDP also wrote a Fleet PASS from swaps proved only on shards).
Fleet cannot run a ceremony itself: a Fleet render of such a combination runs on
stock residency, or refuses under comfy-managed residency, until a normal render
on a topology without `+fsdp` earns the Fleet PASS. The RETESTING row names in
`siblings_from` where its explicit-on siblings start.
Unlike best-effort final reporting, this write is strict: failure aborts before
the first unload or proof render.
The guard denies each listed context until a newer matching verdict replaces
it. A crash or partial final-write failure therefore cannot restore an older
PASS after restart. A `RETESTING` row missing either its gate-protocol or
package-version identity is damaged evidence, not a skippable guard, and
therefore cannot resurrect older authority. An otherwise valid guard with an
absent or different package-source identity reads stale and cannot bridge
process authority.

The one exception is reversed on purpose since 1.5: a fault of the Worker fleet
(a lost or restarted Worker, an undeliverable call, a mesh torn down or replaced
under the ceremony, a Worker whose I/O thread is stalled on a stuck read, read
by type from a closed list) is no verdict about the model. Two faults are read
through a Worker's endpoint error, and every other endpoint error keeps the
denial. One is the stall (`IoThreadStalled`): that thread reads bounded sample
windows and headers of the model files, capacity and status, and never loads
the weights or runs the path under test, so its stall is no comparison of the
model's numbers. The other is `CudaContextPoisonedError`: a Worker whose CUDA
context an earlier render poisoned refuses with it before any GPU work of the
call runs. A kernel fault that happens in the ceremony itself arrives as a plain
`RuntimeError` and keeps the denial. A stall
or a lost Worker met at a proof render's price, which the dispatch asks before
the file identity, is the typed class C refusal `FleetQuoteStalledError`, on
the list too; it is raised only when every rank that gave no price reported
the stall itself or failed with an error the list places (the price keeps each
rank's error and reads it as every other call is read), so a rank that did not
answer in time, or failed any other way, keeps the denial, as a timeout does. A ceremony such a fault cut short, before any comparison counted against
the model (inconclusive swap evidence, proof renders that differ, a failed
cross-residency leg; every proof render and swap cycle counts from the moment
it returns, the stock reference included, whichever later call failed),
appends one `WITHDRAWN` row naming its `RETESTING` row's
`retest_id`, gives every process verdict it published back as it found it, and
takes no residency lever. The reader drops the pair, as if that retest never
ran, only when the two agree on combination, artifacts, commit, protocol,
version, source and the exact context list; anything else, and a process
killed between the two rows, keeps the denial. The withdrawal row sits in the
audit key namespace, so a build that does not know it still reads the denial.
The automatic path stops checking a combination for the session after two such
faults in a row once its proof renders began, and renders it on stock residency
by authorization alone; under FSDP or comfy-managed residency, which have no
stock residency to fall back to, it refuses the render instead (class P) and
names what works; a completed ceremony clears that count, and one stuck
read that several ceremonies met counts in it once. This is
[`gate_retest.py`](../src/dgx_monarch/nodes/gate_retest.py) and
[`gate_ledger_withdrawal.py`](../src/dgx_monarch/gate_ledger_withdrawal.py),
covered by `tests/test_gate_fleet_faults.py` and the withdrawal tests in
`tests/test_gate_ledger.py`.

The schema, strict append, and its
placement before ceremony side effects are
[`gate_ledger.py:155-184`](../src/dgx_monarch/gate_ledger.py#L155-L184 "anchor:_valid_entry_schema"),
[`gate_ledger.py:363-400`](../src/dgx_monarch/gate_ledger.py#L363-L400 "anchor:begin_retest_required"), and
[`gate_ceremony.py:239-266`](../src/dgx_monarch/nodes/gate_ceremony.py#L239-L266 "anchor:gather_ceremony_evidence").
Atomic multi-context denial, malformed-guard refusal, strict write/lock
failure, and side-effect ordering are covered by
[`test_gate_ledger.py:501-536`](../tests/test_gate_ledger.py#L501-L536 "anchor:test_retest_guard_atomically_denies_every_context_until_exact_finals"),
[`test_gate_ledger.py:709-733`](../tests/test_gate_ledger.py#L709-L733 "anchor:test_retest_guard_missing_runtime_identity_cannot_resurrect_older_pass"),
[`test_gate_ledger.py:1152-1179`](../tests/test_gate_ledger.py#L1152-L1179 "anchor:test_contextual_legacy_authority_without_dgx_source_reads_stale"),
[`test_gate_ledger.py:736-751`](../tests/test_gate_ledger.py#L736-L751 "anchor:test_retest_guard_write_failure_is_not_best_effort"),
[`test_gate_ledger.py:754-768`](../tests/test_gate_ledger.py#L754-L768 "anchor:test_retest_guard_requires_lock_support_but_record_remains_best_effort"),
[`test_gate_ledger.py:1272-1289`](../tests/test_gate_ledger.py#L1272-L1289 "anchor:test_retest_source_manifest_failure_is_typed_and_writes_nothing"),
[`test_gate_orchestration.py:1713-1742`](../tests/test_gate_orchestration.py#L1713-L1742 "anchor:test_ceremony_durably_guards_every_potential_grant_before_unload"), and
[`test_gate_orchestration.py:1745-1771`](../tests/test_gate_orchestration.py#L1745-L1771 "anchor:test_required_retest_guard_failure_aborts_before_any_ceremony_leg").

Context-free rows remain readable for legacy reporting, but runtime trust
callers provide a context, so a historical context-free `PASS` reads stale and
requires a new proof. That boundary is explicit at
[`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity") and is
covered by
[`test_gate_ledger.py:254-276`](../tests/test_gate_ledger.py#L254-L276 "anchor:test_pass_is_bound_to_protocol_version_and_capability_context") and
[`test_gate_ledger.py:1292-1317`](../tests/test_gate_ledger.py#L1292-L1317 "anchor:test_source_failure_preserves_unscoped_diagnostics_and_audit_rows").

## Protocol invariants

These are the v14 invariants. v14 adds `studio` to the frozen consent-source
vocabulary, so the waiver ledger names an accept sent through Studio as
Studio's. It carries the v13 fourth frozen class-K waiver kind, the
sharded-quant scale bar (`shard_quant_scale`), the
v12 rule that every slab-cycle response binds to one exact rank, world, and
current setup generation before it can be conclusive, active, or eligible for a
no-material session skip, the
v11 sol-attn class-K waiver-vocabulary bump, the v10 repeat-identity and
package-source authority guarantees, the v9 capacity
and waiver guarantees, the v8 FSDP clean-reload guarantees, and the v7
packed-latent guarantees, all re-verified against the current tree rather than
copied from historical evidence.

1. **`GATE_PROTOCOL_VERSION == 14`; v4 through v13 are burned forever.** v4
   records rejected `slab_unreferenced` PASS authority and bidirectional
   `auto`/`on` sibling stamping. v5 lacks the deep immutable transaction,
   exact normal-render grant, and crash-durable multi-context retest boundary.
   Two divergent v6 lineages exist: a packed-comparison prototype adds finite
   per-modality identity without the later transaction and grant hardening,
   while the deployed v6 has that hardening but keeps the
   top-level comparison and skips packed modalities in its immutable
   transaction walker. v7 is the first protocol to combine both boundaries,
   but it gives resolved no-LoRA FSDP no dedicated proof that each rank
   independently unloads, loads, and freshly shards the exact artifact without
   slab residency. v8 adds that exact
   `fsdp_clean_reload_v1` authority scope, so no older protocol can authorize
   current residency or FSDP capacity execution. v8 predates the rule
   that a pre-gate slab load is permitted only under a byte-verify certificate,
   and predates the permanent waiver row every consented bypass writes. v9
   introduces those requirements, but its no-swap cross-mode branch can grant
   from the stock-versus-B comparison even when the same-residency A/B repeat
   diverges. v10 requires an exact A/B repeat for every PASS; a passing cross
   comparison with a divergent repeat is INCONCLUSIVE. It also adds the
   package version and first-use-cached canonical package-source manifest to
   contextual rows, selectors, and execution tokens, and requires the exact
   source-matched all-rank proof cohort before and after a ceremony. v11 adds
   the sol-attn kind to the frozen waiver vocabulary. v12 rejects a slab
   proof that only has the right number of responses: every row must be an
   exact dict for a unique rank in `0..world-1`, report that same world, and
   report the handle's current positive setup generation. A malformed,
   duplicate, missing, out-of-range, wrong-world, or stale-generation row
   grants neither a conclusive/active proof nor a no-material skip. v13 adds
   a fourth class-K waiver kind, so a row written under the three-kind
   vocabulary cannot stand as current. v14 adds the `studio` consent source,
   so a row written under the four-source vocabulary cannot stand as current.
   Every v13-and-older PASS therefore re-proves once per (combination, artifact digest,
   comfy commit, capability context, Gate protocol, package version,
   package-source manifest) on first use. There is no migration and no
   backfill: the JSONL keeps every older row, and older rows stay stale.
   The burn and selector are
   [`gate_ledger.py:52-52`](../src/dgx_monarch/gate_ledger.py#L52-L52 "anchor:GATE_PROTOCOL_VERSION") and
   [`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity"); stale v5 and v6
   authority, both rejected v4 shapes, and the v7-to-v8, v8-to-v9, v9-to-v10,
   v11-to-v12, v12-to-v13, and v13-to-v14 burns are covered by
   [`test_gate_ledger.py:279-296`](../tests/test_gate_ledger.py#L279-L296 "anchor:test_v5_pass_without_frozen_transaction_inputs_reads_stale") and
   [`test_gate_ledger.py:299-317`](../tests/test_gate_ledger.py#L299-L317 "anchor:test_divergent_v6_lineages_read_stale_under_current_protocol"),
   [`test_gate_ledger.py:933-962`](../tests/test_gate_ledger.py#L933-L962 "anchor:test_v7_pass_without_fsdp_clean_reload_reads_stale_under_v8"),
   [`test_gate_ledger.py:965-993`](../tests/test_gate_ledger.py#L965-L993 "anchor:test_v8_pass_without_the_byte_verify_rule_reads_stale_under_v9"),
   [`test_gate_ledger.py:1094-1119`](../tests/test_gate_ledger.py#L1094-L1119 "anchor:test_v9_cross_mode_pass_without_repeat_identity_reads_stale_under_v10"),
   [`test_gate_ledger.py:320-352`](../tests/test_gate_ledger.py#L320-L352 "anchor:test_burned_v4_rows_read_stale_not_current_trust"),
   [`test_gate_ledger.py:996-1022`](../tests/test_gate_ledger.py#L996-L1022 "anchor:test_v11_pass_reads_stale_under_v12"),
   [`test_gate_ledger.py:1025-1051`](../tests/test_gate_ledger.py#L1025-L1051 "anchor:test_v12_pass_reads_stale_under_v13"), and
   [`test_gate_ledger.py:1054-1091`](../tests/test_gate_ledger.py#L1054-L1091 "anchor:test_v13_pass_reads_stale_under_v14").
2. **PASS binds to capability context, protocol version, package version, and
   canonical package-source manifest; any change re-proves.** Contextual rows
   are stamped and selected at
   [`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity") and
   [`gate_ledger.py:342-361`](../src/dgx_monarch/gate_ledger.py#L342-L361 "anchor:record").
   One ceremony also resolves and claims one handle before entering the gate
   engine, freezes the complete effective worker policy into a clone pinned to
   that handle, and uses that clone for every render and capability context.
   Before verdict construction can reach `PASS`, the engine compares the live
   graph policy with the snapshot. Any drift aborts and records no grant. An
   ordinary residency ceremony forces the mutable graph back to stock; an FSDP
   ceremony instead unloads its exact handle or leaves that handle DIRTY or
   defunct because no stock-residency equivalent exists in the same topology.
   The claim,
   clone, and pre-verdict drift check are enforced at
   [`gate_session.py:21-184`](../src/dgx_monarch/nodes/gate_session.py#L21-L184 "anchor:run_identity_ceremony"),
   [`gate_identity.py:270-285`](../src/dgx_monarch/nodes/gate_identity.py#L270-L285 "anchor:model_with_worker_overrides"), and
   [`gate_ceremony.py:128-378`](../src/dgx_monarch/nodes/gate_ceremony.py#L128-L378 "anchor:gather_ceremony_evidence"); policy
   drift is covered by
   [`test_gate_orchestration.py:2125-2156`](../tests/test_gate_orchestration.py#L2125-L2156 "anchor:test_identity_ceremony_rejects_policy_drift_before_pass").
   The immutable transaction walker accepts only the direct class exported
   by `comfy.nested_tensor`. It visits every modality without looping on
   cycles, owns one cloned baseline, and shares the guarded tensor leaves
   across separate containers for each proof render. Each leaf carries both
   its PyTorch version counter and a chunked
   full-storage SHA-256 fingerprint, so `.data`, raw-storage, NumPy-view, and
   zero-length storage-replacement writes cannot bypass the guard. A final
   check immediately before verdict derivation also closes retained-reference
   mutation after a render's post-call check. Mutation of either modality
   aborts without recording a grant. The capture and content guard are
   [`gate_identity.py:43-80`](../src/dgx_monarch/nodes/gate_identity.py#L43-L80 "anchor:_transaction_tensor_memo"),
   [`gate_identity.py:83-85`](../src/dgx_monarch/nodes/gate_identity.py#L83-L85 "anchor:freeze_transaction"), and
   [`gate_identity.py:93-104`](../src/dgx_monarch/nodes/gate_identity.py#L93-L104 "anchor:transaction_tensor_versions") and
   [`gate_identity.py:107-118`](../src/dgx_monarch/nodes/gate_identity.py#L107-L118 "anchor:require_transaction_unchanged"), with bounded-scratch full-storage hashing at
   [`gate_tensor_guard.py:71-86`](../src/dgx_monarch/nodes/gate_tensor_guard.py#L71-L86 "anchor:transaction_tensor_fingerprint"), covered by
   [`test_gate_orchestration.py:551-582`](../tests/test_gate_orchestration.py#L551-L582 "anchor:test_transaction_snapshot_clones_and_shares_every_packed_modality"),
   [`test_gate_orchestration.py:585-602`](../tests/test_gate_orchestration.py#L585-L602 "anchor:test_transaction_guard_rejects_mutation_of_either_packed_modality"), and
   [`test_gate_orchestration.py:617-636`](../tests/test_gate_orchestration.py#L617-L636 "anchor:test_transaction_guard_rejects_unversioned_packed_modality_mutation"),
   [`test_gate_orchestration.py:655-678`](../tests/test_gate_orchestration.py#L655-L678 "anchor:test_transaction_snapshot_and_fingerprint_reject_tensor_subclasses"),
   [`test_gate_orchestration.py:715-733`](../tests/test_gate_orchestration.py#L715-L733 "anchor:test_transaction_guard_rejects_zero_numel_storage_replacement"), and
   [`test_gate_orchestration.py:2032-2074`](../tests/test_gate_orchestration.py#L2032-L2074 "anchor:test_ceremony_rechecks_a_retained_packed_reference_before_grant").
   Context, protocol, package, and same-version source invalidation are covered by
   [`test_gate_ledger.py:254-276`](../tests/test_gate_ledger.py#L254-L276 "anchor:test_pass_is_bound_to_protocol_version_and_capability_context"),
   [`test_gate_ledger.py:279-296`](../tests/test_gate_ledger.py#L279-L296 "anchor:test_v5_pass_without_frozen_transaction_inputs_reads_stale"),
   [`test_gate_ledger.py:320-352`](../tests/test_gate_ledger.py#L320-L352 "anchor:test_burned_v4_rows_read_stale_not_current_trust"), and
   [`test_gate_ledger.py:362-369`](../tests/test_gate_ledger.py#L362-L369 "anchor:test_contextual_pass_is_invalidated_by_package_version"),
   [`test_gate_ledger.py:1122-1149`](../tests/test_gate_ledger.py#L1122-L1149 "anchor:test_contextual_authority_and_token_bind_exact_dgx_source"),
   [`test_gate_ledger.py:1152-1179`](../tests/test_gate_ledger.py#L1152-L1179 "anchor:test_contextual_legacy_authority_without_dgx_source_reads_stale"), and
   [`test_gate_ledger.py:1182-1224`](../tests/test_gate_ledger.py#L1182-L1224 "anchor:test_same_version_source_change_invalidates_after_process_cache_reset").
3. **Same-context FAIL is sticky; automatic gating does not retry it into PASS
   without an identity change.** Stickiness is scoped to the same combination,
   artifact, current protocol/package/context, and survives both ComfyUI commit
   uncertainty and package-source drift; source identity constrains grants, not
   quarantine. An explicit ceremony may supersede it with a newer row. Lookup
   enforces this at
   [`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity"), and
   the automatic path accepts `fail` as terminal at
   [`auto_gate.py:276-500`](../src/dgx_monarch/nodes/auto_gate.py#L276-L500 "anchor:maybe_auto_gate").
   Coverage is
   [`test_gate_ledger.py:372-377`](../tests/test_gate_ledger.py#L372-L377 "anchor:test_fail_quarantine_is_sticky_across_commit_uncertainty"),
   [`test_gate_ledger.py:1182-1224`](../tests/test_gate_ledger.py#L1182-L1224 "anchor:test_same_version_source_change_invalidates_after_process_cache_reset"),
   [`test_gate_ledger.py:1227-1269`](../tests/test_gate_ledger.py#L1227-L1269 "anchor:test_foreign_source_row_cannot_displace_sticky_fail_or_revive_older_pass"), and
   [`test_gate_orchestration.py:1259-1285`](../tests/test_gate_orchestration.py#L1259-L1285 "anchor:test_persisted_fail_quarantines_fresh_model_before_setup").
4. **`auto` to explicit `on` stamping is one-directional.** A sibling
   grant is emitted only for `PASS`, all-rank active slab residency, a passing
   slab-vs-stock leg, and a vouched family. Explicit `on` never stamps the
   hardware-dependent omitted/auto sibling. Revocation is bounded by the same
   evidence: a `FAIL` reaches the sibling rows only when the cross-residency
   leg itself diverged, because that leg is the only part of a ceremony slab
   residency runs. A swap-lineage `FAIL` with no failing cross leg writes no
   sibling row at all, so the untested explicit-`on` capability keeps the
   preflight `RETESTING` denial and re-gates on next use instead of taking a
   sticky `FAIL` it never earned. An `INCONCLUSIVE` that found nothing to gate
   revokes the sibling rows in the ledger only. The automatic path's no-render
   form of that verdict (`nodes/gate_nothing_to_gate.py`) opens no retest and
   writes the exercised row alone, so it touches no sibling. The process cache denies the
   one context that ceremony exercised; the sibling contexts lose the retest
   guard's denial the ceremony opened on them and any session `PASS` the row
   revoked, and gain no denial. The first explicit-`on` or Fleet render of the
   combination then runs its own ceremony instead of taking a quarantine from a
   ceremony that never ran slab residency (see
   [`gate_inconclusive.py:317-331`](../src/dgx_monarch/nodes/gate_inconclusive.py#L317-L331 "anchor:session_denial_tokens")). A sibling `FAIL` row written before the cross-leg rule
   retires with the protocol and package binding above;
   [docs/TROUBLESHOOTING.md #81](TROUBLESHOOTING.md#81-explicit-slab-residency-still-reads-quarantined-after-a-lora-only-gate-fail) carries the operator recovery. Coverage for the
   cross-leg boundary is
   [`test_gate_orchestration.py:2180-2199`](../tests/test_gate_orchestration.py#L2180-L2199 "anchor:test_cross_residency_divergence_under_auto_revokes_the_explicit_on_sibling") and
   [`test_gate_orchestration.py:2202-2229`](../tests/test_gate_orchestration.py#L2202-L2229 "anchor:test_lazy_swap_failure_under_auto_leaves_the_explicit_on_sibling_untested"). The conditions are
   [`slab_proof.py:25-93`](../src/dgx_monarch/nodes/slab_proof.py#L25-L93 "anchor:_cycle_state") and
   [`gate_slab_siblings.py:12-79`](../src/dgx_monarch/nodes/gate_slab_siblings.py#L12-L79 "anchor:equivalent_slab_mode_contexts")
   and the rows are written at
   [`gate_verdict.py:236-279`](../src/dgx_monarch/nodes/gate_verdict.py#L236-L279 "anchor:publish_ceremony_verdict"). Positive,
   reverse, config-supplied-auto, and unvouched cases are covered by
   [`test_gate_orchestration.py:1774-1805`](../tests/test_gate_orchestration.py#L1774-L1805 "anchor:test_cross_mode_reference_passes_and_restores_slab")
   and
   [`test_gate_orchestration.py:2737-2751`](../tests/test_gate_orchestration.py#L2737-L2751 "anchor:test_pass_under_auto_stamps_the_explicit_on_context"),
   [`test_gate_orchestration.py:2754-2769`](../tests/test_gate_orchestration.py#L2754-L2769 "anchor:test_config_supplied_auto_stamps_only_the_explicit_on_variant"), and
   [`test_gate_orchestration.py:2772-2783`](../tests/test_gate_orchestration.py#L2772-L2783 "anchor:test_pass_with_unvouched_family_never_stamps"),
   with partial-rank refusal covered by
   [`test_gate_orchestration.py:3305-3339`](../tests/test_gate_orchestration.py#L3305-L3339 "anchor:test_explicit_slab_without_all_rank_residency_never_passes_or_crosses").
5. **CAPACITY never grants; generic OOM in the cross-residency reference leg
   remains ERROR then INCONCLUSIVE.** Only a typed capacity refusal is
   classified as `CAPACITY`: a `StockLoadCapacityError`, raised at a load or
   activation boundary, or a subclass of it such as the driver-side footprint
   refusal. The classifier matches it by isinstance, and by class name once
   Monarch wraps it. An errored or capacity-limited reference makes the verdict
   `INCONCLUSIVE`, even if the other comparisons pass. A capacity-skipped cross
   leg may also
   record a `CAPACITY_CERTIFIED` audit row carrying the byte-verify certificate
   summary for the slab side of the comparison. **That row grants nothing.** It
   attests only that the bytes compared in the slab are the checkpoint's own: by
   default at most three windows of 4096 bytes in each tensor, and every byte under
   `DGXM_SLAB_CERTIFY=full`. The stock
   reference did not run, so pixel fidelity is unproven and the verdict stays
   `INCONCLUSIVE`. Neither a certificate nor a consent
   can convert an INCONCLUSIVE into a PASS.
   Classification and verdict logic are
   [`mesh_safety.py:265-266`](../src/dgx_monarch/mesh_safety.py#L265-L266 "anchor:StockLoadCapacityError"),
   [`mesh_safety.py:269-272`](../src/dgx_monarch/mesh_safety.py#L269-L272 "anchor:is_stock_load_capacity_error"),
   [`driver_footprint.py:103-103`](../src/dgx_monarch/driver_footprint.py#L103-L103 "anchor:DriverFootprintCapacityError"), and
   [`gate_verdict.py:79-109`](../src/dgx_monarch/nodes/gate_verdict.py#L79-L109 "anchor:publish_ceremony_verdict"). A driver-side
   refusal raised inside a first-use leg is covered by
   [`test_driver_footprint_preflight.py:539-588`](../tests/test_driver_footprint_preflight.py#L539-L588 "anchor:test_a_gate_leg_reports_it_as_capacity_with_the_numbers_intact").
   Typed, wrapped, and generic-OOM cases are covered by
   [`test_gate_orchestration.py:2786-2805`](../tests/test_gate_orchestration.py#L2786-L2805 "anchor:test_capacity_refusal_stays_inconclusive_with_no_pass_grant"),
   [`test_gate_orchestration.py:2808-2820`](../tests/test_gate_orchestration.py#L2808-L2820 "anchor:test_wrapped_capacity_refusal_is_classified_but_grants_nothing"),
   [`test_gate_orchestration.py:2823-2836`](../tests/test_gate_orchestration.py#L2823-L2836 "anchor:test_generic_oom_in_reference_render_stays_inconclusive"),
   [`test_gate_orchestration.py:2948-2967`](../tests/test_gate_orchestration.py#L2948-L2967 "anchor:test_oom_during_stock_policy_apply_stays_inconclusive"), and
   [`test_gate_orchestration.py:2970-2981`](../tests/test_gate_orchestration.py#L2970-L2981 "anchor:test_oom_cross_leg_under_auto_stays_inconclusive").
6. **The cross-residency leg runs whenever worker reports prove coherent,
   policy-expected all-rank slab residency, including a vouched auto default.**
   The proof derives all-rank active state from one exact current cycle cohort,
   not driver prediction: every response must be a unique rank in the handle's
   world and bind that world plus the current setup generation. It refuses
   malformed, duplicate, stale, unexpected, unvouched, or partial residency before
   comparison at
   [`slab_proof.py:25-93`](../src/dgx_monarch/nodes/slab_proof.py#L25-L93 "anchor:_cycle_state") and
   [`slab_proof.py:96-179`](../src/dgx_monarch/nodes/slab_proof.py#L96-L179 "anchor:establish").
   For a valid proof, every worker must then leave slab before a fresh stock
   load at
   [`gate_cross_mode.py:162-172`](../src/dgx_monarch/nodes/gate_cross_mode.py#L162-L172 "anchor:run_cross_residency_reference"),
   called at
   [`gate_ceremony.py:359-373`](../src/dgx_monarch/nodes/gate_ceremony.py#L359-L373 "anchor:gather_ceremony_evidence").
   FSDP disables slab residency, and it takes a LoRA stack only with
   `lora_low_rss` on at
   [`fsdp.py:345-357`](../src/dgx_monarch/adapters/fsdp.py#L345-L357 "anchor:validate_fsdp_launch_loras"),
   so a no-LoRA FSDP ceremony has a separate exact proof rather than counting
   either risky lineage as run.
   Under a resolved FSDP capability only, every worker must hold the bound
   artifact identity, unload, independently load and shard the model, report a
   fresh non-slab `load`, and then reproduce the first clean-load output
   exactly. Missing identity, partial-rank evidence, reuse, unexpected slab
   residency, or generic no-LoRA worker metadata grants nothing. A divergence
   records FAIL for the exact FSDP context without misdiagnosing or toggling a
   LoRA/slab quarantine lever. The worker cycle, complete-rank proof, and
   verdict binding are
   [`gate_fsdp_cycle.py:59-204`](../src/dgx_monarch/actor/gate_fsdp_cycle.py#L59-L204 "anchor:run"),
   [`gate_fsdp.py:313-484`](../src/dgx_monarch/nodes/gate_fsdp.py#L313-L484 "anchor:establish"), and
   [`gate_verdict.py:111-258`](../src/dgx_monarch/nodes/gate_verdict.py#L111-L258 "anchor:publish_ceremony_verdict"), with coverage in
   [`test_gate_fsdp_cycle_unit.py:63-89`](../tests/test_gate_fsdp_cycle_unit.py#L63-L89 "anchor:test_fsdp_reload_cycle_proves_one_fresh_ready_non_slab_load"),
   [`test_gate_fsdp_proof.py:64-68`](../tests/test_gate_fsdp_proof.py#L64-L68 "anchor:test_fsdp_reload_proof_accepts_complete_exact_rank_evidence"), and
   [`test_gate_orchestration.py:2242-2273`](../tests/test_gate_orchestration.py#L2242-L2273 "anchor:test_fsdp_no_lora_clean_reload_can_earn_exact_capability_pass").
   Audited family-specific mixed-live classification and public precision
   admission remain adapter-owned; actor and gate code consume only their
   generic evidence contract at
   [`fsdp.py:158-158`](../src/dgx_monarch/adapters/fsdp.py#L158-L158 "anchor:classify_audited_live_precision") and
   [`fsdp.py:180-180`](../src/dgx_monarch/adapters/fsdp.py#L180-L180 "anchor:fsdp_precision_profile_is_admitted").
   Each FSDP injection runs only cheap quant and LoRA refusals before adapter
   and compile preparation. The sole authoritative live-precision scan runs
   after that preparation and immediately before the first FSDP parameter
   mutation; direct calls use the same path. This is enforced by
   [`store_fsdp.py:111-128`](../src/dgx_monarch/actor/store_fsdp.py#L111-L128 "anchor:validate_injection") and
   [`fsdp.py:369-430`](../src/dgx_monarch/adapters/fsdp.py#L369-L430 "anchor:apply_fsdp_capacity_mode"), with one-scan and same-patcher drift coverage in
   [`test_fsdp_capacity.py:1225-1252`](../tests/test_fsdp_capacity.py#L1225-L1252 "anchor:test_worker_runs_one_live_precision_scan_after_preparation"),
   [`test_fsdp_capacity.py:1255-1293`](../tests/test_fsdp_capacity.py#L1255-L1293 "anchor:test_worker_live_scan_observes_same_patcher_model_replacement"), and
   [`test_fsdp_capacity.py:1296-1328`](../tests/test_fsdp_capacity.py#L1296-L1328 "anchor:test_worker_live_scan_observes_dtype_mutation_during_compile_preparation").
   Normal stock/swap and slab/fresh comparisons route through the same
   fail-closed comparator at
   [`latent_identity.py:66-127`](../src/dgx_monarch/nodes/latent_identity.py#L66-L127 "anchor:compare_latents").
   A passing slab-versus-stock cross comparison cannot replace the same-residency
   repeat: v10 permits PASS only when A and B are also exactly identical. If the
   cross comparison passes but A/B diverges, the ceremony is INCONCLUSIVE and
   publishes only INCONCLUSIVE capability verdicts; an auto/vouched slab
   ceremony likewise stamps no sibling PASS authority. The explicit and
   auto/vouched production regressions are
   [`test_gate_orchestration.py:3561-3597`](../tests/test_gate_orchestration.py#L3561-L3597 "anchor:test_no_lora_cross_pass_cannot_override_explicit_slab_repeat_divergence") and
   [`test_gate_orchestration.py:3621-3658`](../tests/test_gate_orchestration.py#L3621-L3658 "anchor:test_no_lora_cross_pass_cannot_stamp_auto_vouched_slab_sibling_passes").
   A packed result is PASS-eligible only when both values use the exact direct
   ComfyUI `NestedTensor` class, expose the same nonempty modality count, and
   every leaf is an exact `torch.Tensor` that agrees in full shape, dtype,
   layout, device, finite status, and exact value. A wrapper or tensor
   subclass, same-named spoof, malformed wrapper, mixed representation,
   non-finite value, or structural mismatch grants nothing.
   Direct-wrapper parsing is
   [`latent_identity.py:7-55`](../src/dgx_monarch/nodes/latent_identity.py#L7-L55 "anchor:direct_nested_tensor_parts"), with component and type coverage in
   [`test_latent_identity.py:70-81`](../tests/test_latent_identity.py#L70-L81 "anchor:test_tensor_subclass_cannot_override_flat_or_packed_identity"),
   [`test_latent_identity.py:84-96`](../tests/test_latent_identity.py#L84-L96 "anchor:test_nested_latents_compare_every_modality_and_aggregate_diff"),
   [`test_latent_identity.py:112-126`](../tests/test_latent_identity.py#L112-L126 "anchor:test_nested_comparison_requires_the_exact_direct_wrapper_type"), and
   [`test_latent_identity.py:209-220`](../tests/test_latent_identity.py#L209-L220 "anchor:test_nonfinite_plain_or_nested_latents_never_grant_identity").
   Production normal, real-wrapper, cross-mode, and singleton non-finite regressions are
   [`test_gate_orchestration.py:1808-1827`](../tests/test_gate_orchestration.py#L1808-L1827 "anchor:test_nested_normal_ceremony_passes_and_serializes_without_latents"),
   [`test_gate_orchestration.py:1830-1850`](../tests/test_gate_orchestration.py#L1830-L1850 "anchor:test_real_comfy_nested_tensor_runs_identity_ceremony"),
   [`test_gate_orchestration.py:1954-1981`](../tests/test_gate_orchestration.py#L1954-L1981 "anchor:test_nested_slab_cross_mode_divergence_returns_stock_and_quarantines_slab"), and
   [`test_gate_orchestration.py:2077-2098`](../tests/test_gate_orchestration.py#L2077-L2098 "anchor:test_world1_nonfinite_nested_ceremony_fails_and_quarantines").
   The actor and driver apply the same exact-leaf rule at
   [`latent_outputs.py:62-95`](../src/dgx_monarch/actor/latent_outputs.py#L62-L95 "anchor:direct_nested_modalities") and
   [`latent_outputs.py:62-84`](../src/dgx_monarch/nodes/latent_outputs.py#L62-L84 "anchor:_validate_return_tensor"). Driver-side primary/denoised independence
   compares complete nonempty storage byte intervals, so shifted overlapping
   views cannot hide behind distinct storage objects; zero-length
   shared-storage detection uses public storage-object identity. The boundary is
   [`latent_outputs.py:115-135`](../src/dgx_monarch/nodes/latent_outputs.py#L115-L135 "anchor:_shares_storage"), covered for flat and packed outputs by
   [`test_adapter_remediation.py:913-942`](../tests/test_adapter_remediation.py#L913-L942 "anchor:test_shifted_distinct_storages_are_detected_as_aliases"),
   [`test_adapter_remediation.py:945-982`](../tests/test_adapter_remediation.py#L945-L982 "anchor:test_packed_empty_views_detect_shared_storage_without_false_positive"),
   [`test_sampling_dp.py:573-599`](../tests/test_sampling_dp.py#L573-L599 "anchor:test_sampler_leader_paths_reject_tensor_subclass_outputs"), and
   [`test_pipeline.py:983-993`](../tests/test_pipeline.py#L983-L993 "anchor:test_pipeline_rejects_tensor_subclass_outputs").
   Auto-active, policy-mismatch, failed-flip, fresh-load-ordering, and divergence
   cases are covered by
   [`test_gate_orchestration.py:2159-2177`](../tests/test_gate_orchestration.py#L2159-L2177 "anchor:test_cross_mode_divergence_fails_and_quarantines_slab")
   and
   [`test_gate_orchestration.py:2984-2997`](../tests/test_gate_orchestration.py#L2984-L2997 "anchor:test_cross_mode_refuses_a_worker_that_stayed_in_slab"),
   [`test_gate_orchestration.py:3000-3011`](../tests/test_gate_orchestration.py#L3000-L3011 "anchor:test_cross_mode_unloads_before_the_stock_reference"),
   [`test_gate_orchestration.py:3014-3041`](../tests/test_gate_orchestration.py#L3014-L3041 "anchor:test_cross_mode_fail_quarantines_slab_even_when_swaps_inconclusive"),
   [`test_gate_orchestration.py:3044-3055`](../tests/test_gate_orchestration.py#L3044-L3055 "anchor:test_both_levers_quarantine_when_both_findings_hold"), and
   [`test_gate_orchestration.py:3058-3082`](../tests/test_gate_orchestration.py#L3058-L3082 "anchor:test_cross_mode_triggers_on_worker_reported_residency"),
   plus the policy refusals at
   [`test_gate_orchestration.py:3203-3225`](../tests/test_gate_orchestration.py#L3203-L3225 "anchor:test_auto_unvouched_active_slab_is_a_policy_error"),
   [`test_gate_orchestration.py:3228-3255`](../tests/test_gate_orchestration.py#L3228-L3255 "anchor:test_auto_partial_unvouched_slab_cannot_pass"), and
   [`test_gate_orchestration.py:3258-3278`](../tests/test_gate_orchestration.py#L3258-L3278 "anchor:test_explicit_stock_context_refuses_unexpected_active_slab").
7. **A live ceremony diagnoses implicated levers; persisted FAIL always returns
   to the complete stock residency policy.** A slab-vs-stock divergence
   disables `slab_weights`; an in-mode lazy-swap
   divergence disables `lora_low_rss`; both findings disable both. Lever
   selection and attempted row detail are
   [`gate_verdict.py:179-279`](../src/dgx_monarch/nodes/gate_verdict.py#L179-L279 "anchor:publish_ceremony_verdict"). A later
   session reads the verdict and exact row together before setup, uses the
   lever list only as diagnosis, and dispatches that combination with both
   `slab_weights` and `lora_low_rss` off, plus `comfy_managed` when the graph
   carries it. The two residency levers go off on a per-dispatch clone, so
   other checkpoints on the same Init node keep their own; `comfy_managed`, a
   bootstrap policy, goes off for the whole Init node. Both happen at
   [`render_quarantine.py:78-200`](../src/dgx_monarch/nodes/render_quarantine.py#L78-L200 "anchor:_enforce_persisted_quarantine").
   Lever selection, successful row content, and exact-row recovery are covered by
   [`test_gate_orchestration.py:356-447`](../tests/test_gate_orchestration.py#L356-L447 "anchor:test_canonical_failure_quarantines_and_persists"),
   [`test_gate_orchestration.py:1259-1285`](../tests/test_gate_orchestration.py#L1259-L1285 "anchor:test_persisted_fail_quarantines_fresh_model_before_setup"),
   [`test_gate_orchestration.py:1288-1308`](../tests/test_gate_orchestration.py#L1288-L1308 "anchor:test_persisted_fail_lever_metadata_is_diagnostic_and_fails_closed"),
   [`test_gate_orchestration.py:1360-1389`](../tests/test_gate_orchestration.py#L1360-L1389 "anchor:test_persisted_quarantine_lookup_error_forces_both_paths_off"),
   [`test_gate_orchestration.py:1392-1419`](../tests/test_gate_orchestration.py#L1392-L1419 "anchor:test_persisted_fail_forces_all_risky_levers_off_via_real_ledger"),
   [`test_gate_orchestration.py:1422-1444`](../tests/test_gate_orchestration.py#L1422-L1444 "anchor:test_persisted_quarantine_skips_when_fail_was_superseded"),
   [`test_gate_orchestration.py:3014-3041`](../tests/test_gate_orchestration.py#L3014-L3041 "anchor:test_cross_mode_fail_quarantines_slab_even_when_swaps_inconclusive"),
   and [`test_gate_orchestration.py:3044-3055`](../tests/test_gate_orchestration.py#L3044-L3055 "anchor:test_both_levers_quarantine_when_both_findings_hold").
   The real submit path dispatching that clone, with the graph's own dict
   unchanged, is covered by
   [`test_gating_off_posture.py:163-222`](../tests/test_gating_off_posture.py#L163-L222 "anchor:test_the_submit_dispatches_the_quarantine_clone_with_gating_off"),
   and a measured FAIL leaving that dict unchanged under both the explicit and
   the automatic first-use origin by
   [`test_quarantine_scope.py:805-844`](../tests/test_quarantine_scope.py#L805-L844 "anchor:test_a_measured_fail_on_a_leaves_bs_levers").
8. **Fleet is fail-closed.** Fleet bypasses normal `run_render` gating, so only
   an exact separately scoped world-1 `pass` carries a risky-residency grant;
   every other state, lookup error, and source-manifest failure forces `slab_weights=False` and
   `lora_low_rss=False` for that call. Driver authorization is
   [`fleet_policy.py:28-164`](../src/dgx_monarch/nodes/fleet_policy.py#L28-L164 "anchor:_fleet_worker_policy"). The grant
   carries the exact source-bound Gate token. It is validated against context,
   world, policy, full requests, artifacts, selected-worker parity, and finally
   recomputed from the worker's source identity before load and adoption at
   [`mesh_residency.py:166-251`](../src/dgx_monarch/mesh_residency.py#L166-L251 "anchor:assert_fleet_residency_grant"),
   [`mesh_rpc.py:324-477`](../src/dgx_monarch/mesh_rpc.py#L324-L477 "anchor:verify_request_artifacts"),
   [`worker_authorization.py:9-65`](../src/dgx_monarch/actor/worker_authorization.py#L9-L65 "anchor:verify_sample_artifact_authorization"), and
   [`worker_authorization.py:147-157`](../src/dgx_monarch/actor/worker_authorization.py#L147-L157 "anchor:assert_resident_artifact_identity"),
   with production call order at
   [`sample_protocol.py:190-500`](../src/dgx_monarch/actor/sample_protocol.py#L190-L500 "anchor:run_sample").
   Driver and worker failures are covered by
   [`test_fleet.py:701-735`](../tests/test_fleet.py#L701-L735 "anchor:test_fleet_forces_stock_policy_until_exact_context_pass"),
   [`test_fleet.py:776-845`](../tests/test_fleet.py#L776-L845 "anchor:test_fleet_preserves_requested_policy_only_for_exact_context_pass"),
   [`test_fleet.py:848-870`](../tests/test_fleet.py#L848-L870 "anchor:test_fleet_omitted_slab_default_and_lookup_error_both_fail_closed"),
   [`test_fleet.py:873-973`](../tests/test_fleet.py#L873-L973 "anchor:test_fleet_dispatch_binds_authorized_policy_before_setup_and_submit"),
   [`test_runtime_remediation.py:508-545`](../tests/test_runtime_remediation.py#L508-L545 "anchor:test_direct_fleet_submit_marks_and_rejects_risky_unconditional_model"),
   [`test_runtime_remediation.py:548-596`](../tests/test_runtime_remediation.py#L548-L596 "anchor:test_fleet_grant_binds_full_unconditional_model_snapshot"),
   [`test_runtime_remediation.py:659-687`](../tests/test_runtime_remediation.py#L659-L687 "anchor:test_gate_swap_cycle_rejects_replacement_between_transitions"),
   [`test_runtime_remediation.py:690-728`](../tests/test_runtime_remediation.py#L690-L728 "anchor:test_fleet_replacement_between_authorization_and_submit_is_rejected"),
   [`test_runtime_remediation.py:731-771`](../tests/test_runtime_remediation.py#L731-L771 "anchor:test_fleet_grant_still_requires_selected_worker_parity"),
   [`test_runtime_remediation.py:774-803`](../tests/test_runtime_remediation.py#L774-L803 "anchor:test_worker_rechecks_fleet_grant_after_driver_preflight"),
   [`test_runtime_remediation.py:806-845`](../tests/test_runtime_remediation.py#L806-L845 "anchor:test_worker_binds_loaded_model_to_grant_after_execution_recheck"),
   [`test_fleet.py:1498-1526`](../tests/test_fleet.py#L1498-L1526 "anchor:test_fleet_source_manifest_failure_forces_stock_without_a_grant"), and
   [`test_runtime_remediation.py:1777-1814`](../tests/test_runtime_remediation.py#L1777-L1814 "anchor:test_fleet_grant_rejects_driver_worker_source_manifest_mismatch").
9. **`auto_gate=first_use` gates every normal sampler path before the user's
   render, and LoRA-less slab renders still gate.** KSampler, KSampler Advanced
   and Sampler Custom renders all reach it; a Sampler Custom proof replays the
   request's own call on the first two sigma steps, and a dual-model render
   proves both of its models in one ceremony. Omitted
   `slab_weights` remains risky even without a LoRA stack, except where a Worker
   then loads no slab: with `lora_low_rss` off, or with a family forced by
   `family_adapter`
   ([`residency_mode.py:165-187`](../src/dgx_monarch/residency_mode.py#L165-L187 "anchor:slab_expected"),
   [`test_slab_needs_lora_low_rss.py:114-137`](../tests/test_slab_needs_lora_low_rss.py#L114-L137 "anchor:test_the_slab_answer_is_the_one_the_workers_ladder_gives")).
   The sequential
   and pipeline paths prove or quarantine before submission. Risk selection and
   ordering are
   [`auto_gate.py:66-202`](../src/dgx_monarch/nodes/auto_gate.py#L66-L202 "anchor:auto_gate_context"),
   [`gate_proof_request.py:26-51`](../src/dgx_monarch/nodes/gate_proof_request.py#L26-L51 "anchor:proof_request"),
   [`auto_gate.py:276-500`](../src/dgx_monarch/nodes/auto_gate.py#L276-L500 "anchor:maybe_auto_gate"), and
   [`pipeline.py:346-444`](../src/dgx_monarch/nodes/pipeline.py#L346-L444 "anchor:_push_bound").
   LoRA-less slab gating and submit ordering are covered by
   [`test_gate_orchestration.py:1084-1137`](../tests/test_gate_orchestration.py#L1084-L1137 "anchor:test_the_slab_gate_follows_the_slab_a_worker_would_load"),
   [`test_first_use_custom_gate.py:54-96`](../tests/test_first_use_custom_gate.py#L54-L96 "anchor:test_each_custom_graph_gates_on_first_use_then_renders_and_skips_after"),
   [`test_first_use_dual_gate.py:71-107`](../tests/test_first_use_dual_gate.py#L71-L107 "anchor:test_the_ideogram_graph_gates_both_slots_on_first_use_then_renders_and_skips_after"),
   [`test_gate_orchestration.py:957-981`](../tests/test_gate_orchestration.py#L957-L981 "anchor:test_full_render_is_submitted_only_after_unproven_paths_are_quarantined"),
   [`test_pipeline.py:427-453`](../tests/test_pipeline.py#L427-L453 "anchor:test_pipeline_gates_before_first_unproven_submit_and_quarantines"), and the
   packed end-to-end first-use path at
   [`test_gate_orchestration.py:1853-1905`](../tests/test_gate_orchestration.py#L1853-L1905 "anchor:test_first_use_auto_gate_runs_production_nested_ceremony").
10. **The ledger resists concurrent writers, partial writes, and corrupt-row
    authority resurrection.** A `record()` append takes the advisory lock when
    it can, and a `RETESTING` append refuses to proceed without it. Every
    append repairs a torn tail and `fsync`s, as ledger row lifecycle step 2
    describes.
    Readers validate decoded-row schema and retain line positions: parseable
    negative rows remain denials, damage newer than an exact PASS yields
    `error`, and a later valid exact row heals older damage. Damage with no
    intact matching identity preserves the canonical `unknown`/`stale` state
    needed to re-prove that identity, but the same single-scan result marks a
    process-local PASS unsafe until healing. Existing ledgers that cannot be
    read raise a typed error rather than looking empty. The paths are
    [`gate_ledger.py:155-184`](../src/dgx_monarch/gate_ledger.py#L155-L184 "anchor:_valid_entry_schema"),
    [`gate_ledger.py:186-230`](../src/dgx_monarch/gate_ledger.py#L186-L230 "anchor:entries_with_integrity"),
    [`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity"), and
    [`gate_ledger_io.py:435-467`](../src/dgx_monarch/gate_ledger_io.py#L435-L467 "anchor:append_row").
    Torn-tail, 16-writer, unreadable-ledger, positional-healing, and schema
    regressions are
    [`test_runtime_remediation.py:28-41`](../tests/test_runtime_remediation.py#L28-L41 "anchor:test_gate_ledger_ignores_only_torn_jsonl_record"),
    [`test_gate_ledger.py:461-480`](../tests/test_gate_ledger.py#L461-L480 "anchor:test_record_concurrent_writers_preserve_every_row"),
    [`test_gate_ledger.py:771-785`](../tests/test_gate_ledger.py#L771-L785 "anchor:test_existing_ledger_read_error_is_not_clean_unknown"),
    [`test_gate_ledger.py:788-797`](../tests/test_gate_ledger.py#L788-L797 "anchor:test_damaged_newer_row_cannot_resurrect_an_older_pass"),
    [`test_gate_ledger.py:800-813`](../tests/test_gate_ledger.py#L800-L813 "anchor:test_unscoped_damage_does_not_pollute_an_absent_identity_state"),
    [`test_gate_ledger.py:816-825`](../tests/test_gate_ledger.py#L816-L825 "anchor:test_unscoped_damage_does_not_pollute_an_unmatched_identity_state"),
    [`test_gate_ledger.py:828-836`](../tests/test_gate_ledger.py#L828-L836 "anchor:test_later_exact_pass_heals_older_damage"), and
    [`test_gate_ledger.py:839-855`](../tests/test_gate_ledger.py#L839-L855 "anchor:test_non_dict_and_invalid_schema_rows_taint_older_positive_authority").
11. **Every risky normal render carries a dispatch-scoped grant, not merely a
    ledger PASS.** The grant binds the complete primary request and its detailed
    artifact set, effective policy, physical config, resolved topology/attention,
    setup generation/key, worker-policy key, and worker topology. A normal grant
    authorizes exactly the models its request names. A single-model grant binds
    one; a dual grant binds both slots under the dual combination key and
    artifact digest, and only a dual PASS mints it. A dual-model request never
    inherits primary-only evidence, and one the dual proof cannot reach
    (cfg-parallel, comfy-managed or `auto_gate=off`) is stamped complete
    stock residency, which a Worker under comfy-managed residency refuses
    (class P), since it has no stock to go back to; under FSDP, `auto_gate=first_use` refuses it (class P)
    and `auto_gate=off` stamps it stock
    ([`gate_dual.py:190-234`](../src/dgx_monarch/nodes/gate_dual.py#L190-L234 "anchor:authorize_dual"), [`test_first_use_dual_gate.py:138-171`](../tests/test_first_use_dual_gate.py#L138-L171 "anchor:test_a_conditional_lora_earns_a_dual_pass_and_a_grant_the_worker_accepts"), and
    [`test_first_use_dual_gate.py:174-205`](../tests/test_first_use_dual_gate.py#L174-L205 "anchor:test_the_worker_refuses_a_dual_grant_that_does_not_bind_both_slots")). Driver and
    worker preflight re-derive the bound values, while every normal request
    explicitly selects `required`, `stock`, `operator_off`, `gate_internal`, or
    `capacity_consent`; a missing/stale grant cannot fall through to risky auto
    defaults. `required` means exact current authority was found and attached;
    `stock` means the dispatch policy is non-risky or was forced fully stock;
    `gate_internal` is confined to artifact-bound ceremony renders;
    `capacity_consent` carries a one-dispatch capacity-rescue consent envelope
    with no gate token or ledger authority; and `operator_off` records the
    operator's explicit first-use-Gate bypass rather than asserting PASS.
    Authorization, setup binding, driver validation, and
    worker revalidation are
    [`gate_identity.py:346-485`](../src/dgx_monarch/nodes/gate_identity.py#L346-L485 "anchor:authorize_normal_render"),
    [`render_submit.py:237-493`](../src/dgx_monarch/nodes/render_submit.py#L237-L493 "anchor:_submit_render_guarded"),
    [`mesh_residency.py:97-163`](../src/dgx_monarch/mesh_residency.py#L97-L163 "anchor:assert_normal_render_residency_mode"),
    [`mesh_residency.py:254-398`](../src/dgx_monarch/mesh_residency.py#L254-L398 "anchor:assert_normal_render_residency_grant"),
    [`mesh_rpc.py:324-477`](../src/dgx_monarch/mesh_rpc.py#L324-L477 "anchor:verify_request_artifacts"), and
    [`worker_authorization.py:9-65`](../src/dgx_monarch/actor/worker_authorization.py#L9-L65 "anchor:verify_sample_artifact_authorization").
    Exact precedence/topology, ledger-read refusal, field tampering, and mode
    regressions are
    [`test_gate_orchestration.py:97-123`](../tests/test_gate_orchestration.py#L97-L123 "anchor:test_normal_render_authority_obeys_durable_and_session_precedence"),
    [`test_gate_orchestration.py:146-171`](../tests/test_gate_orchestration.py#L146-L171 "anchor:test_normal_render_pass_is_scoped_to_concrete_topology"),
    [`test_gate_orchestration.py:174-188`](../tests/test_gate_orchestration.py#L174-L188 "anchor:test_normal_render_ledger_read_error_never_uses_cached_pass"),
    [`test_gate_orchestration.py:191-205`](../tests/test_gate_orchestration.py#L191-L205 "anchor:test_normal_render_unscoped_damage_never_uses_cached_pass"),
    [`test_gate_orchestration.py:836-875`](../tests/test_gate_orchestration.py#L836-L875 "anchor:test_dual_model_render_never_reuses_primary_only_pass"),
    [`test_gate_orchestration.py:878-910`](../tests/test_gate_orchestration.py#L878-L910 "anchor:test_pipeline_dual_model_bypasses_primary_pass_and_forces_stock"),
    [`test_gate_orchestration.py:3422-3480`](../tests/test_gate_orchestration.py#L3422-L3480 "anchor:test_dual_model_authorization_never_mints_primary_only_grant"),
    [`test_runtime_remediation.py:144-148`](../tests/test_runtime_remediation.py#L144-L148 "anchor:test_an_unchanged_normal_residency_grant_is_accepted"),
    [`test_runtime_remediation.py:210-218`](../tests/test_runtime_remediation.py#L210-L218 "anchor:test_each_check_of_a_normal_residency_grant_refuses_on_its_own"),
    [`test_runtime_remediation.py:221-232`](../tests/test_runtime_remediation.py#L221-L232 "anchor:test_risky_normal_render_requires_driver_mode_and_grant"), and
    [`test_runtime_remediation.py:1708-1749`](../tests/test_runtime_remediation.py#L1708-L1749 "anchor:test_worker_rechecks_normal_grant_before_model_load").
12. **Process verdicts cannot resurrect a newly disproved durable PASS.** One
    copy-on-write publication covers normal, Fleet, and sibling tokens. Negative
    verdicts live in a non-evicting revocation map and outrank both the bounded
    positive cache and the ledger for this process. Every token includes the
    process-lifetime package-source manifest. Driver and
    worker processes therefore cannot exchange authority across same-version
    source identities. Automatic ceremonies publish
    PASS only after token-drift validation; waiters use one bounded single-flight
    claim without recursively acquiring its non-reentrant lock. Publication and
    precedence are
    [`gate_process_verdicts.py:16-42`](../src/dgx_monarch/nodes/gate_process_verdicts.py#L16-L42 "anchor:record_process_gate_verdicts"),
    [`gate_process_verdicts.py:77-82`](../src/dgx_monarch/nodes/gate_process_verdicts.py#L77-L82 "anchor:process_gate_verdict_locked"),
    [`auto_gate.py:205-273`](../src/dgx_monarch/nodes/auto_gate.py#L205-L273 "anchor:auto_gate_required"),
    [`auto_gate.py:276-500`](../src/dgx_monarch/nodes/auto_gate.py#L276-L500 "anchor:maybe_auto_gate"), and
    [`fleet_policy.py:28-164`](../src/dgx_monarch/nodes/fleet_policy.py#L28-L164 "anchor:_fleet_worker_policy").
    Damage-triggered cache refusal/reproof, unconsumable-PASS denial, Fleet
    refusal, bounded positive-cache eviction, and non-evicting denial are covered by
    [`test_gate_orchestration.py:208-233`](../tests/test_gate_orchestration.py#L208-L233 "anchor:test_auto_gate_ignores_cached_pass_when_ledger_damage_is_unhealed"),
    [`test_gate_orchestration.py:236-258`](../tests/test_gate_orchestration.py#L236-L258 "anchor:test_auto_gate_does_not_cache_unconsumable_pass_over_retesting"),
    [`test_gate_orchestration.py:3483-3558`](../tests/test_gate_orchestration.py#L3483-L3558 "anchor:test_damaged_real_ledger_cached_pass_requires_exact_reproof"),
    [`test_fleet.py:738-773`](../tests/test_fleet.py#L738-L773 "anchor:test_fleet_cached_pass_cannot_bridge_unhealed_ledger_damage"),
    [`test_gate_orchestration.py:913-936`](../tests/test_gate_orchestration.py#L913-L936 "anchor:test_auto_gate_session_cache_evicts_oldest_context") and
    [`test_gate_orchestration.py:939-953`](../tests/test_gate_orchestration.py#L939-L953 "anchor:test_process_denial_survives_bounded_positive_cache_pressure").
    After the durable RETESTING row and process-local INCONCLUSIVE publication,
    every ceremony establishes its exact setup and requires one setup-token-bound
    `provenance_baseline` from every unique rank before the first unload, load,
    render, or swap proof side effect. The same complete world and setup
    generation must report the driver's cached package-source digest
    again after the proof and policy-drift check, before any terminal process or
    ledger publication. An injected observer runs only after this mandatory
    check, so it cannot replace the cohort authority. The bracket is
    [`gate_provenance.py:70-166`](../src/dgx_monarch/nodes/gate_provenance.py#L70-L166 "anchor:ProofCohortAttestor") and
    [`gate_ceremony.py:258-379`](../src/dgx_monarch/nodes/gate_ceremony.py#L258-L379 "anchor:gather_ceremony_evidence"), covered by
    [`test_gate_orchestration.py:1595-1652`](../tests/test_gate_orchestration.py#L1595-L1652 "anchor:test_provenance_bracket_precedes_every_gate_pass_publication"),
    [`test_gate_orchestration.py:3661-3718`](../tests/test_gate_orchestration.py#L3661-L3718 "anchor:test_default_provenance_attestor_rejects_incomplete_or_mixed_cohort_preproof"),
    [`test_gate_orchestration.py:3721-3757`](../tests/test_gate_orchestration.py#L3721-L3757 "anchor:test_default_provenance_rpc_failure_never_publishes_a_terminal_row"),
    [`test_gate_orchestration.py:3760-3787`](../tests/test_gate_orchestration.py#L3760-L3787 "anchor:test_post_provenance_source_mismatch_cannot_publish_a_terminal_row"),
    [`test_gate_orchestration.py:3790-3822`](../tests/test_gate_orchestration.py#L3790-L3822 "anchor:test_post_provenance_rejects_setup_generation_drift_before_publication"),
    [`test_gate_orchestration.py:3825-3849`](../tests/test_gate_orchestration.py#L3825-L3849 "anchor:test_injected_provenance_observer_cannot_bypass_mandatory_cohort_check"),
    [`test_gate_orchestration.py:3852-3883`](../tests/test_gate_orchestration.py#L3852-L3883 "anchor:test_fresh_ceremony_establishes_setup_after_denial_before_pre_attestation"), and
    [`test_gate_orchestration.py:3886-3912`](../tests/test_gate_orchestration.py#L3886-L3912 "anchor:test_post_provenance_malformed_row_cannot_publish_a_terminal_row").
    Later normal and Fleet workers independently recompute the same source-bound
    token before model load. Source-token and driver/worker skew are covered by
    [`test_gate_ledger.py:1182-1224`](../tests/test_gate_ledger.py#L1182-L1224 "anchor:test_same_version_source_change_invalidates_after_process_cache_reset"),
    [`test_runtime_remediation.py:1777-1814`](../tests/test_runtime_remediation.py#L1777-L1814 "anchor:test_fleet_grant_rejects_driver_worker_source_manifest_mismatch"), and
    [`test_runtime_remediation.py:1817-1843`](../tests/test_runtime_remediation.py#L1817-L1843 "anchor:test_normal_grant_rejects_driver_worker_source_manifest_mismatch").
13. **v9 audit rows are permanent evidence and can never become authority.**
    Every consented bypass writes a `WAIVER` row naming what was waived, under
    which capability context, from which channel, and a certified rescue load
    writes a `CAPACITY_CERTIFIED` row carrying the certificate summary. Three
    independent checks exclude both from trust. They are
    written under a separate key namespace, so an audit row can never become
    the newest row for a gated combination and silently downgrade a live PASS
    to `unknown`; their `capability_context` carries a `record` discriminator
    no real trust context has, so no contextual lookup can select one; and
    their verdict strings are outside the recognized set, so even a crafted
    context yields no grant. The ledger's recording path constructs and
    validates audit rows. Callers must not write them by hand, because a
    malformed audit row could be treated as damage and invalidate an older
    PASS.
    A waived dispatch receives its stamp only after the process reserves
    space for the immutable facts needed to write its use row. When all 512
    slots are live, the next request
    stays unwaived and the ordinary worker guard refuses if it fires;
    active records are never evicted, and waived output cannot return without
    the records required for its permanent use row. This boundary is
    [`consent_waiver.py:243-296`](../src/dgx_monarch/nodes/consent_waiver.py#L243-L296 "anchor:stamp_request") and
    [`consent_waiver.py:306-331`](../src/dgx_monarch/nodes/consent_waiver.py#L306-L331 "anchor:_remember_audit"), covered by
    [`test_accuracy_waivers.py:761-774`](../tests/test_accuracy_waivers.py#L761-L774 "anchor:test_a_513th_outstanding_waived_dispatch_is_not_stamped").
    The vocabulary, builders and namespace are
    [`gate_audit_vocab.py:20-20`](../src/dgx_monarch/gate_audit_vocab.py#L20-L20 "anchor:AUDIT_KEY_PREFIX") and
    [`gate_audit.py:228-243`](../src/dgx_monarch/gate_audit.py#L228-L243 "anchor:record_waiver"), and the
    neutrality, non-damage, no-grant and no-displacement properties are covered
    by
    [`test_ledger_v9.py:272-294`](../tests/test_ledger_v9.py#L272-L294 "anchor:test_audit_context_can_never_equal_a_trust_context"),
    [`test_ledger_v9.py:297-309`](../tests/test_ledger_v9.py#L297-L309 "anchor:test_audit_rows_are_trust_neutral"),
    [`test_ledger_v9.py:312-321`](../tests/test_ledger_v9.py#L312-L321 "anchor:test_audit_rows_are_not_damage"),
    [`test_ledger_v9.py:324-331`](../tests/test_ledger_v9.py#L324-L331 "anchor:test_audit_context_lookup_never_grants"), and
    [`test_ledger_v9.py:334-351`](../tests/test_ledger_v9.py#L334-L351 "anchor:test_waiver_row_never_becomes_latest_for_a_gated_combo"), and
    [`test_gate_ledger.py:1292-1317`](../tests/test_gate_ledger.py#L1292-L1317 "anchor:test_source_failure_preserves_unscoped_diagnostics_and_audit_rows").
14. **A consent is an availability grant, never an accuracy grant.** A consent
    memo permits a residency change so a render can run. It does not establish
    output accuracy. It cannot clear a quarantine: the authoritative
    persisted decision is checked before residency is resolved, the memo is not
    consulted when that decision is FAIL, and the worker treats an explicit
    stock request as terminal regardless of any consent, so a stale or buggy
    driver push cannot rescue into a quarantined lever. The decision applies
    only within the same canonical capability context. A
    compatible FAIL remains the effective quarantine across later
    `INCONCLUSIVE` or `RETESTING` rows; only a newer explicit `PASS` from the
    current protocol, package, and source may clear it. A scoped FAIL also
    retires when the gate protocol or the package version moves, the same
    binding `gate_ledger` requires before it will select a row at all, so one
    rule governs both readers of these rows; an unscoped FAIL predates that
    binding, has none to compare, and stays. A FAIL stamped onto an
    explicit-slab sibling counts as evidence only when the cross-residency leg
    it names diverged, which is the rule the ceremony applies when it writes
    those rows. A PASS from context A
    cannot clear context B, and a foreign-source terminal row cannot mask the
    FAIL. Without a governing FAIL, `INCONCLUSIVE`, `RETESTING`, unreadable
    state, and damage still deny, except an `INCONCLUSIVE` that records only a
    stock reference that cannot load: a typed class C capacity refusal, slab
    legs that agreed, and no LoRA stack (DESIGN.md, "Where the ceremony cannot
    help"), and, since 1.5 (2026-12-31), an `INCONCLUSIVE` of a gate that
    compared nothing: its exercised row's `no_material` kind, or the
    `no_material_revocation` marker on the Fleet and explicit-on rows written
    with it, with no LoRA stack and no lever taken. That gate ran no slab
    residency, so it holds nothing against a rescue; the marker grants no gate
    skip. The newest row of each context decides: in one context a newer
    verdict that compared nothing supersedes an older unproven one, as a newer
    stock-reference row or PASS does; a FAIL that names its context is lifted
    only by a later bound PASS or a change of the gate-protocol or package
    version, and a FAIL that names none by no later run
    ([`test_consent_wiring.py:1864-1884`](../tests/test_consent_wiring.py#L1864-L1884 "anchor:test_the_newest_row_of_a_context_decides_and_only_a_pass_lifts_a_fail")).
    An explicit-on row such a gate writes, of any build, speaks for a
    residency it never ran: it never decides there, and beneath it only a
    liftable copy goes, a row another check copied there that is a denial on
    its own under this build, with the guard a later terminal row of the
    guard's own version closed. An older verdict a check run with
    `slab_weights` on left there stays
    ([`test_consent_wiring.py:1920-1936`](../tests/test_consent_wiring.py#L1920-L1936 "anchor:test_a_rendering_check_that_compared_nothing_leaves_an_explicit_on_denial_standing")),
    and so do a stamped PASS, a copy that reads clear and every other row of
    another build
    ([`test_consent_wiring.py:2037-2052`](../tests/test_consent_wiring.py#L2037-L2052 "anchor:test_a_check_that_compared_nothing_keeps_what_a_stamped_pass_lifted"),
    [`test_consent_wiring.py:2055-2090`](../tests/test_consent_wiring.py#L2055-L2090 "anchor:test_what_each_stamped_row_decides_under_a_check_that_compared_nothing")),
    and every ledger of one or two events, under three identities, reads by
    these rules
    ([`test_no_material_consent_enumeration.py:296-298`](../tests/test_no_material_consent_enumeration.py#L296-L298 "anchor:test_every_ledger_of_one_and_two_events_reads_by_the_rule")),
    three events before a release
    ([`test_no_material_consent_enumeration.py:301-305`](../tests/test_no_material_consent_enumeration.py#L301-L305 "anchor:test_every_ledger_of_up_to_three_events_reads_by_the_rule")).
    That reading is
    [`consent_quarantine.py:147-166`](../src/dgx_monarch/nodes/consent_quarantine.py#L147-L166 "anchor:compared_nothing"),
    covered by
    [`test_consent_wiring.py:1742-1751`](../tests/test_consent_wiring.py#L1742-L1751 "anchor:test_a_no_material_verdict_reads_clear_for_a_rescue") and
    [`test_consent_wiring.py:1754-1770`](../tests/test_consent_wiring.py#L1754-L1770 "anchor:test_the_marker_rides_only_the_revocation_rows_and_grants_no_skip");
    the capacity reading is
    [`consent_quarantine.py:126-144`](../src/dgx_monarch/nodes/consent_quarantine.py#L126-L144 "anchor:stock_reference_unavailable"),
    covered by
    [`test_consent_rescue_keeps_slab.py:494-501`](../tests/test_consent_rescue_keeps_slab.py#L494-L501 "anchor:test_the_consent_reader_reads_through_only_a_typed_capacity_settlement") and
    [`test_consent_rescue_keeps_slab.py:387-420`](../tests/test_consent_rescue_keeps_slab.py#L387-L420 "anchor:test_a_consented_capacity_inconclusive_keeps_slab_and_renders_under_it").
    A pre-gate rescue that reports stock residency owes no certificate only
    when an exact list contains one literal-stock slot report from every unique
    rank in the expected world. Partial, duplicate, malformed, or missing-slot
    evidence unloads the slot and raises the typed uncertified-load refusal; an
    observed subset can never excuse slab certification. The check is
    [`consent_rescue.py:92-149`](../src/dgx_monarch/nodes/consent_rescue.py#L92-L149 "anchor:record_rescue_row") and
    [`consent_rescue.py:152-167`](../src/dgx_monarch/nodes/consent_rescue.py#L152-L167 "anchor:_every_rank_took_stock"), covered by
    [`test_consent_wiring.py:994-1020`](../tests/test_consent_wiring.py#L994-L1020 "anchor:test_partial_duplicate_or_malformed_stock_rescue_evidence_is_refused").
    Pending/active API rows are projected against one such ledger scan, and
    a card whose first read is ambiguous is asked again under the load scope
    the refusal that raised it read, as `quarantine_decision_for_load` asks
    ([`consent_quarantine.py:446-457`](../src/dgx_monarch/nodes/consent_quarantine.py#L446-L457 "anchor:offer_decisions"),
    covered by
    [`test_consent_rescue_keeps_slab.py:517-549`](../tests/test_consent_rescue_keeps_slab.py#L517-L549 "anchor:test_the_card_is_offered_listed_and_accepted_after_a_capacity_verdict") and
    [`test_consent_rescue_keeps_slab.py:595-619`](../tests/test_consent_rescue_keeps_slab.py#L595-L619 "anchor:test_an_actor_offer_where_the_driver_holds_no_rank_becomes_a_card_to_accept")). GET
    hides denied or ambiguous rows without mutating them; accept rechecks and
    returns a conflict. It consumes the pending card and revokes the memo when
    the effective decision is a proven FAIL, including FAIL followed only by
    INCONCLUSIVE or RETESTING. An INCONCLUSIVE or RETESTING decision with no
    governing FAIL preserves that state.
    A later current-source PASS permits a fresh consent, and the older FAIL
    then stays in the ledger only as audit history. These rules are implemented in
    [`consent_quarantine.py:349-421`](../src/dgx_monarch/nodes/consent_quarantine.py#L349-L421 "anchor:quarantine_decisions") and
    [`consent_routes.py:78-107`](../src/dgx_monarch/nodes/consent_routes.py#L78-L107 "anchor:_live_rows"), and covered by
    [`test_consent_endpoints.py:506-524`](../tests/test_consent_endpoints.py#L506-L524 "anchor:test_accept_refuses_a_card_after_persisted_gate_fail"),
    [`test_consent_endpoints.py:527-548`](../tests/test_consent_endpoints.py#L527-L548 "anchor:test_consent_state_omits_quarantined_rows_without_mutating_them"),
    [`test_consent_endpoints.py:551-575`](../tests/test_consent_endpoints.py#L551-L575 "anchor:test_consent_state_uses_one_memo_snapshot_for_rows_and_quarantine"),
    [`test_consent_endpoints.py:578-596`](../tests/test_consent_endpoints.py#L578-L596 "anchor:test_fail_then_pass_allows_the_fresh_consent"),
    [`test_consent_endpoints.py:599-614`](../tests/test_consent_endpoints.py#L599-L614 "anchor:test_pass_in_another_capability_context_does_not_clear_fail"),
    [`test_consent_endpoints.py:617-648`](../tests/test_consent_endpoints.py#L617-L648 "anchor:test_unscoped_pass_cannot_clear_unscoped_fail_for_contextual_consent"),
    [`test_consent_endpoints.py:651-683`](../tests/test_consent_endpoints.py#L651-L683 "anchor:test_stale_contextual_pass_cannot_clear_compatible_historical_fail"),
    [`test_consent_endpoints.py:686-699`](../tests/test_consent_endpoints.py#L686-L699 "anchor:test_retesting_after_fail_preserves_quarantine_and_consumes_card"),
    [`test_consent_endpoints.py:702-723`](../tests/test_consent_endpoints.py#L702-L723 "anchor:test_inconclusive_after_fail_preserves_quarantine_and_revokes"),
    [`test_consent_endpoints.py:752-782`](../tests/test_consent_endpoints.py#L752-L782 "anchor:test_foreign_source_terminal_cannot_mask_older_fail"),
    [`test_consent_wiring.py:399-421`](../tests/test_consent_wiring.py#L399-L421 "anchor:test_unscoped_pass_cannot_clear_unscoped_fail_for_live_projection"),
    [`test_consent_wiring.py:424-449`](../tests/test_consent_wiring.py#L424-L449 "anchor:test_stale_contextual_pass_cannot_clear_fail_for_live_projection"), and
    [`test_consent_wiring.py:453-475`](../tests/test_consent_wiring.py#L453-L475 "anchor:test_foreign_source_terminal_cannot_mask_fail_for_live_projection").
    Consent memo schema 2 persists both current and legacy artifact aliases so
    an older-spelling FAIL cannot be missed. A memo file with any other schema,
    schema 1 included, reads as empty, including its standing auto-rescue bit,
    and is replaced on the next write; the operator must grant each consent again and
    re-enable auto-rescue if desired.
    Memo mutation fsyncs the replacement file and, after atomic rename, the
    containing directory. The rename applies the change, so every later read
    already sees the new memo. A directory-sync failure after it leaves only
    the durability unknown, and the store raises `ConsentStoreError` instead of
    reporting durable success; cancellation keeps its exact identity. A revoke
    therefore never reports durable success while the old grant might return
    after a crash. The standing toggle reads the memo back after that error,
    in either direction, and the memo as read decides: off writes its revoke
    row, on clears the eligible cards, and each answers 200 with a `notice`
    that the setting may not survive a power cut; a memo that still reads the
    old value answers 503, and an OFF then writes no revoke row. A memo whose
    bytes are not a memo reads as off, as for every reader; one the OS will not
    let the store read back at that moment was still replaced, so the change
    stands: the toggle answers that 200 with the `notice`, and an OFF writes
    its revoke row. Within one ComfyUI process, toggle
    changes take turns under one lock with a bounded wait; two processes that
    share one cache directory are not serialized. Those are the two cases
    where the ledger can call revoked a bypass in force: a power cut after an
    OFF so answered can bring the toggle back on behind its revoke row, and an
    ON and an OFF from two processes can overlap. An ON whose grant row lands
    within 1 s of its route's deadline, or after it, does not save, and an OFF
    that lands late stands and is logged once. The memo write after that check
    keeps to the same deadline: the wait for the memo's locks ends there, and
    the file is not replaced past it, so an ON that is late changes nothing
    and answers 503. An OFF posted meanwhile waits its turn for the toggle's
    lock: it is refused as another change under way only if the ON still holds
    it when that wait ends, and otherwise turns rescue off
    ([`consent_standing.py:61-82`](../src/dgx_monarch/nodes/consent_standing.py#L61-L82 "anchor:_save"),
    [`consent_standing.py:89-119`](../src/dgx_monarch/nodes/consent_standing.py#L89-L119 "anchor:_change"),
    [`consent_standing.py:122-142`](../src/dgx_monarch/nodes/consent_standing.py#L122-L142 "anchor:toggle"),
    covered by
    [`test_consent_endpoints.py:1652-1666`](../tests/test_consent_endpoints.py#L1652-L1666 "anchor:test_a_toggle_whose_memo_is_not_replaced_does_not_change_and_writes_no_revoke_row"),
    [`test_consent_endpoints.py:1669-1707`](../tests/test_consent_endpoints.py#L1669-L1707 "anchor:test_the_toggle_follows_its_memo_when_only_the_memos_directory_did_not_sync"),
    [`test_consent_endpoints.py:1710-1733`](../tests/test_consent_endpoints.py#L1710-L1733 "anchor:test_a_memo_that_does_not_decode_after_a_store_error_reads_as_off"),
    [`test_consent_endpoints.py:1736-1749`](../tests/test_consent_endpoints.py#L1736-L1749 "anchor:test_an_off_on_a_memo_the_os_will_not_read_changes_nothing_and_writes_no_revoke_row"),
    [`test_consent_endpoints.py:1752-1781`](../tests/test_consent_endpoints.py#L1752-L1781 "anchor:test_an_on_and_an_off_at_once_take_turns"),
    [`test_consent_endpoints.py:1784-1826`](../tests/test_consent_endpoints.py#L1784-L1826 "anchor:test_a_change_whose_route_gave_up_does_nothing"),
    [`test_consent_endpoints.py:1856-1894`](../tests/test_consent_endpoints.py#L1856-L1894 "anchor:test_an_on_whose_route_gave_up_does_not_turn_rescue_on_later"),
    [`test_consent_endpoints.py:1897-1926`](../tests/test_consent_endpoints.py#L1897-L1926 "anchor:test_an_off_whose_route_gave_up_still_turns_rescue_off_and_logs_it_once") and
    [`test_consent_endpoints.py:1929-1942`](../tests/test_consent_endpoints.py#L1929-L1942 "anchor:test_an_on_whose_grant_row_lands_inside_the_margin_does_not_save")).
    A memo the OS will not let the store read refuses every grant, revoke and
    toggle with `ConsentStoreError`, naming the file and the step that clears
    it, and changes nothing. A memo read whole whose bytes are not a memo
    holds no grant anyone can honor: the next grant, revoke or toggle keeps
    those bytes as `consent_memo.json.corrupt-<n>` (never replacing an earlier
    one), logs at ERROR that every earlier grant is gone, and starts an empty
    memo, which fails safe. A reader treats either as holding no grant and
    logs it once. The publication boundary is
    [`consent_memo_file.py:181-213`](../src/dgx_monarch/consent_memo_file.py#L181-L213 "anchor:write_atomic") and
    [`consent_memo_file.py:216-230`](../src/dgx_monarch/consent_memo_file.py#L216-L230 "anchor:fsync_parent"), covered by
    [`test_consent_store.py:124-142`](../tests/test_consent_store.py#L124-L142 "anchor:test_directory_fsync_failure_after_replace_is_loud") and
    [`test_consent_store.py:145-167`](../tests/test_consent_store.py#L145-L167 "anchor:test_directory_fsync_cancellation_is_not_recast_as_success").
    A ceremony FAIL that quarantines a lever also revokes the class C memo that
    covered it, reading the memo under the same locks as the write: a memo that
    cannot be read is an ERROR naming the checkpoint and the memo, never a read
    of no grant, since the disproved grant would be live again once the
    quarantine lifts. A class K accuracy waiver clears a math guard rather than a
    lever and is not revoked. Both rows remain on disk: the waiver records what
    was allowed; the FAIL
    records what was later proven unsafe and governs trust lookup. Quarantine
    after a certified load fails is covered by
    [`test_ledger_v9.py:611-634`](../tests/test_ledger_v9.py#L611-L634 "anchor:test_a_certified_load_that_later_fails_still_quarantines").
15. **An approximate attention kernel skips the ceremony instead of passing
   it.** The ceremony compares residency under one kernel, so it cannot judge an
   approximate one. Under the Sol-Attn kernel no ceremony runs, no ledger row is
   written, and no lever is quarantined; the automatic path logs one INFO line
   and grants nothing, and the explicit Gate node reports `NOT RUN`, or raises
   under `strict`. Risky residency therefore renders fully stock, and the render
   still needs its class-K accuracy waiver. The skip is
   [`sol_attention.py:177-183`](../src/dgx_monarch/adapters/sol_attention.py#L177-L183 "anchor:sol_ceremony_skip_reason"),
   the automatic path is
   [`auto_gate.py:143-146`](../src/dgx_monarch/nodes/auto_gate.py#L143-L146 "anchor:auto_gate_context"),
   and the node's NOT RUN branch is
   [`gate_node.py:118-129`](../src/dgx_monarch/nodes/gate_node.py#L118-L129 "anchor:gate"),
   covered by `tests/test_accuracy_waivers.py` and `tests/test_sol_attention.py`.

## Grant paths

- A normal-render grant is created only from an exact current PASS and binds
  to the immutable request and setup snapshot. It is rechecked during
  driver artifact preflight, worker request preflight (including a local
  source-token recomputation), and resident-model
  adoption. A dual grant binds both model slots and comes only from a dual
  PASS; the Worker recomputes its key and digest from the request's two specs
  ([`mesh_residency.py:254-406`](../src/dgx_monarch/mesh_residency.py#L254-L406 "anchor:assert_normal_render_residency_grant")).
  A dual-model request with `auto_gate=off` uses a stock-policy clone. Stock, Gate-internal, capacity-consent, and explicit
  operator-off paths carry their own mode stamps and cannot be mistaken for a
  required grant. The
  dual-model policy, mint, setup-generation attachment, and three validation
  boundaries are
  [`gate_identity.py:288-301`](../src/dgx_monarch/nodes/gate_identity.py#L288-L301 "anchor:model_for_request"),
  [`gate_identity.py:346-485`](../src/dgx_monarch/nodes/gate_identity.py#L346-L485 "anchor:authorize_normal_render"),
  [`render_submit.py:237-493`](../src/dgx_monarch/nodes/render_submit.py#L237-L493 "anchor:_submit_render_guarded"),
  [`mesh_rpc.py:324-477`](../src/dgx_monarch/mesh_rpc.py#L324-L477 "anchor:verify_request_artifacts"),
  [`worker_authorization.py:9-65`](../src/dgx_monarch/actor/worker_authorization.py#L9-L65 "anchor:verify_sample_artifact_authorization"), and
  [`worker_authorization.py:147-157`](../src/dgx_monarch/actor/worker_authorization.py#L147-L157 "anchor:assert_resident_artifact_identity"), with source-skew coverage in
  [`test_runtime_remediation.py:1817-1843`](../tests/test_runtime_remediation.py#L1817-L1843 "anchor:test_normal_grant_rejects_driver_worker_source_manifest_mismatch").

- A persisted runtime grant exists only when contextual lookup selects a
  current row and returns `pass` for a known matching ComfyUI commit and
  package-source manifest. The exact selection checks are
  [`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity"), with
  coverage in
  [`test_gate_ledger.py:222-235`](../tests/test_gate_ledger.py#L222-L235 "anchor:test_lookup_semantics"),
  [`test_gate_ledger.py:254-276`](../tests/test_gate_ledger.py#L254-L276 "anchor:test_pass_is_bound_to_protocol_version_and_capability_context"),
  [`test_gate_ledger.py:355-359`](../tests/test_gate_ledger.py#L355-L359 "anchor:test_recorded_unknown_commit_never_grants_pass"),
  [`test_gate_ledger.py:362-369`](../tests/test_gate_ledger.py#L362-L369 "anchor:test_contextual_pass_is_invalidated_by_package_version"), and
  [`test_gate_ledger.py:1182-1224`](../tests/test_gate_ledger.py#L1182-L1224 "anchor:test_same_version_source_change_invalidates_after_process_cache_reset").
- For automatic first use, `unknown`, `stale`, or uncached `inconclusive` starts
  the canonical ceremony before the full render. A returned PASS is discarded
  if the artifact/context token changed during that ceremony. This is enforced
  at [`auto_gate.py:276-500`](../src/dgx_monarch/nodes/auto_gate.py#L276-L500 "anchor:maybe_auto_gate") and
  covered by
  [`test_gate_orchestration.py:755-779`](../tests/test_gate_orchestration.py#L755-L779 "anchor:test_inconclusive_auto_gate_retries_only_after_context_changes")
  and [`test_gate_orchestration.py:805-833`](../tests/test_gate_orchestration.py#L805-L833 "anchor:test_auto_gate_discards_pass_when_ceremony_snapshot_changed").
- Session reuse is distinct from durable reuse. A successfully completed
  ceremony `PASS` can authorize its exact token in the current driver process
  when the single ledger scan says that bridging is safe (for example, an
  exact PASS whose ComfyUI commit is unknown). It cannot bridge unhealed
  damage, a source mismatch, or an exact `RETESTING` row. If a best-effort final PASS append fails
  after durable revocation, the process publishes an operational denial and
  uses stock residency rather than contradicting that revocation. This is
  enforced at
  [`auto_gate.py:276-500`](../src/dgx_monarch/nodes/auto_gate.py#L276-L500 "anchor:maybe_auto_gate") and, for the best-effort append,
  [`gate_verdict.py:271-289`](../src/dgx_monarch/nodes/gate_verdict.py#L271-L289 "anchor:publish_ceremony_verdict"), covered by
  [`test_gate_ledger.py:501-536`](../tests/test_gate_ledger.py#L501-L536 "anchor:test_retest_guard_atomically_denies_every_context_until_exact_finals"),
  [`test_gate_ledger.py:1152-1179`](../tests/test_gate_ledger.py#L1152-L1179 "anchor:test_contextual_legacy_authority_without_dgx_source_reads_stale"),
  [`test_gate_orchestration.py:3393-3419`](../tests/test_gate_orchestration.py#L3393-L3419 "anchor:test_known_commit_pass_can_be_session_cached_when_persistence_fails"), and
  [`test_gate_orchestration.py:236-258`](../tests/test_gate_orchestration.py#L236-L258 "anchor:test_auto_gate_does_not_cache_unconsumable_pass_over_retesting").
- An unknown-ComfyUI PASS follows the same session-only rule and never becomes
  a persisted reusable grant. That commit-specific boundary is covered by
  [`test_gate_orchestration.py:782-802`](../tests/test_gate_orchestration.py#L782-L802 "anchor:test_unknown_commit_pass_is_cached_only_for_this_process")
  and
  [`test_gate_ledger.py:355-359`](../tests/test_gate_ledger.py#L355-L359 "anchor:test_recorded_unknown_commit_never_grants_pass").
- Ordinary residency ceremonies attempt to record both normal distributed and
  Fleet world-1 contexts from one effective-policy snapshot. Only the guarded
  auto-to-on equivalence may add sibling rows: a sibling `PASS` needs the full
  `PASS` proof, a sibling `FAIL` needs the cross-residency leg to have
  diverged, and an `INCONCLUSIVE` revokes the siblings, which then read back
  as a retest. A `PASS` or `FAIL` whose slab leg never ran writes no sibling
  row. A ceremony under FSDP, with a LoRA or without, revokes and records only
  its own normal context (`fsdp_clean_reload_v1` without a LoRA); it cannot
  stamp Fleet or a residency sibling that the proof did not exercise. A
  dual-model ceremony writes no Fleet context either. This is enforced at
  [`gate_verdict.py:230-279`](../src/dgx_monarch/nodes/gate_verdict.py#L230-L279 "anchor:publish_ceremony_verdict") and
  [`gate_slab_siblings.py:12-79`](../src/dgx_monarch/nodes/gate_slab_siblings.py#L12-L79 "anchor:equivalent_slab_mode_contexts"), with coverage
  in [`test_gate_orchestration.py:1774-1805`](../tests/test_gate_orchestration.py#L1774-L1805 "anchor:test_cross_mode_reference_passes_and_restores_slab")
  and
  [`test_gate_orchestration.py:2737-2751`](../tests/test_gate_orchestration.py#L2737-L2751 "anchor:test_pass_under_auto_stamps_the_explicit_on_context"),
  [`test_gate_orchestration.py:2754-2769`](../tests/test_gate_orchestration.py#L2754-L2769 "anchor:test_config_supplied_auto_stamps_only_the_explicit_on_variant"), and
  [`test_gate_orchestration.py:2772-2783`](../tests/test_gate_orchestration.py#L2772-L2783 "anchor:test_pass_with_unvouched_family_never_stamps").

## Deny and quarantine paths

- A `RETESTING` row is a durable multi-context denial, and any newer malformed
  or invalid-schema row blocks older exact positive authority and process-cache
  bridging until a later exact valid row heals it (invariant 10). Fleet and
  normal authorization convert lookup errors, an unreadable ledger's typed read
  error included, to stock residency. The
  denial, positional scan, and fail-closed consumers are
  [`gate_ledger.py:155-184`](../src/dgx_monarch/gate_ledger.py#L155-L184 "anchor:_valid_entry_schema"),
  [`gate_ledger.py:186-230`](../src/dgx_monarch/gate_ledger.py#L186-L230 "anchor:entries_with_integrity"),
  [`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity"),
  [`gate_identity.py:346-485`](../src/dgx_monarch/nodes/gate_identity.py#L346-L485 "anchor:authorize_normal_render"), and
  [`fleet_policy.py:28-164`](../src/dgx_monarch/nodes/fleet_policy.py#L28-L164 "anchor:_fleet_worker_policy").
- Process-local FAIL, INCONCLUSIVE, and ERROR verdicts are retained separately
  from the bounded positive cache. They override an older durable PASS for
  normal and Fleet calls until a later successful exact ceremony atomically
  supersedes the same tokens. Copy-on-write publication and denial-first lookup
  are
  [`gate_process_verdicts.py:16-42`](../src/dgx_monarch/nodes/gate_process_verdicts.py#L16-L42 "anchor:record_process_gate_verdicts") and
  [`gate_process_verdicts.py:77-82`](../src/dgx_monarch/nodes/gate_process_verdicts.py#L77-L82 "anchor:process_gate_verdict_locked"), covered by
  [`test_gate_orchestration.py:97-123`](../tests/test_gate_orchestration.py#L97-L123 "anchor:test_normal_render_authority_obeys_durable_and_session_precedence") and
  [`test_gate_orchestration.py:939-953`](../tests/test_gate_orchestration.py#L939-L953 "anchor:test_process_denial_survives_bounded_positive_cache_pressure").

- `unknown`, `stale`, `inconclusive`, ceremony error, and token drift grant
  nothing. Ordinary automatic render and pipeline paths disable both unproved
  residency policies before submission. FSDP has no stock-residency equivalent
  inside the same topology, so its automatic path raises a typed refusal unless
  the exact clean-reload token is PASS. `INCONCLUSIVE` remains cached only to
  avoid a ceremony loop and never enables prefetch. An INCONCLUSIVE whose
  ceremony had no material to compare also grants nothing: its render is
  submitted with both levers off by the same per-dispatch authorization, but it
  takes no lever from other combinations in the process, because it disproved
  nothing about them. Since 1.5 (2026-12-31) the automatic path reaches that class without
  proof renders where the driver reads no LoRA stack and no slab residency:
  every rank unloads and loads the file inside the proof-cohort attestation,
  and the Workers' empty-stack swap-cycle stamps go through the same v12
  binding, `establish` and `classify` as a ceremony's; any other answer runs
  the full ceremony
  ([`gate_inconclusive.py:152-157`](../src/dgx_monarch/nodes/gate_inconclusive.py#L152-L157 "anchor:record_inconclusive"),
  [docs/TROUBLESHOOTING.md #66](TROUBLESHOOTING.md#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)). Later renders read that classification from
  one of two stores. In this process it is a memo the verdict publication
  refreshes in the same locked step, for whichever ceremony published last, so
  it can never contradict the denial it explains.
  Across processes it is the ledger row, which carries the classification and
  so grants the first-use skip under the whole identity the lookup already
  proves: combination, artifact bytes, comfy commit, capability context, gate
  protocol, release, and package-source manifest. A row without the classification, a retest
  guard, and damage newer than the row each keep the ceremony
  ([`gate_inconclusive.py:370-382`](../src/dgx_monarch/nodes/gate_inconclusive.py#L370-L382 "anchor:row_grants_skip")).
  Only the capability context the ceremony ran under is
  remembered; the Fleet scope and the explicit-on slab siblings revoked in the
  same transaction get no skip
  ([`gate_inconclusive.py:296-314`](../src/dgx_monarch/nodes/gate_inconclusive.py#L296-L314 "anchor:remember_kind")).
  This is enforced at
  [`common.py:304-386`](../src/dgx_monarch/nodes/common.py#L304-L386 "anchor:run_render"),
  [`auto_gate.py:205-273`](../src/dgx_monarch/nodes/auto_gate.py#L205-L273 "anchor:auto_gate_required"),
  [`auto_gate.py:276-500`](../src/dgx_monarch/nodes/auto_gate.py#L276-L500 "anchor:maybe_auto_gate"), and
  [`pipeline.py:346-444`](../src/dgx_monarch/nodes/pipeline.py#L346-L444 "anchor:_push_bound"), with
  coverage in
  [`test_gate_orchestration.py:755-779`](../tests/test_gate_orchestration.py#L755-L779 "anchor:test_inconclusive_auto_gate_retries_only_after_context_changes"),
  [`test_gate_orchestration.py:957-981`](../tests/test_gate_orchestration.py#L957-L981 "anchor:test_full_render_is_submitted_only_after_unproven_paths_are_quarantined"),
  and
  [`test_gate_orchestration.py:1486-1530`](../tests/test_gate_orchestration.py#L1486-L1530 "anchor:test_pipeline_gate_verdict_controls_remaining_depth").
- An aborted ordinary residency ceremony, including artifact drift, turns both
  policy levers off for its own combination before re-raising, with two
  exceptions. A live capacity-rescue consent that covers a render with no LoRA
  stack keeps both on, and a graph that declares FSDP and carries a LoRA stack
  keeps `lora_low_rss` on. An abort that a waivable class K guard raised takes
  no lever, and neither does one that a fault of the Worker fleet cut short
  before any comparison counted against the model. An aborted FSDP proof does not classify the failure as a
  residency quarantine. A residency ceremony whose request the render site's
  capacity checks refuse before its `RETESTING` row has not aborted: it writes
  one terminal INCONCLUSIVE row, publishes no process-local verdict and takes
  no lever, and the render it gates dispatches stock
  ([`gate_capacity_stop.py:109-168`](../src/dgx_monarch/nodes/gate_capacity_stop.py#L109-L168 "anchor:record_capacity_stop"),
  [`test_gate_capacity_stop.py:122-149`](../tests/test_gate_capacity_stop.py#L122-L149 "anchor:test_a_request_that_cannot_fit_runs_no_proof_render"),
  [`test_gate_capacity_stop.py:354-389`](../tests/test_gate_capacity_stop.py#L354-L389 "anchor:test_the_automatic_path_renders_stock_and_the_next_request_checks_again")).
  Early aborts, late post-A
  validation errors, and terminal A/B FAIL each attempt exactly one all-rank
  unload while retaining their exact cleanup authority. Two cases need no
  unload because the ceremony retains no residency: a clean reload
  the driver priced and refused before the ceremony's first durable side
  effect created no residency, and a fleet the driver already evicted releases
  its residency with its processes. Confirmation requires
  exactly one positive `unloaded` response per expected rank; partial or
  malformed responses fail closed. An unconfirmed unload attempts the idempotent
  DIRTY latch up to twice, then marks the handle defunct if the latch cannot publish;
  the path re-raises a typed refusal or preserves the original cancellation.
  Automatic token, scope, or ledger-state rejection of
  a provisional FSDP PASS performs the same cleanup on the exact ceremony
  handle before refusing the full render. The
  abort path, and the price that precedes it, are
  [`gate_ceremony.py:380-459`](../src/dgx_monarch/nodes/gate_ceremony.py#L380-L459 "anchor:gather_ceremony_evidence"),
  [`gate_ceremony.py:216-233`](../src/dgx_monarch/nodes/gate_ceremony.py#L216-L233 "anchor:gather_ceremony_evidence"),
  [`fsdp_reload_price.py:250-291`](../src/dgx_monarch/fsdp_reload_price.py#L250-L291 "anchor:price_fsdp_clean_reload") and
  [`gate_session.py:21-184`](../src/dgx_monarch/nodes/gate_session.py#L21-L184 "anchor:run_identity_ceremony"),
  [`gate_fsdp.py:184-243`](../src/dgx_monarch/nodes/gate_fsdp.py#L184-L243 "anchor:cleanup_aborted_fsdp_proof"),
  [`gate_fsdp.py:249-272`](../src/dgx_monarch/nodes/gate_fsdp.py#L249-L272 "anchor:cleanup_rejected_fsdp_pass"), and
  [`auto_gate.py:276-500`](../src/dgx_monarch/nodes/auto_gate.py#L276-L500 "anchor:maybe_auto_gate"), covered by
  [`test_gate_orchestration.py:2391-2427`](../tests/test_gate_orchestration.py#L2391-L2427 "anchor:test_aborted_fsdp_gate_unloads_every_rank_before_refusing"),
  [`test_gate_orchestration.py:2430-2458`](../tests/test_gate_orchestration.py#L2430-L2458 "anchor:test_aborted_fsdp_gate_latches_dirty_when_all_rank_unload_fails"),
  [`test_gate_orchestration.py:2461-2486`](../tests/test_gate_orchestration.py#L2461-L2486 "anchor:test_fsdp_terminal_fail_latches_dirty_when_final_unload_fails"),
  [`test_gate_orchestration.py:2489-2525`](../tests/test_gate_orchestration.py#L2489-L2525 "anchor:test_fsdp_cleanup_requires_complete_positive_all_rank_evidence"),
  [`test_gate_orchestration.py:2528-2562`](../tests/test_gate_orchestration.py#L2528-L2562 "anchor:test_fsdp_cleanup_retries_dirty_latch_then_retires_if_exhausted"),
  [`test_gate_orchestration.py:2565-2605`](../tests/test_gate_orchestration.py#L2565-L2605 "anchor:test_late_fsdp_validation_baseexception_unloads_once_and_preserves_identity"),
  [`test_gate_orchestration.py:2608-2638`](../tests/test_gate_orchestration.py#L2608-L2638 "anchor:test_late_fsdp_validation_exception_is_typed_after_exact_cleanup"),
  [`test_auto_gate_fsdp_refusal.py:99-161`](../tests/test_auto_gate_fsdp_refusal.py#L99-L161 "anchor:test_auto_rejected_fsdp_pass_cleans_exact_ceremony_handle"), and
  [`test_auto_gate_fsdp_refusal.py:164-192`](../tests/test_auto_gate_fsdp_refusal.py#L164-L192 "anchor:test_auto_rejected_fsdp_pass_respects_completed_shared_cleanup"), plus
  [`test_gate_fsdp_proof.py:207-246`](../tests/test_gate_fsdp_proof.py#L207-L246 "anchor:test_interrupted_cleanup_publication_latches_dirty_without_second_unload") and
  [`test_gate_orchestration.py:2719-2734`](../tests/test_gate_orchestration.py#L2719-L2734 "anchor:test_artifact_drift_in_cross_leg_aborts_and_forces_stock").
- Every fresh model load first publishes one process-rooted
  `FreshLoadOwnership` transaction, before FSDP pin or slab acquisition. Each
  child is handed into that exact owner, and the transaction records the exact
  `ModelStore`, slot attribute, and `StoredModel` candidate before slot
  publication. It disarms only after identity confirms that object in that
  slot. If recovery observes the exact publication, it adopts the resident's
  children instead of closing them beneath the model; otherwise the rooted
  transaction owns failed-load cleanup. The transaction is
  [`store_load_ownership.py:18-101`](../src/dgx_monarch/actor/store_load_ownership.py#L18-L101 "anchor:FreshLoadOwnership"),
  built on exact process-root publication and confirmation in
  [`slab_lifetime.py:103-110`](../src/dgx_monarch/actor/slab_lifetime.py#L103-L110 "anchor:prepublish_resource") and
  [`slab_lifetime.py:135-151`](../src/dgx_monarch/actor/slab_lifetime.py#L135-L151 "anchor:confirm_prepublished_resource").
  Instruction-boundary coverage includes
  [`test_store_ensure.py:31-83`](../tests/test_store_ensure.py#L31-L83 "anchor:test_partial_adoption_record_never_mistakes_an_empty_slot_for_publication"),
  [`test_store_ensure.py:263-316`](../tests/test_store_ensure.py#L263-L316 "anchor:test_fsdp_pin_call_return_interrupt_is_recovered_from_caller_handoff"),
  [`test_store_ensure.py:319-392`](../tests/test_store_ensure.py#L319-L392 "anchor:test_post_load_recovery_interrupt_retains_transaction_until_unload"),
  [`test_store_ensure.py:395-460`](../tests/test_store_ensure.py#L395-L460 "anchor:test_slot_publication_interrupt_adopts_exact_resident_for_safe_reuse"), and
  [`test_store_ensure.py:463-503`](../tests/test_store_ensure.py#L463-L503 "anchor:test_slab_load_return_interrupt_recovers_exact_caller_handoff").
- A failed model load whose cleanup cannot be confirmed leaves process-wide
  cleanup poison. Slab mappings and non-slab resources such as pinned FSDP
  checkpoints are retained at module scope rather than closed while Comfy may
  still refer to them; poison remains even when there is no concrete resource
  to retain. While any ownership or poison is pending, `ModelStore` refuses both
  model load and reuse. Cleanup prepublishes each normal-drop owner, and a
  failed-load path publishes its complete slab/non-slab batch before global
  unload/cache/collection or the first resource close; ownership is forgotten
  only after that exact `close()` returns
  normally. If ownership publication itself is interrupted, process poison is
  already latched and no destructive close begins; the worker must be recycled
  rather than treating the incomplete registry as reusable state.

  Retry authority ends before numeric descriptor release. A failed explicit
  global unload/cache/collection pass, FSDP alias unlink, or slab
  `mmap.close()` `BufferError` leaves the descriptor and mapping under known
  ownership and may be retried after another global unload. Before
  `os.close(fd)`, a checkpoint pin, slab arena, or temporary slab checkpoint
  source owner publishes an uncertain state and invalidates its stored numeric
  FD. Any error or interruption from that point is ambiguous even when a test
  hook knows whether the kernel released the descriptor: the worker never calls
  `close(2)` on that number again, refuses pointer/reuse claims where applicable,
  retains cleanup poison, and requires worker recycle. Retrying could close an
  unrelated resource that reused the same number. `WeightSlab` attempts its
  primary and annex arena closes independently, but one uncertain arena keeps
  the slab retained. Temporary Comfy slab hooks are protected by a separate
  prepublished restore guard. Both process-global attributes must again be the
  exact original objects before the guard releases the slab's close barrier.
  A failed or interrupted restore retains the guard and slab, and a later
  cleanup retries restoration before any arena close.

  A confirmed explicit global unload, cache cleanup, and collection retry may
  close only resources that remain retry-safe and clear their poison. If a
  retry reaches terminal descriptor uncertainty or otherwise remains blocked,
  reset the Attached mesh. Worker status exposes the generic
  `failed_load_cleanup_pending` flag, while
  `retained_failed_load_slabs` counts retained slabs and
  `retained_failed_load_resources` separately counts pins and other non-slab
  owners. FSDP pin construction additionally refuses before opening the
  checkpoint on non-Linux workers or Linux environments without
  `/proc/self/fd`; it never falls back to a racy path reopen. Failed-load
  integration, ownership, refusal, status, platform binding, and release are
  [`comfy_bridge.py:162-268`](../src/dgx_monarch/actor/comfy_bridge.py#L162-L268 "anchor:slab_load"),
  [`comfy_bridge.py:271-330`](../src/dgx_monarch/actor/comfy_bridge.py#L271-L330 "anchor:load_diffusion_model_slab"),
  [`model_store.py:238-323`](../src/dgx_monarch/actor/model_store.py#L238-L323 "anchor:ensure"),
  [`slab_lifetime.py:23-23`](../src/dgx_monarch/actor/slab_lifetime.py#L23-L23 "anchor:_RETAINED_FAILED_LOAD_SLABS"),
  [`slab_lifetime.py:29-29`](../src/dgx_monarch/actor/slab_lifetime.py#L29-L29 "anchor:_RETAINED_FAILED_LOAD_RESOURCES"),
  [`slab_lifetime.py:33-33`](../src/dgx_monarch/actor/slab_lifetime.py#L33-L33 "anchor:_FAILED_LOAD_CLEANUP_POISONED"),
  [`slab_lifetime.py:65-71`](../src/dgx_monarch/actor/slab_lifetime.py#L65-L71 "anchor:cleanup_pending"),
  [`slab_lifetime.py:113-125`](../src/dgx_monarch/actor/slab_lifetime.py#L113-L125 "anchor:retain_failed_load_resource"),
  [`slab_lifetime.py:154-196`](../src/dgx_monarch/actor/slab_lifetime.py#L154-L196 "anchor:_close_or_retain_after_explicit_unload"),
  [`slab_lifetime.py:199-203`](../src/dgx_monarch/actor/slab_lifetime.py#L199-L203 "anchor:close_or_retain_after_explicit_unload"),
  [`slab_lifetime.py:206-208`](../src/dgx_monarch/actor/slab_lifetime.py#L206-L208 "anchor:close_slab_or_retain_after_explicit_unload"),
  [`fsdp_checkpoint_pin.py:26-87`](../src/dgx_monarch/actor/fsdp_checkpoint_pin.py#L26-L87 "anchor:PinnedFsdpCheckpoint"),
  [`fsdp_checkpoint_pin.py:112-123`](../src/dgx_monarch/actor/fsdp_checkpoint_pin.py#L112-L123 "anchor:fsdp_reuse_matches_proof"),
  [`fsdp_checkpoint_pin.py:126-134`](../src/dgx_monarch/actor/fsdp_checkpoint_pin.py#L126-L134 "anchor:_require_linux_proc_fd"),
  [`fsdp_checkpoint_pin.py:137-150`](../src/dgx_monarch/actor/fsdp_checkpoint_pin.py#L137-L150 "anchor:_retain_prepublished_pin"),
  [`fsdp_checkpoint_pin.py:153-189`](../src/dgx_monarch/actor/fsdp_checkpoint_pin.py#L153-L189 "anchor:_discard_partial_fsdp_pin"),
  [`fsdp_checkpoint_pin.py:192-276`](../src/dgx_monarch/actor/fsdp_checkpoint_pin.py#L192-L276 "anchor:pin_fsdp_checkpoint"),
  [`slab_arena.py:68-96`](../src/dgx_monarch/actor/slab_arena.py#L68-L96 "anchor:_OwnedDescriptor"),
  [`slab_arena.py:108-201`](../src/dgx_monarch/actor/slab_arena.py#L108-L201 "anchor:_SlabHookRestore"),
  [`slab_arena.py:204-227`](../src/dgx_monarch/actor/slab_arena.py#L204-L227 "anchor:_finish_prepublished"),
  [`slab_arena.py:230-366`](../src/dgx_monarch/actor/slab_arena.py#L230-L366 "anchor:_Arena"),
  [`slab.py:87-156`](../src/dgx_monarch/actor/slab.py#L87-L156 "anchor:__init__"),
  [`slab.py:165-231`](../src/dgx_monarch/actor/slab.py#L165-L231 "anchor:_read_all"),
  [`slab.py:395-439`](../src/dgx_monarch/actor/slab.py#L395-L439 "anchor:close"),
  [`slab_lifetime.py:227-276`](../src/dgx_monarch/actor/slab_lifetime.py#L227-L276 "anchor:release_after_explicit_unload"),
  [`slab_lifetime.py:279-408`](../src/dgx_monarch/actor/slab_lifetime.py#L279-L408 "anchor:cleanup_failed_load"),
  [`model_store.py:364-413`](../src/dgx_monarch/actor/model_store.py#L364-L413 "anchor:_drop"),
  [`model_store.py:438-449`](../src/dgx_monarch/actor/model_store.py#L438-L449 "anchor:unload_all"),
  [`model_store.py:451-461`](../src/dgx_monarch/actor/model_store.py#L451-L461 "anchor:release_retained_cleanup"), and
  [`model_store.py:481-488`](../src/dgx_monarch/actor/model_store.py#L481-L488 "anchor:snapshot").
  Retention, refusal, and recovery are covered by
  [`test_slab.py:242-265`](../tests/test_slab.py#L242-L265 "anchor:test_close_attempts_annex_after_primary_arena_failure"),
  [`test_slab.py:1170-1181`](../tests/test_slab.py#L1170-L1181 "anchor:test_close_retains_live_export_until_retry"),
  [`test_slab.py:1184-1219`](../tests/test_slab.py#L1184-L1219 "anchor:test_arena_fd_close_uncertainty_is_terminal_and_never_retried"),
  [`test_slab.py:1222-1265`](../tests/test_slab.py#L1222-L1265 "anchor:test_partial_weight_slab_preserves_primary_and_retains_uncertain_arena"),
  [`test_slab.py:1420-1458`](../tests/test_slab.py#L1420-L1458 "anchor:test_slab_load_exposed_baseexception_has_durable_owner"),
  [`test_slab_instruction_handoffs.py:542-649`](../tests/test_slab_instruction_handoffs.py#L542-L649 "anchor:test_failed_hook_restore_guards_slab_until_later_confirmed_restore"),
  [`test_store_ensure.py:506-552`](../tests/test_store_ensure.py#L506-L552 "anchor:test_fsdp_pin_close_failure_blocks_reuse_until_exact_resource_retry"),
  [`test_store_ensure.py:555-609`](../tests/test_store_ensure.py#L555-L609 "anchor:test_fsdp_pin_fd_close_is_never_retried_after_release_then_raise"),
  [`test_store_ensure.py:612-657`](../tests/test_store_ensure.py#L612-L657 "anchor:test_fsdp_pin_fd_close_is_never_retried_after_fail_before_release"),
  [`test_store_ensure.py:720-773`](../tests/test_store_ensure.py#L720-L773 "anchor:test_failed_load_cleanup_baseexception_retains_owned_slab"),
  [`test_store_ensure.py:776-845`](../tests/test_store_ensure.py#L776-L845 "anchor:test_non_slab_failed_load_cleanup_poison_requires_confirmed_unload_retry"),
  [`test_store_ensure.py:848-895`](../tests/test_store_ensure.py#L848-L895 "anchor:test_failed_load_resource_stays_open_until_global_cleanup_is_confirmed"),
  [`test_store_ensure.py:898-970`](../tests/test_store_ensure.py#L898-L970 "anchor:test_cleanup_failed_load_prepublishes_and_retains_the_whole_failed_batch"),
  [`test_store_ensure.py:973-1024`](../tests/test_store_ensure.py#L973-L1024 "anchor:test_cleanup_failed_load_publication_interruption_latches_process_poison"),
  [`test_store_ensure.py:1027-1052`](../tests/test_store_ensure.py#L1027-L1052 "anchor:test_retained_only_cleanup_failure_latches_poison"),
  [`test_store_detect_options.py:893-975`](../tests/test_store_detect_options.py#L893-L975 "anchor:test_partial_pin_close_failure_preserves_primary_and_retains_cleanup"), and
  [`test_store_detect_options.py:1025-1085`](../tests/test_store_detect_options.py#L1025-L1085 "anchor:test_partial_pin_unlink_failure_retains_fd_until_explicit_cleanup").
  The platform prerequisite is covered by
  [`test_store_detect_options.py:743-791`](../tests/test_store_detect_options.py#L743-L791 "anchor:test_fsdp_pin_requires_linux_proc_fd_before_open_or_alias_creation").

## Version-burn policy

Increment `GATE_PROTOCOL_VERSION` whenever the ceremony or meaning of a trusted
PASS changes. A burn makes older contextual PASS grants stale;
sticky FAIL applies only after current protocol/package/context selection. The
policy and selector are
[`gate_ledger.py:52-52`](../src/dgx_monarch/gate_ledger.py#L52-L52 "anchor:GATE_PROTOCOL_VERSION") and
[`gate_ledger.py:256-272`](../src/dgx_monarch/gate_ledger.py#L256-L272 "anchor:lookup_with_integrity"), and the
v4/v5/v6-to-v7 history, the v7-to-v8, v8-to-v9, and v9-to-v10 burns are covered by
[`test_gate_ledger.py:279-296`](../tests/test_gate_ledger.py#L279-L296 "anchor:test_v5_pass_without_frozen_transaction_inputs_reads_stale") and
[`test_gate_ledger.py:299-317`](../tests/test_gate_ledger.py#L299-L317 "anchor:test_divergent_v6_lineages_read_stale_under_current_protocol"),
[`test_gate_ledger.py:933-962`](../tests/test_gate_ledger.py#L933-L962 "anchor:test_v7_pass_without_fsdp_clean_reload_reads_stale_under_v8"),
[`test_gate_ledger.py:965-993`](../tests/test_gate_ledger.py#L965-L993 "anchor:test_v8_pass_without_the_byte_verify_rule_reads_stale_under_v9"),
[`test_gate_ledger.py:1094-1119`](../tests/test_gate_ledger.py#L1094-L1119 "anchor:test_v9_cross_mode_pass_without_repeat_identity_reads_stale_under_v10"), and
[`test_gate_ledger.py:320-352`](../tests/test_gate_ledger.py#L320-L352 "anchor:test_burned_v4_rows_read_stale_not_current_trust").
The v11-to-v12 burn is covered by
[`test_gate_ledger.py:996-1022`](../tests/test_gate_ledger.py#L996-L1022 "anchor:test_v11_pass_reads_stale_under_v12").

One bump carries every new row shape and PASS-semantic change at once. v9
introduces the `WAIVER` and `CAPACITY_CERTIFIED` audit rows together, with every
field they carry and the two class-K waiver kinds of that release. v10 burns v9
because a v9 cross-mode PASS need not prove its same-residency A/B repeat and v9
authority binds neither the package-source manifest nor the source-matched
proof cohort. Each protocol version has one meaning. A later semantic or
row-format change retires that version and requires a new number. v11 burns
v10 because it adds a class-K kind to the frozen
waiver vocabulary, `waive-known-wrong:sol-attn`, for an approximate attention
kernel that is not identity preserving. A row's audit
fields mean what the vocabulary of its protocol says they mean, so the member
ships with the bump rather than widening v10 after the fact. Every v10 PASS
re-proves once on first use. v12 burns v11 because the v11 slab-cycle proof
accepts a response count without binding each response to its exact
rank/world/current-generation cohort. v13 burns v12 because it adds a fourth
class-K kind to the frozen waiver vocabulary, `waive-known-wrong:shard-quant`,
for the sharded-quant scale bar; invariant 1 cites its burn test,
`test_v12_pass_reads_stale_under_v13`. v14 burns v13 because it adds `studio`
to the frozen consent-source vocabulary, so a Studio accept is recorded as
Studio's rather than as a panel click; invariant 1 cites its burn test,
`test_v13_pass_reads_stale_under_v14`. Rows written under a burned number stay
on disk and stay stale.


## Installation dependency checks

The installation procedure and CI use [the dependency checker](../tools/check_dependencies.py).
Its exception rules have one home in [troubleshooting entry 109](TROUBLESHOOTING.md#109-pip-check-reports-cusparselt-is-not-supported-on-this-platform).
Passing this check grants no model-gate verdict or hardware acceptance.

| Guard | Regression coverage |
|---|---|
| Unexpected pip output or exit status must fail. | [`test_check_dependencies.py:77-93`](../tests/test_check_dependencies.py#L77-L93 "anchor:test_other_results_fail_without_download") |
| Platform, package, download and installed-file mismatches must fail. | [`test_check_dependencies.py:96-118`](../tests/test_check_dependencies.py#L96-L118 "anchor:test_exception_requires_original_wheel") |
| CPU jobs must use the reviewed GitHub-hosted images. | [`test_release_surfaces.py:601-621`](../tests/test_release_surfaces.py#L601-L621 "anchor:test_public_source_has_no_hardware_route") |

Verified-update file ownership follows [troubleshooting entry 110](TROUBLESHOOTING.md#110-verified-update-refuses-color-matcher-test-files).
The color-matcher allowance applies to bundled test files only and grants
no model verdict or runtime-package exception.

| Guard | Regression coverage |
|---|---|
| The color-matcher layout must preserve the complete pinned payload digest without external reads. | [`test_update_color_matcher_layout.py:60-70`](../tests/test_update_color_matcher_layout.py#L60-L70 "anchor:test_complete_layout_keeps_pinned_digest_and_never_reads_external_paths") |
| Other owners, versions, paths, changed files and executable initializers remain rejected. | [`test_update_color_matcher_layout.py:78-122`](../tests/test_update_color_matcher_layout.py#L78-L122 "anchor:test_layout_refuses_every_other_shape") |
| Outside site-packages, only console scripts, the color-matcher 0.6.0 records and pip's bytecode for a record's own sources are accepted; every other external record still voids the record. | [`test_update_payload_ownership.py:251-257`](../tests/test_update_payload_ownership.py#L251-L257 "anchor:test_any_other_row_outside_site_packages_still_voids_the_record") |
| The one named shared test path counts at the pinned hash in either install order. | [`test_update_payload_ownership.py:305-312`](../tests/test_update_payload_ownership.py#L305-L312 "anchor:test_the_named_wheel_may_share_its_one_path_whichever_installs_last") |
| A missing shared copy refuses on the driver and in the Worker digest. | [`test_update_payload_ownership.py:315-330`](../tests/test_update_payload_ownership.py#L315-L330 "anchor:test_a_shared_path_that_vanished_refuses_and_asks_for_torchmonarch") |
| Any other owner, version, hash or pinned path remains rejected. | [`test_update_payload_ownership.py:341-360`](../tests/test_update_payload_ownership.py#L341-L360 "anchor:test_what_the_shared_path_rule_still_refuses") |
| Production package and module shadows remain rejected. | [`test_update_payload_ownership.py:60-64`](../tests/test_update_payload_ownership.py#L60-L64 "anchor:test_foreign_claim_cannot_shadow_or_overlap_pinned_package") |
| Worker attestation must still reject a changed initializer or direct pinned-file claim. | [`test_update_worker_attestation.py:192-197`](../tests/test_update_worker_attestation.py#L192-L197 "anchor:test_worker_attestation_still_rejects_color_matcher_shadow_or_false_claim") |
| Recovery must bind the original checkout, config and target independently of the fixed controller. | [`test_update_recovery_bootstrap.py:118-142`](../tests/test_update_recovery_bootstrap.py#L118-L142 "anchor:test_bound_original_refuses_drift") |
