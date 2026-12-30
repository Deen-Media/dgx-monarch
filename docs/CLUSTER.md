# cluster.toml reference

One file describes the whole cluster. Search order:

1. the Init node's `config_path` widget / `dgxm --config`
2. `$DGXM_CLUSTER_TOML`
3. `./cluster.toml`
4. `~/.config/dgx-monarch/cluster.toml`

If an explicit path does not exist, loading fails rather than falling back to
local mode. A file in this order that is not UTF-8, or that the account cannot
read, stops a mesh build, and any `dgxm` command that needs the file, with an
error that names it. A commented example ships as `cluster.example.toml`. `dgxm
setup` writes the file from a plan you review first; `dgxm init` is the legacy
interactive writer.

In cluster mode the Init node checks a fingerprint of the file's bytes on
every Queue, and any byte change, a comment included, retires the old fleet
before attaching a replacement. An edit the driver refuses keeps the old fleet
attached, and reverting the edit reuses it. That holds for the settings the
attach needs too: an empty `client_bind` or `transport_security`, or another
`client_bind`, which needs a ComfyUI restart because a session keeps the
transport address of its first attach. A fault that only the hosts can show,
such as a host ssh cannot reach or a Worker on another torchmonarch, is found
after the old fleet has stopped, so run `dgxm doctor` on an edited `[[hosts]]`
list before the next Queue. Another path is another fleet: an Init node that
names a second cluster file attaches a second fleet, and the first
one stays attached with the models it holds until it is reset (**Reset attached
mesh**, once for each fleet). A local mesh reads only `[worker_args]` and
`[monarch]`, and in local mode the Init node checks a fingerprint of those two
tables on every Queue. An edit to a key the Workers read retires the live local
fleet before attaching a replacement; an edit to `worker_vae_decode`, which
only the driver reads, keeps the fleet and the models it holds, and the Init
node arms the new value. A retired local fleet, after a Reset for example,
starts again on the file the Init node's `config_path` names. If the old
processes are not confirmed stopped, replacement is blocked to prevent two
fleets from holding models or rendezvous ports at once.

Unknown keys fail config loading at the root, in `[cluster]`, `[[hosts]]`,
`[worker_args]`, and every `[fabric.<name>]` table. The `[studio]` table is
the one exception: only `dgxm studio` commands check it, so a typo there
never stops a render. Unselected fabric profiles are checked too, which
catches misspelled security and transport settings before attach.

## Guided setup profiles

[CONCEPTS.md](CONCEPTS.md#operator-words) defines the profile names; this table
shows the settings each profile writes. Setup checks the hardware and treats
missing information as unknown:

| setup choice | settings written |
|---|---|
| `safe` | native latent RDMA off, and stock residency (`lora_low_rss = false`, `slab_weights = false`) on every hardware class |
| `balanced` (default) | the `safe` residency settings on discrete, mixed, or unidentified hardware; on a positively identified homogeneous UMA fleet it removes both residency keys, so the worker's model-aware defaults decide |
| `advanced` | only on a positively identified homogeneous UMA fleet: `lora_low_rss = true` and `slab_weights = true`; mixed and discrete fleets receive a typed refusal; when a host's GPU facts could not be read, the plan shows the `balanced` settings in their place and carries the blocker `profile_hardware_not_observed` |

Every choice also recommends topology `auto`, `auto_gate=first_use` and
pipeline depth 1 for the graph; setup shows these and never writes them into
`cluster.toml`. It never writes `operator_profile`, `comfy_managed`,
`compile_dit` or `load_profile`, or the profile name. Review the rendered diff to see every setting that will change.

All three choices write `auto_heal = true` and `rdma_latent_return = false`
(see [`[cluster]`](#cluster)). A dual-Spark render still runs: NCCL carries the
split and actor messages return the latent.

In cluster mode the identity gate's capability context binds a fingerprint of
the settings that can change math, residency or transport
([DESIGN.md](DESIGN.md) §5.2). Setup shows the old-to-new diff and warns
whenever applying it changes the file. Only a changed fingerprint makes
contextual PASS and INCONCLUSIVE rows ineligible until the gate checks the new
configuration. A sticky FAIL stays in force: no profile change or config rewrite
clears it.

### Re-running setup

A `dgxm setup --apply` over an existing file keeps what setup does not write
itself:

* every `[fabric.<name>]` table, unselected ones included;
* `[monarch]`, with its `[monarch.rdma]`, `host_targets` and
  `[monarch.diagnostics]` tables;
* `[studio]`;
* your own `[worker_args]` keys. The profile still sets or removes
  `lora_low_rss` and `slab_weights`, as the table above shows.

Setup writes `[cluster]` and `[[hosts]]` from its options on every run, so
pass the same `--comfy-dir` and host fields again. Keys it does not write
there, such as `rdma_min_bytes`, do not survive. It also picks
`fabric_profile` again, and a kept `[fabric.<name>]` table takes effect only
when `fabric_profile` names it, so pass `--fabric-profile` when setup would
pick another profile. Setup rewrites each kept table from its values, so
comments inside it are lost; the diff shows every change.

The plan lists the kept tables in `kept_tables` with the warning
`existing_config_overrides_kept`, the receipt counts them in a step of that
name, and the closing summary names them. A kept table must pass the same
checks as the rest of the file, for the hosts you list. One that fails, such
as a `host_targets` entry for a host you dropped, appears in `refused_tables`
and blocks the apply until you correct or remove it in the existing file. So
does a table that no release knows.
Setup also refuses an existing file that is not valid TOML, since it cannot
tell which tables the file holds. `dgxm init` and Studio's init action keep the
same tables over an existing file, all of `[worker_args]` included. They show the
difference and name each table that goes before they write: one that would not
load in the new file, or one that no release knows. A file that is not TOML
keeps nothing. Comments in a kept table go.

## `[cluster]`

| key | default | meaning |
|---|---|---|
| `client_bind` | none (**required** for any cluster-mode attach) | Monarch client bind on the driver's fabric IP, e.g. `tcp://192.0.2.11:0` (an RFC 5737 documentation address; use your own). It is required because the default transport advertises whatever the hostname resolves to: a loopback-only name is refused, and a LAN or Tailscale address takes the mesh off the fabric or times out the attach ([TROUBLESHOOTING #1](TROUBLESHOOTING.md#1-attach-fails-with-mesh_attach_config_timeout)). With two or more hosts a loopback address is refused, unless every host is on loopback. |
| `fabric_profile` | `single-node` | named NCCL/GLOO/UCX env set, see [Fabric profiles](#fabric-profiles). A multi-host file that omits this key or selects `single-node` is rejected, and a name with no shipped profile needs its own `[fabric.<name>]` table. |
| `transport_security` | none | `"trusted_fabric"` or absent; any other value fails the load. See [Worker transport security](#worker-transport-security). |
| `nccl_master_addr` | first host's IP | literal-IP rendezvous address for the data plane; with two or more hosts a loopback address is refused, unless every host is on loopback |
| `nccl_master_port` | `29777` | first of the rendezvous ports. A ComfyUI uses 16 of the 256 ports that start here, picked by its process id, one for each setup in turn; a Fleet, where every rank has a group of its own, uses the port 32 plus its rank above that one, on its own box. A port another fleet of the session holds, or that is in use on the driver's box, is passed over ([TROUBLESHOOTING #3](TROUBLESHOOTING.md#3-next-render-hangs-at-nccl-rendezvous-after-a-crash)). |
| `python` | `python3` | interpreter with torchmonarch and the ComfyUI dependencies, at the same path on every host |
| `comfy_dir` | auto-detect | ComfyUI root; per-host override via `hosts[].comfy_dir` |
| `rdma_latent_return` | `false` | leader latents return via one-sided RDMA read, size-gated by `rdma_min_bytes`. Keep it off by default; selected-rail qualification is limited to the [recorded scope](VALIDATION.md#native-rdma), with native cancellation and fabric-failure recovery untested; [DESIGN.md](DESIGN.md) §5.6 and [TROUBLESHOOTING #75](TROUBLESHOOTING.md#75-native-rdma-fails-at-qp-rtr-because-the-two-ends-selected-different-rails) are canonical. |
| `rdma_min_bytes` | `8388608` (8 MiB) | RDMA size gate: latents smaller than this return via messaging, not RDMA. |
| `ssh_key` | agent default | key for `dgxm` lifecycle commands |
| `auto_heal` | `true` | Before each attach, restart every Worker service when a probe sees one down; a host the probe cannot reach stops the attach instead. After the last attach attempt fails, restart them so the next ComfyUI session starts clean; a restart that cannot reach every host stops nothing, and one whose stop does not finish everywhere starts again every Worker it stopped, except on a host where an old Worker loop did not end. No automatic restart goes ahead while an actor runs on any host, or while a host cannot tell, since another ComfyUI may be rendering there; the error then names the host and asks for `dgxm restart`. When a failed bring-up's spawn may still be queued in a Worker loop that runs on while every host shows that bring-up's processes gone, the next render or Reset attached mesh restarts them once ([TROUBLESHOOTING #69](TROUBLESHOOTING.md#69-worker-bring-up-is-interrupted-during-spawn-rollback-or-client-lease-startup)). The one in-process attach retry does not depend on this key ([TROUBLESHOOTING #1](TROUBLESHOOTING.md#1-attach-fails-with-mesh_attach_config_timeout), [#2](TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach)). Set `false` to leave every restart to you. The driver still reaches every host over ssh before each attach, to read the id that host's Worker serves. |

## `[monarch]` (optional)

The integration validates these settings before runtime initialization.
`startup_timeout_s` defaults to `180` and accepts integers from `30` through
`3600`. After host attachment completes, ProcMesh initialization and actor
readiness share this observation budget. Host attachment and its configuration
push retain their separate existing timeouts and retry policy. A timeout is
not permission to reuse an unsettled mesh or restart a persistent Worker.
When the budget expires in cluster mode, the driver stops the processes it
spawned, and once that stop is confirmed the next render builds a fresh fleet
in the same ComfyUI session. Without that confirmation, renders refuse until
every host shows those processes gone ([TROUBLESHOOTING
#69](TROUBLESHOOTING.md#69-worker-bring-up-is-interrupted-during-spawn-rollback-or-client-lease-startup)).
Raise `startup_timeout_s` before you queue again if the budget was too short.
The edit does not touch the Worker units and needs no restart: only the driver
reads this budget, each time it builds a fleet. Monarch separately holds a
message to an actor that is still
starting for up to 30 s (`HYPERACTOR_PENDING_ACTOR_DELIVERY_TIMEOUT`); that hold
is upstream's default, not this budget, and raising `startup_timeout_s` does not
lengthen it ([measured start](VALIDATION.md#ownership-and-actor-start-review-2026-10-13)).

### `[monarch.rdma]`

These settings configure the native runtime independently of NCCL's fabric
profile. They do not enable latent RDMA: `cluster.rdma_latent_return` remains
`false`. [Selected-rail checks](VALIDATION.md#native-rdma) qualify only their
recorded workload/runtime/hardware; positive-step qualification is limited to the recorded at-threshold case and one full render.

| key | default | meaning |
|---|---|---|
| `target` | `""` | `nic:<device>`, `cpu:<numa>` or `gpu:<ordinal>`; empty uses upstream selection. A device name uses letters, digits, `_`, `.` and `-`, does not start with `-` or `.` and does not contain `..`; a number has no leading zeros. Native return needs a `nic:<device>` target for every participant ([DESIGN.md](DESIGN.md) §5.6). |
| `host_targets` | `{}` | Table mapping configured host names to `nic:<device>` overrides; any other value, empty included, fails config loading. Use each host's actual device name; names need not match between machines. A host without an entry uses `target`. |
| `peer_device_affinity` | `"match_name"` | `any`, `match_name`, or two or more disjoint groups, as in `groups:dev0,dev1|dev2,dev3`. Affinity describes allowed NIC pairings; it does not discover reachable subnets. |
| `max_nics_per_buffer` | `1` | Maximum registered NICs per buffer, `1..8`. An explicit NIC target pins the upstream manager to that NIC. |
| `qps_per_peer` | `1` | Native QPs per NIC route, `1..8`. |
| `min_stripe_size_kb` | `512` | Native minimum stripe size, `4..65536` KiB. |
| `application_chunks` | `1` | dgx-monarch's application transfer chunks, `1..8`; separate from native QP striping. |
| `allow_tcp_fallback` | `false` | Permit upstream TCP fallback. A fallback transfer never establishes native-RDMA acceptance. |
| `qp_init_timeout_s` | `30` | Native queue-pair initialization timeout, `1..300` seconds. |

NIC count × QPs × application chunks may not exceed `32`. Start qualification
with the defaults and an explicit NIC. Increase one dimension at a time only
after measuring the selected rail. Upstream's H100/GB200 defaults do not
establish a GB10 performance gain.

`benchmark/rdma_return_bench.py` provides a source-bound CPU staged-return
qualifier. Its `--preflight-only` mode gathers passive source/process facts
without importing Torch or Monarch. An authorized active run names the exact
commit and source manifest, configuration, return mode, and a new private
output path. `--driver-host` is optional; when given, it must name the host the
driver resolves to (below), or the run refuses. Before each of its two attaches
the run reads the id and the torchmonarch version every Worker loop serves, as
the driver does before every attach. A Worker that is down, or that runs
another torchmonarch, ends the run as `REFUSED` with nothing left on a Worker:

```bash
python -B benchmark/rdma_return_bench.py \
  --expect-sha FULL_COMMIT --expect-manifest SOURCE_MANIFEST \
  --config cluster.toml --driver-host CONFIGURED_HOST_NAME \
  --return-mode message --output /existing/private-directory/control.json
```

Messaging control requires native returns disabled. The separate native arm
requires explicit NIC targets on every host and no TCP fallback. Each policy
variation uses a fresh process. The qualifier owns its CPU actor processes and
tests threshold boundaries, reattachment and ownership settlement; it does not
replace the full sampling, cancellation or render-fidelity gates. An ambiguous
native result remains HOLD with backing retained: the held process goes on
renewing its actors' client lease, so do not wrap it in an external timeout
that kills it. Once that process is gone, its actors exit by themselves when
the lease runs out, 300 s after the last renewal by default. A HOLD whose
actors never became ready, or whose stop was not confirmed, holds no staged
return and renews nothing, so actors that are left exit by themselves too.

The policy is resolved per host before Monarch imports it, checked against
native configuration, and bound into transport identity. Each Worker and actor
uses its own `[[hosts]]` entry. The driver uses the entry whose `address` IP
equals the `client_bind` IP, the rule the qualifier also applies; when none
matches, as on a driver box without a Worker, it uses `target` and logs one
WARNING. With native return on, the driver checks every host's resolved target
before it starts any process. Conflicting ambient
environment variables are refused on every mesh build, in local mode too:
`OTEL_EXPORTER_OTLP_ENDPOINT` while export is off,
`OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`, `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` or
`OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` with export on or off, a `MONARCH_RDMA_*`
name the
policy does not set, and `DGXM_RDMA_QP_SPLIT` or another policy variable set to
a value other than the policy's. A Worker refuses to start on a mismatched
`DGXM_RDMA_QP_SPLIT`, the only one of these its environment filter keeps
([TROUBLESHOOTING #119](TROUBLESHOOTING.md#119-a-mesh-build-or-worker-start-refuses-on-an-ambient-environment-variable)).
A transport-policy change requires a fresh
process; it cannot change an already initialized RDMA manager safely. Preserve
Worker ownership and follow the reviewed update/restart procedure in
[Changing policy after install](#changing-policy-after-install). A failed native
read latches native return off until ComfyUI restarts, so later setups use
messaging
([TROUBLESHOOTING #115](TROUBLESHOOTING.md#115-a-render-fails-with-nativereturnlatchederror-and-later-renders-return-by-messaging)).

### `[monarch.diagnostics]`

`metrics = false` is the default. Enabling it publishes counters, histograms
and gauges through Monarch; observable instruments are unavailable in this
release. With it on, the driver, each actor and each Worker loop
publish two phase instruments, the counter `dgxm.phase.completed` and the histogram
`dgxm.phase.duration.seconds`, both labelled `phase`, `outcome` and
`return_mode` with the values in [Metrics reference](#metrics-reference), and
the occupancy gauges below. Local bounded phase timings remain advisory and
never prove transfer completion, cleanup or readiness.

`otlp_endpoint = ""` disables export. A configured HTTP(S) endpoint must have no
credentials, query, fragment or path other than a bare trailing `/` (the
exporter appends each signal's path, such as `/v1/metrics`) and requires
**`otlp_logs = true`** explicitly:
Monarch 0.8 exports upstream raw logs and spans as well as metrics to this
destination, and has no switch for spans alone. Every post carries the user
and host names, and the logs carry process command lines.
Those logs and spans may contain more than dgx-monarch's sanitized metric labels. Use an
operator-controlled collector and review disclosure requirements before
opting in.

Monarch fixes its export destination when its native runtime first loads.
ComfyUI's driver loads it when the first mesh is built, after installing the
endpoint, and actors and Workers receive the endpoint before they start. When
the driver cannot start a requested metrics or OTLP export, the mesh build
refuses with a typed error that names the reason, before any process starts.
`otlp_restart_required` means Monarch loaded before the endpoint was set, which
happens when you add or change the endpoint after a mesh was built: restart
ComfyUI. `ambient_otlp_endpoint_conflict` means `OTEL_EXPORTER_OTLP_ENDPOINT` in
the ComfyUI environment names another endpoint: make `otlp_endpoint` match it,
or unset the variable and restart ComfyUI. With export off, the same variable
refuses every mesh build
([TROUBLESHOOTING #119](TROUBLESHOOTING.md#119-a-mesh-build-or-worker-start-refuses-on-an-ambient-environment-variable)).
Removing a configured endpoint also needs a restart; until then every mesh build refuses and says so. An actor or Worker that cannot start a requested export logs
an ERROR with the reason and keeps running. A refused edit leaves the driver's
running export alone. When the driver accepts an edit but cannot stop the old
workers, for example because a render still holds them, it puts back that
fleet's policy and export; if the old exporter thread is still blocked in a
backend call, it cannot restart, the driver logs an ERROR, and
`monarch_diagnostics` reads `exporter_still_running` until the next mesh build.
`/dgxm/telemetry` reports the driver's export state as `monarch_diagnostics`,
beside the requested policy in `monarch_policy`.

The same `metrics = true` switch also exports ownership occupancy as Monarch
gauges. With `metrics = false`, the default, they do nothing: they
make no instrument and read no source. Each gauge reads the source of the
`/dgxm/metrics` series with the matching name:

| Gauge | `/dgxm/metrics` series | What it counts | Process |
| --- | --- | --- | --- |
| `dgxm.return.live_handoffs` | `dgxm_return_live_handoffs` | native handoffs a Worker actor still owns | actor |
| `dgxm.return.pending_read_jobs` | `dgxm_return_pending_read_jobs` | read leases: unresolved native reads; each pins its sample lease with read tokens until it settles | driver (actors report 0) |
| `dgxm.return.poison_owners` | `dgxm_return_poison_owners` | poisoned RDMA registration owners | driver, actor |
| `dgxm.mesh.active_leases` | `dgxm_mesh_active_leases` | sample leases on the reported fleet | driver |
| `dgxm.mesh.abandoned_samples` | `dgxm_mesh_abandoned_samples` | abandoned sample leases on the reported fleet | driver |
| `dgxm.native_return.latched` | `dgxm_native_return_latched` | 1 once native return is latched off; it never falls, and the latch clears only with a driver restart | driver (actors report 0) |

The thread that already exports phase metrics reads these levels at most once
a second and sets each gauge to the level it read, so a collector reads the
current level itself. No new thread, timer or service starts. A process that
has not loaded a source exports nothing for it. A return-ownership reading
whose lock is busy, or a mesh state that is unknown, leaves that gauge as it
was until the next sample. The mesh reading does not skip a busy lock: it
waits for the mesh registry lock, as the telemetry route does. When metrics
turn off, the gauges keep their last level. When they turn on again in the
same process, the new exporter sets every level at its first sample. In a CPU
test on 2026-11-17 a loopback collector read one stream per gauge, and read a
level changed while metrics were off at the first export after they came
back. A meter without gauges, or a gauge that fails, logs one DEBUG line and
leaves the phase metrics and renders running. The gauges reach a collector
only through `otlp_endpoint`.

`dgxm diagnostics --capabilities` explains the exact runtime's diagnostic
limits. A finite capture reads existing telemetry only:

```bash
dgxm diagnostics --host 127.0.0.1:8188 --duration-s 30 --output /absolute/private/capture.json
```

The destination directory must already exist; the command creates a new
mode-0600 file and refuses overwrites and symlinks. `--output` is required.
Captures are bounded by duration (`--duration-s`, default 30, 0.1 to 300
seconds), retained phase events (`--max-events`, default 4096, 1 to 20000) and
file size (`--max-bytes`, default 1048576, 65536 to 8388608); incomplete
coverage stays explicit. The command exits 0 for a complete capture, 3 for a
partial one, whose `capture.gaps` names what it missed, and 2 when it refuses
or cannot finish. Each phase is timed on the clock of the box it ran on, and
the capture reads its own start on that same clock, so a box whose clock is off
loses no phase, and neither does one whose clock is set while the capture runs.
The one exception is a clock set between the start and that box's first
snapshot, which can hide a phase from that moment or add an older one. A phase
that ended just before the start can appear. Phases of two boxes line up only
as well as their clocks agree. Attached-cluster admin, SQL and process-stack
capture remain unavailable because the upstream admin API does not return a
stoppable owned handle. The integration does not manufacture a Job around
persistent Workers to obtain those features; [DESIGN.md section
5.8](DESIGN.md#58-progress-logging-observability) records the facts behind that
decision.

### Metrics reference

`GET /dgxm/metrics` on the ComfyUI port serves Prometheus text drawn from the
same cached snapshot as `/dgxm/telemetry`, whatever `[monarch.diagnostics]`
says. A value that is missing or not a finite number is left out, not written
as zero. Phase and return series carry `scope="driver"` for the ComfyUI
process, or `scope="worker"` and `worker_index` for a Worker actor, its
position in the telemetry `workers` list counting from 0. Host series carry,
as `host`, the host name each actor reports. On a host with more than one GPU
each rank reports its own GPU, so the GPU series and the Worker actor's own
counters also carry `worker_index`, and the memory and rail series, which
describe the whole host, appear once per host, from the first rank with a
reading for each. No two lines share a series name and label set.

| Series | Labels | Value |
| --- | --- | --- |
| `dgxm_render_active` | none | 1 while a render runs, else 0 |
| `dgxm_render_step` | none | the latest sampler step the running render reported |
| `dgxm_render_sec_per_step` | none | seconds the latest counted sampler step took |
| `dgxm_telemetry_stale` | none | 1 when the route served its last good snapshot after a failed refresh |
| `dgxm_native_return_latched` | none | 1 once a failed native read has latched native return off until ComfyUI restarts |
| `dgxm_native_return_fault_count` | none | failed native reads the latch has counted |
| `dgxm_mesh_state` | `state` | 1, with `state` one of `ok`, `busy`, `dirty`, `poisoned`, `idle` or `unknown` |
| `dgxm_mesh_active_leases` | none | sample leases on the reported fleet |
| `dgxm_mesh_abandoned_samples` | none | abandoned sample leases, which may still own Worker-side latent memory |
| `dgxm_mesh_pending` | none | 1 when a fleet was created but never published to the attached-mesh cache |
| `dgxm_mesh_poisoned` | none | 1 when the driver's Monarch transport cannot be reused until ComfyUI restarts |
| `dgxm_diagnostics_available` | `scope`, `worker_index` | 1 when that process's phase timings are present and fresh |
| `dgxm_phase_duration_seconds_count`, `_sum`, `_bucket` | `scope`, `worker_index`, `phase`, `outcome`, `return_mode`, and `le` on buckets | histogram of phase durations |
| `dgxm_return_ownership_available` | `scope`, `worker_index` | 1 when that process's return-ownership counts are present and fresh |
| `dgxm_return_live_handoffs` | `scope`, `worker_index` | native latent handoffs a Worker actor still owns |
| `dgxm_return_tombstones` | `scope`, `worker_index` | released handoffs kept, at most 64, so a lost reply can be retried |
| `dgxm_return_poison_owners` | `scope`, `worker_index` | poisoned RDMA registration owners |
| `dgxm_return_pending_read_jobs` | `scope`, `worker_index` | native reads not yet settled |
| `dgxm_return_descriptor_total` | `scope`, `worker_index`, `kind`, `reason` | latent returns a Worker actor packed, by path |
| `dgxm_gpu_util_pct` | `host`, `worker_index` | GPU use in percent, for the GPU that rank uses |
| `dgxm_gpu_power_w` | `host`, `worker_index` | GPU power in watts, for the GPU that rank uses |
| `dgxm_mem_available_gib` | `host` | `MemAvailable` in GiB |
| `dgxm_rail_rx_bytes_total`, `dgxm_rail_tx_bytes_total` | `host`, `rail` | bytes received and sent on each cabled RDMA port; `rail` is the device name, or `<device>/<port>` on a device with more than one cabled port |
| `dgxm_swap_verify_failures` | `host`, `worker_index` | LoRA swap bakes in that Worker actor that did not match ComfyUI's own computation |
| `dgxm_unbake_file_backed_gib` | `host`, `worker_index` | LoRA restore data that Worker actor reads back from the checkpoint file, in GiB |

`phase` is one of `attach`, `setup`, `queue_wait`, `compute`, `collect`,
`rdma_preflight`, `rdma_register`, `rdma_read`, `rdma_drop`, `ack`, `recycle`,
`spawn`, `readiness` or `cancel`; `outcome` is `ok`, `error`, `timeout`,
`cancelled` or `unknown`; `return_mode` is `none`, `message` or `rdma`. The
OTLP phase instruments use the same three labels. The bucket bounds are 0.001,
0.01, 0.1, 1, 10, 60, 300 and 1800 seconds, plus `+Inf`.
`dgxm_return_descriptor_total` pairs `kind="rdma"` with `reason="native"`, and
`kind="message"` with `configured_message` (native return off),
`registry_capacity` (the handoff registry was full), `below_threshold`
(smaller than `rdma_min_bytes`), `nested_tensor` or `pack_fallback` (the
native pack fell back for another reason).

A stale snapshot leaves out the mesh series and reads both availability series
as 0, with no detail series under them. An actor whose status poll failed or
is not fresh does the same for its own labels. When a stale snapshot's latch
reads 0, both latch series are left out, because that 0 may be out of date; a
latched 1 stays, because the latch never clears in a running driver. The
route reports at most 256 actors and 64 rails per actor. These numbers describe what each process reported; they
do not prove that a lease, a native read or a teardown has settled.

### Changing policy after install

Each managed Worker unit carries `cluster.rdma_latent_return` and the policy
resolved from these tables, except `startup_timeout_s`. After you edit a setting
the unit carries, `dgxm restart` refuses with `POLICY_STALE` before it stops any
Worker, `dgxm up` refuses each stale host and names the cause, and
`dgxm doctor` marks the host's `worker policy` row `STALE`. A host whose check
goes unanswered, as after an SSH transport error, is a refusal too: `dgxm
restart` stops no Worker. Stop ComfyUI, then run `dgxm update --verify --target
HEAD`: a verified update of
the installed commit renders the units from the current file, restarts the
Workers and keeps its rollback. [TROUBLESHOOTING #113](TROUBLESHOOTING.md#113-lifecycle-commands-refuse-with-policy_stale-after-a-policy-edit)
has the details.

## `[worker_args]` (optional)

ComfyUI settings applied inside every actor process. The graph's
Init-node values take precedence. The Init node always sends `mmap_fallback`
and `swap_verify`, so those two keys here have no effect on a graph. Loading
the file rejects unknown keys, and both the driver and
the actor reject a wrong type, such as the string `"off"` for a boolean. On
unified memory (a device that reports itself integrated) the worker fills in
the tested Spark defaults: `disable_pinned_memory`, `disable_async_offload`,
`disable_smart_memory` and `lora_low_rss` default on, `reserve_vram_gb` to
8.0, `slab_weights` to `"auto"`, and `safetensors_backend` to `pread` unless
`mmap_fallback` is set. A key you set wins, with two exceptions:
`reserve_vram_gb = 0` still becomes 8.0, and `slab_weights = true` beside
`lora_low_rss = false` falls back to off with a warning. Discrete GPUs keep
stock ComfyUI defaults. Allowed keys are:

* booleans: `disable_pinned_memory`, `disable_smart_memory`,
  `disable_async_offload`, `disable_custom_nodes`, `mmap_fallback`,
  `lora_low_rss`, `load_profile`, `compile_dit`, `comfy_managed`,
  `shared_act_scale` and `log_act_scale`;
* bounded numbers: `reserve_vram_gb` / `uma_reserve_gb` (0..1024),
  `swap_verify` (-1..64 integer) and `fsdp_prefetch_depth` (1..8 integer;
  above 1, FSDP prefetches that many blocks ahead, paid in reserved memory);
* `slab_weights` (boolean or `"auto"`), `safetensors_backend` (`"pread"` or
  `"mmap"`), `int8_gemm` (`"triton"` or `"cutlass"`) and `fp8_matrix_mult`
  (`"auto"`, `"on"` or `"off"`);
* `worker_vae_decode` (`"off"` or `"auto"`), which only the driver reads.

The UMA guidance behind these values is in docs/VALIDATION.md.

`shared_act_scale` and `log_act_scale` cover the one activation scale a sharded
group shares for nvfp4 (docs/MODELS.md, [docs/TROUBLESHOOTING.md #95](TROUBLESHOOTING.md#95-a-sharded-nvfp4-render-refuses-with-a-waiver-card-about-activation-scales)). The hook
is on by default, so `shared_act_scale = false` is the only setting worth
writing. It decides whether a rank issues a collective, so every rank must
agree: every Worker gets the same worker_args from the driver and sets
`DGXM_SHARED_ACT_SCALE` from them alone (an absent key reads on), so a
variable exported by hand on a Worker host has no effect since 1.5.0. The
readiness exchange before sampling also checks that every rank wrapped the same
number of layers and refuses if not. `log_act_scale = true` traces one line per
wrapped layer per rank for the first step and sets `DGXM_LOG_ACT_SCALE` in the
worker; removing it restores its default, and if it was never set, a variable
set by hand on a host stays in effect until you unset it. Changing
`shared_act_scale` during a live session unloads every resident model because
the scale hook is installed when the model loads.

`comfy_managed = true` enables ComfyUI's DynamicVRAM inside every mesh actor.
It is experimental and does not support LoRA; read [docs/TROUBLESHOOTING.md #62](TROUBLESHOOTING.md#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses)
before setting it. Loading the file enforces two cross-key rules, as the Init
node does: `comfy_managed = true` is rejected beside `slab_weights = true` and
beside `lora_low_rss = true`, because this residency forces both settings off
inside the worker. `slab_weights = "auto"` is allowed beside it: `auto` lets the worker choose, and the worker turns slab off in this case.
Like `disable_custom_nodes`, it is a startup setting: changing it for an actor
that has already bootstrapped is refused until the Attached mesh is reset.
While the file sets it, the Init node's widget cannot turn it off: remove the
key.

**Omit the key when you do not want it. Never write `comfy_managed = false`.**
`[worker_args]` supplies defaults for the graph, and the merged dictionary is
part of every identity-gate capability context, so writing the key at
all, with either value, changes the context of every render on this box and
re-proves every PASS in the ledger. The Init node follows the same rule and
writes no key when the widget is off.

`int8_gemm = "cutlass"` turns the INT8 GEMM kernel off in every actor
([MODELS.md](MODELS.md#int8-gemm-kernel)). Without the key the actors run the
Triton kernel, the default, so leave it out unless you want CUTLASS: writing it,
with either value, changes every render's capability context like any key
here. The ComfyUI process does not read it; start ComfyUI with
`DGXM_INT8_GEMM=cutlass` to turn the kernel off there too. A change reaches an
actor at its next setup, or in place through a worker-args update, with no
reload: both kernels give the same output.

`fp8_matrix_mult` decides whether the models the actors build take ComfyUI's
FP8 matmul path ([MODELS.md](MODELS.md#fp8-compute-paths)). ComfyUI's own
`--fast fp8_matrix_mult` reaches only the models the driver builds, because
the actors start ComfyUI without its argument list. `"on"` gives every model
an actor builds the loader option that flag stands in for, so a plain FP8
checkpoint runs `torch._scaled_mm`; `"off"` builds a loader's `fp8_e4m3fn_fast`
as `fp8_e4m3fn`; `"auto"`, the default, follows each loader's weight dtype. A
checkpoint with comfy-kitchen quantization metadata runs comfy-kitchen's
kernels under all three. Do not set `"on"` on GB10: there ComfyUI's FP8 matmul
renders plain FP8 checkpoints as noise
([MODELS.md](MODELS.md#fp8-on-gb10)). Leave the key out for the default:
writing it changes every render's capability context like any key here. ComfyUI picks the path
when it builds a model, so a changed value drops each actor's resident models,
and the next render loads them again. The `FP8 matmul (actors)` row of
`dgxm doctor` shows the value and warns for `"on"` where a host reports a GB10
GPU, compute capability 12.1. `dgxm status` prints the value when the file sets
the key, and `dgxm status --json` always carries it.

`worker_vae_decode = "auto"` turns on Worker-assisted VAE decode: ComfyUI's VAE
Decode (Tiled) node, and on MiniMax H3 plain VAE Decode too, splits a video
decode over the Workers where the VAE allows it and the decode is large enough
to get faster
([MODELS.md](MODELS.md#worker-assisted-vae-decode)),
byte-identical to the one-host tiled decode. Absent or `"off"`, the default,
every decode stays on the driver. It is the one key here only the driver
reads: it never reaches an actor, so it stays out of the worker policy, every
identity-gate capability context and the trust fingerprint, and writing it
re-proves no PASS. The Init node arms it when it runs, which a change to the
key triggers in either mode; in local mode the change keeps the live fleet and
its models. Each decode logs one line saying whether it
split, and `dgxm doctor` shows the last one
([docs/TROUBLESHOOTING.md #140](TROUBLESHOOTING.md#140-a-vae-decode-did-not-split-over-the-workers)).

`disable_custom_nodes = true` is a startup setting for sealed validation: the
worker imports ComfyUI core and built-in nodes and runs no third-party pack. It
is a `[worker_args]` key, not a public Init-node widget; sealed runners reach
it through the private `_init_with_bootstrap_policy` seam. Changing it for an
actor that has already bootstrapped is refused until the Attached mesh is
reset. `DGXM_NO_CUSTOM_NODES` only skips the optional pack preload; it does not
set this startup setting. Leave it false unless you run a campaign with
no custom nodes. Nothing announces it at startup: a sealed worker logs `comfy
bootstrapped from <dir>` and no preload line at all, so when a pack the driver
loads is missing on a worker, check `[worker_args]`. With this setting false the
preload logs one count line (`preloaded N custom node pack(s)`, or that it
found no eligible packs) plus a warning for each pack that fails to import.

`DGXM_FAULT_LOAD_RANK` is a debug-only worker environment variable, excluded
from `[worker_args]`. It makes the rank it names refuse inside the model load,
after every rank has priced the load and before any weight is read, which is
the only way to exercise the post-load readiness exchange on hardware
([docs/TROUBLESHOOTING.md
#99](TROUBLESHOOTING.md#99-a-render-refuses-saying-an-acceptance-fault-was-injected-on-that-rank)).
It stays off unless `DGXM_ACCEPTANCE=1` is
set on the same worker. It is an environment variable for two reasons: worker
args reach every rank, so they cannot name one, and they ride inside every
render's capability context, where a debug knob would re-prove every PASS in
the ledger. The worker reads both variables at setup and logs them at WARNING,
armed or ignored. Both names are on the worker loop's reviewed inheritance
list and among the names a Worker reads from its `worker.env`, which is the way
to set them ([Setting a Worker-side variable](#setting-a-worker-side-variable));
neither carries a credential, and together they can only make one rank refuse
a load. Never set either on a box that is rendering.

`DGXM_FAULT_BACKUP_RANK` is a second debug-only worker environment variable of
the same kind, also off unless `DGXM_ACCEPTANCE=1` is set on the same worker.
On a pair whose render carries a LoRA stack with `lora_low_rss` off it makes
the rank it names vote short of room at any reading, so every rank frees
ComfyUI's weight backup, and then read its own model as wrong, so the fleet's
refusal goes through the ranks' second exchange and every rank stops before
its first step. It exists to show on hardware that no rank waits on the other
there. It is set the same way; take both out and recycle to render.

```toml
[worker_args]
disable_pinned_memory = true
reserve_vram_gb = 8.0
```

## Setting a Worker-side variable

A few diagnostic switches are read by a Worker, not by the driver:
`DGXM_DISABLE_CONTEXT_ROOM`, `DGXM_DISABLE_COPY_FREE_DROP`,
`DGXM_DISABLE_BACKUP_FREE`, and the debug faults `DGXM_FAULT_LOAD_RANK` and
`DGXM_FAULT_BACKUP_RANK` with `DGXM_ACCEPTANCE`. They are environment
variables because a worker argument reaches every rank and rides in every
render's capability context. No render needs one. One more variable belongs to a
box and not to a diagnosis: `DGXM_SKIP_NODE_PACKS`, the custom node packs that this
box's Workers leave out.

**The way that works on every Worker: one file.** On the box whose Worker
should take the switch, as the Worker's user, write
`~/.config/dgx-monarch/worker.env`:

```
DGXM_DISABLE_BACKUP_FREE=1
DGXM_SKIP_NODE_PACKS=pack-folder-one,pack-folder-two
```

Make it `chmod 600`, then **Reset attached mesh** (or any other recycle). Each
actor reads the file as it starts, so no service restarts and no unit is
touched. To undo it, remove the line or the file and recycle again.

- Only the six switches and `DGXM_SKIP_NODE_PACKS` are read. Any other line is
  ignored, and the Worker's log names it once: the name, never its value.
- The file must be a regular file owned by the Worker's user and not writable
  by group or others. A symbolic link is not followed. A file that fails this
  is ignored, and the Worker's log says why.
- A switch takes a plain value: letters, digits and `_ . : -`, at most 64 of them.
  `DGXM_SKIP_NODE_PACKS` takes folder names as they stand under `custom_nodes`, with
  commas between them and no path; a value with a `/` or a `\` sets nothing, and the
  log says so.
- It is never silent. The packs left out are named in one INFO line as the Worker
  starts. For the switches each actor logs one WARNING as it starts,
  `Worker switches set on this box: NAME=value (worker.env), ...`. The
  driver's log repeats it at every setup as `Worker switches set on <host>:
  ...`, and the Worker's status carries the list as `worker_switches`.
  `dgxm doctor` has no row for it yet. A switch left on turns a safety step
  off, so take it out when the diagnosis is done.

**Why not a unit drop-in.** A Worker unit has one of three forms
(`systemctl --user cat dgxm-worker.service` shows yours), and a drop-in's
`Environment=` line does not reach all of them:

| the unit was written by | its start line | an `Environment=` drop-in |
|---|---|---|
| `dgxm setup` | python, beside `Environment=PYTHONPATH=...` | reaches the Worker |
| `dgxm install-service` with no dependency path of its own | the same | reaches the Worker |
| a verified update, or an install that names its dependency path | `/usr/bin/env -i ...`, which clears the environment on purpose | is cleared and does nothing |

Where a drop-in does reach the Worker, it takes effect only when the Worker
restarts, and `dgxm up`, `dgxm restart`, `dgxm install-service` and the
verified update refuse while it exists. `dgxm uninstall` does not refuse: it
removes the unit and names the drop-in as `left behind:` ([TROUBLESHOOTING #90](TROUBLESHOOTING.md#90-install-service-or-uninstall-refuses-an-existing-worker-unit)).
The file needs no Worker restart and no command refuses it, so use it there
too.

**Precedence.** A name already set in the actor's environment wins over the
file: from a drop-in on a unit that passes it on, when systemd itself started
that unit (dgxm starts none that has a drop-in of yours), or, on a local mesh,
from the environment ComfyUI starts in. The Worker's line says where each
switch came from, `(environment)` or `(worker.env)`.

**Other Worker variables.** The file is for the names above alone. The
worker loop passes on a short reviewed list of other names
([INSTALL.md](INSTALL.md), "Both launch modes"), such as
`TORCHINDUCTOR_CACHE_DIR`; those reach a Worker only from a unit that does
not clear its environment (the first two rows) or, on a local mesh, from
ComfyUI's environment. On a unit that starts through `/usr/bin/env -i` the
Worker runs with its own defaults for them.

## `[[hosts]]`

| key | default | meaning |
|---|---|---|
| `name` | none | ssh-reachable hostname or literal IP. `dgxm` reaches the host over ssh by this name. The driver also resolves the first host's name to tell whether rank 0 shares its box. Only when the name resolves to the driver's own box do the loader and render preflights charge rank 0's checkpoint weights to the driver's memory, and only then does the MiniMax H3 activation preflight run. A name the driver cannot resolve, such as an alias only `~/.ssh/config` knows, counts as remote, so the driver skips that charge and that preflight. Guided setup refuses such a name with `host_N_location_unknown` ([TROUBLESHOOTING #76](TROUBLESHOOTING.md#76-an-operator-workflow-refuses-reports-unknown-or-leaves-worker-services-stopped)). A check that asks more than 60 seconds after a failed lookup starts another in the background and waits for it a quarter of a second at most, so a resolver that failed once does not leave the box remote for the session, and an ssh alias does not hold each render. `@` is rejected; `:` is accepted only in a literal IPv6 address, so SSH/rsync destination syntax cannot be rewritten. |
| `address` | **required** unless `name` is a literal IP (then `tcp://<name>:26600`) | Worker service bind. It must be the fabric IP; with two or more hosts a loopback address is refused, unless every host is on loopback. A hostname-derived bind is refused at config load: Ubuntu's `127.0.1.1 <hostname>` /etc/hosts line would bind the service to loopback (DESIGN §5.1). Write the bare URL: each Worker start serves its own new proc id on it, and the driver reads that id before every attach ([TROUBLESHOOTING #2](TROUBLESHOOTING.md#2-every-attach-times-out-after-one-failed-attach)). |
| `gpus` | `1` | GPUWorker actors to spawn on this host (1..64); every host must declare the same count |
| `ssh_user` | current user | lifecycle ssh user. `@` and `:` are rejected as destination delimiters. On the entry of the machine `dgxm` runs on, only the account that runs it is accepted: the Worker commands refuse another name there. |
| `comfy_dir` | cluster default | per-host ComfyUI root |

Host order is rank order; the first host is the NCCL master.
`nccl_master_addr` only sets the address the ranks dial to reach it, so it
must be one of the first host's addresses. A cluster holds at most 64 hosts and
256 ranks, and the actors reject an invalid rank or device assignment before
CUDA or NCCL setup.

`dgxm` syncs the package source into a dedicated directory on each remote host,
deletes everything else there (compiled bytecode included), and starts workers
with bytecode reads and writes in that tree turned off. Strict acceptance
checks each worker's live source set and loaded module origins on its own.

Each Worker host also needs `/usr/bin/python3` (Python 3.9 or newer, standard
library only): the Worker lifecycle helpers run on it, not on `python`, and
`dgxm doctor` checks that it starts and is new enough. The commands themselves
need `python` too, because their lock on the host runs on it. With a `python`
that is missing or cannot be executed, `dgxm up`, `down`, `restart`,
`install-service` and `uninstall` change nothing there and name
`FAILED_WORKER_INTERPRETER`. One that starts and ends with an error changes
nothing either: the first three name `FAILED_LIFECYCLE_LOCK`, the other two its
exit code, each with its last error line. Repair the venv, or, once every
render on that Worker is finished or stopped, stop it by hand with `systemctl
--user stop dgxm-worker.service`.

## `[studio]` (optional)

Settings for `dgxm studio`, which starts the Studio companion
([STUDIO.md](STUDIO.md)) and installs its user service. Only Studio reads this
table: the `dgxm studio` commands, and the companion for `driver_command`. The
driver, the Worker commands and the TUI ignore what it holds.

| key | default | meaning |
|---|---|---|
| `driver` | none | The ComfyUI driver origin on this computer, such as `http://127.0.0.1:8188`. Write it in canonical form: `http` or `https`, a lowercase host, no default port (`:80` for http, `:443` for https), and no path (not even a trailing `/`), query, fragment, user or password; Studio names the canonical spelling when it refuses another. The host must name this computer: an address in `127.0.0.0/8`, `[::1]` or `localhost`. Listen addresses such as `0.0.0.0` and `[::]` and IPv6 zones (`%`) are refused. For a driver on another computer, type `dgxm studio --driver` instead. |
| `port` | `8220` | Studio's own port, from `1024` to `65535`. Studio always binds `127.0.0.1`; an SSH tunnel forwards this port. |
| `driver_service` | none | A ComfyUI systemd user unit, such as `comfyui-driver.service`, that the Studio service starts with it. `dgxm studio up` checks that the unit serves `driver`. Studio stops or restarts it only when it runs with `--allow-management`. It must not name a Worker unit or `dgxm-studio.service`. |
| `driver_command` | none | Text the Driver not running page shows as the command that starts the driver. Studio never runs it. It must be 1 to 512 printable ASCII characters, so no control, bidirectional or zero-width character can make the text on the page differ from what Copy writes. Everyone with the Studio token can read it, so it must hold no secret. |

```toml
[studio]
driver = "http://127.0.0.1:8188"
port = 8220
driver_service = "comfyui-driver.service"
driver_command = "bash /home/user/start-comfyui.sh"
```

There is no key for management, the state directory, the bind address or a
token file. Management comes only from the `--allow-management` flag, typed
for `dgxm studio` or `dgxm studio up`.

Write `127.0.0.1` rather than `localhost`. Studio accepts both but treats them
as two origins, and a state directory keeps the first origin it binds.

A Studio state directory binds its records to the first driver origin it
uses. `dgxm studio` does not start Studio on a new state directory until
`driver` is set here or `--driver` is typed, so Studio never binds its records
to a default address by accident. A state directory already bound to
`http://127.0.0.1:8188`, the `dgxm-studio` default, keeps starting without the
key. When the origins differ, Studio refuses to start and prints the `mv`
command that moves the old records aside.

`dgxm studio` reads this file only when it is a regular file you own that no
other account can write. Group write counts only when the group holds another
account, so the usual umask `0002` setup with a group of your own passes.
`dgxm studio up` never writes a cluster.toml found in the working directory
into its service: name it with `--config`, or keep it at
`~/.config/dgx-monarch/cluster.toml`.

Before you add the table:

1. Deploy order. Earlier releases refuse any unknown root key in every reader,
   the driver's Init node and the Worker commands included. Add `[studio]`
   only after every checkout that reads this file runs a release with
   `dgxm studio`, and after the driver has restarted on it.
2. A byte edit retires the fleet. In cluster mode the Init node fingerprints
   the file's bytes on every Queue, so adding or editing `[studio]` retires
   the attached fleet like any other edit. Edit it when no render runs.
3. A rewrite keeps the table. `dgxm setup --apply`, `dgxm init` and Studio's
   init action keep `[studio]` when they rewrite the file ([Re-running
   setup](#re-running-setup)). An installed Studio service
   keeps the values it was written with, and `dgxm studio open` names the
   fields that differ.

## Worker transport security

Peer authentication is unavailable at the attach API dgx-monarch calls, and its
control plane executes actor code. Isolate that interface as
[SECURITY.md](../SECURITY.md) requires, then record the acknowledgement:

```toml
[cluster]
transport_security = "trusted_fabric"
```

Without it, lifecycle startup and cluster attach refuse and `dgxm doctor` fails
its transport row. Doctor also warns when a worker address is globally
routable.

## Fabric profiles

A `[fabric.<name>]` table extends the shipped profile of that name, overriding
any value it sets, or defines a new profile. It accepts only bounded scalar
`NCCL_*`, `GLOO_*`, and `UCX_*` tuning values. TOML booleans become the
conventional environment values `1` and `0`, and a `nan` or `inf` value is
refused. Variables whose underscore-delimited names contain `FILE`, `DIR`,
`DEST`, `LIB`, `PLUGIN` or `COMMAND` can load code, run a program or write
arbitrary paths (`UCX_STATS_DEST = "file:..."`, `UCX_GDB_COMMAND`,
`UCX_CONFIG_DIR`, `NCCL_IBVERBS_LIB`) and
are rejected on the driver, then revalidated inside each actor before they
reach `os.environ`. `NCCL_GIN_GDAKI_MAX_DEST_RD_ATOMIC` alone is accepted, because
it sets a count.

Shipped profiles:

* **`dgx-spark-pair`:** 2x DGX Spark over ConnectX-7 200G RoCE, both rails:
  `NCCL_SOCKET_IFNAME/GLOO_SOCKET_IFNAME=enp1s0f0np0`,
  `NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0`, `NCCL_IB_GID_INDEX=3`,
  `NCCL_NET_GDR_LEVEL=SYS` (GB10 has no GPUDirect RDMA, so NCCL stages through
  host memory), `NCCL_BUFFSIZE=16777216` (16 MiB),
  `UCX_NET_DEVICES=enp1s0f0np0`, and `NCCL_DEBUG=WARN`.
* **`generic-roce`:** starting point for RoCE clusters. It sets
  `NCCL_IB_GID_INDEX=3` and `NCCL_DEBUG=WARN`; add `NCCL_SOCKET_IFNAME` and
  `NCCL_IB_HCA` for your NICs.
* **`generic-ib`:** InfiniBand autodetect; it sets only `NCCL_DEBUG=WARN`.
* **`single-node`:** empty.

When no interface that a host's configured `NCCL_SOCKET_IFNAME` selects is
up, its worker rewrites the profile's socket, UCX and HCA variables from the
RDMA rails it finds up and logs a warning; `dgxm doctor` checks the same on
every configured host, and its `<host> fabric` row warns, or fails where no
RDMA rail is ACTIVE there. The value is read as NCCL reads it: a
comma-separated list of name prefixes, `=` before the list for exact names,
`^` before it to exclude what it names. A selector that selects an interface
that is up, such as `=eth7`, `eth` or `^docker,lo`, is left as written. An
exclusion holds only while an interface it allows is up; one that reports no
state, such as a tunnel, counts as up, and loopback does not count. When none
is, the
rewrite takes every RDMA rail that is up, one your selector excludes included,
and the warning names the rails it took. To keep a rail out of NCCL for good,
take its link down on that host. The `RDMA rails` row of `dgxm doctor` then
warns, and names the cable, if fewer rails are up than the profile names: that
is expected here.

`NCCL_PROTO` is not an operator fabric-profile knob; every configured value
is rejected. Leave it unset. `LL` breaks
FSDP (VALIDATION.md), so
`dgxm doctor` also normalizes case/whitespace and FAILs when an ambient driver
or worker-shell value includes `LL`.

Fabric environment settings apply only inside worker actor processes.

### Switched fabrics

The shipped `dgx-spark-pair` profile assumes two Sparks joined by a direct
cable. Community four-Spark users on a switched 100GbE RoCE fabric reported
needing this override
([community results](BENCHMARKS.md#community-four-node-results-2026-10-27)).
It is quoted as reported; the maintainer has not reproduced it:

```toml
[fabric.dgx-spark-pair]
NCCL_IB_HCA = "rocep1s0f0,roceP2p1s0f1,roceP2p1s0f0,rocep1s0f1"
NCCL_IB_TC = 104
```

`NCCL_IB_HCA` names all four RoCE functions of each Spark, and
`NCCL_IB_TC = 104` puts the traffic on the switch's lossless class. They saw
all four rails carry balanced traffic with it. A `dgxm setup --apply` re-run
keeps the block ([Re-running setup](#re-running-setup)). Setup picks
`dgx-spark-pair` only for two GB10 hosts and `generic-roce` for more, so on
four Sparks pass `--fabric-profile dgx-spark-pair` for the block to apply.

---
See [VALIDATION.md](VALIDATION.md) for fabric measurements and setup test
results. Successful setup does not establish native RDMA support or model
accuracy.
