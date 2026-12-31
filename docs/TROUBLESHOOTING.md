# Troubleshooting

See [CONCEPTS.md](CONCEPTS.md) for project terminology. Search this page for
the error text or symptom; report failures not covered here.

> **A cold combination can wait roughly 2-4 minutes on the tested hardware
> before showing first pixels.** Model size, storage, and hardware change that
> timing. This is expected with the default `auto_gate=first_use`: every DGX
> Monarch sampler, Sampler Custom included, proves a new
> model/residency/LoRA combination before dispatching the user's first render,
> rather than rendering once through an unverified optimized path. Do not restart
> a healthy job during this proof. **Every dgx-monarch release version
> invalidates earlier PASS results.** A same-version package-source change seen
> by a fresh process also invalidates earlier results for that configuration.
> Each combination is checked again on first use after an upgrade or source change.
> A change to the artifact bytes, the ComfyUI commit, the gate protocol, the
> canonical package-source manifest, the driver's torch or CUDA build, or the
> effective worker, fleet or topology context also needs a fresh proof. Each process reads the source manifest once and does not watch it: restart the driver and the workers after changing an editable checkout. Each process also keeps the ComfyUI commit it loaded when it started, so a proof names the ComfyUI it ran on. After a ComfyUI update on every host, restart ComfyUI: its next load or render starts new Workers, which load the new code too. Until then the running ComfyUI and its Workers go on with the ComfyUI and the proofs they had.
> The check uses two short test renders and compares slab against stock when
> slab is active. A graph with no LoRA stack whose model takes no slab
> residency has nothing to compare, so it runs no test render: the gate
> records that and your render starts at once. A new model may also need a render to identify its family
> before reloading into slab, for up to four renders total. Fleet skips
> the inline identity check: an unverified Fleet combination runs with
> slab and low-RSS residency forced off. A dual-model render proves both of
> its models in one check, and only that check covers the pair; on cfg2, where
> each rank holds one of the two models, it renders on stock residency, and on
> a `*+fsdp` preset it refuses ([#61](#61-the-first-render-took-minutes-and-the-next-one-took-seconds)).

## 1. Attach fails with `MESH_ATTACH_CONFIG_TIMEOUT`

dgx-monarch sets torchmonarch's attach timeout to 60s before the first
monarch import (`dgx_monarch/__init__.py`; hyperactor snapshots the
environment at that import, so a later set never applies). Export
`HYPERACTOR_MESH_ATTACH_CONFIG_TIMEOUT` before ComfyUI starts to override it.
The driver waits 70s for the attach to initialize, strictly above the
config-push budget, so monarch's typed per-host error wins over a bare
TimeoutError. The wait follows the budget in force, not the shipped one: an
export of 180s waits 190s. Concurrent Init calls for the same mesh key share
one creator, and a wedged creator raises `MeshAttachError` after 180 seconds
rather than parking every waiter; `DGXM_MESH_CREATION_TIMEOUT` may override
that wait with a finite positive value up to 3600 seconds. Creation is
single-flight across the process: a different mesh key is refused with
`MeshAttachError` while an attempt is active; retry it after that settles.
Changing the limit does not make an unconfirmed old fleet safe to replace.

If attaches still time out, check the causes below. After any upgrade, rule
out two torchmonarch builds in one fleet first. This release reads the version
each Worker loop recorded and refuses before it dials; a driver from a release
before 1.5.0 has no such check, and its attach waits out its budget with no
version message ([#8](#8-version-skew-between-hosts)). Run `dgxm doctor` and
check both hosts' version rows before you treat an attach timeout as a wedge.

**Symptom:** a Monarch client started without an explicit bind fails at once
with `hostname resolved to no non-loopback, non-link-local address; configure an
explicit transport address`, or Init node (or probe) times out attaching while
Worker service logs show a connection that never completes.

**Cause:** without an explicit bind, Monarch's default transport advertises
whatever the driver's own hostname resolves to. A name that resolves only to
loopback (`/etc/hosts` maps it to `127.0.0.1` on many distros) is refused at
once with the message above. A name that resolves to a LAN or Tailscale address
passes that check, so the Workers answer over that network, or never reach the
driver when that address is not routable from them.

**Fix:** set `cluster.client_bind = "tcp://<driver fabric IP>:0"` in
cluster.toml; it pins the client to the fabric address whatever the hostname
resolves to. dgx-monarch refuses a cluster attach without it, so mapping each
box's hostname to its fabric IP in `/etc/hosts` is not enough on its own. If an
attach timed out, see [#2](#2-every-attach-times-out-after-one-failed-attach): the failed attach has left the Worker services wedged.

`dgxm doctor`'s `hostname resolution` row reads that setting. When the
hostname resolves to a routable address, the row reports `[ ok ]` with that
address. When it resolves to loopback or not at all (normal on minimal server
images and in containers), a usable `client_bind` (a unicast IP that is not
loopback) still gives `[ ok ]` and the row names the IP it pins, because the
client transport advertises the bind and never resolves the hostname. Without
one the row warns.

### Self-heal (default on)

Before attaching, the driver checks the exact Worker service process and the
host's passive LISTEN table, then restarts dead services, so a cold fleet can
start from a queue press. Only a loop the host saw stopped, or a port it saw
closed, counts as dead. A check that could not tell, such as a failed `pgrep`
or `awk`, restarts nothing; the attach refuses and names the host, and
`dgxm doctor` shows that host's Worker service row as unobserved. It never
opens a protocol-blind connection to a Monarch worker endpoint
(docs/VALIDATION.md). If an attach fails anyway, the
driver retries once in-process (the current pin evicts the stale attach
session, meta-pytorch/monarch#4067). When the retry also fails, it restarts the
Worker services so the next attempt starts clean, and that ComfyUI session
refuses further attaches. When that restart worked, the error says `The driver has
already restarted the Worker service on every host`: restart ComfyUI, and no
`dgxm restart` is needed. The retry dials each loop's id as read again after the first failure. It does not
run when that reading finds no id, or when the attach is a released fleet's
replacement and no loop moved: see
[#2](#2-every-attach-times-out-after-one-failed-attach). A refusal that starts `no attach ran`
dialed nothing and leaves the session usable ([#2](#2-every-attach-times-out-after-one-failed-attach)).
Set `auto_heal = false` in cluster.toml to opt out.

**`the automatic restart did not go ahead` or `the automatic Worker restart did
not go ahead`.** A restart ends every actor on every host, so the driver makes
none by itself while an actor runs on any of them: another ComfyUI may be
rendering there. It asks every host first, and each one again right before that
host's own stop; when one refuses only then, the Workers already stopped start
again. The error names each host with its reason. `in use, with
actors running` is another render, or a fleet that another ComfyUI keeps
between renders. `whether actors run on ... could not be read` is a host that
did not answer, one whose processes or actor record could not be read, or one
whose dgx-monarch is older than the driver's. Finish or stop the other renders,
close a ComfyUI that keeps its fleet, then run `dgxm restart` from the driver's
machine. Restart this ComfyUI too, unless the error says that its session stays
usable. `dgxm restart` asks nothing and ends every actor, whoever started it.
The actors of a ComfyUI that was killed count as in use until they exit, by
default 300 seconds after its last sign of life. With
`DGXM_DISABLE_ACTOR_REAPER=1` they never exit by themselves: they stay until
the Worker service on their host is stopped or restarted, as `dgxm restart`
does. A host that stays unread needs its own fix first: `dgxm doctor` shows
whether it answers. If its package is older, `dgxm up` syncs the current one,
but it also restarts every Worker service and ends every actor, so run it only
once the other renders are finished or stopped.

## 2. Every attach times out after one failed attach

**Symptom:** Worker services look alive (`dgxm status`: process running, listener open)
but attaches keep timing out.

**Cause:** the Worker service coordinator died while its TCP listener survived.
Two known triggers: a reply-timeout attach (see [#1](#1-attach-fails-with-mesh_attach_config_timeout)), and anything calling
`hosts.shutdown()` on an attached Worker service. dgx-monarch's own detach
never calls it; it stops its procs and leaves the service to `dgxm`. Normal
client exits and crashes did not wedge Worker services in the two-Spark
checks: repeated attach, NCCL bring-up and detach cycles ran without service
restarts ([VALIDATION.md](VALIDATION.md)).

**Fix:** auto-heal (`auto_heal` in cluster.toml, [#1](#1-attach-fails-with-mesh_attach_config_timeout)) heals dead Worker service
listeners before the first attach. A failed attach retries once in-process; a
second failure restarts the Worker services so the next attempt starts clean.
Neither restart goes ahead while an actor runs on any host
([#1](#self-heal-default-on)). `dgxm restart` remains the manual fallback, once
every other render on these Workers is finished or stopped. One residual case
needs more: [#15](#15-attaches-still-time-out-after-dgxm-restart-driver-side-wedge).

**A Worker service restarted under a live driver.** Each Worker loop start
serves a new Monarch proc id: it listens on `<proc-id>@tcp://<ip>:<port>`,
with an id derived from the boot id, its pid and its start time. The address
in cluster.toml, the systemd unit and the firewall rules stay the bare URL.
The loop writes the id into its actor ledger record before it listens, and
the listener-generation probe, which the driver runs on every host before
every attach, reads it back. The driver dials only that id. So after `dgxm
restart`, a crash that systemd restarts, or a hand restart of the service, a
ComfyUI that stayed up can attach again without a restart of its own. A loop
that served the bare URL kept Monarch's singleton proc identity across
restarts, and the driver's next attach stalled until its config push timed
out.

**A render after the restart.** The first render after the restart meets the
old actors. A message to one of them comes back to the driver's fault hook as
undeliverable, and never to the call that sent it, so before 1.2.0 the
render's cross-rank price request
([#93](#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box))
waited its whole 30 s deadline and refused with `did not answer in time`,
naming Reset attached mesh. Now the price wait ends within half a second of
the first delivery failure that names a fleet host and the mesh the price
waits on, and the refusal says the message was undeliverable. A late failure
from a mesh that Recycle, Reset or an earlier re-attach retired names the same
address under another mesh id, so it never ends a later wait.

When nothing has reached a restarted loop since its restart, the render's own
price request is the first message on the old channel session. The pinned
torchmonarch sends it again on a fresh session, the new loop returns it
undeliverable at once, and the wait ends at its first poll, about half a second
in. The pinned release before it lost that message, and the wait asked each
silent rank a second time and ended about 2.5 s in.

Monarch's supervision can also report the old actors dead before any
delivery failure comes back: in the restart runs traced on CPU its `monitor
for actor ... stopped before report` reached the price about 2 s in, and the
price then fails with a SupervisionError. Before the driver evicts the fleet
for that failure, which would stop it and wait for the stop, the render reads
every loop's id once, with 3 s per host. When every loop serves a new id, it
ends the price with the same undeliverable refusal. A sampler render that
owns its session then leaves the fleet unevicted, as for a delivery failure,
and takes the step below at once. A KSampler Pipeline or Identity Gate
render, which cannot leave its session's mesh, retires the stale fleet with
the same short stop instead and refuses with "The Worker loops restarted;
queue again" (the paths below). When not every loop serves a new id, the
failure evicts the fleet, and the price refuses as a fleet that did not
answer.

**A sampler render attaches again by itself.** A render through KSampler,
KSampler Advanced or Sampler Custom (DGX Monarch) that owns its render
session, and whose topology, attention and worker settings are unchanged
since the last render, carries on after that refusal. So do the eager load
of a Load Diffusion Model (DGX Monarch) node with an explicit topology and a
Basic Scheduler (DGX Monarch) node, on the same condition:

1. It reads every loop's id, the reading every attach takes, and compares it
   with the id this driver dialed.
2. When every loop serves a new id, it stops the stale mesh through the
   deliberate teardown, giving each of the teardown's three waits (the group's
   teardown, the actors' stop, the processes' stop) 2 s. In CPU
   runs a stop sent to the old ids was never acknowledged, so each wait ran
   out its 2 s; the old processes died with their loops. On the pair the stop
   ended without confirming after a restart or an outage of up to 40 s, and
   confirmed after 90 and 150 s (2026-11-24 and 2026-12-08). As after any stop
   that times out, the liveness proof in
   [#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)
   releases the stale mesh only when every host reports its old processes
   gone.
3. It attaches by the new ids, through the ordinary attach and its budgets,
   and dispatches once more on the new mesh.

No click is needed. The driver log prints one line for it, `restart_reattach
outcome=attached: every Worker loop serves a new proc id (...); this render
retired the stale mesh (liveness_release) and attached again by the new ids in
<n> s, with no reset`. The replacement attach's trace opens with
`released_predecessor=true` after a liveness release and adds one
`event=restart_reattach` line
([#101](#101-reading-the-attach-trace-after-a-cluster-attach-times-out)). The
render's finish record in `/dgxm/telemetry` carries `reattach=restart_reattach`
and `reattach_s`, the seconds the detour took, and the `dgxm top` ticker shows
a `restart_reattach` event with its `outcome`, `verdict`, `moved`, `teardown`
and `wall_s`. The undeliverable messages and late faults from the stale mesh
(`cluster fault`), and a stale-mesh stop that times out (`proc stop on detach
timed out`), still log at ERROR and can raise browser toasts; after an outage
the fault lines open with `The driver lost contact with` and the box, since
the loops were down. Next to `outcome=attached` they are expected, and no
lost-Worker warning follows them: that warning comes only from a render's
call that fails ([#4](#4-supervisionerror--process-exited-with-non-zero-code)).

**Reset attached mesh after a Worker restart.** Since 1.5.0 the Reset reads
every loop's id first, 3 s per host, and logs `restart evidence
verdict=<all|partial|none|unknown>`. When every loop serves a new id, the old
fleet's actors died with their loops: it logs `every Worker loop serves a new
proc id (...); the old fleet's stop ends once every host shows its processes
gone`, records that death, waits at most 2 s for the NCCL group teardown no
actor can answer, and its stop ends as soon as every host shows the old
processes gone (`proc stop (dgx-monarch recycle) ends on the liveness proof`),
so it answers `recycled`. If Monarch ends that stop
with its timeout first, the Reset asks every host once more and answers
`recycled` on a fleet-wide gone; otherwise it answers `proc_stop_timed_out`
with the after-death sentence of
[#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)
and the hosts' answers, and the next render releases the latch once the old
processes are gone. Without that reading, the Reset's own teardown hid the
death, and at the driver's 15 s proc-state limit Monarch often ends such a
stop with its timeout: in a 1.5.0 pre-release on the pair, a Reset 3 s after
`dgxm restart` answered `proc_stop_timed_out` after 32 s two times in three,
and only a ComfyUI restart cleared the session. A Reset pressed while `dgxm
restart` still runs, or after a restart of one host's Worker service alone,
does not find every loop on a new id, so its stop asks no proof, and a timeout
is the one without a worker death
([#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)).
That timeout is read again: the Reset asks once more after its stop, and so
does each later render or Reset, at most once every 2 s. Once every loop
serves a new id, the log shows `a stop that timed out with no worker death
reported now has one: every Worker loop serves a new proc id (...)`, then the
liveness lines above, and the latch is released when every host shows the old
processes gone. So when `dgxm restart` has finished on every host, the next
render or Reset clears it, with no ComfyUI restart.

A ComfyUI that exits normally (Ctrl+C, or the server closing) while a render
is attaching again, or a Pipeline or Gate render is retiring the stale mesh,
ends that detour with no warning and no error after the exit's notice
([#51](#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)). The
render's own stop of the stale mesh logs nothing. An id reading, a liveness
probe or an attach already under way runs to its end, an attach's trace lines
at INFO. A reading of the Workers' ids over ssh that had started still asks
each host it had yet to ask, up to 3 s per host (10 s in a re-attach), and
then the render stops. Nothing starts after the notice: no id reading, no
probe, no attach, no second attempt, no dispatch on the new mesh and no Worker
restart. The render then waits at its node, logging nothing, until the process
ends; only if the process is still alive 30 s later does it end with "the
driver is exiting, so this render stops here", which ComfyUI logs as its error.
On loopback
on 2026-11-18, exits 0.5 to 8.0 s into the detour, by a normal return or by
Ctrl+C, logged no warning and no error after the notice, and every process
exited with code 0.

A render that ComfyUI starts after the notice, the next prompt in its queue for
one, does not reach the Workers: it waits at the pack's entry (its node, or the
mesh entry for a node with no wrapper), logging nothing, and ComfyUI starts no
other prompt behind it, so the process ends with that render still waiting. A
render, load or gate that the exit cuts waits at its node in the same way. A
closing ComfyUI therefore prints nothing after the notice for a cut render or
for the queue's DGX Monarch renders, for any length of queue. Only the DGX
Monarch Init, Cluster Status and Clear VRAM nodes have no wrapper that holds
them once they are at work: one that the exit cuts still prints its own error.
A queued
prompt's stock ComfyUI nodes that run before its first DGX Monarch node still
run and print what they print, and a prompt with no DGX Monarch node renders as
usual. So do the DGX Monarch nodes that have no wrapper and reach no mesh (Load
LoRA, the four Model Sampling nodes, the Qwen Image 2.1 Cache, Skip Layer
Guidance, MiniMax H3 Context Windows and the guiders): they run and return, and
a refusal of their own, such as Load LoRA's FSDP check, prints for that prompt
as it would at any time. If the process is still alive 30 s after the first of
them began to wait, because an exit hook hung, that one stops with an error
that ComfyUI logs. One that the exit cut says "the driver is exiting, so this
render, load or node stops here: Monarch's exit step stopped the Worker actors
under it", and one that had not begun says "the driver is exiting, so this
render, load or node did not start". Every render after it waits until the
process ends, so that is the one error however long the hook hangs
([#51](#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)).

The render refuses at once instead, with a class C `cross_rank_capacity`
refusal that names the remedy, when the reading finds:

| what the reading found | remedy |
|---|---|
| some loops serve a new id and others still serve the id this mesh dialed | finish or stop every other render on these Workers, then `dgxm restart`, so every loop restarts together, then queue again |
| no loop serves a new id: the actor is gone or unreachable for another reason | Reset attached mesh, then queue again |
| a loop whose id it cannot read | the id gate's remedies below, then queue again |
| a host where the liveness proof does not find the old processes gone | the after-death cause in [#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn); once every other render on these Workers is finished or stopped, `dgxm restart` sweeps survivors ([#51](#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)) |

**Paths that do not attach again by themselves.**

- KSampler Pipeline (DGX Monarch) renders and the Identity Gate (DGX Monarch)
  node run in a session pinned to the mesh they started on, so they cannot
  attach again inside their run. When every loop serves a new id (the price's
  own reading, or one taken with 3 s per host after a delivery failure), they
  retire the stale mesh with the same short stop and liveness proof and refuse
  with "The Worker loops restarted; queue again": queuing the workflow again
  attaches a fresh fleet. On loopback that refusal came about 4.6 s in after a
  delivery failure and about 6.1 s in after a SupervisionError. They leave the
  fleet as before when not every loop restarted, while a teardown is in
  progress, when a prior stop has no known outcome, and in a Pipeline whose
  earlier render's result is still in flight. While that teardown is the
  driver's own cleanup still inside its wait, the refusal says `the driver is
  still stopping the previous Worker fleet; that stop ends within about <n>
  s; try again when it ends`. In the Pipeline case, after a
  SupervisionError the eviction waits for the Pipeline's abort to abandon that
  result, about 24 s on loopback, and the re-queue attaches; after a delivery
  failure the stale mesh stays, and a plain re-queue's first render, which has
  no earlier result, retires it and refuses once more. When a delivery failure
  leaves the fleet because only some loops restarted, finish or stop every other
  render on these Workers, then run `dgxm restart`, so that every loop restarts
  together. The next Pipeline or Gate render then retires the stale mesh and
  refuses with "queue again", and the one after it attaches. A KSampler
  (DGX Monarch) render refuses too while only some loops serve a new id; once
  every loop does, one with the loader and Init inputs unchanged attaches again
  by the new ids.
- An automatic first-use identity gate stops at the same refusal too, and since
  1.5 that costs nothing: a fault of the Worker fleet is no verdict about the
  model, so the check withdraws its `RETESTING` row, keeps every verdict and
  residency setting as it was, and logs `stopped on a fault of the Worker fleet
  ... not on the model`. The render it was proving follows the gate ledger as it
  stood: a PASS there grants its residency, and with none it runs on stock
  residency for that render only, and the next render checks again. After a
  retire it attaches a fresh fleet; otherwise it attaches again by itself only
  when that leaves its worker settings as the last render's were (the next
  item). Under FSDP the fault ends the render instead. The Identity Gate node
  answers its first call after `dgxm restart` with "The Worker loops restarted;
  queue again" and takes no lever either.
- Fleet KSampler (DGX Monarch) has no collective agreement, though its
  local wave check can reach the old actors. An ordinary one-host fleet
  skips agreement. A render whose topology, attention or
  worker settings differ from the last render's sends that setup to the old
  actors before it prices. A gate's own policy changes can do the same.
  These meet the old actors directly.
- A render that reaches the stale mesh after another path already evicted it
  for a supervision failure takes the supervision path; on the pair the
  panel's status poll drew that report about a minute after the restart. A
  render that arrives while that eviction's stop is still running waits for it
  and then attaches a fresh fleet
  ([#4](#4-supervisionerror--process-exited-with-non-zero-code)). It refuses only
  when that stop ends without a proof that the old fleet is gone, and names what
  clears that.
  A render whose own price meets the supervision failure reads the loops' ids
  first, as above.

On those paths the fallback is the one from before 1.2.0. The call fails on
the old actors (a `SupervisionError`,
[#4](#4-supervisionerror--process-exited-with-non-zero-code), or a call
timeout), and the driver retires the old fleet; when the stop of the old
fleet does not confirm, the liveness proof in
[#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)
releases it. The next render or Recycle then attaches a replacement and reads
the new id first; after a release the trace's `open` line carries
`released_predecessor=true`. That replacement attach is the path the first
CPU test below covers.

The Worker log prints the id in Monarch's own spelling and then in hex:
`worker service listening on service<...>@tcp://<ip>:<port> (proc_id=<16 hex
digits>)`. The probe, the attach trace and doctor print the same value as the
16 hex digits.

The first message this driver sends to a restarted loop's address can be
lost. After a short restart the pinned torchmonarch sends it again on a fresh
session. After an outage of 30 s or more, messages this driver sent to the
old process and never had acknowledged close the channel the moment it
reconnects (`HYPERACTOR_MESSAGE_DELIVERY_TIMEOUT`), and whatever was queued
with them is dropped, not sent again. A lost config push would leave the new
host agent waiting for it forever. So before
the first dial to a loop whose id changed since this driver last dialed it,
the driver sends that address one throwaway message and waits 2 s; the trace
writes a `proc_id_prime` line naming those loops. That first attach after a
restart therefore takes about 2 s.

That holds for an outage of up to a day: a restart, a stop, a crash loop or
a reboot. A channel with nothing to send keeps reconnecting for that long
(`channel_reconnect_timeout`, which dgx-monarch sets to one day in every
process and reads back; the attach config push carries the driver's value to
the Workers). Past that bound torchmonarch closes the channel for the life of
the process and never dials the address again; with its 60 s default, a
Worker down longer than a minute could not be reached from a ComfyUI that
stayed up. After an outage longer than a day the attach fails at the
config-push budget, the attach within a render included: restart ComfyUI.
dgx-monarch leaves the delivery timeout at its default of 30 s.

**The id gate.** When the first reading of an attach carries no id for a
loop, the attach refuses before anything dials, and the ComfyUI session stays
usable:

```
no attach ran: the id each Worker loop serves on this start is unknown for <host> (tcp://<ip>:26600): <reason>; <remedy>. This ComfyUI session stays usable (docs/TROUBLESHOOTING.md #2).
```

| reason | remedy |
|---|---|
| nothing holds its listener | finish or stop every other render on these Workers, then run `dgxm up` to start the Worker services, then render again |
| its loop runs an older release that serves the bare address | finish or stop every other render on these Workers, then run the Worker services on this driver's release (`dgxm update`, or `dgxm restart` on a plain install; for Workers in release slots see [#118](#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)), then render again |
| no loop record publishes the id of the process holding its listener (`unpublished` or `malformed`) | render again, which reads the id again; if it repeats, finish or stop every other render on these Workers, then run `dgxm restart` |
| the loop record in its home folder is from another machine, or from before this one last started (`other_boot`) | render again, which reads the record again. If it repeats, look whether two hosts share one home folder (`df ~` on each shows what it is mounted from): each then overwrites the other's loop record and Worker unit, and no restart helps. Give each host a home folder of its own, finish or stop every other render on these Workers, then run `dgxm up`. With separate home folders, the Worker there cannot write its record, and its log says so: check that `~/.local/state/dgx-monarch` on that host is writable and its disk has room |
| its actor ledger file would not read (`unreadable`) | check that `~/.local/state/dgx-monarch/actor-procs.json` on that host is a readable JSON file, then render again; if it repeats, finish or stop every other render on these Workers, then run `dgxm restart` |
| the probe did not read it (`unknown`, or the probe's own error) | fix the host or ssh fault, then render again |

`dgxm doctor` fails the `<host> listener generation` row for the second, third
and fourth reasons and warns for the last two
([#101](#101-reading-the-attach-trace-after-a-cluster-attach-times-out)).

The same reading names the torchmonarch each loop imported. When every id is
known but a loop runs a torchmonarch other than the driver's, or comes from a
release that does not report one, the attach refuses the same way, before it
dials, with `no attach ran: <host> (<address>): its Worker loop runs
torchmonarch <X> and this driver runs <Y>; ...`; see
[#8](#8-version-skew-between-hosts).

A loop that cannot write its record says so in its log:

```
worker service could not publish its id in the actor ledger; driver attaches refuse until it can (docs/TROUBLESHOOTING.md #2)
```

It has two causes. The first: `~/.local/state/dgx-monarch/` on that host is not
writable by the user the Worker service runs as, or its disk is full; make it
writable, or free some room. The second: another live loop of this account on
that machine holds the record. One account keeps one loop record per machine,
the first live loop keeps it until it exits, and a second loop writes nothing
over it (two Worker loops of one account on one machine are outside the
supported layout). Loops that start together take turns at the record through
the lock file beside it, `actor-procs.json.lock`, which stays in that folder
and is never removed; a
loop that waited three seconds for the lock without getting it writes
nothing and logs `the writer lock ... could not be taken` once. Find the holder
by the pid in the record. Stopping it ends every render on it, so finish or
stop every other render on these Workers, then stop that loop:

```bash
python3 -c "import json, os; print(json.load(open(os.path.expanduser('~/.local/state/dgx-monarch/actor-procs.json')))['loop'])"
ps -o pid,lstart,args -p <pid>
```

Either way, the loop's tracker writes the record again every 5 s, so the next
render after the fix attaches. A start first waits for the old loop to end, so
the new loop finds the record free and writes it before it listens.

A loop that restarts between the read and the dial costs one attempt: the
host bounces the old id at once, but the attempt still waits out the config
push. The driver then reads the ids again, and a loop that serves a new id
gets one more attempt with it. When that reading after a failed first attempt
finds no id, no second attempt runs. The first dial already ran, so the
session is poisoned: the error names the first failure and the loops the
reading found no id for (`no second attempt ran, because the id reading after
it found none for <host> (...)`; a released fleet's error says `the id reading
after it found none for`), and the trace closes `attach_1_reread_refused` (a
released fleet closes `attach_1_released`;
[#101](#101-reading-the-attach-trace-after-a-cluster-attach-times-out)).
When that reading finds every id but a loop on another torchmonarch, the
attach refuses instead: no second attempt runs, no Worker restarts, since a
restart cannot change a loop's version, the session stays usable, and the
trace closes `outcome=refused stage=proc_id_reread`
([#8](#8-version-skew-between-hosts)).

**Upgrading.** A ComfyUI keeps the torchmonarch it started with. `dgxm update`
refuses in either mode while ComfyUI runs, so a driver and Workers on
different releases meet only when the Workers restart on the new code under a
running ComfyUI: `dgxm restart` after a pull, or a hand restart of the
service. When that restart also moves torchmonarch to another version, the two
sides cannot read each other's messages. The render still retires the stale
mesh as above, since every loop serves a new id, but its attach then refuses
before it dials, with `no attach ran: <host> (<address>): its Worker loop runs
torchmonarch <X> and this driver runs <Y>` and what brings both to one release
([#8](#8-version-skew-between-hosts)); a Pipeline's or Gate's re-queue meets
the same refusal. A
driver from a release before 1.5.0 instead waits out the config-push budget on
each attempt and ends with `dgxm doctor` and a ComfyUI restart (older builds
end that message `the in-process retry already ran`): restart ComfyUI. On one
torchmonarch version, a driver that dials a
loop's bare address is told the id that loop serves and attaches with it, so
a Worker serving per-start ids never turns a driver away for dialing bare
(CPU-tested). A new driver against Worker
services on a release before per-start ids refuses before dialing, as the
table above says; Workers left in release slots by a plain update from 1.1.0
need [#118](#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update).

One case fails fast instead of retrying. When the driver has just retired a
dead fleet's replacement latch on positive proof that its worker processes are
gone, its attach to the replacement makes one attempt, plus one more only when
a loop came back with a new id after that attempt dialed. When it fails, the
error says no in-process retry ran and names the restart fallback above
([#101](#101-reading-the-attach-trace-after-a-cluster-attach-times-out)). Every
other attach keeps two attempts, and its second failure poisons the session.

**What the CPU test shows (2026-10-15).**
`tests/test_worker_proc_id_integration.py` starts two real Worker loops on one
machine and attaches from a driver process. After the driver's traffic has
been acknowledged, it restarts one loop, and the same process attaches again
through the replacement path at once, with nothing else sent to that loop
first: about 2.1 s, of which 2 s is the wait after the throwaway message. In
mutation runs of that test, serving the bare URL, reusing an id, or skipping
the throwaway message each made the same re-attach time out at its
config-push budget. In review runs with the loop held down 15 s and 25 s, the
re-attach still took about 2.1 s; held down 40 s, past the delivery timeout,
it failed at its budget with the restart fallback.

A third case in the same file restarts both loops under a live mesh, with
nothing sent to the loops first, then sends a render's capacity price and
calls the same re-attach that `submit_render` calls; it does not run
`submit_render` itself. The liveness scan, policy admission and client lease
are stood in, and the liveness stand-in answers gone at once. The price wait
ended 2.5 s in, on the second request's delivery failure, which named the
mesh the price waited on. The detour took 6.6 s (the id reading, the two 2 s
teardown waits and a 2.1 s attach, with no real liveness probe), and the
price answered on the new mesh 9.1 s after it was first sent, where the same
price had waited 30 s. On hardware the liveness release reads every host
under its 20 s budget; on the pair it took 0.6 to 0.7 s (2026-11-24 and
2026-12-08). In mutation runs,
removing the wait's short circuit made the price wait 30.1 s, and removing
the re-attach left it refused.

**What CPU runs on torchmonarch 0.8.0 showed (2026-11-17).** Real Worker
loops and a driver on one machine, through the same attach and re-attach
code. After both loops restarted, the render's price wait ended at its first
poll, 0.5 s in, with no second request, and the render carried on in 5 to 7 s.
With one loop held down 40 s under a live mesh, the replacement attach passed
in 2.1 to 2.2 s in 5 of 5 runs with the throwaway message and timed out in 5 of
5 without it; after such a timeout that driver could not attach to the loop
again, while a second driver process attached at once. Held down 90 s, the
attach timed out in 3 of 3 runs with torchmonarch's 60 s reconnect default and
passed in 4 of 4 with the one-day bound. With both loops down 40 s and a
render queued after through the sampler's own submission path, 5 of 5
renders rendered: 3 ended the price on a SupervisionError 2.0 s in, whose id
reading took 0.10 s, and reached the re-attach about 2.1 s in with the fleet
unevicted; 2 ended on a delivery failure 0.5 s in. Each render took 7.0 to
8.6 s, and after both loops restarted at once 5 of 5 rendered in 7.1 s. With
one loop restarted the render refused 0.6 s in, and rendered in 7.1 s once the
other loop restarted too. In a real render session the render did not open,
as a Pipeline or Gate render runs, every full restart retired the stale mesh
and refused with "queue again", and the next render attached a fresh fleet in
2.4 to 2.5 s: after both loops restarted at once, 5 of 5 on a delivery
failure, refusing 4.6 s in; after both were down 40 s, 4 of 5 on a delivery
failure, refusing 4.6 s in, and 1 on a SupervisionError, refusing 6.1 s in.
With one loop restarted the render refused 0.6 s in with the delivery refusal,
as before, and retired the mesh once the other loop restarted too. With an
earlier result's lease held, as a Pipeline at depth 2 holds it, nothing was
retired: on a delivery failure (1 run) the render refused 0.6 s in as before,
and the re-queue retired the mesh and refused once more; on a
SupervisionError (3 runs) it refused 2.1 s in and the abort's release of the
lease then waited 24.2 to 24.3 s for the deferred stop. With one loop down and
staying down (4 runs), the reading answered unknown in 0.06 to 0.08 s, the
fleet was evicted as before, and the render refused 57.5 s in. In none of
these runs did the driver log the lost-Worker warning that a render's failed
call raises; after the 40 s outage two fault lines opened with `The driver
lost contact with` and the box, since the loops were down.

**What the pair showed on torchmonarch 0.8.0 (2026-11-24 and 2026-12-08).** On
dev `c5d9084` a sampler render attached again and rendered after `dgxm restart`
(3 of 3) and after both Worker services were down 15, 40, 90 and 150 s (2 of 2,
5 of 5, 3 of 3 and 1 of 1); the re-attach took 9.5 to 12.3 s. On `30937bf` it
did so after `dgxm restart`, 2 of 2. With one Spark's Worker service restarted
alone the render refused in 1.1 s and rendered after `dgxm restart` (one run on
`c5d9084` and one on the earlier `525778e`). On `c5d9084` a KSampler Pipeline
refused after about 6 s with "queue again" and rendered on the next queue, 6 of
6. The Identity Gate node instead failed there after 51 to 53 s, 3 of 3. The
answer it gives now ran on 2026-12-27: the first render ended after 5.0 s
with a class C error that says the Worker loops restarted, and the same
check, queued again, passed in 79.8 s
([VALIDATION](VALIDATION.md#candidate-runs-2026-12-27)). In the restart and
outage runs
on `c5d9084` and `30937bf` every sampler and Pipeline price ended on a delivery
failure, so an attach within the render after a price that ended on a
SupervisionError has no pair record there. Neither has an earlier result's
lease held, or one loop that stays down
([VALIDATION](VALIDATION.md#pair-runs-late-1-5-0)).

**What the two-Spark recheck showed (2026-10-15).** With per-start ids and
both loops restarted together under a live driver, the first render waited
the 30 s price deadline and refused, the failure this release removes. The
render after it attached by the new ids in 2.8 s and rendered with no ComfyUI
restart. After a 15 s outage the next render also rendered. After a 40 s
outage the attach timed out at its config-push budget and poisoned the
session, and a relaunched driver rendered. The attach within the render has
run on the pair since (above); a render 45 to 90 s after `dgxm restart` with
the panel open, which may meet the supervision path instead, has no record.

**What the hardware tests showed before per-start ids (2026-10-01).** Changing
the fleet under a live driver left that driver unable to attach again. The
tests covered four failure cases and a successful recovery:

| What was tried | Result |
|---|---|
| A worker actor died while its loop was stopped, then the driver tried to attach (reproduced 4 times) | Every attach from that driver failed |
| One worker loop alone restarted under a live session, then the driver tried to attach | Failed, and stayed unattachable for every later driver until both loops restarted together |
| Both worker loops restarted together under a live session, the full 190 s pace waited | Still failed from that driver |
| `HostMesh.stop()` on the retired fleet | Timed out |
| Both loops restarted together (`restart_after_failed_attach`, auto-heal on), then a fresh driver process (ComfyUI restart) | Attached in 0.75 s |

The rule stands: **restart worker loops together (`dgxm restart`), not one
loop alone while a ComfyUI session is attached.** A render after one loop
restarted alone refuses and names this remedy. A restart ends every other
render on these Workers too, so finish or stop those first. Any restart with no
driver alive is fine. When a re-attach still fails, recovery is both loops
restarting together, then a fresh driver process.

## 3. Next render hangs at NCCL rendezvous after a crash

**Symptom:** after a driver crash or an interrupted render, the next run's NCCL
init hangs on the master port.

**Cause:** stranded model-holding procs from the crashed client keep the NCCL
master port. dgx-monarch shuts procs down on client death and in try/finally
paths, but a SIGKILLed driver cannot.

A headless validation run exposed the same cleanup failure: its results had
been collected, but Monarch's transport panicked during interpreter shutdown,
and an actor stayed alive. Treat that as teardown residue, not as evidence for
or against the completed render's distributed math. Headless runners must
recycle their client-owned mesh before exit and confirm that no actor remains;
they must never shut down the persistent Worker services.

**Fix:** finish or stop every other render on these Workers, then run `dgxm
restart`, when no ComfyUI has a fleet attached on these Sparks: it ends every
fleet. The `stray actor procs` row of `dgxm doctor` names the processes a dead
driver left, on every host.

**When the setup fails with EADDRINUSE.** Worker setup ends in
`torch.distributed.DistNetworkError: The server socket has failed to listen on
any local network address. port: 29905 ... EADDRINUSE` when another process
holds the port the setup was given. The refusal can take up to ten minutes to
show, because the other rank waits for its peer first. A ComfyUI has 16 ports,
picked by its process id, and three things can hold one of them:

- **Another fleet of the same ComfyUI**, attached from another `cluster.toml`
  path. Before 1.5.0 the second fleet was given the port the first one had for
  its own first setup, so its first render failed while the first fleet still
  held that port. Since 1.5.0 no setup is given a port that another attached
  fleet of the session is set up on.
- **A second ComfyUI that drives the same Sparks**, when both process ids leave
  the same remainder after a division by 16. When one of them runs the Fleet
  node, whose ports are 32 plus the rank higher, also when its remainder is two
  or three lower than the other's.
- **A process the session before yours left behind.** On 2026-11-04 a driver
  session started two minutes after the previous one stopped failed this way on
  port 29905, and a split-decode session on 2026-11-03 on port 29857. Both
  times a fresh session started later went through.

Since 1.5.0 a setup also passes over a port that is in use on the driver's own
box, and names it in the driver's log (`rendezvous port ... in use on this
box`). That line alone is not an error. The setup cannot see a port that is in
use on another box, which is where the store runs when the first host of
`cluster.toml` is not the driver's. Queue again: the next setup takes another
port. If it repeats, press **Reset attached mesh**. As the last step, finish or
stop every other render on these Workers, then run `dgxm restart`: it also ends
a healthy fleet, another ComfyUI's included.

## 4. `SupervisionError: … process exited with non-zero code`

A worker actor died. The error identifies its endpoint and host. Check the
Worker service log on that host: `~/.local/state/dgx-monarch/worker-loop.log`
for nohup-started Worker services (`dgxm up`), `journalctl --user -u
dgxm-worker` for systemd-managed Worker services. On UMA boxes the usual cause
is OOM; see [#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc). The driver
evicts the poisoned mesh automatically, and the next Init or render respawns
the actors. That needs no ComfyUI restart. A Worker service that died and came
back serves a new id, and a ComfyUI that stayed up reaches it again when it
came back within a day. When every service restarted, the first sampler render
attaches again by itself (checked on the pair on 2026-11-24 and 2026-12-08).
When only one did, a render that comes before the driver has noticed refuses and
names `dgxm restart`, to be run once every other render on these Workers is
finished or stopped ([#2](#2-every-attach-times-out-after-one-failed-attach)).
The driver reports the loss, after about half a minute in one run with nothing
rendering, and stops the old fleet; a render after that starts a new one. On
2026-12-27 a render about 80 s after one idle Worker service was killed, and two,
2 and 8 s after a render that such a kill had ended, all rendered. When the attach to
the replacement fleet fails anyway, after an outage longer than a day, finish or
stop every other render on these Workers, from any ComfyUI, then run
`dgxm restart` so both Worker services restart together, unless the error
says they already did, then restart ComfyUI.

**How soon the driver hears of it** (measured on CPU on 2026-11-17, with
torchmonarch 0.8.0):

- A call in flight when its Worker process dies usually fails at the next
  status check, within about a second. Now and then it fails about 10 s
  later instead, with the status-request timeout below, and the words then
  say the driver lost contact with the box, even for this box.
- A Worker that dies while nothing is running is reported in the log, and in
  the browser, after about 30 s (`data_supervision_timeout`). The next render
  fails within about 2 s when the Worker's box is still reachable.
- When a box's Worker service is killed or frozen, Monarch fails a call in
  flight after about 10 s, and one sent after the loss after about 12 s. The
  driver stops that fleet once no render holds it, and the render waiting on
  it gets its error when that stop ends: with a call in flight, about 98 s
  after the loss of a box beside a live one (the pair's case) and about 56 to
  68 s when the fleet's only box is lost, killed or frozen alike, since the stop
  waits for Monarch's report on it. In a two-deep KSampler Pipeline the first
  render's error comes at once and the second's after the stop. At the failure
  itself the driver logs one WARNING, once per fleet, with the cause in plain
  words ("... The driver stops that fleet once no render holds it; a render
  still waiting on it gets its error when that stop ends, within about
  60 s."). That figure is the actor stop's cap plus the proc stop's own
  limit at the driver's state-query limit (below): the group teardown fails
  at once on a lost Worker. It was 105 s before 1.5.0. Since 1.5.0 a render queued while that stop runs waits for it, the
  log saying "this render waits for the driver's stop of the previous Worker
  fleet", and then attaches a fresh fleet; a capacity quote that meets the
  loss refuses within its own deadline and leaves that wait to the next
  render. In a KSampler Pipeline whose earlier seeds are still in flight
  then, a thread of their own lets them go without their results ("a refused
  quote ended this KSampler Pipeline with `<n>` render(s) in flight ..."), which
  lets the stop run, and the next render waits for that and the stop; the
  figure below then adds 5 s a seed. Should that thread fail, end without an
  outcome or outlive its bound, the next render, Init and Reset refuse with
  "a KSampler Pipeline's cleanup after a refused quote failed (...)" (or
  "ended without an outcome", or "has not ended within about `<n>` s"): while
  a seed's lease still lives, since the stop waits for it, and after the stop
  until that thread has ended with its render session let go. `dgxm status`,
  the doctor and Studio say the same meanwhile: the mesh row reads DIRTY with
  those words and that remedy, the doctor's row fails, and Studio's attached
  mesh reads blocked; none of them reads idle until the hold lifts. A thread
  that outlived its bound lifts this when it ends with its work done;
  otherwise, as the refusal says, ComfyUI should restart only once the old
  Workers are gone. A Reset pressed, or a `dgxm status` call made, while that stop
  runs is refused or answered at once with "the driver is still stopping the
  previous Worker fleet; that stop ends within about 90 s; try again when it
  ends" (135 s before 1.5.0): a Reset or a ComfyUI restart cannot help before then. This figure adds the group teardown's 30 s, since
  the same stop follows a stall
  ([#86](#86-a-render-error-says-the-fleet-stalled-or-a-worker-refuses-with-a-poisoned-cuda-context)),
  whose Worker can still be alive and hold its GPU lock, which the group
  teardown waits for.
- Since 1.5.0 a Worker lost while nothing runs is stopped as soon as Monarch
  reports its fleet lost (the "cluster fault: The driver lost contact ..."
  line, about 30 s after the loss), not when a status call or the next render
  first asks.
- Since 1.5.0 that stop does not wait out Monarch's report once the processes
  are gone: 2, 5 and 10 s after it is sent, and then every 5 s while more than
  5 s of the stop's own bound is left (each check may take no longer than the
  time left; a stop whose whole bound is 20 s or less asks nothing), the driver
  asks every host
  the question the liveness release asks ([#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)),
  and when every host shows no actor process left
  the stop ends there and the log says `proc stop (...) ends on the liveness proof`.
  The driver never waits past the bound for a check that is still running, and
  it does not use an answer that comes after the stop is over. A lost box whose
  Worker loop came back, and a live box whose actors the stop just ended, answer gone
  within seconds, so the render's error and the next render's attach no longer
  wait for the stop to time out; that attach follows the rules for a fleet the
  liveness release replaced ([#2](#2-every-attach-times-out-after-one-failed-attach)),
  since Monarch never confirmed the stop. The live box's actors leave when
  Monarch's controller gives up its state query of the lost box
  (`get_proc_state_max_idle`): 60 to 70 s into the stop at Monarch's 1 minute
  default, about 23 s at the 15 s the driver sets since 1.5.0, so a stop after
  a mid-render loss ends at the first check after that, and the render's
  error no longer waits out a minute-long query. The figures above were
  taken before these changes.
- The driver sets that limit in its own Monarch configuration and reads it
  back at every admission; only the driver reads it and only the driver sets
  it, so a Worker on any package is unaffected. 15 s sits above Monarch's own 10 s status-request
  timeout, which already reads a Worker frozen that long as lost, and far
  above a healthy host agent's reply. To raise it, for a box so loaded that
  its Worker loop answers late, set
  `HYPERACTOR_MESH_GET_PROC_STATE_MAX_IDLE` (for example `30s`, at most
  `1m`) where ComfyUI starts and restart ComfyUI: the variable outranks the
  driver's value, the admission accepts it, and every stop bound and figure
  above follows it. A host that stays
  alive or cannot be read keeps the full stop, as before, and a stop too short
  for a whole check (a restart heal's 2 s stop) asks nothing. A `dgxm status`
  or panel poll that meets the dead fleet starts the same stop and answers at
  once, so the mesh row reads busy while it runs rather than unreadable.

These figures come from Worker services killed or frozen on one machine, over
loopback, on 2026-11-17 and 2026-11-18. On the pair, on dev `30937bf` on
2026-12-08, a render whose second Spark had its whole Worker service killed got
its error 22 to 23 s after the kill, 3 of 3. A powered-off box or a cut link
sends no reset, so the driver may learn of it later; that case is not measured yet,
and a test on the pair that pulls the direct cable is what will measure it.

The fault toast and the render error open with the cause in plain words, then
Monarch's own text. A Worker lost while a render waits on it for sampling, the
setup of a running fleet, a model load, the file identity check, the
scheduler's model load, the split VAE decode or a Fleet job sends a toast at
the failure, with the words of the WARNING above in place of Monarch's text. A
split VAE decode then gives no error: the driver decodes the rest. A capacity
quote, a fleet's bring-up and, on a cluster, the Identity Gate's check of the
Workers' builds do not send the toast. If the whole Worker service was killed,
Monarch's own report of the same loss shows beside it, as one more toast or two.
Since 1.5.0 the render's error has its own type,
`dgx_monarch.worker_loss.WorkerLostError`, which is the type ComfyUI names and
the error code Studio shows. Before, both named Monarch's
`monarch._rust_bindings.monarch_hyperactor.supervision.SupervisionError`, and
that error stays chained under the new one in ComfyUI's log. A refusal the
driver raises while it handles the loss keeps its own type and words.

"The Worker on the sibling was stopped by signal 9 (SIGKILL)" comes from `the
process this actor was running on failed: Killed(sig=9)`. The kernel's
out-of-memory killer sends signal 9, but so does `kill -9`: look for an
out-of-memory line in that host's `dmesg` or `journalctl -k` before you blame
memory. When the words name no single box, they say to look on each box of
the fleet, or on those boxes. "... exited with code N" comes from `exited with
non-zero code N`: the Worker exited by itself, and its log says why. "The
driver lost contact with the sibling" comes from any of these:

- `supervision liveness failed`: the box stopped answering Monarch's liveness
  checks (its Worker service killed, frozen or out of reach).
- `status request to monitored actor ... timed out`: the Worker process went
  10 s without an answer, because its box's service was killed or frozen,
  because the process itself stalled (a whole-process stall of over about 11 s
  with a call pending ends the Worker this way), or because the Worker process
  was killed between two status checks.
- `host unreachable: no status received from process within 60s`: no status
  came from the box's service for a minute.
- `timeout waiting for message from proc mesh agent`: the box's service did
  not answer a query about the Worker.
- `no status received from process`: the Worker process sent no status.
- a monitor that `stopped before reporting a failure`: the Worker service
  restarted, and the process it watched went with it.

A fault that names a fleet the driver has since replaced says "a Worker of an
earlier fleet".

## 5. Loads fail / OOM on UMA boxes (DGX Spark etc.)

**Symptom:** ComfyUI refuses a load that appears to fit, or the host swaps
heavily during loading. On UMA, the page cache and GPU allocations share memory.

**What to do:** before a large load, use
`sync && echo 3 | sudo tee /proc/sys/vm/drop_caches` and set `reserve_vram_gb`
on Init. `dgxm doctor` warns when page cache crowds available memory. When
shared memory holds it instead, as the weights of a model that a Worker keeps
loaded under `slab_weights` do, its row says so: dropping the page cache frees
none of that, unloading the model does. For a capacity refusal, follow the
alternatives in the message: slab residency, an `*+fsdp` preset, a pruned or
quantized checkpoint, or more free host memory.

**`stock residency cannot load...`** is a class C refusal on integrated/UMA
devices. The estimate is 2.1 times the checkpoint size for weights plus their
host placement copy, with a 5 GiB floor for the rest of the box.
A 60.02 GiB BF16 checkpoint therefore requires about 131.0 GiB. The driver
uses the same placement charge. The previous 1.3x estimate admitted a load
that killed a host; measurements and calibration are in
[VALIDATION.md](VALIDATION.md).

When the UNET loader casts the weight dtype (`weight_dtype` other than
`default`), the copy the cast builds takes the file's place in that sum, and
the host copy stays the file's own size. The Worker reads the size of the
cast copy from the file's header: every 16- or 8-bit float at the new width,
and a quantized layer's weights, fp32 tensors and integers as they are stored.
A cast that keeps the width, such as an fp16 file loaded as bf16, costs what
the uncast load costs: 60.9 GiB for each 26.6 GiB Wan 2.2 14B DiT. A cast
that widens costs more: a 13.3 GiB fp8 file loaded as bf16 builds a 26.6 GiB
copy and needs 46.3 GiB. The refusal names the cast copy ("a 13.3 GiB file
cast to a 26.6 GiB copy"). A header the Worker cannot read is charged the
file times the new width, the most the cast could build, and the Worker
journal says so. Before 2026-11-05 a cast load was not priced at all.

**If `capacity rescue available` appears:** open the DGX Monarch sidebar,
click "Load with slab residency", then queue again. Nothing large has loaded
at the refusal. [#53](#53-a-render-failed-and-the-panel-is-asking-for-one-click)
covers headless consent, automatic rescue, and revocation.

A slab-only load has no stock reference on this hardware. Its identity result
stays `INCONCLUSIVE` with `cross_mode=CAPACITY`, even when consent permits the
render. Each load compares a sample of every tensor with the checkpoint
([#54](#54-slab-byte-verify-certificate-mismatch)), and the ledger records the
bypass and capability context. Neither consent nor a byte certificate grants
PASS. You do not need `auto_gate=off` for capacity rescue
([#67](#67-what-auto_gateoff-costs-and-what-it-does-not)).

The headless forms count exactly as the click. `DGXM_ALLOW_SLAB_RESCUE=1`,
`DGXM_AUTO_RESCUE=1` and the panel's Auto-allow toggle each give the same
consent record, so the gate keeps `slab_weights` and `lora_low_rss` on for that
combination, takes no lever, and the render proceeds under slab. The driver log
says so in one line that starts `identity gate kept slab residency`. A LoRA
stack, slab proof renders that disagree, or a stock refusal with no class tag
still return the combination to stock. The same holds when the driver holds no
rank, as with a one-host cluster file that names only another Spark: the
Worker's rescue offer becomes the same panel card on the driver, and the two
variables and the toggle reach that Worker's load before it has to ask.

**If no card appears:** the refusal names the blocker: a non-safetensors
checkpoint, FSDP, `compile_dit`, `lora_low_rss` off, `slab_weights=off`, Gate
quarantine, or insufficient memory even for slab. A session quarantine from an
identity gate that could not complete names that ceremony. It holds at the
loader while the graph loads a file that ceremony ran on; restart ComfyUI to
clear it. A graph that loads none of those files gets its settings back before
it is priced, with no restart. Comfy-managed residency forces slab off and
cannot offer this rescue
([#62](#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses)).
A loader `weight_dtype` cast is priced and refused without a rescue card,
because a slab load under a cast keeps the cast copy beside the file and saves
nothing; the refusal says so and names what would fit, and an explicit
`slab_weights=on` refuses a cast outright. An old model in the way can still
raise its own card. Quarantine overrides consent. One from a Gate FAIL clears only
with a fresh Identity Gate retest that passes
([#35](#35-identity-gate-reports-errorinconclusive-after-a-prior-pass)).
After a rescue whose gate returned an unproven INCONCLUSIVE, because stock
could not load a reference, the gate has switched slab off for that
combination, so the loader prices stock only and raises no card
([VALIDATION](VALIDATION.md#bf16-capacity-rescue-2026-10-30-a-recorded-limitation)).

**If quarantine state is unknown:** consent cannot override it. The message
identifies the missing evidence:

| Reported condition | Next step |
|---|---|
| Incomplete artifact identity | Resolve the artifact identity before retrying. |
| Unreadable ledger | The ComfyUI log names the cause. A linked output directory is followed, but not a link whose target is missing (a disk that is not mounted) or out of this account's reach, nor a link at the name `dgxm_gate_ledger.jsonl` itself. Mount the disk, give the account access, or put the ledger file in place of its link. The account must also be able to list the output directory itself: without that right old rows are still read, but no new verdict or consent is kept. If a render met the unreadable ledger, it turned `slab_weights` and `lora_low_rss` off for every checkpoint on its Init node, and they stay off until that node runs again: free ComfyUI's model and node cache, or restart ComfyUI. |
| Damage above the newest matching row, or damage not attributable to a matching capability context | Rerun Identity Gate for the combination. An unscoped read cannot order damage against a match; a scoped read may still be clear. |
| Matching row from another protocol, package version, or source build | Rerun Identity Gate on this build. |
| Unrecognized verdict | Rerun Identity Gate for the combination. |

Unknown state is nonwaivable class C, not class K. Only a persisted Gate FAIL
records an observed mismatch.

## 6. cfg2 render errors with "cfg-parallel got a model call of batch=…"

**Symptom:** typed error at render start under a cfg-parallel topology.

**Cause:** With ordinary CFG at 1.0 ComfyUI normally skips the unconditional
pass. A stock sampler with a `cfg_pp` suffix or alternative Euler sets
`disable_cfg1_optimization` and keeps that pass. When both conditionings
can share a call, ComfyUI can then form a batch of two. That is why
the shipped krea2 template renders under `cfg2` at CFG 1.0 while the flux1
template, on the same preset and the same CFG but asking for `euler`, refuses.
Sampler Custom keeps the automatic cfg2 skip at CFG one. A forced negative
still counts for MiniMax H3 even when the sampler comes from a separate node.

ComfyUI also runs prompts as separate calls when their lengths differ or when
free memory does not hold them in one call. Those render, each Spark running its
own. A few lists do not and end in this error: see
[#97](#97-a-cfg2-render-refuses-saying-the-model-call-does-not-split).

**Fix:** for a family that supports cfg-parallel, raise CFG above 1.0, or keep
CFG 1.0 and pick a `cfg_pp` sampler, and use conditioning that can share one
batched call. On a pure cfg topology,
dgx-monarch applies the family-declared asymmetric-prompt padding contract;
combined USP+cfg presets can still refuse a real mask that the USP kernel
cannot honor. If the family has no batched cond/uncond call, use `auto`, a
documented family- and world-compatible topology whose physical cfg degree is
1, or a true one-GPU run. `uly2` or `ring2` is not a universal remedy.

## 7. A sequence-parallel render refuses an attention mask

The yunchang and flash kernels of a sequence-parallel split take no arbitrary
attention mask. A mask that hides nothing changes no value and is left out. Any
other mask that the family has no exact way to apply there is refused: the
render never runs with it dropped. A workflow that needs its mask takes a
topology that runs ComfyUI's own forward. For Chroma and the rest
of the Flux family, use `cfg2` on two GPUs when the render has a negative
prompt and CFG above 1.0, or a true one-GPU run with `mode=local` and
`gpus_per_host=1`. Z-Image's stock Lumina forward passes `cap_mask` as a hard
`None`, so it has no documented
arbitrary-mask-preserving topology. See [#77](#77-a-chroma-omnigen2-or-z-image-usp-render-refuses-a-mask-or-sequence-length) for the typed guards and
family-specific remediation.

## 8. Version skew between hosts

**Symptom:** doctor row `torchmonarch=…; version skew vs driver pin`, a
failing `torch version match: skew across hosts` row, a warning
`xfuser build match: two builds` row, pickling errors mid-attach, or a render
refused with `Gate authority needs every box on the driver's build`, which
names each box's torch, CUDA and xFuser. A Worker can refuse the same way in
its own words: `this Worker runs torch ...`.

For torchmonarch, a render refuses before it dials with `no attach ran:
<host> (<address>): its Worker loop runs torchmonarch <X> and this driver runs
<Y>`, or with `... runs an earlier release, which does not report its
torchmonarch version`, and doctor's `listener generation` row fails with
`running torchmonarch=<X>`. When the first attempt failed and the reading
after it finds such a loop, the refusal starts `the first attach failed
(...), and the id reading after it found <host> (<address>): ...`. A render
can also refuse before any attach with `Monarch version does not match the
supported pin: this process loaded torchmonarch <X> and this dgx-monarch pins
<Y>`, or with `Monarch's native binding in this process is no longer the file
on disk: torchmonarch was reinstalled after this process loaded it`. A driver from a release before 1.5.0 has none of these checks: its
attach waits out the config push budget twice (`reply timed out after
MESH_ATTACH_CONFIG_TIMEOUT`), restarts the Worker services when `auto_heal`
is on, and ends with "Rule out version skew first".

**Cause, torchmonarch:** in a CPU loopback check on 2026-11-17, a 0.7.0 loop
and a 0.8.0 client, either way round, did not attach: they could not decode
each other's messages, so the config push waited out its whole budget.
Monarch's own file log held an INFO line, `deserialize message with M =
hyperactor::mailbox::MessageEnvelope`, an ERROR, `failed to receive ack within
timeout`, and a WARN, `connection to <address> lost: delivery timeout`, and
none of them named the versions. Each Worker loop records the torchmonarch it
imported in its actor ledger loop record, the probe the driver runs before
every attach reads it, and the driver refuses before it dials when it is not
the version the driver loaded. The driver reads that version once, at its
first mesh build after torchmonarch is loaded, and keeps it: an install
under a running ComfyUI changes the files on disk, not the code the process
runs, so the driver refuses until ComfyUI restarts. Something else in
ComfyUI may load torchmonarch before that first reading, so on Linux the
reading also checks that the native binding the process mapped is still the
file on disk (`/proc/self/maps`), and refuses with `torchmonarch was
reinstalled after this process loaded it` when it is not. Where that list
cannot be read, or the reading is taken while an install is under way, with
the old file still mapped under pip's stash path, nothing is settled and the
reading is the version installed at that moment. A refusal on the reading after a failed first
attempt restarts nothing, since a restart cannot change a loop's version, and
leaves the session usable. Doctor's `env` row reads the version installed on
disk; its `listener generation` row reads the one the running loop imported,
which a stopped or restarted process can make differ.

**Fix:** For a torch-version mismatch, install the same torch/CUDA build in the
driver and every worker environment; doctor treats the skew as a failure
because serialized objects and distributed kernels cross that boundary. Then
finish or stop every other render on these Workers, restart the Worker on each
box you changed, and restart ComfyUI if the driver
is the one that differs: a running ComfyUI keeps the torch it loaded, and
doctor's rows read what each disk holds, so they can all match while a render
still refuses. For two xFuser builds, install stock xFuser 0.8.0 on every box
([#104](#104-worker-setup-refuses-the-installed-xfuser-or-doctor-warns-about-it)).
A Gate PASS names the torch, CUDA and xFuser build it was proven under, so a
risky render on a mixed pair refuses rather than reuse a proof no box ran;
once the builds match, the PASS rows recorded on a matched pair apply again.
`dgxm update` uses `--no-deps`, so it does not replace torch.
When the driver's own torchmonarch is not the pin of its checkout (doctor's
`torchmonarch` row fails), or its files were changed, correct that first where a
Worker runs from a release slot: plain update refuses the slot, and `dgxm update
--verify` refuses the driver with `driver_pin_drift`. Finish or stop every other
render on these Workers, stop ComfyUI, then run the command that all three print,
`<the driver's python> -m pip install --no-deps --force-reinstall
torchmonarch==<pin>`. Without `--force-reinstall`, pip leaves a package of the
right version alone although its files were changed. Then run the update again.
For torchmonarch skew on plain source directories, run `dgxm update`
(synchronize the repo's exact pin with `--no-deps`, install/sync dgx-monarch
with `--no-deps`, restart, then doctor). When a host's
`~/.local/share/dgx-monarch/src` links into a release slot, as after guided
setup or a verified update, run `dgxm update --verify` instead: plain update
never changes a release slot. If the driver has already moved without those
Workers, repair that first
([#118](#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)).
Neither path resolves or replaces torch, NCCL, xfuser, or optional extras.
torchmonarch is pinned; bump it on all hosts at once. When the attach refuses
on a Worker loop's version, the driver and every Worker must run the same
release, and the refusal says which side is newer when the two versions
order. A loop that reports no version runs a release older than any driver
that reads one. When the driver is the newer side, it moved without its
Workers, by a hand pull or a rollback, and `dgxm update --verify` refuses
then with `prior_worker_drift`: on plain source directories, install the
driver's torchmonarch into the Python cluster.toml names, finish or stop every
other render on these Workers, then run `dgxm restart`, which syncs the
driver's source to the Workers; in release slots,
use the forward repair in
[#118](#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update).
This torchmonarch also requires `nvidia-ml-py`, which an install with
`--no-deps` does not bring: install it into each Python that gets the pin, the
driver's included, or the next update stops before any change and names it as
missing there.
When the Workers are the newer side, as after a verified update that ended
`partial`, put the driver's checkout and Python on their release and restart
ComfyUI (#118 says how for each partial code). When the refusal says `this process loaded
torchmonarch` or `torchmonarch was reinstalled after this process loaded it`,
restart ComfyUI before anything else if dgx-monarch was updated since it
started, since the process still holds the old pin; otherwise install the pin
into ComfyUI's Python if it is missing, then restart ComfyUI: no install
reaches a process that already loaded torchmonarch. The same
restart clears `Monarch runtime identity is unavailable` and `... not owned by
the ... distribution` once the install is right, since the process keeps
its first reading.

**ComfyUI and the Workers on two builds of dgx-monarch:** once an attach the
driver log warns and the browser shows `ComfyUI and the Workers run different
builds of dgx-monarch`, with each build and the boxes that run it. Results are
not tested in this state. The warning itself refuses nothing. Where the Workers
also differ from each other, the first load or render is refused, except in a
Fleet. On a pair installed from plain source directories or by guided setup, a
`git pull` alone does that: the Worker on ComfyUI's box runs from the same
checkout, and the other box keeps its copy. After a verified update every Worker
runs from a release slot, so a pull moves ComfyUI alone. Where a render needs a
new Gate proof, the proof stops: the render then runs on stock residency, or is
refused under FSDP, which has no stock fallback. A build here is a digest of
the package's Python files, so two commits of one version differ, and so does a
checkout with an edited or extra Python file; doctor compares version numbers
only and can pass. After a `git pull` in ComfyUI's checkout, move the Workers
too. That restarts them and ends every actor, whoever started it, so finish or
stop every other render on these Workers first. Then run `dgxm update` on plain
source directories, or use the forward repair in
[#118](#118-workers-in-release-slots-still-run-the-previous-version-after-a-plain-update)
in release slots. Where the checkout and the Workers moved under a running
ComfyUI, as a `git pull` and `dgxm restart` do on plain source directories
(`dgxm update` refuses then), restart ComfyUI, which still runs the code it
loaded. In local mode that restart is always the fix. A side that cannot read
its own files makes no claim, and nothing warns.

**ComfyUI and the Workers on two ComfyUI commits, or with different files:** a
load or a render refuses with `distributed artifact parity check failed:
ComfyUI and the Workers do not all have the same model/LoRA bytes and ComfyUI
commit`, and lists what each process it compared holds: `comfy` is its ComfyUI
commit, and `artifacts` has a signature for each model and LoRA file. The entry
with the host `driver` is ComfyUI itself; it can be missing where the Workers
already differ from each other. Where a signature differs, copy the same file
to every host; no process has to restart for that. Where `comfy` differs, put
the same ComfyUI commit on every host, then restart ComfyUI: its next load or
render starts new Workers, so there is no mesh to reset after it. Where ComfyUI
itself already runs that commit, as when only another host was behind, click
**Reset attached mesh** instead; that is enough. A process keeps the commit it
loaded, because a pull changes the files on disk and not the code that runs. So
the refusal stays until ComfyUI and the Workers have all started on that
commit, and a pull under a running ComfyUI can bring it when a new fleet is
built, in local mode too; only the restart clears it then. `unknown` means that
the process could not read its checkout's Git metadata when it started: correct
the checkout, then do the same. This refusal is about ComfyUI's own commit. The
warning above is about the files of dgx-monarch, and either can come alone.

## 9. Worker host death mid-render

An earlier host-death test observed `SupervisionError` after about 69 seconds,
responsive healthy hosts and same-mesh respawn after the host returned. That
result does not establish general same-driver recovery. The later 0.7.0
single-Worker stop/start check on 2026-10-13 (UTC) reproduced a replacement-attach
timeout and a poisoned driver transport; see [the dated lifecycle results](VALIDATION.md#lifecycle).
A poisoned transport requires a fresh driver after confirmed owned cleanup;
resetting its attached mesh does not clear that transport state. That check
came before per-start Worker ids; see [#2](#2-every-attach-times-out-after-one-failed-attach) for
re-attach after a Worker restart, and [#69](#69-worker-bring-up-is-interrupted-during-spawn-rollback-or-client-lease-startup)
for the one poison that lifts in-session since 1.5.0.

## 10. First RDMA latent return is slow

The [selected-rail measurements](VALIDATION.md#native-rdma) recorded a
1.989-2.139-second first-use native return cost. Repeated 32/64-MiB returns
benefited, while 8-MiB returns showed no consistent material gain. Those totals
combine pack RPC and read/drop/ACK; they are not network-only read timings.
Native return remains off by default. A failed or ambiguous native operation
must retain ownership until settlement; first-use cost never authorizes retry.
To measure your own selected rail, run the qualifier's `--timing` mode in
`benchmark/rdma_return_bench.py` in both orders and pair the reports with its
`--timing-summary` mode.

## 11. Custom sampler renders as euler / "sampler … is not registered on this worker"

**Symptom (0.1.0 and earlier):** a custom sampler picked in the KSampler
dropdown (RES4LYF `res_2s`, `res_3s`, …) renders at euler cost and quality;
multi-stage samplers silently under-compute. **Symptom (current):**
the render fails typed with "sampler ... is not registered with ComfyUI here",
or the SamplerCustom path fails deserializing a SAMPLER object. The error
opens with the box whose Worker lacks it, "On the sibling, actor call
dgxm_worker.sample failed.", unless the fleet runs on the driver's box alone,
where "here" is that box.

**Cause:** the pack providing the sampler did not import inside the worker
procs, so its names never reached the worker's `KSampler.SAMPLERS`, and
stock comfy substitutes euler for unknown names (dgx-monarch raises
instead). The known import blockers, fixed or diagnosable here:
packs that register server routes at import time hit a missing
`PromptServer.instance` in headless actors (workers install an inert stub);
packs whose python requirements are absent from the worker env
(RES4LYF: `pywavelets`, `opencv-python-headless`, `matplotlib`); and, before
1.5.0, packs that import one of ComfyUI's own extra nodes at import time.
ComfyUI loads its `comfy_extras` before any custom pack; a Worker that loaded
its packs without them met a circular import inside ComfyUI's own extras (rgthree-comfy:
`cannot import name 'reshape_latent_to' from partially initialized module
'comfy_extras.nodes_latent'`). Workers now load the extras with ComfyUI's own
loader before their packs, once, when a pack is there to load. They also put
ComfyUI's `comfy` folder first on the import path before the packs, as ComfyUI
does, so a pack that says `import model_management` loads. One step is left out
on purpose: ComfyUI runs each pack's `prestartup_script.py` before it loads the
packs, and a Worker does not, because such a script can install packages or
change the process.

**Fix:** check the Worker service log for `custom node pack … failed to import`.
The message names the cause, such as a missing dependency, and what to do about
it. Some faults end in a hint to skip the pack: write
`DGXM_SKIP_NODE_PACKS=<the pack's folder name>` into
`~/.config/dgx-monarch/worker.env` on the box the log belongs to, several names
with commas between them, give that file mode 0600 (`chmod 600`; a Worker ignores
the whole file while its group or others can write it), then **Reset attached mesh**
([CLUSTER.md](CLUSTER.md#setting-a-worker-side-variable)). It also says so when the
pack has a `prestartup_script.py` that the Worker did not run. If the import needs what that script sets up, the pack's samplers
work only in ComfyUI's own sampling nodes. A ComfyUI build that an organization
ships can require its own custom-node policy. A Worker then sets that policy up as
ComfyUI does and asks it before every pack, so a pack the policy refuses does not
load in the Worker either. When the policy cannot be applied or asked, the Worker
loads no further pack, and one error in its log starts with "this ComfyUI build
requires its organization's custom-node policy" and gives the cause. A stock
ComfyUI requires no policy. For a missing dependency, install
the pack's requirements into the worker python (`python` in cluster.toml) on
every host (e.g. `~/monarch-env/bin/pip install pywavelets
opencv-python-headless matplotlib`), finish or stop every other render on these
Workers, then run `dgxm restart` and render again. The log line
`preloaded N custom node pack(s)` counts successful imports.

## 12. bf16 / large model load hangs at "0 MB usable" (UMA)

**Symptom:** a large or bf16 model never finishes loading; the Worker service
log shows comfy sizing it at ~0 MB and offloading, and it recurs on every
render rather than being a one-off OOM. Or a refusal that says `this Worker
could not start on its GPU` (its paragraph is further down this entry).

**Cause:** comfy's `get_free_memory` reads `torch.cuda.mem_get_info`, which
under-reports free memory on GB10 unified memory (measured: about
61 GiB reported vs 118 GiB actually free at idle, worse mid-render). The
estimate loader sizes the model at ~0 MB usable and offloads it on every
`prepare_sampling` re-management, so a one-shot force-full-load cannot fix it.

**Fix:** automatic. The worker patches `get_free_memory` at comfy bootstrap
to `psutil.virtual_memory().available` on integrated CUDA devices (host RAM
and VRAM are one physical pool), divided by the number of GPUWorker actors on
the host. bf16 krea2 then renders single-copy. Confirm the log line
`patched get_free_memory for GB10 unified memory`. Discrete GPUs are
untouched and fp8 is unchanged (it always fit the estimate). Still tight? Stop
other processes that hold memory on the host, or run `dgxm reap`. Dropping the
page cache does not raise this reading, which already counts it.

**The driver's ComfyUI has the same reading, with another symptom.** With
DynamicVRAM on, ComfyUI's default, its weights are placed by comfy-aimdo,
which reads MemAvailable on an integrated GPU, so a model does not hang there.
But the same `get_free_memory` sizes VAE batches, so on a Spark a few minutes
into a session the driver encoded a batch of images one or two at a time and
gave the same graph different conditioning from one run to the next (a VAE's result for an image depends on the batch it
shared). The fix is automatic too: at node import the pack makes the driver's
ComfyUI read MemAvailable less a 7.6 GiB floor on an integrated CUDA device.
Confirm the driver log line `unified memory: ComfyUI in this process now reads
free memory as MemAvailable`. `DGXM_DISABLE_DRIVER_UMA_MEMORY=1` on the driver
turns it off. `dgxm doctor` shows which reading the running driver has in its
`driver memory reading` row: `reads the box as it is` with the two figures, or
a warning that it reads the device figure.

**The driver also encodes a batch of images one image at a time.** The
reading alone left one case open: a batch priced at most of the box (six 2048
views are priced at 82.8 GiB) still split by what the session had. So on the
same GPUs the driver's ComfyUI runs a VAE encode of several images as one
call of ComfyUI's own encode for each image, and a graph's conditioning is the
same bits at every size and in every memory state. Confirm the driver log
line `unified memory: a VAE encode of several images runs one image a call`.
What to know:

- Decode is not changed (measured with the UltraTex VAE on a Spark, its result
  did not depend on the batch), and neither is a video VAE or a tiled encode.
- Each image's latent is what stock ComfyUI gives for that image alone. A
  stock ComfyUI on a box with room encodes a batch of several images at once
  and gets other bits for the same images, so a multi-image conditioning made
  here does not match one made on a box without this pack. A single image
  matches. A stock render and a DGX Monarch render in this driver share its
  conditioning and are not affected.
- Every conditioning of several images changes once against an earlier build
  of this pack, whose driver encoded them in whatever batches memory gave.
- On a Spark with the UltraTex VAE it took 0.86 to 0.96 of the whole batch's time
  and a peak of 2.28 GiB where six 2048 views in one batch took 12.41 GiB. On
  the FLUX.1 and Chroma autoencoder it is slower: 1.115 and 1.142 of the
  batch's time at four and six images at 1024.
- `DGXM_DISABLE_VAE_ENCODE_ITEM=1` on the driver turns it off. If ComfyUI's
  encode call changes, the rule steps aside with one WARNING and ComfyUI's own
  batches answer. `dgxm doctor`'s `driver memory reading` row says which
  holds: `runs one image a call`, off by the switch, or stepped aside
  ([DESIGN](DESIGN.md), "The driver encodes a batch of images one image a
  call").

**Before a decode it cannot fit, the driver frees what the decode needs.** One
more case of the same kind. ComfyUI prices a VAE decode, finds its free memory
under the price, logs `0 models unloaded.` (with DynamicVRAM on it unloads no
model for a VAE) and decodes whole anyway. On a discrete GPU that ends in an
out-of-memory error and a tiled decode. On a Spark nothing stops it: on
2026-11-12, with the Spark under its clock cap (max 2100 MHz), a one-GPU video
render's decode took the box to 6.7 GiB available while the driver still held
32 GiB of text encoders that no later node needed. The render finished and
nothing failed, but nothing was holding the box there either. So on the same
GPUs, when the driver's ComfyUI is about to run a decode it prices above its
free memory, the pack first has ComfyUI free that much from the text encoders
it holds, through ComfyUI's own call, and asks the Workers to release the
device memory their last sampler left reserved and idle, which drops no
model. Then
ComfyUI's decode runs unchanged. On the build with it (dev `e77694c`, the
same day, the cap unchanged at max 2100 MHz and the highest reading 2093
MHz) that render kept 13.0 GiB available, and 6.2 GiB with the relief
switched off
([VALIDATION](VALIDATION.md#release-build-low-memory)). The Workers' part
came later. On dev `45e07cc` it asked them only where the decode was still
short, and in its proof block the two decodes read on a pair each fitted
once the driver's text encoder had given up memory, so the Workers were not
asked, and the first Spark (under its clock cap, max 2100 MHz, highest
reading 2093 MHz) read 10.34 and 9.99 GiB through them
([VALIDATION](VALIDATION.md#found-on-dev-45e07cc)); dev `fd03947` asks
them whenever the relief acts, and in the same state two Worker actors
released their idle pools and the first Spark (the same cap and reading)
read 16.08 GiB through the decode ([VALIDATION](VALIDATION.md#proof-block-fd03947)). Confirm the driver log line `unified memory:
before a VAE decode that ComfyUI prices above its free memory`. When it acts
it logs one line that starts `decode relief:` with ComfyUI's price, the idle
models it freed from, and what MemAvailable read on each side; when it asked
the Workers, the line adds `Worker actor(s) then released their idle device
pools` with MemAvailable before and after, or says the Workers were not
asked and why. What to know:

- The decode is ComfyUI's own call with the same arguments, and freeing
  changes no weight. A video or a single image decodes to the same bits as
  before, with two exceptions: the VAEs of MiniMax H3 and SeedVR2 choose how
  they decode one item by the free memory they read, so the relief can change
  that choice, towards the one a box with room takes. A decode of several images
  takes as many a batch as ComfyUI's free memory allows, as it always did.
- In the driver only text encoders give up memory, and on the Workers only
  the idle device memory their sampler left. Every other model stays loaded: the
  diffusion model, the VAE, CLIP vision, a ControlNet, and each Worker's
  models and decode VAE. A decode made while a sampler runs (a preview node
  that decodes at every step) frees nothing.
- What it costs when it acts: a text encoder that gave up memory loads it
  again when you next change the prompt's text. An unchanged prompt pays
  nothing.
- It adds room and does not bound a decode. If the line ends `is still priced
  above the ... free and runs as ComfyUI runs it`, or says `ComfyUI held no
  text encoder here to free from` with no Workers' release after it, nothing
  was left to give: use VAE Decode (Tiled), a shorter clip or a smaller
  frame.
- Whenever it acts it also asks the Workers of the fleet that served the
  render for the device memory they hold idle after sampling (6.4 GiB on
  record on a pair). The line says one of three things about that: `Worker
  actor(s) then released their idle device pools` with MemAvailable on each
  side, `the Workers were not asked` and why (another render owns the mesh,
  or the fleet is not set up), or `no fleet was attached`.
- It keeps everything under `DGXM_DISABLE_DRIVER_UNLOAD=1`, and with
  DynamicVRAM off, where ComfyUI unloads for the decode itself. When it keeps
  everything for a decode that is short, it says why once: `the driver kept
  what it holds because ...`.
- `DGXM_DISABLE_VAE_DECODE_RELIEF=1` on the driver turns it off, for
  diagnosis. If a call it makes fails, it steps aside with one WARNING and
  ComfyUI's own decode runs. `dgxm doctor`'s `driver memory reading` row adds
  a clause only when it is off, stepped aside or not installed
  ([DESIGN](DESIGN.md), "Before a decode priced above free memory, the driver
  frees what the decode needs").

**A refusal that says `this Worker could not start on its GPU`, or a Worker
that makes room for its GPU context.** A Worker makes its CUDA
context at its setup (the first render, or the UNET loader under an explicit
topology), and on a Spark the NVIDIA driver needs free memory for it: memory
the page cache holds does not count, although the system would give it back.
On 2026-11-12 three Worker starts with 1.52, 4.61 and 8.85 GiB free and
44.7, 47.4 and 50.8 GiB available ended in `Actor call dgxm_worker.setup
failed` and `CUDA error: out of memory ... from cuDevicePrimaryCtxRetain`;
other starts worked with 8.87 GiB free and with less, so it does not
happen every time. Each failure came while another program held tens of GiB. Reading
large files is not enough to cause it: 260 GiB of model files read with
nothing held left 26 to 28 GiB free. So before its first CUDA
call a Worker now reads the box's memory, and if less than 16 GiB is free
while 21 GiB or more is available it writes to up to 16 GiB of memory and
releases it at once, which makes the system give that much page cache back,
and then makes its context straight away. Where a memory limit sits on the
Worker's unit or above it (a `MemoryMax=` or `MemoryHigh=` an operator added,
or a container, under cgroup v2, v1 or both), "available" is at most the least
room the Worker reads under that limit. The reading is one sample, not a
reservation, so another process can use that room before the step writes. The
product sets no such limit. A limit the Worker cannot read, a limit or usage
file that holds no byte count, or a set limit with no usage file beside it
leaves 0 available, so the step writes nothing, and the journal says once, at
WARNING, `the Worker cannot tell its cgroup memory limit` with the file. What
you may see:

- **In the Worker's journal, `free memory was N GiB with M GiB available, so
  the Worker made room for its GPU context: X GiB touched and released in S
  seconds`.** Nothing to do. It took a few seconds, and files read earlier
  are read from disk again when next used.
- **`the Worker made no room for its GPU context: ...`** in the same place.
  Free memory was short and the step did not run; the line says why (too
  little available to do it safely, or a GPU with memory of its own).
- **A refusal that says `this Worker could not start on its GPU: the NVIDIA
  driver could not get memory for a new CUDA context`.** The context could
  not be made even so. The text gives the free and available memory of the
  Worker's box and what the Worker did first. Close a program that holds
  memory, or wait for a large download or file copy to end, then click Reset
  attached mesh and queue again. If nothing can be closed, a root shell can
  drop the page cache (`sync; echo 3 > /proc/sys/vm/drop_caches`). On a pair
  it takes about ten minutes to show, and it opens with the box that
  failed: "On the head, ..." or "On the sibling, ...". The Worker that
  failed answers at once, but the other one goes on waiting at the group's
  rendezvous for it, and the driver's clean-up of the failed setup waits
  behind that until the wait gives up. When the sibling's Worker is the one
  that failed, the driver's log says at once, at WARNING, `rank 1's setup
  failed while rank 0 had not answered` and how long the clean-up may wait;
  the refusal follows when the clean-up ends. A render that sits
  with no progress right after a reset or a restart, on a box that is short
  of free memory, is this wait. A render with `comfy_managed` on that stops
  inside its first step on a roomy box is another matter
  ([#62](#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses),
  "A render that stopped inside its first step").

`DGXM_DISABLE_CONTEXT_ROOM=1` on the Worker (in its `worker.env`, then a
recycle: [CLUSTER.md](CLUSTER.md#setting-a-worker-side-variable)) turns the
make-room step off, for diagnosis; the refusal stays. The Worker's status (`context_room`) gives the
GiB touched, the seconds, and free memory before the step, after the release
and at the context. Under comfy-managed residency the Worker makes the room
and leaves the context to ComfyUI's own start a moment later, so memory
freed can be taken again in between; its status then reads "left to the
bootstrap", and a second journal line gives what was free when the context
was asked for. On hardware (dev `48e0509`, 2026-11-12 and 13, the first Spark under its stability clock cap, max 2100 MHz, highest reading 2093 MHz) every start with under 16 GiB free made room in about 4 s and made
its context, on one GPU and on the pair; the refusal itself was not seen,
because the failure did not come back with the step switched off
([VALIDATION](VALIDATION.md#worker-context-starts);
[DESIGN](DESIGN.md), "A Worker makes room for its CUDA context before it
creates one").

**A LoRA stack with `lora_low_rss` off is refused, or baked in place.** With
the switch off a Worker bakes a stack ComfyUI's classic way, and that bake
takes memory beside the weights that the price used to leave out: on
2026-11-12, with the Spark under its clock cap (max 2100 MHz), 12.3 GiB for a
7.1 GiB stack that patches 1660 weights of an LTX 2.3 scaled FP8 file, and 5.0
GiB for a 0.3 GiB stack that patches 480 of them. The stock price now carries
it (`N GiB for the LoRA stack's classic bake` in a refusal's brackets). What
you may see:

- **A refusal where the load used to start.** The old price admitted some
  loads that then took the box under its floor. The refusal names the classic
  bake's share, and, after it, what baking in place would need and why that
  was not done.
- **`LoRA bake: the classic bake of this stack needs ... so the Worker baked
  it in place on the loaded model`.** The classic bake did not fit, baking in
  place did, and the identity gate has passed this model and LoRA combination's
  in-place bake. The render is the same weights. The model then holds no
  weight backup, so the next LoRA change on it reloads it from disk.
- **`no identity-gate PASS for this combination's in-place bake came with
  this load`.** The Worker bakes in place only for a combination the gate has
  passed, and with `lora_low_rss` off the gate gives no PASS for a LoRA stack:
  its first-use check does not run then, whatever `slab_weights` says. Render the combination once with `lora_low_rss` on (the
  default on a DGX Spark): the
  first-use gate records its PASS, and the same graph with the switch off is
  then baked in place when the classic bake does not fit. Change nothing else
  on the Init node between the two renders: the PASS counts only for the same
  settings with the switch on. Or free memory, or leave the switch on.
- **What the price adds depends on the checkpoint's format**, sized from
  what loads took on hardware on 2026-11-12:
  - scaled FP8 (LTX 2.3's file), BF16 and FP16: 2 GiB plus 7.5 MiB for each
    weight the stack patches;
  - INT8 ConvRot: 2 GiB plus 4 MiB for each patched weight. One recorded
    exception: the shipped Wan-Animate 2 template's INT8 file is charged 2
    GiB with no 4 MiB share while the Worker's reserve is the default 8 GiB
    or more (see below);
  - plain FP8: 2 GiB.

  A LoRA saved as LoHa, LoKr, GLoRA, OFT or BOFT is not mapped to the
  weights it patches, so it is charged for every weight of its checkpoint,
  the dearer side.

  **The Wan-Animate 2 INT8 file and the Init node's `reserve_vram_gb`.** A
  whole classic load of that model with its LoRA takes about 4 GiB more
  than the 2 GiB charge promises and, on one GPU at the shipped 81 frames,
  still left the 5 GiB floor in every load on record (lows of 7.01 to 7.68
  GiB on dev `48e0509`, the Spark under its clock cap, max 2100 MHz, highest
  reading 2093 MHz), because
  ComfyUI places a model whole only when its free reading covers the model,
  the Worker's reserve and its own estimate for the latent; under that it
  places the model partly, and the low-RSS route bakes it for less. That was
  measured on this one model at a reserve of 8 GiB, the default on a DGX
  Spark (`reserve_vram_gb` at 0, and no `reserve_vram_gb` under
  `[worker_args]`), so it is granted only there: for that model, at a
  reserve of 8 or more. If you lower the reserve under 8, ComfyUI places
  the model whole on a tighter box, so the price adds the 4 MiB share to
  cover the whole load itself: the shipped template is then admitted from
  about 44.5 GiB (45.2 on an empty Worker) where the default reserve admits
  it from 39.6 (40.3). A refusal in that band with a lowered reserve is this
  rule; set `reserve_vram_gb` back to 0 and on one GPU the same load
  renders. Every other INT8 ConvRot model pays the share at any reserve
  until a whole load of its own has been measured. (On a pair, a rank that
  ComfyUI loads only partly is refused with the `partial_load_divergence`
  text whatever the reserve; that is #79, not this rule. A rank that loads
  it whole takes more than one GPU does, and with the backup kept the first
  Spark read 4.29 GiB at readings near 53 GiB on dev `48e0509` (under its
  clock cap, max 2100 MHz, highest reading 2093 MHz); the ranks
  now give their backups up together where one is short, as the next
  paragraph says.)

  **A clip much longer than the shipped ones, with `lora_low_rss` off.** Three
  shipped templates run with the switch off and a LoRA: `dgx-monarch-wan-animate2`,
  `dgx-monarch-wan-animate2-bfloat16-warm` and `dgx-monarch-wan-animate2-memory-saver`,
  each at 81 frames. With the switch off ComfyUI's classic bake keeps a host
  copy of every weight the LoRA patches for the whole render, and the
  sampler's memory grows with the clip faster than ComfyUI's own estimate of
  it. No price knows the clip's length. At 81 frames the tightest reading
  that still loads the model whole leaves about 6 to 7 GiB. At 241 frames it
  would leave about 4.4 GiB, under the 5 GiB floor (projected from a roomy
  241-frame render that took 52.4 GiB where 81 frames takes 39, one GPU,
  2026-11-12, the Spark under its clock cap, max 2100 MHz, highest reading
  2093 MHz). If you lengthen a
  clip well past the shipped length on a box with little memory to spare, turn
  `lora_low_rss` on, which keeps no such copy, or free memory first. On one GPU
  the Worker now frees that copy by itself before the first step when a whole
  load leaves less room than the sampler is estimated to need, the room
  counting the device memory the Worker already holds idle from its last
  render (its sampler takes that first); it logs a line
  that starts `LoRA bake: ComfyUI loaded this model whole`, and the next LoRA
  change on that model reloads it from disk. On a pair the ranks act together.
  A rank holding a stack's backup asks all ranks to free theirs when room
  falls below either the known batching estimate or the known sampling
  minimum. If any rank cannot free its backup, all keep theirs. If room
  remains below the sampling minimum on any rank, the render refuses before its first step, naming the rank and the
  figures. The refusal leads with the words of the rank that was short, or whose model was wrong after
  the free, and names its box, whichever box's error reaches the driver; that box's Worker journal logs
  the same refusal at WARNING, and has its cause whole where the refusal's copy ends "cut to fit the
  ranks' exchange". Comfy-managed residency carries no LoRA, and neither one GPU nor a pair
  weighs its model's backup, which holds only the small weights ComfyUI's own loader keeps
  loaded. What a rank needs counts, beside ComfyUI's estimate, the shared memory a
  fresh Worker still maps in its first forward, about 2.7 GiB (about 0.1 on a warm Worker); the figures say
  how much of the need it is. Where a Spark is short enough that the Workers
  free the backup, the kernel can spend a minute or more compacting that box's
  freed memory during the first forward, and that box's GPU can run at reduced
  power meanwhile; on a pair the other Spark waits for it. The
  render and its latent are the same. On 2026-11-13 one held pair render sampled one step in 89.5 s on
  each rank and its repeat in 55.2 s, against about 38 s with the backup kept,
  and a later held, freed render took 36.8 s; on a later build two more held
  pair renders that day read 97.27 s and 135.25 s against 39.27 s, up to 96 s
  more. One GPU showed no such cost. More free memory on that box before the render
  avoids it. On hardware (dev `45e07cc`, 2026-11-13, the first Spark under its
  clock cap, max 2100 MHz, highest reading 2093 MHz) the INT8 template's
  low at a tight reading went from 7.0 to 7.7 GiB with the copy kept to
  15.82 with it freed on one GPU, 241 frames read 25.07 GiB, and on a pair
  both ranks freed and the first Spark read 22.28 GiB where it had read 9.68
  near 60 with the copy kept
  ([VALIDATION](VALIDATION.md#proof-block-45e07cc)). In a fleet that pairs a Spark with a GPU that has memory of its
  own, that GPU's rank takes no part and keeps its backup, so where the
  lines and the refusal say every rank freed, they mean every rank on
  unified memory. A load ComfyUI placed only partly
  whose bake could not be finished for room is still as above. If a pair's
  render is refused with `pair_backup_room` after the ranks freed their
  backups, the same queue is refused again until memory is back: clear the
  Sparks (Clear and retry where the panel offers it, or Reset attached mesh)
  and queue again, shorten the clip, or free memory on the box the refusal
  names; turning `lora_low_rss` on does not help a model whose stack is
  already baked in. A Worker gives a dropped model's host memory back at the
  drop and at a hard clear; a soft clear returns its device pool only.
  `DGXM_DISABLE_BACKUP_FREE=1` on the Worker (in its `worker.env`, then a
  recycle; on a local mesh the environment ComfyUI starts in serves too:
  [CLUSTER.md](CLUSTER.md#setting-a-worker-side-variable)) turns that step off,
  for diagnosis; the Worker then logs what it would have weighed and keeps the
  copy.

  The stack's own LoRA files are added, each as often as the stack lists it,
  when the price is read before the Worker has read them: a load into a
  Worker that holds no model, and every fleet quote. A Worker that reads
  the stack before deciding to reload can omit those reads from the later
  classic bake estimate only when it knows every file size and still holds
  enough of the stack. Otherwise it counts the known files, even if another
  file could not be sized.

  A refusal prints the figure. If a load with `lora_low_rss` off is refused
  on a box you believe has room, the default setting (`lora_low_rss` on) is
  not priced this way and is not refused so. If you need the switch off,
  render the combination once with it on: the gate records its PASS, and
  from then on the Worker bakes in place wherever the classic price does not
  fit.

The default, `lora_low_rss` on, is not affected ([DESIGN](DESIGN.md), "A LoRA
stack's classic bake has a price").

## 13. uly2+fsdp / ring2+fsdp render deadlocks (hangs, no error)

**Symptom:** an FSDP topology combined with sequence parallelism (uly2+fsdp;
ring2+fsdp is refused) shards the model correctly, then the render hangs
forever with no error raised.

**Cause:** FSDP all-gather runs over the world group while USP's Ulysses
all-to-all runs over the ulysses group: two NCCL communicators on the same
2 ranks. On world=2 their collectives co-schedule and deadlock. This is not
NCCL_PROTO=LL (a separate FSDP-killer; never set it).

**Fix:** automatic. Every worker setup sets NCCL_LAUNCH_ORDER_IMPLICIT=1 before
any communicator exists, whatever the topology (needs NCCL >= 2.26). NCCL reads
the variable once, at a process's first launch, and keeps it, so setting it
only for fsdp with sequence or CFG parallelism leaves a worker first set up
plain unguarded for later fsdp+SP renders; this caused stalls in testing. The env var is the whole guard. The fsdp adapter's empty FSDP2
forward-prefetch list pins a torch default and is no part of the fix
(worker_args `fsdp_prefetch_depth` above 1 fills it: a measured speed
setting, not a guard). The same guard covers `cfg2+fsdp` and `dp2+fsdp`. The
render is then byte-identical to the resident result, sharded to ~1/world
weights per rank, and slower for the all-gather in each block: in the September
2026 campaign `uly2+fsdp` took 0.97 to 2.05 times as long as `uly2`, 1.53 times
in the middle, over 69 matching pairs of warm image renders of 20 s or more
([ADAPTERS.md](ADAPTERS.md)). Still deadlocking? Confirm NCCL >= 2.26 on every
host and that no fabric profile sets NCCL_PROTO.

**Four or more Sparks.** There the guard is not enough for `uly2+fsdp`. It fixes the
order in which the two kinds of traffic start, and from CUDA 12.3 on lets them overlap.
A community four-Spark user saw 7 of 22 `uly2+fsdp` renders of Qwen-Image 2.1 hang on
1.5.0, with all four GPUs at 96% and about 10 W, and none of `cfg2+fsdp` or
`dp2+fsdp`. Since 1.5.1 every exchange inside the sequence group waits for the
traffic before it, under FSDP on more than two Sparks alone; the Worker log says so
once per setup. In that user's test, 27 of 27 renders with such a wait around Qwen-Image
2.1's gathers finished with the same latents, in slightly less time. The wait around the attention of
the other models has not run on four Sparks. Two Sparks need no wait: the same render
finished 25 times out of 25 there ([VALIDATION](VALIDATION.md#fsdp-repeats-2026-12-31)). If a render still hangs there, use
`cfg2+fsdp` or `dp2+fsdp` and please report it.

## 14. First render pauses ~9 s with `compile_dit` on

**Symptom:** with the Init `compile_dit` widget enabled, the first render
pauses (looks hung) before the first step; later renders are fast.

**Cause:** `max-autotune-no-cudagraphs` compiles each DiT block on its first
forward, causing a one-time inductor autotune warmup (about +9 s measured for
the fp8 Triton GEMM search; [VALIDATION.md](VALIDATION.md)). Expected, not a
hang.

**Fix:** let it finish once; the compiled blocks persist for the actor's life
(later renders and LoRA hot-swaps reuse them). It is opt-in and per-model. A
successful pass logs `DiT: N blocks compiled`. When a block cannot be wrapped,
the Worker unwraps the blocks it had wrapped, so the whole model runs eager on
that rank (log `DiT block compile failed (...); every block of this model runs
eager on this rank`). On a fleet the ranks then agree before sampling: where
one rank's compile failed, every rank runs eager and says so (log `DiT compile:
a rank could not compile its DiT blocks, so this rank runs every block eager
too`), so no render runs one model compiled on one box and eager on the
other. A rank whose compile failed for one of its models also unwraps its
other model, so both run eager. Wrapping is all these logs cover: dynamo traces each block on its first
forward, inside the render, and a failure there fails that render instead of
falling back to eager. Community GB10 tuning notes report one such failure
for MiniMax H3 INT8, whose MLP takes ComfyUI's `linear_input_act` path into
comfy-kitchen; it has not been reproduced here. Turn
the widget off to skip warmup entirely (the compile flag is cleared on the
next setup).

**Where the warmup is cached:** Worker services keep torch inductor's cache
on disk, in `~/.cache/dgx-monarch/inductor/torch-<version>` (mode 0700), so a
reboot or a Worker restart does not pay the autotune again; a new shape or a
new torch build does. Torch's own default sits under `TMPDIR`, which the
Worker usually puts on tmpfs. To place the cache elsewhere, set
`TORCHINDUCTOR_CACHE_DIR` in the environment the Worker service starts with;
the directory must be private to the account, because inductor loads the code
it generates from there. A unit that a verified update wrote clears its
environment, so a drop-in does not reach it and the Worker keeps the default
there ([CLUSTER.md](CLUSTER.md#setting-a-worker-side-variable)). If the Worker cannot make the default directory, it
says so at start and torch keeps its default. After a torch upgrade the old
version's directory is unused and safe to delete. Local mode, with no
`cluster.toml`, does not move `TMPDIR`, so its actors keep torch's default
under ComfyUI's own `TMPDIR`, or ComfyUI's `TORCHINDUCTOR_CACHE_DIR` when it
has one.

**Which models it compiles:** only a diffusion model with a top-level
`blocks` list: Krea2, MiniMax H3, MiniMax-H3-Image, the Wan family (Wan 2.1 and 2.2, SCAIL,
Wan-Animate 2, WanDancer), CogVideoX and Anima. Krea2 is the one measured;
the others compile without a fidelity record. Every other family names its
lists otherwise, such as Qwen-Image's `transformer_blocks` or Flux's
`double_blocks` and `single_blocks`, so it compiles nothing and the worker
logs `compile_dit: ... has no blocks list (its blocks are in ...), so nothing
was compiled; running eager`. Those lists stay eager on purpose: compiling
them would put unmeasured code under the compiler, such as the per-call text
projection swap the dual-stream adapters run inside each block under pure
Ulysses. Once a load has detected one of these families, compile_dit leaves
its requested slab residency available. A family this release does not know
stays stock under compile_dit, and so does the first load of unfamiliar
bytes: the worker never uses a header guess to combine slab residency with a
potentially compilable model.

## 15. Attaches still time out after `dgxm restart` (driver-side wedge)

**Symptom:** Worker services freshly restarted, `dgxm doctor` fully green, yet every
attach from ComfyUI still hits `MESH_ATTACH_CONFIG_TIMEOUT`, and a worker may
die hard (supervision: "no status received") on the first load after restart.

**Cause:** the long-lived driver ComfyUI process is holding poisoned Monarch
client state from an earlier crashed mesh. The worker-side self-heal
(defunct-mesh eviction) covers actor deaths, but a client whose transport state
was corrupted by successive crashes can keep emitting attaches that cannot
succeed, which then wedge the fresh Worker services again ([#2](#2-every-attach-times-out-after-one-failed-attach)).

**Fix:** restart the driver ComfyUI process as well as the Worker services:
finish or stop every other render on these Workers, run `dgxm restart`, then
kill and relaunch the comfy process (by PID or
`fuser -k <port>/tcp`; never an inline `pkill -f "main.py …"`, which
self-matches the shell issuing it). A fresh driver and Worker services attach cleanly.

**After a reply-channel timeout:** restored connectivity may leave the driver
unusable even when both Worker services remain healthy. In the reply-channel
fault test, Monarch closed the client reply channel after its 30-s
acknowledgement-delivery timeout. Collection timed out at its 10-s deadline,
but both reattach attempts in the same process timed out. After confirmed
owned-actor cleanup, a fresh driver completed two render and cleanup cycles
without restarting either Worker. Restart ComfyUI or the headless driver for
this case; do not treat traffic restoration as proof that the existing client
can be reused. The [test scope and failed same-process
recovery](VALIDATION.md#reply-channel-fault) are recorded separately from
successful recovery in the new process.

## 16. `single` preset refuses because the latent batch does not divide dp

**Symptom:** topology `single` on a multi-rank cluster rejects a batch-1
render, saying the preset leaves dp2 but latent batch 1 is not divisible by 2.

**Cause:** explicit presets tile the whole world: `single` at world=2 derives
dp=2 (each rank renders a batch slice), which needs `batch % 2 == 0`. Only
`auto` folds spare ranks into ring for batch-1 renders; explicit presets are
always interpreted literally.

**Fix:** use batch size 2 (two images, one per rank), or Init `mode=local` +
`gpus_per_host=1` for a true one-GPU render, or leave topology on `auto`. A
ComfyUI session that has used the cluster must restart before it can use
`mode=local`. A refusal that sends a render to topology `single`, as Krea2's
does for reference latents, ends here on two or more GPUs at batch 1. Take the
one-GPU run then, because `auto` can pick the topology that refused.
A batch that VAEEncode turns into video frames, as in the Kroma upscale graph,
stays at 1 whatever the batch widget says, so only the last two fixes apply
there; see [the Kroma notes](MODELS.md#model-kroma).

The same refusal also appears at the loader node, before anything loads,
whenever a sampler that takes this loader's model, directly or through the
dgx-monarch nodes that hand a model on (LoRA, model sampling, Skip Layer
Guidance, H3 context windows, the Qwen Image 2.1 cache or a guider), reads a
literal batch from an empty-latent node ComfyUI ships, including the Flux 2, Chroma
Radiance, Hunyuan Image and HunyuanVideo 1.5 latents, or from one of ComfyUI's
nodes that make the latent themselves (WanImageToVideo, Wan22ImageToVideoLatent,
WanSCAILToVideo, WanAnimate2ToVideo, Bernini Conditioning, TextEncodeQwenImage21
and TextEncodeMageFlowEdit). It is class P at both
places, with one message: no consent and no extra memory changes what a batch
of 1 can be split into, so no card appears, and a graph that is both over
budget and batch indivisible is told about the batch rather than offered a
rescue it cannot use. The Fleet KSampler runs one world-one job per GPU, so
its batch never splits and the loader never refuses it, and a branch on
another loader answers to that loader alone. A batch wired from another node,
one the loader cannot read as a literal, or a sampler the loader cannot tie
to its model (a switch or a third-party node in between) gets its answer at
render submit from the real tensor. The MiniMax H3 audio+video latent states no
batch at all; the packed-latent rule refuses its packed shape above dp1
instead, as it does LTX's audio and video latent. No batch size helps there:
use a `uly*` preset whose degree is the whole world (`uly2` on two Sparks,
`uly4` on four), or the one-GPU run.

**A batch that divides can still refuse, for its start noise.** The sampler then
refuses before the first-use check. After its class tag the line starts like this:

`dp2 needs one row of start noise for each latent in the batch and got 1 for 4: the latent still carries the batch_index list`

Get Latent From Batch writes a `batch_index` list with one entry for each latent it
takes, and ComfyUI draws one row of start noise for each entry. LatentCutToBatch then
changes the number of latents and hands the old list on. The refusal is class P: no
consent changes it, so no card appears. A sampler that adds no noise does not read the
list and renders.

- Put ComfyUI's Latent Batch Seed Behavior node on the latent, right before the
  sampler. `random` drops the list and gives each latent a noise of its own. `fixed`
  gives every latent the noise of the list's first entry.
- One entry for several latents: on one GPU, ComfyUI starts them all from that one
  noise on a flow model, such as Flux or Wan 2.1, and stops on CogVideoX, SD1.5 and
  SDXL. Where one GPU renders it, a topology that keeps the whole batch on every GPU,
  such as `uly2` on two, does the same.
- Two or more entries that do not fit the number of latents: ComfyUI stops on one GPU
  too, except on a model whose sampling leaves the noise out, such as Wan FlowRVS. Only
  the node helps under data parallelism. Earlier releases rendered some of these on
  `dp2` without a word on a flow model, such as two entries for four latents.

Where the line says `from the NOISE input` instead, the list has no part in it: a node
such as VOIDWarpedNoiseSource handed Sampler Custom a noise with rows of its own. The
driver does not count those, so the Workers refuse, before the first step. Give that
input one row for each latent. For a single row, `uly2` on two GPUs does what one GPU
does, where one GPU renders it. On the first render of a combination this refusal ends
the first-use check, and `slab_weights` and `lora_low_rss` then stay off for that
combination, also once the NOISE is right and after an Identity Gate PASS: restart
ComfyUI to get them back.

## 17. FSDP load refused: LoRA or non-bf16 checkpoint

**Symptom:** an FSDP preset (`uly2+fsdp`, `cfg2+fsdp`, `dp2+fsdp`) refuses
checkpoint precision or LoRA loading. A changing checkpoint may instead raise
`ArtifactBindingError` after the driver header preflight.

**What to do:** use a stable bf16, fp16, fp8, or int8 safetensors checkpoint.
For LoRAs, enable `lora_low_rss` and use bf16, fp16, or plain-dtype fp8 without
a comfy-kitchen wrapper. Otherwise use a resident topology (`uly2`, `cfg2`,
or `ring2`). These are class P refusals, with no waiver.

| Refusal | Meaning and remedy |
|---|---|
| `LoRA on FSDP-wrapped models needs lora_low_rss on` | Enable `lora_low_rss`. The shard-aware bake reads pristine checkpoint weights and retains each rank's dim-0 chunk; ComfyUI's load/backup path must not touch those shards. |
| `LoRA on an FSDP-wrapped model is not admitted for this checkpoint` | Comfy-kitchen scaled fp8, fp8mixed, and int8 (with or without convrot) are unsupported for this bake. Neither `lora_low_rss` nor `auto_gate` can admit them. A plain `float8_e4m3fn` file, such as Qwen-Image, is different and can be admitted. |
| `FSDP capacity mode supports bf16, fp16, fp8 and int8 checkpoints at launch (got quant=…)` | Use an admitted source precision. mxfp8/nvfp4 lack registered shard layouts; `weight_dtype=fp8_*` casts lack file-backed shard bytes. |
| `ArtifactBindingError` | Finish downloads, syncs, renames, and symlink changes on every host. Confirm the logical model name resolves to the intended stable file, then reselect or rerun the loader. |

If ComfyUI's default turns a BF16 source into FP16, select explicit `bf16` in
the DGX Monarch UNET loader. This changes live dtype only; it cannot convert an
FP16/FP32 source into valid BF16 evidence or bypass the header check.

**Precision limits:** uniform bf16/fp16 safetensors are admitted. A bf16 core
may include fp32 islands totaling at most 5% of file bytes; these are
replicated, with `quant=bf16` and
`live_dtype_profile=bf16_core_fp32_islands_v1`, plus island count and bytes.
Wan's exact small FP32 input convolution has its separate
`wan_fp32_patch_embedding_v1` profile, audited only with a bf16 core. The fp16
Wan pair with fp32 ingress layers must use resident topology or a bf16 source.
Above the 5% ceiling, mixed fp16/fp32 and all-fp32 files report `quant=fp32`
and refuse. Unrecognized precision or custom operation/quant wrappers report
`quant=unknown`. Legacy `.ckpt`/`.bin` cannot prove source precision; obtain or
convert a readable safetensors file. An explicit bf16 cast cannot admit them.

**LoRA checks can also fail during baking.** Quantized-key detection uses
`scaled_fp8`, I8 tensors, `*.comfy_quant`, `_quantization_metadata` in
`__metadata__`, or a `*.weight_scale` sidecar beside F8/I8 weights. Missed
markers are checked again by `capture_record`/`bake_key` in
`actor/fsdp_lora.py`.

FP32 islands need live/file dtype agreement too, which the header and coarse
profile cannot establish. Krea2 RAW bf16 casts its island to bf16 and fails
`_file_tensor`; ChromaRadiance's two islands remained fp32 in the measured
base FSDP census ([VALIDATION.md](VALIDATION.md#evidence-radiance)). The per-key
check raises a rank-symmetric, class P `UnbakeError` when agreement fails.

**Checkpoint and cleanup ownership:** the driver binds the descriptor to
device, inode, size, mtime, ctime, and the `diffusion_models` resolver result,
then re-resolves before any cache reuse, mesh lifecycle, setup, or load RPC.
Replacement, retargeting, disappearance, metadata drift, or remapping refuses.
Each worker independently checks the same identity before and after ComfyUI
loads it.

An aborted FSDP Gate reload, incomplete rank evidence, failed A/B comparison,
or rejected provisional PASS unloads all ranks exactly once. Cleanup requires
exactly one positive `unloaded` response per expected rank. Otherwise the mesh
becomes DIRTY; failure to publish DIRTY makes the handle defunct. Recycle the
client-owned mesh before retrying.

## 18. First LoRA change on a quant model is one-time slow (HISTORICAL)

**Symptom (older builds):** the first int8/fp8 LoRA change was 2-4x slower,
with a large `gpu_load` phase such as
`sample 117.44s (hot-swap gpu_load 67.4s)`. Later swaps returned to about 10-20 s.
This was quant-kernel warmup on the reload, not the swap itself, a leak, or
model eviction (`disable_smart_memory` defaults on).

**What to do:** update dgx-monarch. Retesting with slab weights, lazy un-bake,
and ComfyUI nightly found flat int8 swap times (10.9/9.7/9.7 s), with only the
initial bake still slow. If the first-swap slowdown returns, enable Init's
`load_profile`: it profiles each `load_models_gpu` call lasting at least 2 s
into a private, exclusively created
`~/.cache/dgx-monarch/profiles/dgxm-load-profile.<pid>.<t>.<random>.txt`; the
newest 20 reports are kept.

A large `gpu_load` on *every* render indicates eviction instead. Check
`uma_reserve_gb` pressure and co-resident workloads.

A LoRA added to a bare base on an older build, with `lora_low_rss` off, could
spend minutes there too, for a different reason: `sample 269.40s (hot-swap
gpu_load 230.2s)` on the BF16 Wan-Animate 2 memory-saver template (2026-11-05).
ComfyUI copied the whole model off the GPU before it applied the LoRA. The
Worker now drops the bare base and loads base and LoRA fresh instead, at the
same price, and its journal says so: `a LoRA change on <file> would copy the
model off the GPU first ... so it is not hot-swapped: base and stack load
fresh, or bake in place`, followed by an ordinary `load` line.

## 19. Blank ComfyUI canvas (grid renders, no menu/sidebar) after an update

**Symptom:** ComfyUI serves, the litegraph grid and FPS counter render, but
the Vue UI never mounts: no menu, no sidebar, stacked error toasts, a
full-screen block overlay. The browser console shows vue-i18n/vite errors
inside the frontend bundles. dgx-monarch's routes and extensions all answer
200, so the only doctor row that sees the fault is `frontend/backend skew`.

**Cause:** frontend/backend version skew. The served ComfyUI frontend is
newer than what the backend declares in `required_frontend_version`. The
usual trigger is launching with `--front-end-version
Comfy-Org/ComfyUI_frontend@latest`, which re-downloads the newest published
frontend on every launch: it works until the newest frontend is newer than the
version the backend declares, then the canvas goes blank with no change on
your side.

**Fix:** run `dgxm doctor` with the driver up; the `frontend/backend skew`
row names both versions and the fix: pin the launcher flag to the version
the backend requires (`--front-end-version Comfy-Org/ComfyUI_frontend@X.Y.Z`)
or update the ComfyUI checkout so the backend targets the newer frontend.
Pin the frontend version in persistent launchers; doctor warns on `@latest`
even while the versions match. The row reads `unobserved` (a WARN) when a
ComfyUI it found, named by pid and port, did not answer `/system_stats` within
2 s, or answered with a reply it could not read: the served frontend is then
unknown, so run doctor again once ComfyUI answers. For a process
that gives no reading, only one that runs from a ComfyUI checkout (`comfy/` and
`nodes.py` beside its `main.py`) counts as found; another program started as
`python main.py --port N` stays out of the row. A reply that carries ComfyUI's
`system` field is always read, wherever the process runs from. Since 1.5.0 the
row reads the launch flags as ComfyUI does: `--front-end-version X` and
`--front-end-version=X`, a shortened name such as `--front-end-v`, the last one
given, and `--front-end-root`, which serves a folder whatever the version flag
says. A folder names no version, and neither does `@prerelease`, so the row
then warns that it could not determine the served one; compare that build with
`required_frontend_version` yourself. Before, the spelling with `=`, the
shortened name and the folder were read as the installed package, and the row
could say that the versions match. A ComfyUI of this account that runs while
its port is not open reads `unobserved` too, with its pid and port: it is still
starting, or it is in a container that publishes another port. Wait until it
serves, then run doctor again.

## 20. "value... is not available" on a DGX Monarch node after an update

**Symptom:** a workflow saved before an update fails to queue with errors
like `The value "first_use" for DGX Monarch Init's slab_weights is not
available`, with values that belong to a different widget on the same node.

**Cause:** ComfyUI stores a node's widget values by position, and a node
update inserted a widget mid-list, shifting every saved value after the
insertion point. Combo widgets reject the shifted value with an error;
numeric and boolean widgets accept it silently, so the whole node can be
misconfigured, not just the flagged rows.

**Fix:** update dgx-monarch and reload the workflow. Every DGX Monarch node
also saves a name-keyed value map, and on load the map wins, so a later
reorder cannot shift those saves. For an Init node saved before the map
existed, the frontend extension realigns the values from the Init widget-order
history; a toast reports the migration, and re-saving the workflow keeps it.
If a workflow still trips it (another node, or a layout that history does not
list), recreate the node: add a fresh one and rewire it, set your values, and
re-save. A right-click `Fix node (recreate)` item does the same and keeps the
links, but an optional extension adds it; ComfyUI's own frontend package has
none.

<a id="21-sequence-length-needs-divisibility-padding--ulysses-only-on-ringhybrid"></a>

## 21. "sequence length needs divisibility padding... ulysses-only" on ring/hybrid

A render's token count is not a multiple of the sequence-parallel degree, so
`shard_seq` must pad, and the exact pad exclusion exists only on pure-ulysses
topologies. Ring attention would attend the synthetic pad rows (measured
left-edge corruption), so the render refuses instead. The count is the joint
image and text count for Krea2 or Lens, the packed audio, video and text total
for MiniMax H3 (see [#49](#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)), and either of the two streams for LTX. Since
1.5.0 every family that pads names its pad rows on every topology and refuses
here, Qwen-Image, Hunyuan, Boogu, Ernie-Image, Ideogram4, CogVideoX, the Wan
family, Anima and Kandinsky5 included; before, the first five attended the pad
on ring without a word ([ADAPTERS.md](ADAPTERS.md)). A Wan, SCAIL, SCAIL-2 or
WanDancer video refuses before its block loop, and all but WanDancer, whose
audio fixes its length, name the nearest frame
counts whose patched count is a multiple of the ranks (Wan at 81 frames and 624 square
pads; 77 or 85 frames do not).
The text side counts too: the Krea2 TE strips its chat template, and Lens's
GPT-OSS TE also produces small, prompt-dependent context lengths, so either
family's text stream can need padding on its own; cfg_pp samplers evaluate the
negative prompt even at cfg 1.0 (an empty negative is 5 tokens).
`auto` picks from the rule table, whose rows carry different evidence
levels; [MODELS.md](MODELS.md) states which are hardware-tested.
At world 4 with an odd batch, `auto` folds a uly2 row's spare ranks into uly4 where
it can count the streams from the sampler's prompts, on the families whose
heads split four ways, for a render of one model, and into ring (uly2+ring2)
otherwise (proved on CPU, and reported on four Sparks for Krea2;
[MODELS.md](MODELS.md#checking-the-four-spark-uly4-fold)). So from that fold
this refusal comes only on a render the driver could not count, whose heads do
not split four ways, or that uses a dual-model guider. Dual requests
keep uly2+ring2 even when CFG at 1 skips the negative. The driver does not
read the second file's heads and the proof covers one model's forward.
The Identity Gate reads a verdict only in the
context it was proved in, and that context holds the resolved topology, so a
PASS a model earned on uly2+ring2 does not cover a render `auto` now folds
into uly4: the first such render runs the first-use check once, as in any new
context. The refusal still comes on any padded render on an
explicit `ring2` or `ring4`, and on `auto`'s `ring3` at world 3. MiniMax H3
takes uly4 at world 4 whatever its length, on community runs this project has
not reproduced
([#49](#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)).
Where the model's heads do not split the ring's world, or no preset runs that
many ranks on pure Ulysses (worlds 3, 5 and 6), the refusal says no
pure-Ulysses route runs there and names the smaller Ulysses presets whose
degree the heads split, and one GPU. Every family's refusal does so where it
can read its heads; MiniMax H3's and MiniMax-H3-Image's name their one-GPU
reference (mode=local, gpus_per_host=1) in place of `single`.
Fixes, any one of: use a `uly*` or `single` topology at this resolution; pick
a resolution whose token count is a multiple of the SP degree; adjust prompt/negative
lengths to divisible counts. On MiniMax H3 the `single` preset is not one of
the fixes: above world 1 it derives dp, and H3's packed latent refuses dp
([#48](#48-minimax-h3-refuses-cfg2-dp2-and-single-at-world-2)). Use `uly2` there, or `mode=local` with `gpus_per_host=1` for a true
single-GPU reference. H3 says so in its own wording, because the adapter reads
the ring degree itself before the first block runs. LTX reads it the same way,
and either of its streams can trip this alone: video rows go odd when the
latent frame count and both latent canvas edges are odd, and audio rows are
odd for about half of all clip length and frame rate pairs, so the fix there is
usually a frame count or a rate rather than a canvas.

**Only class K accepts an expert waiver.** MiniMax H3, including p-h3-image,
allows one outside the proof. MiniMax-H3-Image refuses ring padding under
class P with no waiver. The synthetic pad row produced left-edge artifacts on Krea2,
and the same mechanism reaches every family that hits this guard. If you
intentionally need that math (a comparison leg, a bug repro, an image you
accept), the DGX Monarch panel raises a card in the accuracy style whose one
button reads "Render under waiver (output stamped)"; headless, set
`DGXM_WAIVE_KNOWN_WRONG=ring_pad` on the driver process. The card states the
measured error before you authorize the bypass. An ordinary render that
uses the waiver stamps the returned latent and writes a permanent WAIVER record
to the gate ledger, and no accuracy waiver is ever granted automatically. Full
flow, stamp and revoke in
[#55](#55-rendering-under-an-accuracy-waiver-and-what-the-stamp-means).

## 22. "a previous model load could not be cleaned up" / model reuse is blocked

**Symptom:** after any model load fails, every later load or reuse on that worker
refuses with `a previous model load could not be cleaned up`, or an explicit
unload reports `failed-load cleanup remains blocked`. Worker status shows
`failed_load_cleanup_pending: true`. `retained_failed_load_slabs` is nonzero
only when the failed load owns a slab. `retained_failed_load_resources`
separately counts pins and other non-slab owners; both counts can remain zero
when cleanup is poisoned without a concrete retained resource.

**Cause:** global model unload, cache cleanup, collection, or closing an owned
load resource was interrupted or failed. A slab-backed load can leave tensors
whose Parameters point directly into its mapping; a stock/FSDP load can leave
uncertain Comfy model state or a checkpoint pin that Comfy may still use. The
worker retains any concrete resource and latches cleanup poison even when no
resource exists, then refuses all further model work. This prevents a use after
close, or reuse of process state whose cleanup was never confirmed. The original
load error remains primary; the driver log records the cleanup failure
separately.

The ownership boundary begins before acquisition, not only after a load throws.
One process-rooted fresh-load transaction owns each pin or slab through the
interruptible Comfy load and records the exact model-store slot candidate before
publication. It releases those children only after that exact object is
confirmed in that exact slot, so recovery cannot close a resource under an
already-published resident. A slab load also prepublishes restoration of both
temporary process-global Comfy hooks. If either hook cannot be restored to its
exact original object, the hook guard and slab remain rooted and arena close is
blocked until a later cleanup confirms both restorations.

A LoRA change on a loaded model is one form of the same ownership problem. A
bake in place rewrites the weights key by key, with `lora_low_rss` on or off,
so anything that stops it partway leaves a resident only partly changed. The
worker drops that slot first. A cancel, a refusal, the error `model/LoRA
identity changed`, a native panic or another non-`Exception` interruption is
then raised, as is any error in a dual-model render with `lora_low_rss` off or
after FSDP ranks agreed on the swap, and the next request does a canonical
load. Any other error is not raised: the same request does the canonical load.
A cancel or a refusal that comes before the bake begins does not drop the
model, except the refusal `stock model load no longer matches the checked
pair`.

A model that was loaded through the checked file reader, which the worker uses
only with `slab_weights` and `lora_low_rss` both off, loses its slot in two
more cases: when anything stops a hot swap that has begun to change the
resident, and when anything stops its load in the checks that follow the
model's arrival in the slot. The cancel or error is raised, and the next
request does a canonical load.

If the drop also fails, the slot reports `a previous unload failed` and remains
blocked; old request metadata never makes that resident reusable. A cancel that
leaves a slot blocked, or a failed load's cleanup pending, is not answered as a
clean cancel, so the driver recycles the fleet before the next render.

There are two retry classes. Failure during process-wide unload/cache cleanup,
FSDP alias unlink, or `mmap.close()` with a live exported view occurs before
numeric descriptor release; the worker still owns the original FD or mapping,
so a later explicit global unload may retry it. Once an arena, checkpoint pin,
or temporary slab checkpoint-source owner enters `close(2)`, any exception is
ambiguous: the kernel may already have released and reused that numeric FD. The
worker marks the owner uncertain before the syscall, never retries that number,
and keeps cleanup poisoned. A slab attempts both its primary and optional annex
arenas, but either arena becoming uncertain makes the slab unusable and
retained.

**Fix:** if the worker log already says a checkpoint, slab-source, or slab-arena
descriptor close outcome is uncertain, skip in-process cleanup retries and use
**Reset attached mesh** at once. Otherwise, first run an explicit all-model
unload with a DGX Monarch ClearVRAM node at level `hard`. A successful
process-wide unload/cache/collection retry closes retry-safe retained resources
and clears the poison. If it still reports
`failed-load cleanup remains blocked`, use the sidebar **Reset attached mesh**
button: it stops the mesh-owned actor processes without unloading their models
first, because process exit frees them, and the next render attaches fresh
actors. Do not keep retrying renders against the blocked actor: only an
actor-process reset can safely discard an uncertain descriptor table. If the
reset itself reports incomplete, leave the mesh blocked and inspect the driver
and Worker service logs before using `dgxm restart` as the deployment-level
recovery, once every other render on these Workers is finished or stopped.

Where the message says that the system refused the shared memory file of a
slab, as a sandbox that forbids `memfd_create` does, a reset alone brings the
same error back at the next load. Set `slab_weights` to off on the Init node
first, which loads the model without a slab and takes more memory, and then
reset the mesh.

## 23. Status or dashboard polling seemed to destabilize Worker services

**Symptom:** after running an older `dgxm status`, `dgxm doctor`, auto-heal, or
`dgxm top`, a later attach times out even though the worker port still appears
to listen.

**Cause:** older builds used protocol-blind TCP connect/disconnect readiness
probes against Monarch worker endpoints. Monarch owns connection lifecycle, so
a bare TCP handshake is not a valid health request. The failure is
state/order-dependent rather than a guaranteed result of every connection.

**Fix:** update dgx-monarch. If the old probe already left a Worker service
unusable, finish or stop every other render on these Workers, then run
`dgxm restart` once. Lifecycle checks verify the exact
process and read the host's passive LISTEN table through the local/SSH runner.
`dgxm top` uses driver telemetry and shows `?` when Worker service state is
unavailable; it never connects to worker ports or SSHes to every host on its
polling interval.

## 24. An older worker log contains inherited environment values

**Symptom:** a Monarch launch diagnostic in `worker-loop.log` or its runtime
scratch log includes values inherited from the shell or service that started
the loop.

**Cause:** older dgx-monarch launches passed the worker loop's ambient
environment into the pinned runtime, whose native process-launch diagnostic
can render child launch options. Older nohup logs also followed the caller's
umask.

**Fix:** treat any credential present in an old log as exposed and rotate it;
permissions or deletion do not revoke it. Update dgx-monarch, finish or stop
every other render on these Workers, then run `dgxm restart`. Worker services
replace ambient inheritance with a small exact
allowlist before Monarch imports, take fabric settings only from validated
`cluster.toml`, route runtime scratch into an owned `0700` directory, and open
nohup/systemd logs under `0077`. Do not add broad `PassEnvironment=` entries to
the generated service.

## 25. CI reports `leak-check[...]` for a tracked file

**Symptom:** the leak-assertion CI step fails with a repository-relative
file, line, column, and rule, but does not print the suspected value.

**Cause:** a Git-tracked working-tree file or filename matches a private
identifier rule (such as a home path, a rig-style hostname or a private network
address) or a credential-shaped value. The diagnostic omits the value so CI
logs do not turn a local mistake into a second disclosure.

**Fix:** run `python tools/leak_check.py` locally and inspect the named location.
Remove or replace the private value; rotate it if it was a real credential.
Do not add a credential or rig identifier to the allowlist: the code accepts
allowances only for the fictional `GPU-deadbeef` / `examplebox-*` fixture
namespaces and the author's address in the clsx copyright line of
`THIRD-PARTY-NOTICES.txt`, each pinned to an exact file and match count. The address rule
reports a private, link-local or carrier-grade NAT address, IPv4 or IPv6. Write
example addresses from `192.0.2.0/24`, `198.51.100.0/24`, `203.0.113.0/24` or
`2001:db8::/32`, which it does not match. A test that needs a private address
builds it at run time.

A location marked `(uncompressed)` counts its line and column in the text
inside a gzip file, which the check reads as well as the bytes on disk. A gzip
file it cannot read whole stops the check with exit code 2: repair or remove
the file.

## 26. Comfy canary reports `Comfy touchpoint missing` or `incompatible`

**Symptom:** the scheduled/PR comfy-canary job, or a local run of
`tests/canary/comfy_entrypoint_canary.py`, exits with a dotted Comfy path and
possibly a missing signature parameter.

**Cause:** the Comfy checkout no longer exposes an internal API that
dgx-monarch imports, patches, or calls. The manifest checks these before a
model load, so upstream drift fails at the named contract instead of later as
a worker crash or a silent sampler substitution.
For rebound forwards, the surface assertion imports every declared target and
compares its exact parameter names, kinds, required/optional status, and
variadics; drift is incompatible even if the replacement has `**kwargs` and
Python would accept it silently.

**Fix:** compare the job's two entries. The release entry tests the newest
ComfyUI release tag and changes only when ComfyUI tags a release. A red master
entry beside a green release entry indicates a change on ComfyUI master. A red
release entry on the tag of its last green run indicates this repository, or a
dependency that each run installs at its newest allowed version, such as the
CPU torch wheel. Then reproduce against the same Comfy commit with
`COMFYUI_DIR=/path/to/ComfyUI python tests/canary/comfy_entrypoint_canary.py`.
If the two hosts run different Comfy revisions, align them and retry. If master
changed, update the affected dgx-monarch call site and its
`src/dgx_monarch/comfy_surface.py` or rebound-contract declaration together,
run the full CPU and Comfy canary battery, then leave hardware render/identity
validation to the rig owner. Do not delete or relax the assertion without
removing the corresponding production dependency; the repository AST inventory
test also refuses an undeclared `Adapter.bind`/`self.bind` site or a declaration
with no matching bind.

## 27. torchmonarch canary reports compatibility or semantic drift

**Symptom:** the weekly/manual `torchmonarch-canary` workflow fails its final
gate. Its `torchmonarch-surface-*` artifact contains exact-pin and latest-stable
JSON snapshots, install logs, comparison JSON, and Markdown reports. A failure
names a missing/incompatible dotted Monarch surface, an event-loop semantic
change, or `semantic probe mesh_factory_private_ownership`.

**Cause:** either the installed exact pin no longer matches the checked pin
snapshot, latest stable changed a production call shape, or raw `Handle` /
public `Future.get()` active-asyncio behavior changed. The workflow treats
semantic drift as review-required even when it might be an improvement,
because dgx-monarch's off-loop and bounded-wait paths are built on the old
behavior. The ownership probe blocks a snapshot on its own: unless it observes
the private HostMesh and ProcMesh identity fields that `mesh_factory` reads to
find the ProcMesh it spawned, that snapshot fails, even when the pin and
latest stable fail it the same way and so show no drift.

**Fix:** inspect `checked-pin-report.md` first. If it fails, reproduce the exact
pin before trusting the latest comparison. Then inspect
`latest-vs-pin-report.md` and the two snapshots; annotation-only signature
changes are informational, while missing call shapes and semantic changes are
blockers. Adapt the production caller and manifest together, run the full CPU
suite plus real Monarch/hardware gates appropriate to the affected surface,
and only then bump every exact-pin mirror by hand, with a changelog entry.
The canary never auto-bumps or writes to the repository.

## 28. Operator-armed setup-kill handoff does not reach PASS

Setup-failure tests use reviewed private scripts under the manual validation
contract in [THREAT_MODEL.md](THREAT_MODEL.md). CI never runs them.

**Symptom:** an authorized setup-failure test does not complete. It may report an unwitnessed TCPStore
listener, an untyped worker death, an exceeded shared bound,
`replacement_blocked`, a reused PID, failed world-1 setup, or an unconfirmed
stop of the recovered ProcMesh.

**Cause:** the probe kills its one client-owned worker during a real
incomplete NCCL setup. Every later assertion is a separate part of the
lifecycle contract; a healthy respawn does not excuse unconfirmed ownership or
cleanup, and a generic timeout is not typed supervision evidence.

**Fix:** establish the outcome of the previous run and confirm cleanup of its
owned processes before starting another test. Verify the exact reviewed source
on every host and obtain authorization for the destructive test. Match the failing
phase to its action: verify the test environment's Comfy/CUDA/xFuser install for a
missing setup witness, inspect production supervision and teardown for
typed-failure/retirement failures, and restart the driver only after process
ownership is known when `replacement_blocked` appears. Never
relax the PID ownership, typed exception, fresh-PID, timeout, or recovered-stop
assertions. A passing result requires every phase and confirmed cleanup of the
test's recovered ProcMesh. It does not authorize stopping a persistent Worker
service or qualify model fidelity.

## 29. Large RDMA latent return fails after workers finish rendering

**Symptom:** a large-latent prompt fails on the driver after workers have
finished and may already report matching latent signatures. The driver log
mentions a Monarch PythonTask or `Future.get()` being used while an asyncio
event loop is active; an attempted RDMA registration release may report the
same refusal. Small latents can appear unaffected because they stay below the
RDMA threshold and return through actor messaging.

**Cause:** older driver-side materialization called a blocking Monarch read (and
then blocking release cleanup) from ComfyUI's active event loop. Current
dgx-monarch runs the complete local read/drop and descriptor ACK transaction in
one bounded scratch job. Its join envelope contains a 120 s native-read budget,
a 15 s margin on the future get, one 120 s drop budget per descriptor part, up
to 2 ACK broadcast attempts with a 120 s budget per attempt, and a final 30 s
outer join margin. The generation lease is published before the thread handoff,
so a delayed target or caller timeout cannot authorize recycle over work that
may still start.

On the worker, each production descriptor and its CPU backing are owned under
the exact setup generation and a random 128-bit token. The registry is capped at
pipeline depth; saturation uses actor messaging and never evicts an unACKed
entry. A successful driver read does not by itself free that backing. After a
completed read, or an off-loop scratch proof that the native operation never
started, the driver must confirm every local native drop and read-authority exit
before broadcasting an ACK. The response set must contain exactly the configured
worker count, exactly one
`released`/`already_released` owner, and `unknown` everywhere else; rank numbers
are not used as ownership identity. Only that validated ACK retires worker
registry ownership in-process.

**Fix:** update dgx-monarch consistently, restart the ComfyUI driver so it
imports the updated source, and verify the configured hosts with `dgxm doctor`
before retrying. If an update cannot be deployed immediately, set
`rdma_latent_return = false` in the cluster configuration and restart the
driver to use the slower actor-message return path; on a managed installation
that edit reads `POLICY_STALE` until `dgxm update --verify --target HEAD`
re-renders the Worker units (#113). Do not infer a model or
distributed-math failure from this transport error; verify the per-rank latent
signatures separately.

**A failed native read also switches native return off.** Any native read that
fails on the driver latches native return off for that ComfyUI process: later
renders return their latents by actor messaging, and only a ComfyUI restart
turns native return back on
([#115](#115-a-render-fails-with-nativereturnlatchederror-and-later-renders-return-by-messaging)).

**If a started native read is incomplete.** dgx-monarch performs zero native
drops and sends zero ACK; it retains the destination and every part because the
operation may still be live. If a read completed, or an off-loop contender
proved that it never started, but a failed or ambiguous drop occurs, that handle
is not retried and the driver again sends zero ACK. `RDMA registration ownership
POISONED` identifies this local process-lifetime ownership. Constructor
ambiguity on the worker is stricter: production RDMA is refused with
`RDMA registration ownership is ambiguous; Attached mesh reset required` rather
than treating the generation as reusable; the operator action is
**Reset attached mesh**.

**If both scratch threads fail to start.** When both prebuilt scratch threads
fail to start before either claims the job while ComfyUI's event loop is
active, dgx-monarch performs zero native reads, drops, or ACKs on that caller
thread. The bounded `PENDING` job, generation lease token, descriptor parts,
and worker backing remain rooted; lifecycle and recycle refuse the handle. In
that state, restart the ComfyUI driver process. A ProcMesh recycle is not
enough, because the driver-local scratch-job authority is what could not be
transferred.

**If an ACK response is lost.** An ACK response can be lost after the worker
applied it, so retries repeat only the idempotent generation/token ACK. A
partial or malformed response set, zero or multiple visible owners, or two
unconfirmed ACK attempts fails collection and abandons/blocks the generation;
do not infer whether remote backing survived an ambiguous response. Multi-DP
collection still drains every unique leader token before it raises the
strongest failure. Operational cancellation outranks ordinary errors; within
the same class, the first error remains primary and later failures are
diagnostic notes.

Preserve that selected registration/read/ACK error as the diagnosis and leave
`rdma_latent_return = false` while recovering. The next render resets the
attached mesh by itself, once, where the abandoned lease is all that stands in
its way, with no active sample and no pending read
([#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)).
In every other case, after pending work is retired, explicitly recycle the
client-owned ProcMesh with the DGX Monarch panel's **Reset attached mesh**
action or the authenticated `/dgxm/recycle` endpoint. Restart the driver only
for driver-local process poison or when the
process-stop outcome cannot be confirmed. Do not force-clear a retained owner
or retry a numeric native handle in place.

## 30. Sampler Custom fails before model loading with `ModuleNotFoundError`

**Symptom:** a Worker cannot import `comfy_extras/nodes_custom_sampler`
for stock noise or `comfy_extras/nodes_advanced_samplers` for alternative
Euler when it receives a Sampler Custom request. This can happen before
the sample loads a checkpoint. With an explicit topology the loader node
may have loaded it already.

**Cause:** current ComfyUI loads built-in extra-node files with a source-path
module identity. Cloudpickle can serialize an object while that path key is
present in the driver, but a separate worker cannot import the path as a Python
module.

**Fix:** update dgx-monarch on every host, finish or stop every other render on
these Workers, then restart the driver and the Workers. Stock
RandomNoise/DisableNoise objects are then rebuilt under Comfy's canonical
importable module before the existing by-reference transport. Stock
alternative Euler also uses its importable module. Other samplers and
third-party NOISE objects keep their prior behavior. Use [#11](#11-custom-sampler-renders-as-euler--sampler--is-not-registered-on-this-worker) when a custom pack
itself fails to deserialize on workers.

## 31. Kandinsky5 output does not match the official workflow

**Symptom:** a Kandinsky5 render completes, but its denoising trajectory or
output differs from the official Image/Video workflow even though the seed,
steps, scheduler, conditioning, and checkpoint match. Video is the common case:
ComfyUI's class for the video model sets SD3 sampling shift 10 while the official
workflow patches it to shift 5.

**Cause:** the SD3 sampling shift is render-time model math, not a checkpoint
loader option. A plain DGX Monarch model handle therefore keeps ComfyUI's
default for the model unless the graph applies the sampling node. The shift does
not belong in loader options, where it would change model residency, and
patching the shared resident in place could leak it into later warm renders.

**Fix:** place `DGXMonarchModelSamplingSD3` after the DGX Monarch model/LoRA
chain and before the sampler. [MODELS.md](MODELS.md) carries the per-variant
shift values and what the patch does and does not touch. The Kandinsky5
validation runs checked the shift lifecycle on a reused resident model,
certified Ulysses/ring/cfg2/FSDP raw-latent fidelity, and ran the full official
Image/Lite/Pro settings. If a render still differs, first verify that the
sampling node is present and connected after every model/LoRA branch.

## 32. Hunyuan Image 2.1 refiner is auto-detected as LongCat

**Symptom:** Init with topology `auto` selects a LongCat policy row for a
Hunyuan Image 2.1 refiner checkpoint, even though the matching base checkpoint
selects Hunyuan.

**Cause:** the public refiner export wraps tensor names in `model.model.` and
identifies the variant with TokenRefiner plus `time_r_in` keys. Older
dgx-monarch releases lacked the exact nested-wrapper normalization and knew
only the Hunyuan Image base and Video 1.5 markers. Without the refiner marker,
the shared Flux-style block names fell through to the broader LongCat
signature.

**Fix:** update dgx-monarch on every host, finish or stop every other render on
these Workers, then restart the driver and the Workers. Auto
then normalizes the exact nested ComfyUI wrapper and recognizes the refiner
signature before Flux/LongCat. Until the update is deployed, choose an
explicit supported topology such as `uly2` for this refiner instead of
`auto`; this workaround does not certify hardware fidelity by itself.

## 33. A live topology or residency-policy change times out while retiring a large resident

**Symptom:** a warm render completes, then changing distributed topology or
switching the same topology to a different residency policy eventually raises
`TopologyTransitionError`. A topology replacement logs `topology change:
tearing down old NCCL groups on live actors`; a policy-only change retires the
resident without rebuilding groups. The error reports the setup generation and
a cleanup outcome such as `timeout_unknown`; later renders or setup attempts on
that fleet are refused until it is recycled.

**Cause:** injected models and attention dispatchers belong to one process-group
generation, so a topology change must unload them before destroying and
rebuilding the groups. A change of the Init node's attention kernel or of its
`sync_ulysses` input is such a change too, on the same topology: both are
part of the setup's identity. So is a move between two graphs that differ in
either, and every model in both slots on every rank loads from disk again
after it. A policy-only change must also unload models built under
the prior residency knobs. Older releases put either retirement behind an
opaque 120-second wait. Large residents could take longer to unload than that timeout. The driver
could time out before group destruction began while the worker operation
continued in the background. The old explicit teardown path also kept
its local setup key published until every destructive stage succeeded.

**Fix:** update dgx-monarch on every host. Current releases consume the next
setup generation and retire setup identity before cleanup, allow a bounded 600
seconds for resident retirement on both policy-only and topology-replacement
paths, and require every rank to acknowledge an `UNSETUP` state before
replacement setup starts. Outstanding sample results also keep their
generation through raw-latent materialization, every local RDMA drop, and the
descriptor-owner ACK ([#29](#29-large-rdma-latent-return-fails-after-workers-finish-rendering)); an incomplete read, ambiguous drop, or unresolved
ACK abandons and blocks that generation until a ProcMesh recycle: the one the
next render runs by itself
([#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)),
or yours.
dgx-monarch treats a collection timeout as terminal: it requests cancellation
and abandons the unread result, so it cannot be collected later. A raw read
already running keeps the active lease until its scratch thread exits, and
that abandoned work needs a recycle before a topology change.
If a typed DIRTY result still occurs, recycle the client-owned mesh with the
DGX Monarch panel's **Reset attached mesh** action or the authenticated
`/dgxm/recycle` endpoint and confirm cleanup. A confirmed recycle permits a
retry in the same driver. Use a fresh driver process only when transport is
poisoned ([#2](#2-every-attach-times-out-after-one-failed-attach)) or the refusal of an unconfirmed stop asks for it.
A stop that timed out with no worker death also clears with ComfyUI left up:
finish or stop every other render on these Workers, run `dgxm restart`, then
queue or Reset again ([#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)).
Do not queue more renders on the DIRTY handle before that, and never restart one
host's Worker service alone under an attached ComfyUI.

## 34. A render is refused because another render session owns the mesh

**Symptom:** a direct render, Pipeline, Fleet, Identity Gate, loader, scheduler,
or ClearVRAM operation raises `ConcurrentRenderSessionError` saying another
render session did not drain within the bounded timeout. If an earlier
residency RPC timed out or its dispatch result was lost, the refusal may instead
be a `TopologyTransitionError` reporting a DIRTY `... RPC completion` phase.

**Cause:** one mesh has one setup and model-residency state, and each live
sample owns setup-generation, descriptor-read, and ACK authority. Independent
logical sessions cannot safely change topology or worker policy, or unload
backing while another result/RDMA transaction or Identity Gate check is still
live. `DGXM_RENDER_SESSION_TIMEOUT` (seconds, 10 by default; a value that is
not a number reads as 10 with one warning, and `inf` waits as long as the
platform allows) bounds both handle-lock acquisition and
owner draining; increasing it only changes how long a contender waits. A
timed-out or return-lost mutating RPC has unknown remote completion, so the
handle latches DIRTY rather than let a new session overlap it.

**Fix:** let the current queue, Gate, Fleet wave, or PendingRender finish; do not
bypass the owner or run two independent queues against the same mesh. If the
error identifies a DIRTY RPC-completion phase, use the authenticated DGX
Monarch **Reset attached mesh** action and confirm the actor processes stopped
before retrying.
Only classified supervision reconciliation can bypass session ownership; the
public lifecycle API cannot force it. A confirmed recycle permits a fresh setup
in the same driver, while an unconfirmed process-stop outcome still requires
operator verification as described in [#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn).

The panel's **Reset attached mesh** action and its internal `/dgxm/recycle`
route preserve that rule: a reset requested while a session or sample lease is
active stops nothing and returns a retryable busy result, so wait for the owner
to drain, then retry. See [#78](#78-the-dashboard-records-unknown-or-mesh-reset-says-busy-or-outcome-unknown) for a reset that reports busy or an unknown
outcome, and [#69](#69-worker-bring-up-is-interrupted-during-spawn-rollback-or-client-lease-startup) for when a failed stop allows another and why a timed-out one
never does.

## 35. Identity Gate reports `ERROR`/`INCONCLUSIVE` after a prior PASS

**Symptom:** an ordinary combination that previously passed is forced to stock
residency, an FSDP request raises a typed clean-reload refusal, or the ledger
contains a `RETESTING` row and no newer final verdict. Logs may also say that
the Gate ledger is unreadable, damaged, or not writable. Each process logs a
damaged line once, with its number. The line stays in the file and still
counts. Or a log line says `waiting up to 30 s for the lock on` a file and names a
`fuser` command.

**Cause:** positive Gate authority fails closed. Before a retest starts, the
Gate writes one durable `RETESTING` transaction, a revocation that survives a
crash. An ordinary residency check revokes its normal, Fleet, and eligible
explicit-slab contexts; a no-LoRA FSDP check revokes only its separately
scoped normal-render context. A killed check or failed final append leaves
that denial in force. A check that a fault of the Worker fleet stopped before
any comparison counted against the model (a lost or restarted Worker, an
undeliverable call) withdraws its `RETESTING` row with a `WITHDRAWN` row, so the
earlier PASS reads as before; after two such faults in a row the automatic
check of that combination rests for the session and its renders run on stock
residency until the Identity Gate node passes it. Likewise, an invalid-schema or unreadable row newer than
an older PASS may have been a revocation, so the older PASS is not resurrected.
A valid exact row written after earlier damage heals only that context;
parseable FAIL quarantine remains an availability block until a complete
explicit retest from the current source records a newer `PASS` in that same
exact tested configuration. A PASS in another context cannot clear it. A
later `INCONCLUSIVE` or `RETESTING` row does not supersede that compatible
FAIL, and a foreign-source terminal row cannot mask it. Without a governing
FAIL, either status still denies. Contextual `PASS`, `INCONCLUSIVE`, and
`RETESTING` rows, and the process, normal-render, and Fleet tokens, bind the
package-source manifest cached once in that process. A missing or
different source identity is stale and authorizes nothing; a sticky FAIL
quarantine does not depend on the source.

**A held lock.** A process that is stopped while it writes, by Ctrl-Z or a disk
that does not answer, keeps the lock of its file. Every writer waits a limited time
for it and names the file after 2 s: 30 s for a row of the Gate ledger and for a
consent, 5 s for the memo of model families. When the time is up, a first-use check
refuses before its first test render, a grant or consent is not saved, and a render
under a waiver goes on with a log line that its row is missing. A load goes on
without the family memo. The `fuser -v` command in the line shows which process
holds the file: let it go on (`fg` in its terminal) or end it, then try again.

**Fix:** correct output-directory ownership/storage errors first; do not delete
the ledger to regain optimized residency. If this ComfyUI session logged
`auto-gate could not complete` and `disabled for that combination`, restart ComfyUI
first: until then the Identity Gate node tests that combination with both residency
settings off, and its PASS does not bring them back. Run the explicit Identity Gate again
for the exact model/LoRA/config/topology context and let it finish. A
current-source PASS clears the older FAIL boundary only for that exact context.
If the checkpoint or LoRA bytes, ComfyUI commit, package version or source
manifest, protocol, setup, or physical configuration changed, a fresh proof is
required. Restart every process from the same source before re-gating. Ordinary
failures remain stock; FSDP failures must complete all-rank unload (or recycle
a DIRTY/defunct handle) before another FSDP attempt.

## 36. Packed audio/video sampling fails after denoising

**Symptom:** an LTX audio/video workflow finishes denoising and then raises on
`.detach()`, `.cpu()`, `torch.equal`, `.abs()`, or latent-shape access. A
custom sampler may instead return a flat or missing second output. Older Gate
builds can appear to inspect the video-shaped first modality without proving
the audio modality.

**Not this fault:** `'NestedTensor' object has no attribute 'contiguous'` at
ComfyUI's own Save Latent node. That node cannot store a latent of picture and sound
together, in a graph of ComfyUI's own nodes too, and an update of dgx-monarch does not
change that. Put ComfyUI's Separate AV Latent node before it and store the two latents
it gives with a Save Latent node each. This way out is read from the code of ComfyUI
0.50.0 and was not run. It does not work after Set Latent Noise Mask on the joint
latent, where Separate AV Latent [itself stops](#minimax-h3-latent-noise-masks).

**Cause:** ComfyUI represents packed audio/video samples as `NestedTensor`.
Its public shape describes the first modality, while Tensor-only operations do
not validate the complete wrapper. The custom sampler's second output is
rebuilt from the callback x0, which arrives either as one flat pack or as the
nested view of it, and either way must come back as the original ordered
modality shapes.

**Fix:** update dgx-monarch on every host, finish or stop every other render on
these Workers, restart the driver and Worker services from the same source, and
rerun the exact check. The Gate compares
every finite modality in both proof legs and includes every modality in the
immutable transaction snapshot. Sampler leaders preserve a detached, contiguous
CPU wrapper; packed returns use actor messaging, never RDMA. SamplerCustom
takes either x0 shape and returns a distinct denoised wrapper with the rows and
the dtype of the samples and its own size; a flat x0 must carry the exact packed
width. An output in another dtype,
as a node pack's sampler that ends in float64 gives, is cast to the dtype of the
samples. A sampler that never reports a prediction gets a copy of the first output as
its second, as in ComfyUI. Pipeline and Fleet
aggregate modalities independently. Mixed, malformed, non-finite, aliased, or
structurally drifting outputs fail closed. Packed DP is a typed refusal, so
choose a topology whose model-parallel degree consumes the full world. Every
contextual PASS row from an older protocol is stale and re-proves once under
the current one.

## 37. Strict provenance refuses setup or an operation snapshot

**Symptom:** a sealed validation run fails before rendering with
`strict provenance requires custom nodes disabled at bootstrap`, reports that
the custom-node bootstrap policy changed, lacks its READY setup snapshot, or
rejects a Git query, source, or loaded-module origin as dirty, inexact, or
outside the attested tree.

**Cause:** strict evidence is bound to one worker process lifetime and one
source-only bootstrap policy. Changing `disable_custom_nodes` after ComfyUI was
imported, relying on the legacy `DGXM_NO_CUSTOM_NODES` preload switch, running
different or dirty source on either host, retaining stale managed-source
siblings/bytecode, or loading an owned module from another path invalidates the
claim. These refusals guard evidence; they are not render fallbacks. Only the
top-level ComfyUI `custom_nodes` directory is exempt from Git status,
hidden-index-flag, and source-inventory checks, and only when the fixed
`custom_nodes_disabled` bootstrap policy kept it from loading. The source
inventory also leaves out ComfyUI's root `input`, `models`, `output`, `temp` and
`user` folders and every folder named `.venv` or `venv`, at any depth; packages
that a Worker loads from its own running environment there need no attested
source. Every other
checkout path stays strict, as do hidden index flags on included paths, tracked
sources, and loaded origins.

**Fix:** stop the live driver and recycle its owned mesh before touching Worker
services. For a sealed campaign, set `[worker_args] disable_custom_nodes = true`,
restore clean exact dgx-monarch and ComfyUI checkouts, finish or stop every
other render on these Workers, then run `dgxm restart` so managed source is
exact-synced and both worker processes start under the
source-only bytecode policy. Confirm `dgxm doctor` and source parity before
retrying from a fresh driver. Do not substitute `DGXM_NO_CUSTOM_NODES`.
Interactive workflows that need third-party nodes leave the strict policy false
and cannot claim strict campaign provenance. Git installed under a prefix works:
the worker looks it up once on its bootstrap `PATH`, pins the resolved absolute
path, and runs it with a sanitized environment. Put it on that `PATH` before the
restart and do not replace it while the process lives; a changed executable
identity fails closed.

## 38. FSDP exact checkpoint pinning requires Linux procfs

**Symptom:** an FSDP load refuses before Comfy opens the checkpoint with
`FSDP exact checkpoint pinning requires Linux with procfs mounted at
/proc/self/fd`.

**Cause:** the exact-inode load contract uses Linux's `/proc/<pid>/fd/<fd>`
path to give Comfy a suffix-preserving alias for the already-proven open file.
Non-Linux workers do not provide that contract, and a Linux container can hide
or omit procfs. Continuing would reopen the user-visible path and bring back
the checkpoint-replacement race that the FSDP proof closes.

Teardown removes the alias before it closes the checkpoint descriptor. A failed
alias removal can be retried, because the worker still owns the descriptor.
Once the descriptor close begins, any reported error counts as an ambiguous
release that the worker never retries; use **Reset attached mesh** as [#22](#22-a-previous-model-load-could-not-be-cleaned-up--model-reuse-is-blocked)
describes.

**Fix:** run FSDP workers on Linux with procfs mounted so `/proc/self/fd`
exists, then retry from a fresh load; otherwise use a resident non-FSDP
topology. The refusal comes before the checkpoint descriptor or the temporary
alias directory exists.

## 39. Plain Wan Ring2 refuses the TORCH_FLASH q/k/v dtype

**Symptom:** a plain Wan `ring2` render raises
`Wan ring TORCH_FLASH is validated for matching FP16/BF16 q/k/v only` before
sampling enters ring communication.

**Cause:** the bounded pure-Ring2 path first proves that sequence-parallel rank
order matches the bound ring-group slots and their global-rank mapping. For
each local batch it then places both K/V shards directly into that verified
order and runs one native ATen Flash Attention call with local Q and
full-context K/V. It does not use yunchang's low-precision block outputs or
block-LSE merge. On the validated kernel contract, matching FP16 or BF16 q/k/v
preserve their input dtype; FP32 activations or mixed q/k/v dtypes are outside
that contract. The refusal comes before ring P2P; the path never casts
activations or picks an unverified fallback.

**Fix:** leave stock Comfy Wan inference dtype selection in place: default
quantized loads normally compute attention in FP16, while BF16 loads remain
supported. Remove any custom operation that forces FP32 or mixed attention
projections. A uniformly FP32 workflow must use `single` so stock Comfy can
select an FP32-capable attention backend; mixed projections must be corrected.
Do not cast FP32 to a lower dtype to get past this guard. Full-context K/V
uses more peak memory than the dependency's blockwise ring algorithm, but the
temporary allocation is bounded to one local batch. If that allocation does
not fit, use `uly2` or `single`; the pure-Ring2 path raises the failure and
never falls back to blockwise merging. This is the runtime contract, not a
hardware test result: rerun the sealed Ring2 matrix before promoting a
new build.

## 40. Cross-rank identity refuses malformed or topology-misgrouped evidence

**Symptom:** a distributed render raises `cross-rank latent identity FAILED`
and reports either malformed latent signatures or a global-rank/DP-rank
mismatch. No leader output is returned.

**Cause:** the driver validates each worker's complete canonical latent
signature before grouping or comparison, even when a DP group has only one
rank. It also derives the only valid DP coordinate from the global rank and the
pinned model-parallel width. Missing fields, inconsistent shape/count data,
non-finite statistics, malformed digests or projections, and balanced but
swapped DP groups are damaged evidence rather than a render result.

**Fix:** keep the exact same topology snapshot on the driver and every worker,
then recycle any worker that retained stale setup state and retry. If the
failure persists on a clean mesh, preserve the generic error and worker logs
for diagnosis; do not copy latent-signature payloads into reports or relax the
check. A custom worker or adapter must emit the canonical signature the stock
worker path produces, never partial evidence of its own.

## 41. LoRA reloads after `unbake capture skipped`

**Symptom:** `unbake capture skipped (reason)` appears during a quantized LoRA
load. Rendering may succeed, but subsequent LoRA changes reload the model;
status lacks `low_rss` and authoritative unbake keys.

**What to do:** update every host, finish or stop every other render on these
Workers, then restart the driver and the Workers from the same
source. Do not edit checkpoint markers or bypass the low-RSS status gate.
Unsupported markers or mismatched live conversion must fall back to reload.

Two valid formats were rejected by older builds:

* **Wan FP8-scaled:** a zero-length root `scaled_fp8` tensor. Current builds
  accept zero-, one-, or two-element legacy markers; only two enables
  `full_precision_matrix_mult`. Dtype, namespace, scales, live quantization
  state, and checkpoint bytes are still checked.
* **MiniMax H3 int8-convrot:** per-layer `<layer>.comfy_quant` markers rather
  than `_quantization_metadata`, with recipe
  `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`.
  Current builds accept the direct recipe flat or under `params`, retaining
  byte, live-contract, and owning-module checks. The defect was marker format,
  not pruning; embedded Krea2 metadata already worked.

An unsupported recipe key still forces reload and is named in the log, for
example `the marker names 'per_row', which the int8_tensorwise restore does
not replay`.

## 42. A resident-adoption proof render is refused

**Symptom:** an explicitly instrumented proof render fails with a
`resident-adoption` context, artifact, setup, request, rank, or cross-rank
evidence error. A second render in the same context is refused even when the
first attempt failed. Pipeline samplers reject the context before submission.
Ordinary renders that do not opt into this private proof scope are unaffected.

**Cause:** the proof contract authorizes exactly one render submission and
requires every rank to report the same request-bound resident model and
full-content artifact identities. A full hash is of the file as it is now, so
it binds the resident only while the file is the one the resident's load
opened: the load keeps each file's stat key (device, inode, size, mtime and
ctime, read as it opened the file), and a file whose key differs in any field
("changed after the resident loaded it") is refused, even where the change
missed the bounded identity's sample windows, came during the load, or carries
a time from a clock that runs behind the Worker's. A reused or malformed context, missing rank,
changed artifact, stale setup generation, request drift, or disagreeing worker
evidence is damaged proof rather than permission to continue. Multi-render
pipeline surfaces cannot preserve this one-shot authority.

**Fix:** preserve the exact error and per-rank worker logs, contain the failed
attempt, and audit the independently authorized prompt, artifact hashes,
runtime setup, and context digest. Start a separately authorized fresh proof
context only after correcting the mismatch; do not automatically retry, copy
evidence between attempts, relax all-rank validation, or route the proof
through a pipeline sampler.

## 43. A render dies with `takes from N to M positional arguments but M+1 were given`

**Symptom:** after a ComfyUI update, a rewritten forward raises an argument
count `TypeError`, such as
`Krea2Adapter.inject_usp.<locals>.usp_forward() takes from 4 to 6 positional arguments but 7 were given`.
Gate may then abort and stock fallback may report a `LifecycleBusyError`
saying
`1 abandoned sample(s) may still own a result or RDMA descriptor of their setup generation`.
Diagnose the original `TypeError`; the lease refusal is a consequence.

**What to do:** update dgx-monarch to match ComfyUI. Doctor checks
infrastructure and may remain green. Until a compatible release is available,
topology `single` uses no rewritten forward. On a newer ComfyUI commit, run
`COMFYUI_DIR=/path/to/ComfyUI python tests/canary/comfy_entrypoint_canary.py`
against that installation.

On older builds without Gate-abort cleanup, finish or stop every other render
on these Workers, then run `dgxm restart` and restart ComfyUI to clear the
blocked fleet. Current builds leave the mesh clean when
the fallback push was refused before dispatch; the remaining abandoned lease
can recover through the one-respawn path in
[#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn).
The underlying `TypeError` still abandons its lease and needs a compatible
adapter.

**Why:** rewritten forwards require exact stock signatures and must accept
every declared call shape. Inserted or reordered arguments, swallowed new
keywords, and newly populated positional slots can break this contract even
when imports succeed. `comfy_forward_contracts.py`,
`comfy_rebound_signatures.py`, and `comfy_rebound_sites.py` define and check
these bindings; stock outer callers have separate prefix-compatible checks.

**Krea2 reference latents:** concatenated reference tokens with a resolved
`reference_latents_method` refuse on the driver before dispatch, without an
abandoned sample or reset. Older builds refused mid-forward and needed a
Recycle. The worker guard remains a backstop. Requests without a resolved
method, and `single`/`dp2`, are unaffected. This preflight cannot inspect
`post_input`/`attn1_patch`: no shipped node transports those `model_options`
patches into the resident spec, so those rely on the mid-forward guard, which
refuses class P on every rank, and the next render runs on the same fleet.

<a id="44-lens-uly2-1-step-fidelity-nrms-013-016-pre-issue-132-historical"></a>

## 44. Historical Lens uly2 one-step fidelity NRMS 0.13 to 0.16

**Symptom (older builds):** Lens `uly2` had one-step NRMS 0.126 to 0.160
against a dp2 render that equalled one GPU
([VALIDATION](VALIDATION.md#evidence-lens)). The adapter omitted divisibility-pad exclusion, exposing synthetic attention
keys when the image or GPT-OSS text token count was not a multiple of the SP degree.

**What to do:** update dgx-monarch. Lens now uses
`padded_row_indices`/`drop_rows` in image-first joint order. The retest measured
NRMS 0.061 at 1328x1328 and 0.060 across two 1344x1344 prompts, below 0.10,
with cleanup confirmed. Current padding restrictions remain in
[#21](#21-sequence-length-needs-divisibility-padding--ulysses-only-on-ringhybrid);
see CHANGELOG.md for the fix.

## 45. Anima `dp2` (and `single` at world 2 with an even batch) rendered a different image

**Symptom (older builds):** Anima `dp2`, or `single` at world 2 with an even
batch, produced unrelated images. `uly2` and `ring2` were unaffected.

**What to do:** update dgx-monarch. Until then, use `uly2` (the auto choice)
or `ring2`; avoid both affected presets. The hardware retest measured DP2
against certified Ulysses2 at NRMS 0.024, below 0.10, with cleanup confirmed.

**Why:** the generic DP slicer mistook Anima's unbatched T5 token IDs and
weights for per-image data, sometimes leaving a rank one token. Anima now
marks `t5xxl_ids` and `t5xxl_weights` in `Adapter.dp_cond_exempt_keys`, so every
rank receives the full arrays for `llm_adapter`, as in a single-GPU batch.

## 46. An older build refuses PixelDiT/PiD sequence parallelism

Older builds refuse `uly2` and `ring2` because tests measured PixelDiT at NRMS
0.265 and 0.338 against a `dp2` render that equalled one GPU
([VALIDATION](VALIDATION.md#evidence-pixeldit-pid)). Update dgx-monarch. The fix keeps
projections and MLPs sequence-sharded but runs attention in gathered stock
stream and head order. World-2 PixelDiT 1024 matched `dp2` exactly on both
`uly2` and `ring2` across 20 steps. PiD 1024-to-4096 matched `dp2` exactly on
`uly2` across its full 4-step schedule with the optional pixel-stage LQ
feature active. `auto` selects `uly2` for this family.

The `sp_unvalidated:pixeldit_comfy` accuracy waiver is retired. Ledger rows
written in its protocol-v9 vocabulary stay readable, but the adapter raises no
PixelDiT waiver card and ignores `DGXM_WAIVE_KNOWN_WRONG=sp_unvalidated`. World
sizes other than two remain untested on hardware.

## 47. Wan SCAIL/SCAIL-2 render refused: activation footprint preflight

**Symptom:** a `WanSCAILToVideo` (or SCAIL-2) render is refused before any
GPU work starts, with a `StockLoadCapacityError` naming "activation footprint
preflight refuses...". A Wan Animate 2 render can meet the same refusal.

**Cause:** SCAIL/SCAIL-2 concatenate reference-image tokens onto the video
latent's temporal axis and append pose tokens onto the flattened token axis
before the DiT blocks. Sequence parallelism shards only the token axis, while
the 14B weight stays fully resident on every rank whatever the topology. On
UMA, the stock load check (see [#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc))
covers placement. It cannot account for resolution, frame count or extra
token streams. `activation_footprint_preflight` (`mesh_safety.py`) prices the
video, reference and pose latent shapes beside the pending weights. It
uses file size for ordinary weights and the estimated resident copy for a
priced stock cast. A matching resident already counts against available
memory. Where the cast is unpriced, the activation check still runs. It
raises the same `StockLoadCapacityError` as [#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc) when the estimate exceeds
`MemAvailable`. It runs on the driver before any worker RPC, only on UMA, only
where a Worker is on the ComfyUI machine, and
only for the families in `mesh_safety.REF_POSE_TOKEN_FAMILIES` (`wan_scail`
and `wan_animate2`); no other family meets it. `minimax_h3` and
`minimax_h3_image` use the same guard id from `h3_activation.py`, because a
packed sequence needs its own row algebra and its own calibrated constants:
see [#56](#56-minimax-h3-render-refused-activation-footprint-preflight).

**Reading the error:** the message splits the estimate into weights and
activations, gives the token count of each stream (video+ref and pose), and
names a `tokens/rank <= N` bound. The driver prices the render as one rank, so
the bound applies to the render's whole token count. Where data-parallel ranks
split a batch, that rank holds its own share of the batch's video rows, and the
count is that share. Where the positive conditioning holds more than one entry,
it counts the references and pose of the entries that can run in one step:
entries whose timestep windows (ConditioningSetTimestepRange) never overlap
never share a model call, so the largest set whose windows share a point is
priced, with its references summed and the largest pose of its entries (which
can raise the price of a graph whose entries carry poses of different sizes);
windows closer than the sampler can tell apart are priced together, and entries
with no window, or a window bound that is not a finite number, count
throughout.

**Fix:** shrink resolution, frame count or reference-image count until the
token count is under that bound, or free memory (stop co-resident LLM servers,
and `dgxm reap`; `MemAvailable` already counts the page cache, so dropping it
does not help). If this preflight refuses a config you know fits, set
`DGXM_DISABLE_ACTIVATION_PREFLIGHT=1` on the driver process before launch to
bypass it. The same variable also turns off the H3 activation preflight
([#56](#56-minimax-h3-render-refused-activation-footprint-preflight)) and the
LTX one, together with the render-activation charge each adds to the
loader-site capacity check, and the render memory preflight
([#79](#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency)).
[#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)'s preflight, the driver
footprint preflight
([#52](#52-driver-side-footprint-preflight-refused-a-render)) and every gate
stay on. This estimator's activation-bytes-per-token constant is an
uncalibrated placeholder awaiting hardware measurement, so a refusal at the
margin may be conservative, not a hard ceiling.

**ComfyUI's own models go first.** Before this preflight refuses, the driver
unloads the models ComfyUI holds on the driver host and checks again, then asks
the actors to release their allocator caches and checks once more, as
[#56](#56-minimax-h3-render-refused-activation-footprint-preflight) describes.
A refusal that stands quotes the last reading and names what was unloaded and
released. `DGXM_DISABLE_DRIVER_UNLOAD=1` turns both steps off.

**Warm re-renders:** a checkpoint that already rendered in this driver
session, that a pipeline sampler has submitted, or that a load placed (an
explicit preset's loader at its node, or the identity gate's no-render path)
is credited: its weight bytes already sit inside the lower `MemAvailable`
reading, the message says "weights resident, credited", and only the
activation term is estimated. A load the loader deferred to the first render
is not credited. These doors, through which every rank's models go, drop that
credit: a successful Recycle, a Clear VRAM node at `hard`, an identity
ceremony's clean reload and the gate's other unloads, a configuration change,
a topology change or a failed setup's rollback, a worker-policy change on
which a Worker reports a dropped model (`compile_dit`, the forced family, the
shared activation scale and the FP8 matmul setting drop every resident; a
`slab_weights` or `lora_low_rss` change drops one whose storage class or
LoRA patches no longer fit), the capacity rescue's slot drop, a render that fails
while its result is collected and evicts the fleet, a fleet the driver marks
defunct (a dead Worker, a stall), whose replacement holds no model, and a new
fleet started in place of a retired one. A Worker that keeps its model across
a policy change, as it keeps a stock model across the gate's stock policy over
the Init node's `auto` residency widgets, reports no drop, and the credit
stands. If the workers lose the model
another way, for example when a different slot replaced it, the credit is
stale and the estimate omits the weight term. That case can still end in an
allocator OOM, as it would with no preflight, but it never blocks a render
that fits. Until 1.5 an explicit preset's eager load was charged here a
second time, and the credit outlived a hard Clear VRAM.

**Minimal-footprint gate runbook (first SCAIL attempt on new hardware):**
build a `WanSCAILToVideo` graph with a small, 32-divisible `width`/`height`
(for example 384x384), a small `length` (for example 17, giving 5 latent
frames), `batch_size=1`, exactly one `reference_image`, and no `pose_video` or
`pose_video_mask`. On the Init node set `auto_gate=off` for this first
plain-render probe, which skips the multi-leg check, with world=2 and
topology=auto (resolves uly2). There are three possible outcomes. The render
completes: capacity at this minimal config is proven, not the family in
general; re-run with `auto_gate=first_use` next to attempt the real check.
The typed `StockLoadCapacityError` above fires before any GPU work: confirm in
`journalctl`/`dmesg` that no `nv_err_no_memory` or kernel OOM-killer event
occurred; this is the catchable outcome the preflight is for. Or a kernel or
NVRM OOM occurs although the preflight passed: report it as a regression,
because the estimator under-refused.

**No panel card.** The activation estimate is class C like the residency
capacity check in [#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc), but the
consent subsystem
([#53](#53-a-render-failed-and-the-panel-is-asking-for-one-click)) raises a
card only where a rescue exists, and no residency change makes an over-budget
activation footprint fit: residency changes when weight bytes appear, never
how many activation bytes a shape needs. The escape stays the environment
variable above. The MiniMax H3 refusal in
[#56](#56-minimax-h3-render-refused-activation-footprint-preflight) carries
the same guard id, `activation_footprint_preflight`, also with no card, for
the same reason.

## 48. MiniMax H3 refuses `cfg2`, `dp2`, and `single` at world 2

**Symptom:** an H3 render under the `cfg2` preset is refused with a
`PackedCfgParallelError`. `dp2`, an `auto` fold that derives dp, and the
`single` preset at world size 2 (which derives dp2 without saying so) are
refused with a `PackedDataParallelError`. `auto` never selects any of them for
this family.

**Cause:** stock ComfyUI runs this DiT at batch 1 and raises
`ValueError("MiniMax H3 supports batch size 1")` on anything larger. It also
rebuilds the packed layout object per conditioning entry, and comfy decides
whether cond and uncond may share one batched call by comparing those payloads
by value, which two freshly built layout objects never satisfy. When both
conditionings run, ComfyUI makes separate batch-one calls. Ordinary CFG at 1
can skip the negative. Either way, cfg-parallel has no batched call to split.
The driver refuses both on the latent
itself: H3's latent is a `NestedTensor` pair (video plus audio), and the
generic packed-latent guard will not split it across ranks for either cfg or
data parallelism.

**Reading the error:** the driver checks the packed latent before the first-use
gate and sampler dispatch. An explicit preset can load the model earlier.
Each refusal took 0.0 s in testing (docs/VALIDATION.md, MiniMax H3 anchored
guides). If a cfg or dp topology ever gets past that guard,
a backstop in the submit path raises an `UnsupportedModelError` naming the
family.

**Fix:** use `uly2`, which is what `auto` picks for this family at every
resolution, or `ring2` on an unpadded packed total ([#49](#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)). For a true
single-GPU reference use `mode=local` with `gpus_per_host=1`; the `single`
preset at world 2 is not that reference. CFG above 1 works on supported
topologies through sequential calls. The number of calls can vary with
conditioning entries, schedules and context windows.

## 49. MiniMax H3 `ring2` refused on a padded packed sequence

**Symptom:** `ring2`, or any hybrid preset carrying ring degree, raises a
divisibility-padding refusal (the H3-worded one, same cause as [#21](#21-sequence-length-needs-divisibility-padding--ulysses-only-on-ringhybrid)) on a graph
that runs fine on `uly2`. Editing one word of the prompt can flip the same
graph between refusing and running. Since 1.5.0 the driver checks known
whole calls on the primary model that run at every step, before the first-use
check, sampler setup and the `auto` load. An explicit preset can load earlier.
MiniMax H3, including p-h3-image, refuses padding under class K unless a
valid waiver covers it outside the proof. MiniMax-H3-Image refuses padding
under class P with no waiver. On four Sparks its `auto` route can keep
`uly2+ring2` ([#21](#21-sequence-length-needs-divisibility-padding--ulysses-only-on-ringhybrid)).

**Cause:** H3 denoises one packed sequence, and its length is

```
S = text_rows + cond_rows + ref_rows + 2 * audio_t + latent_t * (height // 32) * (width // 32)
```

where `text_rows` is the raw Qwen presentation length of the prompt. The audio
term is always even, but the text term is user-typed, so the parity of `S` can
change with every prompt edit. When `S` is not divisible by the product of
the Ulysses and ring degrees, the shard pads. H3's attention is maskless and fully bidirectional,
so a zero pad row is a real key for every real token: the first block's
modulation multiplies the row by its scale, then adds a learned shift, and the
row stops being zero. The adapter therefore passes the pad rows as explicit
drop coordinates, and that exclusion exists on the pure-Ulysses path only, so
ring refuses instead of attending to invented rows.

Observed in hardware testing before 1.5.0: on the first use of a model/context
combination, this refusal fired inside the auto-gate check (the check's
own proof render hit it before your render would), the check aborted, and
the fleet then refused further queues until a Recycle (the sidebar's **Reset
attached mesh**, or a Worker service restart when no driver is up). One Recycle was enough in the test.
Since 1.5.0 the driver's count can catch padding before either the automatic
check or the Identity Gate node runs. Workers check each actual call,
including calls on a second model and calls the driver cannot count.
Each MiniMax H3 context window packs its own total with the guides stock
crops to it. An area or a mask set to its bounds can narrow the latent.
A default entry or a time-limited entry (Conditioning Set Timestep Range
or a hook's schedule) may never run. Workers check such entries only
when they run.

For MiniMax H3, including p-h3-image, `auto` chooses Ulysses at world 2.
Only an explicit ring preset on an odd total reaches this refusal there.
At world 4 with batch 1, since
1.5.0, `auto` folds the spare ranks into `uly4`, which drops the pad rows
exactly, so it never refuses here (issue #188). That fold rests on what
community four-Spark users reported: one graph whose latent on `uly4` was
bit-identical to their pair's `uly2`, and three rows on `uly4` within the
0.10 one-step limit of one GPU, a closeness check rather than an identical
latent ([community results](BENCHMARKS.md#community-four-node-results-2026-10-27));
this project has two Sparks and has not run it. At odd worlds above one `auto` falls
back to pure ring, because no shipped Ulysses preset fills an odd world and
`single` derives dp, and at worlds 6 and 8 it folds into uly2+ring3 and
uly2+ring4; all of them refuse a padded sequence the same way.

**Fix:** use the Ulysses preset the refusal names: `uly2` on two Sparks,
`uly4` on four, `uly8` on eight (exact by construction; no run of it is on
record). At worlds 3, 5, 6 and 7 no Ulysses preset fits,
so render on two or four Sparks, choose unpadded totals or take a one-GPU
reference. To avoid padding on ring, every executed packed total must be
divisible by the Ulysses degree times the ring degree. Evenness suffices
only when that product is two. For `ring2`, pick a canvas where `(width // 32) *
(height // 32)` is even (1344x768 gives 42 * 24 = 1008), which makes the
video, audio and keyframe terms all even, and then only the prompt's token
count and any reference-image blocks decide the parity. The negative prompt
has its own token count whenever the sampler evaluates the unconditional pass:
at CFG 1.0 a stock `_cfg_pp` sampler or alternative Euler can still run
that pass with ordinary CFG. Even an empty negative has tokens. H3 builds a
separate packed layout per conditioning, so either pass can pad. For
ordinary CFG at 1.0, plain Euler skips the negative. On `uly2+ring2`,
for example, every active total must be a multiple of four. The driver's
refusal states the first padded call's total and its pad rows, which is the only
place the UI shows the total, so treat ring on H3 as an expert path and the
Ulysses preset as the default. Do not force ring past the refusal: it
keeps a padded ring render from producing wrong math that nothing flags.

The refusal opens with `[dgxm:K guard=ring_pad:minimax_h3 waivable=1]`
(docs/DESIGN.md section 5.9): output known to be incorrect with an expert waiver behind
it, off by default. The generic backstop in the adapter base carries the
unscoped id `ring_pad`; the two stay separate so the permanent row names which
family's guard was waived. The card states the measured error it asks you
to accept: Krea2 artifacts caused by attention to padding rows. H3 has no
padded-ring measurement of its own and needs none: the mechanism that
corrupted Krea2 is present here in full, so the guard follows from that
mechanism rather than an H3 threshold. An ordinary render that uses the
waiver stamps the returned latent and writes a permanent ledger row
([#55](#55-rendering-under-an-accuracy-waiver-and-what-the-stamp-means)).
Granting a waiver cannot unblock the proof. Choose a suitable Ulysses layout
or ensure every call in the proof runs unpadded. If an aborted proof left
the fleet refusing queues, Recycle before retrying.

## 50. MiniMax H3 capacity: planning a clip length before you start one

**Symptom:** you want to know how long an H3 clip fits before you start one.
The typed refusal and everything it charges are in [#56](#56-minimax-h3-render-refused-activation-footprint-preflight); the driver-side half is
in [#52](#52-driver-side-footprint-preflight-refused-a-render).

**Capacity estimate.** The row count in
[#49](#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence) grows linearly
in frames and in canvas area: at 1344x768 the video term alone is 1008 rows per
latent frame, and a 124-frame clip carries 37 latent frames. The render
estimate uses the largest readable call that may run. At CFG 1 the driver
recognizes stock Sampler Custom operations that force the negative and
prices the negative conservatively for unknown operations. The deadline
counts whole calls that run at every step and sums rows across windows.
Start from the smallest measured shape, 512x320 at 5 frames and 1 step
(the small-shape H3
retest in docs/VALIDATION.md), then grow canvas and length one step at a time.
The loader-site capacity check prices the text encoder and the two VAEs from
the graph a queued render passes; a headless call passes no graph, so budget
them by hand there
([#85](#85-a-script-or-harness-fills-the-box-although-the-loader-wall-exists)).

## 51. A worker actor outlives its client and holds tens of GiB

**Symptom:** an idle host keeps losing free memory while a Python actor holds
tens of GiB. `dgxm status` may be green and doctor may attribute pressure to
page cache. Older deployments and hosts outside cluster.toml may retain the
actor even after `dgxm restart`.

**What to do:** inspect `dgxm doctor`'s `orphaned actor procs` row, then run
`dgxm reap --dry-run` to review the sweep. `dgxm reap` sweeps every configured
host and the local host, even without cluster.toml. `dgxm reap --grace 300`
requires that much orphan dwell time, or process age if dwell was not recorded.
The sweep is safe during rendering: it leaves live owners, children of live
Worker services, and uncertain identities alone. A ComfyUI in a container
counts as a live owner too (since 1.5.0; before, a sweep on the host stopped
its actors, because the process id it had inside named nothing on the host).

Only proven strays are signalled, with `(pid, start time)` rechecked in procfs
immediately before SIGTERM, then SIGKILL if needed. Attribution accounts for
reparenting to init/subreapers, dead owners, and parent services born after the
candidate. The driver embeds its identity in spawned-worker environments;
processes cannot expose later environment writes through `/proc/<pid>/environ`.
That identity is a process id and a start time, with the boot id and process
namespace they count in (`DGXM_DRIVER_BOOT`, since 1.5.0). Only a sweep in that
same place looks such a driver up. On another host, or on the host of a
container with process numbers of its own, the actor's live parent decides, and
an actor whose driver ended inside such a container can then stay `held`: run
`dgxm reap` inside that container. The actors of a ComfyUI with an older pack
name no such place, and every sweep looks their driver up in its own process
table, as before. So a sweep with a cluster.toml that does not name their
Worker's address can still stop them while that ComfyUI runs on another box or
in a container. An inspection error, remote timeout, incomplete sweep, or
survivor makes the host UNKNOWN/failed and the command nonzero. No signal or
success line is proof of cleanup unless the sweep settled; repair the
host/transport and retry.

**Automatic cleanup:** the driver renews actor leases. After 300 seconds
without renewal by default, the actor logs `dgxm-reap:` and exits. Inspect
`journalctl --user -u dgxm-worker` for that line.

A normal ComfyUI exit (Ctrl+C, or the server closing by itself) frees the
Workers: Monarch's own exit step stops every mesh the driver owns. Once a fleet
has been built, every such exit, whether or not a call is in flight, begins
with one INFO line: "The driver is exiting: Monarch's exit step stops the
Worker actors, and the driver reports no Worker faults from here on". A call
still in flight then fails without a fault report: the driver neither evicts
the fleet nor stops it a second time, and a cleanup that was already stopping a
dead fleet when the exit began logs none of its own lines. So does a render
that was attaching again after a Worker restart, or a Pipeline or Gate render
retiring the stale mesh ([#2](#2-every-attach-times-out-after-one-failed-attach)):
an id reading, a liveness probe or an attach it already has under way runs to
its end, and nothing starts after it. A reading of the Workers' ids over ssh
that had started still asks each host it had yet to ask, up to 3 s per host
(10 s in a re-attach), and then the render stops. Any attach the exit
reaches, a first one included, ends with "the driver is exiting, so this
attach stops here" once its attempt
fails: no id reading, no second attempt, no transport poison and no restart of
the Worker services, which `auto_heal` used to start while ComfyUI was
closing. The one exception is `auto_heal`'s check before an attach: one already
under way when the exit begins runs to its end, so it may still restart a
Worker service it found dead, and the attach stops right after it. Its restart
for a failed bring-up's queued spawn ([#69](#69-worker-bring-up-is-interrupted-during-spawn-rollback-or-client-lease-startup))
never starts once the exit has begun; one already under way runs to its end,
and no host is asked after it. An exit that begins during the check that
follows that restart lets the check ask the hosts it has left, and it lifts
nothing. A render's
call that
the exit stops can read like a lost contact; the driver then words no lost
Worker and logs no lost-Worker warning, since none was lost. In CPU tests over
loopback on 2026-11-17 and 2026-11-18, with or without a call in flight, the
driver logged no error and no warning. A local fleet's actor processes, which
are the driver's own children, were gone when the driver was. A Worker
service's actors were gone when the driver was, or 3 s after it when a call
held the actor's process, as a render's step does; Monarch gives each one up
to 10 s to stop, so allow about 10 s. ComfyUI logs no error for the interrupted
render either: it waits at its node until the process ends (below).

Nothing new reaches the Workers after the notice, from any thread. What runs
to its end is work already started: a call in flight, a stop under way, the
cleanup of a fleet bring-up under way, and the steps of an attach after its
dial. A render, load or node that starts after the notice waits at the pack's
entry, logging nothing, until the process ends, and a render, load or gate that
the exit cut waits at its node in the same way; ComfyUI starts no other prompt
while one waits. A price, a setup, a worker policy update, a dispatch, an RDMA
latent read, a reset, a status poll or the stop that replaces a fleet whose
config changed, which a render already under way would send next, is not sent,
even one that was already waiting for the fleet's lock when the exit began, and
the lease renewals stop; a stop that a teardown already under way sends still
runs. A
Worker-assisted VAE decode decodes its remaining units on the driver, as it
would with the option off. Once the exit has begun, no DGX Monarch log line
that carries the exit's refusal, as the error itself or as its text, is
printed. A sample refused at its dispatch leaves no lease and no abandoned
mark. The cut render leaves no verdict and no lever behind: a native latent
read the exit refused or cut does not latch native return off and reports no
poisoned ownership
([#115](#115-a-render-fails-with-nativereturnlatchederror-and-later-renders-return-by-messaging)),
and an identity gate ceremony the exit cut writes no verdict row, turns no
residency setting off and logs no abort. Two ledger rows of such a ceremony do
stay on disk, and neither changes a decision: the RETESTING row it wrote before
its first step, which stays open as a killed ceremony's does until the next
ceremony of that combination supersedes it
([#35](#35-identity-gate-reports-errorinconclusive-after-a-prior-pass)), and,
for an FSDP clean-reload proof, the INCONCLUSIVE row that closes that retest.
So a closing ComfyUI prints nothing after the notice for the cut render or for
the queue's DGX Monarch renders, however many prompts were queued;
a queued prompt's stock ComfyUI nodes that run before its first DGX Monarch
node still print what they print, and so do the DGX Monarch nodes with no
wrapper and no mesh call (Load LoRA, the four Model Sampling nodes, the Qwen
Image 2.1 Cache, Skip Layer Guidance, MiniMax H3 Context Windows and the
guiders), whose own refusals, such as Load LoRA's FSDP check, print as at any
time. Before, each queued prompt that started
priced on the closing Workers and printed its error, and from about 1 s after
the notice Monarch panicked on the send (`SendError` on stderr). If the process
is still alive 30 s after the first of them began to wait, because an exit hook
hung, that one stops with an error, whose words are in
[#2](#2-every-attach-times-out-after-one-failed-attach); every render after it
waits until the process ends, so that is the one error however long the hook
hangs. On loopback on 2026-11-18, before the cut render was held too, with 2 or
4 renders queued behind the cut
one and the next starting 0.2 to 2.0 s after the notice, by a normal return or
by Ctrl+C, one render entered and waited, none printed, Monarch did not panic,
the exit took as long as before, and every process exited with code 0. With an
exit hook held 35 s, the waiting render stopped at 30 s with that one error;
with 3 renders queued and a hook held 70 s, the first stopped at 30 s and the
next waited until the process ended at 70 s, with nothing printed after that
one error.

A ComfyUI stopped by SIGTERM (`systemctl stop`, `kill`), killed outright, or
restarted by replacing its process without running its exit steps (as some
extensions' restart buttons do) runs no exit step, so its actor processes
outlive it for a while. In both runs on record that ended ComfyUI with SIGTERM
they were gone when the Sparks were looked at again, 70 s and 111 s later
([VALIDATION](VALIDATION.md#candidate-runs-2026-12-27)); the lease above ends
any that are still there.

A loop started without a unit gets up to 10 s to end when a stop tells it to,
and is never killed, because a killed loop leaves its actors with nothing to
end them. A loop that is still there fails the stop with its host and pid. `ps
-o pid,stat,wchan:32,args -p PID` on that host shows what it waits for; state
`T` is a suspended process, which `kill -CONT PID` lets end. `dgxm restart` does not start that host again, also
when a unit is installed beside that loop, because the old loop still holds the
port. `dgxm up` and `dgxm install-service` tell an old loop to end and wait for
it the same way, and start nothing beside one that is still there. Once it is
gone, finish or stop every other render on these Workers, then run `dgxm
restart`, or `dgxm down` if the Worker is to stay stopped. A unit's own loop is
systemd's to end: it ends the loop with its actors, and kills what is left
after the unit's stop time (90 s for a unit that `dgxm install-service` wrote).

`dgxm down` sweeps after stopping the service, including its children;
`dgxm up` sweeps only orphans. `dgxm restart` uses both. A host is not reported
successful before its sweep finishes. Stopping the service already ends the
actors it started, so the sweep's own figures leave those out and a line above
it says how many `ended with the Worker service`, or that the number is unknown
because a process there could not be read; a stop that ended none, or an older
package on the host, prints no such line. The Worker service records its actors in
`~/.local/state/dgx-monarch/actor-procs.json`. A writer killed mid-write leaves
an `actor-procs.json.<pid>.<starttime>.<thread id>.tmp` file beside it, and the
next ledger write removes each such file once no process holds that pid with
that start time. Earlier releases wrote `actor-procs.json.<pid>.<thread id>.tmp`.
The sweep removes such a file once no process holds its pid, so a file whose pid
a later process took stays until that process exits. `nostat` in place of the
start time means the writer could not read its own `/proc` entry, and no sweep
removes that file.

Doctor's orphan row covers only its local host. It names PID, size, dwell, and
remedy for marked actors holding at least 4 GiB with no live owner able to stop
them. It does not identify a dead client's actor while its Worker service
lives: an established service socket says nothing about the driver. The `stray
actor procs` row does, for this box, and a `<host> stray actor procs` row for
each other host. It names the actor processes under a live Worker loop whose
driver is gone, and says when they exit by themselves. `dgxm reap` leaves them
alone. `dgxm restart` ends them at once, and with them every other render on
these Workers, so finish or stop those first. Liveness recovery after a
timed-out
stop is covered in
[#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn).

**Lease settings, on the driver:** `DGXM_REAP_GRACE_S` accepts 300-3600
seconds. Other values are replaced by 300, not clamped, with a warning. The
lease minus a 30 s renewal interval must exceed the teardown token's 240 s
lifetime. Use `dgxm reap --dry-run` to inspect cleanup rather than shortening
the grace.

`DGXM_DISABLE_ACTOR_REAPER=1` sends a zero lease and disables both actor
triggers; only the sweep and doctor remain. Both settings arrive with the
first renewal cast. Until then, parent-loss detection remains armed; it covers
the gap before Monarch installs its parent-death SIGKILL and stands down when
a live lease exists.

**Local or unmarked actors:** local (`this_host`) actors are ComfyUI children
and have no configured hosts for `up`/`down` to sweep. Use `dgxm reap` or
restart ComfyUI. Recycle requires a live mesh and working in-process stop; it
helps only while that fleet is attached and rendering has finished.

An older actor without ownership markers is reported but not signalled. On its
host, review `python -m dgx_monarch.cli.actor_reaper --sweep --no-marker`
with `--dry-run` first. That option accepts the launcher marker alone; `dgxm`
never passes it. Alternatively, before signalling an exact PID yourself,
confirm all three: `/proc/<pid>/cmdline` contains
`monarch._src.actor.bootstrap_main`, its UID is yours, and it has no
ESTABLISHED socket. Send SIGTERM first, then SIGKILL only if it does not exit.
Never use `pkill -f`: it can match the issuing shell or unrelated Monarch
applications.

After a SIGKILL the sweep waits 5 s, and 0.25 s more for each GiB the actor
holds, 25 s at most. An actor that is still there and slept in the kernel for
the last 2 s of that wait is reported as stuck in the kernel; only a reboot ends
it. Any other is reported as still ending: run `dgxm reap` again in a minute.

**Why this happens:** client death, runtime teardown panic, or a lost stop
outcome can defeat cleanup inside the actor. Older service-only scans missed
these children. Memory returns only when the actor exits; an uncertain stop
must not be retried merely because the memory remains allocated.

## 52. Driver-side footprint preflight refused a render

**Symptom:** `DriverFootprintCapacityError` (a `StockLoadCapacityError`)
refuses before worker RPCs. Render-time messages start
`driver-side footprint preflight:`. Loader messages start with one plain
sentence, then the budget detail from
`driver-side footprint preflight at the loader node:` on. The latter carries
`[dgxm:K]` if a Gate FAIL blocks rescue; ordinary capacity refusals are class C.
A re-queue whose UNET loader ComfyUI kept from an earlier queue gets the same
refusal from the sampler, or from Identity Gate (DGX Monarch), which says so
after its first sentence ("The UNET Loader's output came from an earlier queue,
so the sampler priced this graph, and the Workers loaded nothing."; it starts
"Another prompt ran beside this one" where ComfyUI's
`--max-concurrent-workflows` above 1 let one run), and its budget detail starts
`driver-side footprint preflight at the sampler` or
`at Identity Gate (DGX Monarch)`.
For example, the p-h3-image template with the BF16 prompt upsampler on one
Spark:

```
[dgxm:C guard=loader_footprint_preflight waivable=1] p-h3-image_bf16.safetensors needs 119.8 GiB on this box and 110.8 GiB is available, 9.0 GiB short. It loads at the first render, beside p-h3-image_text_encoder_bf16.safetensors, p-h3-image_prompt_upsampler_bf16.safetensors and p-h3-image_vae_bf16.safetensors, which this graph loads on the driver first. Nothing was loaded. On disk here, these would fit: p-h3-image_int8_convrot.safetensors (19.8 GiB) or p-h3-image_w4a8.safetensors (12.4 GiB) in place of p-h3-image_bf16.safetensors; ...
```

**What to do:** follow the reported shortfall and fitting options. A loader
refusal names what would fit first, each one priced in both windows: files on
disk here that hold the same model in another precision, in place of the DiT or
of a driver model; a lazy switch whose other setting skips a model; and on a
pair, the Init node's topology set to `uly2+fsdp`, which `auto` never picks,
where the head holds half the DiT and the first render runs the gate's
clean-reload proof before it samples.
It never names a file this graph would then refuse: a DiT file is named only
when a graph here names it (the artifact manifest lists it) and none of the
refusals the driver can read from its header applies, so no INT8 MOSS-Image
file beside a LoRA (#129), no W4A8 file on a `*+fsdp` preset, and no file whose
pins would ask for the Sol-Attn waiver: one that pins an attention kernel on a
pair without Ulysses or ring, and any file beside a LoRA that pins, on one GPU
or on such a pair (#117). The pair is not offered
beside a LoRA. For H3,
try a smaller text encoder, a pruned/quantized DiT, fewer or smaller references,
a smaller canvas/clip, or more free host memory. Pruned int8/fp8 reference-video
files are 19.5 GiB versus bf16's 61.7 GiB. For LTX, start with a smaller canvas
or clip and a `uly*` or `ring*` preset whose degree is the whole world (`uly2`
on two Sparks, `uly4` on four), then the same artifact and memory options. From
one Spark such a preset helps on a large canvas only, because a Spark that
shares an LTX render is charged 6.75 GiB more. From a `dp` preset it does not
help on the same number of Sparks. To free memory, stop co-resident LLM servers
or use `dgxm reap`. Dropping the page cache does not help: the check reads
`MemAvailable`, which already counts it.

After changing models, a long 4K LTX render may need more memory than the price
says; recycle the Workers first, from the DGX Monarch panel or with a Clear VRAM
node set to `recycle`. A Worker that loaded a second model in one process kept
up to 14.5 GiB of its own memory, where a fresh one kept about 5, and the price
counts the fresh one's.

H3 truncates reference video to the generation length before encoding. A
48-frame reference in a 5-frame generation costs five encoded frames;
shortening only the submitted reference may change nothing. The error reports
encoded geometry, including block count, frames, and pixels.

**Why it refuses:** on UMA, the driver and a colocated worker share memory.
The driver also holds text/vision encoders, VAEs, and reference encodes. A
worker's checkpoint-only estimate cannot protect that combined footprint.
The H3 reference-video failure exhausted memory during driver work after an
admitted DiT load; see [VALIDATION.md](VALIDATION.md).

**Read the two loader windows:**

| Window | Charge and remedy |
|---|---|
| `load` | Stock placement peaks near 2.1x checkpoint size. An explicit preset loads at the loader node, before the driver stack exists, unless the first render runs the identity gate, which then loads it, for its first proof render or, on a graph with nothing to compare, for its swap cycle (a graph with a Basic Scheduler (DGX Monarch) still loads at the loader). A second diffusion model, an attention kernel's waiver check or a Qwen Image 2.1 Cache node can defer it to the first render too. Under `auto` the load waits for the first render, when the driver already holds every model the graph loads, so this window charges those models too. Slab avoids the host copy and may offer rescue. |
| `resident` | Weights plus the graph's future text encoder, VAEs, reference/guide encodes, and declared render activations. A guide encode and the activations count as the larger of the two where the graph shows every guide encodes before every sampler ([#82](#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode)). If this does not fit, use smaller artifacts or inputs; changing residency cannot remove the stack. |

Rescue is offered only if slab fits both windows
([#53](#53-a-render-failed-and-the-panel-is-asking-for-one-click)). With
`slab_weights` auto/unset, `capacity_fit.SLAB_VOUCHED_FAMILIES` determines
whether the family has slab identity evidence: verified families omit the host
copy; other families include it. H3 activations are described in
[#56](#56-minimax-h3-render-refused-activation-footprint-preflight).

The loader checks before liveness, topology, or rank effects. It prices the
pending stack from the prompt graph: text encoders, CLIP Vision, VAEs, and any
checkpoint or stock UNET the driver loads itself. A model that only the
unselected branch of an If/Else or Soft Switch with a fixed value reaches, or
that no output node reaches, never loads and is not charged. When ComfyUI
already holds models, the price credits only the bytes ComfyUI holds against
the graph's models, never more, since it cannot tell which files they came
from; until 2026-11-05 any one held model credited the whole stack. A held
text encoder counts at its measured resident size, any other held model at
its own. ComfyUI
does not run a node again while nothing upstream of it changed, so a re-queue in
the same driver can skip the UNET loader; under `auto` the sampler, or
Identity Gate (DGX Monarch), then runs this price, for what is not yet held: the
DiT while its load is pending, and the models beyond what ComfyUI holds, which
by then include the encoders and any upsampler. Their encodes have run, so a
model still charged there, a VAE that loads for the decode after the DiT or an
encoder ComfyUI no longer holds, is charged in the resident window only. The
DiT counts as pending after Reset attached mesh, Clear and retry, a known
Worker replacement or a Clear VRAM node set to `hard` or `recycle`. A soft
clear preserves a held DiT. After a hard clear the checks that price it
include the render-time estimate for LTX and MOSS-Image, the
MiniMax H3 check ([#56](#56-minimax-h3-render-refused-activation-footprint-preflight))
and the Wan SCAIL and Animate 2 check
([#47](#47-wan-scailscail-2-render-refused-activation-footprint-preflight)); every
other family has no render-site check that charges it. Encodes have run
by then, and that estimate prices the activations too. A re-queue whose box is
short for the upsampler's own load beside a held DiT is not caught: that load
runs before any DGX Monarch node. On a fresh
driver the price errs high by the 1.15 encoder ratio and a VAE ComfyUI has not
yet moved into memory: p-h3-image prices 9.0 GiB short where the hardware ran
2.0 GiB short, and LTX 2.3 text to video now needs 80.9 GiB where it needed
65.8. On 2026-11-05, on one Spark with 109.6 GiB free, the p-h3-image template,
which then named the BF16 upsampler, refused 4.7 s after the queue with no
model loaded, 10.2 GiB short,
and each way its refusal named but the INT8 ConvRot DiT rendered: the slab
card, the W4A8 DiT, the W4A8 upsampler beside the BF16 DiT and the switch set
to false; on the pair,
`uly2+fsdp` after its Identity Gate PASS. That day a re-queue whose loader
ComfyUI kept ran no price and rendered only because the box had room, which is
why the sampler now runs this price. A
loader `weight_dtype` cast is priced at the copy
the cast builds, read from the file's header, beside a host copy at the file's
own width, where the load runs stock, with no slab card. This includes
`compile_dit` when it rules out slab even with the slab switch on. An eager
family such as LTX can keep slab if the Worker remembers the family.
Forcing the family skips that lookup. Under slab, comfy-managed residency
or a `*+fsdp` preset the loader makes no claim on a cast. An unreadable graph leaves that stack
unpriced and warns once per family; other estimator failures also admit the
load. A cleared charge is cached per checkpoint and world for the session.
Direct headless calls need their own budget
([#85](#85-a-script-or-harness-fills-the-box-although-the-loader-wall-exists)).

**Render-time estimate:** both `run_render` and pipelined depth>1 submissions
check before dispatch or mesh effects. The charge covers pending weights on the
driver host, even when its Worker comes later in the host list. `auto` defers loading to this point. Explicit presets
load eagerly, so their weights are already in `MemAvailable`; where the loader
leaves the load to the identity gate's ceremony they are not, and the check
charges them. Under any preset the check credits a checkpoint only when the
record tracks a load or dispatch for it (a loader's eager load, a
BasicScheduler's sigmas, the no-render path's load or a render's dispatch) and
no door that drops every rank's models came since: a Clear VRAM node at
`hard`, a recycle, a configuration change, the capacity rescue's slot drop and
the others
[#56](#56-minimax-h3-render-refused-activation-footprint-preflight) lists. A
check that clears a load does not credit it: only the load does. After a
render that failed or was abandoned, the check asks this box's Workers what
they hold, and credits the checkpoint only if every one names it; where none
answers, the refusal says the weights were charged in full and why.
The serving fleet's reserve is 5 GiB or a larger configured `uma_reserve_gb`.
A swap can count the bytes a Worker will free before loading. If setup
drops that model before dispatch, the driver checks again using the
new memory reading. A Worker can retain allocator pools after a drop,
so the available memory may still fall short.

* Ordinary pending weights cost the file size. A priced stock cast uses
  the estimated device copy instead.
* Explicit stock placement adds 1.1 times the file size for the host copy.
  A priced stock cast also pays that staging cost when compilation blocks
  slab. An unpriced cast still faces the applicable activation checks.
* A persisted FAIL can write `slab_weights=False` into graph worker args. This
  estimate runs before the ledger read, so that extra charge affects later
  pending loads, not the first render that reads the FAIL.
* Existing text encoders, VAEs, and encoded references are reported, not added
  again: their memory is already absent from `MemAvailable`.

Before the render-time check refuses, the driver unloads the models ComfyUI
holds on this host and checks again, then asks the actors to release their
allocator caches
([#56](#56-minimax-h3-render-refused-activation-footprint-preflight) describes
both steps), so the text encoder and VAEs the message lists as spent are freed
first, and a refusal that stands quotes the last reading. Encoded
references are outputs this render still needs, so they stay. The loader
windows unload too, once a load, and price the whole load again from the new
reading: at the loader with the graph's driver models charged whole, since it
still needs them before sampling, and at a sampler or Identity Gate (DGX
Monarch) that prices a re-queue whose loader ComfyUI kept, with the encoders
out of the load window, since their encodes have run.
`DGXM_DISABLE_DRIVER_UNLOAD=1` turns both steps off.

Explicit eager loading can therefore pass before reference work exhausts the
host. The loader's graph estimate covers that gap; the render check cannot
protect work that ran before the sampler. Predictions that `auto` would have
refused the historical H3 failure are derived from its memory curve, not a
recorded rerun.

**FSDP charges differ.** The loader charges `1.05 * file * max(1/world, 0.5) +
256 MiB`. A world past 2 is charged the pair's half, more than the `1/world`
its rank holds, because no larger world has been measured, and the refusal says
so. It charges this share and omits the host copy only when all five conditions
hold: an explicit FSDP preset (not `auto`), world >= 2, one rank per host with
rank 0 on the driver, a bf16/fp16 header, and comfy-managed residency off.
An fp8 or int8 file that meets the other four is charged 1.2 times the file
while it loads and the file afterwards, since its direct wrap moves full
blocks. Under such a preset everything else, two ranks on the driver or a
precision that cannot be read for instance, is charged as a stock load: the file
and the host copy. `slab_weights` does not affect a sharded rank, so no such load
gets the smaller slab price and its refusal offers no slab card. This check at
the render site, and the MiniMax H3 check there, charge a load still to come the
same figure by the same rule, so a render the loader admitted as a shard build is
not charged the whole file one node later.

The worker uses `(1/world + 0.08) * file + 5 GiB` for known-world bf16/fp16;
fp8, int8, unreadable precision, or unknown world uses `1.20 * file + 5 GiB`.
Hardware confirmation of the floor and direct-wrap bound is **NOT RUN**.
FP8 direct-wrap and Krea2/Chroma/Ideogram4 INT8 tests proved stored-byte
execution, not those bounds (VALIDATION.md, memory calibration).

The shard estimate assumes the current bounce-buffer build; older workers
can use about twice the shard. It excludes ComfyUI's sample-time reservation,
roughly another shard, so an admitted load can still meet the partial-load
refusal in [#79](#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency).

**Scope and limits:** this is an admission check, not a peak-memory model.
It covers only the UMA families `minimax_h3`, `minimax_h3_image`, `ltx` and
`moss_image` (`DRIVER_STACK_FAMILIES` in `driver_footprint.py`); `moss_image`
is MOSS-Image SFT, MOSS-Image Base and Kromoss. It reads safetensors
headers, sizes, `/proc/meminfo`, cached host resolution, and a local-address
route probe; it issues no RPC. Except for `localhost`, `127.0.0.1`, and `::1`,
cluster host resolution uses `getfqdn`, plus `getaddrinfo` for a hostname.
Those calls have no timeout, so the first lookup of a name can hold the attach.
The driver keeps a completed lookup for each configured name until ComfyUI
restarts. A check that asks more than 60 seconds after a failed one starts
another in the background, waits for it a quarter of a second at most, and
otherwise goes on with the old answer. A name that resolves to a loopback
address is the driver's own box.

Only a complete over-budget estimate refuses. Unresolved files, unreadable
headers, non-Linux/discrete hardware, unsupported families, a loader dtype cast
under slab, comfy-managed residency or a declared FSDP preset, previously
cleared loads, or estimator exceptions proceed without this check. A cast
stages in those ways as no leg has measured, so no price claims it there.
Cleared-load caches avoid charging weights again after a sampling failure;
stale entries can undercount, but cannot create a false refusal. Every unload
the driver makes, a Clear VRAM node at `hard` included, forgets the driver
models a loader charged where a model left ComfyUI. ComfyUI's own unloads do
not: its `/free` route and the models it evicts itself during execution. A
loader that runs again after one of them with nothing held still credits those
models, so whatever of them loads again in that queue goes uncharged there: on
a shipped template the VAE, at the decode. Unload Models (`/free` without
`free_memory`) and an eviction keep ComfyUI's node cache, so the encodes come
from it and the encoders do not load; Free Model and Node Cache (`/free` with
`free_memory`) empties it, so the CLIP loaders run again and each encoder is
either held when the loader prices or priced at its loader node by the driver
spend price. The encoders go uncharged too only after Unload Models or an
eviction, in a graph whose loader runs before an encode that has to run again.
Two more
limits: one refuses where the box has room, and one, not measured, can credit
too much. A loader that runs again while ComfyUI serves a MiniMax H3 Reference
to Video output from its cache charges that 40 GiB encode though nothing
encodes: ComfyUI lists the outputs it serves from cache only in its executor's
own messages, sent to the client and written to the history when the queue
ends, and no code in the driver reads them; leave the loader's inputs as they
were and the sampler prices the re-queue without it. And a held model is
credited at its whole size: after a decode relief (#12) took pages from a
DynamicVRAM text
encoder that ComfyUI still lists, a loader that prices before that encoder
runs again credits those pages too, though MemAvailable counts them as free
again; no shipped template orders its loader that way.

The error lists projected/usable totals, reserve, artifact, charges and their
provenance, omitted terms, fitting artifact size, and shortfall. If nothing
fits, it says so. Budget figures lead to survive the Gate's 200-character
truncation. Calibration separates measured failed and successful H3 loads;
near-boundary refusals may be conservative. See VALIDATION.md for the
measurements rather than treating these figures as peak-memory predictions.

**Unstable artifact or ledger:** a checkpoint being copied or rewritten has
no stable byte identity. Wait for it to finish, then queue again. This is a
nonwaivable class C refusal: even standing consent cannot authorize unidentified
bytes. Rescue first reads durable ledger denials without a capability context;
only `unknown` is retried within this load's context. Click resolution uses the
same rule. A torn line still refuses because it could contain a relevant
verdict; rerun Identity Gate. FAIL and other definite denials are not bypassed.

**Disabling a known false-positive check:** set
`DGXM_DISABLE_DRIVER_PREFLIGHT=1` before starting the driver. It disables both
loader and render driver-footprint checks and logs one WARNING per process.
It is separate from `DGXM_DISABLE_ACTIVATION_PREFLIGHT`
([#47](#47-wan-scailscail-2-render-refused-activation-footprint-preflight));
other capacity checks, including
[#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc), and all gates remain active.

## 53. A render failed and the panel is asking for one click

**Symptom:** Queue fails before a large load. The error names a panel button
and headless environment variable; the sidebar shows a badge, toast, and card
with the model, measurements, risk, and available protection. ComfyUI cannot
pause execution for consent, so authorization happens after the refusal.

**What to do:** read the card, then click its primary button if you accept.
The driver must write the permanent ledger row before saving consent. A failed
write grants nothing. If the driver refuses the click and withdraws the card,
as it does when the checkpoint changed after the card was raised, the reason
stays in the panel until you queue again. Once the card says "Allowed", use
"Queue this graph again" or queue the intended workflow yourself: the button
queues the tab currently open, which may differ from the failed graph. It says
"queued" once ComfyUI accepted the prompt. "Not queued yet" means that ComfyUI
refused the prompt and shows a message, or that it is still submitting another
prompt and yours waits its turn: press again only after a message, or the graph
is queued twice. "Could not queue" is followed by the error that stopped it. A
capacity-rescued load uses slab and compares a sample of every tensor with the
checkpoint as it loads ([#54](#54-slab-byte-verify-certificate-mismatch)).
Dismiss records
no consent; the card returns if the next queue reaches the same refusal.

Capacity cards offer slab when stock cannot fit. Accuracy cards concern
`ring_pad`, `sol_attn`, or `shard_quant_scale`; read
[#55](#55-rendering-under-an-accuracy-waiver-and-what-the-stamp-means) before
accepting. Tags distinguish capacity (`C`), unproven correctness (`U`), known
incorrect output (`K`), and physical constraints with no bypass (`P`);
see DESIGN.md section 5.9.

**The sentence leads the error.** A refusal a Worker raises at the sampler, the
loader or Identity Gate shows in the prompt error tag first, then its sentence and the card
it names; the remote traceback is in the ComfyUI log. Before 2026-11-05 the
error began "Actor call dgxm_worker.sample failed." and the reason sat at the
end of that traceback. On 2026-11-05 a class K ring-pad refusal and a stock
wall refusal at the sampler each reached the prompt error that way. In the
ComfyUI log a refusal that offers a card ends with its machine block,
`<<<DGXM-CONSENT-V1 {...} DGXM-CONSENT-END>>>`, after the sentence. The prompt
error leaves that block out: the panel already holds the card, and the prose
before the block is the message.

**No button means no panel remedy.** Class C messages can link here without
offering consent. Follow their "What would fit" clause; all cases below are
`waivable=0`, and `DGXM_ALLOW_SLAB_RESCUE=1` grants nothing:

| Guard/path | Why no rescue is offered |
|---|---|
| `stock_load_preflight` | Slab is off or quarantined; the file is not safetensors; FSDP/`compile_dit` is active; `lora_low_rss` is off; or slab also cannot fit. The message names the blocker. When the Init node sets `slab_weights=on` but the combination has no Identity Gate PASS for its current state, the driver ran the render on stock and the message says that: run Identity Gate (DGX Monarch) with `slab_weights=on` where its stock reference fits, for p-h3-image with the upsampler switched off, then queue again with `slab_weights=on`. A Fleet node says it on `slab_weights=auto` too, because Fleet runs no check of its own. Under a SOL_ATTN kernel no check runs at all, so the message names an exact attention kernel instead of the gate. After an identity check that could not finish, the message names that check, and a ComfyUI restart clears it. With `lora_low_rss` off on the Init node or in `cluster.toml` no slab runs at all, so the message asks for `lora_low_rss=on` first, together with `slab_weights=on` where that is off too. On a one-Spark fleet on 2026-11-05 this refusal came from the Worker's own wall, which named the box by its host name and said "this host", the one refusal of the `7c3eecb` checks to name a host. Since pull request #147 the Worker says "here"; on the pair the driver opens the sentence with the box's name, and on one box the sentence stands as it is ([#93](#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)). |
| `slab_load_preflight` | Slab itself does not fit. The message includes the larger stock estimate, so disabling slab cannot help. |
| Comfy-managed `stock_load_preflight` | That residency cannot fit and has forced slab off. The message names slab only where slab's one copy of the file would fit over the 5 GiB floor, which is with pinned staging (a larger `uma_reserve_gb` can still refuse it); to use it, turn `comfy_managed` off as [#62](#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses) says. Without pinned staging slab costs the same, and only more free memory or a smaller file helps. |

The slab and comfy-managed checks retain a 5 GiB floor for the rest of the box;
ComfyUI can still load part of a model above it. A larger `uma_reserve_gb` wins where applicable,
capped by the arena stock loading would retain. Consent cannot add memory.

**Headless consent:** set the error's variable on the driver before ComfyUI
starts. Capacity rescue uses `DGXM_ALLOW_SLAB_RESCUE=1`. It writes the same
ledger authorization and produces the same consent record a click does, held
in driver memory and never written to the memo file, so its authority lasts
for the process.

**Scope and revocation:** panel memos bind device, inode, size, mtime and ctime
of the checkpoint and of each LoRA, the consent kind, and a narrow context.
Replacing, rewriting or moving away one of those files invalidates the memo and
greys its panel entry, and so does a new device number for the disk it is on,
as a share mounted again can get; the next render that needs the consent asks
again. Revoke in "Consents and waivers" takes effect on the next render,
with one exception: with `auto_gate=off`, a slab that a capacity rescue loaded
keeps serving its checkpoint, also with another LoRA stack baked in place,
until it is dropped. The Init node keeps the setting as well, so the same model
with the same LoRAs loads as slab again without a card until that node runs
again: after the revoke, free ComfyUI's model and node cache, or restart
ComfyUI. With an explicit topology, a UNET Loader that loads again refuses once
instead, with "The projected capacity rescue for `<name>` is no longer
authorized. Use a fresh load after the files and fleet settle.", and hands the
setting back: queue again, and the load follows the Init node's own setting.
Memo schema 2 also retains the legacy artifact-digest
alias. Other schemas are ignored, dropping stored consents and Auto-allow
capacity rescue with a log message; grant them again if intended.

**Automatic capacity rescue:** the panel toggle skips individual capacity
prompts. Changing it requires a standing ledger row; a failed write leaves it
unchanged. Each rescued combination writes a `WAIVER` row on first use and
after each fleet recycle, not on every load. Unlike accepting a new card,
failure to write this per-combination row does not stop an already-authorized
load; the driver logs the missing audit record.

`DGXM_AUTO_RESCUE=1` grants the same process-wide standing authority without a
card or a memo file entry. It covers every auto-eligible kind and every
checkpoint the process loads. Slab is currently the only eligible kind, so
`DGXM_ALLOW_SLAB_RESCUE=1` has the same scope. The panel shows an environment-
enabled toggle checked and disabled; unset the variable and restart the driver
to change it. Automatic rescue never grants an accuracy waiver.

**A load that replaces a model counts the drop first.** A Worker drops the
model in a slot before it loads another into it, and a stock model's drop
returns its copy at once. So when the loader's footprint check
([#52](#52-driver-side-footprint-preflight-refused-a-render)) does not fit, the
driver asks the Workers on its own box what they hold and counts that copy as
available, at the loader and at the render-site checks that price a pending
load. A load
that then fits goes ahead with no card, and the driver log says why: "fits on
the head once the Worker there drops flux1-dev, which frees at least 22.2
GiB". A refusal that still stands says what it counted: "The Worker on the
head drops flux1-dev before this load, which frees at least 22.2 GiB, and
`<model>` is still N GiB short after that." The driver counts only what the
Worker's own price counted, so only the model in the slot the load goes into,
and only a stock one: a slab or comfy-managed resident, an FSDP shard, a load
priced slab-resident and a model in the other slot are priced as still held.
Nothing is counted where the drop would copy anything to the host before it
frees the old model, since the box would dip first. On unified memory a
Worker's drop of a stock model copies nothing: it detaches only that model, whole or partly loaded
(journal line "loaded partially"), and leaves a model in the other slot loaded
and pinned to the GPU. So a drop beside a held other slot is counted, and
that slot's next render moves no weight. This holds within one setup: a graph
that changes the topology, the attention kernel or `sync_ulysses` rebuilds the
setup first, and that unloads every model on every rank
([#33](#33-a-live-topology-or-residency-policy-change-times-out-while-retiring-a-large-resident)).
The exceptions are a partly loaded or
comfy-managed model in the other slot, which ComfyUI may still move to the
host, and a Worker started with `DGXM_DISABLE_COPY_FREE_DROP=1`, which drops
through ComfyUI's global unload as before; there the card's clear is the safe
way to replace the model. That variable is read by the Worker, not the
driver. Set it on each box in the Worker's `worker.env`
(`DGXM_DISABLE_COPY_FREE_DROP=1` in `~/.config/dgx-monarch/worker.env`), then
recycle; each actor reads that file as it starts. A unit drop-in does not
reach a Worker whose unit clears its environment, which a verified update's
unit does ([CLUSTER.md](CLUSTER.md#setting-a-worker-side-variable)). Take the
line out afterwards: the Worker and the driver both log the switch while it is
set. A check that reads the new model as already loaded charges no load and
counts no drop. The check of ComfyUI's own sample-time estimate
([#79](#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency))
charges no weights unless Sparks share the render, so it counts only what the
drop frees beyond the new model's own size: nothing, where the new model is as
large as the old one. Where Sparks share the render it charges the new model and
counts the whole drop.
Under `auto` the graph's own driver models load before the old model is
dropped, so they must fit beside it. Under an explicit preset the load may wait
for the first render too (an identity ceremony, a second diffusion model, an
attention kernel's waiver check or a Qwen Image 2.1 Cache node can
defer it), so the same holds there, and the refusal says "this load may wait
for the first render". In a graph with two diffusion models each check prices
one of them, so the count for one slot leaves the room the other slot's load
takes: what that load adds beyond the model its own Worker drops for it. The
sentence then reads "which frees at least 22.2 GiB, of which 8.0 GiB is set
aside for the model this graph loads into the other slot", and where the other
load takes all of it, or the driver cannot read or price it, nothing is
counted. `DGXM_DISABLE_SWAP_CREDIT=1` on the driver turns the count off at the
loader and at the render-site checks, which gives the earlier price and its
card. Before 2026-11-11 this check priced the new model beside the old one:
flux1-dev and then LTX 2.3 was 13.3 GiB short with 22.2 GiB about to be
dropped, and MiniMax-H3-Image INT8 after BF16 was 11.9 GiB short with 37.5 GiB
about to be dropped. With the credit, on dev `dcdbc26` on 2026-11-11 and 12
(the first Spark under its stability clock cap, max 2100 MHz, highest reading
2093 MHz), both pairings rendered with no card: the driver log read "fits on
the head once the Worker there drops flux1-dev, which frees at least 22.2 GiB;
MemAvailable read 51.6 GiB". A load that did not fit after the drop refused,
named the drop, said a clear would not make room, and raised no card
([VALIDATION](VALIDATION.md#release-build-passes)).

**Then ComfyUI's own models.** If the drop does not make room, the loader
unloads the models ComfyUI holds on the driver host, which ComfyUI reloads on
demand, and prices the load again, as the render-time check below does
([#56](#56-minimax-h3-render-refused-activation-footprint-preflight)). A load
that then fits goes ahead, and the driver log names the models and the two
MemAvailable readings. A refusal that still stands carries them too: "Before
refusing, the driver unloaded the 2 models (...) ComfyUI held on this host".
The loader keeps the models while a render is running in this driver and says
so. This helps only where ComfyUI held more than this graph's own driver
models need, since this check already counts held models against them. Where
ComfyUI holds no model the loader still releases the allocator cache it kept,
and the sentence then reads "the driver released the allocator cache ComfyUI
kept on this host".
`DGXM_DISABLE_DRIVER_UNLOAD=1` on the driver turns the unload off here too.
It leaves the count of the drop on, at the loader and at the render-site
checks alike: the count is a price, not something the driver frees.

**Before the slab card for a load still to come.** The ranks' load agreement,
or on one Spark the Worker's own load check, can raise the slab card after
every check on the driver passed, when the driver built the graph's text models
before the model's load: nothing refused, so nothing was unloaded. Since 1.5
the render site asks the head's Worker first and, where it would refuse the
load or offer the card, unloads ComfyUI's models and then trims the actors
before any rank loads
([#93](#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)).
Where that frees enough, no card is raised. A card that follows a
`driver unload: the pending load of ...` or `pending load:` line was priced
after the unload, and that line says what the driver freed.
`DGXM_DISABLE_DRIVER_UNLOAD=1` turns this step off too, quote included.

**Old model in the way:** when a model loaded earlier still holds the
memory a load needs, and a clear of the attached mesh would make room on every
short box, the refusal says "the old model (`<name>`) is still loaded on the
head" (or on the sibling, or on this box for a fleet on the driver's box
alone) and the card is
titled Old model in the way. Its Clear and retry button resets
the attached mesh, the same as Reset attached mesh, and writes no memo and no
ledger row; then queue again, and the load is priced again on fresh Workers.
Tick Always clear and retry on the card, or the toggle of that name under
"Consents and waivers", and the driver clears and retries by itself, at most
once per load. When the price already counted the drop of the model the load
replaces, the card says instead "The head still holds about N GiB that
earlier loads left behind" (or the sibling, or this box), since a clear gives
that back. When a clear would
not make room, the refusal says so, with the whole price a cleared box would
need, and offers no card; at the loader it names the window its first sentence
priced, with the same figure. A model this graph loads, or one the request reuses, is never
the old model. A card resets only the attached mesh that refused: if that mesh
is gone, the click answers the card and resets nothing, and any reset answers
every open card. A one-GPU fleet or a Fleet job, whose Worker prices its own
load after unloading the old model, says instead that the Worker still holds
memory a model loaded earlier left behind, and names Reset attached
mesh. Headless, set `DGXM_ALLOW_CLEAR_RETRY=1` on the driver before
ComfyUI starts for the Always behavior, or accept the pending card:

```
curl -sS http://127.0.0.1:8188/api/dgxm/consents        # read `pending`, kind clear-retry
curl -sS -X POST http://127.0.0.1:8188/api/dgxm/consent \
  -H 'X-DGXM-Action: consent' -H 'Content-Type: application/json' \
  -H 'Origin: http://127.0.0.1:8188' \
  -d '{"action":"accept","key":"<key>","id":"<id>"}'
```

If your ComfyUI serves another address or port, put it in all three places.
Add `"always":true` to the body to save Always clear and retry with the same
click. The answer waits for the reset, up to 260 s.

On 2026-11-05 the card, Clear and retry and both forms of Always clear and
retry ran on the pair and on one box as described here
([VALIDATION](VALIDATION.md#capacity-checks-2026-11-05)). The card is rarer
than it was: a load that replaces the stock model in its own slot is priced
after the Worker drops that model, so qwen-image-t2i after flux1-dev, which
raised the card that morning with the head held short, refuses later the
same day without it, saying a clear would not make room. The card still
comes for a model in the other slot, for memory earlier loads left behind,
and for a new LoRA on a BF16 base the Workers hold with another
([#93](#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box)).

The Load with slab residency card has one fixed line: its risk reads "Stock
residency cannot fit this checkpoint on this box" on the pair too, where its
numbers say "on the head".

**Quarantine always takes precedence.** FAIL applies before residency
selection, and an explicit stock request remains stock regardless of consent.
An effective FAIL consumes its pending capacity card and revokes the class C
memo it disproved. Accuracy waivers survive because they affect math guards,
not residency settings.

Both list and accept recheck the ledger. List hides cards/consents for FAIL,
RETESTING, unknown, or corrupt state without altering stored state; accept
returns a conflict. Without a governing FAIL, INCONCLUSIVE and RETESTING deny
acceptance without consuming the card or revoking the memo. Two INCONCLUSIVEs
deny nothing. One is a gate whose only finding is that stock residency cannot
load the checkpoint (`cross_mode=CAPACITY`, no LoRA stack), which is the
premise of the rescue ([#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)).
The other, since 1.5, is a gate that had nothing to compare (no LoRA stack, no
slab residency; [#66](#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)):
it ran no slab residency, so it holds nothing against loading the checkpoint
slab-resident. The newest row of each context decides: in one context a newer
verdict that compared nothing supersedes an older unproven one, as a newer
stock-reference row or PASS does; among them, a FAIL is lifted only by a later
bound PASS. A FAIL that names its context also ends when the pack's version or
the gate protocol changes; an old one that names none is lifted by no run, so
use a different artifact. The rows such a check writes for `slab_weights` on, a
residency it never ran,
of any build, never decide there, and beneath them only a denial another
check copied there goes, with a guard that a later terminal row of its own
version closed there: an unproven or cut-off check run with the switch on
still denies, under another build's such row too; a PASS or a stock-reference
row a check on the auto graph stamped there still clears; and another build's
other rows read unknown, as they did.
List and
accept read a card's evidence as the refusal that raised it did, so an unknown
read is asked again under the load's own capability and a card the refusal
offered is a card the panel lists. Later INCONCLUSIVE or RETESTING cannot
override FAIL. Within one release only a newer current-source PASS in the same
canonical capability context clears that FAIL and permits new consent.
Consent never turns INCONCLUSIVE into PASS
([#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)).

**Hardware scope:** the 61.7 GiB H3 bf16 reference-to-video and first-last-to-
video files cannot stock-load on the measured host, so they require slab
consent. Earlier stock-residency fidelity results do not validate their slab
runs. Pruned and unpruned int8/fp8 artifacts still load stock.

**If the card is missing:** reload a stale browser tab and confirm the sidebar
is installed. Its poller alone fetches cards; the consent route uses driver-
local state and remains available even if the mesh is blocked. Headless
variables are the alternative when the panel is unreachable. If acceptance
reports "the waiver could not be recorded", repair ComfyUI output-directory
write access, then retry the click; no consent was granted.

**Error metadata:** `[dgxm:measured {...}]` contains ledger measurements and
`<<<DGXM-CONSENT-V1 ... DGXM-CONSENT-END>>>` contains the card descriptor.
These survive text-only worker exception transport, and the driver reads them
where it receives the refusal, which is when the card appears. The error the
samplers, Fleet KSampler, the UNET loaders and Identity Gate raise then drops
both, so it ends with the prose and the card's sentence; ComfyUI's log keeps
them on the original error, which that error is raised from.

## 54. Slab byte-verify certificate mismatch

**Symptom:** a slab load aborts with a typed refusal naming a tensor, a file
offset, a slab offset and the index of the first differing byte inside a
window. Nothing is adopted, no model becomes resident, and the message says
that nothing was quarantined and that this is not a model-correctness finding.

**Cause:** every slab load compares the bytes it just placed in memory with the
checkpoint file it read them from, and these did not match. By default it
compares a sample: a tensor of up to 12288 bytes whole, a larger one in three
windows of 4096 bytes at its start, middle and end. `DGXM_SLAB_CERTIFY=full` on
the Workers compares every byte
([CLUSTER.md](CLUSTER.md#setting-a-worker-side-variable)). The check runs per
tensor, immediately after that tensor's read and before anything can cast,
bake or reabsorb it, with the file's inode identity pinned on both sides of the
read. So a mismatch means that memory does not hold the file's bytes: the file
changed under the loader, or the storage returned other bytes the second time
it was read.

**What it cannot find:** a file that was already wrong when the load began, as a
bad download or an interrupted copy leaves it. Memory then holds just what the
file holds, and the check passes. A file shorter than its header says is refused
earlier, with "data range exceeds file size".

**Fix:** treat it as an artifact or storage fault, not a model problem.
Checksum the file against its source, which also finds a file that was wrong
from the start, check `dmesg` for IO errors on that device, and re-stage the
artifact. On a cluster, check every host's copy: each host compares memory with
its own local copy, and only one of them may be bad.

**Why there is no bypass.** This is class P: no consent, no waiver, no
environment variable. A byte mismatch means the slab does not hold the model
you asked for, so proceeding would publish output from incorrect weights. That
is why every slab load is checked, not only loads that skipped a gate.

**The Workers hold different files.** Two more refusals of a consented pre-gate slab load are class P. "found different copies of that file" means that the copies on the Sparks are not the same: copy the right file over the other one and queue again. A restart changes nothing. "read another file than the consent names" means that the copies agree but are not the file this driver held when you consented: put that file back on every Spark, or queue again once every Spark holds the new one and answer its own card.

**The other arm: no certificate at all.** A consented pre-gate slab load whose worker returned no certificate row refuses the same way, class P, for a different reason: nothing was measured wrong; the driver asked for a row shape
the worker does not write. That is version skew: finish or stop every other
render on these Workers, then run `dgxm restart` and queue once more. On the way
out the driver asks the
workers to unload all their models, not only that slot, so nothing uncertified
stays resident; if that call fails, the driver log says so and asks for a fleet
recycle before the next render. It is class P because this is missing load
evidence, not a measured image mismatch that could be accepted under an
accuracy waiver.

**What it does not do.** It writes no gate verdict, sets no quarantine lever,
and revokes no consent. A storage fault does not evaluate model correctness;
quarantining it would also block a later run from healthy bytes. The
certificate is evidence about bytes; the identity gate is evidence about
pixels; neither substitutes for the other, and a certificate is never a PASS
([#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)).

**Reading the ledger side.** A slab load that completes on a box where stock
provably could not fit records a `CAPACITY_CERTIFIED` row carrying the
certificate summary next to the INCONCLUSIVE verdict, never in place of it.
Those rows and the `WAIVER` rows live in a separate key namespace, so they can
never displace a real verdict. The two audit reads are
`grep '"verdict":"CAPACITY_CERTIFIED"'` and `grep '"verdict":"WAIVER"'` over
`dgxm_gate_ledger.jsonl` in the ComfyUI output directory.

## 55. Rendering under an accuracy waiver, and what the stamp means

**What you see:** a red "accuracy waiver" card names the model, known error,
and measurement. Three class-K guards offer waivers: `ring_pad`
([#21](#21-sequence-length-needs-divisibility-padding--ulysses-only-on-ringhybrid),
[#49](#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)), `sol_attn`
([#84](#84-a-sol-attn-render-refuses-with-a-waiver-card-or-stalls-on-its-first-call)),
and `shard_quant_scale`
([#95](#95-a-sharded-nvfp4-render-refuses-with-a-waiver-card-about-activation-scales)).
They refuse known incorrect math by default. Waivers are never automatic. On a
render with two models the Sol-Attn waiver is asked for each model that runs, by its
own checkpoint, options and LoRA stack, and the card says which one is the
unconditional model; a grant for one never answers for the other. At CFG 1.0 the
second model does not run and is not asked.

**What to do:** accept only if you intend to run with the stated accuracy loss,
for example a comparison or reproduction. Click "Render under waiver (output
stamped)", then queue again. The permanent ledger row must be written before
the memo; failure to record it grants nothing
([#53](#53-a-render-failed-and-the-panel-is-asking-for-one-click)). If the
refusal occurred during first-use proof, a waiver cannot unblock that proof.
For H3 ring padding, use Ulysses or unpadded calls to pass the check
([#49](#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)).
If an aborted proof left the fleet refusing queues, Recycle before retrying.

**Headless:** set `DGXM_WAIVE_KNOWN_WRONG` before starting the driver. Valid
values name guards (`ring_pad`, `sol_attn`, `shard_quant_scale`) or consent kinds
(`waive-known-wrong:ring-pad`, `waive-known-wrong:sol-attn`,
`waive-known-wrong:shard-quant`). Commas combine names, for example
`ring_pad,sol_attn`. A bare `1`, scoped ledger IDs (`ring_pad:minimax_h3`,
`sol_attn:minimax_h3`, `shard_quant_scale:chroma`), and retired PixelDiT names
(`sp_unvalidated`, `waive-known-wrong:pixeldit-sp`) are invalid. Unknown names
warn once per distinct set and list accepted spellings; valid names do not
warn merely because another guard has no use for them.

Environment grants write ledger rows but no memo. They apply to every render
in that driver process, across checkpoints, topology, and world size, and
survive checkpoint replacement. They have no revocable panel row: unset the
variable and restart the driver. Prefer the panel for narrowly scoped grants.

**Panel scope:** a memo covers the checkpoint, its options and LoRA names,
resolved topology, and world size, bound to file identity. A `sol_attn` memo
also covers only the exact kernels it was granted for, with their parameters. A
different degree asks again, and so does another tau. An explicit pad waiver
also covers `auto` if it resolves to that same topology: world 3 can resolve
`ring3`, and at world 4 a `uly2` row with an odd batch resolves `uly2+ring2`
where the driver cannot count its streams, where the model's
heads do not split four ways, or where a dual-model guider is selected. Dual
requests stay outside the one-model fold even when CFG at 1 skips the negative.
The driver does not read the second file's heads. Everywhere else that row
resolves `uly4`: since 1.5.0 where a known whole stream pads, since 1.5.1 also
where none does. `auto`
reads no waiver when it chooses: `uly4` leaves the pad rows out exactly, so
such a render needs no waiver, spends none, writes no use row and shows no
card, and its output changes from the pad-attended result to the exact one for
the same seed. A `uly2+ring2` waiver, such as one granted for that render
before 1.5.0, covers nothing it now needs. It can still cover an ordinary class
K render that `auto` keeps on `uly2+ring2`. It stays listed in "Consents and
waivers" until you revoke it there. No preset names `uly2+ring2`, so only
`auto` reaches it; an explicit `ring4` or `uly4` is taken as written. The panel
and ledger name the resolved topology. The driver's MiniMax H3 ring-pad check,
including for p-h3-image, reads the same memo
([#49](#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)). Workers use
that waiver only when an ordinary render actually pads on ring. The proof runs
without waivers. MiniMax-H3-Image ring padding is class P and cannot be waived.

The driver resolves consent at every dispatch and puts it on that request;
resident models retain no authorization. Revoke in "Consents and waivers"
writes a revocation row and affects the next render without reloading.
Checkpoint replacement/rewrite invalidates a panel memo too. A Gate FAIL does
not revoke a math waiver, but its residency quarantine still wins.

**What is recorded:** every waived render carries
`rendered-under-waiver: <kind> (<measured wrongness>)` in its mandatory class-K
ledger `stamp`, a permanent `WAIVER` row with `"action":"use"`, its returned
latent, and the driver log. The PNG is not stamped: the stock save node owns
that path. Retain the PNG, whose embedded prompt holds the settings that ran,
and the matching ledger for provenance.

Chaining that latent preserves prior entries under `"inherited": true`.
A later leg that triggers no guard writes no new use row and does not claim a
waiver of its own, even though its output descends from waived math. Any waiver
it independently uses gets a separate entry.

Pipeline/Fleet joins concatenate `batch_index` in render order, omitting it
only if every constituent omitted it. Waiver entries retain first-seen order,
deduplicated by `(run_id, guard)`; Fleet records every actual use before the
join. Inherited entries write no new use row. Before gating, mesh/session work,
or submission, inherited metadata must be an exact list/tuple of mappings with
nonempty string `run_id` and `guard`. Mixed or malformed `batch_index` and
malformed provenance refuse
([#71](#71-pipelinefleet-refuses-batch_index-or-a-chained-sampler-refuses-inherited-waiver-provenance)).
Older aggregates may contain only the first constituent's metadata; update
and rerun the batch rather than editing it by hand.

**Proof and memory limits:** a waiver grants no PASS, converts no INCONCLUSIVE,
changes no MODELS.md support row, and never overrides quarantine. Auto-allow
capacity rescue excludes class K. A first-use proof that encounters the waived
guard ends without comparison evidence and quarantines no residency setting
([#66](#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)). With no PASS,
the following ordinary render uses stock residency and may need more memory
or time. If only slab fits, accept its separate capacity card too
([#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)).

FSDP cannot obtain its required clean-reload PASS through a waiver. In
particular, `uly2+fsdp` without LoRAs cannot proceed if a class-K guard such as
`sol_attn` refuses the proof. Use a non-FSDP topology or an input/kernel the
guard accepts. Ring padding never reaches that proof because ring+FSDP is
already refused at topology validation.

**`audit window is full`:** the driver allows at most 512 outstanding
waiver-audit joins and never evicts one that might return waived output. New
requests omit the waiver until work settles, so their guards may refuse.
Let outstanding renders settle or close, then queue again. The memo is still
valid; the limit protects mandatory audit records.

**Audit:** run `grep '"waiver_class":"K"' dgxm_gate_ledger.jsonl` in the
ComfyUI output directory. Rows identify grant/use/revoke, checkpoint, guard,
channel (`panel`/`env`), the card's exact sentence, and stamp. Waiver rows use
a separate audit namespace and cannot replace a trust verdict.

## 56. MiniMax H3 render refused: activation footprint preflight

**Symptom:** an H3 render is refused before any GPU work with a
`StockLoadCapacityError` tagged `[dgxm:C guard=activation_footprint_preflight
waivable=0]`, whose text after the tag starts `minimax_h3 activation
preflight:`. No kernel out-of-memory kill appears in `dmesg`: this refusal
fires in its place.

**Cause:** H3 runs one packed row sequence through its blocks, and every stream
in it costs memory, but the nested AV latent's `shape` reports only the video
tensor. The guard counts every stream, with the row formula [#49](#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence) states:

```
S = text + keyframe + reference + 2*audio_t + latent_t*(height//32)*(width//32)
```

The render guard estimates the peak for one model call. It adds the text,
keyframe and reference rows within each conditioning entry and uses the
largest combined count with the target video and audio rows. A long text
from one entry and a large reference from another stay separate.

In two tests of a 1344x768x124 bf16 render on one rank, the kernel recorded
103.3 GiB of anonymous RSS for the ComfyUI process (61.7 GiB slab weights, 16.7
GiB resident text encoder, and roughly 25 GiB of activations and runtime) and
killed it. The capacity checks then in place had allowed both runs. Those runs
carried the legacy load path's retained arena, since removed: on 2026-10-31
the same shape rendered as one rank beside the driver, holding 5.5 GiB of
activations.

**Reading the error.** After the tag comes the budget: bytes needed per rank,
bytes usable, the MemAvailable reading, and the reserve subtracted from it,
named as the driver floor (5 GiB) or your larger `uma_reserve_gb`. Then the
charged terms: the DiT weights, with a note that says whether they were
charged at file or stock cast width, credited as resident, or unpriced on an
unsupported cast path. The message also shows the
packed activations, with the total row count and its five-stream split. Then
rows per rank over the sequence-parallel degree, and the activations in three
parts: the fixed activation floor (11.0 GiB), which every render pays whatever
its length or topology, the part that shards with the sequence, and the
replicated staging that no topology divides. Then what would fit: the largest
packed total this topology and budget admit, beside the render's own total,
and the free memory the render is short by. The offered row bound is
reachable: shrinking to exactly that number passes, and one row more refuses.
When the weight charge and the fixed floor fill the budget the message offers
no row bound and says so. No canvas change fixes that one, so take a smaller
artifact or free memory.

**Fix,** in the order the message prints them:

1. Shrink the canvas or the clip length. Rows grow linearly in latent frames
   and in canvas area, and at 1344x768 every latent frame is 1008 rows.
2. Split the rows over more Sparks than this render uses, with a `uly*` preset
   whose degree is the whole world (`uly2` on two, `uly4` on four). A render
   that already runs on every Spark needs another option. Sequence parallel is the
   only degree that shards the packed row axis for this family, and `cfg` and
   `dp` are refused for it outright
   ([#48](#48-minimax-h3-refuses-cfg2-dp2-and-single-at-world-2)). The
   1344x768x124 bf16 shape completed on `uly2` in 727.6 s.
3. Cut the number, resolution or length of reference blocks and keyframes.
   Every reference row stays in the packed sequence for every sampling step.
4. Use a pruned or quantized DiT artifact. The pruned int8 and fp8
   reference-to-video files are 19.5 GiB each against bf16's 61.7.
5. Free host memory: stop co-resident LLM servers, `dgxm reap`. Dropping the
   page cache does not help, because `MemAvailable` already counts it.

**ComfyUI's own models go first.** On the driver host this reading also counts
the models ComfyUI loaded for the graph: the text encoder, the VAEs and any
other model it holds. ComfyUI reloads each of them on demand, so before this
guard refuses, the driver unloads them through ComfyUI's own model management
(the call behind ComfyUI's `/free`), reads MemAvailable again and runs the
check again. A render that fits then dispatches, and the driver log carries
one `driver unload:` line that names the models and the gain; the text encoder
reloads when the next prompt changes and the VAE at decode. A render that
still does not fit refuses with the figures read after the unload, and its
message ends by naming the models and both readings. Where ComfyUI keeps
every model but the cached blocks it returns raise the reading, the check
runs again on that reading too, and the line or the message names the cache
release in place of the models. The step runs at most once per render and
only when ComfyUI holds a model. It never runs while a
render is live in this driver: a pipelined submission behind a render in
flight, a held or abandoned result lease, or a Worker call in flight keeps the
models, and the refusal says which. KSampler Pipeline waits until fewer than
`pipeline_depth` renders are in flight before it prices the next seed, so at
depth 1 no render of its own is in flight then; at 2 or more one can be, and the
seed can refuse where it renders alone. On 2026-11-04 a KSampler Pipeline push
behind two MiniMax H3 renders in flight refused that way, keeping the text
encoder the renders used. The driver asks this of the Workers attached now. A
reset is not work in flight: ComfyUI caches the Init node's output, so after
Reset attached mesh or a Clear and retry the graph still carries the mesh the
reset stopped, and that mesh holds no render, result or call. A status read
and the loader's own capacity question never count either. On 2026-11-12,
before this rule, a loader 50 s after a finished render kept 16.0 GiB of
ComfyUI's models "because a call to the Workers is still in flight" and
refused 0.1 GiB short: the reset between two renders had left its teardown
mark on the stopped mesh. With the rule, on dev `e77694c` the same day (the
first Spark under its stability clock cap, max 2100 MHz, highest reading 2093
MHz), the same session with its reset admitted that load at the loader with
the swap credit, and this guard's check then unloaded the two models, gained
39.2 GiB and let the render run. The loader's own unload after a reset has
no hardware row yet
([VALIDATION](VALIDATION.md#found-on-the-release-build)). It never touches the Workers' residents or
ComfyUI's cached node outputs. The cross-rank agreement
([#93](#93-a-multi-rank-render-refuses-before-any-rank-loads-and-names-a-box))
prices a load that replaces a Worker's stock resident after the drop that
resident's slot takes first, and any other resident as held, except a LoRA
change made in place on a slab or a shard, which is priced as the change.
`DGXM_DISABLE_DRIVER_UNLOAD=1` on the driver turns the step off, and the guard
then refuses on the first reading.

**Then the actors' caches.** The second render of a session meets this guard
while each actor still holds the first render's activations in its allocator
cache, which it keeps for reuse; on the driver host they count as spent. On
2026-10-29 a 15 second clip's second request on the pair was refused 8.7 GiB
short after the VAE unload, while the actor on the head held 17.6 GiB of them.
So when the check still refuses after the unload, or ComfyUI holds no model,
and the render's mesh is live and set up, the driver asks every actor to
release its allocator cache (the Worker `clear_vram` endpoint at `soft`, which
unloads no diffusion model or text encoder but drops the VAE a Worker kept for
a split decode), reads MemAvailable again and runs the check once more. The
driver log carries one `actor trim:` line with the actor count and both
readings. A refusal that stands ends by naming each step and its readings; if
the actors could not be asked, the log has a WARNING and the refusal says so.
Like the unload, the release runs only after a refusal, never while a render is
live, and `DGXM_DISABLE_DRIVER_UNLOAD=1` turns it off too.

**A load on the driver that the loader did not charge.** On a re-queue whose
UNET Loader ComfyUI kept, a text encoder, upsampler, CLIP Vision file,
checkpoint or diffusion model the queue newly loads through a stock loader node
(a changed file, or a branch a switch newly selects) loads before the sampler,
where nothing priced it until 1.5.0. Since then the driver prices it at the
loader node: what the loader charges for its inputs, a text encoder's or CLIP
Vision file at 1.15, a model's whole, several files summed, against
MemAvailable above the loader's floor, after the same unload and release as
above where they can run, and the refusal says which ran. The refusal starts
`CLIPLoader loading <file> needs ... GiB on the
driver's box` (or the node it is), under this guard's driver-host twin
`driver_footprint_preflight`, and nothing was loaded; pick a smaller file, or
free memory on the box. It prices only a graph whose DGX Monarch UNET Loader is
of a family the loader prices a driver stack for (a family forced on the Init
node counts, as at the loader), and nothing the loader
charged at its size in this prompt while no other prompt has run beside it
([#82](#82-a-minimax-h3-guide-refuses-at-the-loader-node-for-its-encode) covers
the encodes). Other packs' loaders and ComfyUI's internal reloads are not
priced. `DGXM_DISABLE_DRIVER_SPEND_PRICE=1` on the driver turns this pricing
off, for diagnosis.

**The identity gate checks before its proof render.** A first-use ceremony
runs this guard, with the render site's other capacity checks, for the whole
request before it writes its `RETESTING` row, priced for the slab path it would
prove: the DiT counts as resident only if the record tracks a load or
render dispatch for it and nothing dropped every rank's models since,
under `auto` and an explicit preset alike. A loader node that left its load
to the ceremony loaded nothing, so that DiT is charged. A request that cannot fit gets no proof render. The ceremony records one
INCONCLUSIVE capacity row (or says it could not, when the gate ledger is not
writable) and takes no lever, the driver log carries one
`identity gate skipped` line with this refusal, the render runs on stock
residency, and the next request of the combination checks again. Each proof
render then meets the guard once more, after the one before it filled the
actors' caches, and the release above answers that case.

**Calibration and limits:** the estimate charges each rank a fixed 11.0 GiB
floor, 129,024 bytes per sharded row and 73,728 bytes per replicated row.
Constants and derivation are in `src/dgx_monarch/h3_calibration.py`
(`H3_ACTIVATION_FLOOR_BYTES`, `H3_SHARDED_ROW_BYTES` and
`H3_REPLICATED_ROW_BYTES`); measured cases are in
[VALIDATION](VALIDATION.md#h3-capacity). Calibration admits five shapes that
completed on this hardware: 1344x768x124 bf16 as one rank on the head beside
the driver, the shape the 2026-08-05 kill once made a must-refuse point; the
same shape on world-2 Ulysses; its single-rank int8-convrot control; and the
1344x768x362 clip on the pair and as one rank on the sibling alone. The
closest clears by 6.5 GiB at the 5 GiB reserve. The charge stays above what
each measured render used, Config A's about 4 GiB on the 2026-08-05 reference
run among them, which holds the floor up. On one Spark at the 2026-10-29
reading the 1344x768x362 cell is now admitted with 36.7 GiB to spare; the
2026-10-29 fit refused it, 11.2 GiB short. On 2026-10-31 it rendered on one
Spark in both layouts with both driver preflights on.

For 1344x768x124 bf16 at world 2 under `auto`, the pending estimate is
77.6 GiB, requiring about 82.6 GiB MemAvailable with the default floor, or
more with a larger `uma_reserve_gb`. The 92.2 GiB pending-memory example is
derived from idle memory minus encoder/VAEs, not directly measured. An explicit
`uly2` preset uses the already-resident calculation; select it or free memory
if the pending estimate refuses. These examples do not establish a universal
peak-memory limit.

**Per-rank division.** The divisor is the mesh world, and for this family that
is exact: the sharded runtime requires world equal to dp x ulysses x ring x cfg,
and H3 refuses `cfg > 1` and `dp > 1` before dispatch ([#48](#48-minimax-h3-refuses-cfg2-dp2-and-single-at-world-2)), so every H3 render
that dispatches has ulysses x ring equal to world. Weights are never divided,
because Ulysses replicates the checkpoint on every rank, and the replicated
staging is charged for the full packed total on every rank at any degree.

**Warm re-renders and residency.** The weight term is credited, not charged,
when the driver's residency record tracks this checkpoint in the main model's
slot (from a loader node's eager load, a BasicScheduler's sigmas, the identity
gate's no-render path, or a render's dispatch, still in flight or returned).
The same rule
holds under `auto` and an explicit preset. A loader node that left its load to
the identity gate's ceremony loaded nothing, so its DiT is charged, and a
check that clears a pending load credits nothing either: only the load does.
The record is read once, before the first check, and each check and its
re-check after a rescue read the same answer. A pending stock `weight_dtype`
cast charges the estimated copy beside the activation rows. The host copy
is charged separately during placement. Where the loader cannot price a
cast, the activation check still runs. These doors, through
which every rank's models go, empty the record: a successful recycle, an
eviction that retires the fleet, a fleet the driver marks defunct and a new
fleet in place of a retired one, a Worker restart, a configuration change, a
topology change or the rollback of a failed setup, a worker-policy change that
unloads every resident (`compile_dit`, `family_adapter` (`family_override`),
`shared_act_scale`, `fp8_matrix_mult`), a residency change (`slab_weights`,
`lora_low_rss`) on which a Worker reports a dropped model (its reply names the
slot), a Clear VRAM node at `hard`, the capacity rescue's slot drop, an
identity ceremony's clean reload and the gate's other unloads. ComfyUI's
cached loader node does not run again after any of them, so the re-queue is
charged until a load or dispatch records the checkpoint again. A render
that failed or was abandoned after its dispatch leaves the slot in doubt: the
Workers may hold the old file, the new one or nothing. An unload that raised
(a Clear VRAM node at `hard`, the rescue's slot drop or one of the gate's
unloads) leaves it in doubt too, since a Worker can drop its models and then
fail, and a call that was never sent dropped nothing. The next check asks
the Workers on the driver's box once for their status and credits the file
only if every one confirms it in the requested slot with matching loader
options and its weights still on the device. Where none
answers, the weights are charged in full and the refusal says why, and a Clear
VRAM node at `recycle`, which stops the Worker processes and so needs no
answer from them, makes the next queue read what they held as free memory.
A render's own setup can open one of these doors after the render was priced
(a route change under `auto`, a policy change, the reset of a wedged fleet).
The render is then priced once more before it is sent, so this refusal can
come after the log's `render topology:` line, with the DiT charged.
The gate's capacity check before a ceremony reads the same record.

**The loader-node half.** The loader node's settled window also charges the
render the graph declares ([#52](#52-driver-side-footprint-preflight-refused-a-render)), so a 61.7 GiB eager load is refused before it
happens when the render behind it cannot then run. The graph shows only video
and audio rows: text, keyframe and reference rows do not exist until their
nodes run. That under-count errs toward admitting, and the render site catches
what the loader site misses when those rows are available. It reads the
conditioning from the KSampler request or the Sampler Custom guider.
p-h3-image's conditioning node (`PH3ImageConditioning`) is one of the graph's
canvases: one frame and the two audio latents it spans, 8,285 rows at the
template's 2912x2912, read at 2912 on a side the node leaves at 0 or takes
from a link, as the MiniMax-H3-Image read takes 2048.

**Escape hatch.** `DGXM_DISABLE_ACTIVATION_PREFLIGHT=1` on the driver. It is the
same variable [#47](#47-wan-scailscail-2-render-refused-activation-footprint-preflight) documents, because a kill switch belongs to its guard and this
site raises under the same guard id: a separate variable would leave an
operator who set the documented one still meeting an activation preflight. The
driver logs a WARNING once per process when it is set; grep for that line after
an incident.

| site | `DGXM_DISABLE_ACTIVATION_PREFLIGHT` | `DGXM_DISABLE_DRIVER_PREFLIGHT` |
|---|---|---|
| render-site H3 activation guard | stands down, WARNING logged once | no effect |
| loader-site activation fold | term drops to 0 | term drops to 0 |
| render-site driver footprint ([#52](#52-driver-side-footprint-preflight-refused-a-render)) | no effect | stands down |
| SCAIL activation preflight ([#47](#47-wan-scailscail-2-render-refused-activation-footprint-preflight)) | stands down | no effect |
| Fleet wave on the driver host | removes the sample estimate | removes the load estimate |
| render-memory preflight, every other family on unified memory ([#79](#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency)) | stands down | no effect |

**Fleet cannot start this wave.** On a unified-memory host, each local job
can load a full model and sample independently. One job's load can overlap
another's busiest sample. Reduce simultaneous jobs on that host, lower the
resolution or frame count, or free the stated number of bytes. The driver
checks only the jobs assigned to this host in the current wave. A shorter
last wave can therefore need less memory. A missing local price reply
means the Worker could not confirm the request. Check Worker health before
retrying. Neither switch above changes the Worker's own checks.

The loader row is the one asymmetry. There the activation bytes are a term
inside the driver footprint estimate, so that site's own switch must remove
them, and this guard's switch must too, or an operator who turned the guard off
would still meet its charge one node earlier.

**No panel card.** No consent can change this verdict: residency decides when
weight bytes appear, not how many activation bytes a shape needs.

**Negative calls.** The render estimate considers both positive entries and
negative entries that may run. With ordinary CFG at 1.0 this includes a
named KSampler's `_cfg_pp` choices and recognized stock operations in
Sampler Custom that keep the negative pass, including alternative Euler.
The estimate also includes negatives for unknown Custom operations.
A time-limited negative can set the estimated peak even if it runs only
once or the schedule skips it. The driver can undercount unreadable
conditioning. If it cannot resolve the latent grid, this guard makes no
estimate.

For [ring padding](#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)
the driver needs an exact count for a whole entry that runs at every step.
Time-limited entries and H3 video context windows still need the Worker
check. The H3 video deadline also counts only whole entries for its
per-step call allowance, with a minimum of one call.

## 57. Console repeats "Future.get() called from within an active event loop"

**Symptom:** the ComfyUI console carries `[WARNING] [actor=<root>] Future.get()
called from within an active event loop` through cluster bring-up, topology
selection, the identity gate and the render itself, roughly ten times per
render cycle. Renders complete, latents match across ranks, the gate passes and
`dgxm doctor` is clean. The line does not appear on torchmonarch 0.5.0.

**Cause:** torchmonarch 0.6.0 forwards that WARNING to its tracing chain on
every `Future.get` made while an asyncio loop is running on the calling thread,
and ComfyUI executes nodes on such a loop. The dgx-monarch releases that print
it make that blocking call on the loop at four driver-side sites: the attach
initialization wait, the partial bring-up rollback stop, the setup rollback
group teardown, and the one dispatch function that every load, sigma
computation, gate leg and sample collection passes through.

**Fix:** update dgx-monarch on every host, finish or stop every other render on
these Workers, then restart the ComfyUI driver as well as the Worker services
so it imports the updated source. Current
dgx-monarch runs all four calls through the bounded scratch-thread helper it
also uses for proc stops and RDMA latent reads. A complete render cycle should
then show the line zero times.

**If it persists after an update.** The message is noise, never a failure:
never infer a distributed-math or transport problem from it. All four sites
are in the driver, so confirm the driver restarted, not only the Worker
services: the driver holds the imported module. Do not silence the message with
a warnings filter or a logging level change. It is a true statement about the
calling thread, and hiding it would also hide a new on-loop caller.

## 58. `worker status poll timed out while a render is in flight`

**What it is.** An INFO note, not a fault. The DGX Monarch sidebar polls
`GET /dgxm/telemetry` every 2.5 seconds, and the worker status call inside that
poll has a 10-second bound. A worker answers `status` on the same actor that
runs your render, so while both ranks are saturated the ping can expire. The
panel keeps its last good numbers and the next poll recovers. The render is
unaffected: `status` is not a session-scoped endpoint, so a timed-out ping
cannot dirty the setup generation, and a plain timeout is not a supervision
failure, so it cannot evict the fleet.

**What to do.** No action is needed. The note appears at most once per render,
and only when the panel has a cached snapshot.

**Warnings that need attention.** Three cases log `worker status refresh failed:
...` at WARNING instead: the same timeout with the fleet idle, any non-timeout
failure, and a timeout with no cached snapshot to fall back on. The last is
what a fleet looks like before its first successful poll, and there the panel
shows no workers at all. Check that the Worker services are up (`dgxm status`),
then run `dgxm doctor`.

One WARNING case is expected: a long model load. The note keys on the render
progress tracker, which opens at dispatch, so a ping lost while the workers
still read a checkpoint from disk logs the WARNING for the same reason a busy
render logs the note. Let the load finish before you investigate.

**`this Worker's I/O thread did not answer status ...`.** A Worker does its slow
reads (checkpoint headers, the family memo, `nvidia-smi`) on one thread of its
own, and each answer waits a stated limit there: 8 s for status, 25 s for the
capacity quote, 110 s for a file identity, each below the driver's own wait but
for two cases: the loader node's capacity question stops after 10 s, and a render
with two models waits for the file identity only what is left of the 30 s its
preflight has in all, and then refuses. A
read stuck on slow or dead storage holds that thread, so the read behind it
answers this error after its limit, and every read after that answers at once
until the stuck read returns: the answer is unknown, never a guessed figure.
A capacity quote that cannot answer reads as a rank that could not answer, and
the render refuses class C ("could not price the load: ... has held its I/O
thread"), as it refuses a rank that does not answer in time. The message names
the read that holds the thread. Check the storage that Worker reads models
from; it answers again once the read returns, and stopping the Worker never
waits on that read. An identity check that the stalled thread cuts short costs
the model nothing: it is a fault of that host, so the check records no verdict,
keeps every residency setting, and runs again on the next render. The stall
reaches a check at two calls and both end this way: the class C price
refusal above, which a render asks before the file identity, when every rank
that gave no price reported the stall itself or was a lost Worker (`failed to
answer (SupervisionError)`, for example), and the stalled thread's own error
from the file identity (`this Worker's I/O thread did not answer ...`). The
gate ledger's withdrawal row names what each Worker met: `IoThreadStalled`, or the lost
Worker's error. A price refused because a rank did not answer in time, or
failed in any other way, is not that case: the check keeps its denial, as it
does for any timeout. After two such faults in a row once a check's proof
renders began, the automatic check of that
combination rests for the session and its renders run on stock residency (FSDP
and comfy-managed residency refuse class P instead); run the Identity Gate
node once the storage answers. One stuck read is one fault, however many renders
meet it: the Worker names the read in its answer and the driver counts it once,
so the check runs again on the first render after the storage answers. A second
read that sticks is a second fault, and so is any other fault of the fleet. A
stall that names no read counts each time.

## 59. `board hotspots` says the box has no temperature sensors, or names a hot one

**Symptom A.** `dgxm doctor` prints

```
[ ok ] board hotspots: no temperature sensors on this box: nothing readable
under /sys/class/hwmon and `sensors` added none.
```

This row is information, not a fault: the box publishes no hwmon temperature,
so the thermal tripwire is inert here and cannot warn you. It is `ok` rather
than `WARN` because no action clears it and nothing points to a problem. A
stock Spark publishes its board sensors through sysfs with no package
installed. So if you see this row on a Spark, `/sys` is not readable here:
check that `/sys` is mounted and that the process can read it (a container
started with a restricted `/sys` is the usual cause).

**Symptom B.** `dgxm doctor` prints

```
[WARN] board hotspots: 1 of 16 sensors at or above 90 C: hwmon0/acpitz/temp6
91.4 C. The Spark fan curve tracks CPU load and can miss a board sensor
```

This warning requires attention. The Spark fan curve ramps on CPU load, and at least
one board sensor sits outside it: the community-identified `temp6` can reach
90 C+ with the fans idle. Check case clearance and airflow first, then whether
anything sits on or against the unit. A hot board sensor is one plausible cause
of a silent hard power-off (the Spark failure catalog below: PD-stuck state and
its hard power-off signature), so do not leave it running hot while you
investigate.

**Symptom C.** The row ends with a count it could not read:

```
[ ok ] board hotspots: 15 sensors via sysfs hwmon (1 unreadable), hottest ...
```

One `temp*_input` errored or held a non-number, or a whole chip directory would
not list. The count makes a sensor that goes dark visible instead of only
shrinking the total. It is `ok`, not `WARN`, because the usual causes never
clear: an mlx5 module bay with no transceiver in it errors on every read, and
so does the `mt7925_phy0` wifi sensor on a Spark with the radio down. Find the
culprit by reading each file yourself and watching which one fails:

```bash
for f in /sys/class/hwmon/hwmon*/temp*_input; do echo "$f $(cat $f)"; done
```

Act on it only if the sensor that went dark is one you rely on. A previously
working sensor that becomes unreadable warrants investigation.

**Reading it yourself.** Each name in the row maps to a sysfs file:
`hwmon0/acpitz/temp6` is `/sys/class/hwmon/hwmon0/temp6_input`, in
millidegrees:

```bash
cat /sys/class/hwmon/hwmon0/temp6_input      # 91400 -> 91.4 C
```

A sensor with a `temp*_label` file shows its label instead of the file stem, so
`hwmon1/nvme/Composite` is whichever `tempN_input` in `hwmon1` has
`tempN_label` = `Composite`.

**No package is needed.** The check reads sysfs directly. `lm-sensors` is
optional: doctor runs `sensors -u`, its machine format, only when sysfs
publishes no temperature at all.

## 60. Which teardown absorption still fires: the `dgxm-absorb-fire` soak

**What you see:** INFO lines tagged `dgxm-absorb-fire` record teardown
classification. They do not themselves suppress faults.

**How to use them:** count sites and actual absorptions separately with the
commands below. torchmonarch 0.5.0 produced transport faults on every stop;
0.6.0 did not in a clean loopback test. That did not justify removal: the
two-host soak still exercised the correlated and grace-window paths.
[VALIDATION.md](VALIDATION.md#lifecycle) records the evidence required before
removing a path.

The fault hook and the supervision path share one list of stop reasons, so a
deliberate recycle, a client detach, a failed-setup rollback and a partial
bring-up rollback each write the same `reason-marked` line wherever the fault is
handled. A typed `SupervisionError` that carries a stop reason writes it too:
the reason check runs after the type check, not inside the string fallback.

**The soak grep** counts lines per site (`$DRIVER_LOG` is wherever the driver's
console output is captured):

```bash
grep -o "dgxm-absorb-fire site=[a-z-]*" "$DRIVER_LOG" | sort | uniq -c | sort -rn
```

With the marker or branch that fired, not only the site:

```bash
grep -o "dgxm-absorb-fire site=[a-z-]* detail='[^']*'" "$DRIVER_LOG" | sort | uniq -c | sort -rn
```

| site | what fired | how to read it |
|---|---|---|
| `reason-marked` | a fault carried an explicit stop reason, one line per marker; `detail` is the marker | the unconditional path. The first two-box soak never saw it: no fault carried a stop reason, so an empty count does not mean the counters are dead |
| `fault-marker` | reasonless fault text matched a transport marker, one line per marker | a marker with zero lines across a whole soak is dead vocabulary in this wheel's taxonomy |
| `in-flight` | the classifier matched the fault to a deliberate stop still in flight | |
| `grace-window` | the classifier matched the fault to the post-stop grace window | a straggler arrived after the stop was confirmed |
| `token-authority` | a teardown token was checked against its time bound; `detail='granted'` or `detail='expired'` | `expired` means the bound refused a stale token and the fault stayed visible: the guard working, not failing |
| `string-fallback` | the supervision string net matched where the `SupervisionError` type check did not; `detail` is the string | usually a fault shape the type check misses, which is a reason to widen the typed check, not the strings. Rule out the other cause first: the typed check also yields when the wheel stops exporting `SupervisionError` from the audited import path, and then every line here is a moved import, not a taxonomy gap |

**No line here is an absorption.** Each site reports what a classifier saw, and two
later rules can still discard that answer. Visibility wins when another mesh is live or
a creation is in progress, so a `fault-marker` line fires and the fault still surfaces
as ERROR. `in-flight` and `grace-window` fire inside `is_deliberate_teardown_fault`, and
the fault hook re-reads the teardown state version after classification
(`src/dgx_monarch/mesh_helpers.py`, the condition that requires `absorb` and an
unchanged `teardown_state_version()`): a teardown transition in between discards the
verdict after the line is written. Site counts are an upper bound. Count real
absorptions from the surfaces that perform them:

```bash
grep -c "teardown notice (deliberate)" "$DRIVER_LOG"    # the fault hook
grep -c "stray in-flight call absorbed" "$DRIVER_LOG"   # the supervision path
```

Sites also count lines, not faults. `reason-marked` and `fault-marker` write one line
per matching marker, so one fault that carries two markers writes two.
`token-authority` writes one line each time a present token is checked: the fault hook
checks every mesh that holds a token for each reasonless fault, and checks one again
while its state changes mid-read; the supervision path can check its own mesh several
times for one failure, or not at all. Divide before you compare a site count with a
count of faults.

**An empty log** is a result, not a failure: under this pin, on this fabric, with this
traffic, the correlated path never fired. Record the soak window and the workload
beside the empty count; a later prune rests on that evidence.

## 61. The first render took minutes and the next one took seconds

**Symptom:** a render that should take about 45 s took about 250 s, and the
progress bar gave no reason. The identical render right after was about 5x
faster.

**Cause:** the first render of a new model+stack combination pays three
one-time stages before your render samples: NCCL bring-up, a cold NVMe weight
load, and the identity gate's 2-4 short test renders. With an explicit topology
the UNET loader leaves the load to the gate's first test render when the gate
will run, so the file loads once; before 1.5 the loader placed it, the gate
dropped it, and the first test render loaded it again. A graph with a
Basic Scheduler (DGX Monarch) still loads it at least twice: the scheduler loads
the model to compute its sigmas before the gate runs. A Krea 2 or FLUX.2 file
that the loader placed on slab residency loads a third time, because the
scheduler runs on stock residency until a PASS or an accepted capacity rescue
covers the combination. The callout at the top of this file says what makes a
combination new. Every release invalidates earlier PASS results, so the first
render after an upgrade repeats the gate. Since 1.5 a graph with no LoRA stack
whose model takes no slab residency pays no test render: the gate has nothing
to compare there, so it loads the file, asks the Workers what they hold,
records that and starts your render
([#66](#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)). Through 1.4 it
paid two, at your own shape: 585.8 s on a pair for a MiniMax H3 still guide at
896x1152 and 362 frames.

**What you should see.** The driver reports these stages in the ComfyUI window,
not only in the console. Toasts appear beside the canvas for a deferred NCCL
bring-up, a deferred cold load, the gate start and the gate verdict, and the
gate's toast stays up for the whole check. Every phase, the test renders
included, reaches the DGX Monarch sidebar's event tail as a `notice` row,
`dgxm top`'s event ticker (its graphs mark gate and load events `G` and `L`)
and the driver log. The closing line names the verdict, the seconds the gate
cost and the number of test renders it took:

    auto-gate: identity gate PASS on topology auto in 61.4s over 3 proof renders. Your render
    starts now and is the only cost left; the next render of this combination
    skips the gate and the cold load

On a family that takes slab residency (Krea 2, Flux 2), the gate's last test render loads the model on stock residency to compare. After a PASS, when every rank holds that one model whole, the Workers drop that copy with their own unload, which copies nothing to the host, and the driver logs `identity gate PASS for <model>: its last proof render loaded the model on stock residency to compare; that copy is dropped, so the next render loads the slab residency the gate proved`. Nothing loads until your render asks, so the render after a PASS pays one fresh slab load and then runs on the residency the gate proved. A copy a rank holds only in part, or beside a second model, stays (the log says `that copy stays`), because its drop would copy weights to the host; each Worker then logs `adopt resident ... (stock residency held across slab policy False -> auto)` and slab residency engages at the next fresh load of that file. After INCONCLUSIVE or FAIL the stock copy stays, since stock is what those renders get.

On a graph with nothing to compare the gate's toast closes after the load with:

    auto-gate: the identity gate ran no proof render: this graph has no LoRA
    stack and the Workers hold its model without slab residency, so there is
    nothing to compare. INCONCLUSIVE (nothing to gate) is recorded; your
    render runs on stock residency and starts now, and later renders of this
    combination skip the gate

**A verdict other than PASS denies optimized residency.** FAIL, INCONCLUSIVE or
ERROR means the gate could not verify the optimized residency paths (slab
weights, low-RSS LoRAs), so the driver either runs your render on stock
residency or, under FSDP, refuses it. That toast is styled as a warning and
names the verdict; the driver log above it carries the reason. Entry 35 covers
an `ERROR`/`INCONCLUSIVE` verdict after a prior PASS.

**It denies that combination, not your session.** The ERROR line names the
model file and the combination key whose optimizations were disabled. The next
combination you render through the same graph starts from the settings the
graph asked for and pays for its own check, so a sweep whose first cell ends
unverified does not measure stock for every cell after it. Three exceptions.
The combination whose check did not pass keeps its residency settings off until you
restart ComfyUI, also after an Identity Gate PASS in the same session; its first
render after the restart runs the check again, but for a measured FAIL.
A measured FAIL is written to the ledger and carried into every later
session for those bytes
([#35](#35-identity-gate-reports-errorinconclusive-after-a-prior-pass)), but
only that combination's renders read it: other checkpoints on the same Init
node keep the `lora_low_rss` and `slab_weights` settings the graph asked for.
A FAIL does turn `comfy_managed` off for the whole Init node
([#67](#67-what-auto_gateoff-costs-and-what-it-does-not)). And a check that a measured class-K guard stopped,
or that ran no test render because the request cannot fit, disables no residency setting;
[#66](#66-the-gate-says-inconclusive-on-a-graph-with-no-lora) has that line and
what to do about it.

**If you see no toasts:** the notices use the same websocket channel as
cluster-fault toasts, so a browser that never shows either has not loaded
`web/js/dgx_monarch.js` (hard-refresh the tab, and check `WEB_DIRECTORY` is
served). The driver log and the `events` array of `/dgxm/telemetry` carry every
notice whatever the browser does, so a headless driver loses only the toast.

**A dual-model render proves both of its models.** The Ideogram 4 graph's
first render runs the check over the dual render itself: both models from a
fresh load, a swap cycle on each one that carries a LoRA stack, and the same
renders compared bit for bit. Its verdict covers only that pair of models, so a
PASS for the conditional model alone never grants the dual render, and the
dual PASS never grants a render of either model alone. A FAIL recorded for the
pair, or for either model alone, turns slab and low-RSS residency off
for the dual render, and the log names which key failed. Two placements cannot
run the check. On cfg2 each rank holds one of the two models and cannot cycle
the other, so the render runs on stock residency and the log says why. On a
`*+fsdp` preset the clean-reload proof reloads one model, so under
`auto_gate=first_use` the render refuses with `automatic FSDP execution is
unavailable for a dual-model request`; `auto_gate=off` runs it under FSDP with
slab and low-RSS residency off. With `auto_gate=off` on any topology a
dual-model render keeps stock residency
([#67](#67-what-auto_gateoff-costs-and-what-it-does-not), item 4).

**Do not restart a healthy job during the test renders.** Killing the queue
during the check makes the next attempt pay the same cost again.
A render that meets another render's check waits up to 1800 s for it. Set
`DGXM_AUTO_GATE_WAIT` in ComfyUI's environment to another number of seconds, 0
or more, to change that; a value that is not such a number logs a WARNING and
reads as 1800.

## 62. Comfy-managed residency: what the `comfy_managed` widget does, and everything it refuses

`comfy_managed` starts ComfyUI DynamicVRAM (comfy-aimdo) in every actor to
place and page DiT weights. It is opt-in, off by default, has no `auto`, and
is not enabled by `slab_weights`.

It is experimental, LoRA-less, and lacks a sustained multi-prompt soak. Use
slab for LoRAs or LLM co-residency. Hard Clear VRAM emptied model stores and
ComfyUI's cache in two small Chroma FP8-mixed tests, and reloading reproduced
the first output exactly, but actor RSS stayed about 8.6 GiB versus a 1.2 GiB
baseline (stock retained about 8.4 GiB too). Use **Reset attached mesh** to
retire the actors and release retained process memory; persistent Worker
services stay available.
See [Memory calibration](VALIDATION.md#memory-calibration) for scope.

### The two things it forces, and the one it leaves alone

| lever | forced to | why |
|---|---|---|
| `lora_low_rss` | off | The low-RSS lazy un-bake replays comfy's full-load bake protocol, and comfy's `ModelPatcherDynamic` overrides the patch, unpatch, load and backup methods that protocol depends on. dgx-monarch keeps comfy's memory manager out of every LoRA swap path, because on this hardware it once wrote a sentinel over a real weight mid-load (docs/VALIDATION.md, LoRA original-weight backup test), so under this residency the swap path does not run at all. |
| `slab_weights` | off | Slab requires `lora_low_rss`, and a slab tensor is a raw host mapping aimdo's own allocator knows nothing about. |
| `disable_pinned_memory` | nothing, the host's configuration governs | This residency owns placement, not pinning. On unified memory the worker's configuration turns pinning off, and that is what makes DynamicVRAM zero-copy: with no pinned budget ComfyUI builds its staging buffer with no capacity and weights page straight out of the checkpoint mapping. A pinned budget sizes that buffer at twice the model and fills it with a second copy of every weight in the same pool the device computes from, measured at 2.3x the checkpoint. An operator who sets `disable_pinned_memory = false` still gets it, and the capacity check charges the copy. |

The Init node refuses `comfy_managed=on` beside an explicit `slab_weights=on`
or `lora_low_rss=on` rather than silently overruling you, and `cluster.toml`
gets the same two rules from the schema.

### The eight render-time refusals, by first line

Match the error against this list. All eight are class P: they carry
the bare `[dgxm:P]` tag, no guard, no card, and no consent clears them, because
inside a running process there is no bypass. Each names the working
alternative, and none of them loads, bakes or quarantines anything.

**Turning it off.** Two places can turn this residency on: the Init node's
widget, and `comfy_managed = true` under `[worker_args]` in `cluster.toml`. The
widget off does not undo the file, because Init writes the key only when the
widget is on. So turn the widget off, remove the key from `cluster.toml` if it
is there, and use **Reset attached mesh**. `dgxm restart`, once every other
render on these Workers is finished or stopped, is needed only when that reset
cannot confirm teardown.

1. **`comfy-managed residency is on for this worker and this render carries N LoRA(s)`**
   Turn it off, as above, for graphs that use LoRAs, or render the graph
   without a stack. Nothing was loaded and nothing was quarantined: the refusal
   fires before the load.
2. **`comfy-managed residency is on for this worker and FSDP is active for this render`**
   FSDP reshards weights into DTensors after the load while DynamicVRAM pages
   the same weights independently on every rank. The combination is untested. Turn it off, as above, for FSDP topologies, or pick a topology without FSDP. The driver also raises this sentence at the loader node, above the footprint card, whenever the preset carries `fsdp` and this residency is on. The worker's copy needs a `load_model`
   call, so without the driver's copy a large artifact would meet a capacity
   card offering slab residency, which this residency cannot use. Both sites raise
   the same string.
3. **`comfy-managed residency and the RDMA latent return cannot run in the same worker`**
   Both register host memory with the CUDA driver, and that collision has never
   been measured. `rdma_latent_return` is off by default (docs/DESIGN.md
   section 5.6), so you only see this if you turned it on.
4. **`Fleet cannot run the identity ceremony itself`**
   A Fleet call has no way to prove a new combination and no way to turn a
   bootstrap policy off for one call, so it refuses. Render the combination
   once through a normal single-model DGX Monarch KSampler on a topology
   resolving without FSDP so the check can prove it, then Fleet takes the exact
   PASS; or turn it off, as above.
5. **`comfy_managed is a bootstrap policy and this worker process already started with it ...`**
   You changed the widget on a live actor. Use the panel's **Reset attached
   mesh** button and queue the render again. Only if the mesh reset cannot
   confirm actor teardown, finish or stop every other render on these Workers
   and restart the persistent Worker service.
6. **`comfy-managed residency is on for this worker and the driver could not authorize this render's residency`**
   Two graphs land here. One is a combination with no exact PASS for the
   comfy-managed capability context. The other is a **dual-model** render: under
   this residency a graph that dispatches a second, unconditional model is
   always stamped stock, because no comfy-managed check covers two models. Dual-model families are
   therefore out of scope for this residency in this release; turn it off, as
   above, to run them.
7. **`comfy-managed residency is on for this worker and the first-use identity ceremony for this combination cannot prove it`**
   The check's own proof render meets a class-K guard, and a check
   renders without accuracy waivers deliberately, so the waiver that clears that
   guard on an ordinary render does not clear it inside the check and the
   check can never reach PASS here. The message names the guard. What
   works: grant that guard's waiver from the panel, or headless from the
   variable the message names, because the card the check raised expires
   after half an hour and this class-P refusal carries no panel sentence of its
   own. Then set the Init node's `auto_gate` widget to off for this graph, and
   every render is stamped rendered-under-waiver; [#67](#67-what-auto_gateoff-costs-and-what-it-does-not) says what
   `auto_gate=off` costs. Or turn it off, as above. If reset cannot confirm
   actor cleanup, follow its recovery message before retrying.

   The first render of such a combination in a ComfyUI session meets the
   class-K refusal itself, with its one-click card, rather than either class-P
   sentence: the check runs, its proof render refuses, and that refusal
   answers the render instead of a forced-stock fallback. The known shape is a
   chroma nvfp4 checkpoint on a sharded topology, whose
   `shard_quant_scale:chroma` guard is [#95](#95-a-sharded-nvfp4-render-refuses-with-a-waiver-card-about-activation-scales).

   A render that dispatches a second, unconditional model reads refusal 6
   instead, even when an earlier check for the same checkpoint stopped on a
   class-K guard: that render is stamped stock because of the second model, and
   `auto_gate` off does not change that, so refusal 6 names the cause and the
   one setting that works.
8. **`faults of the Worker fleet cut the automatic identity check of <model> short`**
   A fault of the Worker fleet, such as a lost Worker, stopped this combination's
   first-use check after its proof renders had begun, twice in a row in this
   ComfyUI session. So the session checks it no more, no PASS stands for it, and
   this residency has no stock residency to fall back to. What works: run the
   Identity Gate node on this graph to try the check again, or turn it off, as
   above.

There is also one capacity refusal on this path, class C under the usual
`stock_load_preflight` guard and
[#53](#53-a-render-failed-and-the-panel-is-asking-for-one-click):
**`comfy-managed residency cannot load <model> here`**, which the driver opens
with the box that refused ("On the sibling, ..."). See "The capacity wall it
keeps" below.

### The five bring-up refusals, by first line

These fire while the worker is starting, before anything is loaded, so you
meet them on a first bring-up rather than on a render. They are class P too.
The first four share this remedy: *turn the Init node's `comfy_managed` widget
off, remove `comfy_managed` from `cluster.toml` if it is there, and reset the
attached mesh, which gives this box its ordinary stock or slab residency back.*

1. **`comfy-managed residency was requested but comfy-aimdo is not installed`**
   The worker's Python environment has no `comfy_aimdo` package. Install it
   into the same environment the workers run from, on every host.
2. **`comfy-managed residency was requested but comfy_aimdo.control.init()`**
   ` could not load aimdo.so on this host.` The package is importable but its
   native library is not loadable here (wrong architecture, missing build).
3. **`comfy-managed residency was requested but this host does not meet`**
   ` ComfyUI's own DynamicVRAM requirements (an NVIDIA GPU, torch 2.8 or newer).`
   This is stock ComfyUI's own gate, restated, not an extra rule.
4. **`comfy-managed residency was requested but`**
   ` comfy_aimdo.control.init_devices() reported no working install for device N.`
   aimdo loaded but could not install its patches for this worker's device.
5. **`comfy-managed residency was requested and this worker process already tried`**
   ` to bring ComfyUI's DynamicVRAM up and failed; ...` One of the four above
   already fired in this process. It cannot be retried in place, because comfy
   is imported by then and its patcher was never rebound, so every later render
   and every policy push into this actor refuses until you reset the Attached
   mesh. Look further back in the same worker's log for the first refusal: that
   one says what went wrong.

### A render that stopped inside its first step

**What happened before 1.5.** A render with `comfy_managed` on could stop for
good inside its first step, on a roomy box as well as a tight one. The
Worker's GPU figure stopped rising, the GPU sat idle, and the Worker no longer
answered status. Memory had no part in it. After its budget the stall guard
ended the render in words
([#86](#86-a-render-error-says-the-fleet-stalled-or-a-worker-refuses-with-a-poisoned-cuda-context)),
and the next render brought the Workers back by itself. In the tests of
2026-11-12 and 13, six of twelve such renders stopped while status was being
polled, and none of six did with every status poller stopped.

**Why.** ComfyUI's dynamic loader (comfy-aimdo) hands each of its log
lines to a Python callback, and its own log level starts at "everything".
ComfyUI's process lowers it to INFO at start; a Worker left it alone. So once
the loader's hooks were in, every device allocation and free called Python,
from inside the call torch makes while it holds its allocator lock. A call
into Python needs the interpreter lock. The Worker's status read asks torch
for its allocated and reserved figures, which takes the same allocator lock
without giving up the interpreter lock. When the two met, the GPU thread held
the allocator lock and waited for the interpreter lock, and the status read
held the interpreter lock and waited for the allocator lock. Neither could
ever go on. The panel, `dgxm top` and any scraper ask for status every few
seconds, so a first step of 45 s met one often.

**What 1.5 does.**

- The Worker sets the loader's log level to INFO, as ComfyUI does, before the
  loader's hooks go in. The per-allocation lines are dropped inside the
  library and never call Python. The loader's warnings and errors still reach
  the Worker's log. The Worker reads the level back from the library after
  the hooks are in, and its bring-up line ends with
  `native log level INFO (read back as 4)`.
- A status read touches the device only while the Worker's GPU thread is
  free. While a load or a sample runs, status answers at once with the
  figures it last read, marked `"stale": true` with `age_s`, their age in
  seconds. If none were read yet, `vram` is `null` and `note` says why. The
  rest of the reply is live either way.

A stale mark means a busy Worker, never a dead one. The panel and `dgxm top`
keep showing the Worker with its last figures, and the FSDP reload price
credits nothing from a stale figure. On hardware (dev `45e07cc`,
2026-11-13), twelve of twelve such renders ran on fresh Workers with status
asked once a second, where the same polling stopped three of six before
1.5's change, and one ran on a pair; every Worker read the level back as
INFO, no status ask timed out, and 88 of 1672 answers came back stale with
their age ([VALIDATION](VALIDATION.md#proof-block-45e07cc)).

**What is still the loader's to change.** The root is a Python callback run
under torch's allocator lock. With the level at INFO the loader can still do
that in two places: an error line from inside a hook, on a failure path, and
its page-out callback when it evicts pages to make room. ComfyUI hands it
that callback only for a model it marks writable, and among the shipped
families that is Qwen Image 2.1. Neither can meet a status read any more.

One route stays open, possible by mechanism and seen in no record. Python's
garbage collector, or a finalizer, can free a device tensor on the Worker's
event-loop thread while that thread holds the interpreter lock, and the free
takes torch's allocator lock. If the GPU thread is at that moment inside one
of the two calls above, the two wait on each other as before. Before 1.5
every device allocation opened that window; now only an error line or Qwen
Image 2.1's page-out under a memory deficit does. The stall guard ends such
a render in words and the next one recovers.

The driver's ComfyUI is safe at its default log level, which is INFO. Do not
start it with `--verbose DEBUG` while DynamicVRAM is on: that level lets the
loader's budget lines call Python from inside the same hooks, and ComfyUI's
own `/system_stats` route reads torch's figures on another thread.

**If a render still ends this way.** The error reads `render stalled: the
fleet reported no progress` with `comfy_managed` on and memory to spare.
Queue the render again (the Workers come back by themselves), or turn this
residency off for that graph, and report it with the Worker's log
([#4](#4-supervisionerror--process-exited-with-non-zero-code)).

### Why a change needs an Attached mesh reset

Changing this policy requires **Reset attached mesh**. It patches the loaded
CUDA driver and rebinds `CoreModelPatcher` process-wide; neither can be undone
in a live actor. `disable_custom_nodes` has the same bootstrap restriction.
A persisted FAIL that turns off comfy-managed residency on the graph therefore
hits refusal 5 on an existing actor. Reset before retrying.

### What the first render costs

Enabling the widget adds `comfy_managed: true` to the capability context and
requires a new identity check. Turning it off returns to the original context
and its PASS without re-proving it.

In `cluster.toml`, **omit the key when off; never write
`comfy_managed = false`**. The merged worker-args dictionary is part of every
capability context, so either explicit value changes it and requires fresh
proof. Init writes the key only when on; quarantine changes it only on a graph
that already carried it.

### What the ceremony does and does not prove

The two test renders check consistency across ranks within comfy-managed
residency. They do not compare against classic residency: switching managers
requires fresh actors, so a same-seed, same-graph comparison must cross a reset.
VALIDATION.md records output equal to classic residency for one LTX 2.5 export
at world 1 ([record](VALIDATION.md#memory-calibration)) and, at world 2, for
one step of the step-distilled FLUX.3 Klein BF16 file on `uly2`
([record](VALIDATION.md#evidence-flux-3-klein)). MOSS-Image SFT renders came
out identical after each change of the setting
([record](VALIDATION.md#evidence-moss-image-sft)). It compares no other family
or file.

No slab or cross-residency leg runs. A class-K guard cannot be waived inside
proof, so such a combination cannot pass; see refusal 7 and
[#84](#84-a-sol-attn-render-refuses-with-a-waiver-card-or-stalls-on-its-first-call).

### The capacity wall it keeps

The estimate is `file size + 5 GiB`, or `2.3 * file size + 5 GiB` with a
pinned budget. It includes no legacy load arena and never charges less than
the file. The measured 61.7 GiB artifact used an 86.3 GiB working set with
28.4 GiB MemAvailable remaining; lazy placement did not reduce it below file
size. Slab is forced off, so this path cannot offer slab rescue. The refusal
says how much more free memory the load needs and the largest file that would
fit. It names slab residency only with a pinned budget, where slab's one copy
of the file fits and the two copies do not; without one the two prices are the
same. It prices that copy over the 5 GiB floor, so with a larger
`uma_reserve_gb` the slab check can still refuse.

On UMA, DynamicVRAM sees host available memory divided by the number of GPU
workers on that host, rather than stock `torch.cuda.mem_get_info`. Placement
can therefore differ from stock. The dynamic loader prints no lowvram and no
partial-load line. Its own line, `Model ... prepared for dynamic VRAM loading.
NMB Staged.`, says what it staged, not what is on the device, and a weight that
finds no room is copied again at each use without a line. So when memory is
tight, watch the step time, MemAvailable, and `N models unloaded.` on any rank.

The worker reserves only the 5 GiB floor. A larger `uma_reserve_gb` is enforced
only by driver-side checks on the driver host, and only for the families
[#52](#52-driver-side-footprint-preflight-refused-a-render) lists: `minimax_h3`,
`minimax_h3_image`, `ltx` and `moss_image`. Other families and hosts have just
the floor. Watch `dgxm top` and MemAvailable on the
first large load: UMA exhaustion can stall the host without a catchable CUDA
OOM ([#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc), "The Spark failure
catalog" below).

### How to check it took

Each Worker's status carries these fields (`memory_detail` in
`actor/worker_status.py`), which the driver's telemetry repeats per rank.
`comfy_aimdo` is the version your ComfyUI's requirements installed:

    comfy_managed: true
    comfy_aimdo: 0.6.2
    aimdo_enabled: true
    weight_residency: comfy_managed
    patcher_class: ModelPatcherDynamic

Four other fields read `null` under this residency: `full_load`,
`model_loaded_weight_gib`, `lora_backup_keys` and `lora_backup_gib`, with the
two `uncond_` ones and each slot's `full_load`. ComfyUI fills them in for its
classic loader only. The dynamic loader's ledger counts the small weights it
loads ahead, and it sets no flag when a large one finds no room, so before
1.5.0 status said `full_load: true` whatever was on the device.

`dgxm status` does not print them: it shows each host's service and port, the
`mesh:` line and, when cluster.toml sets it, the FP8 matmul setting. The Worker
journal carries one line per rank:

    comfy-managed residency ACTIVE: comfy-aimdo <version>, device 0,...

Do not grep for stock ComfyUI's own "DynamicVRAM support detected and enabled"
line: that string belongs to `main.py`, which a worker never runs.

The model store's load line ends in a bracketed group that opens with
`residency=comfy_managed rung=comfy_managed`, then `priced=` or `unpriced`,
then the residency's `reason=`. The signed resident-adoption evidence
reports `cudaMalloc` for this residency deliberately: that field records the
storage backing, and this residency changes which manager places the weights, not
what backs them. Read the `weight_residency` field above for the residency,
not the evidence row.

### Related

* [#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc) covers a load that fails or takes the box down on unified memory, and the
  card that offers slab residency instead. Under this residency no card appears,
  because slab is forced off.
* [#53](#53-a-render-failed-and-the-panel-is-asking-for-one-click) covers class C capacity refusals, with and without a one-click card;
  this residency's capacity refusal carries no card.
* [#52](#52-driver-side-footprint-preflight-refused-a-render) covers the driver-side footprint preflight and `uma_reserve_gb`.

## 63. A toast at queue time says the workflow is missing DGX Monarch nodes

**Symptom:** pressing Queue pops a toast beside the canvas that names node ids
and the DGX Monarch nodes that replace them. The render starts anyway.

**Cause:** the graph is valid and runs on the driver while the cluster stays
idle. At queue time, the driver lists the changes needed for distributed
rendering. The advice neither blocks the queue nor edits the graph.

**The three advisory cases.**

* **No DGX Monarch nodes at all.** An info toast: this render is stock and
  single-box. It lists the swap for each stock node that has a cluster
  counterpart, as `#<node id> <stock class> -> <DGX Monarch node>` (eight at
  most, then a count of the rest), and it names the Init node you have to add.
  A graph with no such node gets no toast. Three nodes have no one-for-one
  replacement and are described instead: `CheckpointLoaderSimple` becomes the
  DGX Monarch diffusion-model loader plus the stock CLIP and VAE loaders;
  `LoraLoader` becomes the DGX Monarch LoRA node, which patches the model only,
  plus ComfyUI's Load LoRA (Text Encoder) for the text encoder, which stays on
  the driver; `SamplerCustom` becomes a DGX Monarch guider feeding the DGX
  Monarch custom sampler.
* **DGX Monarch nodes with no Init node.** A warning toast naming them. Init
  attaches the cluster and hands out the mesh every other node in the pack
  takes, directly or through a loader, so a graph without it is incomplete.
* **Init present, stock nodes left over.** A warning toast listing them. Those
  nodes run in the ComfyUI process while the rest of the render runs on the
  cluster, which is usually a half-finished conversion.

**What it never flags.** The CLIP and VAE loaders, text encode, latent, image
and save nodes. Those run on the driver on both paths by design, so there is
nothing to swap them for. The advisor works from a table of known
replacements, so it does not point at any other node by its id. A stock node on
the model line that is not in the table, such as `CFGOverride`, has no DGX
Monarch version. It takes a stock `MODEL`
and cannot connect to a cluster model, so it has to come out of the graph, and
the render then runs without what that node set.

**Two swaps carry a condition.** Every toast that names one of these nodes
states its condition.

* A stock `BasicScheduler` swaps for Basic Scheduler (DGX Monarch), and that
  node needs an explicit topology on the Init node: ring2, uly2 or cfg2, not
  the `auto` default. It computes the sigmas against the resident model, and
  `auto` picks the topology at the first render, after the sigmas are already
  needed, so the node refuses with a RuntimeError instead. Set the topology
  while you make the swap. On a `*+fsdp` preset with `auto_gate=first_use` it
  also needs a PASS before it can load the model, because it runs before the
  sampler that would run the check. Run Identity Gate (DGX Monarch) once for
  the model and its LoRA stack, and again after each DGX Monarch or ComfyUI
  update, or set `auto_gate=off`.
* A stock `DualModelGuider` swaps for Dual Model Guider (DGX Monarch). Its
  `model_negative` input is optional and stays open for plain CFG on one
  model. A loader on that input has to be Load Unconditional Diffusion Model
  (DGX Monarch). The toast maps every stock `UNETLoader` to Load Diffusion
  Model (DGX Monarch), which the guider refuses there. Both loaders take the
  mesh of one Init node.

**Model Sampling Discrete.** A stock `ModelSamplingDiscrete` swaps for Model
Sampling Discrete (DGX Monarch), which takes the same two widgets in the same
order, and each Worker applies ComfyUI's own node. CogVideoX needs it
([#160](#160-a-cogvideox-render-is-noise-or-refuses-for-want-of-model-sampling-discrete-dgx-monarch)).

**Model Sampling AuraFlow.** A stock `ModelSamplingAuraFlow` swaps for Model
Sampling AuraFlow (DGX Monarch), with the same two widgets.

**Skip Layer Guidance.** A stock `SkipLayerGuidanceDiTSimple` swaps for Skip
Layer Guidance (DGX Monarch), which takes the same four widgets in the same
order, so the swap keeps every value, and carries them to every Worker. The
topologies and guiders it refuses are in [#126](#126-skip-layer-guidance-dgx-monarch-refuses-on-cfg2-on-a-sequence-parallel-family-that-does-not-apply-block-replacement-or-with-a-two-checkpoint-guider).

**One toast per graph.** Each advisory appears once per driver process.
Changing the relevant nodes produces new advice; requeueing unchanged nodes
does not. The driver log and sidebar event tail retain advisories even without
a browser.

**Turning it off:** set `DGXM_GRAPH_ADVISOR` to `0`, `false`, `off` or `no`
(case and surrounding spaces do not matter). It is read per queue, so it takes
effect on the next Queue with no restart. Anything else, including an unset
variable, leaves it on.

## 64. A packed audio/video custom render dies on the last step

**Symptom:** a MiniMax H3 or LTX audio/video graph built on `RandomNoise` +
`KSamplerSelect` + Basic Scheduler (DGX Monarch) + Basic Guider (DGX Monarch) +
Sampler Custom (DGX Monarch) samples every step and then raises `custom sampler
x0 must be a Tensor, got NestedTensor`. The sample is abandoned rather than
retired, so the next render meets `LifecycleBusyError` until `dgxm restart`.
The same graph on KSampler (DGX Monarch) renders.

**Cause:** an older dgx-monarch build. ComfyUI runs the sampler on one flat
pack, and since Comfy-Org/ComfyUI#15196 it hands every callback the nested view
of `x0` back whenever the latent carries more than one modality. Older
dgx-monarch builds rebuilt the custom sampler's second output from the flat
pack alone, so the only x0 shape a packed render still gets was the one shape
they refused. The denoised output is rebuilt whether or not a node consumes it,
so leaving that slot unconnected never helped.

**Fix:** update dgx-monarch on every host, finish or stop every other render on
these Workers, then restart the driver and Worker services from the same
source. Both x0 shapes rebuild the same shape- and
dtype-matched denoised wrapper, per modality, as stock SamplerCustomAdvanced
does. Nothing about the graph or the family changes.
Related: [#36](#36-packed-audiovideo-sampling-fails-after-denoising) for the packed output contract, and [#48](#48-minimax-h3-refuses-cfg2-dp2-and-single-at-world-2) for H3's topology
refusals.

## 65. `dgxm status` and `dgxm doctor` are green and every attach still fails

**Symptom:** both diagnostics report a healthy cluster,

    192.0.2.1: worker_service=running listener=open (tcp://192.0.2.1:26600, nohup)
    192.0.2.2: worker_service=running listener=open (tcp://192.0.2.2:26600, nohup)

while every queued render raises `MeshAttachError`, or a `LifecycleBusyError`
counting abandoned samples. The driver log usually shows the identity gate
aborting on that error first and falling back to stock residency.

**Cause:** the Worker service rows are true, but they answer the wrong
question. A running process and an open listener are host facts; what refuses
the render is driver-side state on the cached mesh handle: a sample abandoned
by a render that died mid-sample, or a teardown whose outcome was lost.
Neither touches the Worker services, so no per-host probe can see them.

**Read the mesh row.** Both commands ask the driver over its telemetry route
and print what it says:

    mesh: ok (cached, 0 active leases)
    mesh: DIRTY (1 abandoned sample may still own worker-side latent backing); reset the attached mesh...
    mesh: POISONED (the driver's Monarch transport cannot be reused...); restart ComfyUI...
    mesh: idle (no attached mesh; the next render session creates one)
    mesh: busy (load_model RPC completion in flight); wait for it, nothing to fix
    mesh: no driver reachable (no mesh view)

With two fleets attached (graphs in one session that name two cluster files)
there is still one row, for the worse of the two: DIRTY before unknown, before
busy, before a fleet that is well, and the one attached last when both read
alike. The panel's Worker rows and **Reset attached mesh** act on that same
fleet since 1.5.0; before, they took the one attached first, so a Reset could
stop the healthy fleet and leave the row DIRTY. The reset's answer names the
cluster file of the fleet that stays attached. Read the row again, and reset
again if it still needs it. After `dgxm restart` both fleets attach again, each at
its own next render: a fleet is judged by the ids it dialed itself, so the first
one back does not hide the restart from the other.

`doctor` prints the same verdict in its `mesh health` row, and a DIRTY mesh is
a failure there, not a warning: the driver has already decided that the next
attach raises. One DIRTY state is the exception since 1.5.0: a stop that
timed out after a Worker's death, with or without the render's abandoned
sample. The next render checks every host and, once the old processes are
gone, replaces the fleet by itself, so the row says so ("nothing to do. The
driver checks the worker processes on the next attach ..."), `doctor` warns and `dgxm status` exits
0. After a render's own check the row also names each host's answer
(`answered alive (the head: gone, the sibling: alive)`, or `unknown` for a host
it could not read). The next render reuses that answer for 2 s, so for 2 s the
row fails as above. An older answer carries its age (`..., 46 s ago`) and the
row says that the next render checks every host again and replaces the fleet
once the old processes are gone; if a host still holds them, that render
refuses and names it. `doctor` then warns and `dgxm status` exits 0. In a
1.5.0 pre-release both failed 17 s after the sibling had resumed, on an
answer 46 s old, while the next render attached at once.
Active leases are not a fault; they are renders in flight.

**`busy` is not a fault either.** A cold first load runs for minutes and a
gate cycle longer, and the driver holds the same lifecycle latch throughout.
The row names the operation and passes `doctor`, because the reset a DIRTY
row prescribes would kill that load. Wait for it. If the named operation is
still there long past its budget, treat it as the dirty case below.

**After a lost Worker.** While the driver's cleanup stops the fleet it lost,
the row reads `busy (the stop of the previous Worker fleet in flight)`, the
render's abandoned sample included: that stop settles it, and the driver
refuses a Reset until the stop ends (about 90 s at most, and seconds once
every host shows the processes gone, [#4](#4-supervisionerror--process-exited-with-non-zero-code)).
Once the stop is confirmed the row reads `idle` until the next render replaces
the stopped fleet; `doctor` passes and `dgxm status` exits 0. Since 1.5.0;
before, both read DIRTY with a Reset remedy the driver refused, and `dgxm
status` exited 1 until the next render. A poll that met the dead fleet also held
the telemetry route for the whole stop, so both commands read the driver as
unreadable (`dgxm status` exited 75 and `doctor` only warned); that poll now
starts the stop and answers at once.

**When that cleanup could not send its stop.** A cleanup that finds the
lifecycle lock held by another transition (a setup rollback, a Gate's policy
restore) waits for it, then stops the fleet itself. So does one that meets a
native latent read which outlived its render: the read resumes the cleanup as
it ends, and the cleanup waits up to 10 s for the read's job to retire. One
refused for any other reason before it sent a stop, a read job that never
retires for instance, says so: the row names `no stop was issued`, and
**Reset attached mesh** stops the fleet. Before 1.5.0 such a cleanup left the fleet blocked with
no recorded cause, the Reset refused it, and only a ComfyUI restart cleared it.

**Fix:** follow the mesh row's remedy. An abandoned sample clears with **Reset attached
mesh** in the sidebar panel. If setup still fails after that, finish or stop
every other render on these Workers, then run `dgxm restart`. An unresolved teardown outcome asks for the same reset first;
if the reset cannot confirm the stop, take the way out that its answer names,
`dgxm restart` or a ComfyUI restart ([#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)).
Never restart one host's Worker service alone under an attached ComfyUI.

**Three rows the reset button cannot clear.** `POISONED` reports that this
driver's Monarch transport cannot be reused after a partial bring-up or a
creation failure. It is process state, not handle state, so it reads the same
with an empty cache and no reset touches it: restart ComfyUI. One `POISONED`
row lifts in the same session: a cluster bring-up that failed because a Worker
was lost, which leaves only its spawned processes unknown. Its row says the
driver cannot yet prove them gone. The next render, and **Reset attached
mesh**, ask every host whether they are gone, and when every host says so the
poison lifts and the render attaches a fresh fleet; while a host still shows
them, the refusal names it, and a ComfyUI restart clears it (since 1.5.0;
before, every such session needed a restart, and the Reset answered
`no_live_mesh`). What a host still shows may be another ComfyUI's render, which
the check cannot tell apart, nor can `dgxm status`: look at every ComfyUI that
uses these Workers, on any machine, and finish or stop its render before `dgxm
restart`, which ends them all. While another fleet is attached (one built from
another `cluster.toml` path, say), its own processes keep every host busy, so a
render cannot lift the poison: press **Reset attached mesh**, which resets that
fleet first and then asks every host afresh, and says what it did for each.
With two such fleets attached the first press resets one and names the other,
and the second press resets that one and can lift the poison. When the row
instead says a spawn may still be queued in a
host's Worker loop, wait until no other ComfyUI renders on these Workers,
restart the Worker service on that host and render again
([#69](#69-worker-bring-up-is-interrupted-during-spawn-rollback-or-client-lease-startup)).
With `auto_heal` on, the render or Reset that found it restarts every Worker
service itself, once for that bring-up, and only when every host answered gone
and every host it holds on still runs the loop the bring-up dialed; while that
restart runs, the row says the driver is restarting every Worker service. No
restart is made while a held host cannot list its loops or has no loop
recorded: the row then names each host with its own remedy. A row that still
names a running loop after an `attach_trace event=heal_restart` line in the
driver log means that restart did not clear it. When an `event=heal_refused`
line follows, no restart went ahead, because an actor runs or a host could not
be read ([#1](#self-heal-default-on)). A `DIRTY` row naming a fleet that was
created and never published is the second. The reset route reads the
published cache only, so it answers `no_live_mesh` there and changes nothing.
Start the next render instead: it drops an interrupted fleet whose stop was
confirmed, or that the driver proves gone after a Worker died, and attaches a
fresh one. While that fleet is still live, its stop is unconfirmed, or the
driver cannot tell, the render refuses with a typed error naming the restart,
because a second fleet beside processes whose stop is unknown is worse than a
stopped render. ComfyUI's exit stops the processes the driver started. If any
outlive it, finish or stop every other render on these Workers, then run `dgxm
restart`. The third is a `DIRTY` row that names a KSampler Pipeline's cleanup
after a refused quote, which failed, ended without an outcome or has not ended
in its time. The Reset refuses it as a render does. Restart ComfyUI only after
confirming the old Workers are gone
([#4](#4-supervisionerror--process-exited-with-non-zero-code)).

**Related:** [#1](#1-attach-fails-with-mesh_attach_config_timeout) and [#2](#2-every-attach-times-out-after-one-failed-attach) cover attach timeouts and a wedged Worker service, a
different failure that looks the same at first. Start there when the mesh row
is `ok` and attaches still fail. [#3](#3-next-render-hangs-at-nccl-rendezvous-after-a-crash) covers stranded procs on the NCCL
master port. `no driver reachable` means the CLI found no ComfyUI with this
pack on this box, so there is no mesh to report on yet; both commands find your
driver on whatever port and address it was launched with, not only the default
one. A ComfyUI without the pack, or another program on port 8188 or 8191,
answers that the telemetry route does not exist and is passed over. Before
1.5.0 it read as an unreadable driver, hid the healthy driver's row and made
`dgxm status` exit 75.

## 66. The gate says INCONCLUSIVE on a graph with no LoRA

**Symptom:** the first render of a LoRA-free graph reaches a verdict of
INCONCLUSIVE whose reason is that there was nothing to compare. It reads as a
failure, and on older builds it was treated as one: the line

    ERROR auto-gate could not complete; lora_low_rss, slab_weights disabled
    for this session

followed, and every later render in that ComfyUI process ran on stock
residency whatever model it loaded, for the rest of the session.

**What you see now.** A check that ran end to end on a graph with no LoRA
stack, with slab residency not engaged, had nothing to compare. That is the
expected outcome for such a graph, not a failure, and it logs one line at INFO:

    INFO identity gate: nothing to gate on this graph (auto_first_use,
    <model>): no LoRA stack and slab residency is not engaged, so there is
    nothing to compare; INCONCLUSIVE recorded, residency levers unchanged

The ledger and the gate report row still record INCONCLUSIVE for that
combination, and both rows carry `"inconclusive_kind": "no_material"` beside
the verdict. Your render still runs on stock residency, because an unproven
combination never gets the optimized paths. The canvas toast still names the
verdict and says optimized residency is off, which is true of this render.
What no longer happens is the session-wide disable: every other model and
every other graph in the process keeps the residency it was configured with.

**Since 1.5 most of these checks run no test render.** The automatic gate
reads the graph first. When it sees nothing to compare (one model, no LoRA
stack, `comfy_managed` off, no `+fsdp` layout, no live capacity-rescue
consent, and `slab_weights` off or `auto` on a model family that takes no slab
residency), it still checks the request fits, unloads every rank, loads the
file once and asks the Workers what they hold, but it renders nothing. The
Workers' answer decides, as in the full check. The INFO line then names the
reason:

    INFO identity gate: nothing to gate on this graph (auto_first_use,
    <model>): no LoRA stack and slab residency is not engaged, so there is
    nothing to compare; the Workers' swap cycle stamped this with no proof
    render, as the driver read the graph (no LoRA stack, one model, family
    minimax_h3 takes no slab residency under slab_weights=auto);
    INCONCLUSIVE recorded, residency levers unchanged

This check writes one ledger row, for the context your render uses, with
`"no_material_basis": "worker swap cycle, no proof render"`; the report row
adds `"proof_renders": 0` and no latent difference. The Fleet and explicit
`slab_weights=on` rows keep what they held. Later queues read the row as they
read a full check's. If the Workers answer anything else (a family that takes
slab residency, a rank that did not answer), or the driver cannot read the
graph for certain, the full check runs as before; the line `the full ceremony
runs, because the driver cannot rule out material to compare (...)` names
why. Through 1.4 these graphs paid two test renders at your own shape for this
verdict: 585.8 s on a pair for a MiniMax H3 still guide at 896x1152 and 362
frames. Slab residency is `auto` by default and engages only on Krea 2 and
Flux 2, so most shipped templates without a LoRA land here.

**A no-material verdict skips later checks.** First use of the same
combination, in this driver or a later one, reuses the ledger verdict. The
render runs on stock residency and logs at INFO:

    INFO normal render: the identity gate found nothing to gate for this
    combination in topology auto, slab auto, low-RSS auto, so it keeps that
    verdict; this dispatch runs on stock residency and the session's levers
    stay as configured

**Scope and invalidation.** The skip binds the same identity as a PASS: model
bytes, LoRA set, ComfyUI commit, residency/topology policy, gate protocol,
package release, and the canonical source manifest cached once. Any
change requires one fresh check, including a restart into changed same-version
source. The cache does not monitor live source edits. Source-independent FAIL
quarantine still takes precedence for the same bytes. Older rows without
`inconclusive_kind` require one new check.

**What still disables both residency settings, and for which combination.**
Every other INCONCLUSIVE, at ERROR, but for two outcomes named below. A check that could not finish the
comparison it set out to make leaves the fleet in an unmeasured state, so both
residency settings are disabled. That record names the combination it came from: the model file, its options and its
LoRA set. The next combination you render through the same graph starts from
the settings the graph requested, its capacity price included, and runs its own
check, because a check that never loaded those bytes proved nothing about them.
The UNET Loader goes by the file: while the graph loads a file the check ran on,
a loader that runs again keeps both settings off, also with another
`weight_dtype` or LoRA set
([#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc)). Basic Scheduler (DGX
Monarch) keeps them off for either model of a pair the check ran on. The
combination that aborted keeps its residency settings off until you restart
ComfyUI, also after an Identity Gate PASS in the same session; its first render
after the restart runs the check again. Two outcomes write INCONCLUSIVE and take no residency
setting: a check that a live capacity-rescue consent settled
([#53](#53-a-render-failed-and-the-panel-is-asking-for-one-click)), and one that
stopped because the request cannot fit, described next.
`NO_QUARANTINE_VERDICTS` in `src/dgx_monarch/nodes/gate_inconclusive.py` lists
the outcomes that write no residency setting into the graph, and
`src/dgx_monarch/nodes/gate_quarantine_scope.py` decides which combination the
write lands on. A FAIL is on that list because it never writes `lora_low_rss`
or `slab_weights` into the graph: each render of the failed combination turns
both settings off for itself
([#67](#67-what-auto_gateoff-costs-and-what-it-does-not), item 2).

**A check that stopped because the request cannot fit.** The check prices the
whole request before its first test render. Where that price refuses, it runs no
test render and writes one INCONCLUSIVE row with `"cross_mode": "CAPACITY"`. Your
render runs on stock residency, and the next render of the combination checks
again. Under a `+fsdp` layout, which has no stock fallback, the render refuses.
The driver log has one WARNING that starts with `identity gate skipped for
<model>`. It holds the refusal with its numbers and this sentence, which names
the path the check would have proved:

    The identity gate ran no proof render: this request cannot fit the slab
    path, so it recorded one INCONCLUSIVE capacity row and took no residency
    lever.

To have the check run, make the room the refusal asks for
([#56](#56-minimax-h3-render-refused-activation-footprint-preflight)).

**A slab check whose stock comparison cannot load.** With no LoRA stack and
slab residency engaged, as for Flux 2 and Krea 2 under `slab_weights` auto, the
check compares a slab render with a stock one, and the stock load needs the
file, the host copy it is placed from and a floor. On the head the driver's own
models count against that price: the Flux 2 text encoder alone is 33 GiB.
Before the comparison gives up, on one Spark or two, the driver unloads the
models ComfyUI holds on its host, then asks the actors to release their
allocator caches, and loads the stock reference once more after each. ComfyUI reloads its models when the graph
next needs them, and the check's conditioning is already encoded. A check that
then compares reaches its own verdict. One that still cannot load says so:

    WARNING identity gate INCONCLUSIVE (auto_first_use, <model>): the stock
    reference cannot load here (capacity refusal), so the slab render has
    nothing to be compared with

and disables both settings for that combination, like any other unfinished
check, so your render is priced as a stock load. `DGXM_DISABLE_DRIVER_UNLOAD=1`
turns the unload and the release off here too.

On 2026-11-05 the Flux 2 template ran this way on a fresh pair. The stock
reference first refused 8.6 GiB short on the head with the text encoder
loaded; the driver unloaded it, the head went from 65.7 to 98.7 GiB, and the
reference loaded with 33.4 GiB left at its lowest. The check passed in 41.7 s
over four proof renders and your render followed. A second queue with a new
prompt loaded the 33 GB encoder again beside the model the Workers held and
rendered, with the head at 30.0 GiB at its lowest. After that PASS the render
ran on stock residency, not slab. Since then a PASS puts the model back on the
residency it proved: where every rank holds the model whole, the check drops
the stock copy, and the render that follows loads the file into slab again.

**A check that a class-K guard stopped disables no residency setting.** A check
renders without accuracy waivers deliberately, so a measured guard such as
`shard_quant_scale:chroma` or `sol_attn` refuses inside it whether or not you
hold the waiver. That refusal is an accuracy answer about that combination and
says nothing about slab residency or the low-RSS swap path, so nothing is
quarantined and no worker policy is pushed. The line names the guard:

    ERROR auto-gate could not complete for <model> (combination <key>): the
    class K guard shard_quant_scale:chroma refused inside the ceremony. That
    guard is measured, so it answers this combination's accuracy and takes no
    residency lever from the graph

Render that combination again in the same session and it answers from the
cache, with no second check and no quarantine, and still on stock: the guard's
answer stands until you clear it. Grant the guard's card and set `auto_gate` to
off for that graph ([#67](#67-what-auto_gateoff-costs-and-what-it-does-not)),
or render it on a shape the guard does not refuse.

**The no-material outcome covers the residency you ran under, and nothing
else.** Turn `slab_weights` on afterwards and you are asking for a combination
this check never exercised, so that render runs its own check. The grant is
scoped the same way. A check that rendered writes a row for the Fleet scope
and for the explicit-on slab siblings too, and none of those rows carries the
classification, so none of them grants a skip. A check that rendered nothing
writes no row for them at all.

**It does not stand in the way of a capacity rescue.** If a later render of
the same model needs the slab-residency rescue because stock residency cannot
fit, the loader offers the card and the panel accepts it as if the model had
never been checked; the standing auto-rescue toggle and the rescue variables
apply too. Since 1.5 the consent read treats a verdict that compared nothing,
and the Fleet and explicit-on rows written with it (they carry
`"no_material_revocation": true`), as clear. An explicit-on row of that kind
says nothing about `slab_weights` on, whichever build wrote it, and the
read looks past it; beneath it only a refusal another check copied there is
lifted, with a guard that a later terminal row of its own version closed
there. Where a check you ran with the switch on ended unproven or was cut off,
that older verdict still refuses the rescue until a later explicit PASS,
even where another build's check had since compared nothing; where a check on
the auto graph had passed and proved the switch's residency equivalent, or had
a stock reference that could not load, that row still clears it. Through 1.4 such a row refused the
rescue with "the identity gate was INCONCLUSIVE for these exact artifacts ...
until a later explicit PASS", and running the Identity Gate node did not lift
it.

**Telling them apart:** INFO with `nothing to gate on this graph` took nothing
from you. ERROR with `auto-gate could not complete` and `disabled for that
combination` took both residency settings from the combination it names; the class K line
above took none, and neither did a WARNING with `identity gate skipped`. Grep `dgxm_gate_reports.jsonl` for `inconclusive_kind` to get
the same answer per run, or `dgxm_gate_ledger.jsonl` to see which combinations
hold the grant. A row that also carries `no_material_basis` came from a check
that asked the Workers and rendered nothing; one without it came from a check
that rendered.

Another ERROR-path INCONCLUSIVE says the two repeated optimized-path renders
diverged even though the fresh stock comparison matched one of them. That is
repeat instability, not proof: it publishes no process PASS, persists no PASS
for normal, Fleet, or slab sibling contexts, and disables the risky residency
for that combination. The gate protocol version that added this check
invalidates PASS rows written before it. Preserve the report and investigate
nondeterminism; do not relabel the result as a LoRA failure when the repeat
itself was unstable.

**Not this entry:** [#35](#35-identity-gate-reports-errorinconclusive-after-a-prior-pass) covers an `ERROR`/`INCONCLUSIVE` verdict on a
combination that previously passed, which is a revoked proof rather than an
absent one.

## 67. What `auto_gate=off` costs, and what it does not

Turning the Init node's `auto_gate` widget off skips identity proof. It keeps
LoRA rendering and the requested optimized residency available, subject to the
independent guards below.

**What off does.** It skips the proof, and nothing else. A single-model render
is stamped `operator_off` and dispatched on the worker policy your graph asked
for, untouched. It does not use the forced-stock pair an unverified combination
gets under `first_use`. So, with `auto_gate=off` on a single-model render:

| | with `auto_gate=off` |
|---|---|
| a LoRA stack | renders, on whichever residency the settings below resolve to |
| `lora_low_rss` | stays as configured (`auto` by default, which is on for unified memory): the lazy un-bake, not baked mode |
| `slab_weights=auto` | still resolves per family on the worker at each load: a load of a family verified for slab residency is a slab load, except the first load of a new file, which is stock until the load names the family and then reloads once into slab |
| `slab_weights=on` | still honored |
| the capacity rescue ([#53](#53-a-render-failed-and-the-panel-is-asking-for-one-click)) | still offered, still consented, still certified |
| render accuracy | unproven; checking it is up to you |

**Four things that stay true with off, and that off does not cause.**

1. **Fleet keeps forcing both residency settings off for an unverified combination.** A Fleet
   call cannot run the check inline, so it reads the ledger and, finding no
   exact PASS, renders that call with `slab_weights` and `lora_low_rss` off.
   `off` records no PASS, ever, so it never fills the ledger in either. The
   Fleet job still runs and still applies your LoRAs; it bakes them, at the
   residency the `lora_low_rss` tooltip describes for its OFF setting. Prove
   the combination once with the Identity Gate node or `dgxm gate` and Fleet
   takes that exact PASS. A memory refusal of such a call names the missing
   PASS and the gate. Where it still lists `lora_low_rss` on among what would
   fit, it adds that the driver turned the setting off whatever the Init node
   says, and that a PASS gives it back.
2. **A FAILED check still quarantines.** `off` skips a missing proof, never
   a measured one. A FAIL for this exact combination and capability context,
   persisted or measured earlier in the session, turns both residency
   settings off for that combination's renders before setup, whatever the
   widget says. Other checkpoints on the same Init node keep their
   `lora_low_rss` and `slab_weights`; `comfy_managed`, if the graph sets it,
   goes off for the whole Init node (DESIGN.md, "What a FAIL takes, and from
   whom"). [#35](#35-identity-gate-reports-errorinconclusive-after-a-prior-pass) is the way back.
   The FAIL holds within one package version. A release update expires
   context-scoped FAILs, so `first_use` retests the combination and `off`
   treats it as untested.
3. **`comfy_managed=on` refuses LoRA stacks.** That widget sits in the same
   Init advanced block, so its refusal is easy to blame on `auto_gate`.
   Different lever, different reason ([#62](#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses)), and `auto_gate` neither causes
   that refusal nor clears it.
4. **A dual-model render keeps stock residency under `off`.** A dual-model
   render takes its residency only from a PASS that covers both of its models,
   so with `off` both residency settings stay off for it whatever the widget
   says. Under `first_use` its first render proves both models, and a PASS
   gives it the settings the Init node asks for, except on cfg2, where it
   renders stock, on a `*+fsdp` preset, where it refuses, and under
   comfy-managed residency, which refuses it (refusal 6 in [#62](#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses)) ([#61](#61-the-first-render-took-minutes-and-the-next-one-took-seconds)).

**Not the capacity route.** For a checkpoint only slab residency can fit, use
the capacity rescue: a card, a consent, and a ledger row that records the
combination as INCONCLUSIVE rather than unexamined.
[#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc) and
[#53](#53-a-render-failed-and-the-panel-is-asking-for-one-click) carry that
flow.

**When to use it.** A combination you have already proved and do not want
re-proved once per release; a graph whose identity test render meets a refusal
your own render would have met anyway
([#49](#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)); a bisect
where the extra test renders confuse the measurement. In each case `off` saves
test renders; it adds no feature.

**Effect on later renders.** A check that aborts on a measured class-K guard,
the shape the second case above describes, takes no residency setting from the
graph at all, and any other aborted check takes them only from the combination
that aborted ([#66](#66-the-gate-says-inconclusive-on-a-graph-with-no-lora)).
So `off` here saves you the test renders, not the residency of later renders.
It saves no Recycle either: since 1.5.0 a refusal that a Worker answers with
leaves the fleet usable, and the next render runs on it.

## 68. MiniMax H3 fails with `cannot import name time_shift_slope` after a ComfyUI update

**Symptom:** the first distributed MiniMax H3 render fails inside the rebound
forward with an import error for `time_shift_slope`, or the Comfy canary names
the `minimax h3 audio carry` seam. A newer dgx-monarch beside an older, partial
or mixed ComfyUI tree instead refuses because `minimax_payload` lacks a valid
`audio_scale` marker, or because the bound stock `MiniMaxH3Model.forward` does
not carry the matching audio conversion. Infrastructure and ordinary actor
checks can stay green.

**Cause:** current ComfyUI removed that helper and moved the dual-schedule
conversion around the inner `_forward`: its stock outer
`MiniMaxH3Model.forward` restores the audio latent before invoking wrappers and
converts the returned raw velocity afterward. An older dgx-monarch adapter
still imports and applies the former inner derivative, so it crashes on the
removed name, and would transform audio twice if the helper were copied back.
The current distributed inner contract under an older outer forward would omit
the conversion. The payload marker comes from a different Comfy module, so it
can sit beside the legacy outer method in a partly updated tree. The adapter
therefore requires both a finite positive `audio_scale` and the fingerprinted
current outer forward before any distributed math runs.

**Fix:** update dgx-monarch and the complete ComfyUI checkout on every host,
check that driver and workers resolve the same source revision, finish or stop
every other render on these Workers, and restart them so no old payload
producer, outer model class or adapter module stays
imported. Do not restore the removed helper or patch the stock outer forward.
Until the versions match, use a true stock single-GPU run with
`mode=local, gpus_per_host=1`; the world-2 `single` preset is no substitute,
because MiniMax H3 refuses it for the data-parallel reason in [#48](#48-minimax-h3-refuses-cfg2-dp2-and-single-at-world-2).

**Lease behavior after the refusal:** the three payload arms (absent payload,
missing `audio_scale`, malformed `audio_scale`) are decided from the request,
fire identically on every rank before any collective, and carry the class P
tag, so their sample lease retires consumed: fix the cause and queue again on
the same fleet, with no recycle. The bound-forward arm ("does not carry
ComfyUI's matching audio unscale") is decided per host: on a mixed fleet the
sibling rank may already sit inside a collective, so that arm is untagged and
retires abandoned. After it, the next dispatch refuses with the
abandoned-sample guard until one Attached mesh reset (hardware test: one reset,
then the next render dispatches normally).

Version alignment proves only that the current outer and inner contract is
present; it does not prove fidelity. The support row in docs/MODELS.md is the
status authority. The carried-audio retest passed (docs/VALIDATION.md), so that
row is marked HW.

## 69. Worker bring-up is interrupted during spawn, rollback, or client-lease startup

**Symptom:** Init reports `worker actor bring-up failed`, says spawned
processes were `rolled back` or `not safely stopped`, or reports a
client-lease renewer startup failure. When rollback is incomplete, the error
also says the Monarch transport or prior fleet is not reusable. A request for
a different mesh configuration can instead report that another mesh creation
is still in progress; retry it after the active attempt settles.

**Cause:** actor creation touched a client-owned ProcMesh and then raised, a
completed actor spawn was interrupted at its return handoff, partial-ProcMesh
rollback raised as well, or the process-wide daemon that renews actor lifetime
leases could not start after the handle was built. These boundaries can raise
native `BaseException` subclasses, not only `Exception`, and cleanup treats
both as failures. The handle becomes ready only after the lease renewer starts,
so a waiting caller cannot reuse a fleet with no renewer. If native ProcMesh
construction aborts before the pinned callback, active registry or return value
exposes its identity, the driver cannot prove stop authority and poisons the
session instead of guessing. Mesh creation runs one at a time per process,
even across cache keys, because the transport, callback registry and
ownership handoff are process-global.

**Fix:** read the original spawn, handoff or lease failure first; rollback
evidence adds to it and never replaces it. Confirmed cleanup after an
already-built handle or client-lease startup failure may evict that handle and
retry the same transport mode. In a cluster the transport survives a failed
spawn, so a `WorkerSpawnError` that says `rolled back` leaves nothing to
clean: none of its processes had started, or its rollback stop completed
without error, which Monarch gives once every rank has stopped or been killed
(it kills a rank that will not stop), so no process of that bring-up still
runs on any host. A killed actor can go on freeing its memory for some
seconds after that (1.1 to 2.7 s for a 12 GiB model on the pair, longer for a
larger one). The next render attaches a fresh fleet in
the same session (since 1.5.0; before, it needed a ComfyUI restart). When the
rollback stop did not confirm (`not safely stopped`), the poison lifts once
every host shows the processes the bring-up spawned gone: the next render and
**Reset attached mesh** ask, as [#65](#65-dgxm-status-and-dgxm-doctor-are-green-and-every-attach-still-fails)
says. A bring-up that failed before every rank's process had started needs
one thing more: Monarch queues a spawn without waiting for it, so a Worker
loop that stalled rather than died may still hold the spawn, and no actor
shows until it resumes. Every host must then also show that the loop the
bring-up attached to no longer runs. Where it still runs, the refusal and the
mesh row name the host: once no other ComfyUI, on any machine, renders on these
Workers, restart the Worker service there (`dgxm restart`, which ends
every actor on every host), which ends the queued spawn with its loop, and the
next render or **Reset attached mesh** builds a fresh fleet. With `auto_heal` on (the default) that
render or Reset makes the restart itself, of every Worker service as the
attach heal does, then asks every host again and builds the fleet: an
`attach_trace event=heal_restart cause=queued_spawn` line names the hosts it
held on. It does so once for a failed bring-up, and only when every host
answered gone and every host it holds on still runs the loop the bring-up
dialed. A host that cannot list its loops or one the attach kept no loop for
restarts nothing, and the refusal names that host's remedy, below; with
`auto_heal = false`, or after a restart that does not go ahead because an
actor runs or a host could not be read ([#1](#self-heal-default-on)), or that
does not finish, the refusal names `dgxm restart`. While that restart runs, a render or Reset sent
meanwhile asks no host and refuses with "the driver is restarting every
Worker service": wait for it to finish rather than run `dgxm restart`
beside it, and render again. A loop that resumes runs the spawn it
held: on the pair a loop frozen right after the attach and resumed 43 s
later started the failed bring-up's process 1 s after it resumed, and that
process ran on under its live loop, after ComfyUI exited too. Since 1.5.0
such a process, which no client ever leases, exits by itself at its
first-lease deadline (the readiness budget, two renewal passes and two
minutes: 360 s at the defaults), which frees its memory. The poison stays:
the loop check alone decides when a fleet may attach again, and for a spawn
the driver never saw settle it refuses until that host's loop is replaced:
by the driver's own restart with `auto_heal` on, as above, which it makes
once for a failed bring-up, or else by `dgxm restart`. With `auto_heal`
on, until the driver has made that restart, the refusal says on what
condition the next check makes it; once it has, whatever the outcome, and
with `auto_heal = false`, the refusal names `dgxm restart`. `dgxm restart`
also ends the process at once with its loop
(9.6 s on the pair), where a ComfyUI restart does not. The refusal, the Reset answer and the mesh row name
the hosts the last check read alive. What runs there may as well be another
ComfyUI's render, so they send you to every ComfyUI that uses these Workers
first, on any machine (`dgxm status` does not show their renders), and to
`dgxm restart` only once every other render is finished or stopped. `dgxm doctor`, run on the driver's
box, lists such a process on any host as a stray actor once its driver is
gone (a `<host> stray actor procs` row for each other host). For a driver in a
container that is a doctor in that container; the host's own doctor cannot look
that driver up and says nothing. A host that cannot list its loops is
named too: once no other ComfyUI renders on these Workers, run `dgxm up`,
which syncs the current package (one too old to
list loops is the usual cause) and restarts the Worker service on every host;
a Worker restart on that host alone (`dgxm restart`) clears only a live loop
the check could not name. A bring-up that failed before it called Monarch at all, on a
spawn host that cannot be isolated (a torchmonarch other than the pin) or a
Worker module that will not import, says so and names the cause: nothing of
it runs, but the same process meets the fault again, so fix the cause and
restart ComfyUI. An attach whose result handoff was interrupted, or a spawn callback
whose removal is unconfirmed, keeps the poison until ComfyUI restarts, even
after a confirmed rollback. A local fleet's `WorkerSpawnError` after
transport initialization needs a restart even when its rollback was
confirmed; only a local failure proven to occur before transport import or
initialization is retryable in-session.
If a completed stop call reports a definite non-timeout ordinary failure,
replacement stays blocked, but a later explicit **Reset attached mesh**,
shutdown or supervision cleanup gets a fresh bounded stop attempt. A second
definite failure stays blocked, and only another explicit cleanup retries it;
the failed action never retries itself. If the stop timed out, was cancelled or
interrupted, its outer caller timed out while the lifecycle thread was still
settling, or an attempt token survives without a published outcome, do not
issue another stop: the first call may already have succeeded. Wait for
settlement, then do what the refusal and the mesh row name for the cause:

- **The stop timed out after a Worker's death:** render again. The driver checks
  the worker processes on the next attach and replaces the fleet by itself if
  they are gone.
- **The stop timed out with no Worker death reported:** finish or stop every
  other render on these Workers, then run `dgxm restart`. Once every Worker loop
  is new, the next render or Reset replaces the fleet when every host shows the
  old processes gone. Otherwise restart ComfyUI after confirming they are gone.
- **The stop, or a setup rollback's stop, was interrupted, or the cleanup of a
  failed bring-up's processes is unconfirmed:** confirm the worker processes are
  gone, then restart ComfyUI. Queue nothing before that.

Never call `hosts.shutdown()` or stop the attached Worker services beneath a
live driver; they are owned separately.

## 70. `dgxm update`, `gate`, or `top` misses a ComfyUI driver on a custom port

**Symptom:** ComfyUI was started by `scripts/comfy-driver.sh` on a port other
than 8188 or 8191, or with `--listen` and one address of the box, but an old
CLI falls back to 8188, or `dgxm update` does not refuse while that driver is
live. Or no ComfyUI runs, the shell has an `http_proxy`, and the update refuses
with `activity_unknown` all the same. Or the update goes on while a ComfyUI is
still starting, or while one runs in a container that publishes another port
than the one inside.

**Cause:** the shipped launcher changes into the ComfyUI checkout before it
runs `python main.py --port N`, so process inspection sees the bare relative
script name, not a path containing `ComfyUI`. Older discovery discarded that
process before probing its listening port.

Four more causes were there until 1.5.0. The CLI asked every port at 127.0.0.1,
where a ComfyUI that listens on one other address does not answer. With psutil
older than 6.0 it found no custom port at all. It sent its requests through the
proxy of the environment. And it took a refused connection for "no driver"
although a ComfyUI process was there.

**Fix:** update dgx-monarch. Discovery admits the bare `main.py ... --port N`
shape as a candidate only. It confirms the pack through ComfyUI's stock
`/object_info/DGXMonarchInit` endpoint and requires the exact Init node name,
category and output type, so an unrelated `main.py` listener or any HTTP 200
or 503 is not enough. Only a missing route (404 or 410) answered by the probed
address itself, another schema, or a refused connection at an address that no
running ComfyUI names shows the pack absent: any other HTTP error, such as a
401 or 403 from a login layer or a server error, and an answer from another
address after a redirect, a 404 there included, show nothing, so `dgxm update`,
with or without `--verify`, and guided setup refuse with `activity_unknown`
until every probed port answers plainly or ComfyUI is stopped. `gate` and `top`
then use `/dgxm/telemetry` only to rank confirmed instances by live workers; a
cold telemetry timeout or a valid 503 does not hide a confirmed driver, and
`update` does not wait on that slower endpoint. Since 1.5.0 each driver is
asked at an address it listens on: 127.0.0.1 where that reaches it, else the
address `--listen` names, and always directly, whatever proxy the environment
names. A ComfyUI of another account on the box, whose sockets yours may not
read, is asked at the `--listen` and
`--port` of its command line, and an update or guided setup refuses while it
runs. The other commands ask another account's only on port 8188 or 8191 of
127.0.0.1, so on any other port its state does not show in your `dgxm status`
or `dgxm doctor`. An account that may read those sockets, such as root, is
shown it on every port. `gate`, `top` and `diagnostics` take another account's
only when none of yours answers; under `sudo`, yours are root's. On port 8188
and 8191 of 127.0.0.1 a ComfyUI counts as yours when no process shows whose it
is, and another account's `python main.py` set to that port counts as the one
there. A ComfyUI in a container counts as the account that its process has on
this machine, often root. Name any other with `--host`.

When the process list cannot be read, or holds a process whose command line
your account may not read, plain `dgxm update` prints a note that names the
reason and refuses with `activity_unknown` (exit 75), since a ComfyUI on
another port could be running unseen. Stop ComfyUI, then pass the address it
uses: `dgxm update --host 127.0.0.1:N`. `dgxm update --verify` refuses there
with `activity_unknown` as well, but prints no such note, and `--host` does not
help it: it needs a process list it can read in full. `dgxm gate --host
127.0.0.1:N` and `dgxm top --host 127.0.0.1:N` take an address too. Stop
ComfyUI before rerunning an update that refuses the live driver.

A ComfyUI process that is refused at the address its flags name is unknown,
not absent: it is still starting, or it is in a container whose published
port differs from the one inside. So is one that shares that address with
another ComfyUI, as two containers with the same port inside do, since only
one of them can answer there. So is one started with `--port 0` when the port
it took is not known: it is not open yet, your account may not see it, or
`--listen` names only addresses that 127.0.0.1 does not reach. `dgxm update`,
with or without `--verify`, and guided setup then refuse. `pgrep -af main.py`
lists the process. Wait until it is up, or stop it, then run the command
again.

`--host` with the published port asks the ComfyUI in the container. For
`--port 0`, give the address and the port it took, which `ss -ltnp` shows for
your own processes; ComfyUI itself prints port 0. The update refuses when the
ComfyUI there has this pack. When it has not, a plain update goes on for a
shared address and for `--port 0`, where the note before the refusal names
the process. It does not go on while a connection to the address in the flags
is refused.

The folder of another account's process cannot be read. Its `main.py` is
taken for ComfyUI when the command line names ComfyUI, or when it is plain
`python main.py` with `--listen` or `--port`. Some are still missed, so stop
every ComfyUI you know of before an update: one in a container while a server
that is not ComfyUI answers at the address in its flags; one of another
account that runs as plain `python main.py` without those flags, or from a
path that does not name ComfyUI, such as `/app/main.py`, unless it answers on
port 8188 or 8191 of 127.0.0.1; one that `python -m` starts, as a debugger
does, until it has opened its port; and one started with `--port 0` that is
still starting while a custom node already serves at 127.0.0.1.

## 71. Pipeline/Fleet refuses `batch_index`, or a chained sampler refuses inherited waiver provenance

**Symptom:** a multi-render node raises `inconsistently returned batch_index
metadata`, says the value must be a list, says its entries must be nonnegative
integers, or reports that its length does not match the constituent sample
batch. A chained sampler can instead say `inherited waiver provenance must be
a list or tuple`, that an entry must be a mapping, or that it must carry
nonempty string `run_id` and `guard`.

**Cause:** a Pipeline or Fleet result joins several separately rendered latent
batches. An explicit index list belongs to each constituent batch and must
concatenate in the same order as `samples`; copying only the first list
creates `N x B` samples with `B` indices. The node refuses mixed presence,
non-list values, entries other than exact non-boolean nonnegative integers,
and wrong lengths instead of publishing a misaligned latent. Separately,
`_dgxm_rendered_under_waiver` is trust-bearing input metadata: when present it
must be an exact list or tuple of mappings keyed by nonempty string
`(run_id, guard)`. The Sequential, Pipeline and Fleet entry paths validate it
before any gate, mesh, session or submission side effect. Valid duplicates
keep the first entry; inherited entries never claim or record a second waiver
use. [#55](#55-rendering-under-an-accuracy-waiver-and-what-the-stamp-means) describes the audit contract.

**Fix:** update dgx-monarch on every host, finish or stop every other render on
these Workers, restart the driver and Worker services from one source revision,
then rerun the complete Pipeline or Fleet batch. If the refusal
persists, inspect the upstream or custom sampler that produced the named
constituent: every result must either omit `batch_index`, or give a list of
exact nonnegative integers with one entry for each latent of that result's
sample batch. A list of a single entry is taken too and counts for every latent,
as ComfyUI's LatentCutToBatch leaves it; data parallelism refuses such a latent for its
start noise
([#16](#16-single-preset-refuses-because-the-latent-batch-does-not-divide-dp)).
For an inherited-provenance refusal, do not delete or
hand-edit the stamp: find the custom node that published the malformed
container or identity, update it, and rerun from the last valid latent.
Padding, truncating or cleaning the metadata by hand can change seed and index
meaning, or erase the record of an earlier render under an accuracy waiver.

## 72. A distributed render refuses a Comfy attention patch or NAG-style hook

**Symptom:** a sequence-parallel Flux-family, Chroma, Hunyuan or Wan-Animate 2
render raises `UnsupportedModelError` naming `attn1_patch`,
`attn1_output_patch` or `attn2_patch`, and so does one of FLUX.3, MOSS-Image,
Wan, SCAIL, WanDancer, Anima, Qwen-Image, Mage-Flow or Krea2; Anima can also name
`mlp_patch`, and Qwen-Image, Lens and Mage-Flow `double_block`; a Qwen Image 2.1
render refuses a Comfy block or attention hook; or a Qwen Image 2.1,
Wan-Animate 2 or LTX sequence-parallel render refuses a foreign
`optimized_attention_override`. A CFG-parallel render can also refuse an output
hook that needs both condition branches.

Some families refuse a patch of the whole token stream, whatever it declares:
every `double_block` patch on Wan, SCAIL, WanDancer, Wan-Animate 2 and Z-Image,
and every `post_input` patch on Anima, Krea2 and Mage-Flow. On Wan, SCAIL,
WanDancer and Anima the message says "works on the whole token stream"; the other
four have words of their own that name the patch.

**Cause:** each USP rank owns only a token shard, and each CFG rank owns only
one condition branch. Passing the original callable through unchanged does not
keep its tensor domain: a full-stream image slice can address the wrong local
rows under USP, and an NAG-style hook that looks for both positive and negative
branches silently returns unchanged under CFG. Wan-Animate 2's cross-attention
hook also receives only spatially local rows. Qwen Image 2.1's block-causal
prefix must stay replicated and unchanged. A foreign attention override writes
the key the distributed adapter owns, so one of the two writers would be
dropped, and on the native-attention paths (Qwen Image 2.1, Wan-Animate 2) it
would replace the kernel the selector gate checked. Exact math requires the
hook to declare and implement the matching shard-local or condition-local
contract, so unknown hooks fail before distributed attention instead of
producing finite but wrong guidance.

Stock Comfy patch nodes accept `MODEL` and DGX loaders output `DGXM_MODEL`, so
a stock NAG node cannot attach to the shipped DGX graph. This refusal guards
out-of-tree worker-side patch carriers and any later patch transport.

**Fix:** remove the model-option patch or attention-backend override, or use
topology `single` for stock hook behavior. Do not rename or wrap the hook to
get past the guard. Qwen Image 2.1 and Krea2 admit none of these hooks under
USP. A hook opts in through its `_dgxm_attention_patch_capabilities` attribute:
`sequence_shard_local` on the USP paths of the other families,
`condition_shard_local` for a CFG output hook
([ADAPTERS.md](ADAPTERS.md) lists the hooks of each family). No declaration admits
a patch of the whole token stream that a family refuses, because its sharded
forward does not run that patch. Declare
`sequence_shard_local` only when the hook maps its image slice to local rows in
every affected USP block. Declare `condition_shard_local` only when the hook is
correct on one CFG branch per rank; a hook that needs both branches must
exchange across conditions to be correct. Declare either one only after
hardware fidelity validation has passed.

## 73. Wan SCAIL/SCAIL-2 refuses a multi-row timestep embedding

**Symptom:** a distributed SCAIL or SCAIL-2 forward raises
`UnsupportedModelError` because its timestep embedding has more than one row.
A normal sampler timestep shaped `[batch, 1]` is accepted.

**Cause:** the SCAIL sequence-parallel contract replicates one scalar timestep
row on every rank. Replicating a multi-row `e0` while sharding the combined
reference, video and pose token stream repeats the rows in each local shard
instead of aligning them once over the global sequence. Plain Wan and
WanDancer have different expansion rules; borrowing them without proving
SCAIL's complete combined-stream layout would be another silent math change.

**Fix:** use the stock scalar-timestep SCAIL path or topology `single`. A
custom sampler that emits multiple timestep rows needs a specified
full-sequence expansion and an identity and fidelity campaign before the
distributed guard can be relaxed. This is separate from [#47](#47-wan-scailscail-2-render-refused-activation-footprint-preflight)'s activation
footprint refusal.

## 74. `cluster.toml` is rejected for an unsupported key

**Symptom:** `dgxm` or the Init node raises `ClusterConfigError` naming the top
level, `[cluster]`, an indexed `[[hosts]]` entry or `[worker_args]`, and lists
one or more unsupported keys. A `[fabric.<name>]` profile error instead names
the one key it rejects, such as a name outside the allowed `NCCL_`, `GLOO_` and
`UCX_` tuning variables, and fires even when that profile is not selected.

**Cause:** configuration tables are closed schemas. An unknown root, cluster or
host key is never ignored, because a misspelling such as `client_bnd` or a
misplaced `transport_security` would otherwise select a default in silence and
fail later at attach or security enforcement. Every declared fabric profile is
validated when the file is read, so a typo in an unselected profile cannot
become active at a later profile switch.

**Fix:** move the setting into the table documented in docs/CLUSTER.md and use
the exact listed key. Remove obsolete private metadata instead of renaming it to
look like a supported field. A valid unselected fabric profile stays
unapplied; only its schema is checked.

## 75. Native RDMA fails at QP RTR because the two ends selected different rails

**Symptom:** after an operator enables `rdma_latent_return`, a small latent
returns by actor messaging, but the first threshold-sized or larger native
return fails while bringing an RDMA queue pair to RTR. The two ends report
different selected rails even though normal dual-Spark NCCL renders,
`dgxm doctor`, and passive fabric health can stay green.

**Cause:** without an explicit RDMABuffer rail selector, each transfer end
chooses on its own among NICs with the same best CPU-path score. A
point-to-point dual-rail fabric has no cross-rail path, so a deterministic
address and size choice can put the two QP endpoints on different links. A QP
split of one limits the descriptor to one part; it does not force both hosts to
choose the same rail. The operator-authorized test measured this failure at
exactly 8 MiB; the full gate failed, and the later above-threshold and reattach
cases were not run.

**Fix:** leave `rdma_latent_return=false`, its shipped default. This does not
disable rendering across two Sparks: distributed compute continues over NCCL,
and latent results return through actor messaging. Keep the first native
failure and confirm the run's cleanup and postflight; do not retry that native
registration or read, increase the QP split, or hide, rename, reorder or remove
devices to force a rail. Device hiding is not the supported selector and can
silently make the RDMA, NCCL and diagnostic views disagree. If the failed
attempt reports ownership poison or unconfirmed settlement, follow [#29](#29-large-rdma-latent-return-fails-after-workers-finish-rendering) and do
not reuse that process or numeric handle.

The pinned runtime provides `rdma_ibverbs_target`; the later
[selected-rail qualification](VALIDATION.md#native-rdma) records its limited
production-return integrity, ownership, recycle and reattach evidence. Native
return stays off by default and positive-step qualification is limited to the recorded at-threshold case and one full render.
The historical failure still governs uncertain ownership; a dependency update
alone does not qualify another rail, workload or configuration.

## 76. An operator workflow refuses, reports `unknown`, or leaves Worker services stopped

**Symptom:** the panel, TUI or JSON readiness is not green, `dgxm setup` prints
a plan but changes nothing, `dgxm doctor --repair` declines a diagnosis, or
`dgxm update --verify` exits with a receipt and, by design, does not restart
the Worker services.

**Readiness:** inspect the named Worker service, Attached mesh or Render
session layer, and rerun the read after telemetry is back. Do not treat
`unknown` as lifecycle authority. Status and doctor observe different subsets
by design; the meanings and aggregation rules are in
[CONCEPTS.md](CONCEPTS.md#operator-words).

**Worker lifecycle:** `dgxm up`, `down`, `restart` and `install-service` print
`<host>: UNKNOWN (the systemd user manager did not answer (daemon-reload or show
failed) or gave no clear state for the unit, ...)`. The host has a Worker unit
and one of these happened:

- A `daemon-reload` or `systemctl --user show` failed, or the answer missed a
  property, repeated one or contradicted itself. Nothing was stopped or
  started there, and `restart` stops no Worker on any host.
- The manager could not load the unit file. `dgxm up` then leaves the running
  Worker alone; `dgxm down` still stops a Worker that this unit runs, and
  `dgxm install-service` writes a new unit. When the Worker runs outside that
  unit, systemd refuses the stop, and `down` prints its reason and these steps.
- The stop or the start ran, and the manager did not say afterwards what the
  unit does. The command reports neither `down` nor a started Worker, and a
  start is not undone, as the Worker may run.

Check that host's user manager and the unit (`systemctl --user status
dgxm-worker.service` in a login shell there; a shell without
`XDG_RUNTIME_DIR` reaches no user manager), then rerun the command.

`dgxm up --no-sync` and `dgxm down` also read `UNKNOWN` when their script never
ran on the host, and say that nothing was started or stopped there. A `dgxm up`
that copies the package, as it does by default, names the same cause from its
check before the copy, and fails. `FAILED_WORKER_INTERPRETER` means that no
Python could be run at `cluster.python`, and `FAILED_LIFECYCLE_LOCK` that the
lifecycle lock could not be taken; the end of the line is the last error the
host printed, and
[#113](#113-lifecycle-commands-refuse-with-policy_stale-after-a-policy-edit)
names both. `the start did not answer within 285 s` is no failed start (a
verified update waits 75 s, `dgxm install-service` 185 s): it may still finish
on that host, so read `dgxm status` before you start it again.

**Guided setup:** fix the named host or prerequisite and rerun the dry run; do
not add `--apply` to make a blocker go away. The plan's `remediations` list
gives the step for many blockers: `probe_failed` and `transport_unavailable`
mean the host did not answer the probe (`probe_failed` adds the host's last error
line when it gave one), `rdma_port_not_active` that it has no
active RDMA port, `artifact_N_unreadable` that a host could not read the file
or it changed during the read, and a `config_folder_...` blocker that the
folder for the cluster config, or one above it, is not safe or not usable.
`host_N_location_unknown` means that this machine cannot tell whether that host
is itself: the name in `--host` does not resolve here, as with an alias that only
`~/.ssh/config` knows, or `ip -o addr` fails here. Pass the host's IP address or a
name that resolves here, or add the name to `/etc/hosts`.
`host_N_other_account` means that the host is this machine and its entry names
another SSH user: leave the user out, or run setup as that user. When one of the
two becomes true only between the plan and the apply, setup with `--install-service`
ends `failed` with `service_target_refused` and nothing changed; without that option it
writes the config the plan showed and touches no host. An error that stops the apply prints
its reason on stderr as `setup stopped: <reason>`, and `service_source_unknown` does so
too when the dgx-monarch code on this machine could not be read. When the undo itself
ends in an error and something may be left, the line is
`setup could not finish taking back what it installed: <reason>`. For
an ownership conflict, stop and inspect the existing unit, enablement and
source deployment, then use verified update where it applies, or retire or move
the legacy managed source by hand, before retrying. `config_lock_unavailable`
means another cooperating config operation is active or the private lock state
is unsafe; let the operation finish or inspect that state, and do not run
competing config writers. `service_activity_busy` means that a ComfyUI with
this pack answers, or that a process that looks like ComfyUI runs, whether it
answers yet or not; stop it first. `service_activity_unknown` means process
enumeration was incomplete, or a ComfyUI that setup does not count, such as one
started as plain `python main.py`, gave no definite answer
([#70](#70-dgxm-update-gate-or-top-misses-a-comfyui-driver-on-a-custom-port)),
and `service_ownership_unknown` means setup could not prove the exact source or
unit it would change; neither authorizes config publication.
`service_activation_unknown` means that a host did not get a Worker that runs
and listens. Setup prints the reason for that host. With the status `failed` it
has taken its service back; with `partial` something may be left there, and
setup prints the commands that remove it
([INSTALL](INSTALL.md#recovery-after-an-interrupted-setup)).
`verification_unknown` means doctor or smoke transport, evidence or cleanup was
incomplete after apply. A critical doctor check that got no answer, because ssh
was lost or timed out, counts here and not as a failure: setup names the check
and the `dgxm doctor` command that asks again. In that state setup leaves the config and Worker
services in place, attempts no optimistic compensation, and records a partial
top-level result with `unknown` receipt steps. Inspect the named evidence
before deciding whether to stop, repair or retry. `verification_failed`, by
contrast, is exact negative evidence with settled smoke ownership, and may
compensate the owned services and roll back the config. After an interruption,
keep the private output and inspect the config, unit, source and receipt state.
The complete plan, confirmation, recheck, ownership, verification, compensation
and settlement rules are in [INSTALL.md](INSTALL.md#guided-multi-node-setup);
the profile mapping and Gate digest effect are in
[CLUSTER.md](CLUSTER.md#guided-setup-profiles).

**Safe doctor repair:** if a safety recheck refuses, apply the named non-file
remedy by hand. If receipt publication fails, inspect the config mode first:
permission tightening may already have happened even though doctor did not
rerun and the command returned nonzero. Keep the failure output, repair the
private receipt destination, then run doctor again. The narrow contract is in
[INSTALL.md](INSTALL.md#safe-doctor-repair).

**Verified update:** use the receipt's last stable step to find the uncertain
boundary. After an ambiguous stop, switch, compensation, start or driver
commit, do not start a possibly mixed cohort by hand; inspect per-host release
links, release identities, pin payloads, and all-rank source and status
evidence first. An interrupt may leave no receipt, so keep the private terminal
log. Smoke cleanup owns only its ProcMesh and never calls `hosts.shutdown()`;
attach auto-heal can restart an unhealthy Worker service within the lifecycle
authority already granted. Recognized legacy units are migrated
under an installation journal; an edited unit or override is not adopted.
If ownership or installation readback is unknown, inspect the captured unit,
source link and journal before retrying. Keep the retained controller snapshot,
prior releases and transaction evidence. A definite `failed` step stays
eligible for stop plus guarded compensation and restart; schema-v2 `unknown`
produces top-level `partial` instead and ends mutation. An unknown stop,
activation, target start, compensation or prior restart runs nothing more; an
unknown doctor, cluster smoke, exact readback or driver commit after target
start runs one `fail_closed_stop` and nothing more. Inspect each host before
you start anything. Preconditions and settlement are canonical in
[INSTALL.md](INSTALL.md#updating). After an update that succeeded, `<n> old
release slots on <host> were not removed this time (<why>); the next update
tries again` means retirement kept those slots back. The brackets say why:

- a process of yours uses one;
- a process of yours does not show which files it has open, such as the
  `sftp-server` of an open file transfer, which keeps every slot;
- the host hides the processes you may not inspect, which keeps every slot;
- the installation or its Worker could not be confirmed again before a removal;
- what an earlier removal left of the same slot is still there;
- a rename or a removal failed, for example on a file that is not yours;
- the 120 seconds for removals ran out.

The update itself is fine. Once the named process has ended, the next verified
update removes the slots; the rule is in
[INSTALL.md](INSTALL.md#verified-activation-and-recovery).

**Receipts:** a disclosure-reduced receipt is not automatically safe to
publish. Review it before sharing, and keep full private logs for omitted
details. The default and custom path rules, how the `setup_compensation`
counts tell an unchanged config from a rolled-back one, and every no-receipt
and partial-publication case are in [INSTALL.md](INSTALL.md#operator-receipts).
When a command says the receipt may be on disk at a path, its write failed
after the receipt was published (setup's result code reads
`receipt_write_unknown`, or ends in `_receipt_write_unknown` for a setup that
was refused or failed): read that file before you rerun anything.

The [operator checks](VALIDATION.md#operator-checks) cover readiness, repair
(including refusal during a conflicting operation), guided setup and its
two-rank smoke test, and verified updates on the colocated two-Spark layout. A
stopped Worker correctly blocked status and the Doctor Worker-row adapter, and
the same service was then restored; this was not a full Doctor run. The record
includes update successes, refusals before changes began, and rollback results.
These results do not change
[#75](#75-native-rdma-fails-at-qp-rtr-because-the-two-ends-selected-different-rails):
native latent RDMA stays off by default with native cancellation and fabric-failure recovery untested, while ordinary dual-Spark
NCCL rendering and actor-message latent return stay available.

## 77. A Chroma, Omnigen2, or Z-Image USP render refuses a mask or sequence length

**Symptom:** a sequence-parallel render raises `UnsupportedModelError` saying
that it carries an effective attention mask, which the sharded kernel cannot
apply, or that a sequence length is not divisible by the sequence-parallel
degree and the adapter requires exact divisibility. On Omnigen2 it says that the
tokens of one model call add up to a number that the GPUs cannot share, and on
Wan-Animate 2 that a frame of that picture size has a number of patches they
cannot share. The mask refusal covers
Flux, Flux 2 and LongCat-Image as well as Chroma and Radiance. On those it
occurs before sampling, or, without a cfg split, at the step where an entry
with a step window first runs. The other refusals occur before distributed
denoising.

**Cause:** the USP kernel takes no arbitrary attention bias, so the Flux family
(Chroma, Radiance, Flux, Flux 2 and LongCat-Image) and Z-Image cannot keep a
real caption or joint attention mask on a sharded forward. ComfyUI's Apply
Style Model node attaches such a mask to the Flux family's conditioning when
its `strength_type` is `attn_bias` and its strength is not 1.0. It attaches it
to the one prompt it is wired to, and on uly2+cfg2 that prompt reaches one cfg
group only. So the driver reads both prompts before dispatch, and each Worker
rank reads them again after the load and before sampling, for a checkpoint
header the driver cannot read. Every rank then refuses alike and the next
render runs on the same fleet. Without a cfg split, a mask that may never reach
the model is left to the forward, where every rank refuses alike: one on the
negative at CFG 1.0 or of a two-model guider, or one on an entry with a step
window. A render that takes no step calls no model, so it returns its latent
with the mask in place: a schedule of one sigma that is 0, a denoise of 0, or a
KSampler Advanced stage that starts at or past its last step. Sampler Custom
returns the latent on both outputs, with no load, for a schedule without one
sigma, which Basic Scheduler and Split Sigmas Denoise give at a denoise of 0 and
Split Sigmas gives past the end. A schedule of one
sigma above 0 takes no step either, but adds that much noise to the latent
first, as ComfyUI does. A single 1.0 on a flow model, which every Flux-family
model is, refuses class P instead: ComfyUI's scaling divides by zero there. The `ddim_uniform`
scheduler can give more steps than asked, and one from a node pack may, so with
those a cfg split still refuses a stage that starts at or past the asked steps
and has a later end. No hardware test has reached the scan of both prompts.
Separately, an adapter with no named evidence for excluding a
synthetic divisibility-pad row from attention refuses a stream whose row count is not
a multiple of the degree: padding and trimming only at gather would leave the pad row
as a real key in every block, so the runtime refuses instead of returning a
finite output whose accuracy has not been checked. Two families refuse this way.
The driver refuses before the first step: with layout `auto` before any Worker
loads the model, while with a fixed layout the loader node may have loaded it
already. A prompt with a step range, an area or an input that the count does not
know is not counted there; the Workers
refuse that one at the first step that runs it.
Omnigen2 refuses on its one joined ring stream: the text, reference
image and picture tokens of each prompt must add up to a number that the degree
divides, an even one on two Sparks. Wan-Animate 2 does on the patches of one
frame, width / 16 times height / 16: 720x720 has 45 times 45, which two Sparks
cannot share. Chroma, Flux, Flux2 and LongCat each
declare a pad-exclusion check: they pad the stream and remove those rows before
every kernel call (docs/ADAPTERS.md). The Flux, Flux2 and LongCat tests passed
every check for the tested padded shapes; Flux 1 Schnell has no leg of its own
and stays unmeasured on a padded stream.

**Fix:** for an effective mask on the Flux family, use `cfg2` on two GPUs where
the render has a negative prompt and CFG above 1.0, or a true one-GPU run with
`mode=local` and `gpus_per_host=1`; ComfyUI's own forward runs there and honors
that mask. On four GPUs `cfg2` adds data parallelism, which needs an even
batch. Z-Image has no supported topology for an arbitrary mask, because its
stock Lumina forward clears `cap_mask`. Use mask-free conditioning; standard
asymmetric prompts under pure cfg2 take the exact trim path, but do not
treat `single` as proof that an arbitrary mask was kept. For an unmasked USP
render, choose a topology whose SP degree divides every applicable stream, or do
what the error names:

- **Omnigen2 at a CFG above 1:** set `topology` to `cfg2` on the Init node. Each
  Spark then runs one prompt whole, so every length works and the prompt stays as
  you wrote it. `auto` does this by itself for an FP16 file below 1.2 MP where the
  two prompts encode to different text rows. For a BF16 file and for larger
  pictures it stays on `ring2`, because cfg2 was not measured there. Two prompts of
  the same length can round differently on cfg2 than on one GPU, so there the
  choice is yours. `cfg2` needs an even number of GPUs, and on four Sparks it adds
  data parallelism and needs an even batch. `auto` gives a single picture `ring4`
  there, whose total must be a multiple of 4. If it is not, use a cluster file with
  two Sparks, one GPU, or a prompt of another length.
- **Omnigen2 at CFG 1.0:** use one GPU: topology `single` with `mode=local` and
  `gpus_per_host=1`.
- **Wan-Animate 2:** set the width or the height to one of the sizes the error
  names, in the Upscale Image nodes too. One GPU renders every size.

Do not drop a real mask to silence the guard. A padded shape needs an
exact pad-row exclusion contract plus a named fidelity campaign, which Chroma
and the three other flux-family members carry. That contract has one limit:
the exclusion applies at a full-sequence point only Ulysses has, so a padded
stream on ring or hybrid raises the waivable class K `ring_pad` card
(entry [#21](#21-sequence-length-needs-divisibility-padding--ulysses-only-on-ringhybrid)) instead of rendering. It fires before any collective, so the
render stops instead of hanging. These divisibility refusals are not
accuracy-waiver cards.

## 78. The dashboard records `UNKNOWN`, or mesh reset says busy or outcome unknown

**Symptom:** after pausing or scrubbing `dgxm top`, a slow live response does not
appear. A malformed poll creates an `UNKNOWN` tick, or only the run block says
`run story unavailable (Type)`. The retained-pool number can hold its previous
value for up to a minute, or read `pool unknown`. In the browser, **Reset
attached mesh** can say `attached mesh busy; wait`, `reset already active;
wait`, or `mesh outcome unknown; inspect` instead of quickly returning to its
idle label.

**Cause:** each of these fails closed: none publishes what it cannot prove. A
poll started before timeline navigation is stale even if the user returns to
`LIVE` while it is in flight. Normalization and run-narration failures are
isolated, so stale READY data or one broken panel cannot replace current
uncertainty. The local retained-pool scan has a 0.5-second budget. One that
runs out of it keeps the last complete value for up to 60 seconds instead of
publishing a partial `/proc/*/smaps` sum; one that fails in another way leaves
the pool unknown. Mesh reset runs one at a time and is rate-limited; a
timed-out HTTP request does not prove that its background lifecycle operation
stopped, so the gate and visible outcome stay until that operation settles.

**Fix:** for the TUI, return to `LIVE` and wait for the next fresh poll. Treat
`UNKNOWN` as missing evidence; inspect `dgxm status --json` and the driver log
instead of assuming the previous green state still applies. A narrator-only
error does not invalidate the other panels. For mesh reset, wait while a render,
lease, or already accepted reset is active. A reset refused for live work stops
nothing, and the `/dgxm/recycle` route answers it with HTTP 409 and a retryable
result naming that work. Do not send repeated resets after a
timeout or unknown outcome. Inspect lifecycle status and retry only after the
accepted operation has settled or a definite non-timeout ordinary failure
grants a later fresh cleanup attempt. A reset skips the workers' model unload,
and the process stop frees the weights instead, so a stop that times out leaves
those processes holding their weights. While the Worker service they belong to
runs, `dgxm reap` skips them: it ends only processes that no live Worker loop
or driver owns. Their own lease ends them once their driver no longer renews it
([#51](#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)). To clear
them sooner, finish or stop every other render on these Workers, then run `dgxm
restart`, which ends every actor on every host. An unexpected reset failure is
sanitized
in the browser; use the driver log for private diagnostic detail.

## 79. A cross-Spark render refuses because the ranks disagree about weight residency

**Symptom:** a world-2 render stops with a class C refusal saying the ranks
disagree about weight residency: at least one rank holds the model only
partially. Every rank raises the same message. Just before it, each box's
worker journal carries one line, `partial-load guard: local full_load=...
world=...`, and a box that reported `False` is short. ComfyUI's own line above
it says `loaded partially` on a short box and `loaded completely` on a whole
one. Under comfy-managed residency the guard's line says instead that ComfyUI's
dynamic loader reports no partial load: this check cannot see one there
([#62](#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses)).

**Cause:** ComfyUI decides how much of a model it can hold when sampling
starts, not when the file loads, and it decides per box against the unified
memory free at that moment. Two Sparks rarely have the same amount free, so one
can drop into the partial-load regime while the other does not. A partially
held rank streams and casts its offloaded blocks per step, so the ranks compute
different weights for the same step. The render does not crash: its ranks drift
apart. Measured on an LTX 2.5 bf16 transformer with a baked LoRA stack under
forced-stock residency: the cross-rank latent canary read 2.27e-03 relative
drift. The usual source of the pressure is a bf16 checkpoint whose LoRA stack
is baked with ComfyUI's full weight backup still held, which costs about twice
the checkpoint on every box. Under an FSDP preset, an older shard build itself
caused the pressure: it copied this rank's rows to the device straight from the
mmap'd checkpoint, the driver broke the mapping's copy-on-write under its pin,
and a family with any file-backed leftover (a replicated fp32 island, a scalar,
a matching buffer) held its whole shard again as anonymous host pages until the
model was dropped. The current build sends rows through a pinned bounce buffer
and the mapping is released before ComfyUI's load. The worker journal's `FSDP load: checkpoint mapping released` line names the copy-on-write bytes, and a
non-zero figure there means that defect is back, not a capacity fact.

**A stock resident is placed at load time.** ComfyUI sizes a stock model's
device copy at sample time, while the loaded file still sits on the host, so a
load the stock estimate allowed could partially load there. The store now runs ComfyUI's own full load when the stock load
finishes, and the stock memory estimate charges that placement's whole peak (2.1 times
the file plus the floor), so a box without the room refuses at
`cross_rank_capacity` before anything loads. A stock resident with a LoRA stack
baked through ComfyUI's weight backup (hot-swap residency, `lora_low_rss` off)
places at sample time instead and can meet this guard.

**Fix:** reduce memory pressure, then rerun. Load an int8 or fp8 checkpoint
in place of bf16; turn `lora_low_rss` on so the stack bakes and the weight
backup is freed; or run the shape on a single box, where a partial load is
ComfyUI's ordinary correct behavior and nothing can disagree with it. Where the
driver had turned `lora_low_rss` off for a render with a LoRA stack, the
refusal in most cases also says why, and what gives the setting back where
something does. The refusal is not waivable and has no card: going ahead would
authorize ranks that compute different weights. The mesh survives it. The lease
is consumed, not abandoned, so the next render dispatches on the same fleet
with no recycle.

ComfyUI's own sample-time estimate can also exceed the box before any rank
loads, and then ComfyUI offloads every weight on that box (entry 91 shows one
such checkpoint). The render-memory preflight refuses that case before
dispatch, and its refusal points here. It refuses at world 1 as well, because
the estimate is per box, so the single-box remedy above does not answer it:
reduce the resolution, frame count or batch size, or use a smaller model. A
lower-precision file of the same model does not lower the estimate, which reads
shapes and no weights; it helps only where the available figure is the room
left with the model's weights loaded. Where data-parallel ranks split a batch,
the estimate covers one rank's share of it, and the refusal says so: "for one
data-parallel rank's 4 of the 8 latents in this batch". A sequence-parallel or
cfg-parallel rank samples the whole batch and is priced at all of it. Where the
load first drops an old model, the reading counts what that drop frees beyond
the new model's own size, and the refusal then reads "available once the old
model is dropped and this one's 16.9 GiB is loaded"
([#53](#53-a-render-failed-and-the-panel-is-asking-for-one-click)). Before it
refuses, the driver unloads the models ComfyUI holds on the driver host and
prices again
([#56](#56-minimax-h3-render-refused-activation-footprint-preflight)).
It runs only where a Worker is on the machine that runs ComfyUI.
`DGXM_DISABLE_ACTIVATION_PREFLIGHT=1` on the driver is its only bypass.

**A render that Sparks share is priced with its model.** Under `auto` the model
loads after this check. Where the Sparks then share the render, by `auto`,
`uly2`, `ring2` or `cfg2`, the check adds the model's file, 9 GiB that a Worker
holds beside it, and the reserve (5 GiB, or `uma_reserve_gb` where that is more)
to ComfyUI's estimate. The refusal then reads "a Worker that shares a render
holds about 9.0 GiB beside its model" and names what would fit: more free
memory, a smaller file, a smaller picture or clip, or one GPU. Each is named
only where the load itself fits too. Without slab a load needs 2.1 times the
file plus 5 GiB (for MOSS-Image plus `uma_reserve_gb` where that is more), which
can be more than the render: FLUX.1 dev needs 37 GiB for a 1024x1024 picture on
two Sparks and 51.6 to load, and the refusal then says both. It does not ask for
more free memory than the box has in all, and where nothing that it can name
would fit, it says that. Here a lower-precision file does help. `dp2`, `single`
and one GPU are priced as before, and so are a model the Workers hold already
and one that ComfyUI manages. LTX and MiniMax H3 have a price of their own
([#52](#52-driver-side-footprint-preflight-refused-a-render),
[#56](#56-minimax-h3-render-refused-activation-footprint-preflight)).

The 9 GiB comes from first renders on fresh Workers without a LoRA. Workers that
have rendered another model hold most of it already, so there the check asks for
up to about 10 GiB too much. The second model of a Wan 2.2 14B render is always
such a case. So is a change between two FLUX.2 dev files, and there the room of
the old model is not counted either, because it is on slab. Recycle the Workers
first, from the DGX Monarch panel or with a Clear VRAM node set to `recycle`.

The check does not see everything. It reads the free memory of the machine that
ComfyUI runs on, so it runs only where a Worker is on that machine, and it does
not know what the second Spark has free, for example
with a language model running there. And under an explicit preset such as `uly2`
the model is as a rule loaded before the check runs, so its size is not checked
here. ComfyUI's estimate can also be too low for a long clip.

**A render with UltraTex token masks is priced at the rows it holds.**
ComfyUI's estimate counts every token of every view, of the normal atlas and
of the reference, while its own Flux forward drops the background tokens
before the blocks. On 2026-11-11 six views at 2048 a view on FLUX.2 Klein
Base 9B were priced at 212,992 latent cells, 81.1 GiB, where the masked call
held 90,597 rows, 34.5 GiB at the same factor; four views were priced at
68.7 GiB for 57,597 rows, 21.9 GiB. At six views, with 75 and 81 GiB available, each rank of
a uly2 pair offloaded most of the 17 GiB model and this guard refused, and a
one-GPU Worker offloaded all of it. A Worker now hands ComfyUI's estimate the
kept counts for the length of ComfyUI's own `prepare_sampling` call
(`actor/held_rows_price.py`), at every world size, and logs one line that
starts `held-rows price:` with both figures. It prices each prompt as its own
call and takes the largest. Those graphs wire the negative from the bare
prompt, so it carries no masks and its call holds the whole latent: 98,304
cells, 37.4 GiB at six views, and 65,536 cells, 25.0 GiB at four. A negative
that carries the UltraTex conditioning drops the same tokens, and the price
is the 34.5 and 21.9 GiB above. The factor, the reserve and the load decision
stay ComfyUI's, so a box that cannot hold the model at that price still loads
partially, and a pair still refuses here. On dev `dcdbc26` on 2026-11-11 (the
first Spark under its stability clock cap, max 2100 MHz, highest reading 2093
MHz) a pair rendered six views at 2048 with both ranks logging the 37.4 GiB
line and loading whole, and with 60 GiB left on the first Spark the same
render refused here, as it should
([VALIDATION](VALIDATION.md#release-build-passes)).

**ComfyUI also picks each model call's batch per box.** It runs cond and
uncond as one call only when its estimate of that call, times 1.5, is under the
box's free memory, so a short box could run them as two calls while the other
ran one. Under Ulysses, ring, FSDP or cfg-parallel the ranks then wait on
collectives of different sizes until the stall guard or the sample deadline
ends the render: no refusal, only a stall, with one rank's collectives carrying
twice the other's elements. Every
rank now reads the leanest rank's free memory for that choice, one 8-byte
exchange per model call, and each box's worker journal says so once per
process: `cond batch agreement: ComfyUI's cond batch rule reads the leanest
rank's free memory on every rank`. On 2026-11-05 the Wan 2.2 text-to-video
template that had stalled 600 s on 2026-11-04 sampled 10 steps per stage with
the head held near 12 GiB for two minutes of stage 1, lowest 10.6 GiB, and
the sibling near 68 GiB, with no stall,
and the exchange's cost was below what one-step samples resolve
([VALIDATION](VALIDATION.md#evidence-wan-2-2-t2v-high-low)).

**When the short rank holds a slab or an FSDP shard,** read the load lines
first. Both builds put every weight on the compute device without ComfyUI's own
load running, so ComfyUI's weight ledger would read zero and it would ask for a
whole model of free memory at sample time for bytes the box already holds.
The fresh load declares the residency to ComfyUI, and the
worker journal carries two lines for it at load time. ComfyUI writes the first
from inside the load the declaration asks it to run: `loaded completely; N MB
loaded, full load: True`. The pack writes the second: `resident ledger:
declared N GiB of slab weights to comfy...` (`fsdp shard weights` for a
shard). Where nothing was declared there is no ComfyUI load line, and the
pack's line reads `resident ledger: ... left undeclared (reason)`, naming why.

A declared rank prints no load line when sampling starts, because ComfyUI takes
its early return for an already-loaded model and that return logs nothing. The
sample-time evidence is the guard's own line, `partial-load guard: local
full_load=True world=2`, on each box.

Three shapes tell the cases apart:

* `loaded partially` at sample time with no declared line above it, and a
  loaded figure well under the model size: the zero-ledger case. The `usable`
  figure on that line is what ComfyUI had left to spend, not the size it asked
  for. Check why the declaration was skipped.
* `Unloaded partially: X MB freed, Y MB remains loaded` at sample time after a
  declared line. ComfyUI has the weights but not the working set, so it gave
  weights back. The fixes above apply: a smaller checkpoint, a lower
  resolution, or more free memory on the short box.
* a declared line, no load line at sample time, and `local full_load=True` on
  both boxes. Nothing is wrong; this is what a declared render looks like.

## Power-user escape hatch

When the node surface is not enough, use what the integration owns and can
stop:

* `dgxm top` ([TUI.md](TUI.md)) and the DGX Monarch sidebar panel;
* `/dgxm/telemetry` and `/dgxm/metrics` on the ComfyUI port, which include
  the live handoffs, leases, poisoned owners and the native-return latch;
* a bounded `dgxm diagnostics` capture
  ([CLUSTER.md](CLUSTER.md#monarchdiagnostics));
* with `[monarch.diagnostics] metrics = true` and an `otlp_endpoint`, the phase
  metrics and the ownership occupancy gauges in your own collector
  ([CLUSTER.md](CLUSTER.md#monarchdiagnostics));
* for each completed native return in a normal render, the `native return:`
  log line, which splits the Worker's pack and the driver's read into phases.

Monarch's own services stay blocked: `enable_telemetry`, `Job.profile`,
`monarch query`, the Monarch dashboard and the mesh admin agent that
`monarch tui --addr` reads. All but the admin agent need a Job around the
persistent Workers, which would make a second Monarch client attach to them and
push its config to their host agents (`monarch query` can also read files that
such a Job's telemetry saved). Telemetry also spawns a proc mesh on
every Worker host and stops it only on a best-effort basis, and the dashboard,
when enabled, binds every interface. The admin agent needs no Job and can bind
loopback, but it has no stop handle and, as far as its Python surface shows,
ends only with the process that started it. Periodic
snapshots, once started, can be neither changed nor stopped short of ending the
Job. So dgx-monarch has no
inspector mode for them, and you should not start them by hand against a live
fleet. [DESIGN.md section 5.8](DESIGN.md#58-progress-logging-observability)
cites each fact in the 0.8.0 wheel, read on 2026-12-28.

An inspector session that dgx-monarch can own needs four upstream changes: a
stop on the admin agent's handle, a stop for periodic snapshots, telemetry that
does not spawn procs on the hosts, and an attach that does not push the
client's config. A bind host
for the dashboard would also let that session include it.

## Never disable DynamicVRAM in stock ComfyUI on a Spark

Measured on a single GB10: krea2-class 24.5 GiB bf16 DiT plus 7 LoRAs, 20 steps
at 1024, identical flags, page cache prewarmed.

| | dynamic (default) | --disable-dynamic-vram |
|---|---|---|
| warm render | 76 s | 238 s (3.1x slower) |
| GPU-attributed after load | 40.3 GiB | 8.6 GiB |
| retained allocator pool | 0 | 19.7 GiB |
| anonymous memory | 5.3 GiB | 41.8 GiB |

Without comfy-aimdo's DynamicVRAM, ComfyUI falls back to its legacy VRAM
estimator, which misjudges unified memory and drops to offload streaming
without saying so: only about 8.6 GiB stays resident, and the rest of the model
moves through the offload path on every step. On a Spark the disable flag does
not mean "classic full load"; it means accidental lowvram mode, at 3x the
render time, plus, in a process started without `MIMALLOC_PURGE_DELAY=0`, the
retained one-model-sized allocator arena that the legacy
load path leaks (the "pool" segment in `dgxm top`). That arena returns to the OS
only when its process exits, which in stock ComfyUI means a restart. The Worker
loop and `scripts/comfy-driver.sh` set the variable, so freed memory goes back at
once ([#146](#146-a-worker-keeps-a-dropped-models-host-memory-and-the-next-load-is-priced-short)).
For dgx-monarch workers the ClearVRAM node's `recycle` level and the panel's
**Reset attached mesh** button stop the actor processes, which
frees the model and whatever they retained together, and the next render attaches a
fresh fleet.

DynamicVRAM can run inside Monarch workers. Its background threads were tested
starting, running beside concurrent endpoint calls and joining cleanly. The
integration depends on funchook patches to the loaded libcuda library. Enable
it with the Init `comfy_managed` widget; it is opt-in, supports no LoRAs, and
has not had a sustained multi-prompt test
([#62](#62-comfy-managed-residency-what-the-comfy_managed-widget-does-and-everything-it-refuses)).

The default worker-side answer is the Init `slab_weights` widget (zero-copy
shared-memory weight residency, docs/VALIDATION.md): with it on, a worker shows
pool 0 like stock DynamicVRAM (0.0 vs 20.7 GiB dirty in the same process),
loads in about 20 s, renders with identical output, and returns the model's
memory to the OS as soon as it unloads.

### Single-box LoRA swaps under stock DynamicVRAM are fast and exact

Measured on the same setup: a strength change re-renders with about 10-14 s of
overhead, and the swapped image is pixel-identical to a fresh load at the same
strengths. Compare pixel arrays, not PNG file hashes: ComfyUI embeds per-run
metadata in the PNG. Single-box users do not need this stack for memory or swap
speed; the README's [What we measured](../README.md#what-we-measured) says what
the pair gains.

## 80. An LTX attenuated guide refuses on ring or hybrid

**Symptom:** an LTX 2.5 image to video or first-and-last-frame render with a
guide strength other than 1.0, or with a connected `attention_mask`, stops with
a class P refusal before any pixels. It names a pure-ulysses topology and
`single` as the alternatives. Pure ulysses renders the same graph.

**Cause:** LTXVAddGuide records one entry per guide. When a guide asks to be
weakened or strengthened, comfy turns those entries into an additive
self-attention bias so the noisy tokens and the guide tokens attend each other
at a chosen weight. Two settings ask for it: a strength other than 1.0, and a
connected `attention_mask`.

Comfy never builds a dense mask for that. It splits the query axis into the
noisy tokens, the tracked guide tokens, and anything after them, then attends
each group against the whole sequence under its own weights. Ulysses
re-expresses that exactly: after the head scatter every rank holds the whole
token axis for a subset of heads, and the weights do not vary by head, so each
rank applies the same groups to its own heads. Ring cannot. Its ranks see the
keys one block at a time, and the kernel that walks those blocks takes no bias
argument, so there is nothing to hand the weights to and nothing a waiver could
grant.

**Fix:** run a pure-ulysses topology. On a two-rank fleet that is `uly2`, which
is also what `auto` picks for LTX at every canvas size. For a stock one-GPU
run, use topology `single` (`mode=local` with `gpus_per_host=1`), where comfy
applies the bias itself; `cfg` topologies also run stock attention per rank, so
they take an attenuated guide unchanged. That holds for a latent of video
alone: one that packs video with sound, as the shipped guide graphs do, refuses
`cfg2`, `dp2` and, on two Sparks, `single` at any strength (#16).

Setting strength to 1.0 on every LTXVAddGuide and leaving `attention_mask`
unconnected lifts this limit, on ring too: comfy then builds no bias.

The concat route has no such limit: LTXV Image To Video writes the frame into
the latent and sets no conditioning keys, so its own `strength` widget is a
noise-mask value, not an attention weight, and every value shards.

The refusal is rank-symmetric and decided from the request, so it retires the
sample lease consumed: fix the graph and queue again on the same fleet, with no
Recycle. This entry is a launch constraint, not a defect, and carries no
accuracy-waiver card.

## 81. Explicit slab residency still reads quarantined after a LoRA-only gate FAIL

**Symptom:** `slab_weights=on` refuses for one model and LoRA stack, and the
log names a persisted quarantine, but no check ever ran slab residency for that
combination. Rescue consent for the same combination refuses too.

**Cause:** older builds wrote an identity-gate FAIL verdict onto the
explicit-slab sibling contexts whether or not the check had exercised slab
residency. A failure that came from the lazy-swap leg alone therefore recorded
a FAIL against a capability nothing had tested. Those rows are sticky for the
same artifact bytes and terminal for the automatic path, so the quarantine
outlives the check that wrote it.

**Fix:** the gate writes a FAIL onto the sibling contexts only when the
cross-residency leg itself diverged, the only leg a check runs under slab
residency. Otherwise the preflight `RETESTING` rows stand: the sibling stays
denied and re-gates on next use.

**Recovery for a row already on disk:** capability-scoped ledger rows bind to
the running gate protocol and package version, so an upgrade that changes
either one retires the stale row. The rescue consent path reads the same
binding, so a retired row stops blocking the capacity ladder when it stops
governing the gate.

Consent ignores the rows this entry is about whatever version wrote them: a
stamped sibling row whose check never diverged on the cross-residency leg
records nothing about slab residency. Older releases read them, which trapped
the operator: the rescue consent is what lets the checkpoint load
slab-resident, so refusing it also blocked the one explicit check that would
overwrite the row.

On a version-pinned install, a stale row the gate still reads clears with that
check: add the Identity Gate node to the graph for that exact model, LoRA
stack, and residency policy, and run it once. An explicit check re-tests and
overwrites the row, where the automatic path treats it as terminal and never
retries.

## 82. A MiniMax H3 guide refuses at the loader node for its encode

**Symptom:** a graph with Add Guide for MiniMax H3 refuses before the model
loads, and the refusal charges a guide encode of 94 GiB at 1344x768, 67 GiB at
672x384, or, at 448x256, between 17 and 48 GiB depending on how many frames the
wall could prove. The image on that input is a single still.

**Cause:** Add Guide resizes its frames to the target canvas and encodes them
with the video VAE before the sampler runs. That encode grows faster than the
canvas area does. Measured on one DGX Spark, with the VAE already resident: one
frame at 1344x768 cost 13.6 GiB, five frames at 448x256 cost 16.2 GiB, five at
672x384 cost 66.9 GiB, and five at 1344x768 never completed, past 94 GiB.
Length was swept at the one canvas where a long clip completes, 448x256: 16.2
GiB at 5 frames, 33.4 at 22 and 47.5 at 39. Roughly a gigabyte a frame, so
length matters as much as a resolution step. The frames arrive on a link, so
the graph does not say how many there are.

**Known guide length.** A Load Image node names its file, so the capacity
check opens that file before the render and counts its frames. One frame takes
the measured still charge and the render proceeds. The check uses file
contents: an animated PNG, WebP or GIF reports its real count and takes the
clip charge, and a video, a missing file or a damaged one does not open at
all, which also takes the clip charge. Put a scaler or any other node between
the loader and the guide and the file is no longer named, so nothing is proved
and the clip charge stands.

**Fix when nothing can be proved:** start ComfyUI with
`DGXM_H3_GUIDE_FRAMES=1`. The capacity check then prices the measured still,
14 GiB at 1344x768 or smaller, and charges every other term as before. Any
value under 5 prices a still, because a batch that short anchors its first
image alone. A value of 5 or more prices a clip. Above 448x256 a clip
declaration buys nothing: the canvas price stands. At or below 448x256 the
declaration also picks a length bucket (5, 22 or 39 frames), so a short
declaration reduces the estimate from the 39-frame worst case used for an
unreadable link. A frame count proved from the file outranks the declaration
either way.

That declaration is a statement about the whole driver process, so a driver
started with `=1` believes it for every guide whose length nothing proves. Set
it for graphs whose sources hide their files, and leave it unset otherwise.

**Fix for a clip:** shrink the canvas *and* let the capacity check see the length. Five
frames at 448x256 fit beside the DiT and the text encoder, but only when a Load
Image node names the file or `DGXM_H3_GUIDE_FRAMES` declares the count. An
unread link at that canvas is charged the longest clip a run measured, 39
frames, at 48 GiB, and can still refuse. At 1344x768 no clip fits on this
hardware, which entry 83 covers.

`DGXM_DISABLE_DRIVER_PREFLIGHT=1` also clears the refusal, but it turns off the
weight, text encoder, VAE, reference and activation charges with it.

**The guide and the render activations.** Add Guide's encode ends before the
sampler it feeds starts, and ComfyUI with DynamicVRAM, its default, returns a
node's memory when the node finishes. So where every guide is a still whose
file proves it (a Load Image node naming a one-frame file straight into the
guide) and the graph shows that every guide encodes before every sampler, the
check charges the larger of the guide encode and the render activations, not
both, and the refusal's budget says which it charged. It charges both, and
says why, for a clip and for a guide whose length is only declared or unread,
when ComfyUI runs without DynamicVRAM (`--disable-dynamic-vram`, `--highvram`,
`--gpu-only`, `--novram` or `--cpu`), when a node that uses a model runs before
a guide (a second pass, or a guide image decoded from a render), when a sampler
can run before a guide, and with the pipeline or fleet sampler. A load that
fits says the same in the driver's log: its `loader footprint preflight` line
reads "charged as alternatives" or "charged together, because" and the reason.

**A refusal at Add Guide itself, on a re-queue.** ComfyUI keeps the UNET
Loader's output while nothing upstream of it changes, so after a render in the
same driver, a queue that changes only the guide's file, the canvas or the
length runs no loader, and its new encode would run with no charge before it.
Since 1.5.0 the driver prices that encode at Add Guide for MiniMax H3 itself,
where the loader did not charge it: on the canvas and frame count the node
holds, at the charge above, a clip with 1 GiB more, against MemAvailable above
the loader's floor (5 GiB, or the Init node's `uma_reserve_gb` where larger)
after ComfyUI's models are unloaded and the Workers' idle caches released,
where the driver may do either. Where ComfyUI runs without DynamicVRAM a clip
carries 6 GiB more, and a VAE ComfyUI does not hold is charged too. The
refusal is `[dgxm:C guard=driver_footprint_preflight waivable=0]`, starts
`Add Guide for MiniMax H3 with this 5-frame clip at 448x256 needs ... GiB on the
driver's box`, gives the room above the floor rounded down, says why it was
priced here (this graph was priced for this prompt without charging the encode
at its size, the loader has not priced this prompt, or another prompt ran
beside it) and that nothing was encoded, and then says what the driver unloaded
or released before it, only where it did. Use a shorter clip or a smaller
canvas, or free memory on the box.
Clearing the Sparks (Reset attached mesh) frees what the Workers hold there.
The same check prices MiniMax H3 Reference to Video's reference video
at 40 GiB, and the stock loader nodes' files
([#56](#56-minimax-h3-render-refused-activation-footprint-preflight)). Where
the loader charged a spend at its size in this prompt, and no other prompt has
run beside it since, nothing is priced, and the driver log reads
`the loader priced this prompt; nothing priced here`; it prices nothing either
in a graph whose DGX Monarch UNET Loader is not of a family the loader prices,
the family forced on the Init node (`family_adapter`) counting as at the loader.
A spend it admits logs one `driver spend price:` line with its charge and the
room it found. This is a new refusal for a queue that today renders only by
taking the box under its floor.

## 83. A multi-frame guide clip at 1344x768 takes the whole host down

**Symptom:** a guide clip at the full H3 canvas does not raise, does not
degrade, and does not finish. Load average climbs past 200, MemAvailable sits
near zero for tens of minutes, and the kernel eventually kills the process
with the highest `oom_score`, which is usually not the one that filled the
memory.

**Cause:** two things compound. The encode itself needs more than 94 GiB at
that geometry, which is more than a 121.6 GiB box has beside a DiT and a text
encoder. And ComfyUI's tiled-VAE fallback, built to rescue an encode this size,
never fires: it triggers on a caught CUDA out-of-memory error, and on GB10
unified memory there is no clean CUDA OOM to catch. The allocation succeeds
against host memory, the host exhausts, and the box thrashes instead of
degrading.

**Fix:** respect this measured hardware limit. Anchor a
still at this canvas, or move a real clip to 448x256. Entry 82 covers the
charge that refuses the clip before it starts, on a render queued from the
browser, and, since 1.5.0, the same charge at Add Guide itself on a re-queue
whose UNET Loader ComfyUI kept, so swapping a still for a clip and queuing
again in the same driver is refused before it encodes. A script that imports
the loader node and calls it directly hands the wall no graph, so that charge
never runs and the host thrashes as above. Entry 85 covers that caller.

## The Spark failure catalog

This catalog lists recurring GB10 failure modes from the community forums and
this project's own history. `dgxm doctor` checks the safe subset. It runs no
load test. The one GPU kernel it runs is a small Sage probe, which it runs only
when no other process holds the GPU (entry [#89](#89-doctors-sageattention-row-fails-its-kernel-probe-or-counts-fallbacks)). The other checks belong in a
maintenance window the operator controls.

### PD-stuck state

One USB-C power-delivery bug shows three ways: silent hard power-offs under GPU
load, renders suddenly ~3x slower after an OTA update, and "GPU reads 11 W at
44 C while a workload is running." A hard power-off leaves nothing in any log:
the absence of a kernel panic, Xid or OOM record across an unclean boot is the
signature. After a crash the GPU can stay pinned at ~650 MHz and 5-9 W across
normal reboots. `dgxm doctor` warns when the last 30 boot records hold a
reboot with no clean shutdown before it (row `unexpected shutdowns`). It leaves
out the oldest record shown when that is a reboot whose pair it cannot see: in
a full window of 30 the shutdown may lie past the window, and a wtmp with no
rotated predecessor starts at the install's first boot. When logrotate started
the current wtmp, which happens while the box is up, and `last` shows all of
it, a reboot as its first record does count: the boot before it ended without
a shutdown. A `/var/log/wtmp.1` left from before the current wtmp began, as a
reinstall that keeps the old one leaves it, makes doctor count the current
wtmp's first boot as unexpected until 30 boot records fill the window. Doctor reports its `GPU clock under load` row as **NOT RUN** and gives no
PD-state verdict. During a workload you already authorized, compare
its clock and power readings with a healthy host; do not start a diagnostic
load beside a render. The community-confirmed remedy is a full cold
power-cycle: finish or stop every render on that box, shut it down, unplug the
power brick at both ends for at least 30 s, then boot.
A plain `reboot` does not clear it. Some users also cap clocks
(`nvidia-smi -lgc`) as prevention. A cap costs speed: the head box of this
project's pair runs under a 2100 MHz stability cap, which cost up to about 4
percent of render time when measured
([BENCHMARKS.md](BENCHMARKS.md)).

### ConnectX-7 / cross-Spark fabric

* Dead rail after boot: the port reads DOWN and Disabled, both when its cable
  is out and when it failed link training, so the reading cannot tell the two
  apart. Check the QSFP cable and the port at the other end first. If both are
  good, finish or stop every render on the box whose rail stayed down, then
  reboot it. There is no software fix for a
  failed training; do not spend time on driver restarts. `dgxm doctor`'s
  `RDMA rails` row gives the same two steps. An InfiniBand port that reads
  LinkUp but not ACTIVE has a link and is not configured, usually because no
  subnet manager runs; a reboot does not help there.
* NIC vanished entirely (lspci shows the bridge but no Mellanox device;
  dmesg: "retraining non-functional downstream link"): full power cycle,
  not a reboot.
* Bandwidth halved with both rails UP (nccl-tests busbw ~15-17 GB/s
  instead of ~22-24): a known regression when the SoC firmware moves from
  the 10500 family to 10600. Check `fwupdmgr get-releases`; the community
  remedy is `fwupdmgr downgrade` to the prior SoC firmware.

### Everything else

* CUDA "operation not permitted" after a container idles for hours:
  restart the container; no host reboot needed.
* Sage or Triton silently ~20x slower with correct launch flags: the kernel
  fails on every call and comfy falls back to torch attention, logging
  `Error running sage attention` each time. Two common causes are missing
  Python development headers, which break Triton's JIT (install the matching
  `python3.x-dev`; doctor row `python dev headers`), and a stale-ABI Sage build
  after a torch bump. Doctor runs the kernel and counts the real fallbacks in
  `~/comfyui-monarch.log` (entry [#89](#89-doctors-sageattention-row-fails-its-kernel-probe-or-counts-fallbacks)). For a ComfyUI that logs elsewhere,
  count the lines that carry `Error running sage attention` and not
  `Unsupported head_dim`: a growing count means Sage is not running, whatever
  the flags say.
* Memory exhaustion can hard-lock the whole OS rather than OOM-kill the
  offender (still possible after firmware improvements). Prevention on this
  stack: `lora_low_rss` (on by default on a Spark) replaces comfy's full
  weight backup with references into the checkpoint file, and
  `uma_reserve_gb` warns when a model load or swap leaves less than that many
  GiB available and also refuses a driver-side weight load
  that would eat into it ([#52](#52-driver-side-footprint-preflight-refused-a-render)). For Docker co-tenants, set explicit --memory
  limits.
* One board sensor ("temp6") sits outside the fan curve and can reach 90 C+
  quietly; `dgxm doctor` warns on it, reading `/sys/class/hwmon` directly, so
  the check needs no package and runs on a stock Spark (entry #59).

## 84. A sol-attn render refuses with a waiver card, or stalls on its first call

The `SOL_ATTN_TAU*` attention kernels (tau 0.6, 0.7 and 1.0 ship as named
values; lower tau keeps more key blocks and runs closer to exact attention, and
in our [15 s
clips](BENCHMARKS.md#minimax-h3-speed-and-memory-by-clip-length-2026-10-29-to-2026-10-30-head-capped)
the three times sit within 15 percent of each other, with 1.0 fastest) are
approximate by construction and not identity preserving. A persisted panel
consent covers one tau on its combination: switching the widget to another tau
asks again, and the ledger's use row records which tau ran. Measured on a
two-Spark pair, the same seed and graph give a coherent, sharp video of a
different composition from exact attention. So it refuses by default; that
refusal is intended, not a fault.

Accept it the way any class-K waiver is accepted. In the browser the sidebar
offers a card; headless, submit once, let it refuse, then read the pending row
and accept it:

```
curl -sS http://127.0.0.1:8188/api/dgxm/consents        # read `pending`
curl -sS -X POST http://127.0.0.1:8188/api/dgxm/consent \
  -H 'X-DGXM-Action: consent' -H 'Content-Type: application/json' \
  -H 'Origin: http://127.0.0.1:8188' \
  -d '{"action":"accept","key":"<key>","id":"<id>"}'
```

If your ComfyUI serves another address or port, put it in all three places.
Then re-queue. Both ranks log KNOWN-WRONG MATH PROCEEDING UNDER WAIVER, the
driver logs RENDERED UNDER WAIVER, the output carries
`_dgxm_rendered_under_waiver`, and the gate ledger gets one `use` row per
guard. `DGXM_WAIVE_KNOWN_WRONG=sol_attn` on the driver is the headless
equivalent of the click.

**The first call of each shape is slow, and that is not a hang.** The kernel
compiles per shape and per configuration on first use, seconds rather than
milliseconds, worst at long sequences. A first render pays it once per shape,
and a resolution or duration change pays it again. Wait it out before
diagnosing a stall.

**Other refusals you may see, and what each means.** A render at
sequence-parallel degree 1 refuses because the model keeps ComfyUI's own
attention there, so the kernel would never run under a name that says it did.
A ring or hybrid topology refuses: the kernel returns no log-sum-exp for ring
ranks to merge. A family other than MiniMax H3 refuses with its own reason. A
box without the package refuses naming that box: the driver checks every rank
before it dispatches, because a rank raising inside a collective abandons the
render and strands its peers. The driver reads that answer from the Workers'
last setup, so an install alone brings the same refusal back. Install the
package into the Python that each named box's Worker runs, then click Reset
attached mesh in the DGX Monarch panel or restart ComfyUI. A checkpoint that
pins `comfy_kitchen_sol` on its attention modules raises no card under sequence
parallelism, because no attention call runs the pin there: the sharded
attention uses the widget's kernel, and the stock attention the pack leaves in
place (cross-attention, and the refiners and encoders every rank runs whole)
uses ComfyUI's default exact backend ([ADAPTERS.md](ADAPTERS.md) lists each
site). Under sequence parallelism the card appears only when the widget selects
Sol. A topology
without sequence parallelism keeps every stock attention call, so a pin runs
there as it does in stock ComfyUI. In a world of one GPU a checkpoint's own pin
asks nothing; elsewhere, and for a LoRA's pin, the render refuses with this
same card until the operator grants it
([#117](#117-a-render-refuses-because-the-checkpoint-or-a-lora-pins-an-attention-kernel)).

**The kernel is optional and is not a dependency of this project.** The opt-in
installer plans every configured Worker interpreter. First stop ComfyUI and
other GPU clients and retire their Attached meshes; idle persistent Worker
coordinators may remain running. Planning downloads/builds artifacts into
private per-host directories but does not install packages:

```bash
dgxm --config /absolute/cluster.toml sol-install
# If installed compiler dependencies need changing, explicitly name each one:
dgxm --config /absolute/cluster.toml sol-install --allow-change protobuf
# Review the exact per-host old/new versions, then use the printed token/digest:
dgxm --config /absolute/cluster.toml sol-install --plan TOKEN --plan-digest SHA256 --allow-change protobuf --idle-maintenance --apply
```

Use only the `--allow-change` names required by your reviewed plan. Torch,
Triton, TorchMonarch, xFuser, yunchang and NVIDIA CUDA runtime/NCCL library
changes are refused even with that flag. Compiler bindings (`cuda-python`,
`cuda-bindings`, `cuda-pathfinder`) may be added; replacing an installed binding
requires the same explicit permission as protobuf. Apply rechecks idle state,
installed versions, the commit recorded for a `sol-attn` that stays installed,
staged wheel hashes and protected runtime file hashes under the shared
lifecycle lock, installs the reviewed wheels with `--no-deps`, and reads back
the result. Existing file-ownership overlaps refuse. Neither mode
restarts services, installs system headers, repairs caches or rolls back an
uncertain/partial result. Keep clients stopped throughout maintenance; the lock
coordinates Monarch commands but cannot prevent a manual process launch.
Failed/unknown outcomes retain their private staging for inspection; do not
blindly retry a partially applied fleet plan.

A normal editable install may expose both installed `.dist-info` and source
`.egg-info`. The installer accepts only a matching version and a source
companion bound to the recorded editable project; file ownership still comes
from the installed distribution. If a duplicate remains unproven, inspect the
named distribution instead of deleting metadata or bypassing ownership checks.

An existing protected library may be a symbolic link to a regular file outside
the environment. Its link identity and target contents are preserved and
checked independently; that target never becomes an allowed installation or
uninstall destination. Directory links, replacement through a link, and
changing or unreadable link evidence still refuse.

The installer uses Sana revision
`71350faed59a6865173ddfd5a7d4471da4bde328`, CUTLASS DSL `4.7.0` and
`apache-tvm-ffi==0.1.14.post1`. For a separately managed environment, the
underlying manual package selection is:

```
pip install 'sol-attn @ git+https://github.com/NVlabs/Sana@71350fae#subdirectory=techniques/sparse_backends' apache-tvm-ffi
```

Two commits of the repository can carry the same version, and pip keeps a
`sol-attn` of that version that was installed without `-e`, whatever commit it
came from. The command above then keeps that package, and `dgxm sol-install`
refuses with "sol-attn is installed from another source commit". Run `python -m
pip uninstall sol-attn` with the Worker Python on the named host first, then
install or plan again. An installation from a wheel file, or from a local
folder without `-e`, records no commit, so neither pip nor the installer can
tell: uninstall that one too if you do not know what it was built from.

`apache-tvm-ffi` is required: the fast kernel needs it at run time, and the
package's own requirements do not pull it in. Without it upstream dispatch
selects the fast backend and then fails at call time, so a box that lacks it
refuses as if the package were missing.

**On a DGX Spark the fast kernel needs one dispatch entry.** Upstream matches
compute capability exactly and ships no `(12, 1)` key, so a Spark silently
runs the portable reference; every published Spark figure this project found,
including NVIDIA's own GB10 configuration, ran on that slow path. This project
adds the key when the device really is `(12, 1)` and both the cutlass DSL and
`tvm_ffi` import, and logs which backend it got. The DSL is the CuTe compiler
and no render refuses without it (the `dgxm doctor` row `sol-attn install`
warns), so a worker log reading `backend=triton` on a Spark usually means it
is missing: `pip install nvidia-cutlass-dsl==4.7.0` (the version measured
here) on every box, then read the backend again. Do not "fix" any of this by
forcing the reported capability to `(12, 0)`: the compiler then targets
`sm_120a` and every call dies with "no kernel image is available for execution
on the device". The gap is easy to miss: the two backends differed by about 20
percent end to end on the same graph, and two earlier runs were noted as the
fast path while they ran the portable one.
[VALIDATION.md](VALIDATION.md#evidence-minimax-h3-t2va-fl2va-ref2va-av) carries
the timings for the shipped recipe; it holds no record of that 20 percent or of
those two runs. Use
the logged backend to identify which implementation ran.

**Check every configured interpreter before selecting Sol.** `dgxm doctor`
reports detected packages, installed requirement compatibility (including
transitive protobuf constraints), and readable `Python.h` for each configured
worker interpreter. It reads package metadata without importing Sol or compiling
a kernel. A dependency conflict is advisory for this optional backend; it does
not make a stock `TORCH_FLASH` installation fail. Missing or unreadable metadata
is unknown, not proof of compatibility. The `sol-attn install` row names the
installed version and compares neither that version nor its commit with the
pinned one; hosts that differ read as two versions, such as `0.4.0/0.5.0`.
`dgxm sol-install` refuses one of the pinned version that records another
commit; an installation from a wheel file, such as its own, records none and is
taken by its version. Inspect requirements using that worker's
Python (`python -m pip check` is a useful broader check); satisfy the installed
packages' constraints rather than copying another machine's protobuf downgrade.
Review the package plan and preserve the working Torch/CUDA build.

A missing header needs the development headers matching that interpreter (for
example, `python3.12-dev` for a system Python 3.12); installing headers for a
different Python does not resolve it. Doctor also inspects the account-home
Triton cache candidate for an ownership/access blocker. This is bounded,
read-only evidence: it does not inspect existing cache children or prove that
compilation can write. It does not attest the running Worker/actor environment.
In particular, `TRITON_CACHE_DIR` exported in an SSH/login shell is filtered by
Monarch's Worker environment boundary and does not reach actors. Once
`compile_dit` compiles a DiT in an actor, torch inductor points that actor's
later Triton kernels at its own cache directory
([#14](#14-first-render-pauses-9-s-with-compile_dit-on)). Service `HOME`
and allowed cache settings may also differ from the diagnostic shell. Inspect
the actual service configuration when resolving cache problems; preserve old
caches and avoid recursive ownership changes or deletion during active work.
Other compiler caches and their runtime access remain untested.

After changing dependencies, wait for rendering and queued work to finish, then
retire the **Attached mesh** through its owning ComfyUI client (Reset attached
mesh in the DGX Monarch panel, or a ComfyUI restart) before attaching fresh
actors. Their imported packages and cached backend choice can otherwise
outlive the installation. This is separate from restarting persistent **Worker
services**; service maintenance needs its own explicit authority and idle checks.
Run Doctor again and inspect the new actor's `backend=... cute=...` kernel log.
Detected packages and observed prerequisites do not prove GPU compilation or
execution, and successful kernel execution does not establish full-render
accuracy. The explicit Sol accuracy waiver still applies.

**An optional compilation check is a separate GPU action.** While the cluster
remains idle, `dgxm --config /absolute/cluster.toml sol-smoke --idle-maintenance`
checks each configured single-GPU host with 4,096-token BF16 tensors. On GB10 it
requires the CuTe backend, checks finite output, and compares a full-KV dense
control with PyTorch SDPA (relative L2 at most 0.01). The reported backend and
measured error describe that kernel control only: no model is loaded, no video
is rendered, and no sparse-attention fidelity or accuracy waiver is granted.
Doctor never invokes this check. A timeout or missing host result is unknown;
inspect retained process state before attempting another GPU action.

**A first-use identity check does not run under this kernel, and that has a
cost.** The check compares residency, not kernels: every leg reuses one frozen
request, so both legs would run sol and the comparison could only measure the
kernel against itself, where a PASS would record known-wrong math as proven. So
the gate logs that it did not run and writes nothing, and no residency setting
is quarantined, because a kernel choice does not implicate slab or lazy-swap
residency. The stated limit that follows: with no PASS for that context, a sol
render on a risky combination (a LoRA stack, or slab residency requested) runs
under stock residency, which means baked LoRA and no slab. A memory refusal of
such a render says so and names an exact attention kernel, whose first use runs
the check, instead of the gate. Renders with no LoRA
and no slab request are unaffected. That limit stands until a cross-kernel
measurement verifies a tau. That instrument is separate from the check, and
this project does not ship one.

## 85. A script or harness fills the box although the loader wall exists

**Symptom:** a leg driven by a Python script, a benchmark or a test loads a
model that the same graph would have refused in the browser. MemAvailable falls
to near zero during the driver's load and encode stage, the box thrashes, and
the kernel eventually kills some other process. The driver log carries one line:
`loader footprint preflight: no readable graph, headless call`.

**Cause:** the loader-site capacity check prices the text encoder, the VAEs, reference and
guide encodes and the unspent render activations from the graph ComfyUI passes
with a queued render. A caller that imports the node classes and calls `load()`
passes no graph, so the capacity check charges the checkpoint weights and nothing else. On
a family whose driver stack is tens of gigabytes before any media, the term that
would have refused is the missing one. Nothing has failed when the line appears:
it describes the caller, not the checkpoint, and it is printed once per model
family per driver process. The capacity check prices only the families it holds a
driver-stack profile for, so a headless load of any other family prints nothing:
the capacity check never armed for it and had no stack to leave unpriced.

**Fix: gate capacity in the caller.** A direct node call cannot see the graph, so
the harness owns the budget. Run one model-stage configuration per process, wait
for the previous leg's process to be gone and MemAvailable back near idle before
launching the next, and record the reading each leg launched against.

**Or submit the graph.** A harness that has an API-format graph should POST it to
the driver's `/prompt` endpoint instead of importing the node classes. That path
carries the graph, so every term is priced and every refusal is typed and
readable.

Entries 82 and 83 cover the guide encode and the hardware exclusion behind it.

## 86. A render error says the fleet stalled, or a worker refuses with a poisoned CUDA context

**What happened.** One Worker failed inside the render, and its peer waits for
it inside a step that they share. An error that Python can catch (too little
memory in a model call, a kernel or a custom node that raises, a folder it cannot
write, a CUDA error) is reported to the driver at once, which names it. A Worker
that sends nothing more, because its process was killed or its GPU kernel never
returns, leaves the driver only silence, and its wait would otherwise last until
the hard timeout while the prompt queue holds. That is a stall.

**One Spark failed and the other waits for it.** The error begins with the box
and that Worker's own error, for example `On the sibling, this render failed:
PermissionError: ...`, and says which box needs that Worker and has not answered,
or that every Worker failed and no answer came.
The driver gave it 30 s and then stopped waiting, whatever the stall budget is.
Fix the cause that the error names; the journal of the box that failed
(`journalctl --user -u dgxm-worker.service`) names it too, with a traceback unless
it is a refusal or a failed load. The next render starts new Workers and loads the
model again. The ComfyUI log shows the cause first: the browser shows it once the
old Workers have stopped, which takes about 40 s more on two Sparks, and up to 30 s
more again in a KSampler Pipeline, which first lets its other renders end. On a
layout that shares out a batch (`dp2`) no Worker waits for another once sampling
has begun, so the healthy one finishes its own images before the error comes.

**The stall error.** The driver compares the fleet's progress stream against a
stall budget (default 600 s; `DGXM_SAMPLE_STALL_TIMEOUT_S` overrides it, and 0
disables the guard). A fleet silent past the budget is declared stalled with a
typed error, the mesh is marked defunct, and the next render respawns workers.
A KSampler Pipeline render that waits for its turn is silent too; its budget
starts when the driver starts to wait for it, however long the queue ahead of
it took. Fleet KSampler jobs have no stall guard. The eviction completes its
own teardown, so the session heals in place and no ComfyUI restart is needed.
The respawned workers hold nothing, so the next render loads the checkpoint
again, and the driver stops crediting them with weights they no longer hold.
Where a capacity estimate reads that credit, that render is charged for the
load it now has to pay for and can refuse where the one before it did not.
Raise the budget for graphs whose single step or cold load takes longer than
the budget without stalling. Each worker journal (`journalctl --user -u
dgxm-worker.service`, per box) names what its rank was doing when the stream
stopped.

**The poisoned-context refusal.** A sticky fault outlives its exception: every
later kernel in that worker process fails or corrupts. After any endpoint
failure the worker probes its own context once, and a dead context latches a
refusal on every later GPU endpoint in that process; a Worker-assisted VAE
decode unit declines on such a worker, and its own failure runs the same probe.
The probe allocates right after the failure, when the box may still be short of
memory, so a shortage the probe meets, whether the allocator or CUDA reports it,
latches nothing. A worker that has not run setup yet skips the probe and the
cleanup, so it never touches a GPU before setup picks its device. The refusal is untagged
because the decision is host-local and a mixed fleet can leave the healthy rank
mid-collective, so clearing it costs one Recycle (sidebar button, or
`POST /dgxm/recycle`), which respawns clean workers.

**What to look at next.** The first failure in the poisoned worker's journal is
the real defect; the stall and refusal report its consequences.

**A rank that fails while ComfyUI prepares its model for sampling** (after every
rank loaded) no longer leaves its peer to the stall budget: it still crosses
the exchange every rank makes there, with a failed vote, and re-raises its own
error, and the peer refuses at once with "a peer rank failed before sampling,
while it loaded the model or while ComfyUI prepared it". Under FSDP, which
takes no readiness exchange, a rank that fails or refuses before its first
exchange of the render votes the same way in the first exchange its peer
reaches, so two ranks that both fail early each answer at once. That box's
journal names the cause.

**A stall where no rank died.** If both journals show their rank alive and
waiting, and one rank's collective carries twice the other's elements, the two
boxes picked different cond batches from their own free memory; where a model
call is sharded, this release makes every rank take the leanest rank's batch
([#79](#79-a-cross-spark-render-refuses-because-the-ranks-disagree-about-weight-residency)).

## 87. A log line says the abandoned-lease wedge healed and the render paid a respawn

**What you see:** after a worker-side crash without a typed refusal, a later
render logs that it healed an abandoned lease and pays for fresh actors plus a
cold model load.

**What to do:** diagnose the original crash in the failed worker's journal.
The automatic reset addresses abandoned state, not the underlying defect. If
the retry also fails, follow the reported recovery; it does not loop.

**Why the lease stays abandoned:** a sample whose rank raised an error has
stopped. A collective call in Monarch 0.7.0 gathers a reply from every rank
before it returns, so the driver sees an actor error only after every rank has
replied (traced in the 0.7.0 source on 2026-10-14). A rank that raised after
packing its latent can still own the RDMA backing for it, so the driver keeps
the lease abandoned rather than released. The mesh row and
`SampleResultBusyError` say the sample may still own worker-side latent
backing, and `LifecycleBusyError` says it may still own a result or RDMA
descriptor of its setup generation. In four other cases the sample may still
be running: the driver stopped waiting after a collection timeout, an
interrupt ended the render before every Worker had answered, a worker died, or
one worker failed and another that needed it did not answer within 30 s. A Cancel
that every Worker answered ends the lease and keeps the fleet and its models,
unless a Worker that had finished still held its latent for RDMA return. Monarch
reports a worker
death at once, while the other ranks may still be inside the sample, for
example blocked in NCCL (DESIGN.md section 5.2).

**Automatic reset is limited:** it runs at most once per submit, only when
abandonment is the sole obstruction, with no active sample lease or pending
RDMA read. A Fleet queue now runs the same reset, once per queue and before its
first dispatch, and its log line names Fleet. The nodes that set the fleet up
before any render run it too: Init with an explicit topology, the UNET Loader
under one, and the BasicScheduler. Their log lines name the node, so changing
the checkpoint, topology or levers after a crash no longer needs a manual
Reset. Every path checks and resets the fleet it is about to use, not the Init
node's first fleet, so a later wedge in the same ComfyUI session heals the same
way. The ProcMesh stop must be
observed before the retry, the Fleet dispatch or the node's setup. When it is
not, every path raises a `LifecycleBusyError`. Active work is left
alone. An unconfirmed earlier stop keeps replacement blocked; supervision text,
a timeout, or a stalled channel is not proof that processes exited. In a
recovery test, a reported-dead worker remained alive for eleven more minutes.

**After worker death plus a timed-out stop:** the driver requests read-only
actor liveness on every configured host, over SSH remotely and locally on the
driver host. It checks actors, zombies, live ledger rows, and unidentified
processes. A host whose process table cannot be listed has counted nothing, so
it answers unknown: the liveness command prints no answer, exits non-zero and
says `cannot list the process table`. Unidentified includes empty command line
plus environment, and a process holding >=4 GiB with unreadable environment and
no Python module in
its command line. A named actor module is counted as an actor. A zombie counts
as gone only when its thread group is empty (`Threads: 1`); a zombie leader
whose other threads still run holds every page and counts as alive or
unknown, as does a zombie whose thread group cannot be read (since 1.5.0;
before, every zombie counted as gone). Stopped processes remain alive.
Since 1.5.0 a cluster host leaves out another Monarch program's actor
processes of the same user (a test run, a second tool), which kept a host
alive and every stop at its bound: a process whose parent is a live program
that is not a Worker loop, with no Worker loop above it, in that program's
own session (not adopted by the user manager), and with no row in the
host's ledger. The probe line names them (`foreign=N ... pids ...`), and
nothing signals them. Any process the check cannot place that way still
counts. A local fleet's check, whose actors are the driver's own children,
places no process that way.

A second ComfyUI with a fleet on the same Sparks no longer keeps this check
alive either (since 1.5.0; before, every render and Reset was refused for as
long as that other fleet stayed attached, or until this ComfyUI was restarted).
Actors that name another driver which runs now, on the same box as this ComfyUI
and not in another container, are left out, and the probe line says how many
(`others=N`). Actors with no such name, those of a driver that is gone, and
those of a ComfyUI with an older pack, on another box or in another container
still count: finish that other ComfyUI's work and press its **Reset attached
mesh**, or restart this ComfyUI. The automatic Worker restart
([#1](#self-heal-default-on)) and the check after a failed bring-up
([#69](#69-worker-bring-up-is-interrupted-during-spawn-rollback-or-client-lease-startup))
still count the second ComfyUI's actors too.

All hosts must report gone before the fleet is considered gone. Any live
process keeps it alive; incomplete evidence stays unknown. Either blocks
replacement. The check runs at Init attach, render liveness, and Reset:

* A `gone` result younger than 30 seconds can be reused; retirement rechecks
  its age.
* Each handle is probed at most once every two seconds. Alive/unknown results
  are not cached beyond that interval.
* Without configured hosts, one shared thread reads local procfs. A stuck
  read leaves later probes unknown instead of creating more threads.

A fleet-wide gone result retires the cached handle and permits one fresh fleet;
it never issues a second stop. If replacement setup fails, the new handle is
blocked and the error identifies its liveness-proven predecessor. The
replacement attach dials each loop's current id, so a loop that restarted
within the last day attaches at once
([#2](#2-every-attach-times-out-after-one-failed-attach)). It tries once, plus
once more if a loop moved to a new id during that try, and otherwise names the
restart recovery in [#101](#101-reading-the-attach-trace-after-a-cluster-attach-times-out).

Logs show every result as `liveness probe host=... answer=...` and
`liveness fold answer=...`. Release adds
`replacement latch released on liveness proof`, host names, and abandoned count.

**A timeout without worker death is different.** An operator Reset, clean
detach, or stall-guard eviction whose stop times out cannot be released by this
proof alone and gets no second stop. The render, panel, and Reset error
distinguish this state from the worker-death recovery above, and name two ways
out. Finish or stop every other render on these Workers, then run
`dgxm restart`: once every Worker loop serves a new proc id, the next
render or Reset reads that, takes the timeout for the worker-death one above,
and releases it when every host shows the old processes gone
([#2](#2-every-attach-times-out-after-one-failed-attach)). Or confirm the
workers are gone, then restart ComfyUI. While not every loop has a new id (one
host restarted, or an id that cannot be read), the latch stays: the probe's
answer alone never lifts it. A Reset that finds every loop on a new id before
its stop records the old fleet's death first, so its timeout is the
worker-death one from the start.

## 88. The first render of an FSDP topology refuses with a capacity figure and no proof

**What you see:** first-use FSDP proof refuses with a capacity estimate before
it can establish PASS. Clean-reload proof unloads/reloads every rank and
compares two renders; the refusal says the next load does not fit beside
other resident memory, often the driver's text encoder. This says nothing
about topology or weight correctness.

**What to do:** free memory outside this render's shards, such as another
model or the driver's text encoder (Clear VRAM, `include_driver=True`). The
estimate already counts this render's own shard pool, so freeing those shards
gains nothing. A smaller bf16/fp16 checkpoint may help; fp8/int8 still pays
the full-file bound below. Reset alone does not help because the estimate runs
after your next initial load. To render without proof, set Init's
`auto_gate=off` and accept its ordinary ungated status.

**Read where the refusal occurred:**

| Stage | Resident state and retry cost |
|---|---|
| Initial preflight | No shards unloaded or proof render run. The ledger records INCONCLUSIVE with `cross_mode: CAPACITY` and measured bytes; no verdict is cached. Free memory and requeue to re-estimate. |
| Reprice after baseline, or capacity refusal during proof | Shards have already been unloaded and a baseline may have run. Requeue repeats proof and its render cost. Only initial preflight preserves the starting residency. The reprice credits the baseline shards the cycle drops before it reloads, up to one share. It does not credit the baseline render's sampling reservations, though the cycle frees them too. A refusal there means the driver's text encoder, another resident model, or those sampling reservations leave too little. |

The least-free rank governs, after a credit for its resident shard pool. Every
load the proof prices follows an unload: the ceremony unloads your shards
before the baseline load, and the cycle unloads the baseline before the
reload. So the driver adds each rank's torch reserved memory, capped at one
share of the file, to its MemAvailable. The refusal and the driver log state
both figures: the GiB available and the GiB of resident shards the proof drops
first. An unknown world gets no credit. The price is the worker launch estimate:
known-world bf16/fp16 needs `(1/world + 0.08) * file + 5 GiB`; other precisions
or unknown world need `1.2 * file + 5 GiB` (DESIGN.md 5.4). The streaming build
commits shards plus one block; its world-2 0.58 factor exceeds the measured
0.547x high-water on a 60 GiB file. The Worker prices the same load again after
the real unload, and its guard stays decisive.

On 2026-10-13 a 60.02 GiB bf16 Flux2 proof refused at the initial preflight
with the driver's encoder resident: rank 0 read 39.1 GiB available, with its
30.0 GiB share resident, against 39.8 GiB. A 24.48 GiB bf16 Krea2 proof passed,
and both of its unloads returned the whole share to the host. With the credit
the Flux2 preflight reads 39.1 plus 29.9 GiB against 39.8 GiB. The Flux2 proof
has not been rerun on hardware with the credit
([VALIDATION.md](VALIDATION.md#fsdp-calibration)).

Proof does not replace the entire fleet to free memory: that would unload
existing residents and break the initial-preflight preservation promise. A
preflight refusal still unloads nothing.

**A worker refusal inside proof** can mean the estimate was unavailable
(discrete GPU, loader dtype cast, unmeasurable checkpoint, or missing rank
memory), that an unload returned less than the credit counted, or that an
initially fitting load was followed by another load while sampling
reservations remained. The driver logs every applied estimate, even
when it fits. Such ledger rows retain `cross_mode: CAPACITY` and classify the
refusal instead of recording driver-measured bytes. The estimate covers one
load, not proof's peak memory.

See [#5](#5-loads-fail--oom-on-uma-boxes-dgx-spark-etc) for ordinary stock-load
capacity and [#86](#86-a-render-error-says-the-fleet-stalled-or-a-worker-refuses-with-a-poisoned-cuda-context)
for a stall rather than a refusal.

## 89. Doctor's sageattention row fails its kernel probe, or counts fallbacks

**What happened.** `dgxm doctor` runs a real SageAttention
kernel on a small synthetic tensor (head_dim 128, then 64) in a bounded
subprocess of the same Python, whenever a CUDA device is present and no other
process holds the GPU. A FAIL on that row means the installed `sageattention`
package cannot run on this torch. The usual causes are a build from before a
torch bump (a stale ABI) and a PyPI wheel that shadowed the local build when a
custom node's requirements pulled it in. ComfyUI does not stop on either: it
logs `Error running sage attention` and samples on torch attention, slower.
The row also fails, with no kernel run, when the installed package does not
import at all, such as an extension built against an earlier torch (an
undefined symbol) or one that lacks a part or a dependency; under
`--use-sage-attention` ComfyUI then stops at launch with the same import
error. Only the package itself missing reads `not installed`.
That is what the second row counts from the driver log
(`~/comfyui-monarch.log`); lines that carry `Unsupported head_dim` are the
normal per-shape fallback and are not counted.

**The first `dgxm update --verify` from 1.4.0 went back to 1.4.0 and printed
`doctor diagnostics: other fail (1)`.** A `sageattention` that does not work on
this torch is one cause. The 1.4.0 updater runs this release's doctor, which
fails on that build, but has no name for the row. An `other warn` line beside
it is not the cause: a row that only warns sends no update back. Run the
restored `dgxm doctor` on the driver while nothing else uses the GPU: a build
whose kernel fails, fails there too. A build that stops with an ImportError,
such as an undefined symbol, reads `not installed` there, so also run
`"$COMFY_PYTHON" -c 'import sageattention'`: any error but `No module named
'sageattention'` is this one. Rebuild or uninstall the package, then rerun the
update. This release's updater names the row, `doctor diagnostics:
sageattention fail (1)`.

**What to do.** Rebuild sageattention against the installed torch in the same
venv (`"$COMFY_PYTHON" -m pip install --no-build-isolation --no-deps` on the
sageattention checkout, with `TORCH_CUDA_ARCH_LIST` naming this GPU's
architecture), then run doctor again: the OK row reads `kernel ran`. Then
restart ComfyUI, which also starts new Worker processes: a process that is
already running keeps the package it loaded. Missing Python headers surface as
a build failure and have their own row (`python dev headers`). A `skipped: GPU
busy` row is not a verdict: doctor found a live process on the GPU and left it
alone; run it again on an idle box. A WARN with a fallback count names the log
it read, and the count resets when that log rotates.

**A sharded render refuses with `SAGE_AUTO cannot run the sharded attention on
this Worker: it needs SageAttention`.** The Worker's Python on that box could
not import `sageattention` when the Worker process first tried. xFuser builds a
Sage kernel without the package and the kernel would fail at its first
attention call, while the other box waited in its next exchange; the Worker now
refuses once the loaded model says the Sage kernel really runs, before any
exchange, and every rank refuses with it. A model whose head dimension Sage
cannot carry (Ideogram4, 256) runs on TORCH_FLASH instead and needs no
SageAttention. Install `sageattention` into the Worker Python on every host (as
above), then click Reset attached mesh in the DGX Monarch panel or restart
ComfyUI: a running Worker process keeps the answer it read first, so without
that step the same refusal comes back. Or pick TORCH_FLASH with the Init node's
attention input. The refusal names TORCH_FLASH, or, where the family's head
dimension is known, each other kernel that carries it; it never offers the
refused kernel, nor a Sage kernel while the package is missing. A kernel that
fails to build on one Worker refuses the same way (`the attention kernel ...
could not be built on this Worker`): the Worker never renders one kernel under
another kernel's name, so two boxes never run a render on two kernels.

## 90. `install-service` or `uninstall` refuses an existing Worker unit

**Symptom:** the command refuses and names the refusal it hit.
`REFUSED_FOREIGN_UNIT` reports that `dgxm-worker.service` is not this
lifecycle's canonical unit. `REFUSED_SETUP_UNIT` reports that guided setup or a
verified update wrote the unit and points at `dgxm uninstall`. `REFUSED_FOREIGN_DROPIN` names the
files it found in a drop-in directory systemd reads for
`dgxm-worker.service`, each name written from your home directory down, or in
full for one systemd read from the runtime directory or one the user manager
listed. `REFUSED_FOREIGN_FRAGMENT` names the file the user manager runs the
unit from when that is not `~/.config/systemd/user/dgxm-worker.service`, as
with a redirected `XDG_CONFIG_HOME` or a copy in another unit folder; it is
refused whether or not the manager could load it. For a masked unit it says so
and names `systemctl --user unmask dgxm-worker.service`. When the file is there
and the manager knows no such unit, it says that the manager does not read
`~/.config/systemd/user`: correct `XDG_CONFIG_HOME` for the user manager, or
remove the file to run the Worker without a unit. None of them starts or stops
a Worker on the host that refuses. A host that is off or does not answer reads
`UNKNOWN (the unit check did not answer: ...)` instead, and so does one that
has no Python at `cluster.python` or whose lifecycle lock cannot be taken: the
line gives the exit code and the last error line, it says nothing about the
unit, and nothing was changed there. A line that a login shell prints on that
host no longer changes this answer, but the package copy needs a shell that
prints nothing and fails there with rsync's own hint (`is your shell clean?`).

Uninstall runs that ownership proof, widened to accept the setup token, on
every host before it stops a Worker or clears a generation record, and asks
each user manager which file it runs the unit from. So a refusal there leaves
every host as it was. `dgxm restart` checks every host first too. `dgxm up`,
`dgxm down` and `dgxm install-service` take one host after the other: when a
later host refuses, the hosts before it are already done.

`dgxm down` and `dgxm up` hold a unit to the same proof before they stop or
start it by name: a marker or a setup or update token from any release, or
the pre-marker bytes, and the user manager running it from that file. A
start with a unit also refuses any drop-in and names the file; a Worker run
without a unit (the nohup form) reads no drop-in, so none refuses its start,
as after an uninstall that left one behind. A refused `down` leaves that host's Worker
running and says so. A unit no release wrote, or one the manager runs from
another file, you stop by hand if it is yours. The stop ends every render on
that Worker, whoever started it, so first finish or stop every other render on
these Workers; then run `systemctl --user stop dgxm-worker.service`. The first
kind you can also remove, and then run `dgxm install-service`. For a
file the manager does not read, that command ends the Worker only when systemd
started it. For a masked unit, unmask it first: the refusal gives the command.

Before it syncs the package or writes anything on a host, install runs the
checks a start runs: the Worker loop lookup, another account's loop on the
Worker's address, and the user manager's view after a checked
`daemon-reload`. It reads `FAILED (<reason>); nothing was changed there` when
another account runs a Worker loop on this address (stop it under that
account, or give this host's Worker another address), and `UNKNOWN (<reason>);
nothing was changed there` when the loop lookup failed (check procps) or the
systemd user manager did not answer
([#76](#76-an-operator-workflow-refuses-reports-unknown-or-leaves-worker-services-stopped)).
Install runs the same checks again after it copied the package, and checks the
user manager after its reload and after it enabled the unit, all before it
stops or starts any loop on that host. It then stops the unit, waits up to 10 s
for an old loop to end and starts the unit with `restart`, so a unit already
running under an earlier address is replaced. A loop that is still there is
named with its pid and the unit is left stopped. `systemd unit active` means
that the unit's loop owns the listener. A port held by another process, or an
address that is not this host's, ends the loop at once, and systemd tries it
again every 3 s: the line is then `systemd unit FAILED` with
`STATE=activating`, or, when the last look met a new try, `FAILED (the unit
runs, but no loop of it was seen listening on ...)`. Both come with the unit's
last log lines. When a check refuses after the copy, the line under it says how
far the host got (the package updated and no unit changed, the new unit file in
place, or in place and enabled) and that no loop was stopped: remove what it
names or fix the manager, finish or stop every other render on these Workers,
then rerun `dgxm install-service`. When systemd itself refuses the restart, the
line says so: the unit is enabled and systemd may still try it again, so read
`dgxm status` first. When the connection drops or the answer does not come in
time after the copy, the host reads `UNKNOWN (the install did not confirm its
end: ...)`, because its Worker may run or be stopped: read `dgxm status`,
finish or stop every other render on these Workers, then rerun the install.

**The drop-in refusal.** systemd reads `dgxm-worker.service.d/*.conf` after
the unit. An override can replace `ExecStart=` while the unit body remains
canonical. `install-service` therefore refuses every file in those directories,
including editor backups, whether or not the unit exists. Remove the files and
rerun. Uninstall instead removes the owned unit and reports the overrides as
`left behind:`; a later install will refuse them.

**Nine directories, and the manager's own list.** The check reads
`dgxm-worker.service.d`, its dash-truncated equivalent `dgxm-.service.d`, and
the shared `service.d`, under each of `~/.config/systemd/user`,
`~/.local/share/systemd/user`, and `$XDG_RUNTIME_DIR/systemd/user` (used by
`systemctl --user edit --runtime`). A file in the shared `service.d` applies to
every user service, the Worker's included, so it is refused too, as the
verified update refuses it. Drop-ins in other folders reach the check through
the user manager's `DropInPaths`. One under root-owned `/etc/systemd/user` is
refused like the others, as the verified update refuses it. One the
distribution ships under `/usr/lib/systemd/user` or
`/usr/local/lib/systemd/user` is no leftover of an install: start, install and
setup note it and go on, as Studio does, and the verified update accepts it
without a note. Every refusal names the files it
found and says who can remove each: for a file your account owns, the `rm`
command; for one it does not own, such as a file under `/etc`, that only the
machine's administrator can, with its path. Then run `systemctl --user
daemon-reload` and rerun. If the effective command differs from the unit body, inspect
`systemctl --user cat dgxm-worker.service` for all applied overrides.

**Cause:** standalone lifecycle commands mutate only an absent unit, a unit
carrying the current dgx-monarch managed marker, or the pre-marker canonical
unit for the current configuration. Two byte shapes count as pre-marker: the
current render, and that render as the previous release's installer wrote it,
one trailing newline longer. A marked unit counts as owned whatever its body,
so a config change can rewrite it. An unmarked manual edit, a different address
or interpreter, a symlink, a non-regular file, or an unrelated unit at that
name is foreign state. So is a unit whose body predates the current canonical
render, such as a hand-hardened copy. Only bytes this lifecycle can reproduce
prove ownership; a running process or listener cannot prove who owns the unit
bytes.

`install-service` also refuses a unit written by `dgxm setup` or by
`dgxm update --verify` (`REFUSED_SETUP_UNIT`): its first line carries the setup token that remote
source sync reads before it writes, and publishing the canonical body would
drop that token. `dgxm uninstall` does remove that unit, because uninstall is
the only teardown guided setup has. Guided setup will not take over a
pre-existing unit either, so removal comes first whichever installer you rerun.
The `~/.local/share/dgx-monarch/src` link guided setup published into its
release slot survives that removal. Source sync refuses a link without its
matching managed unit. With no unit there, the refusal reads
`FAILED_SOURCE_LAYOUT` and ends with `found: ~/.local/share/dgx-monarch/src
(remove or move it, then rerun)`. Uninstall names the link as `left behind:`.
Remove it by hand on every host that carried the setup unit, in the same pass:
`rm ~/.local/share/dgx-monarch/src`.

**Fix:** inspect the unit privately with `systemctl --user cat
dgxm-worker.service` and compare it with the intended configuration. Back up
any manual unit. To retire it, finish or stop every other render on these
Workers, because the stop ends them, then stop and remove the unit yourself and
rerun `dgxm install-service`; otherwise restore the managed unit or the
configuration
that wrote it. Verified update can migrate recognized generated legacy and
hardened units after exact ownership checks. Other edited units without the
marker still need manual retirement; `dgxm install-service` writes one that keeps
the marker anew, without the edit. Do not force the command past the
ownership refusal.

## 91. A Z-Image render refuses with an upstream gate, or takes the host down

**Symptom:** a Z-Image render stops before any load with a class P refusal
saying the checkpoint is the L2P pixel-space surface and this release carries
no L2P forward. It names no guard and offers no card and no waiver. On an older
build the same artifact does not refuse: the render loads on one box, the
worker journal reads `loaded partially; 0.00 MB usable`, the host runs out of
memory with no OOM kill, comfy's interrupt cannot reach the render, and the
worker has to be killed to keep the box alive.

**Cause:** the checkpoint is the Z-Image L2P pixel-space surface. Its header
carries `local_decoder` and no `dec_net` head. Current ComfyUI has no L2P model
contract, so it reads the header as latent Z-Image and gives that model a
`memory_usage_factor` of 2.8, which prices about 129 GiB of sample-time memory
on a box that holds 121. ComfyUI then offloads every weight, reports zero usable
bytes, and streams and casts every block on every step. Past that point this
release would bind the latent forward onto pixel-space weights, so the image
would be wrong even if the memory held.

**Fix:** use the latent Z-Image checkpoint or the DCT PixelSpace checkpoint;
both are hardware validated and neither is gated. There is no waiver and no env
var: no consent can supply a forward this release does not have. The refusal
retires when ComfyUI carries the L2P model contract (upstream draft
Comfy-Org/ComfyUI#14055) and this release carries the L2P forward. The driver
log carries one INFO line per file, opening `upstream gate:`, that names the
matched key paths, so a record can confirm which spelling the gate read.

The same gate refuses a checkpoint whose weight scales ComfyUI would drop; see
[#120](#120-a-render-refuses-because-comfyui-would-drop-the-checkpoints-weight-scales).
A damaged header does not turn this refusal off: the gate reads a header its
strict reader refuses as ComfyUI's own reader does
([#152](#152-a-render-refuses-because-the-header-gate-could-not-read-the-checkpoints-header)).
An extra tensor does not turn it off either. The gate tests the exact key
ComfyUI tests for the pixel-space decoder, `dec_net.cond_embed.weight` after
ComfyUI's one prefix strip, so a file with some other tensor under a
`dec_net.` name still refuses.

## 92. A render refuses with `FsdpGateProofError`, and the retry says the same thing

**What happened.** `auto_gate=first_use` on an fsdp topology runs a clean-reload
proof before your render. Something stopped that proof before it reached a
verdict. What you see depends on what stopped it:

- `FSDP clean-reload proof aborted before a terminal verdict: <type>: <text>`
  is an abort. Nothing answered. The text after the colon, cut at 200
  characters, names what stopped the proof; the driver log holds the whole
  exception.
- `FSDP clean-reload proof is incomplete: <reasons>` means the reload cycle ran
  but the ranks did not return the evidence a PASS needs; the reasons name the
  missing rank evidence.
- `[dgxm:P] automatic FSDP execution denied by ...` or `[dgxm:P] automatic FSDP
  execution requires ...` is the denial that follows a proof that did not pass,
  or that never ran: read "What the retry does" below.
- Any other message that opens with a class tag (`[dgxm:P`, `[dgxm:C` or
  `[dgxm:K`) is not an abort. A guard inside the proof answered your
  combination, and that answer stands: read its class and its remedy, not this
  entry.
- `[dgxm:K] the class K guard <id> refused inside the FSDP clean-reload proof`
  restates a waivable class K refusal. A check renders without accuracy
  waivers deliberately, so a waiver you already hold cannot be spent inside the
  proof, and granting one would return the same card forever. That refusal
  cannot be waived on this topology, for this shape. It keeps the guard's own
  remedy and entries, so a padding guard still sends you to token counts and
  topology and a sol-attn guard still sends you to an exact kernel.

**What the driver records.** Before any side effect, the check writes a durable
`RETESTING` row. Each ordinary stop closes it with an `INCONCLUSIVE` row
identifying the class and guard for a typed refusal, or the abort. The row
includes neither refusal prose nor remote tracebacks and authorizes nothing.
Both statuses deny execution; closing the transaction records completion
without changing that denial.

**What the retry does.** When a typed guard answered, the process-local
prejudgement the check published is withdrawn, so your next queue meets that
same guard and reads the same class. On an older build that
retry reads `automatic FSDP execution denied by the process-local clean-reload
Gate verdict INCONCLUSIVE` instead. The withdrawal holds for attempts queued one
after another. A second render already waiting on this combination when the
first one refused wakes to a class P denial of the same kind instead; queue it
again and it reads the guard.

When nothing answered, the denial stands: an aborted proof proved nothing, and
fail-closed means the combination stays denied until a proof completes. The
retry reads `automatic FSDP execution denied by the process-local clean-reload
Gate verdict INCONCLUSIVE`. Restart ComfyUI to clear it, or run the combination
with `auto_gate=off`.

A render can also meet the FSDP denial with no proof run at all. On 2026-11-05
a p-h3-image BF16 render on `uly2+fsdp` with no PASS for its combination
refused at once with `automatic FSDP execution requires an exact clean-reload
Gate PASS (ledger=unknown, process=None)`. Identity Gate (DGX Monarch) on
`uly2+fsdp` then wrote `identity gate PASS (explicit): independently loaded
FSDP shards render bit-identically`, and the same render ran. That graph
samples through Sampler Custom (DGX Monarch), which then ran no automatic
check. Since 1.5 its first render on the preset runs the clean-reload proof
itself, as a KSampler render does, so the node is no longer needed first. One
graph still needs it: with sigmas from Basic Scheduler (DGX Monarch), that node
loads the model before the sampler that would run the proof, and refuses on
every queue until a PASS stands. Run Identity Gate (DGX Monarch) once for the
model and its LoRA stack, and again after each DGX Monarch or ComfyUI update,
or set `auto_gate=off`.

Since 1.5 every refusal of an FSDP render that no exact PASS authorizes is
tagged class P (`[dgxm:P] automatic FSDP execution ...`). It names the model,
the topology preset, the ledger state and this session's verdict, and what to
do next: a topology without `+fsdp`, where a render the gate has not proven
runs on stock residency; `auto_gate=off` on the Init node, to render under
FSDP without the proof; or the Identity Gate node, to try the proof again. A
LoRA graph on a `+fsdp` preset used to end its automatic check INCONCLUSIVE in
every session ("slab residency was requested but not exercised"), because the
check expected the slab path FSDP never takes; it now expects none there, so
the check passes on the graph's own settings and later sessions keep that PASS.

A capacity stop taken during the proof, and the reprice the check runs between
the baseline render and the reload cycle, both happen after the check unloaded
your shards. The reprice, and any stop after the baseline render's own load,
also come after that render was paid. Re-queueing runs the proof again and pays
that cost again. Only the preflight stop (entry 88) leaves your residency
untouched.

**A check that was killed leaves its row open.** A ComfyUI interrupt or a
process kill writes no terminal row and keeps its denial, by design (entry 35):
the check settles only an ordinary exception, and a process kill leaves it no
chance to write. `dgxm gate --repair` finds those rows, and `--apply` closes
them:

```
dgxm gate --repair                 # list them; exits 1 when it finds any
dgxm gate --repair --apply         # close them; exits 0
```

The dry run prints one line per open row with its time, model, protocol and
package version, then a total, then a count of inert rows on its own line. An
inert row belongs to another gate protocol or another package build; it is
skipped, and a run that finds only inert rows exits 0, so read that line rather
than the exit code alone. `--apply` appends one terminal `INCONCLUSIVE` row per
open capability context and never rewrites, deletes or truncates a line. It
changes nothing about what is refused: an open `RETESTING` row already denies.
Run it at a driver boundary, with no render queued: it reads the open rows
first and appends after, so a check that passes in between would be
superseded by a repair row landing later and would have to prove itself again.

## 93. A multi-rank render refuses before any rank loads, and names a box

**Symptom:** a world-2 render stops with a class C refusal that names one box
and its numbers, says a box did not answer within 30 s, or says a message to
a rank's Worker actor was undeliverable. No worker journal shows a load
starting and the refusal quarantines nothing. Except after an undeliverable
message, the fleet is still up and the next queue dispatches on the same fleet
with no recycle.

**Cause:** every rank prices the load before any rank allocates. The driver
asks each rank one bounded question on a read-only endpoint that takes no GPU
lock and mutates nothing, collects the rows, and decides once. The leanest
answer governs, because the load runs everywhere: a rank that cannot hold the
model refuses the render for the fleet rather than letting its peers load first
and meet the refusal sixty seconds in. The refusal names each box the way
these docs do: the box the driver runs on is the head and the other is the
sibling. With more than two boxes, each other box is the sibling at its host
name, a fleet on the driver's box alone is this box, and a box that runs more
than one rank adds its GPU ("GPU 1 on the head"). None of the six shapes below
names a box by rank number or by the address cluster.toml gives it, the
undeliverable actor included. When the agreement admits and a Worker's own wall
then refuses the load, the Worker's sentence says "here" and the driver opens
it with that box: "On the sibling, stock residency cannot load X here: ...".
Six shapes reach the operator:

* **A rank cannot fit.** The refusal names every refusing rank with its
  numbers, worst headroom first, and the fitting ranks with the residency they selected.
  A load the loader casts to another weight dtype is priced at the copy the cast
  builds, and its sentence names that copy beside the file. A LoRA change on a
  model the Worker holds as slab or as an FSDP shard is priced as the change:
  "priced a LoRA change on X, made in place on the slab copy the Worker already
  holds". It asks for the new stack's files, room for one weight and the floor,
  not for the file again. Before 1.5.0 such a change on a model of about half
  the box was refused until the mesh was reset. A rank that answered on slab
  residency is named as such. When the hosts selected different residencies,
  one cause is one host having verified the family for slab residency while the
  other has not.
* **A rank did not answer.** A timeout at 30 s, a row count short of the world,
  two rows carrying one rank id, or ranks disagreeing about the checkpoint's
  own bytes all refuse the same way. A render with an unconditional model asks
  two more questions under the same 30 s, and the refusal then says the box
  "did not answer the LoRA bake check in time" or "did not confirm its model
  files in time". The deadline in the refusal is the time that question had.
  When the checks before it left less than 10 s, the refusal says a rank that
  ran out of time may be slow and not gone. Queue again, and reset the mesh
  only if a rank is named again. A reply that leaves a slot unpriced refuses
  the same way: "the sibling returned no price for the requested uncond slot".
  Every rank prices every slot it will hold, which is both on every rank except
  under the split two-machine CFG preset, where rank 0 holds the cond model and
  rank 1 the uncond. A Worker of another build, or a reply cut short, gives
  this shape; it refuses before any rank's own verdict is read, since that
  verdict covers only the rows the rank sent. This is not a capacity verdict: a
  rank that cannot answer a memory question in thirty seconds is starved or
  gone, and it has not said it cannot load anything. Nothing is torn down and no rank
  is evicted.
* **A rank's actor is gone.** When Monarch reports a message to a rank's
  Worker actor undeliverable while the price waits, which is what a Worker
  loop restart under the attached mesh produces, the wait ends within half a
  second of the report rather than at 30 s, and the refusal says the message
  was undeliverable. When Monarch reports the old actors dead before any such
  report, the price reads the loops' ids before the fleet is evicted and,
  when every loop restarted, ends the same way (see #2). A sampler render whose setup is unchanged then reads the
  loops' ids and, when every loop restarted, attaches again by itself and
  renders; otherwise the refusal names the remedy
  ([#2](#2-every-attach-times-out-after-one-failed-attach)).
* **A rescue is on offer.** One rank needs slab residency and no rank refuses,
  so the ordinary consent card is raised before any rank loads, carrying the
  leanest rescuing rank's numbers.
* **An old model is in the way.** A short rank still holds a model an earlier
  render loaded, and a clear of the attached mesh would make room on every
  short box. The refusal names the old model and its box, and the Old model in
  the way card offers Clear and retry in place of a slab rescue
  ([#53](#53-a-render-failed-and-the-panel-is-asking-for-one-click)). The
  model in the way can be the one you asked for: a new LoRA on a large model
  loaded earlier with another one, with `lora_low_rss` off. The price credits
  the copy the Worker holds, but that copy keeps a host copy of every weight
  its LoRA patches, and the price cannot tell which weights a new LoRA patches,
  so it credits none of that host copy. Then the card reads "The model loaded
  earlier (`<name>`) holds about `<N>` GiB on the head that this change needs.
  Clear the Sparks and run again?", and it appears only when a cleared box
  would hold a fresh load of the model and its LoRA, which costs more than the
  change. A new strength, a new order or a LoRA removed from the stack it holds
  reuses that host copy, so the price credits it too, net of the LoRA files the
  change reads again, and names it ("beside the 30.5 GiB copy of this file and
  the 30.5 GiB host copy of its patched weights (ComfyUI's backup) the Worker
  already holds, room for the 0.7 GiB of LoRA files the new stack reads"). Such
  a change is admitted where it fits, with no card: about 8.7 GiB for the BF16
  Wan-Animate 2 strength change that needed 38.6.
  With two slots the estimate also checks the other load. The Worker
  tries the classic bake first when it fits, even if baking in place
  would cost less. If the driver cannot price the retry, it leaves the
  refusal in place. Another rank may still run short after the reset.
  If the Worker cannot read the LoRA stack before the swap, the old model
  still occupies the slot named in the fleet refusal. An unconditional
  placement refusal also identifies that slot, even when the placement
  costs more than the stack reads. A missing size leaves
  the known reads in the estimate. Each entry needs room for a separate read, even
  when two entries use the same file. Remove unnecessary entries or free
  enough unified memory for the files and the host floor before retrying.
  On 2026-11-05, before that credit, a strength change from 1.0 to 0.8 on the
  BF16 Wan-Animate 2 warm template was refused 13.3 GiB short on the head with
  the card ("holds about 33.0 GiB on the head"); Clear and retry cleared both
  Sparks in 4.45 s and the next queue rendered, and with Always clear and
  retry on, a queue cleared once and rendered. A loader `weight_dtype` change
  on the file a Worker holds stock is the same change in place: the agreement
  and the loader both offer this card where a clear would make room.
* **World 1 is a no op.** The one box prices its own load.

**When the short box is the head, the driver frees its own models first.**
Through 1.4 a first use whose text models were staged before its model's
load (p-h3-image's text encoder and prompt upsampler, about 25 GiB, then its
37.7 GiB file) was refused or offered the slab card although it fitted once
those models were gone: on 2026-11-13, on a pair under `uly2`, 84.1 GiB
against 74.0 on the head. That happens under an explicit preset whose
placement moved after the text models: the first-use check defers it, or a
reset leaves ComfyUI's cached loader node without placing it again. Under
`auto` the loader already charges the text models beside the load, so
p-h3-image with the BF16 prompt upsampler still refuses at the loader with its
slab card ([#52](#52-driver-side-footprint-preflight-refused-a-render) names
what fits). The template names the W4A8 upsampler, which one Spark holds beside
the BF16 DiT.

Since 1.5, before any rank is asked, the driver frees its own box for a model
load still to come. Once the render-site checks pass, it prices that load as
the Worker will, file and host copy, against the head's MemAvailable. Where
that reads short and the head's Worker would stop the load (its read-only
quote says so, or, before the fleet's first setup, its status shows it holds
no model), the driver unloads the models ComfyUI holds there (the text
encoders and VAEs it reloads on demand) and, if that is not enough, asks the
actors to release their allocator caches. The journal shows `driver unload:
the pending load of <name> fits after unloading ...` or `actor trim: the
pending load of <name> ...`. This refuses nothing: whatever was freed, the
agreement above decides, and when the driver could not free enough it logs
`pending load: ...; the Workers' load agreement decides it` first. A quote or
status read that fails or times out frees nothing. The same step runs on one
box, where there is no agreement and the Worker's own load check is the
judge, on a local mesh, and again when the first-use check unloads every rank
and loads the model back. The unloaded models reload by ComfyUI's own path if
a later node needs them. Nothing is freed while another render, a held result
or a Worker call is live in the driver. It cannot free memory on the sibling,
whose shortfall still reaches the agreement as it is.
`DGXM_DISABLE_DRIVER_UNLOAD=1` turns the step off.

Read the numbers with two limits in mind. Each rank prices against what it
holds at that moment. A load that replaces the stock model in its own slot is
priced after the Worker drops that model, which the Worker does before every
such load, and the refusal says so: "after the Worker drops flux1-dev, which
frees at least 22.2 GiB". Any other model is counted as still held, so a card
can quote a figure taken with it resident, and it says so by name: "the old
model (flux1-dev) is still loaded on the head". The exception is a LoRA change
made in place on a slab or a shard, which is priced as the change. The quote
does not price shared memory either: a rank holding a weight slab in the other
slot, or a slab retained by a load that failed, reads as having more available
than it has. The rank's row records both (`shmem_bytes`, each slot's resident
and the retained-slab count) and draws no conclusion from them.

On a large fleet a refusal can pass 4,000 characters. Its middle is then
replaced by "(cut here; the whole refusal is in the log)", and the ComfyUI log
on the driver holds every rank's sentence.

**Fix:** when the message names what would fit, start there. When it says an
old model is still loaded, or that the model loaded earlier holds memory that
this change needs, and offers Old model in the way, click Clear and retry on that
card, or Reset attached mesh, then queue again; moving between large models on
one attached mesh meets this, and so does putting a new LoRA on a BF16 model
the Workers already hold with another. For another shortfall of a stock load,
run the checkpoint slab-resident on every rank, use a pruned or quantized
artifact, or free unified memory on the short box. An FSDP load, a LoRA stack's
read and a comfy-managed load have no slab rescue, and their refusal names
figures: how much more free memory, and the largest file or LoRA stack that
would fit. Under FSDP a smaller quantized file can need more than the BF16 one:
a pair charges a streamed BF16 or FP16 file 0.58 of its size and an fp8 or int8
file 1.2 times its size. For a silent rank, recycle the fleet from the DGX
Monarch panel, or check that box, then queue again. Where the refusal says a
rank may be slow and not gone, queue again first. For
an undeliverable one, follow the remedy the refusal names
([#2](#2-every-attach-times-out-after-one-failed-attach)). For disagreeing
bytes the two boxes are looking at different files: confirm the checkpoint is
the same artifact on both, then queue again.

**Estimate limits.** The agreement exposes every rank's answer before
allocation; it cannot establish that the estimates are correct. A load that
every rank prices as fitting is admitted, even when the price is too generous
and the box dies anyway. It prevents loading when a rank has already reported
insufficient capacity. The post-load checks still run: the partial-load guard,
the readiness exchange (entry 94) and the byte-verify certificate.

## 94. A multi-rank render refuses saying a peer rank could not load

**Symptom:** a world-2 render stops with a class P refusal saying a peer rank
could not load or verify the model, that this rank loaded cleanly, and that the
other box's journal names the cause. This box's journal shows its own load
finishing normally and then the line `rank readiness: this rank loaded`. The
other box's journal carries `load failed on this rank` and the real cause under
it. Nothing was sampled. The refusal arrives in seconds, not minutes, and the
fleet is still up. It opens with the box that raised it, the one that loaded
cleanly: "On the head, a peer rank could not load ..." means the sibling failed.
When the failing box's own refusal reaches the driver first, that one is shown
instead, opened with its box ("On the sibling, stock residency cannot load X
here: ...").

**Cause:** every rank prices the load before any rank allocates (entry 93), but
memory moves between that quote and the load. A capacity check can still refuse on one box
afterwards: the allocation seam refuses, ComfyUI's own load fails, a file is
readable on one box and not the other, or the resident identity check does not
match. On every topology that puts the whole model on every rank, uly2, ring2,
dp2 and cfg2, the rank that failed and the rank that loaded cleanly cross one
readiness flag after the load and before the render's first collective. The
message on the healthy box is short on detail: the exchange carries agreement,
not identity, so this box does not know which peer failed or why. The class is
P because no consent on this box could change the answer here.

On an older build only dm-cfg2 crosses that flag; on uly2 and dp2 the healthy
rank walks into the partial-load guard, all-reduces alone, and waits for the
refused peer until the process group's timeout, ten minutes by default.

**Fix:** read the other box's worker journal. It prints the real cause with its
own refusal class, and that is the one to act on: a capacity refusal there names
what would fit. Then run the same graph again, or run it on a single box, where
there is no peer to disagree with. A rank that died rather than refused joins no
exchange, so a render that still ends in a group timeout is the dead-worker
case, not this one: see entries 9 and 87. One other case leaves this box
waiting. The flag itself has to allocate, on the box that has just run out of
memory, so
it can fail to cross; that box then prints `readiness flag not crossed` above
its own cause. It also reports the cause to the driver, which gives this box 30
s to answer, then stops the fleet and names that cause in the error. The cause
on that box is the one to act on.

**Related:** entry 93 (the price every rank answers before allocation), entry 79
(the ranks disagree about weight residency, which is the check one step later,
after ComfyUI has placed the weights).

## 95. A sharded nvfp4 render refuses with a waiver card about activation scales

**Symptom:** a chroma nvfp4 checkpoint on uly2, ring2 or cfg2 refuses before the
first step with a class K message quoting a 1-step NRMS against a bf16 baseline
of 0.032 and a floor of 0.10. The message offers a waiver card and names
`DGXM_WAIVE_KNOWN_WRONG=shard_quant_scale`. The same checkpoint renders on one
GPU or on dp2 without complaint. Two texts arrive here. One says the render
already quantizes against one shared scale and still does not match a one-GPU
render. The other counts nvfp4 layers that would quantize against a scale each
rank takes from its own shard.

**Cause:** ComfyUI quantizes each activation with the module's `input_scale`,
and this checkpoint ships none. With no scale, nvfp4 alone falls back to a
statistic over the whole activation tensor, so the answer depends on which rows
the rank holds. dgx-monarch hands every rank one shared scale, the maximum over
every rank's real rows; since 1.5.0 the rows a rank holds only to divide the
stream never enter it. That hook is on by default. What is proven, and where:
on CPU, with ComfyUI's own model classes, a test per family shows each rank's
scale equals the amax a one-GPU forward takes for the same layer. On the pair,
on 2026-12-01, Krea2 RAW NVFP4 at 1536 square (CFG 1, euler_cfg_pp, one step)
had the same reduced amax and scale as one GPU on all 160 logged layers, and
its uly2 latent was bytes equal to one GPU's. The render can still differ from
one GPU:
Krea2 RAW NVFP4 on uly2 read one-step latent NRMS 0.025 to 0.034 against one
GPU on 2026-11-24 at 1008, 1024 and 1040 square (CFG 3.5, euler), and 1024
pads nothing ([MODELS](MODELS.md#fsdp-precision-and-residency)).
The FLUX.3 Klein NVFP4 files ship a static input scale on every NVFP4 layer, so
the hook wraps none of their 198 layers, and their uly2 renders read bytes equal
to one GPU at the same three sizes.

**It is not enough on chroma.** On 2026-09-05, at 1536 square with the hook on
and 256 of 256 nvfp4 linears wrapped, a chroma nvfp4 uly2 render read one-step
NRMS 0.120 and cfg2 0.129 against 0.131 and 0.134 with the hook off. The rest
of that gap has no explanation yet. That month one GPU gave the same rows from
the bf16, fp8 and nvfp4 GEMMs whether a row was computed inside a full call or
a half call, which ruled out the GEMM's row count on that build. So chroma
nvfp4 refuses on every sharded topology, hook on or hook off, and only the
message changes. Krea2 RAW NVFP4 read 0.011 with the hook on the same day,
under the floor, on the shipped template (1536 square, CFG 1, euler_cfg_pp,
read on the decoded image), and is not refused. The 2026-11-24 readings above
differ from it in size, CFG, sampler and measure, so the two do not compare.

The second text means the hook declined a layer it would otherwise wrap. Two
ways in:

* `shared_act_scale = false` is set in worker_args, which is the off switch;
* the checkpoint carries `pre_quant_scale` on a layer with no `input_scale`, or
  it carries an expert bank. ComfyUI applies the AWQ smoothing before it takes
  the amax, so on a smoothed layer the statistic belongs to a product the hook
  never sees, and an expert bank quantizes with no scale at all, so one written
  for it would be dropped. The hook declines both.

A third gap prints neither text: a new comfy quantization layout whose
activation scale is a whole-tensor statistic, with no rule in the pack yet. The
hook neither wraps nor counts such a layer. The daily comfy canary turns red on
an unclassified layout before a render meets it.

**Fix, in order:**

1. Render on one GPU (`mode=local` with `gpus_per_host=1`) or a dp topology,
   where each rank runs whole model calls on its own latents and no scale is
   shard dependent. Under dp a rank measures the scale over its own latents,
   so a batch can still differ from the same batch on one GPU
   ([#159](#159-a-data-parallel-render-of-an-earlier-seed-gives-another-picture-after-the-update)).
2. Use an fp8, mxfp8 or int8 artifact of the same model. fp8 falls back to a
   constant, mxfp8 scales per 32-element block inside a row, and int8 does not
   quantize activations at all, so none of the three depends on the shard.
3. Render under the waiver, knowing the output is stamped. On chroma a waived
   render keeps the gap measured above. The grant is re-read on every render
   and its stamp rides each request, never the fleet's worker args, but the
   memo behind it stays live until you revoke it in the panel, so later renders
   of the same shape take it too (below). The headless spelling is
   `DGXM_WAIVE_KNOWN_WRONG=shard_quant_scale`, and it grants on every render
   until it is unset. The guard is family scoped, so a grant for one family
   never silences another.
4. If the message says the shared scale is off here, `shared_act_scale = true`
   in worker_args, or the key removed, and a reload of the model turn it back
   on. The log line `shared activation scale: N/M nvfp4 linears wrapped` says
   whether the hook ran. On chroma this does not clear the refusal, but the
   hook removes a real term.

**The off switch reaches every box.** `shared_act_scale` decides whether a rank
issues the shared-scale collective, so since 1.5.0 every Worker sets
`DGXM_SHARED_ACT_SCALE` from the worker_args the driver sent it (an absent key
reads on), never from its own environment; a variable exported by hand on one
Worker host no longer has any effect. Before sampling, the ranks also cross how many layers each wrapped; if
they differ, every rank refuses, class P, naming both counts, where before one
box would have waited in a collective its peer never issued.

**Measuring it.** Set `log_act_scale = true` (or `DGXM_LOG_ACT_SCALE=1`) and read
one step: each rank prints its own local amax, the reduced amax and the scale per
wrapped layer. With the hook on, both ranks print the same reduced amax. With the
hook off the line still prints, with `reducers=none` and the rank's own amax in
both fields, which is how the before and after legs are compared. Since 1.5.0 a
one-GPU render prints the same line with comfy's own amax and issues no
collective, so the pair's reduced amax can be set beside one GPU's layer by
layer. On 2026-12-01 the two matched on all 160 layers Krea2 RAW NVFP4 logged
at 1536 square. An earlier trace showed the two ranks' own amax disagreeing in
338 of 548 sp-reduced layers, by
up to 6.2x, which is the term the shared scale removes. On chroma both legs need
`DGXM_WAIVE_KNOWN_WRONG=shard_quant_scale` to reach the render at all.

**A later render of the same model may not refuse at all.** A granted card is a
memo scoped to the combination, the topology label and the world, so once one
render at cfg2 has been waived, a later render of that checkpoint at cfg2 on
that world takes the same grant, renders, and is stamped. Read the ledger rather
than the absence of a refusal: a render that wrote a `use` row for
`shard_quant_scale:chroma` met the bar and was waived. A sweep run of four
chroma cfg2 cells saw this: one refusal and three carried grants.
docs/VALIDATION.md holds no record of that run.

**Every cfg path meets the bar.** The check is read on the sample path before
the first collective, from the record the install wrote, so a render whose
conditionings run one per rank rather than as one batched call (entry 97) meets
it as a batched call does. The shared scale drops its cfg reducer on that
dispatched path, and on a padded pair whose original lengths one GPU would not
have batched: each rank then runs a whole conditioning of its own, and a max
across the cfg group would merge two amax a one-GPU render never merges. The
trace line names the reducers the call ran, so `reducers=sp` on a uly2+cfg2
render is one of those two paths, not a missing hook.

**Related:** entry 55 (the ring padding waiver, the same class and card shape),
entry 94 (the readiness exchange this bar is read inside).

## 96. A cfg2 render is no faster than the same render on one GPU

**Symptom:** a `cfg2` render completes, the image is right, and the warm
elapsed time matches a single-GPU render of the same graph. Both boxes show
full GPU load throughout. Nothing refuses and no gate complains. The sweep
harness scores such a cell CHECK with the line "cfg2 did not split".

**Cause:** the split was installed on a wrapper seam that family never reaches.
ComfyUI applies a `DIFFUSION_MODEL` wrapper nowhere central; each family's own
forward builds the executor over it, and a family that builds none (boogu,
ernie and omnigen2) leaves the wrapper installed and never called, so every
rank runs the whole cond and uncond batch. The output is correct, which is why
no identity gate and no fidelity floor can see it.

**Fix:** update dgx-monarch. It declares the seam per
family and puts those three families on `APPLY_MODEL`, the seam comfy applies
for every family. To confirm on your own graph, time the same render at `cfg2`
and as a one-GPU render (`mode=local` with `gpus_per_host=1`). In a sweep on
two DGX Sparks on 2026-09-04, of which docs/VALIDATION.md holds no record, the
one-GPU reference took 1.7 to 2.4 times as long for every cfg2 family whose
split landed. A later campaign holds one below that range, an Ernie-Image
render at 1.39 times ([BENCHMARKS](BENCHMARKS.md)).
If you have added a family adapter of your own, run
`python tests/canary/comfy_seam_contracts.py`; the "cfg split" seam names any
family whose declaration and whose ComfyUI forward disagree.

**Related:** entry 97 (the same topology refusing instead of rendering, when
the model call reaches the split as a single row).

## 97. A cfg2 render refuses saying the model call does not split

**Symptom:** a `cfg2` render stops with a class P refusal saying cfg-parallel
got a model call of batch 1 which does not split into 2 equal slices, or at a
larger latent batch one that does not split into 2 equal slices of whole
conditionings. The card describes the batched call ComfyUI builds and the
sampler that decides it exists.

**Cause:** ComfyUI can batch conditional and unconditional predictions only
when it runs both passes. With ordinary CFG at 1.0 plain Euler skips the
negative pass, while a stock `_cfg_pp` sampler or alternative Euler can
force it. Even then, prompts of different length, an area, a hook or a timestep
range can make ComfyUI issue separate calls, and so can low memory: ComfyUI
joins conditionings only while 1.5 times its estimate for the joint call is
free on the leanest Spark.

**Fix.** If the two prompts can share a call, raise CFG above 1.0 or choose
a stock `_cfg_pp` sampler. Otherwise use a supported Ulysses or ring
topology. At CFG 1.0 `auto` can choose cfg2 for a named `_cfg_pp` sampler
on a DGX Monarch KSampler node when ComfyUI folds the pair into a call
of batch 2. At that scale auto skips cfg2 for other sampler names and for
every Sampler Custom render, even when the negative pass runs.

**Separate calls render through the dispatch.** The per-cond dispatch at the
sampler's `CALC_COND_BATCH` seam installs for every family on a cfg topology
and decides at each step by ComfyUI's own concat and memory rules. Each rank
runs its own conditionings whole, so no batched call is needed. Two prompts of
different length on a family that pads nothing, or with a ControlNet on any
family, are the common case, with an area, a mask, a timestep range or a hook
group both sides share as well as without. An earlier 1.5.0 build, or an
earlier release, refuses these additions and the memory split with this card,
and neither CFG nor the prompts can clear a memory split there: free memory, or
use a Ulysses or ring topology. A family that publishes the real caption length
as a `CONDConstant` takes the same path: comfy compares a constant by value, so
such a pair never folds, and padding would add rows the constant does not
count. Older builds without per-condition dispatch carried a second card for
that case, telling you
to give the two prompts the same real token count; that card is gone.

What still reaches this card besides the sampler case:

- a list with a default conditioning or a gligen patch;
- a prompt side and a negative side that differ in their hook groups or
  ControlNets, such as a hook LoRA on one side only;
- a ControlNet set on both sides where cfg2 also splits the batch, as on four
  Sparks: the Worker copies the ControlNet once for each side, and ComfyUI
  joins no two ControlNets;
- three conditionings of one length that ComfyUI runs as one call, such as two
  prompts and a negative, or one prompt with an area over the whole latent and
  one negative, which ComfyUI then gives a second entry;
- on Chroma, Kandinsky 5 and Z-Image, a list that would give one rank's own call
  two text lengths, such as two prompts of one length with negatives of two
  lengths, which refuses with "one cfg rank's batch holds more than one real text
  length";
- under `+fsdp`, a list that would give the two ranks different numbers of
  model calls, unless each of ComfyUI's calls holds an even number of
  conditionings: two combined prompts and one negative of three lengths, or one
  prompt at a step where the timestep range of the other side has ended. Every
  model call gathers weights over both ranks there, so a rank with one call
  more would wait.

There, use a ulysses or ring topology, or cfg2 without fsdp for the last case.
`auto` takes Ulysses by itself for all of them, and for a list it cannot read,
unless Ulysses refuses what the list carries, as references with the
`index_timestep_zero` method or, on Qwen-Image and Boogu, a text mask that hides
a row. Then it keeps cfg2. A Ulysses topology that you set by hand refuses such
references, and such a mask on Qwen-Image, as class P before the render is sent.
Where the driver cannot read the file, every rank refuses before the first step,
and the Workers stay up. Otherwise a list of prompts ends here only on a cfg2
that you set by hand. The render refuses at the step that cfg2 cannot run. Where
a timestep range starts or ends, or free memory changes, that can be in the
middle of the render.
On HunyuanImage 2.1, HunyuanVideo 1.5, Flux 1, Flux 2 and LongCat-Image, and
with a ControlNet on Chroma, Qwen-Image, Mage-Flow and Lens, some of these
lists rendered on earlier builds, because the Worker padded every prompt to one
length and ComfyUI then joined them.

**An NVFP4 file refuses more lists.** Where its layers take one activation scale
from each model call, the card says so instead. ComfyUI then joins some entries
of the two sides in one call and runs the others apart, and no even split gives
each Spark whole calls of ComfyUI's. Entries part by their text length, by the
size of an area or of a mask set to its bounds, by reference images and other
inputs, by a default conditioning, and where free memory does not hold them all.
An area counts even where all texts have one length: ComfyUI gives the negative
a second entry for it. Give the negative the same entries as the prompts, with
their text lengths, areas and inputs, as a Conditioning Zero Out copy does, and
keep more memory free, or use a ulysses topology, one GPU, or an FP8 or INT8
file.

Such a file also refuses some lists only while memory is short. The Worker still
pads a list with a hook LoRA or a default conditioning to one text length. Where
free memory holds only two or three of its entries, the padded calls can part
two texts of one length that one GPU runs together, and each part would take a
scale of its own. ComfyUI reads its free memory at each step, so this too can
stop a render in the middle. Keep more memory free, set the topology to `auto`,
or use a ulysses topology.

At an even latent batch the card can name a batch that looks as if it would
split: `batch=2, which does not split into 2 equal slices of whole
conditionings: it holds 1`. Each rank runs whole conditionings, so one prompt
with two latents is one rank's work. On earlier builds such a call stopped with
the bare error `cfg-parallel rank slicing would split a cond_or_uncond chunk`.

**Related:** entry 96 (the same families before the seam fix, where the render
completed and only elapsed time showed that the topology did nothing).

## 98. A sharded render logs an attention kernel you did not select

**Symptom:** an Ideogram4 render on `auto`, `uly2` or `ring2` runs, and the
worker journal carries a line opening `USP attention kernel: TORCH_FLASH` that
goes on `TORCH_FLASH substituted for` the kernel the Init node's `attention`
widget names, `TORCH_CUDNN` or `SAGE_AUTO`. The render completes normally. On
`cfg2` the same graph logs no substitution.

**Cause:** a sharded topology routes attention through xFuser's ring layer into
yunchang's `pytorch_attn_forward`, and that function restricts torch to one
backend per kernel name. `TORCH_CUDNN` enables cuDNN alone, and cuDNN carries a
head dimension of at most 128. Ideogram4's transformer declares 256. A sage
kernel refuses the same head with `Unsupported head_dim`. So the runtime builds
the sharded attention on `TORCH_FLASH`, which carries up to 256, and says so in
the log.

It substitutes rather than refusing because nothing else runs those kernels on
this family either. ComfyUI orders its own SDPA backends by priority with all of
them enabled, so a cuDNN decline off the sharded path runs flash, and comfy's
sage wrapper catches the kernel's error and calls its pytorch attention. A
`cfg2` or single-box render of this family already computes flash whichever of
the three you select, and the sharded path matches it.

On an older build the render crashes instead: the model loads, the fleet comes
up, and the first attention call raises `RuntimeError: No available kernel. Aborting execution.` about forty seconds in, untyped.

**Fix:** no action is needed. If you want the log line to match the widget, select
`TORCH_FLASH`. If you are comparing kernels, note that this family has no cuDNN
or sage measurement to compare on any topology, sharded or not.

**When it refuses instead.** A head dimension no kernel this build ships can
carry, and a kernel that declines the live probe at load with nothing left to
substitute, both refuse class P at model load, on every rank, before the first
collective. There is no waiver and no consent: the kernel must support the
requested head width.

**Related:** entry 84 (the sol-attn kernel, which refuses its own geometry with
the same class and never substitutes, because no other kernel computes what it
computes).

## 99. A render refuses saying an acceptance fault was injected on that rank

**Symptom:** one box's worker journal carries a class P refusal reading
`acceptance fault injected on this rank`, quoted in the line `load failed on
this rank; refusing on every rank`. The other box refuses with the peer-load
message of entry 94. Nothing was sampled, the fleet is still up, and every
fresh load fails the same way until something changes. Higher up in that same
journal, from when the worker set up, sits a line reading `DEBUG LOAD FAULT
ARMED`.

**Cause:** a debug knob is set on that box's worker.
`DGXM_FAULT_LOAD_RANK=<rank>` makes the rank it names refuse inside the model
load, after every rank has priced the load and before any weight is read.
`DGXM_ACCEPTANCE=1` has to be set on the same worker or the knob is refused and
says in the journal that it stayed off. Both are read once per worker setup and
logged at WARNING then, so the arming line always sits above the refusal it
explains.

The knob tests the readiness exchange between pre-load agreement (entry 93)
and the first render collective (entry 94). External faults such as missing or
truncated files, held pages, or permission changes are normally caught by the
agreement before any checkpoint opens. Timing a permission change against the
load races a roughly one-second window and is not repeatable. This switch
injects the failure inside that window.

**Fix:** take both out of that box's `worker.env`
(`~/.config/dgx-monarch/worker.env`, where a Worker reads them from), or out of
the Worker's environment if they were set there, then recycle (Reset
attached mesh); each actor reads the file as it starts, so no service
restart is needed for the file
([CLUSTER.md](CLUSTER.md#setting-a-worker-side-variable)). The refusal's own
text and the arming line say to unset them and restart the worker; for the
file, the recycle does that. The driver's `Worker switches set on <host>`
line at the next setup, and the Worker's status (`worker_switches`), show
whether any is still set. Nothing else on the box is wrong. The refusal
prices nothing, writes no gate verdict and quarantines no residency setting, and the box
renders as it did before once the variables are gone. If you did not set them,
read it as an acceptance run that leaked into that box's `worker.env` or the
Worker's unit, and check both.

**Related:** entry 94 (what the healthy box refuses with, and the exchange this
knob exercises), entry 93 (the agreement that catches every other injectable
fault first).

## 100. An FSDP render dies with "got mixed torch.Tensor and DTensor"

**Symptom:** the shard build finishes, both boxes report the model loaded
completely, and then every rank fails the render with

```
RuntimeError: aten.addmm.default got mixed torch.Tensor and DTensor, need to
convert all torch.Tensor to DTensor before calling distributed operators!
```

The last frames are `process_conds`, `encode_model_conds`, `extra_conds`, then
a model method with `text_embeds` or `prefix` in its name. Nothing is sampled.
The same render on one box, or under any resident topology, is fine.

**Cause:** ComfyUI runs `extra_conds` once per sampling, before the denoise
loop and outside the diffusion model's forward. Some families reach into the
diffusion model from there to refine the text embeddings, which means those
modules run before any FSDP2 pre-forward hook has gathered anything. If the
wrap sharded them their weights are DTensors while the text states are plain
tensors, and the first matrix multiply stops the render. FSDP replicates them
instead: they ride `ignored_params`, stay plain tensors on every rank, and
never enter a collective. Four supported families reach one, Anima, MiniMax H3,
LTXAV and FLUX.3, and the pack names each of their modules
(`adapters/fsdp_islands.py`).

The cost is bytes, not speed. A rank holds those modules whole where a shard
would have been 1/world of them, 0.74 GiB a rank on the 61.7 GiB H3 file at
world 2 and 1.88 GiB on the LTX 2.5 bf16 transformer. The FSDP capacity line
in the worker journal states the count and the GiB as `auxiliary-module
parameters ignored`, so you can read what a rank replicated.

**Fix:** update dgx-monarch. There is no setting or workaround in the graph:
the decision is made once, inside the wrap, before the model is published. On
an older pack the render fails on every attempt of that family under FSDP, and
the way past it is a resident topology (drop `fsdp` from the preset) until the
pack is updated.

**Related:** entry 88 (the FSDP capacity refusal that stops a launch before
the shard build), entry 92 (an FSDP gate proof that refuses).

## 101. Reading the attach trace after a cluster attach times out

**Symptom:** a render refuses with `attach to workers [...] failed
(TimeoutError()); no further in-process retry runs` (older builds: `the
in-process retry already ran`), and every later render in
that ComfyUI process refuses at once with `this ComfyUI session's Monarch
transport is not reusable after a partial bring-up failure`. Both worker loops
are up, `dgxm doctor` reads clean, and a fresh driver attaches on its first
try. Known triggers include a Worker outage longer than a day,
`dgxm restart` followed immediately by a render, and dead-rank recovery
releasing its latch. In the third case the attach stops after its first
attempt, and its refusal says that no in-process retry ran; its trace reads
differently (below). A refusal that starts `no attach ran` is the id gate in
[#2](#2-every-attach-times-out-after-one-failed-attach): nothing dialed, the
session stays usable, and its trace ends at `close outcome=refused
stage=proc_id`. One that starts `the first attach failed (...), and the id
reading after it found` is the same gate's version check after a failed
first attempt ([#8](#8-version-skew-between-hosts)): nothing restarted, the
session stays usable, and its trace ends at `close outcome=refused
stage=proc_id_reread`.

**What the driver writes.** Every cluster attach writes one line per phase
into the driver log, all sharing a sequence number. Grep the ComfyUI log:

```
grep attach_trace comfy.log
```

Every line reads `attach_trace event=<name> seq=<n> key=value ...`. The `seq`
counts attaches for the life of the driver process, so `grep 'seq=3 '` gives
one attach. Values never contain a space, so `cut`, `awk` and a second `grep`
work on them.

Every attach ends in one `close` line carrying an `outcome` and, unless it
attached, the `stage` it stopped at. Grep `event=close` rather than reading
the tail of the sequence, because a line can land after it: when auto-heal
is on and the attach failed for good (after its retry, or after a released
fleet's one attempt), the best-effort Worker restart for the next session
writes `post_fail_restart` after the close, and a render that attached again
after a Worker restart writes `restart_reattach` after it. A sequence with no
`close` is an attach still running, or a driver process that died during one. A
`client_bind` or `transport_security` the attach refuses writes no line at all:
the driver checks both before the attach starts, and the error in ComfyUI names
the missing setting, or the two addresses when `client_bind` changed.

**The events.**

| event | says |
|---|---|
| `open` | the loop addresses and their count, `client_bind`, the `attach_config_timeout` in force, whether this process had already bound the transport, whether a liveness proof released the fleet just before (`released_predecessor`), whether auto-heal is on, and `init_wait_s`, the bound on the mesh wait |
| `heal_probe` | which loops the pre-attach probe read as down, and which ones it never observed |
| `heal_restart` | the loops read as down (`dead`), or, with `cause=queued_spawn`, the hosts whose running loop may still hold a failed bring-up's spawn (`held`), and the loops the restart is for (every configured loop); a `heal_refused` line after it means that the restart did not go ahead |
| `heal_refused` | a restart the driver was about to make by itself did not go ahead: each host that kept it from that, as `address=in-use` or `address=unread` ([#1](#self-heal-default-on)) |
| `heal_settled` | whether worker health settled after that restart, and how long it took |
| `loop_generation` | one line per loop before every attach attempt: the generation `gen`, the process that holds the loop's LISTEN socket and how long that process has been up, the unit restart count, `proc_id`, the id that process serves and the attempt dials (or why there is none: `bare`, `unpublished`, `other_boot`, `malformed`, `unreadable`, `none`, `unknown`), `monarch`, the torchmonarch that process imported (`absent` from a release that does not record it), and `changed=true` when that process is not the one this driver read last time. A failed first attempt is followed by one more reading, `phase=before_attach_2`, even when no second attempt runs |
| `proc_id_moved` | the loops whose id changed between the dial of the first attempt and the reading after it failed: they restarted during that attempt, so the second attempt dials their new ids |
| `proc_id_prime` | the loops whose id changed since this driver last dialed them, sent one throwaway message before this `attempt` dials ([#2](#2-every-attach-times-out-after-one-failed-attach)), and any of them the message could not reach (`unprimed`) |
| `phase` | one timed step. `phase=transport_enable`, `phase=auto_heal`, or `phase=attach attempt=1..2`, each with `wall_s` and an `outcome` of `ok` or the exception class |
| `attach_call` | the two halves of one monarch attach: `half=attach_to_workers` is the worker config push, `half=initialized_get` is the wait on the mesh, bounded by its `bound_s` (70 s under the shipped 60 s config-push budget) |
| `close` | the terminal line, one per attach, with the total duration. `outcome=attached` is the good end. `outcome=poisoned` names the stage that poisoned this session: `transport_enable`; `attach_1_released`, a released fleet's one attempt failing; `attach_1_reread_refused`, an ordinary attach whose first attempt failed and whose reading after it found no id, so no second attempt ran (a released fleet in that case closes as `attach_1_released`); `attach_2_failed`, any other attach failing both attempts (older builds named it `listener_wait`); or `attach_1` or `attach_2`, the first or second attempt cut short by an exception that does not subclass `Exception`, such as `KeyboardInterrupt`, after which no retry runs. `outcome=refused` means no attach ran: `stage=transport_poisoned reason=earlier_attempt` for a session an earlier attach already poisoned, and `stage=proc_id` for a loop whose id the first reading did not carry, or whose torchmonarch is not the driver's, which leaves the session usable. One refusal follows an attach that ran: `stage=proc_id_reread`, a first attempt that failed and a reading after it that found a loop on another torchmonarch, so no second attempt and no restart ran, and the session stays usable ([#8](#8-version-skew-between-hosts)). `stage=exiting` is an attach the driver's own exit reached: no dial after it, or none after the attempt it cut short, and no id reading, second attempt, poison or restart ([#51](#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)). `outcome=failed stage=auto_heal` is a pre-attach heal that raised, so no attach ran; `stage=unexpected` is any other escape, carrying the exception class as `evidence` |
| `post_fail_restart` | the loops the post-failure Worker restart is for and the failure class that prompted it; a `heal_refused` line after it means that it did not go ahead. It lands after the `close`, as `restart_reattach` does |
| `restart_check` | the reading of the loops' ids that the driver takes when Monarch reports this fleet's actors failed (a SupervisionError) while a render waits for its price or for the answer an identity check asks of every Worker first. It belongs to no attach, so its `seq` is 0. `verdict` is `all`, `partial`, `none` or `unknown`; `moved` and `kept` name the loops with a new id and those with the old one, `unknown` counts the ones it could not read, `waited_s` is how long that wait had lasted, and `wall_s` how long the reading took. With `verdict=all` the attach that follows is the `restart_reattach` below |
| `restart_reattach` | a render, an explicit loader's eager load or a Basic Scheduler node, that met Worker loops restarted under its mesh ([#2](#2-every-attach-times-out-after-one-failed-attach)). `outcome=attached` carries the replacement attach's `seq` and lands after its `close`, with `verdict=all`, the loops that `moved`, the `teardown` that retired the stale mesh (`stop_confirmed` or `liveness_release`) and the detour's `wall_s`. `outcome=refused` carries `seq=0`, since no attach ran, and a `reason`: `partial`, `none` or `unknown` for what the id reading found, or `not_retired` for a stale mesh the liveness proof did not release. `outcome=failed` carries the exception class as its `reason`: a replacement attach that raised, whose own `close` names the stage, or an explicit loader's capacity price that refused before that attach ran, which writes no new `close`. `outcome=retired` is a KSampler Pipeline or Identity Gate render that retired the stale mesh and refused, with `seq=0`, `verdict=all`, its `teardown` and `reason=pinned_session`; such a render's `outcome=refused` reasons start with `pinned_`: `pinned_partial`, `pinned_none` or `pinned_unknown` for the reading, `pinned_leases_held`, `pinned_teardown_in_progress` or `pinned_prior_stop_unknown` for what kept the fleet as before, and `pinned_not_retired` |

**Read the attach timings first.** Each `phase=attach` line follows the `attach_call`
lines of its attempt, which split its duration between the config push and the
mesh wait. A `half=attach_to_workers` that took the entire duration is
a config push that never landed on a loop. A `half=initialized_get` that ran
to its `bound_s` and raised is a push that landed and a mesh that never came
up. Which one you see decides whether the next question is about the loop or
about the driver's own transport.

**Then read the generations.** Each reading is compared with the last one
this driver process took of that loop, in this attach or an earlier one.
`changed=true` says the process holding the loop's listener is not the one
this driver read last time: the loop restarted. With per-start ids that is
expected after a restart, and the reading's `proc_id` is the new id the
attach dials ([#2](#2-every-attach-times-out-after-one-failed-attach)). `changed=unknown` means there is nothing to compare: this
is the driver's first reading of that loop, or this reading did not come back.
`gen=none` means nothing holds the loop's LISTEN socket; that is a reading, so
a loop that goes from a generation to `none` reads `changed=true`.
`gen=unknown` with an `error=` field means the probe did not answer. That loop
is unread, not healthy and not moved: the line reads `changed=unknown`, and
`previous` keeps the last generation this driver did read, so the next reading
that comes back is still compared against something.

**What each of the three cases should look like.**

*After a Worker outage longer than a day.* The restarted loop's
first `loop_generation` line reads `changed=true` with a new `proc_id`, and a
`proc_id_prime` line names it. Attempt 1 spends its whole window in
`half=attach_to_workers`: the config push never lands, because the driver's
channel to that address gave up reconnecting during the outage and stays
closed. The same lines follow a shorter outage when the throwaway message did
not take the loss and the config push itself was dropped. The `before_attach_2`
reading shows the same `proc_id`. On a released fleet the `close` line names
`stage=attach_1_released`; on an ordinary attach, attempt 2 fails the same way
and the `close` names `stage=attach_2_failed`. Restart ComfyUI
([#2](#2-every-attach-times-out-after-one-failed-attach)). If the untouched loop also reads
`changed=true`, something moved a loop without a recorded request. The `heal_probe` line names the loops the probe found
down, and the `heal_restart` line names every configured loop, because the
restart is fleet-wide even when the probe found one loop down.

*After `dgxm restart` with a render posted straight away.* Compare `age_s` on
the `loop_generation` lines with the `wall_s` on the failing `attach_call`. A
loop a few seconds old under an attach that spends its window in
`half=attach_to_workers` says the handshake needs the loop to settle, and the
driver's attach window is absorbing a wait the start path should make.

*After the dead-rank recovery released its latch.* The `open` line carries
`released_predecessor=true`. With per-start ids the first attempt normally
attaches. When it fails, there is only one `phase=attach attempt=1` line, the
`before_attach_2` readings show the same `proc_id` per loop, and the `close`
line names `stage=attach_1_released`: no loop moved, so a second attempt with
the same ids cannot win, and the likely cause is an outage longer than a day
or a dropped config push. A `proc_id_moved` line instead means a loop restarted during
the attempt, and a second attempt runs with its new id.
The recovery is the restart path: both worker loops restarting together, then
a fresh driver process, which attached in 0.75 s in the recovery test
([docs/TROUBLESHOOTING.md #2](#2-every-attach-times-out-after-one-failed-attach)).

**The doctor row.** `dgxm doctor` prints one `listener generation` row per
loop, among that host's rows after its Worker service row:

```
  [ ok ] <host> listener generation: gen=<generation> pid=4242 age_s=612 restarts=0 started=<timestamp> marker=match proc_id=<16 hex digits> running torchmonarch=<version>
```

`gen` is a short digest of the boot id, the process holding the LISTEN socket,
and that process start time. It changes exactly when that process changes and
carries nothing about the box it came from, so it is safe to paste into an
issue. `age_s` is how long that process has been up, `restarts` is the user
unit's `NRestarts`, and `marker` compares the process with the generation
marker that a start by `dgxm update` or `dgxm setup` writes. `marker=absent` is
the normal reading after a plain `dgxm up`, a `dgxm restart` (the driver's
automatic one included) or a hand `systemctl --user restart`: none of them
writes the marker, and the unit clears it before every start. The next
verified update writes it again.
`proc_id` is the id that process serves on this start, which the driver dials;
it normally starts with the 12 digits of `gen`. The row fails when a listening
loop definitely publishes no id (`bare`, `unpublished`, `other_boot` or
`malformed`), because the driver refuses to attach to it, and names the remedy
from [#2](#2-every-attach-times-out-after-one-failed-attach). A loop up for
less than 65 s whose record does not name it yet (`unpublished`, or
`other_boot` after a reboot) warns instead: its record names it within about a
minute of its start (doctor once read it 25 s after `dgxm restart`), so run
doctor again then. An id the probe could not read (`unreadable`, `unknown`)
warns as unobserved. `running torchmonarch` is the version that process
imported, which the env row cannot show because it reads the disk; the row
fails when it is not this checkout's pin, or when a
record with an id carries none (`absent`), because the driver refuses to
attach ([#8](#8-version-skew-between-hosts)). Nothing else in the row moves doctor's exit code.

A host doctor could not read still gets its row:

```
  [WARN] <host> listener generation: unobserved: ssh failed: OSError; the live listener generation is unknown (docs/TROUBLESHOOTING.md #101)
  [WARN] <host> listener generation: unobserved: remote check exited 255; the live listener generation is unknown (docs/TROUBLESHOOTING.md #101)
```

The first is an ssh that raised, the second a remote check that exited nonzero;
the `<host> env` row just above each carries the fault itself. Neither of these
rows moves the exit code; the env row does. Status 255 is ssh's own for a
connection it could not make or lost, so since 1.5.0 the env row then reads
`unobserved` and doctor exits 75. It read FAIL before, and a verified update
put the old release back for a dropped connection. Any other status is the
host's own answer and fails the row. `unobserved: a process holds the worker
port, but this account cannot read which one` means another account's process
listens there: the Worker service row above it says whether that is a conflict.

**Trace limits.** These lines record driver actions and external listener
state, not the worker's protocol health. A wedged loop can retain both its
process and LISTEN socket.

**Related:** entry 1 (the attach timeout ladder and `client_bind`), entry 2 (a
wedged Worker service), entry 87 (the dead-rank recovery whose latch release
leads to case 3).

## 102. A CogVideoX checkpoint reads family `unknown`, or ComfyUI will not load it

**Symptom:** on older builds, a CogVideoX 1.5 file in the
diffusers layout logs `no signature matched this checkpoint header; the
closest is cogvideo (1 of 2 key paths present, missing
time_embedding_linear_1.)`, auto topology gets no table row and no family
preflight, and a sweep marks every cell derived from the template that names
that file `skip:unknown-family`. A CogVideoX template pointed at a file in the
ComfyUI layout runs as usual. On current builds the same file reads
`cogvideo`, and the load can still fail inside ComfyUI with `Could not detect
model type`.

**Cause:** CogVideoX ships under two key spellings. The ComfyUI layout
flattens the embeddings and names its blocks `blocks.`, so a 1.5 image-to-video
file holds `time_embedding_linear_1.`, `ofs_embedding_linear_1.` and
`blocks.0.norm1.linear.weight`. A file straight out of diffusers keeps
`time_embedding.linear_1.`, `ofs_embedding.linear_1.` and
`transformer_blocks.`. Older builds matched only the ComfyUI
spelling. Both spellings now read `cogvideo`, but for the diffusers one that
is a name only: ComfyUI detects CogVideoX from
`blocks.0.norm1.linear.weight` and carries no diffusers conversion for this
family, so no loader can build that file.

**Fix:** read the header keys of the file the template names. Dotted embedding
names mean the diffusers layout. Convert the file by renaming its keys, then
point the template at the converted file. The rename is the whole conversion:
every tensor keeps its dtype, shape and bytes, and the key count stays the
same (1028 keys in the 1.5 image-to-video file, 1024 in text-to-video).
Rename each diffusers key by the first prefix below that matches it, where `N`
is the block index and does not change:

| Diffusers prefix | ComfyUI prefix |
|---|---|
| `transformer_blocks.N.attn1.to_q.` | `blocks.N.q.` |
| `transformer_blocks.N.attn1.to_k.` | `blocks.N.k.` |
| `transformer_blocks.N.attn1.to_v.` | `blocks.N.v.` |
| `transformer_blocks.N.attn1.to_out.0.` | `blocks.N.attn_out.` |
| `transformer_blocks.N.attn1.norm_q.` | `blocks.N.norm_q.` |
| `transformer_blocks.N.attn1.norm_k.` | `blocks.N.norm_k.` |
| `transformer_blocks.N.ff.net.0.proj.` | `blocks.N.ff_proj.` |
| `transformer_blocks.N.ff.net.2.` | `blocks.N.ff_out.` |
| `transformer_blocks.N.` (only the `norm1.` and `norm2.` keys remain) | `blocks.N.` |
| `time_embedding.linear_` | `time_embedding_linear_` |
| `ofs_embedding.linear_` | `ofs_embedding_linear_` |

Keys under `patch_embed.`, `norm_final.`, `norm_out.` and `proj_out.` keep
their names. Rename every key the table covers: a partial rename loads without
an error. ComfyUI detects CogVideoX from `blocks.0.norm1.linear.weight` alone
and loads the state dict with `strict=False`, so a weight left under its
diffusers name is never loaded, and only an `unet missing` warning in the log
says so. A converted file usually carries `converted_from` in its header
metadata, which is a quick way to tell two staged copies apart when both sit
under nearly the same name. A missing OFS pair is not a fault: it says the file
is text-to-video, since only the image-to-video and inpaint surfaces carry the
OFS embedding.

**Related:** entry 91 covers another case where a header identifies a family
but the release cannot render the file.

## 103. A slab-resident LoRA load refuses right before the bake, naming an exact GiB figure

**What happened.** Under `lora_low_rss`, a fresh slab load bakes the stack
through comfy's own full load before the slab reabsorbs the patched keys, and
every key comfy's patcher touches in between is a fresh allocation outside
the slab. `slab_load_fit` prices that transient from the LoRA and checkpoint
headers before either file loads. A target it cannot map onto a single base
key (a diffusers-named LoRA over a checkpoint that fuses q/k/v into one
weight, for instance) makes it charge the checkpoint's whole file size for
that stack, which errs high but is not exact (docs/VALIDATION.md).
This refusal is the exact check behind that estimate: once `ModelStore` has
built the real patch set (`active.patches`), it re-checks MemAvailable against
every patched key's own live byte count immediately before the bake runs, and
refuses typed instead of letting the kernel OOM-kill the worker. A later LoRA
change on the same slab resident (the lazy swap) returns each key to its slab
region as the swap finishes with it, so it holds a second copy of one key at a
time, not of the stack, and this check does not run for it. On two or more
machines the fleet's price before the render asks for the same: the new stack's
files, room for one weight and the floor. A newly patched key whose baked
payload would not fit its slab region turns that change into a fresh load,
where this check prices it. A key that has stayed outside its region since the
fresh load's bake, which this check priced, or a scale with no region of its
size, keeps one copy in cudaMalloc while it stays in the stack, replaced at
each swap; the Worker's `slab_quant_stray_gib` figure and the swap's "quant
strays" log line count those bytes.

**What the message says.** It names the exact duplicate size, the host floor
charged beside it, MemAvailable and the shortfall, under guard
`slab_lora_bake_preflight`. The base weights were loaded, but the bake did not
run and nothing was quarantined: the refusal lands before `_merge_and_free`
allocates anything.

**What helps.** Free unified memory that is not this render's own model
(another resident model, the driver's own text encoder, `dgxm reap`), or use a
smaller LoRA stack. One that patches fewer of the model's weights helps most,
because the duplicate is the size of the patched weights. A narrower rank helps
by what it takes off the LoRA files, which the Worker already holds when it
checks. A lower strength changes nothing, short of 0, which leaves the LoRA
out. `slab_weights=off` is no way out at the default reserve: a stock load of
the same file and stack needs more memory than the slab load and its bake.

**What it does not mean.** It is not evidence that the LoRA price is wrong in
general. The estimate errs high where it cannot map a target, and this backstop
is a second, exact check, not the primary capacity check.

**Related:** entry 5 covers the stock preflight. Unlike entry
53's rescue offers, this refusal is not waivable and has no panel action: slab
is already the residency, and no consent adds memory.

## 104. Worker setup refuses the installed xFuser, or doctor warns about it

**Symptoms:** a render fails at Worker setup with `this Worker's Python (...)
has xFuser 0.7.0, and Worker setup refuses it` (or another version, or `has no
xFuser installed`), and `dgxm doctor` shows a failing `xfuser` or
`<host> xfuser` row. Or doctor shows a warning on those rows that names
`0.7.0+dgxm.npuimport1, the patched build 1.4.0 installed`. Before 1.5.0 stock
0.7.0 failed later, with an import error for
`yunchang.ring.utils.update_npu_out`.

**Cause:** dgx-monarch runs on two xFuser builds: stock 0.8.0 from the package
index, and the patched `0.7.0+dgxm.npuimport1` that an install of 1.4.0 built.
Stock 0.7.0 imports an optional NPU ring helper while it builds CUDA
attention, and released yunchang 0.6.4 lacks that helper, so its attention
cannot start. Stock 0.8.0 guards that import, so the patched build is no
longer needed. No render has been checked on any other version. The package
requirement admits every 0.7 and 0.8.0 release, because no version range can
name the patched build alone, so doctor and Worker setup enforce the exact
list (`src/dgx_monarch/xfuser_build.py`).

**Action:** coming from 1.4.0, move only once the first update from 1.4.0
has finished: the 1.4.0 updater's verified mode refuses the
`tests/conftest.py` that xFuser 0.8.0 shares with torchmonarch (its plain
mode runs no ownership check) ([#155](#155-a-verified-update-refuses-foreign-distribution-inventory-is-ambiguous)).
Then, while no render runs, install stock 0.8.0 with the Python the row
or the refusal names, on the driver and on each Worker host:
`<python> -m pip install --upgrade-strategy only-if-needed xfuser==0.8.0`. It
keeps the installed torch, since xFuser asks only for torch 2.4.1 or newer.
For a local build of 0.8.0 (`0.8.0+<label>`), which pip counts as already
satisfying `==0.8.0`, the row and the refusal give
`<python> -m pip install --force-reinstall --no-deps xfuser==0.8.0` instead.
After a verified update from 1.4.0, an interpreter whose dgx-monarch install
metadata still reads 1.4.0, as the driver's does, gives pip the requirement of
release 1.4.0, `xfuser==0.7.0+dgxm.npuimport1`, and pip then reports a conflict. On the
driver run `<python> -m pip install -e <checkout> --no-deps` with that Python first. On
a Worker host the conflict needs nothing, as
[INSTALL](INSTALL.md#upgrading-from-140) item 30 says.
Then finish or stop every other render on these Workers and restart that box's
Worker (`dgxm restart`; in local mode, where the
actors run inside ComfyUI's own mesh, reset the attached mesh or restart
ComfyUI) and run doctor again. The
patched build still renders and doctor only warns about it, but every box
should run the same build: a Gate PASS names the xFuser build it was proven
under, so a pair on two builds refuses a risky render until they match
([#8](#8-version-skew-between-hosts)), and moving a box from the patched
build to 0.8.0 runs each gated combination's first-use Gate again, once.

Stock 0.8.0 also checks, as it builds the attention, for the package an
attention kernel needs: FA needs flash-attn 2.7.0 or newer and FA3 needs
FlashAttention-3. The patched build does not check, so there dgx-monarch looks
for the package itself. With FA or FA3 chosen in
the Init node and the package missing on a Worker, a cfg, dp or single render
still sets up and renders, since it never runs that kernel, but a sequence
parallel render refuses at load with `FA cannot run the sharded attention on
this Worker`, naming what xFuser reported. Choose TORCH_FLASH, or run that
workflow on a cfg or single topology (for a batch of one, single needs
mode=local with gpus_per_host=1), or install the package into the Python of
every Worker host and then click Reset attached mesh in the DGX Monarch panel
or restart ComfyUI: xFuser looks for the package once, when a process imports
it, so a running Worker goes on refusing.

The GPU import canary exercises the ring import.
[VALIDATION.md](VALIDATION.md#dependency-and-setup-checks) holds the two-host
constructor and fidelity controls of the patched build. On 2026-12-27 stock 0.8.0
and the patched build gave bytes equal latents on two Sparks, on uly2, cfg2 and
ring2 ([the runs](VALIDATION.md#xfuser-0-8-0-2026-12-27)).

## 105. Nodes 2.0 shows nodes and links but no input widgets

**Symptoms:** the Fleet, Identity Gate or dual-Spark split template opens, but
input controls and Note text disappear while nodes and links remain. Opening
a new browser page can appear to help temporarily.

**Cause:** older copies of these templates hold a colon in their top-level
workflow `id`. ComfyUI frontend 1.53.6 keys widgets with colon-separated
fields, so that extra separator stops Nodes 2.0 registering stock and custom
widgets. The failure reproduces with every custom node disabled and one stock
node, without running a model (docs/VALIDATION.md).

**Action:** update dgx-monarch, restart ComfyUI as described in INSTALL, and
reopen the updated template from Browse Templates; the generator drops the
colon. To keep edits in an older saved workflow, remove colons only from its
top-level `id` string and reopen that file. Leave numeric node IDs, links and
widget values unchanged. The repair touches UI metadata only and changes no
sampling or model-residency behavior.

## 106. Sampling finishes but VAE decode runs out of memory

A finished distributed sampler can leave its DiT weights, LoRA backups and
allocator memory resident in the actors while ComfyUI loads the driver's VAE.
On unified memory those allocations compete with the decoder for the same RAM.

For the measured BF16 accelerated Wan Animate 2 recipe, use the BF16 warm
template: it passes the trimmed latent through Clear VRAM at `soft` before
native VAE decode. That frees unused allocator buffers without unloading the
DiT or LoRA backups, so the next prompt or seed reuses them. Its acceptance
runs used 8 GiB driver and Init reserves. A larger reserve can still refuse a
warm render; if you need one, keep it and choose a smaller quantization.

For more capacity at the cost of reloading weights, wire the final sampler or
latent trim into Clear VRAM's optional `samples` input, select `recycle`, set
`include_driver=false`, and wire its `samples` output to VAE Decode. The Wan
Animate 2 memory-saving template uses this order; the standard INT8 template
keeps its model loaded. The node returns the latent unchanged only after the
client-owned actors have retired; persistent Worker services and driver models
stay available. The next distributed render pays a fresh actor setup and model
load. When every fleet of this ComfyUI session has a confirmed stop, there is
nothing to retire: the node starts no fleet and returns the latent at once. A
stop that timed out, or a failed bring-up, still withholds the latent while it
is unresolved.

If the node reports that the recycle did not complete, it blocks decode. Let
active render and result leases finish, or inspect the reported lifecycle
failure before retrying; a busy or unknown outcome does not guarantee that any
memory was released. A Clear VRAM output node with nothing connected sets no
order between sampling and decode. `hard` alone does not guarantee that an
actor's retained allocator memory returns to the OS.

## 107. The same cluster fault repeats on a timer

**Symptoms:** the driver log shows one `cluster fault` ERROR whose body starts
`undeliverable message to cast.`, then lines such as `cluster fault repeated 8
times`. Nobody is rendering. Older builds printed the whole fault
and a browser toast every 30 seconds for as long as ComfyUI stayed up.

**Cause:** the driver renews a client lease against its worker fleet every 30
seconds ([#51](#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)). The renewal is a broadcast, so a fleet that cannot receive it
answers later, as an unhandled fault, and the renewer never sees a failure it
could back off from. Two states do it. In one, the fleet stopped receiving
(it died or was restarted, for example) while the driver sat idle, and the
driver still holds its handle as live. In the other, the fleet latched after a
worker death while a failed render's abandoned lease remains; its renewals
fault once the worker services no longer know the fleet, for example after
they restart.

**Action:** the first report indicates an unreachable fleet.
Queue again or reset the Attached mesh: the driver then finds out what happened
to the fleet and either replaces it or prints what blocks it. The repeat lines
count one fault at 2, 4, 8 and every later power of two; they are not new
faults, and a different fault is always printed whole. For a fleet latched
after a worker death the driver stops renewing by itself and says so once:
`client lease renewals stopped for a fleet latched after a worker death`. An
actor process that survived such a latch then exits at the lease grace, which
lets the next attach prove the fleet gone; with actor reaping disabled it
stays until its Worker service restarts. The measured record is in
[VALIDATION.md](VALIDATION.md#lifecycle).

## 108. cuDNN Ring refuses its native normalization check

**Symptoms:** a Ring render with `TORCH_CUDNN` selected refuses before
sampling with a native LSE, output-contract or processor-binding error. A peer
may report that another rank could not load or verify the model (entry 94).

**Cause:** combining Ring key/value blocks needs each block's real
log-sum-exp (LSE) normalization; a normalized attention output with
placeholder zero LSE values cannot reproduce full attention. The cuDNN Ring
processor calls the private operator `aten._scaled_dot_product_cudnn_attention`
with `compute_log_sumexp` set, and checks a small native output and LSE example
before the rank-readiness exchange. The check fails when the installed Torch
lacks that operator or returns another result layout, when the installed
xFuser or yunchang does not keep the custom processor, or when the native
result is wrong on one worker. It runs after the final model and head binding,
including a warm kernel switch. A request the head-dimension rule already
moved to Flash does not run it. On a supported Ring topology a failing check
enters the same readiness exchange as a load failure, so a healthy peer
refuses before its first Ring communication.

**Action:** keep the failing worker's exact error and compare the installed
Torch, CUDA and dependency versions on both hosts. Make any update through the
normal verified workflow while no render runs. Do not replace LSE with zeros,
loosen the comparison tolerance, or treat a passing CPU stub test as native
cuDNN validation. Switching to another supported attention kernel is a
separate configuration and needs its own reference comparison. Ring with FSDP
still refuses.


## 109. pip check reports cuSPARSELt is not supported on this platform

**Symptom:** on Linux ARM64, pip 24.2 and later report:

```text
nvidia-cusparselt-cu13 0.8.1 is not supported on this platform
```

**Cause:** the official wheel's filename says `manylinux2014_aarch64`, but
its internal `WHEEL` tag is `py3-none-manylinux2014_sbsa`. The internal tag is
invalid. Installation selects the wheel by its filename; pip 24.2 and later
check the recorded tag. Pip 24.0 does not perform that check.

The defect affects the cu13 ARM64 wheels for 0.8.0 and 0.8.1. Versions 0.9.0,
0.9.1 and 0.10.0 have the correct tag, and the x86_64 wheels are unaffected.
PyPI files cannot be replaced, so 0.8.1 cannot be corrected in place. PyTorch
still pins 0.8.1 and links against its library. Installing 0.9.x would create
a dependency conflict. The tag error does not affect imports or renders.

**Action:** run the repository's dependency checker using the ComfyUI Python
and repository path selected in [INSTALL](INSTALL.md#install-from-source):

```bash
"$COMFY_PYTHON" "$REPO_DIR/tools/check_dependencies.py"
```

The checker runs `python -m pip check` with that same interpreter. A successful
check with no errors passes silently. It accepts the line above only when it
is the sole error, the host is Linux aarch64, and the installed
`nvidia-cusparselt-cu13` version is 0.8.1 with the invalid internal tag.
It downloads the [official wheel](https://pypi.nvidia.com/nvidia-cusparselt-cu13/nvidia_cusparselt_cu13-0.8.1-py3-none-manylinux2014_aarch64.whl),
checks SHA-256
`4dca476c50bf4780d46cd0bfbd82e2bc10a08e4fef7950917ce8d7578d22a23f`,
and compares every installed wheel member except `RECORD`, which pip rewrites.
This requires network access. No package or metadata is changed.

After verification, the tool prints one line identifying a known upstream
platform-tag failure, its verified wheel hash and [issue #5](https://github.com/Deen-Media/dgx-monarch/issues/5).
Save that line with the installation record. A download failure, mismatched
file or hash, different platform, or any additional dependency error fails
the check and preserves the full pip output. Resolve the failure before
continuing; do not downgrade pip or change the working Torch/NVIDIA packages
to bypass it. Continue with the required imports, Doctor and saved distributed
render after the dependency check passes.

The remaining upstream blocker is PyTorch's dependency pin. Watch the
cuSPARSELt entry in PyTorch's
[`generate_binary_build_matrix.py`](https://github.com/pytorch/pytorch/blob/main/.github/scripts/generate_binary_build_matrix.py).
Remove the allowlist entry only after the pinned Torch build depends on
`nvidia-cusparselt-cu13>=0.9.0` and a fresh ARM64 environment passes dependency
checks, imports and the ARM64 CI job. A corrected NVIDIA wheel alone does not
meet that condition.


## 110. Verified update refuses color-matcher test files

An older updater can report `the driver's torchmonarch does not match the
current checkout's exact pin` even when the pinned files are intact. The
underlying ownership error distinguishes a real file conflict from an
unsupported package layout.

The official color-matcher 0.6.0 wheel includes three test images both inside
`site-packages/tests/data` and through the wheel's external data directory.
Pip also records compiled bytecode for its installed CLI script. These are
valid [installed-package records](https://packaging.python.org/en/latest/specifications/recording-installed-packages/#the-record-file),
but older Monarch verifiers reject their path shapes. The wheel also adds an
empty `tests/__init__.py`, which turns the shared test namespace into a regular
Python package. That affects the bundled test namespace; it is not an overlap
with a pinned TorchMonarch file.

The compatibility check recognizes only the known external records for
color-matcher 0.6.0, binds its three in-tree images to their official hashes, and verifies
its uniquely owned, empty test initializer. It never reads or changes external
record targets. Every pinned TorchMonarch file must still match; changed
payloads, duplicate claims, nonempty initializers and runtime-package shadows
remain errors. A successful ownership check does not prove the rest of an
update or a render will pass.

### Recover an installation with an older verifier

Keep the original checkout, environment and Worker sources unchanged. Save the
failed update receipt and close ComfyUI. Use a separate clean checkout at the
reviewed fix commit to run the same verified update against the original
installation:

```bash
REPO_DIR=/absolute/path/to/the/installed/dgx-monarch
COMFY_PYTHON=/absolute/path/to/the/existing/environment/bin/python
CONFIG_PATH=/absolute/path/to/cluster.toml
FIX_COMMIT=REPLACE_WITH_REVIEWED_FULL_COMMIT
CONTROLLER_DIR="$(mktemp -d /tmp/dgxm-update-controller.XXXXXXXX)"
git clone --no-checkout "$(git -C "$REPO_DIR" remote get-url origin)" "$CONTROLLER_DIR"
git -C "$CONTROLLER_DIR" checkout --detach "$FIX_COMMIT"
"$COMFY_PYTHON" -I -B "$CONTROLLER_DIR/tools/update_from_checkout.py" \
  --repo "$REPO_DIR" --config "$CONFIG_PATH" --target "$FIX_COMMIT"
```

Replace the placeholders with discovered installation paths and the reviewed
commit before running the commands. The recovery tool requires matching Git
origins, a clean controller at the exact selected commit, and an unchanged
original checkout. It preserves the normal activity and ownership checks,
confirmation, release verification, receipts and rollback. The original
checkout advances only after the verified update succeeds. Keep the controller
checkout and recovery records if the outcome is incomplete.

Do not reinstall TorchMonarch repeatedly, delete package test files, edit
`RECORD`, or suppress a distribution to get past this error. If the check
reports another conflict, preserve it for diagnosis. Older Ultralytics wheels
that claim actual TorchMonarch files are a separate collision and remain
rejected.

## 111. dgxm is missing from an ordinary terminal or launcher installation refuses

Installing the package places `dgxm` in the selected Python environment's
`bin` directory. A full-path command working while bare `dgxm` is missing is
a PATH issue. Activate that environment, use the full executable path, or
install the optional managed launcher following [INSTALL](INSTALL.md#launch-and-handoff).
The TUI extra must also be installed through the documented constrained
dependency procedure.

`dgxm launcher --check` plans without writing; `--apply` installs only the
local launcher. An identical rerun preserves it. Unmanaged commands, edited
launchers, and symlink targets or parents are refused. Inspect the existing
destination and choose another location rather than replacing an unrelated
command. A held launcher lock requires the other installer to finish; it is
not a reason to delete its lock file.

A launcher or a launcher directory that another account can write is refused
too, whether by a shared group, by everybody, or by a POSIX access list. The
refusal names the path and the command that corrects it, and for the file it
starts with `launcher` alone:

```text
launcher directory /home/user/.local/bin (mode 0777) can be written by another account; run chmod go-w /home/user/.local/bin
```

A folder that only your account's own private group can write passes: that is
the 0775 that Ubuntu's umask 0002 gives. A launcher directory that belongs to
another account is refused with `choose another place with --destination`.

In the ordinary terminal, check `command -v dgxm` and `dgxm version`; use
`hash -r` to clear Bash's cached command lookup. An alias, function or earlier
PATH entry can still select a different command. The installer reports its
own PATH view and does not edit shell startup files. A missing saved config
refuses; reinstall the managed launcher for the new config or pass a leading
`--config` override. For the dashboard, separately verify the ComfyUI endpoint
and pass `top --host HOST:PORT` when discovery does not select the intended
driver. A CLI launcher does not start ComfyUI or Worker services.

## 112. The torchmonarch canary reports semantic drift against a new release

**Symptom:** `torchmonarch-canary` fails its final compatibility gate while the
checked repository pin passes. This is separate from `comfy-canary`, which checks
ComfyUI compatibility. The dependency canary installs the candidate only in a
scratch environment; it does not change the repository pin or running Workers.

Read the Actions summary and the `torchmonarch-surface-<run_id>` artifact.
`checked-pin-report.md` compares the installed pin with the committed baseline;
`latest-vs-pin-report.md` compares the latest stable release with that pin.
The final gate names failed stages, and installation logs remain in the artifact.

The 2026-10-12 alert compared the passing 0.6.0 pin with
[Monarch 0.7.0](https://github.com/meta-pytorch/monarch/releases/tag/v0.7.0), which
removed `Future(coro=...)` construction and the `actor_queue_dispatch` setting.
The former was used only by this canary, so its failure did not demonstrate a
production Future failure. The probe now obtains a Future from the public
channel API before testing `.get()` inside an asyncio loop. Queue dispatch is
now unconditional upstream, but the removed setting still requires review.

On 2026-10-12 the development pin moved to 0.7.0, with a regenerated ARM64 schema-2 baseline,
and the canary then installed Torch 2.12.0+cu132. It additionally requires a native RDMA import,
an empty native action and a separate `cpu-smoke` run. The smoke checks local
actors, concurrent dispatch, terminal timeout cancellation for decorated
Futures, re-observable endpoint timeouts and lazy ProcMesh shutdown. Since
2026-10-13 it also times out a ProcMesh stop at once and requires that stop to
stay cancelled and its procs to answer until a fresh stop. Neither
stage contacts configured Worker services or exercises a GPU/fabric.

On 2026-11-17 the development pin moved to 0.8.0, which removed
`pytokio.PythonTask`; the canary now watches `handle.Handle`, the object
under every returned Future, and awaits a resolved one inside an asyncio
loop. The canary installs Torch 2.15.0 from the cu132 index, the build this
release ships on, and the checked baseline is the canary workflow's own
`pin.json` from that environment, so the exact-pin comparison sees the same
Torch on both sides. The manifest also lists the names the teardown, the
fault hook and the root log level guard rest on, and the
`lifecycle_config_defaults` probe records direct spawn and the two stop
limits as the runtime reads them back. The CPU smoke checks that the first
`this_host()` sets the root logger to INFO; that a refusing per-rank launch
command raises its own exception on the calling thread before anything
spawns; that a refusing constructor fails `initialized` with Monarch's abort
words ahead of the traceback; that a spawn with a bootstrap runs it in a
`SetupActor` inside a `bootstrap_main` process that carries the bootstrap
marker; and that a dead proc of that spawn raises faults whose `mesh_name`
names its `setup-` and `log_level-` meshes beside the actor's own. A second
smoke script starts two Worker loops on loopback, kills one under a named
proc mesh and stops the mesh: it checks that the controller's report says
"error stopping proc mesh" with a `Timeout(` rank, that the pack's own
matcher takes it for a stop registered under the mesh's name, as it must
for the pack to tie that report to its stop, and that the stop's own Future
is still pending.

Complete the
[pin-bump procedure](../skills/dgx-monarch-dev/SKILL.md#torchmonarch-bump-procedure-63)
before deployment. Review the candidate's shutdown-timeout cancellation and immediately started
RDMA buffer drops as well as dispatch behavior; unchanged signatures do not
prove those ownership contracts. The last such review, of 2026-10-13, read
torchmonarch 0.7.0
([VALIDATION](VALIDATION.md#ownership-and-actor-start-review-2026-10-13)). For
the current pin, 0.8.0, no new review is on record.
Do not refresh the baseline or suppress drift
just to clear the alert. CPU surface checks do not establish hardware or native
RDMA acceptance.

## 113. Lifecycle commands refuse with POLICY_STALE after a policy edit

**Symptom:** after a change to any `[monarch]` setting other than
`startup_timeout_s`, or to `cluster.rdma_latent_return`, on an installation that
guided setup or a verified update wrote, `dgxm restart`, `dgxm up` and
auto-heal refuse with `POLICY_STALE` and point here. `dgxm doctor` fails the
host's `worker policy` row with `STALE`. The Worker services keep running:
restart checks every host before it stops any of them, and a host whose check
goes unanswered is a refusal too, so it stops none.

**Cause:** each Worker unit carries the policy resolved from cluster.toml as
`--runtime-policy` arguments, plus `--native-rdma` when native return is on.
Only guided setup and a verified update write a managed unit, so editing the
file leaves the installed unit with the earlier policy. A unit whose only
difference from the generated unit is a well-formed policy other than the
current one reads `POLICY_STALE`, and lifecycle commands refuse to start it. A
unit with no policy arguments counts as current only while cluster.toml selects
the default policy with native return off. Any other difference from the
generated unit, including a malformed policy argument, still reads
`FAILED_SOURCE_LAYOUT`.

The same source check names three other failures, none of them a stale
policy. `dgxm restart`, a syncing `dgxm up` and the `dgxm doctor` env row
print them with the host, the exit code and, when there is one, the last
stderr line:
`FAILED_WORKER_INTERPRETER` (exit 126 or 127: the shell could not run
`cluster.python` on that host), `FAILED_LIFECYCLE_LOCK` (the lifecycle lock
wrapper failed before the check gave a verdict, for example because the home
folder is a symbolic link, or because the group or others can write a folder
above its lock) and `FAILED_SOURCE_PROBE` (the check exited without a verdict).
Doctor runs the check without the lock, so it never reports
`FAILED_LIFECYCLE_LOCK`; an exit without a verdict reads `FAILED_SOURCE_PROBE`
there. Fix the cause the line names on that host, then run the command again;
the remedy below is for `POLICY_STALE` only. `dgxm up` without a copy and `dgxm
down` name the first two after `UNKNOWN`. A line that says the home folder of
the account is a symbolic link means the last part of the path itself: set that
account's home to the real path. A link further up, such as a linked `/home`,
is fine.

A stderr line that ends in `unsafe lock parent` means that `~/.local`,
`~/.local/state` or `~/.local/state/dgx-monarch` on that host belongs to
another account or can be written by its group or by others. Earlier releases
created these folders that way under Ubuntu's `0002` umask when a command such
as an update, Studio or the desktop entry's installer was the first to need
them. Run this on that host, then repeat the command (`chmod` only reports a
folder that does not exist yet):

```bash
chmod go-w ~/.local ~/.local/state ~/.local/state/dgx-monarch
```

**Remedy:** stop ComfyUI, then run a verified update to the commit the driver
checkout already has:

```bash
dgxm update --verify --target HEAD
```

The update stages a fresh release of that commit, stops the Workers, writes
units rendered from the current cluster.toml, starts them, and runs Doctor and
the cluster smoke. A check that definitely fails restores the earlier units
and release. The
usual [verified-update conditions](INSTALL.md#updating) apply: a clean
checkout, a reachable `origin`, and no ComfyUI, Render session or actor
running. A transport-policy change needs a fresh driver process in any case.
To back out instead, restore the earlier settings; the installed unit then
matches again. If config loading now refuses the earlier value, as after an
upgrade that tightened `[monarch]` validation, fix the value in cluster.toml,
then run the command above to re-render the unit. The update, like the probe,
checks the unit's policy argument for its keys, value types and canonical
encoding but not its values, so it also re-renders a unit whose policy value
someone edited by hand. A hand edit that breaks that form, or that changes any
other line, reads `FAILED_SOURCE_LAYOUT`, and the update refuses that unit
with `prior_worker_drift`.

A verified update run from a checkout older than Worker policy arguments
writes units without them. Those units are current under the default policy
with native return off. Under any other policy, the new release's Doctor step
fails the `worker policy` row and the update restores the prior release. Run
that update with `rdma_latent_return = false`, then restore the setting and
run the command above.

## 114. Every combination runs its first-use Gate again after an update

**Symptom:** after deploying the 2026-10-12 change that narrowed the Gate's
configuration fingerprint, the first render of each model, residency and LoRA
combination runs the Identity Gate again, although `cluster.toml` is unchanged.

This is expected, once per combination. Deploying any new source already
re-proves every combination (the note at the top of this page), so the
narrowed fingerprint changes nothing you can see at that deploy. Let each
combination prove itself once; nothing needs clearing. The narrowing matters
only for later `cluster.toml` edits: editing a setting that
[DESIGN.md](DESIGN.md) §5.2 lists as outside the fingerprint keeps PASS rows,
and every other edit still needs a fresh proof.

## 115. A render fails with `NativeReturnLatchedError` and later renders return by messaging

**Symptom:** with `rdma_latent_return = true`, a render fails after the workers
finish, and its error names native RDMA latent return and the latch. The driver
log carries one WARNING saying native return is latched off for this ComfyUI
process. Later renders return their latents by actor messaging, so large
latents come back slower but complete. `/dgxm/telemetry` shows
`native_return_latch` beside `return_ownership`, with `latched: true`, the
failed read's exception type as `reason`, `latched_unix_s`, `fault_count`,
`last_fault_unix_s` and `clears_on: driver_restart`.

**Cause:** a native latent read failed on the driver. Any failure of a native
read on the driver trips the latch: a queue-pair initialization timeout, a
registration or read failure, a read timeout, a policy readback refusal, a
failed ACK, or a refusal before the read starts, including a read on a lease
that already retired. A read that fails once ComfyUI is closing, because the
driver's exit refused it or Monarch's exit step cut it, is the one exception: it
does not trip the latch and its WARNING does not print, since no later setup
will read the latch. A read cut mid-flight still keeps its destination owned
until the process ends, as any failed read does, and the ERROR that reports
that poisoned ownership does not print at exit either: its drops are left
unconfirmed on purpose then
([#51](#51-a-worker-actor-outlives-its-client-and-holds-tens-of-gib)).
Ownership settles as
[#29](#29-large-rdma-latent-return-fails-after-workers-finish-rendering)
describes: nothing is dropped or acknowledged without proof, a started read
keeps its destination, and the failed render's lease stays abandoned. Before
the latch, the recycle and retry built fresh actors that registered natively
again, so the same fault repeated on every render and kept one more latent
each time. Now the driver records the fault, and every later setup asks the
actors for messaging. The return mode is part of each actor's setup identity,
so the fresh fleet sets up in messaging mode. The latch changes only what the
next setup requests; it never frees, drops or acknowledges anything.

**What to do:** the next normal render or Fleet queue resets the attached mesh
once when the abandoned lease is its only obstruction
([#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)),
so a Fleet re-queue after a native fault now heals on its own. When something
else also blocks, or the reset cannot confirm its ProcMesh stop, Fleet still
refuses with `LifecycleBusyError` (`... reset the Attached mesh first`).
Follow the recovery the refusal names, or run **Reset attached mesh**, then
queue again.
On 2026-10-13, before Fleet ran this reset, a failed Fleet wave on the paired
Sparks left two abandoned samples and one poisoned RDMA owner, and the next
Fleet queue refused this way; after a manual reset the next one completed by
messaging, with the latch and the poisoned owner still in place. Diagnose
the native path from
the original error, which the typed error carries as its cause:
[#75](#75-native-rdma-fails-at-qp-rtr-because-the-two-ends-selected-different-rails)
covers rail selection. A Fleet job fails the same way, with the same typed
error.

**Clearing:** only a ComfyUI restart clears the latch. Neither **Reset attached
mesh** nor the automatic reset clears it: both stop the actors through the same
recycle, the driver still holds any retained destination, and a recycle does
not show that the fault went away. Fix the fault, then restart ComfyUI; the
next setup requests native return again. To stay on messaging across restarts,
set `rdma_latent_return = false`; on a managed installation, follow
[#113](#113-lifecycle-commands-refuse-with-policy_stale-after-a-policy-edit).

**Held latents:** each native read that failed after it started holds its
destination latent in the driver process until ComfyUI exits. The latch changes
only what the next setup requests, so work already dispatched on the native
fleet when the fault hit still reads its latents natively: the rest of a Fleet
wave, or the other renders in flight under `pipeline_depth`. Each of those
reads that fails after it starts holds one more. Fleet keeps at most one job
per GPU in flight and stops after the failed wave, and the pipeline sampler
keeps at most `pipeline_depth` renders in flight and stops after a failure, so
one fault holds at most one wave or one pipeline window of latents. There is
deliberately no per-process cap and no operator release for them. Native
return is opt-in (`rdma_latent_return` defaults to false), the latch sends
every later render to messaging, and the count is bounded, so one ComfyUI
restart frees them all.

## 116. An Anima render refuses because ComfyUI passed an argument to the attention op

**Symptom:** an Anima render on a sequence-parallel topology (ring, uly or
hybrid) refuses with a class P message: `anima self-attention: ComfyUI passed
'<name>' to the attention op dgx-monarch installs, and this release does not
apply that argument under sequence parallelism.`

**Cause:** dgx-monarch replaces the attention op on each Anima self-attention
block, and ComfyUI's cosmos attention calls that op directly. The op accepts
the arguments ComfyUI passes today: `transformer_options`, the per-block
`preferred_attention` and q, k and v in single-use containers. A newer
ComfyUI passed one more. The sharded attention cannot apply an argument it
does not know, and dropping it could change the output, so the render stops
before any attention runs. Nothing is wrong with the checkpoint, the fleet or
the graph.

**What to do:** run the workflow on topology `single` (mode=local with
gpus_per_host=1) for a stock one-GPU render, or run a ComfyUI build this
release supports. Report the argument name: a dgx-monarch release has to
adopt it, either applying it under sequence parallelism or refusing it for a
stated reason. No consent or waiver bypasses this refusal.

## 117. A render refuses because the checkpoint or a LoRA pins an attention kernel

The refusal reads "this model pins an approximate kernel on its attention
modules" and carries the Sol-Attn waiver card. ComfyUI lets a checkpoint, or a
LoRA with `diffusion_model.<module>.comfy_attention.config` keys, pin an
attention kernel on each attention module. ComfyUI skips a LoRA's key in
another form, and dgx-monarch asks nothing for it, except in the BFL,
MOSS-Image and USO control LoRA formats: ComfyUI puts `diffusion_model.` before
every key of those files itself, so there the bare
`<module>.comfy_attention.config` key is the one that counts. It ships
`comfy_kitchen_sol` (sparse attention, with a tau), `comfy_kitchen_int8` (q, k,
v and the attention weights rounded to 8 bits) and, from ComfyUI 0.48.0,
`comfy_kitchen_spark` (the top share of key blocks only), and all are
approximate by construction. On a topology without sequence parallelism ComfyUI
runs the pinned kernel as it does on one GPU. In a world of one GPU (one rank:
`mode=local` with one GPU, or one Spark by itself) the checkpoint's own pins
run as stock ComfyUI runs them, so nothing refuses and nothing is stamped. On
cfg2 and dp2, on a `single` preset on a two-rank mesh, which resolves to dp2 on
the Worker, on cfg2+fsdp and dp2+fsdp for an fp8 or int8 checkpoint, which
keeps its pins, and in a world of one GPU when a LoRA in the stack sets,
restates or changes a pin, dgx-monarch refuses before any sampling unless the
operator has granted the waiver. The message names the kernels, the number of
attention modules and the topology; [ADAPTERS.md](ADAPTERS.md) has the
contract. cfg2 and dp2 keep the card for a checkpoint's own pins because a cfg2
render measured a small gap against the pinned one-GPU render on a short prompt
(docs/VALIDATION.md, FLUX.3 Klein), whose cause is not established. On
cfg2+fsdp and dp2+fsdp an fp8 or int8 checkpoint keeps its pins, and they ask
too. A bf16 or fp16 checkpoint whose own header pins asks nothing there: the
FSDP launch check does not count its uint8 config tensors, and the shard build
reloads the weights without them, so its pins do not run. The Init widget's
kernel runs instead, so the render differs from stock's pinned render on one
GPU by construction, as on uly2, and the record says dropped (FSDP shard
build).

The FLUX.3 Image Klein INT8 ConvRot files are the first shipped checkpoints
that pin a kernel: comfy-kitchen's INT8 attention on 33 attention modules, the
five image blocks and the 28 single blocks. Their testing graphs render on
one GPU with the pins and no card. On dp2 they refuse, because their batch of 1
does not divide, and ask for the waiver at a batch of 2. On cfg2 both ask for it:
the Base file, at CFG 3.5, then renders, and the step-distilled one refuses,
because CFG 1 leaves nothing to split. They render without it
on uly2, which drops the pins and runs exact attention, so a
uly2 render differs from stock INT8 on one GPU by construction. The BF16 and
NVFP4 files pin nothing, and the shipped FLUX.3 templates use BF16.

The MOSS-Image INT8 ConvRot files, the SFT, Base and Kromoss checkpoints, pin
comfy-kitchen's INT8 attention on all 42 blocks and on neither text-embedder
block. Their testing graphs render on one GPU with the pins and no card. On dp2
they refuse, because their batch of 1 does not divide, and ask for the waiver at a
batch of 2; cfg2 refuses first while the layer-22 skip is on, and asks for the
waiver without it. They render without it on uly2, which drops the
pins and runs exact attention, so a uly2 render differs from stock INT8 on one
GPU by construction. The BF16 files pin nothing, and the shipped MOSS-Image
templates use BF16.

**A spark pin gets no card.** `comfy_kitchen_spark` attends only its kept
share of key blocks (the config's `keep_percent`, 20 when the config leaves it
out) and skips the rest; the record names that share, for example
"comfy_kitchen_spark keep=20%". Where its pin would run it refuses with no
waiver card, because this release has no card for spark: its risk text, the
agreement between ranks, the output stamp and the audit row are not built yet.
A waiver granted for another kernel does not cover it. Render it on uly2, where
dgx-monarch drops the pin, or on one GPU with the checkpoint's own pins, which
run as stock runs them. ComfyUI 0.47 and older ignore the method, and so does
dgx-monarch there.

**Which to pick.** On one GPU a pinned file renders with its publisher's INT8
attention, as stock ComfyUI does. On uly2 it renders with exact attention,
which stock ComfyUI cannot do with that file. The two differ a little, and the
render record says which one ran: "kept" for the pins, "dropped (sequence
parallelism)" for exact attention.

**What to do:** either accept the card and queue the render again, render on
one GPU without the LoRA that sets the pin, or pick a sequence-parallel
topology such as uly2, where dgx-monarch drops every pin and
the Init widget's kernel runs (exact under TORCH_FLASH; the Sol card appears
there only if the widget selects Sol). The card grants the Sol-Attn waiver for
this checkpoint with its LoRA stack, this topology and world, and exactly the
kernels it names with their parameters, so a changed tau, kernel or LoRA asks
again; headless, set `DGXM_WAIVE_KNOWN_WRONG=sol_attn` on the driver or follow
the consent recipe in
[#84](#84-a-sol-attn-render-refuses-with-a-waiver-card-or-stalls-on-its-first-call).
Under the waiver each rank whose pins would run logs KNOWN-WRONG MATH
PROCEEDING UNDER WAIVER, dgx-monarch stamps the output rendered-under-waiver,
and the gate ledger gets a use row under the guard `sol_attn:checkpoint_pin`.
Removing the LoRA that carries the pin also clears the refusal. Under
dual-model cfg2 each checkpoint that pins gets its own card, which names that
checkpoint and covers it with its own LoRA stack: when both pin, accept the
first card, queue again and accept the second. One card covers both when they
are the same file with the same options and LoRA stack. If the refusal comes
back after the grant, a LoRA may name another kernel for a module this model
does not have. The grant then holds a kernel that never runs and does not match
the ones that do, and `DGXM_WAIVE_KNOWN_WRONG` does not help either: remove
that LoRA, or pick a sequence-parallel topology.

**On cfg2+fsdp and dp2+fsdp under `auto_gate=first_use` the grant is not
enough.** FSDP has no stock residency to fall back to, so such a render needs
a Gate PASS, and the first-use ceremony that would earn one renders without
waivers and ends on this guard. A pin that runs there (a LoRA's, or an fp8 or
int8 checkpoint's) therefore refuses even after the grant. Render it on
uly2+fsdp, where dgx-monarch drops the pin, with `auto_gate=off`
([#67](#67-what-auto_gateoff-costs-and-what-it-does-not)), or on a topology
without fsdp. On a resident topology such as cfg2 the ceremony ends on this
guard too and changes no residency setting. Under `auto_gate=first_use` every
new combination there runs that ceremony before it renders, because the
default `slab_weights=auto` makes it risky, so a checkpoint that pins pays
for it even with no LoRA. After the ceremony the combination renders
under stock residency, and that answer stands for the rest of the ComfyUI
session: the grant does not run the ceremony again, and each new session
runs it once more. On one GPU a checkpoint's own pins meet no guard. With
`slab_weights` on, the ceremony there runs every leg with the pins, slab
residency included, and keeps the levers. With `slab_weights=auto` the pinned
FLUX.3 Klein and MOSS-Image files load on stock residency, so without a LoRA it
has nothing to compare, renders no leg and ends INCONCLUSIVE.
To keep the slab and low-RSS levers on cfg2, grant the card
and set `auto_gate=off` for that graph
([#66](#66-the-gate-says-inconclusive-on-a-graph-with-no-lora),
[#67](#67-what-auto_gateoff-costs-and-what-it-does-not)).

**Reading the record.** The `render.last` block of `/dgxm/telemetry` and
`benchmark/run_matrix.py` result rows carry `attention_pins` (pinned attention
modules per kernel), `attention_pins_ran` and `attention_pins_dropped`
(modules per reason). The sidebar's last-render line, the run_matrix console
and the driver log print one line, for example "render pinned:
comfy_kitchen_sol tau=0.7 x 40 modules, kept". Under dual-model cfg2 each cfg
rank renders its own checkpoint, so the three fields add the two models'
modules. When both models pin, `attention_pins_models` carries each model's
own fields under `cond` and `uncond`, and the line gives one clause per
model, for example "pinned: cond model: comfy_kitchen_sol tau=0.7 x 20
modules, kept; uncond model: comfy_kitchen_sol tau=0.7 x 10 modules, dropped
(kernel unavailable on this host)". The count is per attention
module, so a block whose self- and cross-attention are both pinned counts
twice. "kept" means dgx-monarch left each pinned module's kernel in place: the
record reads the pins from the load and the topology, and it does not count
attention calls. A kept pin is dispatched by ComfyUI to its pinned kernel, as
on one GPU; the kernel itself still runs exact attention on a masked call
(Sol) or on a float32 call with `low_precision_attention` off (int8). A pin
does not run for one of three reasons: `sequence parallelism`; `FSDP shard
build`, for a pin the shard build of a bf16 or fp16 checkpoint cleared on any
`+fsdp` preset; and `kernel unavailable on this host`,
where ComfyUI could not bind the kernel and runs its default backend.
A render on more than one rank still refuses for an unbound pin, because every
rank must reach the same verdict and a peer may bind the kernel; a render on
one GPU asks nothing for it. The `attention` fact keeps naming the Init
widget's kernel.

**Probing it on hardware without patching a checkpoint.**
`tools/make_pin_probe_lora.py` reads a checkpoint's safetensors header, finds
one family's attention modules from their query projection keys, and writes a
small LoRA that holds only `diffusion_model.<module>.comfy_attention.config`
tensors:

```bash
python tools/make_pin_probe_lora.py \
  ComfyUI/models/diffusion_models/wan2.1_t2v_14B_fp8_scaled.safetensors \
  ComfyUI/models/loras/pin_probe_wan21_sol.safetensors \
  --family wan21 --kernel comfy_kitchen_sol --tau 0.7
```

It knows krea2, anima, kandinsky5, wan21, qwen_image21, flux3, flux3_early,
moss_image and moss_image_text, and its docstring lists the key pattern for
each. `flux3` pins every FLUX.3 block; `flux3_early` pins only the five text
and five reference blocks, which every rank runs whole before the sharded
blocks. `moss_image` pins every MOSS-Image block and both text-embedder
blocks; `moss_image_text` pins only the two text-embedder blocks, which every
rank runs whole on ComfyUI's default attention. It pins
self-attention by default. `--cross`
adds cross-attention, for int8 only: Sol needs q, k and v of one shape with a
head dimension of 128, and cross-attention gives its keys and values the
text's length, not the image's. `--blocks N` pins only the first N modules.
Load the file with a LoRA loader at strength 1.0, since strength 0 stages no
pin. On cfg2 under `auto_gate=first_use` the first queue runs the first-use
ceremony above, then shows the card; after the grant expect a stamped render
on stock residency whose record reads "kept". On one GPU the probe LoRA's pin
is a LoRA's, so it shows the card there too. On uly2 expect no card and a
record that reads "dropped (sequence parallelism)"; on cfg2+fsdp or dp2+fsdp
under `auto_gate=first_use` expect the refusal above even after the grant. The file
patches no weight, and slab residency prices it as no bake.

## 118. Workers in release slots still run the previous version after a plain update

**Symptom:** after a plain `dgxm update`, one of these appears:

- `dgxm doctor` fails a host's `worker release version` row: the host "runs
  dgx-monarch X from release slot ..., but the driver runs Y";
- a host's `env` row ends in `version skew vs driver pin`;
- `dgxm update --verify` refuses with `prior_worker_drift` ("worker hosts do
  not exactly match the current driver release");
- `dgxm update --verify` refuses with `driver_pin_drift` ("the driver's
  torchmonarch does not match the current checkout's exact pin"): put the
  driver's pin back first, with the command it prints
  ([#8](#8-version-skew-between-hosts)), then run it again;
- the first-use Gate refuses with "Gate pre provenance package source does not
  match driver";
- with a driver on 1.2.0 or later and a slot on a release before 1.2.0, a
  render refuses before dialing with `no attach ran: ... its loop runs an older
  release that serves the bare address` ([#2](#2-every-attach-times-out-after-one-failed-attach)),
  and `dgxm doctor` fails that host's `listener generation` row.

From 1.2.0 on, plain update refuses this case before it fetches, with
`release_slot_worker`, and names the host. It refuses with
`release_slot_unknown` when it cannot read a host's source link: the host gave
no SSH answer, or the Python that cluster.toml names failed there. Nothing was
fetched; fix that host, then rerun the update.

A verified update refuses with `target_config_refused` when the new release does
not accept your cluster.toml, or when its start would refuse the file before the
first host, for example because `cluster.transport_security` is not set. The lines
above the refusal give the reason: correct the file, then rerun the update.
`target_config_unread` means that this check did not run to its end, so the file
was not judged. `worker_address_taken` means that another account runs a Worker
loop on a host's address: the line above names the host and the process. Stop
that loop under its own account, or give that host's Worker another address, then
rerun the update. `worker_address_unread` means that a host could not say which
Worker loops run there. All four come while the update stages the new release. The
two about the address can also come after the question to go on, right before the
first stop, and two more come only there. `worker_start_refused` means that a
Worker unit is masked, is read from another file or has a drop-in: the line above
names it. `worker_start_unread` means that a host or its systemd user manager gave
no answer, or that another Worker command held the host for 30 s. At each of the
six no Worker was stopped and the driver's checkout did not move: clear the cause,
then rerun the update.

When cluster.toml is saved after the hosts were switched and before the new Workers
start, the update ends with `start_failed` and prints for each host
`the new release's Worker was not started, because cluster.toml changed while the update ran`.
A save after that ends it with the code of the next check: `doctor_failed`,
`cluster_smoke_failed`, `readback_mismatch` or `driver_commit_failed`. Either way the
update puts the old release back and starts its Workers with the settings from before
the update; the line that says so starts with
`cluster.toml changed, or could not be read, while the update ran`. A save once the
update has begun to change the driver itself does not end it: the new Workers run with
the settings from before the update, and the same line says so. To take the new
file, finish or stop every other render on these Workers, then run `dgxm restart`,
which names another command where the change needs one.

The updater of 1.4.0 has no such check. By itself it refuses only one ssh name or one
fabric IP in two entries, and another account as the `ssh_user` of the machine it
runs on: while it prepares, with nothing changed. It prints `verified update could not
prove a supported Worker installation` and no code (`release_layout_unsupported`).
With any other refused value the new release refuses when its
Workers are to start, starts none, and records on every host that none of them runs;
the update then ends with `start_failed`, puts the old release back and starts its
Workers. That updater does not print the reason; the check in
[Upgrading from 1.4.0](INSTALL.md#upgrading-from-140), item 1, names the entry. When
a host does not answer for that record, or when the refused value is itself a
host's `name`, `address` or `ssh_user`, the `ssh_key` or the `python`, the update
ends with `start_unknown` and the Workers stay stopped: see that code below. A
loopback address does not count here. Another
account's Worker loop on a host's address also ends that update with
`start_failed`, but 1.4.0 is not put back, because its stop counts the loops of
every account: the hosts are on the new release with their Workers stopped. End
that loop first: finish or stop every render on it, then run
`systemctl --user disable --now dgxm-worker.service` as its account. Then use the
forward repair below.

**Cause:** guided setup puts each remote Worker in a release slot, and a
verified update puts every Worker in one: the host's
`~/.local/share/dgx-monarch/src` is then a link into
`~/.local/share/dgx-monarch/releases/`. Plain update pulls the driver's
checkout, installs the new torchmonarch pin, and restarts the Workers, but it
never changes a release slot, so those Workers keep the earlier package. A
slot that a verified update wrote also carries its own torchmonarch, which
the env row then reports as skew. A slot that guided setup wrote holds only
the package, so its Worker runs the earlier package on the new torchmonarch
and only the release version row and the Gate name it. The verified update
then refuses, because it accepts only Workers that match the driver exactly.
A guided-setup install that ever ran plain update has been in this state
since that update.

Check each host first. A link into `releases/` means a slot; `u-` slots come
from a verified update and `s-` slots from guided setup:

```bash
readlink -f ~/.local/share/dgx-monarch/src
```

Both routes below use `REPO_DIR` and `COMFY_PYTHON`, the paths from
[INSTALL.md](INSTALL.md#install-the-node-pack). To see which release the
driver runs:

```bash
"$COMFY_PYTHON" -c 'import dgx_monarch; print(dgx_monarch.__version__)'
```

**Repair forward** (works for every slot): move the Workers onto plain source
directories at the driver's version, then return them to release slots. It
works with a driver on this release or on an older one; steps 5 and 6 say where
they differ.

1. Stop ComfyUI. Finish or stop every other render on these Workers: step 2
   stops every Worker service, and step 5 starts new ones.
2. Remove the Worker units and keep the config. Answer `N` when uninstall asks
   whether to remove the config file:

   ```bash
   dgxm uninstall
   ```

   Ignore its closing hint to remove the `custom_nodes/dgx-monarch` checkout;
   the next steps run from it.
3. On every configured host, the driver's own host included, remove the source
   link. Uninstall leaves it in place, and both installers refuse a link
   without its unit. The test leaves a plain directory alone:

   ```bash
   if [ -L ~/.local/share/dgx-monarch/src ]; then rm ~/.local/share/dgx-monarch/src; fi
   ```

4. Run `git -C "$REPO_DIR" status` and undo or move what it shows: this step and
   the next one take the driver's checkout as it is. Then install the driver's
   torchmonarch pin on every configured host. A plain
   Worker reads torchmonarch from the interpreter that cluster.toml names, and
   a plain update that stopped early, as on "unsupported key(s): monarch",
   never moved it. Read the pin from the driver's checkout:

   ```bash
   PIN=$(grep -o 'torchmonarch==[0-9A-Za-z.+-]*' "$REPO_DIR/pyproject.toml")
   echo "$PIN"
   ```

   Then on each host install that pin, with the version `echo` printed after
   `torchmonarch==` and the `python` path from cluster.toml's `[cluster]`
   table. Where the pin is already installed, pip changes nothing:

   ```bash
   <python from cluster.toml> -m pip install --no-deps torchmonarch==<version>
   ```

5. Install plain Worker units. This syncs the driver's package to each remote
   host and starts the services (the
   [Worker services](INSTALL.md#worker-services) section covers lingering and
   the alternative of rerunning guided setup):

   ```bash
   dgxm install-service
   dgxm doctor
   ```

   Every `worker release version` row should now read "plain source directory".
   A 1.1.0 doctor prints neither that row nor a `worker policy` row; check
   instead that no host's `env` row ends in `version skew vs driver pin`.
6. Put the Workers back in release slots. From now on, update this install
   only with `dgxm update --verify`. On a driver that runs this release, verify
   the commit it runs:

   ```bash
   dgxm update --verify --target HEAD
   ```

   On a driver still on an older release, the Workers now match it, so skip
   `--target HEAD`: read the section of INSTALL that upgrades from it, such as
   [Upgrading from 1.4.0](INSTALL.md#upgrading-from-140) or
   [Upgrading from 1.1.0](INSTALL.md#upgrading-from-110), and clear what stopped
   the earlier update. Then run `dgxm update --verify` to update to the new
   release in one step.

   On a driver still on 1.4.0 or older, with a Worker home below a symlink
   such as a linked `/home`, neither command can confirm the release it
   starts, and every Worker ends stopped again. Run
   [the recovery procedure in #110](#recover-an-installation-with-an-older-verifier)
   in its place. [Upgrading from 1.4.0](INSTALL.md#upgrading-from-140),
   item 1, says how to tell.

   The usual [verified-update conditions](INSTALL.md#updating) apply: a clean
   checkout, a reachable `origin`, and no ComfyUI, Render session or actor
   running. Where protected process environments are unreadable, start the
   [read-only process inspectors](INSTALL.md#protected-process-inspection) and
   add `--privileged-process-inspection`. The 1.1.0 updater has no such flag;
   where it refuses with `activity_unknown`, run the update with
   [the recovery procedure in #110](#recover-an-installation-with-an-older-verifier)
   and that flag, as step 5 of the rollback below says. If it refuses because
   a candidate dependency such as `xxhash` is missing, install it as INSTALL
   describes, then rerun it.

**Roll back** (for `u-` slots, or an `s-` slot whose commit you know): return
the driver to the commit its Workers run, then make the verified update from
there.

1. Stop ComfyUI. Keep a copy of cluster.toml, then take out of it what the
   loader of the Workers' release refuses, and nothing else:

   - every release before 1.5.0: `int8_gemm`, `fp8_matrix_mult` and
     `worker_vae_decode` in `[worker_args]`;
   - 1.2.0 and older: the `[studio]` table as well;
   - 1.1.0 and older: the `[monarch]` table as well.

   Leave `[monarch]` in for 1.2.0 to 1.4.0. They work out each Worker's command
   from it, so without its settings step 4 can stop with `POLICY_STALE`
   ([#113](#113-lifecycle-commands-refuse-with-policy_stale-after-a-policy-edit)).
   After step 5 put the lines back from the copy,
   while no render runs. If they hold `[monarch]` settings, then run
   `dgxm update --verify --target HEAD`: the 1.1.0 updater wrote the new Worker
   units without them, and until then `dgxm up` and `dgxm restart` refuse with
   `POLICY_STALE`.
2. Find the Workers' commit. A `u-` slot name carries its first 12 hex digits
   (`u-<commit>-<random>`); an `s-` slot carries none, so use the commit guided
   setup ran at. Reset the checkout's branch to it, which refuses rather than
   drop local changes:

   ```bash
   git -C "$REPO_DIR" reset --keep <commit>
   ```

3. Reinstall that commit's torchmonarch pin on the driver, without
   dependencies:

   ```bash
   PIN=$(grep -o 'torchmonarch==[0-9A-Za-z.+-]*' "$REPO_DIR/pyproject.toml")
   echo "$PIN"
   "$COMFY_PYTHON" -m pip install --no-deps "$PIN"
   ```

   Run the same install on each Worker host too, with the value `echo`
   printed and the `python` path from cluster.toml's `[cluster]` table in
   place of `COMFY_PYTHON`. The plain update moved that interpreter's
   torchmonarch as well: an `s-` slot runs on it, and the earlier release's
   Doctor reads it even for a `u-` slot, which carries its own copy.
4. Reinstall the package from the reset checkout. Finish or stop every other
   render on these Workers, then restart them and check them:

   ```bash
   "$COMFY_PYTHON" -m pip install -e "$REPO_DIR" --no-deps
   dgxm restart
   dgxm doctor
   ```

5. Update with the verified path only, after reading
   [Upgrading from 1.1.0](INSTALL.md#upgrading-from-110) when the Workers run
   that release:

   ```bash
   dgxm update --verify
   ```

   The earlier release's updater runs this step. If it refuses with
   `activity_unknown` because protected process environments are unreadable,
   that updater has no `--privileged-process-inspection`; run the same update
   from a checkout of the target release with
   [the recovery procedure in #110](#recover-an-installation-with-an-older-verifier),
   adding that flag to `tools/update_from_checkout.py`, with the inspectors
   running.

If that update still refuses with `prior_worker_drift`, the Workers run a
different commit from the one you reset to, as after a guided setup followed
by plain updates. Use the forward repair instead.

**After a verified update that ended `partial`:** the receipt's status is
`partial`, and its code says where the update stopped. The updater of 1.5.0 and
later prints the code in front of its message, as in `start_unknown: ...`, and
keeps it as the first of the receipt's `notes`.
The updater of 1.4.0, which runs the first update to 1.5.0, shows no code: find it
from the receipt's `steps`, as the last case below does. Keep ComfyUI stopped,
keep the receipt, the retained controller and the installation journals, and
before you change anything read each host's link (`readlink -f
~/.local/share/dgx-monarch/src`), the driver's commit (`git -C "$REPO_DIR"
rev-parse HEAD`) and the driver's torchmonarch (`"$COMFY_PYTHON" -m pip show
torchmonarch`) beside the pin of that commit (`git -C "$REPO_DIR" show
HEAD:pyproject.toml`). Where the
link reading prints a path that still ends in `dgx-monarch/src`, that host has a
plain source directory: count it as a link that names the old release. A rerun of
the same update refuses with `prior_worker_drift` while the Workers do not
match the driver. From 1.5.0 on the update itself says at its end which release
each host is on, whether its Worker runs, and the repair, and the lines above
name the hosts; the cases below give the detail.

- No receipt and no such sentence: the driver's machine restarted or lost power
  during the update, or its controller was killed. The Workers can be stopped or
  running, and a machine that restarted has started its own Worker again, from the
  release its link names. Take the three readings above.
  - Every link names the old release, and the driver has the old commit and its pin:
    nothing is left to repair. Finish or stop every other render on these Workers,
    run `dgxm up`, which starts the stopped ones, then rerun the update.
  - Every link names the new release, and the driver has the new commit and its pin:
    the update was through. Finish or stop every other render on these Workers, run
    `dgxm up`, then `dgxm doctor`.
  - Anything else: first run `git -C "$REPO_DIR" status` and undo or move what it
    shows, as under `driver_commit_unknown` below, because an update cut off in its
    merge leaves files of both releases there.
    If the driver's torchmonarch is not the pin of the commit it is
    at, install that pin as step 4 of the forward repair reads it (`"$COMFY_PYTHON"
    -m pip install --no-deps "$PIN"`), then use the forward repair.
- Any code whose receipt lists neither a `worker_stop` nor a
  `pre_stop_recheck` step: the update stopped before any live change, while
  staging, at the confirmation or at the recheck before the stop, and only
  the removal of its staging area (the `stage_cleanup` step) was not
  confirmed. The driver and the Workers are as they were; clear the cause
  the code names and rerun.
- An `activation_failed`, `start_failed`, `doctor_failed`, `doctor_killed`,
  `doctor_timed_out`, `cluster_smoke_failed`,
  `cluster_smoke_cleanup_unconfirmed`, `cluster_smoke_killed`,
  `cluster_smoke_timed_out`, `readback_mismatch` or `driver_commit_failed`
  whose `prior_release_start` step succeeded: the old release was restored
  and its Workers run again, and only the `stage_cleanup` step was not
  confirmed. The driver's commit and torchmonarch and the Workers match on the
  old release. If the message names files in the driver's checkout, `git status`
  there shows them, and the driver runs them until you undo or move them. Clear
  the cause and rerun.
- `stop_unknown`: nothing was activated. Every link names the old release, some
  Workers may be stopped, and the driver is unchanged. Finish or stop every
  other render on these Workers, then run `dgxm up`, which starts them again;
  then rerun the update.
- `activation_not_sent`: the Workers are stopped and no host was sent an
  activation, so every host keeps the old release and the driver is unchanged.
  The message and the receipt name the cause: `config_changed` (the cluster
  config file changed or could not be read), `release_changed` (a Worker's
  release changed after staging, or could not be read back), `checkout_unread`
  or `checkout_changed` (the driver's checkout), or `release_unrecorded` (the
  old release was not recorded on every host). The receipt's `activation` step
  is `failed`, with `hosts_switched` 0 and every host in `hosts_not_reached`.
  Clear the cause, finish or stop every other render on these Workers, then run
  `dgxm up`, which starts them again; then rerun the update.
- `activation_unknown`, and an `activation_failed`, `start_failed`,
  `doctor_failed`, `doctor_killed`, `doctor_timed_out`,
  `cluster_smoke_failed`, `cluster_smoke_cleanup_unconfirmed`,
  `cluster_smoke_killed`, `cluster_smoke_timed_out`, `readback_mismatch` or
  `driver_commit_failed` whose `prior_release_start` step is missing or did
  not succeed, so the restore of the old release was not confirmed: each
  host's link and unit can name either release, Workers of either
  release may be running or stopped, and the driver is on the old release
  (a driver commit reports `failed` only when the driver was never changed or was put
  back).
  When the updater of 1.4.0 ends so with `doctor_failed` or a `cluster_smoke`
  code, the likely cause is a new Worker that restarted by itself during the
  check: its restart removes the record that the updater's stop asks for, so that
  stop refuses, 1.4.0 is not put back, and the new Worker can go on running.
  Hosts whose link names the old release match the driver. When every link
  names the old release, first run `git -C "$REPO_DIR" status` and undo or move what
  it shows, also where the message names no file: the driver runs such files, and on
  a plain source directory `dgxm up` copies them to the remote Workers. Then finish
  or stop every other render on these Workers and
  run `dgxm up`, which starts the stopped ones; if cluster.toml changed
  while the update ran, check the saved file first. If any link names the
  new one, use the forward repair above. From 1.5.0 on, after
  `activation_unknown`, the
  update printed each host's state, and the receipt's `activation` step
  counts them (`hosts_switched`, `hosts_unknown`, `hosts_not_reached`):
  activation switches one host at a time,
  so only the host it could not read back can name either release; the
  hosts before it name the new release, and the hosts after it were never
  sent an activation and name the old one. The 1.4.0 updater sends the
  activation to every host before it looks at a result, and prints and counts
  nothing, so any host can name the new release: only the links tell.
- `start_unknown`: every link and unit names the new release, and the new
  Workers may be running, because the update stopped nothing after it. The
  driver's checkout and torchmonarch are unchanged. Use the forward repair.
- `doctor_unknown`, `cluster_smoke_unknown` and `readback_unknown`: every link
  names the new release, the update tried once to stop the new Workers (a
  `fail_closed_stop` step that succeeded confirms it; with none, or another
  status, it is unconfirmed), and the
  driver is unchanged. The next `dgxm up`, `dgxm restart` or reboot starts the
  new Workers under the old driver: from 1.5.0 its attach refuses when their
  torchmonarch versions differ ([#8](#8-version-skew-between-hosts)); an
  earlier driver times out instead. Use the forward repair.
- `driver_commit_unknown`: the links name the new release and the update
  tried once to stop the new Workers. First of all, whatever the message says, run
  `git -C "$REPO_DIR" status`. A merge that stopped half way leaves files of the
  new release under the old commit, `pyproject.toml` with the new pin among them;
  the driver runs them, and the forward repair would copy them to every remote
  host. Copy a file that you changed yourself to another place; the rest is git's.
  Then `git -C "$REPO_DIR" restore --staged --worktree .` puts back every file of the
  old commit and removes those that git had staged beside them; move the untracked
  ones out of the checkout. If git names an `index.lock` and no git runs in that
  checkout any more, remove that file first. From 1.5.0 on, where git's merge did not
  end well, a line on the
  terminal says whether the checkout was moved, as far as the update could tell, and
  gives git's own reason after `git said:`. The driver commit installs the target's
  torchmonarch into the driver's Python before it moves the checkout, so that
  Python can hold the target pin under the old checkout. If the checkout is
  at the target and the driver's torchmonarch is its pin, the driver is on
  the new release: finish or stop every other render on these Workers, then
  run `dgxm up`, then `dgxm doctor`. If the checkout is
  still on the old commit, install that commit's pin into the driver's
  Python as step 4 of the forward repair reads it (`"$COMFY_PYTHON" -m pip
  install --no-deps "$PIN"`), then use the forward repair.
- `finalize_unknown`, `finalize_failed` and `stage_cleanup_unconfirmed`: the
  driver and every Worker run the new release, and only the cleanup of the
  previous release or of the staging area was not confirmed, so renders
  attach. The previous release's slot can stay on disk. If the message names
  files in the driver's checkout, undo or move them: the driver runs them beside
  the new Workers.
- `operation_exception` and `operation_interrupted` with a `pre_stop_recheck`
  step, and every end of the 1.4.0 updater with one (without one, the update
  stopped before any live change, as above): set aside the
  `fail_closed_stop`, `stage_cleanup` and `stage_retention` steps the update
  adds as it settles, and read the steps before them.
  - If one of them failed or is unknown, use the case for the code of the
    first such step: its name with `_failed` or `_unknown`, where
    `worker_start` reads `start_`, `worker_stop` reads `stop_`, and
    `exact_readback` reads `readback_` (a failed one is `readback_mismatch`).
    A failed step with no `prior_release_start` step
    that succeeded is the case of a restore that was not confirmed, whatever
    restore steps follow it.
  - If every one succeeded, use the case for the step that comes after the
    last of them. After `pre_stop_recheck` that is the Worker stop itself,
    cut short: nothing was activated, some Workers may be stopped, and the
    driver is unchanged, so finish or stop every other render on these
    Workers, then run `dgxm up`, then rerun the update, as for
    `stop_unknown`. After
    `worker_stop` it is the activation (`activation_unknown`); after
    `activation`, the Worker start (`start_unknown`); after `worker_start`,
    `doctor` or `cluster_smoke`, the next check (`doctor_unknown`,
    `cluster_smoke_unknown` or `readback_unknown`); after `exact_readback`,
    the driver commit (`driver_commit_unknown`); after `driver_commit`, the
    finalize (`finalize_unknown`); after `finalize`, the cleanup
    (`stage_cleanup_unconfirmed`).

## 119. A mesh build or Worker start refuses on an ambient environment variable

**Symptom:** a render's mesh build, or a Worker service start, refuses with
one of these messages, each ending in a pointer to this entry:

- "ambient OTLP endpoint conflicts with disabled diagnostic export";
- "[monarch.diagnostics] otlp_endpoint was removed, but Monarch loaded with it
  in this process";
- "metrics or OTLP export cannot start on the driver
  (ambient_otlp_signal_endpoint)", for an `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`,
  `..._METRICS_ENDPOINT` or `..._TRACES_ENDPOINT` in the ComfyUI environment;
- "Monarch's get_proc_state_max_idle (...) and proc_stop_max_idle (...) add
  up to ... s", or "Monarch's get_proc_state_max_idle reads ..." or
  "Monarch's proc_stop_max_idle reads ...", where a value Monarch does not
  report reads "nothing", on the driver;
- "unmanaged MONARCH_RDMA_ environment setting", followed by the names it
  found;
- "`NAME` conflicts with the validated Monarch policy", for example
  `DGXM_RDMA_QP_SPLIT` or `HYPERACTOR_CHANNEL_RECONNECT_TIMEOUT`.

A Worker that refuses exits at start, and its systemd unit keeps restarting
it; on that host, `journalctl --user -u dgxm-worker.service` shows the
message.

**Cause:** dgx-monarch sets Monarch's transport and diagnostic settings from
cluster.toml's `[monarch]` table before Monarch loads, in the driver, each
Worker and each actor. A variable already set in the environment would
override those settings without any record, so the process refuses it
instead. The driver checks on every mesh build, in local mode too; with no
cluster.toml the default policy applies, so a single box with no cluster
config can see this. The Worker loop drops
every variable outside a short allowlist before it checks, so of these only
`DGXM_RDMA_QP_SPLIT` can stop a Worker start; the others come from the
environment that starts ComfyUI.

**Remedy**, per variable:

- `OTEL_EXPORTER_OTLP_ENDPOINT` with export off: unset it in the environment
  that starts ComfyUI (the shell, its profile, or the launcher), then restart
  ComfyUI. Setting `[monarch.diagnostics] otlp_endpoint` to the same URL with
  `otlp_logs = true` also clears it, but that turns on export of Monarch's
  upstream logs and spans as well as metrics; choose it only on purpose
  ([CLUSTER.md](CLUSTER.md#monarchdiagnostics)).
- `otlp_endpoint` removed from cluster.toml while ComfyUI runs: restart ComfyUI.
  dgx-monarch set `OTEL_EXPORTER_OTLP_ENDPOINT` itself when the first mesh was
  built, so there is nothing to unset, and Monarch exports to that endpoint until
  the process ends. To render before the restart, put the endpoint back.
- `OTEL_EXPORTER_OTLP_LOGS_ENDPOINT`, `OTEL_EXPORTER_OTLP_METRICS_ENDPOINT` or
  `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`, whatever the policy says: unset it
  where ComfyUI starts, then restart ComfyUI. Monarch starts that signal's
  export from the variable alone, so no policy setting clears it;
  `otlp_endpoint` is the only destination dgx-monarch admits.
- `HYPERACTOR_MESH_GET_PROC_STATE_MAX_IDLE` or
  `HYPERACTOR_MESH_PROC_STOP_MAX_IDLE`: unset whichever the message names
  where ComfyUI starts, or lower them so the two add up to 90 s or less, then
  restart ComfyUI. The stop after a lost Worker host waits for these two
  limits plus 10 s, and the teardown budgets around it hold at most 90 s of
  limits; Monarch's defaults, 1 minute and 30 s, fit. Since 1.5.0 the driver
  sets the first to 15 s itself ([#4](#4-supervisionerror--process-exited-with-non-zero-code)),
  and the variable raises it up to that 1 minute. A lower setting is
  accepted and shortens that wait. When the message says neither variable is
  set, no setting can fix it: reinstall the pinned torchmonarch.
- A `MONARCH_RDMA_*` name the policy does not set: unset it. `[monarch.rdma]`
  sets every RDMA option this release supports
  ([CLUSTER.md](CLUSTER.md#monarchrdma)). A managed `MONARCH_RDMA_*` name set
  to the policy's own value is accepted; any other value refuses with the
  conflict message below.
- `DGXM_RDMA_QP_SPLIT`, or another variable named in the conflict message:
  unset it where the process starts. The policy sets each of them;
  `DGXM_RDMA_QP_SPLIT` follows `[monarch.rdma] application_chunks`. For a
  Worker, look in the systemd user manager's environment
  (`systemctl --user show-environment`), in any hand edit to its unit, and in
  the shell environment `dgxm up` starts a `nohup` Worker from.
- `HYPERACTOR_CHANNEL_RECONNECT_TIMEOUT`: unset it where ComfyUI starts. The
  policy sets it to one day in every process, so a Worker that was down for a
  reboot can be reached again
  ([#2](#2-every-attach-times-out-after-one-failed-attach)); the Worker loop
  drops it from its own environment.

## 120. A render refuses because ComfyUI would drop the checkpoint's weight scales

**Symptom:** a render stops before any load with a class P refusal saying the
checkpoint stores quantized layers whose weight scale ComfyUI does not read.
The message gives the number of such layers and the first one. It names no
guard and offers no card and no waiver. The driver log carries one INFO line
per file, opening `upstream gate:`, that names up to four of the layers.
Stock ComfyUI loads an fp8 or int8 file of this kind and logs a
`unet unexpected:` warning that lists the dropped `weight_scale` or
`scale_weight` keys.

**Cause:** ComfyUI learns how a layer is quantized from a
`<layer>.comfy_quant` record. The record is a tensor in the file, an entry in
the `layers` table of the header's `_quantization_metadata`, or one that
ComfyUI's legacy conversion writes: in a file with a `scaled_fp8` tensor and
no `_quantization_metadata`, it renames each `<layer>.scale_weight` to
`weight_scale` and records that layer, and no other. ComfyUI's
diffusion-model load also strips one key prefix, such as
`model.diffusion_model.`, and drops every key outside it. So a `comfy_quant`
tensor must sit under the same prefix as its weight, and a
`_quantization_metadata` entry must name the layer with no prefix or with
exactly that one. A layer that stores an fp8, fp4, int8 or packed 4-bit
(`U8`) weight beside a scale with no record loads into a plain Linear, and
ComfyUI drops the scale as an unexpected key. That includes a `weight_scale`
in a `scaled_fp8` file, and a `scale_weight` in a file that has
`_quantization_metadata`. An fp8 or int8 file then loads without an error and
computes with its scales ignored, so the image is wrong. A packed 4-bit file
fails at load or at the first step. The gate refuses an fp4 layer by the same
header rule. The known cases are in Black Forest Labs' FLUX.3 Image Klein
diffusers repositories: `variants/fp8r/model.safetensors` stores per-row fp32
scales and names its format only in header fields ComfyUI does not read, and
`variants/nvfp4/model.safetensors` stores 198 packed 4-bit layers with scales
and no record, so stock ComfyUI fails at the first step.
The gate reads the header alone, on the driver before capacity or mesh work
and again at every Worker's load entry point, and replays ComfyUI's load
steps on the key names. A header its strict reader refuses is read again as
ComfyUI's own reader reads it, so a damaged header gets this refusal too
([#152](#152-a-render-refuses-because-the-header-gate-could-not-read-the-checkpoints-header)).

**Fix:** use an export of the same model in ComfyUI's quantized layout, whose
quantized layers carry `comfy_quant` keys or a `_quantization_metadata` table,
or the model's bf16 file. For FLUX.3 Image Klein, use the files in the
vendor's ComfyUI-layout repository,
`black-forest-labs/flux-3-image-klein-comfy`, which the artifact manifest pins
([MODELS](MODELS.md#model-flux-3-klein)). The vendor has renamed the files
there since that pin: a name with `-base-` is the base model, and the plain
name, `flux3-image-klein-bf16.safetensors`, is the step-distilled one ([both
names of every file](MODELS.md#flux3-image-klein-vendor-files)).
There is no waiver and no env var: no setting can make ComfyUI read these
scales.

## 121. A FLUX.3 checkpoint fails to load on ComfyUI older than 0.41.0

This entry also covers the opposite case, a ComfyUI newer than this release
supports, which refuses a sharded FLUX.3 render at load; the last paragraph
says what to do.

**Symptom:** a FLUX.3 Image Klein template is refused before it runs:
ComfyUI's prompt check reports `Value not in list` for the CLIPLoader type
`flux3`. A graph that loads a `flux3_image_klein_*` file another way stops at
the model load, where ComfyUI's loader raises `Could not detect model type`,
while dgx-monarch's own header read still names the family `flux3`. A ComfyUI
that loads the file as some other model class leaves the render refused with
`has no dgx-monarch adapter`.

**Cause:** ComfyUI added the FLUX.3 model, its detection, the `flux3` text
encoder type and the LoRA key map in one change, first released in
ComfyUI 0.41.0. dgx-monarch reads the family from the checkpoint header
without asking ComfyUI, so it names `flux3` on any ComfyUI, but only a
ComfyUI that defines `comfy.model_base.Flux3` can build the model, and the
adapter binds that exact class. The driver needs it for the `flux3`
CLIPLoader type too.

**Fix:** update ComfyUI to 0.45.0 or newer, which this release needs for every
family, on the driver and on every Worker, through the procedure you use for
ComfyUI, then restart ComfyUI: its next load or render starts new Workers.
`dgxm update` moves dgx-monarch and torchmonarch only, never ComfyUI.
Every Gate PASS goes stale with the ComfyUI change, so each combination runs
its first-use Gate again
([#114](#114-every-combination-runs-its-first-use-gate-again-after-an-update)).

A ComfyUI newer than this release supports can refuse a sharded FLUX.3 render
at load, class P, saying a block's forward no longer reads its
`modulated_norm` global: render with a topology without sequence parallelism,
such as `single` (mode=local, gpus_per_host=1), until a dgx-monarch release
supports that ComfyUI.

## 122. Studio refuses a stale review or cannot display a complete library catalog

**Symptom:** Studio reports `schema_changed`, `operation_consumed`, or an
oversized library catalog. A cancelled request may remain unresolved after a
connection loss.

**Cause:** generation previews bind the installed driver schema. A management
review authorizes one execution. Cancellation records one durable intent per
job before contacting the driver. Catalog selectors also refuse to load more
than 8 MiB of saved records rather than silently select from an incomplete list.

**Fix:** after `schema_changed`, inspect and review the draft again. For
`operation_consumed`, open the existing operation receipt; obtain a fresh review
only when another execution is intended. Reconnect to reconcile uncertain jobs
or cancellations without changing their request keys. The companion never
repeats a cancellation simply because its acknowledgement was lost. Open the
Project library to browse records in bounded windows when a selector exceeds
its catalog budget. Full job provenance and operation receipts load when opened
or exported; compact list rows do not mean those records were deleted.

If startup ends with `This state directory belongs to a different driver
origin.`, use the original driver for that
state directory, or choose a separate `--state-dir` for the new driver
([#123](#123-studio-refuses-to-start-or-refuses-the-browsers-host-origin-or-token)). Existing
unbound draft databases bind on their first upgraded start; select the original
origin then. If a preview reports a 4 MiB expansion limit, reduce the template or
workflow payload. Grid expansion also has a combined 32 MiB budget. A rejected
expansion does not partially save its cell previews.

An unreadable saved request blocks its operation, grid or library import
controls. Inspect the durable records and actual outcome before using the
explicit clear action; removing an uncertain identity can otherwise permit a
duplicate request. A recent-history warning does not mean the driver queue is
offline: Studio continues displaying observed queue state and resolving known
prompt identities while reducing oversized history windows.

## 123. Studio refuses to start, or refuses the browser's host, origin or token

**Symptom:** `dgxm studio` or `dgxm-studio` exits at startup, or the page or
an API call returns one of these refusals:

- `Unrecognized companion host.` (HTTP 403, code `host`). Opening
  `http://localhost:8220` shows only this JSON error.
- `Cross-origin access is forbidden.` (HTTP 403, code `origin`)
- `Enter this companion's owner token.` (HTTP 401, code `authentication`)
- `A companion already owns this state directory.`
- `State directories cannot be symlinks.`
- `State directory must belong to this user with mode 0700.`
- `State database must be an owner-private regular file.`
- `Unsupported storage schema; export with the matching companion.`
- `This state directory belongs to a different driver origin. Use its original driver, or pass --state-dir with a separate directory.`
- `XDG_STATE_HOME must be an absolute path; unset it or pass --state-dir with an absolute path.`
- `The owner token file must be in an existing directory.`
- `The owner token file directory must belong to this user with mode 0700 and must not be a symlink.`
- `The owner token file cannot replace a companion state file.`
- `The owner token file path holds another file; choose a new path.`
- `Studio reads cluster.toml only when it is a regular file you own that no other account can write; fix its owner, or run chmod 600 on it.`
  The file's path comes first. `dgxm-studio --config` prints it since 1.5.0.
- `Another process already listens on the companion port; stop it, or choose another port: [studio] port in cluster.toml, or --port for dgxm-studio.`
- `The sign-in page in the state directory holds another file; remove it, then start the companion again.`
- `Cursor must be below 2^63.` (HTTP 400, code `cursor`)
- `The companion could not complete this request; its log records the cause.`
  (HTTP 500, code `internal`)

**Cause:** the companion checks every request, and its state directory at
startup, before it does anything else
([STUDIO.md](STUDIO.md#install-and-start),
[threat model](THREAT_MODEL.md#browser-to-studio-companion)).

- Host: the request's `Host` header must be exactly the address and port the
  companion bound and printed: `127.0.0.1:8220` by default, or `[::1]:8220`
  for an IPv6 bind. `localhost:8220` reaches the same socket but is refused,
  and so is a tunnel or proxy that rewrites `Host` or listens on a different
  port. `--host` itself takes only a loopback IP literal, never a name.
- Origin: a request that carries an `Origin` header must name the same
  scheme, host and port as the request itself. A page from any other origin,
  the ComfyUI driver's page included, is refused.
- Token: every `/api/` request needs `Authorization: Bearer <owner token>`.
  The companion makes a new token at every launch, so a token from an earlier
  launch, or from another companion, no longer works.
- Lock: one companion holds an exclusive lock on `companion.lock` in its
  state directory for as long as it runs. A second companion on the same
  directory exits.
- Directory: no part of the state directory path may be a symbolic link, and
  the directory must belong to the user running the companion and grant no
  group or other access (mode `0700`). Its database, `studio.sqlite3`, must be
  a regular file with the same owner and no group or other access.
- Schema: the database records its storage schema. A companion that reads a
  schema other than its own refuses to start rather than change the records.
- Config: `dgxm-studio --config` takes only a regular file you own that no
  other account can write, as `dgxm studio` does. A missing file, or one that
  is not valid TOML, does not stop the start, but the operations that need the
  file fail. A review refused with `operation_plan` and an operation's receipt
  name the cause; `dgxm --config FILE doctor` in a terminal names it too.
- State root: an empty `XDG_STATE_HOME` counts as unset. A relative
  `XDG_STATE_HOME` is refused, and so is a relative `--state-dir` or
  `--token-file` (`--state-dir must be an absolute path`), because a relative
  root would open a second database from another launch directory.
- Token file: when standard output is not a terminal, the companion writes
  the token to `owner-token` in its state directory. `--token-file` names
  another file. Its directory must exist, belong to the user and grant no
  group or other access. The companion replaces a file at that path only when
  its state directory's `token-file.json` records that it wrote that file
  there, by path and content; a file of a token's shape that it did not write
  is refused and kept. It writes a new file with an exclusive create, and it
  moves an earlier file aside and checks it before the new one takes the
  path, so a file another program puts at the path during the write is
  kept and the start is refused; when that file could not go back, the
  refusal names where it is. The record keeps up to four earlier paths
  whose files killed starts left, so each stays replaceable. In the state
  directory itself `--token-file` can name only `owner-token`.
- Port: the companion binds its port before it prints anything, so no token
  exists yet when another process holds the port, and it writes no token file
  or sign-in page and binds a fresh state directory to no driver origin.
- Sign-in page: the companion writes `sign-in.html` (mode `0600`) in its state
  directory when the token goes to a file or when it sends the page to a
  browser, and replaces only a page it wrote earlier. Any other file, a
  symbolic link or a file with group or other access under that name refuses.
- Driver origin: each state directory is bound to the first driver origin it
  served. A launch that asks for another origin exits with `This state directory
  belongs to a different driver origin.` and two more lines: the origin the directory is
  bound to and the one this launch asked for, then an `mv` command that moves
  the directory aside under a name that does not exist yet.
- Cursor and errors: an event cursor must be below 2^63, and every other
  failure returns the JSON error envelope with code `internal`; the companion
  log records its cause.

**Fix:**

- Open the exact sign-in link the companion printed, or run
  `dgxm studio open`, and do not swap `127.0.0.1` for `localhost`. Through an
  SSH tunnel, forward the same port on both ends
  (`ssh -L 127.0.0.1:<port>:127.0.0.1:<port>`) and browse `http://127.0.0.1:<port>`;
  `dgxm studio tunnel <host>` prints the SSH line and the address to browse.
- After a token refusal, enter the token this launch made: the one it printed,
  or the contents of the token file it named, or open its sign-in link.
  A restart makes a new token, so reconnect every open tab after one;
  `dgxm studio open` prints the current link.
- For a port refusal, stop the other process, set `[studio] port` in
  cluster.toml, or pass `--port` to `dgxm-studio`;
  `ss -ltnp 'sport = :8220'` names the program that holds it.
- For a sign-in page refusal, look at the file named `sign-in.html` in the
  state directory, remove it if it is not yours to keep, and start the
  companion again.
- For a driver origin refusal, start Studio with the origin the directory is
  bound to, or run the printed `mv` command so the next start makes a fresh
  state directory for the new driver. To bring the old records along, export
  the library from the old directory and import it into the new one.
- For the lock refusal, stop the other companion, or give this one its own
  `--state-dir`. Do not delete `companion.lock`; the running companion still
  owns the directory, and a second one would share its records.
- For a symlink refusal, pass the real directory path with `--state-dir`. For
  a mode refusal, check the owner and run `chmod 700` on the directory, or
  `chmod 600` on its database; never loosen either.
- For a schema refusal, start the companion that wrote the directory, export
  the library, then import the export with the new companion into a fresh
  `--state-dir`.
- For the cluster.toml line, check what the file says, own it, and remove
  other accounts' write access (`chmod 600`). For a symbolic link, pass the
  path of the file itself.
- For a state root refusal, unset `XDG_STATE_HOME` or give it an absolute
  path, and pass absolute `--state-dir` and `--token-file` paths.
- For a token file refusal, choose a new path in a directory you own with
  `chmod 700`; never point `--token-file` at another file you keep.
- For an `internal` refusal, read the companion's log; the response holds no
  exception text.

## 124. Studio refuses a submission, retry, upload, cancellation, operation or update

**Symptom:** a Studio review, submission, retry, upload, cancellation,
management review or update returns one of these codes, or a job settles with
one of these reasons:

- Submission and retry: `choice_unavailable` (HTTP 409, "`<node>.<input>`: the
  driver no longer offers the selected option; review a fresh preview."),
  `schema_changed` (409), `preview_expired` (409, "Preview expired; review a
  fresh submission."), `grid_preview` (409), `lora_binding` (400, "LoRA slot
  `<n>` (`<node>.<input>`): `<reason>`") and `workflow` (400, for example "`<input>`
  uses COMFY_DYNAMICSLOT_V3, which needs an explicit adapter").
- Job outcomes: an error `prompt_rejected` ("Driver refused the prompt before
  queueing it (HTTP `<status>`)."), with the failing nodes; an error
  `driver_not_running` ("The driver was not running, so this prompt was never
  sent. Start the driver, then retry."); a settlement reason
  `absent_from_driver` ("The driver no longer holds this prompt in its queue or
  history."); or a `node_errors` warning under `driver_warnings`, on a job that
  ComfyUI queued without one of its outputs. That warning stays while the job is
  queued, while it runs and after it has ended. A job row lists the first 8
  refused inputs of a warning or of a `prompt_rejected` error and counts the rest
  as `node_errors_omitted`; the job's own record holds the first 64 and counts the
  rest in the same way.
- Uploads and media: `image_limit` (413, "Use a PNG, JPEG or WebP image." or
  "Downscale the image to at most 16 megapixels (4096 x 4096 pixels) and try
  again."), `asset_limit` (413, "Input images must be at most 2 MiB." or "The
  normalized image exceeds the 65 MiB backstop. ..."), `thumbnail_limit` (413,
  "Source exceeds the 65 MiB
  thumbnail backstop.") and `media_busy` (503, "Studio is already reading `<n>`
  media files from the driver. Close a playing video or wait for one to finish,
  then try again.") for a file, thumbnail or Send to edit copy past the cap of
  eight media reads at once.
- Limits: `request_limit` (413, "Request body exceeds the 4 MiB companion
  limit."), `driver_response_limit` (502, "Driver response from `<endpoint>`
  exceeds its 4 MiB budget.", or 16 MiB for `/object_info`),
  `record_limit` (409, "The library holds 2000 `<kind>` records, the most it
  keeps. ..." or "Importing this library would take the `<kind>` records past the
  2000 Studio keeps, so no records were imported. ..."), `record_window_limit`
  (413, "Saving this record would take the `<kind>` catalog past the 8 MiB
  browser window. ..." or "Importing this library would take the `<kind>`
  catalog past the 8 MiB browser window, so no records were imported. ...") and
  `library_limit` (413, for an export past 4 MiB or 2,000 rows of one
  collection, or "This library brings `<n>` references that need repair, past the
  2000 or 16 MiB Studio keeps, ..."; 409, when Studio holds as many library
  reviews or import receipts as it can).
- Saved records: `project_in_use` (409, "This project is still in use (saved
  records: `<n>`, outputs: `<n>`). ...") for Remove on a project,
  `revision_conflict` (409) for a record that changed or was removed since the
  page read it, or a library that changed after its review, and `not_found`
  (404, "Project `<id>` is not in this library. Choose a listed project, or
  none.") for a draft, a record or an output that names a project Studio does
  not have. A grid review shows that sentence on each cell.
- A request with no answer: "The companion did not answer within 20 seconds. It
  may still finish this request."
- Cancellation: `cancellation_scope` (409, "This driver has no
  prompt-specific cancellation route; only queued graph tasks can be
  cancelled.").
- Operations: `operation_unavailable` (409, "Restart the companion with
  --allow-management to write a diagnostics file.", or "Studio is stopping or
  restarting for dgxm studio up, down or token --rotate, so it accepted
  nothing; try again once Studio answers."), `operation_fields` (400,
  "Enter both the pending consent key and id, or leave both empty to list
  pending requests."), `operation_path` (400, "Management paths must be
  absolute."), `consent_state` (502), `operation_plan` (409, "The backend could
  not prepare a safe management plan: `<cause>`"), `gate_sampler` and `gate_history` (409),
  and `driver_service_identity` (409, "The selected driver service serves
  `<scheme>` on `<addresses>` port `<port>`, not the --driver origin; select the
  unit that runs that driver.", "systemd shows the driver unit `<unit>` as failed.
  ..." or "The driver unit `<unit>` is `<state>` (`<substate>`) with main process
  `<pid>`, so Studio cannot take it as running or stopped. ..."). An operation
  that ended as failed can hold one of these under `refusal` in its receipt:
  `operation_unavailable`, `operation_changed` (also "The check just before the
  action failed: `<cause>`", when a file it reads is gone or cannot be used),
  `operation_path` ("Launcher files must be bounded regular files."),
  `config_changed`, `config_locked`, `uninstall_ownership`, `gate_changed`,
  `gate_schema`, `recording` ("Recording is not a bounded owner-private regular
  file."), `recording_changed` or `sol_plan`; for a driver start, stop or
  restart `driver_service_identity`; for an update that code or one of the
  update codes below; and for a gate run whose driver did not give its node
  definitions `driver_not_running`, `driver_unknown`, `driver_rejected` or
  `driver_response_limit`.
- Update: `update_fields` (400), and all 409: `update_config`,
  `update_driver`, `update_driver_service`, `update_repository`,
  `update_target`, `update_checkout`, `update_plan_cleanup`,
  `update_interpreter`, `update_controller`, `update_controller_source`,
  `update_release_slot`,
  `update_release_slot_unknown`, `update_changed`, `update_receipt` ("The
  receipt path cannot take a new receipt (`<reason>`), so nothing changed;
  review the update again with a new path or none."), `update_lock` ("Another
  dgxm update holds this checkout's update lock, or the lock could not be
  taken safely, so nothing changed; review the update again once that update
  ends.") and `update_driver_busy` ("ComfyUI has `<n>` running and `<n>` queued
  prompts, so Studio did not stop it and nothing changed; review the update
  again once its queue is empty." or "Studio could not read ComfyUI's queue,
  so it did not stop the driver and nothing changed; review the update again
  once ComfyUI answers, or stop the driver service yourself first.").
- Driver state: `driver.code` reads `studio_storage`, `driver_data`,
  `studio_internal` or `observer_failed`, or the queue reads `over_budget`.

**Cause:** a review binds to the node definitions its prompt uses, and
submission and retry check each selected file or option against the live
driver again. A 4xx from POST `/prompt` is a definite refusal, so the job fails
with the driver's node, class, input and type for each error. A connection that
nothing accepted proves that the prompt was never sent, so that job fails too. A
5xx answer, a lost answer or one Studio cannot read proves neither, so the job
stays unknown until the driver's queue or history shows it. A job is absent
when a successful queue snapshot lacks it and its own history lookup returns no
entry, which follows a driver restart or a history clear. An image you choose
in the browser may be a file of at most 2 MiB, and any image may hold at most
16 megapixels once decoded; Send to edit copies an output on the driver, so the
2 MiB do not apply to it. Studio update binds the driver's
interpreter and checkout through its systemd user unit, and legacy update
refuses Workers that run from release slots. A driver service must serve the
`--driver` origin ([STUDIO.md](STUDIO.md#install-and-start)).

**Fix:**

- After `choice_unavailable` or `schema_changed`, inspect the draft and press
  Generate again; adding a model, LoRA or input file alone never voids a
  review. After `preview_expired` or `grid_preview`, press Generate or review
  the grid again; expired previews are deleted, and a submit of one is refused
  rather than left uncertain.
- For `prompt_rejected`, fix the inputs the job lists, then retry or review
  again. For a job that failed with `driver_not_running`, start ComfyUI, then
  press Retry as new job; a grid cell can be retried too. An `absent_from_driver` job may or may not have run; check the
  driver's output folder before you resubmit.
- For upload refusals, downscale the image to 16 megapixels or less, and save
  it as PNG, JPEG or WebP in a file of at most 2 MiB: a JPEG or WebP copy is
  usually far smaller than a PNG. For an output of a Studio job, use Send to
  edit instead of saving and choosing it.
- For `media_busy`, close a tab or a player that holds a video open, or wait
  for one to finish, then open the file again. Studio's own reads of the driver
  are not affected: media runs on a connection pool of its own.
- For `record_limit` and `record_window_limit`, press Remove in Library on
  records of that kind you no longer need; Export keeps a copy. A shorter
  record also helps against the window. Changing only the name of a preset,
  session or workflow does not, because its saved content stays.
- For `library_limit`, export one project at a time, or move records or outputs
  into another project before the export. When Studio holds as many reviews as
  it can, wait ten minutes. Import receipts are never removed, so a state
  directory full of them takes no further import; saving records still works.
- For `project_in_use`, take the records out of the project with Edit in
  Library and the outputs with Output project membership in Gallery, then
  remove it.
- For a project that is not in this library, choose another Active project in
  the page header, or All projects for none, and press Generate or review the
  grid again. For a record or an output, clear the entry marked "not in
  catalog" in its project list, then save.
- When the companion did not answer within 20 seconds, look in Queue, Library
  or the receipts for the result before you press again.
- For `cancellation_scope`, wait for the running job to finish, or interrupt it
  from ComfyUI; Studio kept the cancellation intent and every key that joined
  it unspent.
- For `driver_service_identity`, pass the `--driver` origin the unit serves,
  or select the unit that runs that driver. A driver unit that another
  service couples to, that a socket, timer or path unit triggers, or that
  another unit's `OnFailure=` or `OnSuccess=` names refuses until that other
  unit no longer names it
  ([STUDIO.md](STUDIO.md#start-studio-with-the-driver)). A unit, source file
  or interpreter refused as not owner-controlled may be group-writable with a
  POSIX access list that lets another account write (`getfacl` shows it, on
  the file a link names): remove the list with `setfacl -b <path>` or the group
  write bit with `chmod g-w <path>`. For a unit systemd shows as failed, read
  `journalctl --user -u <unit> -n 50`, run `systemctl --user reset-failed
  <unit>`, then review the start again or run `systemctl --user start <unit>`.
  "The user service manager omitted required identity properties" for a ComfyUI
  unit of the documented form is a fault of releases 1.3.0 and 1.4.0, which
  refused every unit; update DGX Monarch, or use `systemctl --user` for the
  unit until then.
- When `dgxm studio up`, `down` or `token --rotate` is stopping or restarting
  Studio, nothing was accepted or changed; review the operation again once
  Studio answers.
- An operation whose receipt has a `refusal` changed nothing: read its message
  and review again. After `config_locked`, wait for the other `dgxm` command to
  end, or, where the message names a folder that cannot be used, clear the cause it
  gives, for example with its `chmod go-w` command. After `uninstall_ownership`, read the companion's own output
  (`journalctl --user -u dgxm-studio.service -n 50` for the service) for the
  cause on each host the message counts. After `recording`, the file must be a
  regular file of yours, of at most 4 MiB, that no other account can read: run
  `chmod 600` on it, or choose another. After a driver code, see that ComfyUI
  answers.
- For update refusals, start the companion with `--config` and
  `--driver-service`, select the checkout the driver's
  `custom_nodes/dgx-monarch` links to, and start Studio from that checkout.
  After `update_release_slot`, select verified mode. `dgxm update` on the
  command line has none of these Studio requirements. A review is applied
  once, so after each of the next three refusals review the update again.
  After `update_receipt`, choose a receipt path that does not exist yet in a
  folder you own. After `update_lock`, wait for the other update to end.
  After `update_repository` or `update_interpreter` on a checkout or
  interpreter you own, look for a POSIX access list on it (on the file a
  venv's `python` link names) and remove it, or the group write bit, as for
  the driver unit above.
  After `update_driver_busy`, wait for ComfyUI's queue to empty, or for a
  ComfyUI that does not answer, stop its service first. Each of these
  refusals leaves ComfyUI running.
- For a driver code, read the companion log. The observer and the event
  watcher retry on their own with a pause of up to 30 seconds; free disk space
  for `studio_storage`.

## 125. A MOSS-Image checkpoint fails to load on ComfyUI older than 0.42.0

**Symptom:** a MOSS-Image or Kromoss template is refused before it runs:
ComfyUI's prompt check reports `Value not in list` for the CLIPLoader type
`moss_image`. A graph that loads a `moss_image_*` or `kromoss_*` file another
way stops at the model load, where ComfyUI's loader raises
`Could not detect model type`, while dgx-monarch's own header read still names
the family `moss_image`. A ComfyUI that loads the file as some other model
class leaves the render refused with `has no dgx-monarch adapter`.

**Cause:** ComfyUI added the MOSS-Image model, its detection, the
`moss_image` text encoder type and the LoRA key map in one change, commit
e087d8f6c, first released in ComfyUI 0.42.0. ComfyUI 0.41.3 does not carry
it, although on 2026-10-20 ComfyUI's own MOSS-Image tutorial still named that
release. dgx-monarch reads the family from the checkpoint header without asking
ComfyUI, so it names `moss_image` on any ComfyUI, but only a ComfyUI that
defines `comfy.model_base.MOSSImage` can build the model, and the adapter
binds that exact class. The driver needs it for the `moss_image` CLIPLoader
type too.

**Fix:** update ComfyUI to 0.45.0 or newer, which this release needs for every
family, on the driver and on every Worker, through the procedure you use for
ComfyUI, then restart ComfyUI: its next load
or render starts new Workers. That ComfyUI also needs the comfy-kitchen version its requirements
name, which the INT8 ConvRot files need as well. `dgxm update` moves
dgx-monarch and torchmonarch only, never ComfyUI. Every Gate PASS goes stale
with the ComfyUI change, so each combination runs its first-use Gate again
([#114](#114-every-combination-runs-its-first-use-gate-again-after-an-update)).

## 126. Skip Layer Guidance (DGX Monarch) refuses on cfg2, on a sequence-parallel family that does not apply block replacement, or with a two-checkpoint guider

**Symptom:** a graph whose Skip Layer Guidance (DGX Monarch) node names a
layer in `double_layers` or `single_layers` stops with a class P refusal
before dispatch. The message ends "To keep this topology and guider instead,
clear both layer lists on the node; the render then runs without the skip.
See docs/TROUBLESHOOTING.md #126." and opens with one of three reasons:

* "Skip Layer Guidance (DGX Monarch) runs the conditional and unconditional
  passes as two separate model calls on every step in its window, and
  cfg-parallel can split only a call that carries both; set the Init topology
  to auto, uly2, ring2, dp2 or single to keep the skip (for a batch of one,
  single needs mode=local with gpus_per_host=1)." On a family other than
  MOSS-Image the last clause names only dp2 and single. When the driver cannot
  read the checkpoint's header it gives the first form, and a Worker on
  another family then refuses with the second reason below.
* "Skip Layer Guidance (DGX Monarch) reaches a sequence-parallel render only
  through the family's sharded forward, and dgx-monarch has shown that only
  for moss_image; `<family>`'s sharded forward could render without the skip
  and report nothing; set the Init topology to single or dp2, where ComfyUI's
  own forward runs, to keep the skip (for a batch of one, single needs
  mode=local with gpus_per_host=1)." Here `<family>` is the checkpoint's
  family.
* "Skip Layer Guidance (DGX Monarch) with a two-checkpoint guider is not
  carried to the Workers; use a single-model guider to keep the skip."

Each Worker raises the same refusal, with the same text, when a render
reaches it without the driver's check.

A graph that wires Model Sampling SD3 (DGX Monarch) after the skip node, with
a step window other than 0 to 1, stops at the shift node instead: "Model
Sampling SD3 (DGX Monarch) follows Skip Layer Guidance (DGX Monarch) in this
graph, and the skip's step window runs from `<start>` to `<end>`. Stock
ComfyUI turns that window into sigmas when the skip node runs, from the
sampling the model has at that point, while every Worker applies the shift
before the skip, so the skip would fall on other steps than stock's. Put the
shift node before the skip node instead; a window of 0 to 1 is not affected."

**Cause:** stock `SkipLayerGuidanceDiTSimple` cannot connect to a DGX Monarch
model, so the DGX Monarch node carries its four widgets on the model and each
Worker applies ComfyUI's own node to its render. Inside the node's step
window ComfyUI replaces the batched model call with two calls: the
conditional pass alone, then the unconditional pass alone with each listed
layer replaced by an identity. cfg-parallel splits a call that carries both
passes, one per rank. A call that carries one pass would be sliced instead,
which at latent batch 1 refuses with a reason that blames the prompt lengths
and at batch 2 or more computes what one GPU never does, so every cfg
topology, `+fsdp` included, refuses an active skip. Under sequence
parallelism each rank runs the family's sharded forward, which must apply
ComfyUI's block replacement as stock does. dgx-monarch shows that only for
MOSS-Image, with CPU tests that run ComfyUI's own node through the sharded
forward; the other families' sharded forwards never read the replacement and
would render without the skip and say nothing. A two-checkpoint guider sends
a second model that this release does not carry the skip on. dp2 and single
run ComfyUI's own forward and honor the skip on every family.

**Fix:** keep the skip on a topology the refusal names. On MOSS-Image auto
picks uly2. To keep cfg2, a sequence-parallel topology on another family, or a
two-checkpoint guider, clear both layer lists; the node then changes nothing
and the render runs without the skip. As in stock ComfyUI, a node with empty
lists keeps a skip an earlier node in the chain set, so clear or remove every
skip node on the chain. For the shift refusal, wire Model
Sampling SD3 (DGX Monarch) before the skip node, the order every Worker
applies them in. The refusal needs no Recycle: the driver raises it before
dispatch, and a Worker raises it on every rank alike before the first step, so
the next render runs on the same fleet, by design. On 2026-10-21 a hardware
test observed the driver's refusal on MOSS-Image, and the next render ran on
the same fleet with no Recycle; no hardware test has observed the Workers'
refusal yet. Fleet KSampler does not run the driver check; there the
Workers refuse instead.

## 127. A LoRA that changes a weight's shape refuses before any bake

**Symptom:** a render with a LoRA refuses class P while the model loads,
before any weight moves, with a message that opens "a LoRA patch replaces",
names the weight and its two shapes, and goes on "as a control adapter that
widens the model's input does (the MOSS-Image color and depth control LoRA
widens video_embedder from 128 to 384 input channels). dgx-monarch's bake,
un-bake, slab and FSDP paths keep the checkpoint's shapes, so this release
refuses it before any weight moves. Remove that LoRA from the DGX Monarch
LoRA loader, or run it in plain ComfyUI on one GPU instead. See
docs/TROUBLESHOOTING.md #127." On a sequence-parallel MOSS-Image render that
reaches the model with a wider latent by another path, the refusal instead
opens "moss_image: this render feeds the model", gives both channel counts,
and says "A color or depth control adapter concatenates them, and this
release has not validated control under sequence parallelism. Run this
workflow in plain ComfyUI on one GPU instead."

**Cause:** on ComfyUI master since e3bee7ffc, ComfyUI's model patcher can
replace a weight with a tensor of another shape, through a "set" patch or a
padded diff. ComfyUI 0.42.x counts no set patch in its shape rule, so there
the guard finds nothing to refuse and ComfyUI's own merge fails on such a
patch instead. The MOSS-Image color
and depth control (ComfyUI commit e3bee7ffc, the `MOSSImageControl` node, on
ComfyUI master only on 2026-10-20) loads a LoRA whose `video_embedder.weight`
takes 384 input channels where the checkpoint's takes 128, and feeds the
model the latent with the color and depth maps joined to it. dgx-monarch's
bake writes each patched weight into the checkpoint's own tensor, and its
un-bake, slab and FSDP paths keep the file's shapes, so before this check the
bake failed on such a key with an untyped error from
`comfy.utils.copy_to_param`. The check runs on every family and topology
right after the LoRA stack builds, with ComfyUI's own shape rule. Under
sequence parallelism the MOSS-Image forward also refuses a latent wider than
the checkpoint's, because the control channels would shard with the image
rows and no test has shown that exact.

**Fix:** remove the shape-changing LoRA from Load LoRA (DGX Monarch), or run
the control graph in plain ComfyUI on one GPU. An ordinary LoRA keeps every
shape and is not affected. Every rank refuses alike before any bake, so the
next render runs on the same fleet. On 2026-10-21 a hardware test loaded the
MOSS-Image color and depth control LoRA on uly2: both ranks refused class P
at load, and the next render ran on the same fleet with no Recycle.

## 128. Model Sampling SD3 (DGX Monarch) refuses on a family whose ComfyUI sampling multiplier is 1.0

**Symptom:** a graph with Model Sampling SD3 (DGX Monarch) stops before
dispatch with a class P refusal: "Model Sampling SD3 (DGX Monarch) applies
ComfyUI's ModelSamplingSD3 at multiplier 1000, and ComfyUI's `<config>`
config for `<checkpoint>` samples at multiplier 1.0, so this render would be
noise (ComfyUI issue 17119 reports it for MOSS-Image). Remove the node and
render with the checkpoint's own sampling instead; for MOSS-Image that
already applies the vendor's shift of 5. See docs/TROUBLESHOOTING.md #128."
Here `<config>` is ComfyUI's configuration class and `<checkpoint>` the file.

**Cause:** ComfyUI's ModelSamplingSD3 builds a flow sampling object at
multiplier 1000, the timestep scale that Wan and Kandinsky 5 use. A
checkpoint whose ComfyUI configuration samples at multiplier 1.0 then gets
timesteps a thousand times too large, and every step renders noise; stock
ComfyUI does the same with its own node. The driver reads the checkpoint's
ComfyUI configuration from its header, for the model and for the
unconditional model of a two-checkpoint guider, and refuses the node only
when that configuration says multiplier 1.0. Among dgx-monarch's families
that covers FLUX.1 Schnell checkpoints, Chroma and Radiance, Z-Image (latent
and DCT), OmniGen2, Boogu, Mage Flow, Qwen-Image, Qwen Image
2.1, Ideogram 4, Krea 2 and Kroma, MOSS-Image and Kromoss, and Anima. Such
graphs rendered noise before this check and now refuse before dispatch. The
shipped graphs wire the node only to Wan and Kandinsky 5, whose
configurations sample at multiplier 1000, so no shipped graph or sweep cell
changes outcome. A configuration with no multiplier, or a header the driver
cannot read, passes unchecked. Fleet KSampler runs the same check before
its first dispatch.

**Fix:** remove the node. MOSS-Image's own configuration already applies the
vendor's shift of 5, and the other families render with their own sampling.
For a different shift on those families, use Model Sampling AuraFlow (DGX
Monarch), which sets it at multiplier 1.0.

## 129. A MOSS-Image INT8, grouped INT8 or ConvRot W4A4 render with a LoRA refuses on every topology

**Symptom:** a render of a `moss_image` INT8 file (MOSS-Image SFT, Base or
Kromoss) with a LoRA in its stack refuses class P before dispatch, or on
every Worker while the model loads, with a message that opens "moss_image:
an INT8 file with a LoRA", names the LoRA, and goes on "rendered far from
stock ComfyUI on the cluster on 2026-10-21. dgx-monarch baked the LoRA into
the quantized weights as stock's classic loader does, and stock with
DynamicVRAM off rendered the Kromoss INT8 file with its DMD2 LoRA as far from
its own default. The Workers now bake stock's cast-time weight instead (#145),
which no hardware run has measured on this file yet, so this release still
refuses the pair on every topology before any bake, mode=local on one GPU
included. Render this graph in stock ComfyUI on one GPU instead, with its
default DynamicVRAM loader, or remove the LoRA; a BF16 file with a LoRA is
not refused. See docs/TROUBLESHOOTING.md #129."

**Cause:** on 2026-10-21 the Kromoss INT8 ConvRot file with the DMD2 LoRA at
strength 1.0, rendered on uly2 at 1024 square, read one-step NRMS 0.985
against stock ComfyUI's render of the same file and LoRA on one GPU, far past
the 0.10 floor, and a rerun was bit-identical. A probe found the fault
upstream, in stock ComfyUI's classic INT8 ConvRot bake. With its default
DynamicVRAM loader, stock applies a LoRA at cast time. With DynamicVRAM off
(`--disable-dynamic-vram`), stock ComfyUI alone on one GPU loads the INT8
file in full, bakes the LoRA into the INT8 weights, and renders the same
graph 0.998 NRMS from its own default at one step and 0.989 at 8 steps;
without the LoRA the two loaders agree exactly.
At the time dgx-monarch's store baked the LoRA the way that classic loader
does, and the cluster render sat with stock's classic render: both moved the
latent about 2.8 NRMS from the render without the LoRA, where every other
LoRA path moved it about 1.5. Every patched key bakes to within rounding of its exact sum, in
the store and in stock's own bake, so the mechanism inside the classic INT8
render is still open; the LoRA's delta is 13 to 29 times smaller than the
noise each INT8 requantization adds. dgx-monarch bakes a LoRA into an INT8
weight the same way on every topology, `mode=local` included, so the refusal
covers every topology. The driver reads each checkpoint header before
dispatch, for the model and for the unconditional model of a two-checkpoint
guider, and Fleet KSampler runs the same check before its first dispatch. The
model store refuses the same pair on every Worker before any LoRA build or
bake, which covers a header the driver cannot read. The model loader may have
loaded the file, without the LoRA, before the driver refuses (#160 says when).
On some topologies an older guard answers first with its own refusal: dp2 at
batch 1, cfg2 with the skip on (#126), and `uly2+fsdp` and `cfg2+fsdp`,
through the FSDP LoRA admission rule, refuse class P, and `ring2+fsdp` refuses
class K. The INT8
dispatch fix of the same release made INT8 uly2 without a LoRA bit-identical
to a one-GPU render of the pin-stripped copy and does not change the bake.
Other families' INT8 ConvRot files share the bake. On 2026-10-21, with
comfy-kitchen 0.2.39, none of them had a measured INT8 render with a LoRA, and
they are not refused. Since #145 every Worker bakes stock's cast-time weight,
which a probe found bit-identical to stock's own cast on H3's INT8 ConvRot
layers; MOSS-Image's INT8 files keep this refusal until a hardware run
measures a LoRA on them with the new bake.

A MOSS-Image file of the kinds `w4a8` (ComfyUI's grouped INT8 formats, 3 to 6
bit weights) or `w4a4` (ConvRot W4A4) with a LoRA refuses at the same sites,
class P, with a message of its own that opens "moss_image: no render has
measured a LoRA" and names the LoRA and the kind. Nothing was measured on
those kinds: no such MOSS-Image file is known here. They refuse because the
family's one measured quantized kind, INT8, rendered wrong with a LoRA and
nothing shows they do better, and the refusal stands until a render measures
the pair. A ConvRot W4A4 file's header reads `int8`, as an INT8 file's does,
so before dispatch the driver reads the file's own layer records, a few dozen
bytes a layer and no weight, to learn which it holds. An INT8 file gets the
message above, a ConvRot W4A4 file the one that names `W4A4`, and a file with
no readable layer record a third, which opens "moss_image: an INT8 or ConvRot
W4A4 file with a LoRA" and says the header reads int8 as both kinds do. The
Worker always names the kind it read off the loaded layers.

**Fix:** render the graph in stock ComfyUI on one GPU with its default
DynamicVRAM loader; with DynamicVRAM off, stock fails the same way. Or remove
the LoRA from the DGX Monarch LoRA loader, or use the BF16 file with the
LoRA, which is not refused. Every rank refuses alike before any bake, so the
next render runs on the same fleet, by design. On 2026-10-21 a hardware test
observed the driver's refusal before dispatch, and the next renders ran on
the same fleet with no Recycle. The Workers' own check in the model store
has not been observed on hardware yet: every shipped path runs the driver's
check first.

## 130. A MOSS-Image render with reference images refuses on every topology but one GPU

**Symptom:** a `moss_image` render (MOSS-Image SFT, Base or Kromoss) whose
conditioning comes from ComfyUI's Text Encode MOSS-Image Edit node refuses
class P before dispatch, or on every Worker before the first block, with a
message that opens "moss_image: this render carries reference images" and
names topology `single` with `mode=local` and `gpus_per_host=1`.

**Cause:** ComfyUI commit 60aade0bb of 2026-10-22 added edit LoRAs to
MOSS-Image. Its Text Encode MOSS-Image Edit node encodes the reference
images with the VAE and attaches them to the conditioning, and stock's
forward uses them in one of the layouts its `edit_format` widget picks:
either the reference rows join the joint stream at timestep 0 with their own
modulation, or each block's keys and values for them are computed once and
joined to that block's attention. Either way every image and text row
attends to rows that come from the references. The sharded forward cuts the
joint stream into one window per rank and has no rule for those rows, and no
hardware test has compared a uly2, ring2, cfg2, dp2 or FSDP edit with stock,
so this release refuses reference images on each of those topologies rather
than render them unmeasured. The driver reads the references from the
conditioning before dispatch and the family from the checkpoint header, so
the refusal costs no Worker call. If the driver cannot read the header,
every Worker refuses alike while ComfyUI builds the conditioning, before
stock runs a block over the references and before any exchange, on cfg2,
dp2 and FSDP as on the sharded topologies, so by design the next render
runs on the same fleet, which no hardware test has observed yet. Stock
computes the references' keys and values once per conditioning only in
inference mode, which a Worker's sampling thread is not in, so on 2026-10-22
a one-GPU edit recomputed them at every step and ran 1.46 times stock's time
a step, with stock's latent. Since then the adapter runs that step in
inference mode on every Worker, as stock does
([ADAPTERS](ADAPTERS.md#what-an-adapter-provides)), and on 2026-10-22 the
one-GPU edit was bit-identical to stock at 2.119 s a step against stock's
2.142 ([VALIDATION](VALIDATION.md#moss-image-on-comfyui-a071826fd)). The same
day the driver refused an edit graph on uly2 before dispatch, and the next
render ran on the same fleet with no Recycle.

**Fix:** run the edit on one GPU: set the Init node to `mode=local` with
`gpus_per_host=1` and topology `single`, which runs ComfyUI's own forward,
or render it in plain ComfyUI. Fleet KSampler runs each job on one GPU with
stock's forward, so it is not refused. A
text-to-image render without the edit node is not affected. The refusal
stays until a hardware test compares a sharded edit with stock; as of
2026-10-22 no cluster edit render has run on hardware.

## 131. Studio shows Driver not running

**Symptom:** the connected Studio page shows a **Driver not running** panel,
the footer reads "Driver not running", Generate and Review settings are
disabled, and the catalog or a workflow inspection answers:

- `No driver accepted a connection at the driver origin; start the driver.` (HTTP 503, code `driver_not_running`)

**Cause:** nothing accepts a connection at the driver origin Studio was started
with. Either the driver is stopped, or `[studio] driver` (or `--driver`) names
another address or port than ComfyUI's `--listen` and `--port`. Studio uses
this code only for a refused connection; a timeout, a reset, or a DNS or TLS
failure shows the driver as unavailable with `driver_unknown`.

**Fix:**

- Run the command the panel shows on the Studio host. The panel says where the
  command came from: `[studio] driver_service` or the `--driver-service`
  option, `[studio] driver_command` or the repository launcher
  ([STUDIO.md](STUDIO.md#when-the-driver-is-not-running)). Studio checks every
  few seconds and connects by itself when the driver answers, with no reload.
- Check what listens on the origin's port with `ss -ltn 'sport = :<port>'`.
- When ComfyUI runs at another address, make `[studio] driver` match it
  exactly and restart Studio (`dgxm studio up` for the service). The state
  directory is bound to the old origin, so that start refuses and prints an
  `mv` command that moves the old records aside; run it, and the next start
  makes a fresh state directory. Import a library export if the old records
  matter.
- To show your own start command in the panel, set `driver_command` in the
  `[studio]` table and restart Studio; Studio reads it when it starts. Edit
  cluster.toml when no render runs.
- A job dispatched while no driver listened fails with `driver_not_running`:
  the prompt was never sent. Once the driver answers, retry it as a new job.

## 132. dgxm studio up refuses, or the always-on Studio does not start

**Symptom:** `dgxm studio`, `dgxm studio up`, `down`, `open` or `token`, or
`dgxm uninstall`, prints one of these lines, or the service does not start:

- `Run dgxm studio up as the account that runs ComfyUI, not as root.`
- `No systemd user manager answers here; run dgxm studio in a terminal instead.`
- `Another file already uses the Studio unit name; dgxm studio up writes only a unit it wrote itself.`
- `The Studio unit path is a symbolic link; dgxm never writes through a link.`
- `A drop-in changes the Studio unit; remove it, then run dgxm studio up again.`
- `systemd loads the Studio unit from another file or with drop-ins; remove them, then run dgxm studio up again.`
- `systemd does not run dgxm-studio.service from the file dgxm wrote alone, so dgxm studio {command} changed nothing. Remove or unmask any other unit file and remove any drop-in that the properties below name, none of which dgxm wrote, run systemctl --user daemon-reload, then run it again:` with `down` or `token --rotate` for `{command}`, followed by the properties that differ
- `[studio] driver_service names a unit that the user manager does not know; install that unit first or remove the key.`
- `[studio] driver_service listens on another address or port than [studio] driver; make them match.`
- `Note: Studio cannot read the address from this driver unit's command; check that it serves [studio] driver. Studio's own driver controls and Studio update refuse such a unit.`
- `A companion already runs on this state directory; stop it before installing the always-on Studio.`
- `Studio did not start; its journal lines follow.`
- `Studio has not reported ready after 30 seconds; check it: systemctl --user status dgxm-studio.service`
- `The Studio unit is still loaded or active after removal; run systemctl --user status dgxm-studio.service to see why.`
- `Studio is still running or still enabled after systemctl --user disable --now, so dgxm studio down kept its unit file; stop it with systemctl --user stop dgxm-studio.service, then run dgxm studio down again.`
- `No always-on Studio to rotate; a Studio started with dgxm studio makes a new token each time it starts.`
- `Removed --allow-management from the service. Run dgxm studio up --allow-management to keep management.`
- `Linger is off for this user, so the service runs only while you are logged in: it starts at your first login and stops when your last session ends. To keep it running from boot, run: sudo loginctl enable-linger $USER`
- `Note: the installed service differs from what dgxm studio up would write now; run dgxm studio up from the environment and config you want it to use. Fields that differ:`
- `Note: the Studio code on disk changed after dgxm studio up started the service; run dgxm studio up to restart Studio on it.`
- `uninstall refused: dgxm-studio.service is still installed; run dgxm studio down first, then dgxm uninstall.`
- `Another dgxm studio up, down or token --rotate is running; wait for it.`
- `The Studio unit lock must be a regular file you own, in a folder you own that no other account can write, and flock must work there:` followed by the path and, when the system gave one, the cause
- `Studio is running a management operation; wait for it to finish, or stop the service yourself: systemctl --user stop dgxm-studio.service`
- `Cannot tell whether Studio is running a management operation; wait, or stop the service yourself: systemctl --user stop dgxm-studio.service`
- `PYTHONPATH is set in this shell, so the service would import whatever it names; unset it, then run dgxm studio up again.`
- `The service would run code from a path that another account can change; fix the owner or mode of:`
- `The folder of the systemd user units must be a directory you own that no other account can write:` followed by the path
- `The service cannot hold a path that contains '$', a newline, or a ':' inside a PYTHONPATH entry:`
- `The always-on Studio is running; its settings come from its unit. Run dgxm studio down to use these flags here, or change cluster.toml and run dgxm studio up.`
- `No driver origin is set. Add driver to the [studio] table of cluster.toml, for example driver = "http://127.0.0.1:8188", or pass --driver with the address. Studio keeps its records for the first driver address it uses.`
- `Studio reads cluster.toml only when it is a regular file you own that no other account can write; fix its owner, or run chmod 600 on it.`
- `Note: this cluster.toml has no [[hosts]], so cluster actions stay unavailable in Studio.`
- `dgxm studio up does not write a cluster.toml found in the working directory into a service; keep it at ~/.config/dgx-monarch/cluster.toml, or pass --config with its path.`

A broken `[studio]` table exits 2 with a line that starts with `error:` and the
file's path and names the key: a table that is not a table, an unsupported key, a
`studio.driver` that is not an `http` or `https` origin with only a host and
port, a listen address such as `0.0.0.0`, a host other than this computer, a
spelling other than the canonical one (the message names it), a `studio.port`
outside 1024 to 65535, a `studio.driver_service` that is not a user service or
names a Worker unit or `dgxm-studio.service`, and a `studio.driver_command`
that is not 1 to 512 printable ASCII characters. A typed `--driver` gets the
same words through a usage error. `up` also refuses, with the interpreter or
the two directories in the message, when the `studio` extra is not installed
for the interpreter `dgxm` runs, or when aiohttp and Pillow sit in different
site-packages directories, and it prints the last line of a failed preflight
run of the service command. When the user manager does not answer, or the
preflight takes more than 60 seconds, `up` exits 75 and installs nothing.

**Cause:** `up` checks everything before it writes anything, and `down`,
`open` and `token --rotate` check the unit before they touch it
([STUDIO.md](STUDIO.md#keep-studio-running)):

- Account and manager: `up` runs as the account that runs ComfyUI, never as
  root, and needs a systemd user manager, which containers and some WSL setups
  lack.
- Config: Studio reads cluster.toml only when it is a regular file you own
  that no other account can write, and `up` writes no file found in the
  working directory into a service. A file without `[[hosts]]` only prints a
  note. Releases before 1.3.0 refuse a cluster.toml that holds `[studio]`,
  so an older checkout that reads the same file (the driver, a Worker host or
  the TUI) fails until it runs 1.3.0 or newer.
- Driver origin: a fresh state directory needs `[studio] driver` or
  `--driver`. A state directory bound to another origin refuses with the
  store's message and two more lines, the second of which is the `mv`
  command that gives fresh records.
- Paths: the service imports the source and dependencies of the `dgxm` that
  ran `up`, so `up` refuses while `PYTHONPATH` is set, refuses a path another
  account can change, a `~/.config/systemd/user` that is not yours alone, and
  a path the unit cannot hold. Here, for the config, the unit file and the
  unit lock too, a group-writable file or folder that carries a POSIX access
  list counts as one another account can write, since the group bits show
  only the list's mask: remove the list with `setfacl -b <path>`, or the
  group write bit with `chmod g-w <path>`.
- Unit ownership: `up` and `down` touch only a unit dgxm wrote, never a
  symbolic link, and refuse while systemd loads the unit from another file.
  `up` also refuses while a drop-in sits in `dgxm-studio.service.d` or
  `dgxm-.service.d`, or while systemd loads the unit
  with a drop-in from a directory this account or the administrator writes;
  `down` removes the unit all the same and names the files left in those two.
  A vendor drop-in under `/usr/lib/systemd/user` only prints a note. Before
  they stop or restart anything, `down` and `token --rotate` ask systemd
  which file it runs the unit from: `down` refuses a unit loaded from another
  file than the one dgxm wrote, such as one in `~/.config/systemd/user.control`
  or a mask, and `--rotate` also refuses a drop-in of this account or a
  pending reload, as `up` does.
- Driver unit: `[studio] driver_service` must name a unit the user manager
  knows that serves `[studio] driver`. A unit whose command runs a wrapper
  script only prints the note above.
- Running companions: a Studio started in a terminal holds the state
  directory's lock, another `up`, `down` or `token --rotate` holds the unit
  lock, and a review or management operation the service accepted (an
  update, even before its controller starts, a management command or a status
  report) keeps the service from being stopped. A control group that cannot
  be read counts as busy.
- Stop: `down` keeps the unit file when `systemctl --user disable --now`
  fails or the service still runs afterwards, and prints the `ActiveState`
  it read and systemctl's last error line, so a later `down` still finds the
  unit.
- Start: a start that fails prints the service's journal lines. Common causes
  are a busy port, a Studio in a terminal holding the state lock, an
  interpreter that moved, and a state directory bound to another origin.
  Five failed starts within 60 seconds trip the start limit, and the unit
  stays installed and enabled.
- Notes: linger off stops the service at logout; the drift note names
  settings that differ from what `up` would write now, such as `interpreter`
  or `driver`; the stale-code note means `dgxm update` replaced the code the
  service imported. A companion crash during a Studio update ends the update
  controller with the unit; systemd restarts Studio three seconds later and
  `Wants=` starts the driver unit again, possibly on a checkout whose update was
  cut off. After `systemctl --user stop` Studio stays stopped.
- Uninstall: `dgxm uninstall` refuses while the unit is installed, because
  `dgxm studio down` would no longer exist after it.

**Fix:**

- Run `up` as the ComfyUI account. Without a user manager, run `dgxm studio`
  in a terminal.
- Fix the table as the message says. Own cluster.toml and remove other
  accounts' write access (`chmod 600`). For a file in the working directory,
  pass `--config /absolute/path/cluster.toml`, or keep it at
  `~/.config/dgx-monarch/cluster.toml`. Update every checkout that reads the
  file and restart the driver before you add `[studio]`.
- Add `driver` to the `[studio]` table. For a state directory bound to
  another origin, set `driver` to that origin, or run the printed `mv`
  command so the next start makes fresh records.
- Run `unset PYTHONPATH`, then `up` again. Fix the owner or mode of the named
  path, and of `~/.config/systemd/user` (`chmod 700`). Install the `studio`
  extra into the interpreter `dgxm` runs ([INSTALL](INSTALL.md)).
- Check what the foreign unit, symbolic link or drop-in is, then remove or
  move it yourself; dgxm never deletes it.
- Install the driver unit and run `systemctl --user daemon-reload`, or remove
  `driver_service`. Make the driver unit's `--listen` and `--port` match
  `[studio] driver`.
- Stop a Studio running in a terminal with Ctrl+C, then run `up`. Wait for
  another `up`, `down` or `--rotate` to end, and for a management operation to
  finish, or stop the service yourself with
  `systemctl --user stop dgxm-studio.service`.
- When `down` kept the unit file, read systemctl's line, run
  `systemctl --user status dgxm-studio.service`, stop the service with
  `systemctl --user stop dgxm-studio.service`, then run `down` again.
- After a failed start, read the journal lines `up` printed, or
  `journalctl --user -u dgxm-studio.service -n 20`, fix the cause and run
  `up` again; `up` resets the start limit. After a timeout, check
  `systemctl --user status dgxm-studio.service`.
- For a rotation without a service, restart the Studio in its terminal; each
  start makes a new token.
- Turn linger on to keep the service running from boot and after logout:
  `sudo loginctl enable-linger $USER`.
- After `dgxm update`, or when the drift note names fields you want, run
  `dgxm studio up` from the environment and with the config you want the
  service to use. Run `dgxm studio up --allow-management` to keep
  management.
- After a companion crash during a Studio update, Studio records the
  operation as unknown; check the checkout and the cluster before you render
  again.
- Run `dgxm studio down` before `dgxm uninstall`.

## 133. The sign-in link does not open Studio

**Symptom:** no browser opens, the link opens a page that asks for the token,
or a `dgxm studio` command prints one of these lines:

- `Studio is not running. Start it with dgxm studio, or keep it running with dgxm studio up.`
- `No sign-in page: a Studio started in a terminal printed its sign-in link or token there.`
- `No token file: a Studio started in a terminal printed its token there.`
- `Refusing to print the token to a pipe or file; run this in a terminal or read the token file.`
- `No browser opened: this desktop opens .html files with another program than your web browser. Open the sign-in link above.`
- `No browser opened: xdg-open is missing or failed. Open the sign-in link above.`
- `No browser opened: no display here, or a tmux or screen session. Open the sign-in link above in a browser on this computer, or run dgxm studio tunnel for another computer.`
- `This Studio runs with --allow-management, so it never signs in by link; paste the owner token into the page's form.`
- `Studio already runs in another terminal on this account and printed its sign-in link or token there. Stop it there with Ctrl+C, or use dgxm studio up for an always-on Studio.`
- `dgxm-studio.service runs but has not written its sign-in page or token file yet; see its journal: journalctl --user -u dgxm-studio.service -n 20`
- `tunnel takes an SSH host name, an IP address or user@host; it refuses spaces, shell characters, an IPv6 zone (%) and a leading '-'.`
- `Name the Studio host the way the browser computer reaches it, for example dgxm studio tunnel studio-host or dgxm studio tunnel user@studio-host.`
- `ssh was not found on PATH.`
- `Keep 127.0.0.1 and the same port on both ends; Studio refuses localhost and any other port.`
- `If ssh says "Address already in use" or "Could not request local forwarding", another program on that computer holds the port: close the session if it opened, free the port, and do not open the sign-in link until the tunnel works, because a page served on that port would read the token from the link.`

The page itself can say "This sign-in link was not accepted: it is from an
earlier start of Studio, or it was cut short when copied. Run dgxm studio open
on the Studio host for a new link."

**Cause:**

- Nothing runs, or nothing to read: `open`, `token` and `tunnel` read the files
  of the running Studio. One started in a terminal prints its token there and
  writes no token file. If a browser took its sign-in page, it keeps that page
  while it runs and prints no link. If it tried a browser and none opened, it keeps
  the page and prints the link too. If it tried none, it prints the link and writes
  no page. `open` and `token` never print a link or token to a pipe or a file.
- Starting: the service runs but has not written its sign-in page or token
  file within 30 seconds; the command exits 75.
- Management: a Studio with `--allow-management` never makes a sign-in link;
  its page signs in only through the form.
- Desktop handler: on GNOME, `xdg-open` opens a `file://` page with the
  program the desktop uses for `.html` files, which can be a chat client or an
  editor rather than the web browser. Studio then opens nothing and prints a
  line such as `.html opens with <entry>; the web browser is <entry>.`
  followed by the `xdg-mime default` command that fixes it.
- Confined browser: a snap or Flatpak browser may be unable to read
  `sign-in.html` under `~/.local/state`, and shows an error. Studio has
  already counted the page as sent, so it printed no link.
- SSH session, tmux or screen: nothing opens by design, because a browser
  started there could draw on the Studio host's own screen.
- Old or short link: a link from history after a restart, or a link cut short
  by a narrow terminal, holds a token the running companion does not accept.
  The page shows the sentence above and the token form; a good token stored
  in the tab is not replaced.
- Tunnel: the printed ssh line names `127.0.0.1` as the address the forward
  listens on and carries `-o ExitOnForwardFailure=yes`, so ssh prints
  `Address already in use` and `Could not request local forwarding` and exits
  when another program on the browser computer holds the port. An ssh command
  or app that forwards without that address listens on `::1` too, opens the
  session after the `Address already in use` line, and a page served on that
  port would read the token from the link. For a Studio that listens on
  `::1`, the ssh line, the browse line and the "Keep" line all name `[::1]`.
- `localhost` in the address bar, or a different local port, fails the Host
  check ([#123](#123-studio-refuses-to-start-or-refuses-the-browsers-host-origin-or-token)).

**Fix:**

- Start Studio with `dgxm studio`, or `dgxm studio up` for the service, then
  run `dgxm studio open`, which also works for a Studio in another terminal that
  sent its page to a browser. If that one printed a link, use the link, or stop it
  with Ctrl+C. Run `dgxm studio token --value` or
  `open` in a terminal, not through a pipe.
- For a service that is still starting, wait and run `open` again, or read
  `journalctl --user -u dgxm-studio.service -n 20`.
- For a management service, paste the owner token that
  `dgxm studio token --value` prints into the page's form.
- On a desktop that opens `.html` files elsewhere, click the printed link, or
  run the printed `xdg-mime default` command to make the web browser open
  `.html` files too. With a confined browser, run `dgxm studio --no-open` in a
  second terminal, which acts as `dgxm studio open` and prints the link, or
  open `http://127.0.0.1:<port>/` and paste the printed `Owner token:` into its
  form, or use a browser installed another way.
- In an SSH session, tmux or screen, click or paste the printed link. For a
  browser on another computer, run `dgxm studio tunnel <host>` and follow its
  lines ([STUDIO.md](STUDIO.md#reach-studio-from-another-computer)).
- For an old or cut link, run `dgxm studio open` on the Studio host for a new
  one, and copy it whole.
- After `Address already in use` or `Could not request local forwarding`, do
  not open the link. Close the session if it opened, free the port on the
  browser computer, and connect again.
- Give `tunnel` a host as a name, an SSH config alias, an IP address or
  `user@host`, and install `ssh` for `--run`. Keep `127.0.0.1` and the same
  port on both ends.

## 134. A Qwen Image 2.1 Ulysses render with the cache device auto refuses on ComfyUI 503d785f0 or later

**Symptom:** a `qwen_image21` render on a Ulysses topology, such as uly2,
whose Qwen Image 2.1 Cache (DGX Monarch) node sets the device to `auto`
refuses class P on every Worker before the first block, with a message that
opens "qwen_image21: the Qwen Image 2.1 cache device is 'auto'" and names
`gpu`, `cpu`, `off` and topology `single`. On ComfyUI a071826fd the same
graph does not refuse.

**Cause:** ComfyUI commit 503d785f0 of 2026-10-22 (Comfy-Aimdo 0.6.0 and
dynamic VRAM K/V caches) changed what `auto` does for Qwen Image 2.1 under
dynamic VRAM. Before it, `auto` put the prefix cache in spare VRAM or pinned
host memory through the model's `select_prefix_cache`. That is the cache the
sharded forward fills on every rank, and the ten-reference 25-step render
with `auto` matched native ComfyUI on hardware. From that commit, with a
dynamic patcher, the model base sizes a writable K/V cache for each
conditioning before sampling, admits it only when a free-memory or
pinned-memory check on that GPU passes, and hands it to the forward as
`prefix_cache`. When it admits none, stock recomputes the prefix at every
step and never calls `select_prefix_cache`. The sharded forward has no rule
for that cache, the admission check can differ from rank to rank, and no
hardware test has compared a sharded render with stock's new path. So this
release refuses `auto` there rather than render it unmeasured. The refusal
reads only facts every rank shares: the cache policy, the forward's
parameter list and the patcher class. Every rank therefore refuses alike
before any exchange, and by design the next render runs on the same fleet;
no hardware test has observed this refusal yet. The driver does not refuse
before dispatch, because it cannot see whether the Workers run dynamic VRAM.

`gpu`, `cpu` and `off` are not affected: stock still takes
`select_prefix_cache` for them, as the sharded forward does. With a static
patcher, when dynamic VRAM is off, `auto` takes it too and passes. On
ComfyUI before 503d785f0, a071826fd included, `auto` passes as before. On cfg2
and dp2 the adapter binds no forward, only the choice of the older cache, so
stock's forward runs on each GPU with the new cache when stock admits it. One
such render is on record: on 2026-12-27, on ComfyUI 0.50.0, BF16 at 4 steps
with the cache on `auto` read NRMS 0.0268 against one GPU without the cache
([VALIDATION](VALIDATION.md#evidence-qwen-image-2-1)). cfg2 with the cache was
not compared with one GPU with the cache. On cfg2 a prompt and a negative of
equal text rows share one call with one cache slot each, and each GPU takes the
slot of the conditioning it runs. Release 1.4.0 handed both slots to both GPUs,
and the render stopped at its first model call with "split_with_sizes expects
split_sizes to sum exactly to 1". With an NVFP4 file whose Linears have no
static input scale the two GPUs also agree before each call to read their
slots, to fill both or to go without the cache, because a fill runs each
block's activation exchange twice. The older cache, which ComfyUI places
through `select_prefix_cache` for the devices `cpu` and `gpu`, and for `auto`
while `comfy_managed` is off, has an agreement of its own on every topology
whose GPUs work on one image together, for every kind of file. On dp2 each GPU
renders its own images and chooses alone, except under `fsdp`, which shares
every call. Where only one Spark has room for the cache, GPUs that share one
call go without it together, and the render completes as on one GPU without
room.

**Fix:** set the cache node's device to `gpu` or `cpu`, which keep the cache
this release has measured, or to `off`. Or run on topology `single`: set the
Init node to `mode=local` with `gpus_per_host=1`, which binds no forward and
runs ComfyUI's own with the new cache. Fleet KSampler runs each job on one GPU
with stock's forward, so it is not refused. The refusal stays until a hardware
test compares a sharded `auto` render on such a ComfyUI with stock; as of
2026-10-22 none has run.

**A render stops with "ComfyUI's Qwen Image 2.1 prefix cache cannot find a
prompt again once it holds an earlier one":** the prompt or the negative is
scheduled over timestep ranges, and the cache is the older one: the device is
`gpu` or `cpu`, or `auto` while `comfy_managed` is off. ComfyUI's bookkeeping
of that cache fails at the step where the text changes or at the one after it,
on one GPU too, where it ends in torch's "Boolean value of Tensor with more
than one value is ambiguous" or a size mismatch. The GPUs that work on one
image together now stop at one step with the message above, class P, and the
next render runs on the same fleet. Before 1.5.0, on cfg2 with a prompt and a
negative of equal length only the GPU whose text had changed stopped, and the
other waited until the stall budget ended the render. On Ulysses that happened
only where one Spark alone had room for the cache. With room on both, and on
dp2, no GPU was left waiting, but the render ended in torch's error and the
fleet restarted. Under data parallelism the message carries no class, because
another GPU may still be sampling, and the fleet still restarts as after any
other error. Set the Qwen Image 2.1 Cache (DGX Monarch) node's device to `off`,
or use one prompt for the whole render. On cfg2, `auto` with `comfy_managed` on
uses the new cache, which takes a scheduled prompt. A render whose text changes
only at its last step can still complete. This was tested on the CPU with
ComfyUI 0.45.0, 0.49.1 and a recent master; no hardware test has run it.

**A render fails with "The sample finished, but its result was dropped":**
on ComfyUI after 0.47, stock's sampler loads a model state for one sampling
run (the writable cache above, when it admits one) and registers it with
`register_ephemeral_model`. After each sample the Worker calls stock's
`cleanup_ephemeral_models`, as ComfyUI's executor does when a node ends. Under
comfy-managed residency it first takes the executor's other steps too: it
closes the allocation graph, drops the prefetch queues, returns the cast
buffers and lets go of the pins. When that release fails, the render fails, as
the node fails in stock, and the error names the release's own error. The
Worker may still hold the state and the memory behind it. To clear it, finish
or stop every other render on these Workers, then run `dgxm restart`, which
ends every actor on every host, and queue the render again. A render that never
loads such a state, which is every render on ComfyUI 0.47 and earlier, can meet
this error only under comfy-managed residency.

## 135. A MOSS-Image edit with an image strength other than 1.0 refuses under sequence parallelism

**Symptom:** a `moss_image` render (MOSS-Image SFT, Base or Kromoss) on a
sequence-parallel topology, such as uly2 or ring2, whose conditioning comes
from ComfyUI's Text Encode MOSS-Image Edit node with `image_strength` other
than 1.0 refuses class P before dispatch, with a message that opens
"moss_image: this render carries an attention bias on its text tokens" and
names topology `single` with `mode=local` and `gpus_per_host=1`. If the
driver cannot read the checkpoint header, every Worker rank refuses alike with
that message before sampling, on uly2+cfg2 too.

**Cause:** ComfyUI commit 9fe7ef764 of 2026-10-23, released in v0.43.0,
added `image_strength` to the Text Encode MOSS-Image Edit node. When the
text encoder sees the images, as it does for the two ai-toolkit edit formats
and whenever the node has no VAE, a strength above 0 and other than 1.0
attaches a bias to the conditioning: the log of the strength on each image's
tokens in the prompt, and 0 on the other tokens. Stock's forward adds that
bias to every query's attention logits for those text keys, in the text
embedder and in every block. The sharded attention kernel cannot add a bias
to its logits, so a sharded render would drop it and render as if the
strength were 1.0; this release refuses it instead. With a VAE the edit also
carries reference images, which refuse first
([#130](#130-a-moss-image-render-with-reference-images-refuses-on-every-topology-but-one-gpu));
without one the bias comes alone. The driver reads the bias from both
prompts, and the family from the checkpoint header, before dispatch, so the
refusal costs no Worker call. Because it reads both prompts, it also refuses
a uly2+cfg2 render with a bias on one prompt alone. That prompt reaches one
cfg group only, which would refuse in its forward while the other group
waited at the cfg exchange. If the driver cannot read the header, the
Workers refuse instead. Each Worker rank reads both prompts of the whole
request after the load and before sampling, as the driver does, so every
rank refuses alike, uly2+cfg2 included, and by design the next render runs
on the same fleet. On
2026-10-27 a hardware run observed the driver refusal on uly2 and ring2,
and the next render on the same fleet matched stock with no Recycle; no
hardware test has reached the Workers' refusal
([VALIDATION](VALIDATION.md#moss-image-bias-on-comfyui-426f5eea)). The
Workers' scan of the whole request came later and has no hardware leg yet.
An all-zero bias adds nothing in stock, and the sharded forward runs without
it.
The node never attaches one, since the log of a strength above 0 and other
than 1.0 is never 0, so only CPU tests cover that path. On cfg2 and dp2 the
adapter binds no forward, so stock's applies the bias on each GPU. On
2026-10-27 renders with the bias on single and cfg2, and row 0 of a dp2
batch of two, were bit-identical to stock on one GPU at one step and over 50
steps. dgx-monarch 1.3.0 does not know the bias: on uly2 and ring2 it drops
the bias with no error and renders as if the strength were 1.0.

**Fix:** keep `image_strength` at 1.0, which attaches no bias, or run the
edit on one GPU: set the Init node to `mode=local` with `gpus_per_host=1`
and topology `single`, which runs ComfyUI's own forward, or render it in
plain ComfyUI. Fleet KSampler runs each job on one GPU with stock's forward,
so it is not refused. A text-to-image render without the edit node is not
affected. The refusal stays until the sharded kernel can apply the bias and
a hardware test compares such a render with stock.

## 136. A SCAIL or SCAIL-2 render refuses cfg2, and ring beyond world 2

**Symptom:** a `wan_scail` render (Wan SCAIL Preview or Wan SCAIL2) on
`cfg2`, or on any topology with a cfg degree above one such as uly2+cfg2,
refuses class P on the Worker before the model is mutated, with a message
that opens "wan_scail cfg-parallel renders differently from one GPU". A ring
topology at a sequence-parallel world above two, so ring3 at world 3, ring4, or
`auto`'s uly2+ring2 fold at world 4, refuses class P at injection with a message
that opens "wan_scail ring attention". Since 1.5.0 the driver refuses `auto`'s ring
layouts at once, at the sampler node before the first-use check, setup and
the load, with a message that opens "wan_scail: `auto` resolved" and names the
Ulysses preset that fills the world (`uly4` at four Sparks); a typed ring
preset still refuses at its eager load. uly2 and ring2 at world 2, and the Ulysses
preset at a larger world, are not refused. The sweep matrix labels the same
cells `refuse:P`, so a sweep expects the refusal.

**Cause:** on 2026-10-28 one-step probes of the SCAIL-2 fp8_scaled testing
graph on the pair read step-NRMS 0.116 on cfg2 against one GPU without a
LoRA, over the 0.10 floor, and 0.085 with the DPO LoRA, under the floor but
with a largest pixel difference of 255 in both. uly2 was byte-identical
with and without the LoRA; ring2 was byte-identical without it, and the ring2
cell with the LoRA carries no fidelity reading
([VALIDATION](VALIDATION.md#wan-scail2-degree-2-probe-2026-10-28)).
Splitting the conditional and unconditional passes across the ranks renders
SCAIL-2 differently from stock's batched call, over the floor without a LoRA.
Other cfg2 records differ from one GPU too: the equal-length pairs measured on
Chroma BF16, Kroma, FLUX.3 Klein Base and MOSS-Image SFT read under the floor,
and PixelDiT BF16 and Chroma NVFP4 read over it
([VALIDATION](VALIDATION.md#campaign-k-cfg2)). The cause is not isolated, so
the family refuses cfg-parallel the way PixelDiT does, through the adapter's
`cfg_parallel_supported`, on SCAIL Preview too, which shares the forward and
has no cfg2 record. A four-Spark owner reported on 2026-10-27 that SCAIL-2
renders on ring4, on uly2+cfg2 and on `auto`, which folded to uly2+ring2,
read above the 0.10 limit while uly4 passed
([community results](BENCHMARKS.md#community-four-node-results-2026-10-27)),
and on 2026-10-28 published the probe frames and per-frame NRMS in
[issue #100](https://github.com/Deen-Media/dgx-monarch/issues/100): uly4
bit-identical to one GPU, ring4 at 0.117, the fold at 0.153 and uly2+cfg2 at
0.116246, the world-2 cfg2 reading without a LoRA to six digits; the ring
difference images show a vertical seam, the cfg2 error spreads over the whole
frame. No record here covers ring beyond world 2, so it refuses until one
does.

**Fix:** use `uly2` or `ring2` at world 2, `uly4` at world 4 (reported
correct by that owner, not reproduced here), or `mode=local` with
`gpus_per_host=1` for one GPU. dgx-monarch 1.3.0 and earlier render these
layouts with no error.

## 137. An Ideogram4 render on a Ulysses degree that does not divide 18 heads refuses after the load and before any forward binds

**Symptom:** an `ideogram4` render on explicit `uly4`, or on any topology
whose Ulysses degree is not 2, 3, 6 or 9, refuses class P with a message that
opens "ideogram4: this checkpoint has 18 attention heads". The refusal comes
after each rank has loaded the model and before any forward binds, so it
costs the load but not a crash. `uly2`, `ring2`,
`cfg2` and, at world 4, `ring4` and `auto`'s uly2+ring2 fold are not refused.
The sweep matrix labels the same cells `refuse:P`.

**Cause:** comfy's Ideogram4 transformer has 18 attention heads, and Ulysses
hands each rank whole heads. On 1.3.0 the adapter checked nothing, so a
four-Spark owner's `uly4` render loaded both model slots on all four ranks
and crashed in yunchang's all-to-all with a shape error (18 heads do not
reshape to 4 by 4), 28 s after submit
([issue #101](https://github.com/Deen-Media/dgx-monarch/issues/101)). The
adapter now runs the head check FLUX.3 and MOSS-Image already run, at
injection and before any forward binds.

**Fix:** pick a Ulysses degree that divides 18, a ring topology, or
`mode=local` with `gpus_per_host=1` for one GPU. At world 4 that owner
measured `auto` (uly2+ring2) fastest for this family and ring4 next, both
within the one-step fidelity limit; neither is reproduced here.

## 138. The log shows an `INT8 GEMM:` WARNING and INT8 renders run stock CUTLASS

**Symptom:** the driver log or a Worker journal shows a line such as

```
[dgx-monarch <host>] WARNING INT8 GEMM: Python.h is missing for this interpreter (Triton builds its launcher against /usr/include/python3.12); stock CUTLASS for this process
```

and INT8 ConvRot renders take their CUTLASS time. Nothing refuses, and the
output does not change: the two kernels give identical results.

**Cause:** the Triton INT8 GEMM kernel ([MODELS.md](MODELS.md#int8-gemm-kernel))
is on by default and steps aside for comfy-kitchen's stock CUTLASS kernel, for
the whole process, when it cannot run. The WARNING names the reason, once per
process:

- `comfy-kitchen X is not in the validated set (0.2.40, 0.2.41, 0.2.44, 0.2.45)`: the
  installed comfy-kitchen is a release the kernel was not proven exact on.
- `Python.h is missing for this interpreter (...)`: Triton compiles a small C
  launcher against the headers of the Python that runs ComfyUI or the Worker.
- `Triton could not be loaded (...)`.
- `the Triton kernel failed to compile or run (...)`: the call that failed and
  every later one in that process ran on CUTLASS.
- `DGXM_INT8_GEMM is '...', which names neither "triton" nor "cutlass"`: a
  typo in the ComfyUI process's environment. A wrong `[worker_args] int8_gemm`
  never gets this far, because loading cluster.toml refuses it.

**Fix:** install the headers for the interpreter's version, for example
`sudo apt install python3.12-dev` on Ubuntu 24.04
([INSTALL](INSTALL.md#install-the-node-pack)), then restart ComfyUI. For
the Worker services, finish or stop every other render on these Workers, then
run `dgxm restart`. Pointing CPATH or C_INCLUDE_PATH at a
copy of the headers reaches only the ComfyUI process: no actor inherits either
variable, so the actors, local or on a Worker host, need the headers
installed, and `dgxm doctor` judges each process that way. Correct a mistyped
value.

For another comfy-kitchen release, install the one ComfyUI's requirements name,
or keep it: renders run on CUTLASS until a dgx-monarch release validates it.
ComfyUI 0.47 and 0.48 name 0.2.42 and 0.2.43, which are outside the set: update
ComfyUI, or keep CUTLASS.

To confirm which kernel runs, read the one INFO line each process writes. The
ComfyUI process writes it when it loads the node pack, and each actor writes
it into the Worker journal when its ComfyUI loads comfy-kitchen:

```bash
journalctl --user -u dgxm-worker.service | grep "INT8 GEMM:"
```

Worker services started with `dgxm up` log to
`~/.local/state/dgx-monarch/worker-loop.log` instead. `INT8 GEMM: Triton
kernel on for comfy-kitchen 0.2.40 INT8 linears (int8_gemm=triton, from the
default)` means the kernel is in place, unless a later `failed to compile or
run` WARNING from the same process says it stepped aside; `stock comfy-kitchen
0.2.40 CUTLASS kernel (int8_gemm=cutlass, ...)` means a setting turned it off.
An INFO line that starts `INT8 GEMM: weights that DGX Monarch keeps in its
shared memory block (slab_weights)` is no fault: a model held in the slab runs
comfy-kitchen's own kernel with the same picture, and other models in that
process keep the Triton kernel.
The `INT8 GEMM` rows of
`dgxm doctor` show the configured mode and, for each host, the Python headers,
Triton and the comfy-kitchen release; doctor attaches no mesh, so it cannot
see the kernel a running process uses.

To turn the kernel off, set `int8_gemm = "cutlass"` in `[worker_args]` for the
actors and start ComfyUI with `DGXM_INT8_GEMM=cutlass`.

## 139. A long render fails with `TimeoutError` when the sample deadline passes

**Symptom:** a long render, such as a long video clip on one Spark, samples
for an hour or more and then fails. The ComfyUI console shows
`!!! Exception during processing !!!` and a traceback that runs through
`collect_with_liveness` in `mesh_lease.py` and ends in a bare `TimeoutError`,
while the actors were still sampling and had memory to spare. The driver logs
the deadline it gives each render after that render's `render topology:` line:

```
[dgx-monarch <host>] INFO sample deadline: 12000 s (3:20:00) from 20 steps x 600.0 s; terms: floor 3600 s (default), 20 steps x 600.0 s = 12000 s for 109466 packed rows per rank (minimax_h3: 109466 rows over 1 rank(s); 600 s per step at 109466 rows per rank, at least 120 s), ceiling 21600 s
```

**Cause:** the driver waits a bounded time for the actors' sample call. When
the deadline passes it stops waiting, asks the actors to cancel and abandons
the result, and a later render heals the abandoned lease with new actors and
loads the model again
([#87](#87-a-log-line-says-the-abandoned-lease-wedge-healed-and-the-render-paid-a-respawn)).
The deadline used to be the larger of the floor and 120 s per
step, one hour for 20 steps whatever the clip. On 2026-10-30 a 15 second
MiniMax H3 clip (1344x768, 362 frames, 20 steps) on one Spark sampled for 80
minutes, so the driver gave up at the hour while the actor held 37 GiB with
79 GiB free. With `DGXM_SAMPLE_TIMEOUT=14400` the same render finished in
83:31, 79:33 of it sampling. The pair's 15 second render, 45 minutes of
sampling, also passed the hour once while the head's CPU was busy.

The deadline now grows with the work. The driver counts packed rows for MiniMax
H3 with `h3_rows`, and for Wan SCAIL, SCAIL-2 and Animate 2 with the token
counts their activation preflight prices
([#47](#47-wan-scailscail-2-render-refused-activation-footprint-preflight)).
The deadline counts the video rows of the whole batch, and the preflight those
of one data-parallel rank's share, so where such ranks split a batch the
deadline is only longer. For those families the deadline is the step count
times an allowance per step. The allowance is 600 s per step at 109,466 packed
rows per rank, the 15 second clip's rows on one Spark, and scales linearly with
rows per rank, but is never less than 120 s per step. That clip made one model
call a step (CFG 1, one prompt), so the allowance is one call's. A MiniMax H3
step makes one call for each positive conditioning entry, and one more for each
negative entry where the sampler runs the negative (CFG other than 1, or a
sampler that keeps it at 1), since H3 runs each as its own batch of one. A
two-checkpoint guider (Dual Model Guider (DGX Monarch) with its second model)
runs its negative on the second model, and that call counts too, one where no
negative is wired. The driver reads that count from the request and gives the
step one allowance per call. An entry that ComfyUI may skip at some steps or
call on part of the latent (a step window short of the whole schedule, an area)
is not counted. Wan SCAIL, SCAIL-2 and Animate 2 run the positive and the
negative as one batch and keep one allowance per step. Rows per rank are the
packed total divided by the sequence-parallel degree, ulysses times ring; cfg
and dp give each rank whole sequences. The product is capped at 21600 s (six
hours), so a hung actor that keeps reporting progress is still caught. Above
180 steps the cap binds before the step floor does, so such a render gets less
time than the old rule gave it. `DGXM_SAMPLE_TIMEOUT` sets the floor, 3600 s by
default, and the floor wins over the cap. Every other family, and any render
whose rows the driver cannot read, keeps the old rule, the larger of the floor
and 120 s per step, with no cap.

Fleet KSampler (DGX Monarch) gives each job the deadline a render on one GPU
gets and logs a `sample deadline:` line for each. The driver collects a wave as
one, so it waits for the longest deadline in the wave. Through 1.4.0 a Fleet
job had 900 s or 120 s per step, whichever was larger, and
`DGXM_SAMPLE_TIMEOUT` did not reach it. The stall guard does not watch Fleet
jobs: one that hangs holds the queue until this deadline or until you press
Cancel, which ends the wave within about 15 s.

Under MiniMax H3 Context Windows (DGX Monarch) each step runs every window,
and each window carries the text, keyframe and reference rows again, so the
driver counts the rows of all the windows. At the node's defaults the 15
second clip runs four windows of 37 of its 107 latents: 150,838 rows plus
four times the text rows per step, against 109,062 plus the text rows for
the whole clip ([#142](#142-a-render-with-minimax-h3-context-windows-dgx-monarch-refuses)).

Measured sampling against the deadline each render now gets (20 steps, CFG
1, exact attention, pruned INT8 ConvRot, the head capped at 2100 MHz):

| clip | layout | packed rows per rank | sampled | deadline |
|---|---|---|---|---|
| 5 s, 124 frames | pair, uly2 | 18,865 | 7:31 | 60 min |
| 10 s, 243 frames | pair, uly2 | 36,895 | 22:31 | 67 min |
| 15 s, 362 frames | pair, uly2 | 54,732 | 45:19 | 100 min |
| 10 s, 243 frames | one Spark | 73,790 | 38:34 | 135 min |
| 15 s, 362 frames | one Spark | 109,466 | 79:33 | 200 min |

Each deadline is at least twice the measured time, and the 5 second render
on the pair keeps the hour it had. The times come from the 2026-10-30 H3
suite ([BENCHMARKS](BENCHMARKS.md)).

**Fix:**

- Read the failed render's `sample deadline:` line against the time it ran.
  The line names the term that set the deadline: the floor, the steps or the
  ceiling. A MiniMax H3 step that makes more than one model call says how
  many, for example `and 2 model calls a step`.
- To give a render longer, start ComfyUI with a higher floor, in seconds,
  for example `DGXM_SAMPLE_TIMEOUT=14400`. The floor applies to every render
  and wins over the cap, so a hung render then holds the queue that long;
  drop the setting once the long render is done. `DGXM_SAMPLE_TIMEOUT=inf` sets
  no deadline: the driver waits until the Workers answer or the stall guard
  stops the render. Keep the guard on with it. Cancel only asks the Workers to
  stop, so with `DGXM_SAMPLE_STALL_TIMEOUT_S=0` too, nothing ends the wait for
  a Worker that hangs. Fleet KSampler has no stall guard, but there Cancel ends
  the wave within about 15 s.
- Past the table the margin shrinks. A step's time grows faster than its rows,
  because attention grows with the square of the sequence: on one Spark, 1.48
  times the rows took 2.06 times as long per step, while the allowance grew
  1.48 times. At 20 steps the cap binds from about 197,000 rows per rank,
  at one model call a step; at two calls a step it binds from about 98,500.
  Raise the floor for a clip longer than the table's longest.
- A render whose single step outlasts the stall budget ends as a stall, not at
  this deadline, except in Fleet KSampler: the stall guard stops the wait when
  the fleet sends no progress for that long
  ([#86](#86-a-render-error-says-the-fleet-stalled-or-a-worker-refuses-with-a-poisoned-cuda-context)).
  Raise `DGXM_SAMPLE_STALL_TIMEOUT_S` too for such a render.

## 140. A VAE decode did not split over the Workers

**Symptom:** `[worker_args] worker_vae_decode = "auto"` is set, yet a decode
runs as long as before and the Workers stay idle. The driver logs one line per
decode, for example:

```
[dgx-monarch <host>] INFO VAE decode not split (wan21, VAE Decode): VAE Decode runs the whole latent through the model at once on this family, a different result from the tiled decode; use VAE Decode (Tiled) to split it
```

When a rank failed partway, a WARNING follows the decode's line:

```
[dgx-monarch <host>] WARNING Worker-assisted VAE decode fell back to this driver for 3 of 7 units, so the image is the one-host decode: rank 1: rank 1 on <host> declined: this host's vae/minimax_h3_video_vae_fp16.safetensors is not the driver's file (artifact signature differs)
```

A line `VAE decode stopped before it finished` means that a cancel or an error
ended the decode; the exception it names says which.

`dgxm doctor` shows the last decode in its `worker VAE decode` row, without a
split decode that was stopped. A split line that says `ranks paused N times on the reply budget` is no fault: the
decoded units waiting on the driver reached their 2 GiB budget, and the Workers
waited for the driver to catch up. A split line that ends
`not every part was split: <reason>` means that this driver decoded one part
alone, such as a later clip of a batch after a Worker was lost. The reason is
one of those below.

**Cause:** the split runs only where it can be byte-identical to ComfyUI's
one-host tiled decode (DESIGN.md section 5.6) and where two Sparks are faster
than one. Every doubt keeps the decode, or one unit of it, on the driver. The
line names the reason:

| reason in the line | meaning | fix |
|---|---|---|
| `no split for <class>` | the VAE is not in the family table ([MODELS](MODELS.md#worker-assisted-vae-decode)) | none: it decodes on the driver |
| `CogVideoX tiles frames inside its spatial loop` | its tiles are not independent | none |
| `draws unseeded noise` | this LTX VAE has no reproducible reference | none |
| `use VAE Decode (Tiled) to split it` | on this family VAE Decode runs untiled, a different result | use VAE Decode (Tiled) |
| `this decode is small and one Spark is as fast` | the checks before a split take longer than the split would save. The line names the size of this decode and the size from which a decode with this VAE splits ([MODELS](MODELS.md#worker-assisted-vae-decode)) | none needed: a split would not be faster |
| `one Spark decodes with this LTX VAE as fast as two do` | LTX 2.3's VAE and LTX 2.5's convolutional VAE gained nothing from a split at any size that was measured | none needed. LTX 2.5's other VAE, the diffusion decoder, splits |
| `no live DGX Monarch mesh`, `has not finished setup` | no Init node ran in this ComfyUI process, or no render has set the mesh up | queue the graph with its Init node and sampler |
| `this driver runs Python <a>, and this release checks a VAE decoder's code, which a split needs, on Python <b> only` | the split compares the code that Python compiled on both hosts, and this release has proven that on the versions it names ([MODELS](MODELS.md#worker-assisted-vae-decode)). When the Init node turns the split on, one WARNING says the same | none needed: the image is the same without the split. To split, run ComfyUI and the Workers on a version it names |
| `no Worker rank sits on a GPU other than this driver's` | every rank shares the driver's GPU | none |
| `did not come from a VAE loader file`, `outside ComfyUI's vae folders` | no Worker can name the VAE's bytes | load the VAE with Load VAE from `models/vae`; a file or folder there that is a symlink to other storage counts, under the name Load VAE lists |
| `no Worker can prove it holds this VAE's weights: <cause>` | the driver could not map its VAE file onto the model ComfyUI built, so it has no digest to send. The cause names which check failed and at most one key of each kind: `is not a safetensors file`, `safetensors header cannot be read`, `with shape <a> where the file has <b>`, `as a <type>, not a tensor`, `does not hold N of the file's entries under their names ... and holds M the file does not supply` (a loader that renamed or converted a weight), `holds none of the file's entries`, `the VAE holds no weights to read`, `weights could not be read (its state is not a mapping)`, `weights could not be read (<error kind>: ...)`, `the VAE file could not be read (<error kind>: ...)`, `the VAE file ended inside its entry <key>` (a file cut short), `the VAE file changed while its entries were read`, `<entry> lies in memory in another order than the file has it` (a custom node, such as KJNodes' PatchTritonVAE with `channels_last`, rearranged the weights), `the digest of <folder>/<name> could not be taken (<error kind>: ...)` (an I/O error reading the file, for one), or `taking its digest failed (<error kind>: ...)`. Each cause that names an error kind also logs one WARNING. The digest's WARNING names the file by its folder and name, never its full path, once per file and error kind until a digest of that file is taken; for `taking its digest failed` the WARNING names the error's kind and message but no file, once per error kind, whichever VAE, until the driver next reads a VAE's source | none for a VAE whose loader renames its entries: it decodes on the driver. For rearranged weights, load the VAE again without that custom node; for a changed file, queue again once the copy finishes; for an I/O error or a file cut short, check the disk that holds the file; for an error of any other kind, report it with that WARNING line |
| `the VAE carries weight patches a Worker would not apply` | a node added weight patches to the VAE's patcher, and a Worker loads the plain file | none while the patches are on: it decodes on the driver |
| `the dynamic loader` followed by `has not prepared this VAE`, `may write to this VAE's weights`, `keeps <entry> as <dtype> and a Worker as <dtype>` or `'s records are not those of this VAE`, and `the decoder may have an outstanding or lazy weight transfer` | ComfyUI's DynamicVRAM holds the VAE in a state in which no Worker can be shown to use the same weights. A plain Load VAE and VAE Decode (Tiled) does not cause it; a custom node that changes the loader, the VAE's patcher or its dtype can | none while that custom node changes the VAE; without it the decode splits |
| `may transform weights` or `may transform a weight` | a pending wrapper or layer callback can change weights after loading | keep this decode on the driver while the transform is installed |
| `decodes this VAE on the CPU` | the driver's ComfyUI runs with `--cpu-vae` or `--cpu`, and a Worker decodes on its GPU, a different result | none while the driver decodes on the CPU; drop the flag to split |
| `this driver's ComfyUI runs with --use-split-cross-attention` or `--use-quad-cross-attention` | with these options ComfyUI's attention sizes its steps by free memory, and DGX Monarch then splits no decode. When the Init node turns the split on, one WARNING says the same | none needed: the driver decodes alone. To split, start ComfyUI without the option |
| `a split of this MiniMax H3 decode needs <a> GiB free on this driver, and <b> GiB is free` | a split takes more of the driver's memory than a decode alone. With too little left ComfyUI would decode fewer tiles at a time, which can round differently in fp16, so the driver decoded without a split. On a Spark, where the GPU shares the host's memory, a split at 1344x768 in fp16 needs about 9.5 GiB for 124 frames and 13.1 GiB for 362 frames, or 5.0 and 8.6 GiB once a decode has loaded the VAE. A GPU with memory of its own needs less, which has not been tested on hardware | free memory on the driver's machine. A Spark's driver counts as free what is available less 7.6 GiB ([#12](#12-bf16--large-model-load-hangs-at-0-mb-usable-uma)), so there it takes about 17.1 and 20.7 GiB available, or 12.6 and 16.2 GiB once the VAE is loaded |
| `this driver could not tell how it groups MiniMax H3's tiles` | ComfyUI's MiniMax H3 VAE or its reading of the free memory is not as this release knows it. The text in brackets is the error | none: it decodes on the driver |
| `holds quantized layers` | Load VAE builds a quantized VAE's layers to compute in a dtype of its own, and a Worker builds them in the VAE dtype, so a Worker's decode could differ | none: it decodes on the driver |
| `rank <n> could not be asked for a unit (Decline: the mesh was stopped while this decode was under way)` | a Worker was lost, or the mesh was stopped, between the start of the decode and its first unit | none for this image, which the driver decoded; the next render starts the mesh again |
| `the mesh is busy or not ready` | another render session held the mesh | queue again once it ends |
| `one tile`, `one temporal chunk` | the decode has a single unit | none |
| `the Sol-H3-VAE decoder decodes the whole clip in one pass`, `the p-h3-image VAE decodes single frames` | two of ComfyUI's MiniMax H3 VAEs that this project does not split: one has no temporal chunks, the other decodes one frame ([MODELS](MODELS.md#model-minimax-h3-t2va-fl2va-ref2va-av)) | none: it decodes on the driver |
| `another extension replaced decode_temporal`, `_adaptive_decode` or `_finalize_pixels` `on this MiniMax H3 VAE object` | a custom node put its own function over one of the methods the split stands in for; the split would decode past it and no Worker holds it, so the decode is that custom node's | none while that custom node patches the VAE; without it the decode splits |
| `the decoder changed its own buffer <name> while it decoded the test piece`, or `earlier in this decode`, or `in a pass that ended with an error`; also `weight <name>` or `part <name>` | the driver decodes a small test piece before a split, and compares its decoder before and after it, before each pass over the image, and after a pass that ended with an error, as when memory runs out and ComfyUI starts again in tiles. Something that the decoder keeps was not as before. Another machine would then decode from other values, so the driver decoded that pass and the later ones itself. A change by the test piece it put back first. No decoder that splits does this in ComfyUI 0.45.0 or 0.50.0; a newer ComfyUI can bring one | none needed: the image is the same without the split |
| `the decoder's weight <name> was moved in memory while it decoded the test piece`, or `earlier in this decode`, or `in a pass that ended with an error`; also `buffer <name>` | the same comparison found equal values in another place. ComfyUI or a custom node moved them, as ComfyUI does to make room. The driver decoded that pass and the later ones itself, and left them where they are | none needed for this image. If it returns, free memory on the driver |
| `the decoder's buffer <name> is of a kind that cannot be compared after a decode`; also `weight <name>` | the decoder keeps a tensor that this project cannot read before and after a decode, such as a sparse one. A change of it would then stay unseen. No decoder that splits in ComfyUI 0.45.0 or 0.50.0 has one | none needed: the image is the same without the split |
| `the latent could not be copied to host memory` | the latent lives on a device and the one host copy the Workers' inputs are cut from could not be made | free memory on the driver, then queue again |
| `the VAE Compute Dtype node set this VAE to compute in <dtype>` | ComfyUI's VAE Compute Dtype node keeps the weights the loader built and changes only the compute dtype; a Worker builds its VAE in one dtype, so its decode may differ | set the node's dtype to `default`, or drop the node and start ComfyUI with the VAE dtype flag you want, such as `--fp32-vae`, to split |

The WARNING names the rank and its first cause:

- `is not the driver's file` or `was not found here`: copy the driver's VAE
  file into that Worker's `models/vae` under the same name.
- `could not stat`, `changed during load` or `changed between signature check
  and load`: the file on that Worker was being replaced while it loaded; let
  the copy finish and queue again.
- `loaded weights that differ from the driver's VAE (compared: ...)`: the
  Worker's file has the driver's signature but its weights hash differently
  from the driver's; copy the driver's file over it. The bracket says what was
  compared: the weights the file supplies by value at the VAE's compute dtype,
  the entries ComfyUI builds that the file does not supply by name, shape and
  dtype only, and the file entries the model does not hold by their bytes. A
  Worker whose ComfyUI builds other entries than the driver's also lands
  here; bring it to the driver's ComfyUI commit.
- `placing <folder>/<name> on this host's GPU changed its weights`: something
  on that Worker, such as a custom node that wraps ComfyUI's model loading,
  changed the VAE while it was moved to the GPU. Remove that custom node from
  the Worker, or leave the decode on the driver.
- `cannot prove its <folder>/<name> holds the driver's weights: <cause>`: the
  Worker could not map its file onto the model it built; the cause reads as in
  the driver's row above. `changed between load and digest` names a file
  replaced while the Worker hashed it; let the copy finish and queue again.
  `the digest of <folder>/<name> could not be taken (<error kind>: ...)`
  names an error the Worker met while it hashed its file, an I/O error for
  one; that rank refuses the split and the driver decodes its units. Each
  cause that names an error kind also logs one WARNING in the Worker's
  journal, once per file and error kind until a digest of that file is
  taken.
- `carries no digest of the driver's VAE weights`: the driver is of an older
  build than the Worker; update both together.
- `carries no readable list of the MiniMax H3 tiles the driver decodes in each
  call`: the list is missing or cannot be read, which a driver of this version
  never sends. Update the driver and the Workers together, finish or stop every
  other render on these Workers, then restart them.
- `differs from the driver's` (ComfyUI commit, torch, CUDA, comfy-kitchen, VAE
  class, `nvidia_driver`, `cudnn`, `cublas`, `cublaslt_workspace_size`,
  `replaced_kernels` or `variables`):
  bring that Worker host to the driver's versions; `dgxm doctor` compares torch
  across hosts. `nvidia_driver` is the version in
  `/proc/driver/nvidia/version`. `cublas` is the library that torch loaded;
  `pip list` shows it as `nvidia-cublas` where pip installed it. A cuBLAS for
  another CUDA release, which another package loaded, does not count. Where the
  line names `gpu`, the two machines have different GPUs, or two of one name
  with different memory below 24 GiB, and their decodes stay on the driver.
  `cublaslt_workspace_size` is in bytes: a custom node changed it with
  `torch.backends.cuda.cublaslt_workspace_size`, so start ComfyUI without that
  node to split. `replaced_kernels` lists the GPU kernels that torch
  builds with a Python package instead of its own, with the package's release:
  install the same releases of `triton` and `nvidia-cutlass-dsl` on both hosts.
  `variables` lists the environment variables that change how torch or its
  libraries compute, such as `NVIDIA_TF32_OVERRIDE`
  (`TORCH_BLAS_PREFER_CUBLASLT` aside, whose choice a Worker takes over). A Worker starts
  without them, `CUBLAS_WORKSPACE_CONFIG` aside, so start ComfyUI without them
  to split. comfy-kitchen counts with its enabled backends, in order, as in `'0.2.41 cuda,eager'`; a driver started with
  `--enable-triton-backend` lists one that no Worker enables, so start it
  without that flag to split. `in this thread <name> first` means that a custom
  node chose a backend for the thread that decodes. The ComfyUI commit on each side is the one that
  process loaded, so after a pull on every host restart ComfyUI: its next load
  or render starts new Workers, and the commits match then
  ([#8](#8-version-skew-between-hosts)).
- If the ComfyUI revision is unknown or unreadable, check that ComfyUI
  runs from a single Git checkout with readable metadata. An installation
  copied without its Git metadata can decode locally. After correcting
  the checkout, restart the processes so each captures the new revision.
- `attention '<name>' is not available on this host`: the Worker adopts the
  driver's attention for the decode, and ComfyUI on that host does not offer
  this one. Bring the host to the driver's ComfyUI and comfy-kitchen, or
  start ComfyUI without the flag that selects it.
- `not enough memory to`, or `the decode failed: OutOfMemoryError`: that Worker
  could not hold the VAE or one unit, even after it released the memory its own
  process held idle.
  Clear VRAM (DGX Monarch) with `level=soft` drops a resident decode VAE.
- `torch ran out of GPU memory in a convolution on this Worker`: torch raises no
  error there. It goes on with another cuDNN plan, which can round differently,
  and keeps that plan while the process lives. That Worker therefore takes no
  more units until it restarts: free memory on that host, finish or stop every
  other render on these Workers, then run `dgxm restart`.
- `less memory is free on this driver than when the split began`: another
  program took memory on the driver's machine in the middle of a MiniMax H3
  decode. When memory runs low ComfyUI puts fewer tiles into one call, with a
  split or without one, and in fp16 that can round differently. So with less
  than about 1 GiB free the split ended before its next chunk, and the driver
  decoded the rest. Free memory on the driver's machine.
- `this host decodes MiniMax H3's tiles 1 at a time where the driver decodes
  them 4 at a time`, or other numbers: with less than about 512 MiB free,
  ComfyUI puts fewer tiles into one call, and in fp16 that can round
  differently. That Worker got no more chunks of this decode, and the driver
  and the other Workers decoded the rest. The chunks that it had delivered
  before stay in the picture, because it decoded them as the driver does. Free
  memory on that Worker's host.
- `no answer for unit`, `TimeoutError` or a supervision error: the Worker was
  slow, stuck or gone; a dead actor evicts the fleet, and the next render
  respawns it.
- `answered for unit <a> where unit <b> was asked`, or `the driver could not
  go on with this rank`: the reply was not the one the driver asked for, which
  a Worker of this version never sends. Update the driver and the Workers
  together.
- `could not send unit`: the driver could not build that unit's input or hand
  it to the Worker; the error after it says which.
- `cannot decode with this driver's VAE code`: the Worker's VAE code is not
  the driver's, and the text names the first entries that differ: `class`
  for a class's own functions, `global` for a helper the VAE's code calls by
  name, `data` for a plain value it reads and `held` for a function a module
  holds. Check `settings` for class data and `bases` for the order in which
  Python looks up inherited methods and attributes. A custom node loaded
  on one host only can cause these differences. That VAE's
  later decodes stay on the driver without asking a Worker: the driver keeps
  the decline with the VAE that Load VAE built, and ComfyUI keeps that VAE in
  its node cache. Remove the custom node, or install it on both hosts if it
  only changes values that ComfyUI's own code reads. Finish or stop every
  other render on these Workers, then run `dgxm restart`. Then restart ComfyUI, or free ComfyUI's model and node
  cache, so that Load VAE builds the VAE again; a change on the driver's side
  needs the ComfyUI restart in any case.
- `cannot decode with this driver's VAE code: this host runs Python <a>`, with
  the versions this release checks or the driver's version after it: the Worker
  runs another minor version of Python than the driver, so the compiled code of
  the two cannot be compared. That VAE's later decodes stay on the driver, as
  in the case before. Give both hosts the same Python, one that the split
  supports ([MODELS](MODELS.md#worker-assisted-vae-decode)), set the Worker up again, and restart ComfyUI.
- `ComfyUI's start option --<name> is not the same on both hosts`: the option
  changes how the decoder computes, and only one side has it. The Workers
  start without the driver's options, so the decode stays on the driver while
  ComfyUI runs with this one. `--deterministic` is such an option for every
  VAE, and `--gpu-only` for LTX and MiniMax H3. `--high-ram` and
  `--force-non-blocking` are not: they only say how much memory to pin and how
  to copy it.
- `this driver's decoder changed while the decode ran, so it decodes every
  unit again`: something in the ComfyUI process, such as a custom node,
  replaced a function, a setting or a hook the decoder uses during this
  decode. The picture is the driver's own decode after the change.
- `the decoder changed its own buffer <name> while the decode ran, so this
  driver decodes every unit again`, or `weight <name>` or `part <name>`: the
  decoder did that while the driver decoded a unit. The driver put it back
  first, so the picture is the one that ComfyUI alone gives. `the decoder's
  weight <name> was moved in memory while the decode ran` says that only its
  place changed, as when ComfyUI makes room; it stays there.
- `the decoder changed its own buffer <name> while it decoded a unit`, or
  `weight <name>` or `part <name>`: the same on a Worker. It put that back and
  sent nothing, and the driver decodes that unit.
- `its test piece differs from this driver's`: before its first unit a Worker
  decodes a small piece of fixed noise that the driver decodes too, and here
  the two results were not equal bit for bit. That Worker gets no unit; the
  driver and the other Workers decode the picture. Something on the two machines differs that no
  other check reads. The text in brackets is the start of each result's
  SHA-256; the same two values another time mean the same difference. Compare
  the ComfyUI and torch versions, the NVIDIA driver, the start flags, the
  custom nodes and the environment variables of ComfyUI and of the Worker
  service, and make them equal. Finish or stop every other render on these
  Workers, then run `dgxm restart`, and restart ComfyUI.
- `this driver could not decode the test piece`: the error after it says why.
  No Worker is asked in that decode.
- `the test piece: <error>`: the Worker did not answer for the piece. The error
  is one of those above.
- `the rank answered without the current decode proof; update the driver and the
  Workers together` or `answered without the code census this driver sent`: the
  Worker is of another build than the driver, older or newer. It decodes
  nothing for this driver. Update the driver and the Workers together, finish
  or stop every other render on these Workers, then restart them. A reply for
  another rank, world size, decode or unit also
  leaves the work on the driver.
- If attention code or binding sites differ, the two hosts run different
  ComfyUI or DGX Monarch code. Update them together, finish or stop every other
  render on these Workers, then restart both. An
  attention function from a custom node or an installed attention package is
  never shared, so installing it on both hosts does not help (see the table
  below).

A WARNING `Worker-assisted VAE decode is off for this VAE while this holds:
<reason>` is logged once for a VAE whose code no Worker can be held to; each
of its decodes then logs the same reason in its `VAE decode not split` line.
The image is the driver's own decode, with the change in it.

| Reason in the line | Meaning | What to do |
|---|---|---|
| `holds a <name> of its own in front of <class>.<name>` | a custom node put its own function over a method on the VAE object or one of its modules; a Worker builds its VAE from the file without it | none while that custom node patches the VAE; without it the decode splits |
| `a forward hook is set on <module>` or `for every torch module in this process` | a custom node hooked the VAE's modules; a Worker's decode would run without the hook | as above |
| `the decoder can run <function>, a function from outside ComfyUI and torch`, `<reason>, in <function>, a function from outside ComfyUI and torch`, `<class>.<name> is not torch's own method` (or `the library's`) or `<module>.<name> is not the library's own function` | a custom node replaced code the VAE's decoder uses. Its function may read settings that differ between the hosts, so installing it on both does not help | as above |
| the same line naming a function of `sageattention`, `sageattn3` or `xformers`, or, with FlashAttention, `a decoder value of type torch._library.custom_ops.CustomOpDef cannot be compared` | ComfyUI's attention calls that installed package, whose code is not compared | none if you want that attention; otherwise start ComfyUI without `--use-sage-attention` or `--use-flash-attention`, or with `--disable-xformers` |
| `the decoder can run <function>, which is not in ComfyUI's own file of that module` | the function carries the name of one of ComfyUI's modules and is not in that module's file: a custom node made it, or ComfyUI's files changed after ComfyUI started | finish or stop every other render on these Workers, then restart ComfyUI and the Workers (`dgxm restart`); if the line comes back, a custom node makes the function, and the decode splits without that custom node |
| `a cached decoder function calls another function than the one it names` | a custom node put a cached function of its own over one of ComfyUI's | none while that custom node does so; without it the decode splits |
| `a torch function or dispatch mode is active`, `torch.autocast is active`, `the decoder's <name> is a <class>, which may change what torch computes` or `einops handles torch tensors with an object that is not its own` | a custom node changed what torch's calls do around this decode, with `torch.set_default_device`, a torch mode, `torch.autocast` or a class of its own | none while that custom node does so; without it the decode splits |
| `torch.backends.cudnn.benchmark is on` | ComfyUI's `--fast autotune`, which plain `--fast` includes, or a custom node turned on cuDNN's own choice of kernels by timing. Each process times for itself, so two hosts can choose differently | start ComfyUI without `--fast autotune` to split; name the other `--fast` options you want one by one |
| `torch.cuda.tunable is on` | a custom node turned on torch's own choice of matrix kernels by timing (TunableOp), and each process times for itself | none while that custom node does so; without it the decode splits |
| `this process's cuBLAS cannot be named` | pip replaced the `nvidia-cublas` package while the process runs, or only a part of that library is loaded | finish or stop every other render on these Workers, then run `dgxm restart`, and restart ComfyUI |
| `torch cannot report one float32 precision` | code in the driver process set the precision of matrix products or convolutions in two ways that do not agree, such as `torch.set_float32_matmul_precision("medium")` and then `allow_tf32 = True`, or `fp32_precision` for convolutions alone. torch then reports none that a Worker could take over | restart ComfyUI without that code to split |
| `the decoder reads unchecked placement state <name>` or `the decoder may inspect unchecked placement state dynamically` | a custom node wrapped a ComfyUI function that places weights, or this ComfyUI release changed one that DGX Monarch has not reviewed | start ComfyUI without that custom node, or update DGX Monarch |
| `a node patched <names> on this VAE's patcher` | a node set an object patch on the VAE | none while that custom node patches the VAE; without it the decode splits |
| `the decoder's code holds the Python instruction <name>` or `holds a constant of a kind`, then `which this check does not know` or `that this check does not know` | the decoder does something in Python whose effect on its buffers the check cannot follow, so it cannot show that the decode only reads them. No decoder that splits holds such code in ComfyUI 0.45.0 or 0.50.0; a newer ComfyUI can bring one | none needed: the image is the same without the split |
| `the decoder has an unverified buffer use` | the decoder may change one of its buffers or weights while it decodes, or keep one for later, or this check cannot rule that out. Another machine would then decode from other values. No decoder that splits does this in ComfyUI 0.45.0 or 0.50.0; a newer ComfyUI can bring one | none needed: the image is the same without the split |
| `the decoder makes a class while it decodes, and this check cannot read that class before` | the methods of a class that the decoder makes as it runs could change its buffers, and the check reads the code before that class exists. No decoder that splits does this in ComfyUI 0.45.0 or 0.50.0; a newer ComfyUI can bring one | none needed: the image is the same without the split |
| `its code cannot be read` or `the VAE's code could not be read` | the VAE calls an object whose code the census cannot digest, so no Worker can be held to it | none; the decode stays on the driver |

A WARNING `VAE decode not split: planning the split failed (<error>), so the
whole decode runs here`, followed by the decode's own line, means that an error
nobody foresaw ended the planning. The decode runs as ComfyUI's own; report
that line.

**Fix:** act on the reason, then queue again. A fallback never changes the
image: every unit a rank did not decode was decoded on the driver by
ComfyUI's own code.

## 141. FP8 renders run no faster than BF16

**Symptom A.** An FP8 checkpoint renders at about its BF16 speed, or slower,
on the driver or on the cluster, and setting `--fast fp8_matrix_mult` on the
ComfyUI command line changes nothing on a DGX Monarch graph.

**Symptom B.** A render comes out as a full-frame speckle field, noise where
the prompt's subject should be, after you passed `--fast fp8_matrix_mult` to
ComfyUI, set `fp8_matrix_mult = "on"` in `[worker_args]`, or picked
`fp8_e4m3fn_fast` on the loader of a plain FP8 file.

**Cause:** FP8 storage does not mean FP8 compute. ComfyUI picks a model's
operations class when it builds the model, and the class decides whether the
matmuls run in FP8 ([MODELS.md](MODELS.md#fp8-compute-paths)):

- A plain FP8 file, with FP8 weights and no comfy-kitchen metadata, takes
  `manual_cast` unless the loader's weight dtype is `fp8_e4m3fn_fast` or the
  process runs with `--fast fp8_matrix_mult`. `manual_cast` dequantizes every
  FP8 weight to BF16 for every matmul: correct output at BF16 speed.
- Under either of those, the file takes `fp8_ops`, ComfyUI's FP8 matmul path,
  instead. On GB10 that path renders Qwen-Image 2512's file as noise: on
  2026-10-31 it came out as a speckle field on `fp8_ops` in the actors and in
  the driver alike, and on 2026-11-03 again on cfg2 and from the loader's
  `fp8_e4m3fn_fast`. HunyuanImage 2.1's plain FP8 file stayed inside the
  one-step floor on it, 0.057 against its dequantizing path, so the noise is
  not every plain FP8 file's, but the path reaches every one of them
  ([VALIDATION](VALIDATION.md#fp8-compute-paths)).
- A file with comfy-kitchen metadata runs comfy-kitchen's kernels whatever the
  flags say, and a layer whose record sets `full_precision_matrix_mult`
  dequantizes to BF16. Some fp8_scaled releases set it on every layer.
- The actors start ComfyUI without its argument list, so `--fast` on the
  ComfyUI command line reaches only the models the driver builds itself.
- A launcher that passes `--bf16-unet` upcasts FP8 weights to BF16 at load.

**Fix:** read the line each model build logs. The driver writes it to the
ComfyUI log; each actor writes it to its Worker journal:

```bash
journalctl --user -u dgxm-worker.service | grep "FP8 compute:"
```

Worker services started with `dgxm up` log to
`~/.local/state/dgx-monarch/worker-loop.log` instead.

- `picked fp8_ops for weights stored as float8_e4m3fn`: the path that renders
  Qwen-Image 2512's plain FP8 file as noise on GB10, and a BF16 file cast at
  load as an image past the fidelity floor. Turn it off: drop `--fast fp8_matrix_mult` from the
  ComfyUI command line, take `fp8_matrix_mult = "on"` out of `[worker_args]`,
  and set the loader's weight dtype back to `default`. When a shared
  workflow's loader asks for `fp8_e4m3fn_fast`, `fp8_matrix_mult = "off"`
  builds it on the dequantizing path in the actors. A changed `[worker_args]`
  value drops each actor's resident models, so the next render loads them
  again.
- `picked manual_cast for weights stored as float8_e4m3fn`: the dequantizing
  path. It renders correctly, so keep it. For FP8 speed, use a file with
  comfy-kitchen metadata, such as the family's fp8_scaled release where one
  exists.
- `picked mixed_precision_ops for comfy-kitchen quantized weights`: no flag
  changes this file. Run `python tools/fp8_paths.py` on it to count the layers
  that set `full_precision_matrix_mult`. When most do, the file computes in
  BF16; an INT8 ConvRot export runs its own kernel
  ([MODELS.md](MODELS.md#int8-gemm-kernel)).
- `weights stored as bfloat16`: the file is BF16, or a launcher passed
  `--bf16-unet`. Remove that flag to measure an FP8 path.

The `FP8 matmul (actors)` row of `dgxm doctor` shows what cluster.toml asks of
the actors; doctor attaches no mesh, so only the log line says what a build
picked. The row warns for `"on"` where a host reports a GB10 GPU, compute
capability 12.1: there every plain FP8 checkpoint takes `fp8_ops`, the path that
rendered Qwen-Image 2512's plain FP8 file as noise
([MODELS.md](MODELS.md#fp8-on-gb10)). Leave the key out for the default. On
2026-10-31 `fp8_ops` sampled plain FP8 24 to 30 percent faster than the
dequantizing path and rendered noise, while the Krea2 Turbo fp8_scaled file
sampled 11 percent faster than BF16 inside the fidelity floor
([VALIDATION](VALIDATION.md#fp8-compute-paths)).

## 142. A render with MiniMax H3 Context Windows (DGX Monarch) refuses

**Symptom:** a MiniMax H3 render whose graph carries MiniMax H3 Context
Windows (DGX Monarch) fails with a class P refusal. The driver or the
Workers can detect most cases before sampling. When a sampler can skip the
negative pass, a Worker may first detect the mismatch during that pass.

```
[dgxm:P] MiniMax H3 Context Windows (DGX Monarch) needs ComfyUI's MiniMaxH3ContextWindows node, ...
[dgxm:P] MiniMax H3 Context Windows (DGX Monarch) runs ComfyUI's MiniMax H3 context windows, ... this checkpoint reads as wan. ...
[dgxm:P] MiniMax H3 Context Windows (DGX Monarch) feeds a two-checkpoint guider's negative model here, ...
[dgxm:P] MiniMax H3 Context Windows (DGX Monarch) asks for 8 sequential steps, and this Worker's ComfyUI MiniMaxH3ContextWindows node has no sequential_steps input ...
[dgxm:P] MiniMax H3 sequential windows give the negative model a short window with the shapes of the whole clip. ...
```

**Cause:** the node carries ComfyUI's MiniMax H3 Context Windows (#17425) to
the Workers, and each Worker applies ComfyUI's own node to its render clone.
Each window is then one model call on a shorter clip, which sequence
parallelism splits as it splits a whole clip. Five conditions can stop the
render.

- A Worker's ComfyUI predates 0.44.0, which added the node, and has none.
  Rendering on would
  sample the whole clip at once and report nothing, so the Worker refuses
  inside its load step, where a peer that has the node refuses too instead of
  waiting at the first collective.
- The checkpoint is not MiniMax H3. The stock node cuts windows on H3's
  17-frame chunks and splits its audio by H3's frame layout, and only the H3
  forward here is shown to rebuild its packed sequence for each window.
- The node feeds the negative model of a two-checkpoint guider. The Workers
  carry windows on the primary model only.
- `sequential_steps` is above 0 and a Worker's ComfyUI node has no such
  input: ComfyUI 0.48.0 is the first release with it. Rendering on
  would sample every step jointly. The Worker refuses inside the sample
  load guard. An explicit topology can load the models earlier.
- A two-model guider runs its negative model during a sequential step
  on a clip longer than one window. Stock keeps the shapes of the whole
  clip for that model, so it cannot unpack the short window.

**Fix:**

- Update ComfyUI to 0.45.0 or newer on every host, the driver's included, then
  restart ComfyUI: its next load or render starts new Workers, which load it
  too.
- Use the node with a MiniMax H3 checkpoint only; for another family, remove
  it.
- Wire the node on the model the sampler or the guider's positive input takes.
- For sequential steps, update ComfyUI on every host to 0.48.0 or newer. Or set `sequential_steps` to 0, and every step samples the
  windows jointly.
- To keep sequential steps on a long clip, use ordinary CFG with negative
  text. To keep both models active, use joint windows with negative text.
- A padded window on ring refuses class K by default. Run Ulysses.
  Waiving the [ring-pad guard](#49-minimax-h3-ring2-refused-on-a-padded-packed-sequence)
  allows known wrong attention.
- For joint steps the activation checks price the largest window
  ([#56](#56-minimax-h3-render-refused-activation-footprint-preflight)).
  The loader needs a known canvas and window settings for every sampler
  through its model or guider. A second sampler without windows or a
  window widget on a link makes it charge the largest whole clip.
  With `sequential_steps` above 0 both checks price the whole clip. That is a
  careful estimate: the one peak read, at 1344x768 and 209 frames, lay within
  0.8 GiB of the same render without sequential steps.

### MiniMax H3 latent noise masks

A latent noise mask (`denoise_mask` from Set Latent Noise Mask, a nested
`audio_denoise_mask`, or the carried-frame mask created by sequential
context window steps) runs on the sharded MiniMax H3 forward at the per-row
times stock uses. A padded ring still refuses class K unless waived, and a
waiver permits known wrong attention outside proof. The Identity Gate key
omits masks, so a PASS does not establish masked-row fidelity. On 2026-12-27
renders with carried frames and with a user's mask gave the same latents on two
Sparks as on one; the peak memory of a user's mask is not measured
([VALIDATION](VALIDATION.md#minimax-h3-masked-rows)).

If you put Set Latent Noise Mask on the joint video and sound latent, ComfyUI's
own Separate AV Latent stops after the render with `tuple index out of range`: it
asks for one mask per part and finds one. That is so without DGX Monarch too, by
ComfyUI's code.

### MiniMax H3 needs negative text

With or without windows, MiniMax H3 and MiniMax-H3-Image read the text
context on every model call. If Dual Model Guider reports a missing
negative, connect the text encoder's conditioning to `negative`. An
encoded empty prompt works. Leaving the socket empty requests a pass
without a text tensor. Ordinary CFG can run that pass even at CFG 1 with
a sampler such as Euler CFG++.

### A sampler needs the skipped prediction at CFG one

With two models at CFG one the guider returns the positive prediction
without calling the post-CFG function. Adding negative text cannot change
that. Plain Euler works. To keep a sampler that needs the callback at CFG
one, use ordinary CFG with a single model and negative text.

Euler CFG++ and Euler ancestral CFG++ need that callback only when a
step ends at a nonzero sigma. DPM++ 2M CFG++, both RES multistep CFG++
samplers, gradient estimation CFG++ and `cfgpp_ud10_ab` need it even
for a single step ending at zero.

## 143. Under torch 2.15 an actor dies when it builds its first process group

**Symptom:** under torch 2.15 a render on a mesh fails at Worker setup with
`Endpoint call dgxm_worker.setup() failed ... proc_agent and all its
descendants have failed`. The actor's log, in the driver log for a local actor
or in the Worker journal on a Worker host, ends with:

```
terminate called after throwing an instance of 'c10::Error'
  what():  Calling snapshot with backend:cudaMallocAsync is not meaningful. ...
Exception raised from snapshot at c10/cuda/CUDAMallocAsyncAllocator.cpp:872
frame #6: c10d::nccl2::ProcessGroupNCCL::detachMemoryHook()
frame #7: c10d::nccl2::ProcessGroupNCCL::~ProcessGroupNCCL()
```

**Cause:** torch 2.15 maps the `nccl` backend name to a new implementation,
`c10d::nccl2`. When it builds a process group, its allocator hook takes a
snapshot of the CUDA caching allocator without checking which allocator runs.
ComfyUI's launch settings select cudaMallocAsync, whose snapshot throws by
design, so the first process group throws before any collective. The throw
unwinds the half-built group, whose destructor throws again, and the process
terminates. torch 2.12 ships only the legacy ProcessGroupNCCL, which has no
such hook, and `TORCH_NCCL_USE_TENSOR_REGISTER_ALLOCATOR_HOOK=0` does not
reach this path.

**Fix:**

- Update dgx-monarch on the driver and on every Worker host, finish or stop
  every other render on these Workers, then restart the Worker services. From
  this release every actor starts with
  `TORCH_DIST_USE_NCCL2=0`, which torch 2.15 reads when it is imported and
  which maps `nccl` back to the legacy ProcessGroupNCCL. torch 2.12 ignores it.
- Check `dgxm doctor`: its `actor NCCL backend` row reads ok when every actor
  starts with that setting, and names the torch doctor's own Python imports.
  Local actors import that same torch. On a cluster the row does not read the
  Worker hosts: each host's env row shows the torch its actors import, and the
  `torch version match` row compares them. The row reads `unobserved` when
  torch does not import in doctor's own Python; the `torch CUDA` row beside it
  names that error.
- Do not set the variable by hand. The Worker service clears its environment,
  the Worker loop drops variables it does not know, and `[fabric.*]` tables in
  cluster.toml take only `NCCL_`, `GLOO_` and `UCX_` keys, so the launcher is
  the one place it can come from. On an older release, run torch 2.12 on every
  host instead.
- After any torch change, each gated combination runs the identity gate again
  on its first render, because a PASS names the torch and CUDA build it ran
  under. When the ledger holds a PASS that differs only in that build, the
  notice names both builds.

On 2026-11-03 the first torch 2.15 render, a local-actor INT8 cell on the
head, failed this way. With the
setting, on 2026-11-05, every actor built its process groups through the
torch 2.15 ladder, and the 1 GiB all-reduce across both rails ran at about
99 percent of its torch 2.12 record
([VALIDATION](VALIDATION.md#torch-2-15)).

## 144. A p-h3-image render or ModelSamplingMiniMaxH3 (DGX Monarch) refuses

**Symptom:** a render fails before it samples with a class P refusal that
names ModelSamplingMiniMaxH3 (DGX Monarch), either at the driver before the
render is sent or on every rank after the load:

```
[dgxm:P] this render samples a MiniMax H3 audio-video latent with one video frame, the image latent PH3ImageConditioning makes for p-h3-image, and nothing in the graph sets the MiniMax H3 shifts. ...
[dgxm:P] ModelSamplingMiniMaxH3 (DGX Monarch) applies ComfyUI's ModelSamplingMiniMaxH3 node, ... this checkpoint reads as wan. ...
[dgxm:P] ModelSamplingMiniMaxH3 (DGX Monarch) runs ComfyUI's ModelSamplingMiniMaxH3 node, comfy_extras.nodes_minimax_h3.MiniMaxH3SigmaShift, which has shipped with MiniMax H3 since ComfyUI 0.30.0, and this Worker's ComfyUI has none: ...
```

**Cause:** p-h3-image is a MiniMax H3 DiT. Its workflows set both MiniMax H3
flow shifts to 1.0 through ComfyUI's ModelSamplingMiniMaxH3 node, which
patches a stock MODEL and cannot connect to a DGX Monarch loader.
ModelSamplingMiniMaxH3 (DGX Monarch) carries the two widgets to the Workers,
and each Worker applies ComfyUI's own node to its render clone. Three things
stop a render:

- The graph samples p-h3-image's image latent, one video frame beside two
  audio frames, and no MiniMax H3 shift reaches the model. The Workers would
  sample it at H3's defaults, 12.0 for video and 3.0 for audio, and the image
  would come out wrong. A MiniMax H3 video latent never has one frame, so this
  check does not touch an H3 video render. Model Sampling SD3 (DGX Monarch)
  does not count: the H3 forward reads neither of its values. The driver
  checks before dispatch, Fleet KSampler (DGX Monarch) included, and every
  Worker checks again from the loaded model, so a header the driver cannot
  read still refuses.
- The node feeds a checkpoint that is not MiniMax H3. The stock node replaces
  the model's sampling with H3's paired video and audio schedule.
- A Worker's ComfyUI has no `comfy_extras.nodes_minimax_h3.MiniMaxH3SigmaShift`.
  The node has shipped with MiniMax H3 since ComfyUI 0.30.0, so this means a
  ComfyUI without MiniMax H3 support, or a later release that moved or renamed
  the node. Rendering on would sample at H3's defaults, so the Worker refuses
  inside its load step, where a peer that has the node refuses too instead of
  waiting at the first collective.

**Fix:**

- Put ModelSamplingMiniMaxH3 (DGX Monarch) between the loader and the guider
  or sampler, at 1.0 and 1.0 for p-h3-image, as the bundled
  `dgx-monarch-p-h3-image` template does. A stock graph that queues with
  ComfyUI's ModelSamplingMiniMaxH3 gets the graph advisor's swap notice
  ([#63](#63-a-toast-at-queue-time-says-the-workflow-is-missing-dgx-monarch-nodes)).
- Use the node with a MiniMax H3 or p-h3-image checkpoint only; for another
  family, remove it.
- Run every host on a ComfyUI that has the node, then restart ComfyUI: its next
  load or render starts new Workers, which load it
  ([#8](#8-version-skew-between-hosts)). If a newer ComfyUI moved or renamed
  it, this release cannot carry the shift on that ComfyUI yet. Every ComfyUI
  this release supports (0.45.0 or newer) has the node, and p-h3-image's own
  conditioning node, text encoder and VAE.

On 2026-11-05 the first refusal above stopped the BF16 template with the
shift node removed on one rank, and the same model through Fleet KSampler
(DGX Monarch) on the pair in 0.3 s, both before any Worker call.

## 145. A LoRA render on a Worker differs from stock ComfyUI

**Symptom:** on a release before this fix, a render with a LoRA on the
Workers, on any topology and `mode=local` included, does not match stock
ComfyUI with the same files, LoRA, seed and sampler, while the same graph
without the LoRA does. On 2026-11-05 the pruned INT8 MiniMax H3 file
`minimax_h3_fl2va_pruned_int8_convrot` with `p-h3-image_lora_bf16` at 1.0, on
one rank, read NRMS 0.077 against stock at one step (largest pixel difference
94 of 255) and 0.257 at 8 steps (249 of 255); without the LoRA the file was
pixel-identical to stock. BF16 files show it as well: Kromoss with a DMD LoRA
read one-step NRMS 0.0365 to 0.0635 against stock, and 0.36 to 0.44 at 8
steps.

**Cause:** stock ComfyUI's default loader, DynamicVRAM, does not merge a LoRA
when it loads a model. It applies the LoRA when a layer casts its weight for a
forward: it dequantizes the weight to the forward's compute dtype (BF16 for
these files), adds the LoRA's change in that dtype, and requantizes a
quantized weight with stochastic rounding seeded by the module's name. It keeps
that weight from the first forward on. The Workers loaded through ComfyUI's
classic patcher, whose bake is the one stock runs only with DynamicVRAM off:
it converts the weight to ComfyUI's LoRA compute dtype (FP16 on GB10),
computes the change in FP32, and seeds the rounding from the key with its
`.weight` suffix. On an INT8 ConvRot weight each requantization adds more noise
than this LoRA's own change, so the two bakes are two draws of that noise. On
2026-11-05 a probe on the head found them apart on 10.3 to 15.0 percent of the
INT8 values in the three INT8 layers it read, a layer's output NRMS 0.0113 to
0.0125 apart, and over the 200 patched INT8 layers that is the image gap. In the
two BF16 layers it read they round apart on 2.8 and 3.8 percent of the values
([VALIDATION](VALIDATION.md#evidence-p-h3-image)). Neither bake loses the LoRA; they differ, and stock's default is the reference. The
ConvRot rotation is not a cause: both bakes add the LoRA to the unrotated
weight and rotate again when they requantize.

**Fix:** update. This release bakes the weight stock's cast computes, once,
on every path that bakes a LoRA: the load at the first sample, the
`lora_low_rss` merge, both hot swaps and the FSDP shard bake. A Worker logs
`LoRA bake: stock ComfyUI's cast-time math (its DynamicVRAM default) for
patched weights on this worker` once when it starts, and the first patched
key of each kind logs the dtype it used. On 2026-11-05 the probe loaded three
INT8 ConvRot layers and two BF16 layers of the pruned H3 file with the LoRA
into ComfyUI's own layer class: the new bake was bit-identical to stock's cast
on all five, in the INT8 values, the scales and the layer's output, and
stock's cast gave the same bits in three separate processes. On the Workers
running the fix, later that day, the same file with the LoRA on one rank was
pixel-identical to stock at one step and at 8 (NRMS 0.0), and on the pair
under `auto` (uly2) pixel-identical to one rank; each Worker logged the bake
lines, its first quantized key dequantized to bf16. On 2026-12-27 all 8 steps of
Kromoss with its DMD2 LoRA at 1.0 were bytes equal to stock, on one GPU and on two
Sparks. On 2026-12-30 so was Anima BF16 on `uly2+fsdp`, at two steps with a LoRA made
only for this test. The other Kromoss LoRA and MOSS-Image's INT8 files have not run on
the new bake.

A key stock bakes at load itself keeps ComfyUI's classic bake, as it does in
stock: a module of 16 KiB or less, a LoRA that resizes the weight, or, in a layer
that ComfyUI casts, a parameter other than its weight or bias. A parameter that no
ComfyUI layer casts, such as a plain parameter of a model's own module, keeps the
classic bake on a Worker, and there the two renders differ: stock's DynamicVRAM
load leaves the LoRA's change to it out. The classic bake also stays for a key where stock's first
forward uses another weight than the later ones, a weight stored in another
dtype than the forward or a quantized layer on a full-precision matmul; the
log names the first such key and why. HunyuanImage 2.1 in FP8 is such a file: on
2026-12-30, at 1024 square, two steps and with a LoRA made only for this test, it
rendered the same bytes on one Spark and on two, at NRMS 0.0137 from ComfyUI's own
nodes. The LoRA is not lost: in the eight layers read, both ways keep its whole
change. But the classic bake rounds the changed weight back to FP8, and here
that rounding was 1.24 to 1.65 times as large as the change of this very weak LoRA
([VALIDATION](VALIDATION.md#hunyuanimage-lora-2026-12-30)). A partial load keeps the full load's weights:
where ComfyUI leaves a patched module off the device, every key whose full
load is not ComfyUI's own cast-time patch takes the full load's weight when
its layer casts. The log names the first key of each kind once (`is off the
device after a partial load`). With `lora_low_rss` off, the Worker does not
leave a one-GPU load partial where it can help it: before sampling it bakes
the whole stack under a full load and frees ComfyUI's backup, as `lora_low_rss`
does, and logs `took the low-RSS route for this load`. That needs room, while
it bakes, for ComfyUI's backup of the patched layers still off the device and
for the bake itself, asked by each layer's own format: 2 GiB, and for each
layer 7.5 MiB where it is scaled FP8 or full precision, 4 MiB where it is
INT8 ConvRot and nothing where it is plain FP8. A stack change on that model
then reloads it from disk. If that full load itself
fails, the render stops with the same class C tag and says so, because ComfyUI
unloads a model whose load fails and sampling it would run without the LoRA.
Where there is no room
the cast-time weights stand, which is exact for BF16 and INT8 files but slower
a step. An FP8, NVFP4 or MXFP8 layer needs more than the weight (ComfyUI's
classic forward leaves its input unquantized while a cast-time patch is
attached), so there the render stops before sampling with a
`[dgxm:C guard=partial_load_divergence]` message that says what was tried.
Where the driver had turned `lora_low_rss` off, for want of an Identity Gate
PASS, after a recorded FAIL, or by a check that could not finish, the message
in most cases also says why, and what gives the setting back where something
does. With `lora_low_rss` on (the default on a Spark) the LoRA is baked at load
time and none of this arises. Comfy-managed residency runs ComfyUI's
own patcher and was always stock. MOSS-Image's INT8 files keep the #129
refusal until a hardware run measures a LoRA on them with this bake.

## 146. A Worker keeps a dropped model's host memory, and the next load is priced short

**Symptom:** a Worker loads a model and drops it (before 1.5 the identity
gate's ceremony dropped a model the loader had placed before its first proof
render, a path the loader now avoids, see [#61](#61-the-first-render-took-minutes-and-the-next-one-took-seconds);
a clear drops a model in the way), and the next capacity price on that box comes up short by
about what the drop should have given back. On torch 2.15.0 the 2026-11-06
release test refused the Kandinsky 5 Pro video template this way: `the load
needs 89.9 GiB, a 40.4 GiB file plus the host copy it is placed from, and 83.0
GiB of unified memory is available, 6.9 GiB short`, on a head that had 98.8
GiB free when the prompt was queued. The Worker journal shows `loaded
completely` while the actor's resident memory (VmRSS, sampled once a second)
is already 17.8 GiB, and the drop a second later gives back the GPU copy and
nothing else. The same template passed on torch 2.12.0 two days earlier with
3.1 GiB resident through the placement and 4.5 GiB after the drop.

**Cause:** torch's wheels allocate host memory through a bundled mimalloc,
which gives freed pages back to the box only at a purge, and a purge runs only
when the thread that owns them allocates again after the purge delay. A stock
load frees its host copy as it places weights, the last of those frees come
just before the load returns, and nothing allocates between them and the next
price, so the memory still counts as spent. torch 2.15.0 carries mimalloc
2.5.2, which purges far less than the 2.2.6 in 2.12.0 even on later
allocations: with flux1-dev placed, the head actor held 15.0 and 16.1 GiB of
anonymous memory on 2.15.0 against 2.5 GiB on 2.12.0 with the same source and
ComfyUI (2026-11-05 and 2026-11-06). Most other large files loaded through
stock residency held more the same way; H3, the slab rows and wan-scail did
not.

**Fix:** update. The worker loop sets `MIMALLOC_PURGE_DELAY=0` in the
environment every cluster actor inherits, the driver's launch does the same
for a local actor, and `scripts/comfy-driver.sh` exports it for the driver,
so a free on the thread that allocated the memory gives it back at once. A
value the loop or the driver inherits stands, from a nohup start or your own
unit; the Worker unit `dgxm update` installs starts from an empty environment. A driver
started by hand or by your own unit needs the variable too, and
`MIMALLOC_PURGE_DECOMMITS=0` beside it, as the script sets it: the first alone
slows the copies of a VAE decode on one GPU. The Studio guide's unit example
carries both. A Worker takes only the first.

**Check:** each actor's `UMA posture` journal line ends with
`host_purge_delay=0`. With a model placed, the actor's anonymous memory then
sits a few GiB above a fresh actor's floor, and the identity gate's re-price
after a drop finds the room the loader found. On 2026-11-06 on dev `79bb47e`
the head actor held 1.82 to 1.95 GiB after the kandinsky5-video-pro, flux1-dev
and wan-scail loads (a fresh actor's floor is 0.5 GiB), the kandinsky re-price
that had been 6.9 GiB short admitted the load with 11.0 GiB to spare, and the
release test then rendered 66 templates with no error, the seven that need
user inputs skipped
([VALIDATION](VALIDATION.md#host-memory-2026-11-06)).

## 147. A MiniMax H3 render refuses, or fails in its output head, after a ComfyUI update

**Symptom:** a MiniMax H3 or p-h3-image render under sequence parallelism
refuses on the Workers with "this checkpoint's output head stacks ... PDD
blocks, and this Worker's ComfyUI is older than 0.45.0", "a MiniMax H3 output
head that takes ... where this build passes 'grids'" or "a MiniMax H3 output
head whose arguments do not match the call this build makes", class P, before
the render starts. With dgx-monarch 1.4.0 or
an older dev build on ComfyUI 0.45.0, a render with a stacked head fails
under sequence parallelism with `TypeError: 'float' object is not
subscriptable` inside `FinalLayer.forward`. The comfy canary names
`comfy.ldm.minimax.model.FinalLayer.forward (positional parameter order
changed)` or the `minimax h3 pdd head` seam.

**Cause:** ComfyUI 0.45.0 (ede4e5f) changed the H3 output head. Its last
argument is one sigma grid per stream, where 0.44.x took the two flow shifts,
and a stacked PDD head (a PDD checkpoint) blends the blocks its step spans on
that grid. A PDD LoRA that widens a plain head refuses before any bake
([#127](#127-a-lora-that-changes-a-weights-shape-refuses-before-any-bake)).
This release needs
ComfyUI 0.45.0 or newer, builds the grids as stock does, and reads the head's
form when it binds the sharded forward. A one-block head never reads that
argument, so on an older ComfyUI it still renders as v1.4.0 rendered it; a
stacked head there, or a head form this release does not know, refuses. Every
H3 and p-h3-image file docs/MODELS.md lists has a one-block head.

**Fix:** update ComfyUI to 0.45.0 or newer on the driver and on every Worker
with the same commit on each (`dgxm setup` refuses a pair whose ComfyUI commits
differ, and every load and render checks the commit each process loaded), then
restart ComfyUI: its next load or render starts new Workers, so neither ComfyUI
nor an actor keeps the old code imported ([#8](#8-version-skew-between-hosts)).
With 1.4.0 on ComfyUI 0.45.0, update dgx-monarch too. A true single-GPU
reference (`mode=local`, `gpus_per_host=1`) runs stock's own forward and needs
neither.

## 148. A render with UltraTex conditioning refuses on cfg2, dp2, ring or a wider mesh

**Symptom:** a Flux, Flux 2 or LongCat render whose conditioning comes from
ComfyUI's UltraTex Conditioning node refuses class P before dispatch, or on
every Worker before sampling, with a message that opens "flux2: this render's
conditioning carries UltraTex view inputs" and names the topology it
resolved. Under `auto` on a mesh of more than two GPUs the message opens
"auto: this flux2 render's conditioning carries UltraTex view inputs".

**Cause:** UltraTex came with ComfyUI 0.45.0 (commit 61e524b of 2026-11-10):
LoRAs for FLUX.2 Klein 9B that texture a mesh. Its node puts `view_grid`, `token_masks` and
`reference_views` on the conditioning. Stock's Flux forward reads the batch
as the views of each sample, consecutive rows, tiles them into one image,
keeps only the foreground tokens and places the view references over their
tiles. cfg-parallel and data parallelism give each rank part of the batch:
for a one-sample render that is part of its views, and stock's forward
stops with `view_grid: the latent batch (3) must hold all 6 views of each
sample.`; for more samples each rank renders whole samples in calls no test
has compared with one GPU's. Ring attention is not stock's math, and no
Ulysses degree above 2 has been checked. On CPU against ComfyUI 0.45.0, uly2
returns stock's bits with these inputs in the Flux 1, Flux 2 and LongCat
layouts, and uly2+fsdp runs the token-mask
step on the wrapped model with nothing to gather
([MODELS](MODELS.md#model-ultratex)). The driver reads the inputs from the
prompts and the family from the checkpoint header, so the refusal costs no
Worker call; if it cannot read the header, every Worker reads the same
request against its loaded model and refuses alike, after the readiness
exchange and before sampling starts.

**Fix:** on a two-GPU mesh pick topology `uly2`, or `uly2+fsdp` where the
model does not fit resident, or leave `auto`, which picks uly2 for Flux 2
and skips LongCat's cfg2 row for such a render. Or run the workflow on one
GPU: `mode=local` with `gpus_per_host=1` and topology `single`, which runs
ComfyUI's own forward. Fleet KSampler runs each job on one GPU, so it is not
refused. A graph without the UltraTex Conditioning node is not affected, and
neither is Chroma, whose forward reads none of these inputs.

## 149. A MiniMax-H3-Image file refuses because its header has no sigma grid

**Symptom:** the DGX Monarch loader refuses class P with "this MiniMax-H3-Image
checkpoint's header has no usable transformer.pdd_sigmas (a list of numbers) in
its config metadata",
before anything loads. A Worker that gets the same file refuses with the same
sentence.

**Cause:** ComfyUI 0.45.0 builds MiniMax-H3-Image from the sigma grid in the
file's `config` metadata (`transformer.pdd_sigmas`, the seven values the
model's six heads split the schedule at) and has no default for it. A file
saved without that metadata fails in stock ComfyUI with a TypeError when the
model is built; a config that is not JSON, or that holds no list of numbers
there, fails earlier or later with another error. The header gate reads the same metadata
(`adapters/minimax_h3_image_header.py`) and stops the file first. It answers
before every other refusal this family meets, since it is a fault of the file.
A config the JSON parser cannot read, one nested past its limit included,
counts as no grid, and a damaged header is read as ComfyUI's own reader reads it
([#152](#152-a-render-refuses-because-the-header-gate-could-not-read-the-checkpoints-header)).
The gate names the family by the exact keys ComfyUI tests
(`video_patch_proj.weight` and `condition_proj.weight` present,
`audio_patch_proj.weight` absent), so an extra tensor named like MiniMax H3's
audio path does not move it.

**Fix:** use the file as Comfy-Org/MiniMax-H3-Image publishes it; every one of
its DiT files carries the grid. For a file you exported yourself, write the
`config` metadata back from the export it came from. No consent or waiver
applies: the model cannot be built without the grid.

## 150. A MiniMax-H3-Image file refuses because its quantization metadata cannot be read

**Symptom:** the DGX Monarch loader refuses class P with "this MiniMax-H3-Image
checkpoint's _quantization_metadata cannot be read", before anything loads, on
every topology. A Worker that gets the file refuses with the same sentence.

**Cause:** the file reads as MiniMax-H3-Image from its key paths and carries its
sigma grid, but its `_quantization_metadata` is not JSON or holds no layers map.
ComfyUI reads that metadata to load the quantized weights and fails to parse
this one too (`comfy.utils.convert_old_quants`), so stock ComfyUI cannot load the
file either, and dgx-monarch cannot tell which weight scales the load would
keep. For other families the header gate gives no verdict on such metadata and
ComfyUI's own load fails; for this family the gate answers first, before any
load, as it did while the family was refused outright. A file without its sigma
grid meets [#149](#149-a-minimax-h3-image-file-refuses-because-its-header-has-no-sigma-grid)
first.

**Fix:** use the file as Comfy-Org/MiniMax-H3-Image publishes it, or restore the
`_quantization_metadata` of the export it came from. No consent or waiver
applies.

## 151. An Anima render on the Workers differs from stock ComfyUI

**Symptom:** on a release before this fix, an Anima render on the Workers
does not match stock ComfyUI with the same files, prompts, seed and sampler,
on any topology, `single` with `mode=local` and `gpus_per_host=1` included,
while the Workers' own topologies match each other. On 2026-11-10 the shipped
Anima graph at one step, seed 42, read largest difference 0.4086 and NRMS
0.028 against stock on one GPU, with 204483 of 262144 latent values apart,
while the Worker's `single`, row 0 of its dp2 render and `run_matrix`'s
single reference were bit-identical.

**Cause:** stock ComfyUI runs a prompt inside `torch.inference_mode()`, and a
Worker samples on its own thread, outside it. ComfyUI's `Anima.extra_conds`
branches on that mode. Inside it, it runs the text through the model's
`llm_adapter` once per conditioning and pads it to 512 rows. Outside it, the
branch ComfyUI keeps for training, it hands the forward the raw Qwen3 rows
with the T5 ids, and the forward runs the adapter and the pad on every model
call. Each conditioning gets the same math, but the batching differs: ComfyUI
joins the prompt and the negative into one model call only when their text
tensors have the same shape. In stock both have 512 rows, so each step makes
one batch-2 call; on a Worker the raw rows of the shipped pair differ in
length, so each step made two batch-1 calls, and GB10's matrix kernels change
with the row count. That is the cause of the 0.028: on 2026-11-11 a fixed
Worker on one GPU matched stock exactly (one DGX Spark under its clock cap,
max 2100 MHz, reading 2067 to 2099 MHz), and
explicit cfg2, which still makes the two batch-1 calls, read the same 0.028
against stock. A CPU test against
ComfyUI v0.45.0 and 8a98ecf58 shows the two call patterns, and that inference
mode alone picks between them; on the CPU the latents still match, because its
kernels do not change with the batch.

**Fix:** update. On every load the Anima adapter runs stock's `extra_conds`
under inference mode, as the FLUX.3 and MOSS-Image adapters do, so every
topology prepares the text once per conditioning and batches the pair as stock
does. Each Worker logs `anima text branch: preprocessed once (extra_conds)` at
the first render after a load. Because one GPU now folds the pair into one
batch-2 call, cfg2's two batch-1 calls, one per rank, are not the same math
for Anima: `auto` table row 47 (cfg2 below 1.2 MP on BF16) is withdrawn and
every Anima render under `auto` takes uly2 (row 48). Explicit cfg2 still
renders. The comfy canary's `inference mode branches` seam lists every place
ComfyUI's source reads or sets inference mode, reads a tensor's inference
flag, or reads grad mode, so a new branch of this kind fails the canary before
it reaches a render. On 2026-11-11, with the first Spark capped at max 2100
MHz, the fixed Workers' one GPU, row 0 of a dp2 render, `auto` and explicit
uly2 each matched stock at one step and over the full 30 steps
([VALIDATION](VALIDATION.md#anima-text-branch-fix)).

## 152. A render refuses because the header gate could not read the checkpoint's header

**Symptom:** the DGX Monarch loader refuses class P with "the upstream gate
could not read this checkpoint's safetensors header", before anything loads. A
Worker that gets the same file refuses with the same sentence. It names no
guard and offers no card and no waiver. The log carries one WARNING line,
opening `upstream gate:`, that names the error the read ended with.

**Cause:** the header gate decides four refusals from a file's safetensors
header alone
([#91](#91-a-z-image-render-refuses-with-an-upstream-gate-or-takes-the-host-down),
[#120](#120-a-render-refuses-because-comfyui-would-drop-the-checkpoints-weight-scales),
[#149](#149-a-minimax-h3-image-file-refuses-because-its-header-has-no-sigma-grid)
and [#150](#150-a-minimax-h3-image-file-refuses-because-its-quantization-metadata-cannot-be-read)).
It reads the header with a strict reader first. That reader refuses
headers stock ComfyUI still loads: a tensor entry, a metadata key or a
descriptor field written twice, an empty tensor name, tensors that share
bytes, metadata that is not all strings. So when the strict read fails, the
gate reads the header again as ComfyUI's own reader does (the 8-byte length,
then plain JSON, where the last copy of a key written twice wins) and the same
four refusals answer on what ComfyUI would load. A damaged header therefore
gets every refusal its intact header gets, with the same sentence, and the log
carries an INFO line, opening `upstream gate:`, that says why the strict read
failed. A file that neither safetensors nor ComfyUI can read (no length field,
a length past the end of the file, a header that is not UTF-8 JSON, JSON that
is not an object) gets no verdict from the gate; ComfyUI's own load error
stands. This entry is what is left: the read failed in a way that is no
verdict on the file, such as a header or quantization metadata nested past the
JSON parser's limit, or a read error after the file opened. The gate cannot
show that ComfyUI would fail on that file too, and a load that skipped the
gate could render wrong with no error, so it refuses.

**Fix:** restore the file from the export or download it came from; no writer
of safetensors files produces such a header. To render the file as it is, use
stock ComfyUI on one GPU through ComfyUI's own Load Diffusion Model node
rather than the DGX Monarch loader. There is no waiver and no env var.

## 153. A render refuses because the prompt expander is on with an empty task prompt

**Symptom:** a DGX Monarch UNET loader, sampler or Identity Gate refuses class P
with "The prompt expander is on and its task prompt is empty", or with "The
prompt expander is on and the request cannot reach it", before the DiT loads
or a picture renders. It happens in a MiniMax-H3-Image graph whose switch
titled `If/Else Switch (expander on or off)` is true.

**Cause:** the MiniMax-H3-Image templates wire the prompt expander as ComfyUI's
own templates do. Replace Text puts the request into a task prompt where the
task prompt says `{input text}`, Generate Text runs the expander model on that
text, and Extract Text reads the caption out of the answer. The two
shipped templates carry this project's own task prompt and system prompt in
the two text boxes, with the switch false. So an empty task prompt box in one
of them means someone emptied it, and a task prompt without `{input text}`
means someone replaced the text and left the marker out. The testing graph
`dgx-monarch-test-minimax-h3-image-grid` ships both boxes empty on purpose,
and refuses this way if its switch is set to true.

With the switch true and the task prompt box empty, Replace Text, whose `find`
holds `{input text}`, hands on an empty text whatever the request says, and
Generate Text answers an empty prompt. If a caption can be read from that answer the model renders from it,
and if none can the graph falls back to the request, after the expander has
spent its time on nothing. A task prompt that lacks `{input text}` is worse: the
expander writes a caption for the task prompt alone, and the render ignores
the request. ComfyUI raises no error for either. dgx-monarch reads the chain
in the prompt graph and refuses both. On a first queue the UNET loader
answers, before the DiT loads. On a re-queue ComfyUI keeps the loader's
output and does not run it again, so a sampler or Identity Gate answers: by
then ComfyUI has loaded the expander and run it, and the refusal still comes
before the render. A Fleet sampler receives no prompt graph and cannot answer
on a re-queue; the loader answers for it on a first queue.

Only what the graph states is read. Generate Text must be a node ComfyUI is
sure to run for a DGX Monarch sampler, Fleet sampler or Identity Gate, so an
expander that runs only for an extra Preview as Text, with the switch false,
refuses nothing. It must be fed by a Replace Text node whose text is typed or
comes from a Text box, and whose `find`, typed or from a Text box, does not
occur in that text. An empty `find` occurs in any text, even an empty one, so
Replace Text then hands on the request and nothing refuses. A switch counts by
what it states, typed on the node
or through a Boolean box wired to it. An expander behind an If/Else Switch or
Soft Switch that states no choice, or behind a Branch node, is not sure to
run, and refuses nothing. The templates' own skip of an empty request is an
If/Else driven by Compare Text over the request box: the graph states that
text, so the check knows an empty request runs no expander, and refuses
nothing for it. Their empty-caption
fallback is driven by Compare Text over the expander's answer, and does not
quiet the refusal: ComfyUI must run the expander to decide it.

**Fix:** set the switch titled `If/Else Switch (expander on or off)` to false,
and the request goes to the model as written. To run the expander, put a task
prompt back in the box: load the template again for the shipped text, or
write your own with `{input text}` where the request belongs and an answer
that holds the caption under the key `expanded_caption`
([MODELS.md](MODELS.md#model-minimax-h3-image) says more). No consent or
waiver applies.

## 154. A forced `family_adapter` refuses a model its adapter does not take under `auto`

**Symptom:** with the Init node's `family_adapter` set to a family, a render
refuses class P on every Worker with "family_adapter='wan' does not fit this
checkpoint. ComfyUI built a WAN21_Vace, and the wan adapter does not take this
WAN21_Vace model under 'auto' either", followed by the adapter's own answer.
The refusal comes when the Worker binds its adapter, after the load and before
any kernel runs. It names no guard and offers no card and no waiver.

**Cause:** the override names the family whose topology row, capacity rules
and adapter apply. It exists for a checkpoint whose header detection reads
wrong or not at all, and for a class a custom node derives from one the
adapter takes. It does not widen what an adapter takes. An adapter
re-expresses the forward of one model, and ComfyUI builds many variants as
subclasses of a family's class, each with a diffusion model and inputs of its
own: the Wan variants VACE, Camera, HuMo, S2V, Animate, RelayVSR and
CausalAR; HunyuanVideo 1.0 and its two image-to-video classes; Lumina 2.0 and
Ming-Image beside Z-Image. `auto` refuses each of them. A forced family used
to bind them by class ancestry alone, and
under sequence parallelism the family's sharded forward then replaced the
variant's own and dropped the inputs it did not know (a VACE control, camera
conditions, audio, pose and face inputs), so the render could be wrong with
no error. A forced family now binds a model exactly when its adapter would
take the model's nearest ComfyUI class under `auto`: the model's own class
when ComfyUI defines it, or the class a derivative extends.

**Fix:** render the checkpoint in stock ComfyUI on one GPU, without the DGX
Monarch nodes. Setting `family_adapter` back to `auto` does not help: `auto`
refuses the same model at the same point. There is no waiver. A variant runs
on the Workers once an adapter for it lands
([ADAPTERS](ADAPTERS.md#registration)).

## 155. A verified update refuses: foreign distribution inventory is ambiguous

**Symptom:** `dgxm update --verify` stops with "the driver's torchmonarch does
not match the current checkout's exact pin: foreign distribution inventory is
ambiguous (`distribution=<name>; relative path=<name>-<version>.dist-info/RECORD`)
... no package repair was attempted", on every try, when nothing about
torchmonarch has changed. That is the 1.4.0 updater's text, which runs the
first update from 1.4.0. From 1.5.0 the same check reads "foreign distribution
RECORD lists files outside site-packages that are not bytecode compiled for its
own sources (`distribution=<name>; relative path=...`). That RECORD lists a file
outside site-packages the check cannot vouch for ... See them with `grep
'^\.\./' <site-packages>/<relative path>` ...", or "RECORD is malformed", or
"is installed more than once", each with what clears it. A Worker whose
torchmonarch lives in its own Python, outside a `u-` release slot, prints the
same cause under its host name, above "worker hosts do not exactly match the
current driver release".

**Cause:** the update's ownership check reads the pip RECORD of every foreign
distribution that ships files inside torchmonarch's directories (`tests/` and
`examples/`; xfuser does), on the driver's Python and on each Worker's Python
that holds torchmonarch itself; a `u-` slot carries its own torchmonarch, so
its Worker's Python is never read. pip records each `.pyc` it compiles with no
hash; with `PYTHONPYCACHEPREFIX` set to a writable directory that file lands
under the prefix, outside site-packages (`../../../../<prefix>/...`). The 1.4.0
check treats any such entry, other than a `../bin/` console script, as an
inventory it cannot vouch for. From 1.5.0 it ignores an entry that is exactly
pip's bytecode for one of that RECORD's own sources (no hash or size, a
`<stem>.<cache tag>.pyc` name, which no import can load by name, at the end
of a path that repeats the source's own path in site-packages), and every
other entry outside site-packages, other than a console script, still
refuses; it never opens those files and still checks each file inside
site-packages against its hash. The prefix the pack sets for its own
processes, `/proc/self/fd/2147483647`, is not writable, so pip compiles nothing
there and records no such entry. On 2026-11-06 the torch 2.15 environment on
both Sparks had been built with a writable prefix by its build script, 183 of
its 204 distributions carried such entries, and xfuser's RECORD, with 301 of
them, refused the first deploy of dev `79bb47e` ten times.

**Fix, on the first update from 1.4.0:** reinstall the named distribution from
the same wheel in a shell where `PYTHONPYCACHEPREFIX` is unset, in the
driver's Python, and in the Python cluster.toml names on each Worker host
whose Worker runs outside a `u-` slot:
`<python> -m pip install --no-index --no-deps --force-reinstall <wheel>`, then
run the update again. Its RECORD then lists its bytecode under
`<package>/__pycache__/` inside site-packages. Other distributions with such
entries do not matter to the check unless they also ship files in
torchmonarch's directories. You can instead run this release's updater, which
accepts pip's bytecode entries, from a checkout of this release with
[the recovery procedure in #110](#recover-an-installation-with-an-older-verifier).

**Fix, from 1.5.0:** pip's bytecode no longer reaches this refusal, so what
remains is an entry a reinstall writes again: a file with a hash outside
site-packages, such as a data file, a header or a script, a script's compiled
cache with no source beside it, or bytecode for another Python. List the
entries with `grep '^\.\./' <site-packages>/<name>-<version>.dist-info/RECORD`.
Uninstall that distribution from this environment, or install it in another
one, then run the update again. "RECORD is malformed" asks for a reinstall of
that distribution; "is installed more than once" means more than one metadata
directory names it, so remove every copy and install the version you use once.

**A shared test file.** The official xfuser 0.8.0 wheel ships
`tests/conftest.py`, which torchmonarch ships too, so whichever installs last
writes the file. From 1.5.0 the check accepts either copy when xfuser's record
of it is the official one, and counts it at torchmonarch's own hash, so every
host attests the same release. The 1.4.0 updater refuses it with "foreign
distribution claims pinned payload (distribution=xfuser; relative
path=tests/conftest.py)". Removing or upgrading xfuser deletes the file, and
the check then refuses with "a file torchmonarch shares with another
distribution is missing"; reinstall torchmonarch at its installed version
(`<python> -m pip install --no-deps --force-reinstall torchmonarch==<version>`)
and run the update again. Any other distribution, version or file that claims
a torchmonarch file is still refused.

**Check:** the next `dgxm update --verify` passes. After the reinstall without
the prefix, `grep '^\.\./' <site-packages>/<name>-<version>.dist-info/RECORD`
lists only the distribution's console scripts, as `../../../bin/<name>` rows.
On 2026-11-06 the deploy of `79bb47e` succeeded on its first try after the
reinstall on both hosts, with doctor at 50 checks and 0 failures
([VALIDATION](VALIDATION.md#host-memory-2026-11-06)).

## 156. `dpm_adaptive` refuses under a data-parallel layout with FSDP

**Symptom:** the driver refuses class P with "sampler dpm_adaptive cannot run
under dp2+fsdp on 2 ranks" (or "Sampler Custom's SAMPLER, ComfyUI's
dpm_adaptive solver, cannot run under uly2+dp2+fsdp on 4 ranks"), naming no
guard, card or waiver. It comes at the UNET loader, before the loader's own
setup step and before its model loads, when the graph names the sampler
there: a literal `sampler_name` on a DGX Monarch sampler, or a KSamplerSelect
or SamplerDPMAdaptative node feeding Sampler Custom, on a sampler that takes
that loader's model. Otherwise it comes at the sampler or Identity Gate node,
before the first-use check, after the loader's setup and load. The Init node
of an explicit preset sets the actors up when it runs, so at the loader they
may already be set up.

**Cause:** under data parallelism each group of ranks samples its own slice
of the batch. `dpm_adaptive` picks its step sizes from the error of that
slice, so two groups can make different numbers of model calls. With FSDP,
every model call gathers the weights of each block from every rank, so every
rank must make the same number of calls; a group with more calls would wait for
ranks that have finished until the stall guard ended the render, by default
after 600 s without progress (`DGXM_SAMPLE_STALL_TIMEOUT_S`; 0 turns it off,
and then the wait lasts until the sample deadline). Only the explicit
`+fsdp` presets reach it: `dp2+fsdp` from two Sparks up, and `uly2+fsdp` and
`cfg2+fsdp` from four Sparks up. `auto` never resolves FSDP, so it never
refuses this way. Pure data parallelism (`dp2`) and the sharded layouts
without FSDP, from four Sparks up (`uly2`, `uly4`, `ring2`, `ring4` or `cfg2`
with data parallelism), render `dpm_adaptive`: their groups share no
collective, and each group agrees only within itself on how to batch its
calls.

`dpm_adaptive` is the only sampler in ComfyUI whose number of model calls
follows the latent; the comfy seam canary checks that on every sampler
ComfyUI registers. The driver recognises it by its KSampler name and as the
SAMPLER object of Sampler Custom (from SamplerDPMAdaptative or
KSamplerSelect). A third-party
sampler whose number of calls follows its data cannot be recognised, and
under these layouts it stalls the same way, until the stall guard ends the
render.

**Fix:** use a sampler with a fixed step count, any but `dpm_adaptive`, such
as `euler` or `dpmpp_2m`; or a topology preset without data parallelism (the
refusal lists the ones that fill this many Sparks); or a preset without
`+fsdp` where the model fits resident. On a pair, `uly2+fsdp` and `cfg2+fsdp`
keep FSDP without data parallelism. On more than two Sparks no preset does:
the presets without data parallelism hold the whole model on every rank, so they
serve only where it fits resident, and a model that needs FSDP there needs
another sampler.

**Check:** the next queue with one of the fixes above renders. On
2026-11-15, on dev `07cc636` on two Sparks, the shipped
`dgx-monarch-flux3-klein-base-t2i` with `dp2+fsdp`, a literal `dpm_adaptive`
and a batch of 2 refused at the UNET loader in these words, after the Init
node had set the actors up, with no model load, sampling line or traceback in
either Worker's journal; the same graph with the template's own `euler`
rendered and its first-use check passed
([VALIDATION](VALIDATION.md#release-test-v5-07cc636)). Of the fixes, only
the sampler change has run on hardware. The Sampler Custom form, the refusal
at the sampler and the Identity Gate node, and `dp2+fsdp`, `uly2+fsdp` and
`cfg2+fsdp` on four Sparks or more have not.

## 157. A consent click says the consent memo could not be read, or every consent is gone

**Symptom:** one of two.

- A consent click (accept, revoke, or either standing toggle) fails with HTTP
  503, and the text after "consent could not be saved:" (or "could not be
  revoked:", or "the toggle could not be saved:", which Auto-allow capacity
  rescue words "the toggle could not be saved and did not change:") reads
  "consent memo '`<path>`' could not be read (`<error>`), so nothing was changed.
  Make it readable by the account ComfyUI runs as, or move it aside (every
  consent in it is then gone), then try again". The driver log holds the same
  text at ERROR, followed by "it holds no grant until it is fixed, and the
  next grant, revoke or toggle is refused".
- The driver log holds an ERROR line "consent memo '`<path>`' does not decode
  (`<error>`)" or "consent memo '`<path>`' is not a memo object", followed by "it
  holds no grant until it is fixed, and the next grant, revoke or toggle sets
  it aside and starts an empty memo". After the next click it logs "moved it
  to `<path>.corrupt-1` and started an empty memo, so every earlier grant is
  gone: grant each consent again, and turn the standing toggles back on if
  they were on".

In both cases the panel lists no active consent, a render that needs one
raises its card again, and `GET /dgxm/consents` carries the first text under
`memo_problem`.

**Cause:** the consent memo (`~/.cache/dgx-monarch/consent_memo.json`) holds
every consent grant and the two standing toggles, Auto-allow capacity rescue
and Always clear and retry. In the first case the OS refused the
read (a lost permission or an I/O error), so the driver cannot tell what the
file holds and will not replace it. In the second the driver read the file
whole and its bytes are not a memo (a torn copy, a hand edit, a disk fault).
No grant in such a file can be honored, so the driver treats it as holding
none. Losing the memo only narrows what may run: it records grants and
toggles, never a denial, and a quarantine lives in the gate ledger, not here.
A memo of another schema is a separate case: it reads as empty with a
WARNING and the next write replaces it.

**Fix:** in the first case, make the file readable by the account ComfyUI
runs as (check its owner, its mode and the disk), or move it aside, then
click again. In the second, just act: the next grant, revoke or toggle keeps
the old bytes as `consent_memo.json.corrupt-1` beside the memo (then `-2`,
and so on; an earlier one is never replaced) and starts an empty memo. Then
grant each consent again, and turn the standing toggles back on if they were
on. Delete the `.corrupt-<n>` files when you no longer want them.

**Check:** the click succeeds, the ERROR lines stop, and `memo_problem` in
`GET /dgxm/consents` is null. Both cases have run under the CPU tests
(`tests/test_consent_store.py`, `tests/test_consent_endpoints.py`), not on
hardware.

## 158. "was not found here" for a model the driver lists, or a Worker that cannot read extra_model_paths.yaml

**Symptom:** a render fails with
`model '<name>' (kind '<kind>') was not found here`, and the loader's list on
the driver shows that model. Or the Workers do not start:
`this Worker could not read '<path>/extra_model_paths.yaml' on this host`.

**Cause:** each Worker looks for the name on its own host. It searches the
`models` folder, the folders `extra_model_paths.yaml` in the ComfyUI folder
names, and `checkpoints`, `clip`, `vae`, `diffusion_models` and `loras` under
`output`. It is a process of its own, so it does not see ComfyUI's start flags
(`--extra-model-paths-config`, `--base-directory`, `--models-directory`,
`--output-directory`). The Worker service also starts without your shell's
variables, so a `base_path` such as `$MODELS/shared` stays as it is written and
the folder searched has `$MODELS` in its name. ComfyUI itself does not start
with an `extra_model_paths.yaml` it cannot read, and neither does a Worker,
which would otherwise call a model missing that is there.

**Fix:** the message lists the folders the Worker searched. Copy the file into
one of them, or name its folder, without a shell variable, in
`extra_model_paths.yaml` in the ComfyUI folder of every Worker host. For a file
that cannot be read, the message gives the reason, with the line and column of
a syntax error; correct the file or remove it. Then click **Reset attached
mesh** and queue again: a Worker reads the file once, when it starts.

**Check:** the load line in the Worker log names the model. CPU tests start a
real Worker bootstrap on such folders (`tests/test_worker_comfy_start.py`); no
render has used them yet.

## 159. A data-parallel render of an earlier seed gives another picture after the update

**Symptom:** after an update from 1.4.0 or an earlier 1.5 build, a batch
rendered under data parallelism (`dp2`, `dp2+fsdp`, `single` on more than one
Spark, or a layout such as `uly2` that adds data parallelism on four Sparks)
gives other pixels for a seed, prompt and sampler you rendered before. It
concerns samplers that add noise while they run, such as `euler_ancestral`,
`dpmpp_sde`, `dpmpp_2m_sde`, `lcm`, `er_sde`, `seeds_2` and `sa_solver`,
`ddim` with a noise mask, any sampler of the Sampler Custom node with
`s_churn` above 0, the sampler of the LCM Upscale node
(`SamplerLCMUpscale`), and the HunyuanImage 2.1 refiner and HunyuanVideo 1.5
super resolution with any sampler, since these two add noise to the image
they refine. It also concerns a few inputs, listed below. `euler`,
`dpmpp_2m` and other samplers without step noise give the same pixels as
before on other models unless one of those inputs is wired.

**Cause:** the earlier result was wrong. ComfyUI on one GPU draws the noise of
every latent of the batch in one call. Each data-parallel rank called the same
code with only its own latents, so every rank drew the same noise: latents on
different Sparks shared their step noise, and the batch differed from the one
rendered on one GPU. Each rank now draws the noise of the whole batch and
keeps its own rows, so each latent gets the noise a single GPU gives it for
that batch, seed and sampler. The change happens once. Three cases, named under
**Check** below, still differ from one GPU.

Seven inputs were read per rank in the same way and now match one GPU too:

- a noise mask or conditioning mask with one plane per video frame. Each rank
  used only its own share of the planes, so with one video per Spark each
  video got the plane of one frame for its whole length;
- several noise masks on an image model whose latent has a frame axis, such as
  Krea2 and Qwen-Image. ComfyUI reads them as the frames of one mask and
  resizes them to the single frame, so every image gets the same blend: the
  average of two masks, the middle one of three. Each rank used to blend only
  its own masks, so with one image per Spark each image got its own;
- a noise mask or conditioning mask of height and width only, which a custom
  node can hand on (ComfyUI's own mask nodes add the batch axis). The ranks
  cut it by its lines, where ComfyUI uses it whole for every latent;
- a CLIP vision output that holds several images. Every rank used the first
  images;
- a conditioning mask on "mask bounds" with one mask per latent. Each rank
  cropped to its own masks, where ComfyUI crops to the box around all of them;
- images joined to the latent (inpaint and image-to-video conditioning) whose
  count is neither one nor the batch size. ComfyUI spreads two images over
  four latents as 1, 1, 2, 2, and the ranks used 1, 2, 1, 2;
- a batch that holds an empty latent beside an encoded one, at a denoise below 1.
  ComfyUI brings the whole batch into the model's latent space unless all of it
  is empty. A rank that held only empty latents left its own as they were.

**Fix:** none is needed. To get a picture made under the old rule again,
keep its file: no setting brings the old noise back.

**Check:** render the batch with `dp2` and again in ComfyUI on one GPU with the
same seed, batch size and sampler. Three cases still differ:

- `dpm_adaptive` sizes its steps from the latents a rank holds, so its ranks
  take other steps than one GPU does.
- A sampler from a custom node pack that draws noise with its own code still
  draws it per rank
  ([MODELS](MODELS.md#custom-sampler-ecosystems-res4lyf-and-others)).
- An NVFP4 file whose layers have no static input scale, with any sampler. One
  GPU measures one activation scale over the whole batch, and a rank measures
  it over its own latents.

CPU tests compare each rank with the one-GPU batch on every sampler ComfyUI
registers except `dpm_adaptive`, and on the LCM Upscale node
(`tests/test_dp_rows_comfy.py`). On two Sparks, on 2026-12-27, a batch of two on
Krea2 Turbo FP8 got the right noise in its second row, but the result still differed
from the batch on one GPU, most likely by rounding: one GPU computes both pictures in
one call and each Spark computes one, and a sampler that adds noise at each step can
make a small difference grow. With `euler_ancestral` the latents lay NRMS 0.16 apart after 4
steps, with `dpmpp_2m_sde` 0.23 and 0.40, with LCM Upscale 0.02
([VALIDATION](VALIDATION.md#dp2-noise-2026-12-27)). The prompt and the noise are the
same; the pictures were compared as numbers only, not looked at.

## 160. A CogVideoX render is noise, or refuses for want of Model Sampling Discrete (DGX Monarch)

**Symptom:** a CogVideoX video shows noise at any number of steps, in stock
ComfyUI on one GPU too. Since 1.5.0 the same graph with DGX Monarch nodes stops
before dispatch with a class P refusal: "`<checkpoint>` is a CogVideoX
checkpoint. ComfyUI's own sampling for this family hands the model a latent
about 4,500 times too large at the first step under an ordinary sampler, so
this render would be noise, on one GPU too." The node with `sampling` at
anything but `v_prediction` refuses too: at its default `eps` the render is
worse noise than without it.
With layout `auto` no Worker loads the checkpoint before the refusal. With a
fixed layout the same holds while the first-use check of this model is still to
come. Otherwise, for example with `auto_gate` at `off` or with Basic Scheduler
(DGX Monarch) in the graph, the model loader has loaded the checkpoint by then,
and the refusal takes as long as that load.

**Cause:** ComfyUI samples CogVideoX with a class of its own,
`V_PREDICTION_DDPM`, which hands the model the sampler's latent as it is and
expects it at unit size. KSampler and every sampler that KSamplerSelect lists
work on a latent that grows with the noise level, to about 4,500 at the first
step. The model reads numbers far outside its training range, and the result
stays close to the start noise. The class is the same in ComfyUI 0.45.0 and
0.50.0. Both CogVideoX templates before 1.5.0 had this fault. Checks of the
pair against one GPU could not find it, because both rendered the same noise.

**Fix:** put Model Sampling Discrete (DGX Monarch) between the model loader (or
the last LoRA loader) and the sampler, with `sampling` at `v_prediction` and
`zsnr` on, or open the CogVideoX template again. In a stock graph, ComfyUI's
ModelSamplingDiscrete with the same two settings does the same. `zsnr` is off
by default in both nodes: with it off the video starts from too little noise
and ends further from the right result (twice as far on the CPU test model),
and the ComfyUI log carries a warning. Any sampler and scheduler of KSampler
then works, except the scheduler `linear_quadratic`, which ends at almost
nothing, and the sampler `dpm_adaptive`, which ends at about twice the right
contrast. The templates use euler on simple at 50 steps and CFG 6.

ComfyUI's VOIDSampler keeps the latent at unit size itself, so in stock ComfyUI
it needs no such node, and with the node it renders wrong. The Workers cannot
load its sampler object.

The driver asks ComfyUI's class and not its version, so the refusal ends by
itself once a ComfyUI release scales the input. A header the driver cannot
read passes unchecked. CPU tests sample ComfyUI's own CogVideoX class over a
model whose right answer is known (`tests/test_discrete_sampling_comfy.py`).
No other family dgx-monarch supports uses that class.

**A CogVideoX 1.5 image to video clip follows its start image weakly:** the
vendor trained the 1.5 image-to-video weights on a start latent divided by the
VAE's scale factor 0.7 (`invert_scale_latents` in the checkpoint's VAE
configuration). ComfyUI multiplies by 0.7, so with Instruct Pix To Pix
Conditioning the model gets the start image 2.04 times too weak, in stock
ComfyUI too. DGX Monarch leaves ComfyUI's result as it is, so a saved graph with that
node keeps the weak start image. The template now uses VAE Encode,
LatentMultiply at 2.04 and Hunyuan Latent Refiner in its place; open it again or
rewire the graph that way. The factor belongs to the 1.5 image-to-video weights
alone. The CogVideoX 1.0 image-to-video weights and the Fun 1.5 inpaint weights
use the plain factor, so set LatentMultiply to 1.0 for them; nothing checks
this for you. On two Sparks, on 2026-12-27, the first picture of the decoded video
lay nearer to the start image than with the old strength: a mean difference of 9.0
of 255 against 16.5.

## 161. A later `ring2` render of a seed differs slightly from the first one

**Symptom (older builds):** on a ring topology the first render after ComfyUI
starts and the later ones give pictures that differ a little, with the same seed
and settings. On two Sparks `auto` chooses `ring2` only for OmniGen2, so without a
topology set by hand it shows only there; on three or four, `auto` runs other
families on a ring too. The first-use check could fail on a ring for the same
reason.

**Cause:** yunchang, the package under xFuser's ring
attention, merges the blocks of the ring in a TorchScript function. Torch runs
such a function plainly the first time in a process and may run it as one fused
GPU kernel afterwards, and the two round differently. The readings are in
[VALIDATION](VALIDATION.md#ring2-later-render).

**What to do:** update dgx-monarch. Each Worker now merges the blocks with a plain
function, so every ring render uses the same operations. On two Sparks, on
2026-12-30, two OmniGen2 renders of one seed were then equal to the bit, on
TORCH_FLASH and on TORCH_CUDNN. If later renders still differ, look in the Worker log for
"yunchang merges the blocks of a ring in a way this release does not know". That
yunchang keeps its own function; report its version.

## 162. A WanDancer render with audio refuses the picture size

**Symptom:** a WanDancer render with audio refuses class P with "wan_dancer: a
picture `<width>` wide and `<height>` high has `<n>` patches, and with audio
WanDancer needs a multiple of 8". 480x848 is such a size.

**Cause:** the model shares the audio out over eight equal groups of patches in
each latent frame, so the width divided by 16 times the height divided by 16 must
be a multiple of 8. Stock ComfyUI stops on the same sizes, whatever the audio and
the length of the video. Before 1.5.0 a Ulysses or ring render took such a size
and put the patches left over into the last group. The driver refuses before the
first-use check, and with layout `auto` before any Worker loads the model. With a
fixed layout the same holds while the first-use check of this model is still to
come; otherwise, for example with `auto_gate` at `off` or with Basic Scheduler
(DGX Monarch) in the graph, the loader node loads the model first. The render also
stops only after the load where the audio applies to part of the steps, and in the
Fleet KSampler, which does not ask for the size; on one GPU the error is then ComfyUI's own.

**Fix:** set the width or the height that the message names; 480x832 and 480x896
work. Without audio the rule does not apply.

## 163. Worker setup refuses torch 2.16, or doctor's `yunchang` row fails

**Symptom:** a render fails at Worker setup with class P, `this Worker's Python (...)
has torch 2.16.0, which has no torch.jit.script, and yunchang 0.6.4, which xFuser's
attention needs, does not load on it, so no Worker on that Python can set up`.
`dgxm doctor` fails its `yunchang` row for the driver, or the `<host> yunchang` row
for a Worker host, with the same words. A verified update to a release with this check
ends there with `doctor_failed` and puts the old release back; from 1.5.0 on it prints
`doctor diagnostics: yunchang_load fail (1)`, or `worker_yunchang_load` for a Worker
host. Before 1.5.0 the setup ended there in a bare
`AttributeError: module 'torch.jit' has no attribute 'script'`, while doctor's torch rows
read ok.

**Cause:** torch 2.16 no longer has `torch.jit.script`. yunchang 0.6.4 decorates
functions with it as it loads, and every Worker builds xFuser's attention, which needs
yunchang, at setup, on one GPU too. ComfyUI's
installation guide names no torch version: on 2026-12-29 its command installed torch
2.16.0 ([INSTALL](INSTALL.md#torch-2-16)). On a torch without that function the check
imports yunchang in a separate process and goes by the result, not by a version: a
yunchang that no longer asks for the function passes, and so does one that you have
patched to load, but no render of this release has been checked on torch 2.16. A Worker
keeps a clear answer until it is restarted, so a change to torch or yunchang counts there
only after the restart in the Fix. A `yunchang` row that warns with `unobserved` got no
answer from that Python, or yunchang failed there for another reason; Worker setup goes
on in that case. One that warns that no yunchang is installed names a Python without a
package that xFuser's attention needs.

**Fix:** while no render runs, install torch 2.15.0 with the Python that the message
names, on the driver and on every Worker host:

```bash
"$COMFY_PYTHON" -m pip install torch==2.15.0 torchvision==0.29.2 torchaudio==2.11.1 --index-url https://download.pytorch.org/whl/cu132
```

A package that was built against torch 2.16, such as sageattention, has to be built
again ([#89](#89-doctors-sageattention-row-fails-its-kernel-probe-or-counts-fallbacks)).
Then finish or stop every other render on these Workers, run `dgxm restart`, restart
ComfyUI, and run `dgxm doctor`: its `yunchang` rows name torch 2.15.0.

## 164. Generate Text fails with "Writable weights require prefetch"

**Symptom:** Generate Text with a Qwen3.5 text model stops with `!!! Exception during
processing !!! Writable weights require prefetch`, and the traceback ends in
`comfy/ops.py` with `AssertionError: Writable weights require prefetch`. The p-h3-image
template ends there without a picture, because it runs its prompt upsampler that way as
shipped. It happens on ComfyUI 0.48.0 and later when ComfyUI was started with
`--disable-async-offload`, as `scripts/comfy-driver.sh` and the unit in
[STUDIO](STUDIO.md) start it, or with `--deterministic`.

**Cause:** since 0.48.0 ComfyUI can move the cache of such a text model out of GPU memory
and back. It makes the cache ready in the queue that loads the next layer ahead of time,
and with either option it builds no queue. The error is ComfyUI's own and comes without
this pack too. From 1.5.0 on the driver makes the cache ready itself, with ComfyUI's own
calls, and the ComfyUI log says so once: `text generation: ComfyUI builds no queue for the
text model's cache, so this pack makes it ready layer by layer`. So the error means one of
three things. The driver runs an older dgx-monarch. Or this ComfyUI has changed those
calls: then the log of its start holds a warning that begins with `text generation:`. Or
this ComfyUI is newer and opens such a cache in a place that this pack does not know: then
dgx-monarch is 1.5.0 or later and the log holds no such warning.

**Fix:** if dgx-monarch on the driver is older than 1.5.0, update it and restart ComfyUI.
In the other two cases, or until you can update, render without the text model: set the
If/Else switch behind Generate Text to false ([MODELS](MODELS.md#model-p-h3-image) says
what to keep in the box then).
