# DGX Monarch Studio

Studio is an optional Svelte interface served by a separate Python companion.
The companion uses the existing ComfyUI queue and Monarch nodes. It does not
load models, own a mesh, schedule GPU work, or change ComfyUI source. The CLI,
TUI and ComfyUI panel remain available independently.

ComfyUI is the only backend Studio has. The project is also building its own
engine, which will run without ComfyUI and become a second backend for Studio
([design](DESIGN.md#12-the-projects-own-engine)). It is under construction and
not in any release, so every render in this guide runs in ComfyUI, and nothing
changes for your ComfyUI jobs today. Studio itself also starts without ComfyUI
([When the driver is not running](#when-the-driver-is-not-running)).

From v1.5 on, Studio is a supported interface of DGX Monarch, beside the CLI,
the TUI and the ComfyUI panel. It has shipped with DGX Monarch since v1.3.0,
and this guide describes it as it stands in this tree. The full agreed product
contract is [STUDIO_SPEC.md](STUDIO_SPEC.md), written against v1.2.0; the
[acceptance record](STUDIO_ACCEPTANCE.md) identifies incomplete features and
unperformed checks. An inventory row is evidence of source coverage, not proof
of a working Studio operation.
The [measurement record](STUDIO_PERFORMANCE.md) separates packaged asset sizes
from unperformed host and browser performance acceptance.

The [interface QA record](STUDIO_INTERFACE_QA.md) distinguishes control-source
inspection from browser checks, including phone and tablet viewport layouts.
Physical-device and comprehensive accessibility acceptance remain open.

## Install and start

Follow [the existing installation procedure](INSTALL.md) with the `studio`
extra added to the selected source installation. It adds `aiohttp` and Pillow; the
normal Torch, Monarch and xFuser constraints still apply. Node is needed only
when rebuilding the frontend, not when installing or running a built checkout,
wheel or source archive.

```sh
dgxm-studio --check
```

`dgxm-studio --check` compares every packaged Studio file with its recorded
SHA-256 and reports whether the studio extra is installed; it needs neither the
extra nor a driver.

Tell Studio once where ComfyUI listens, in the `[studio]` table of
cluster.toml, then start it on the computer that runs ComfyUI:

```toml
[studio]
driver = "http://127.0.0.1:8188"
```

```sh
dgxm studio
```

`dgxm studio` reads the `[studio]` table of the cluster.toml that `dgxm` uses,
starts the companion and signs your browser in: when this computer has a
display it sends the browser a sign-in page, and otherwise it prints a sign-in
link. The first start needs the driver address, from `[studio] driver` or
`--driver`; Studio keeps its records for the first driver address it uses, so
use the address your ComfyUI listens on.
[Configure Studio in cluster.toml](#configure-studio-in-clustertoml) lists the
keys. `dgxm studio` runs the same companion as `dgxm-studio`, with explicit
flags. `dgxm-studio` itself stays available for another port, an IPv6 bind or
a `--token-file`, and takes its driver from `--driver`.

When standard output is a terminal, the companion prints the owner token there,
and prints the sign-in link `http://127.0.0.1:<port>/#token=<token>` on a line
of its own only when it did not send the sign-in page to a browser. Otherwise,
for example when output goes to a file, a pipe or a service journal, it writes
the token to `owner-token` and the sign-in page to `sign-in.html` (both mode
0600) in the state directory and prints only their paths. The companion removes
both files when it exits. While it runs, `dgxm studio open` turns them into a
link. `--token-file /absolute/path`, a `dgxm-studio` option, writes the token
to another file instead, whose directory must belong to you with mode 0700. It
replaces a file already at that path only when the state directory records that
the companion wrote it there; a file that another program puts at the path
while the companion writes is kept, and the start is refused. At exit it
removes the file only while it is still the file its own run wrote and still
holds that run's token.
Treat the token as a local password. It changes on each launch, and it can land
in terminal scrollback, the token file and the browser's session storage. The
sign-in link holds the token, and the browser keeps it in its history; treat it
like a password. A Studio started with `--allow-management` never makes a link:
paste its token into the form.

The companion starts a browser only on a terminal with a display, outside an
SSH session and outside tmux or screen, and only when the desktop opens `.html`
files and `http` links with the same program. It hands that browser the path of
`sign-in.html`, never the token, and prints
`Sent the sign-in page to your web browser.` Inside tmux or screen, or in an
SSH session, nothing opens: click or paste the printed link. On a desktop where
`.html` files open in another program than the web browser, nothing opens
either, and the companion prints the `xdg-mime default` line that fixes it.
`--no-open` prints the link and never starts a browser.

Studio binds only to a loopback IP, verifies Host and Origin, requires bearer
authentication for every API request and disables cross-origin access. It does
not open a public port or configure a reverse proxy. It installs a service only
when you run `dgxm studio up`, and that service is one user unit for the
companion itself ([Keep Studio running](#keep-studio-running)). The Host
check accepts only the literal bind address and port, so `localhost` is refused.
For a remote browser, the one working shape is an SSH tunnel to the same port,
`ssh -L 127.0.0.1:<port>:127.0.0.1:<port> <host>`, browsed at `http://127.0.0.1:<port>`.
`dgxm studio tunnel <host>` prints that line and the address to browse
([Reach Studio from another computer](#reach-studio-from-another-computer)).
TLS termination, Host rewriting and a different local port are not supported;
the companion refuses their Host or Origin. ComfyUI itself must stay on a
trusted local connection or behind HTTPS with a valid server certificate. The
companion sends no credentials to the driver, so a front end that requires
client credentials refuses it.
Each state directory is bound to one canonical driver origin. A different
driver requires a separate `--state-dir`; this prevents old artifact names from
being served by an unrelated driver. Existing unbound draft databases adopt the
selected origin on their first upgraded start, so use their original driver.
`[studio] driver` must already be in that canonical form and must name this
computer, and a typed `dgxm studio --driver` must be canonical too, so the
string you write is the one Studio binds its records to. When a launch asks for
another driver than the one the state directory is bound to, the companion
refuses and prints two more lines: the origin the directory is bound to and the
one the launch asked for, then an `mv` command that moves the old records aside
under a name that does not exist yet, so the next start makes a fresh state
directory. To keep the old records, export the library from the old directory
and import the export into the new one.

Pass an existing `--config /absolute/path/cluster.toml` to use the supported
cluster reporting actions; a relative `--config` resolves against the launch
directory at startup. `dgxm studio` passes the cluster.toml that `dgxm` itself
finds, made absolute, prints its path, and says when it came from the working
directory. `dgxm studio --config PATH` works too. Management actions additionally require
`--allow-management` and an explicit review/apply confirmation in the browser.
Without the flag only these read-only actions run: version, status, doctor, reap
preview, gate inspect, gate repair preview, top replay, diagnostics and
diagnostics capabilities. A diagnostics request that names an output path writes
a file, so it counts as a management action.

Without `--allow-management`, the owner token controls jobs, outputs, saved
records and the read-only actions above. With it, setup and init run a browser-supplied interpreter on every
host, and with `--driver-service` too, update runs the checkout that the bound
ComfyUI imports, so the token is code execution as
the worker account on every host;
[THREAT_MODEL.md](THREAT_MODEL.md#browser-to-studio-companion) records its scope
and where it can land. Browser JSON never becomes command text. Read the exact
operation description before applying it. Worker lifecycle, client-owned actor
recycle, stock driver `/free`, and ComfyUI driver lifecycle are separate
actions. Backend idle, consent, refusal and recovery rules remain authoritative.

Studio runs each management command with `python -P -s -B`, so a dgx_monarch
directory in the launch directory cannot replace the installed package, and it
records the version the command itself printed. A doctor repair receipt path
must be absolute. An exit code of 75 (an unanswered critical probe) records
unknown, not failed. A 4xx refusal from the driver's consent or recycle route
records failed with the driver's short reason; a 5xx or a lost response records
unknown. A reset that the driver answers with `no_live_mesh` or `poisoned` is over
and did not succeed, so it records failed with the driver's words. An Identity Gate
run goes on when the driver misses a poll, and records unknown when the driver
answers that it no longer holds the prompt, as after a restart, or when nothing
listens at the driver's port any more. A driver start, stop or restart refused by the check of the unit just
before the command, for example because the unit changed after the review,
records failed with the reason. Once the command was sent, a result Studio
cannot confirm records unknown. Studio waits up to 280 seconds for those two
routes, 20 seconds past the 260 seconds the driver allows an attached-mesh
reset, so a slow reset that succeeds records its receipt; other driver requests
wait 20 seconds. Consent apply reads the driver's pending consent requests at
review. Leave key and id empty to list them; with one pending request the
review selects it. Studio offers accept only; dismiss, revoke and the automatic
rescue setting stay in the ComfyUI panel. The driver's waiver ledger records a
Studio accept with `consent_source` set to `studio`, where a panel click
records `panel`. A Sol install or Sol smoke review without `idle_maintenance`
on is refused before it reaches a host. A Sol install review with no plan token
reuses the staging of a live review of the same plan. Each review first
removes, on every host, staging that only expired or replaced Studio reviews
used, or a review whose apply was refused before it changed a host; staging any
other apply used and staging for a token you supplied stay. Staging sits under
the SSH user's home on each host, so a review removes it after the interpreter,
a
Worker address or the host order changed. Staging made on other machines,
another host's SSH name or user, is left alone and listed as `other_hosts`,
never as removed: only those machines hold it, and a review that reaches them
again removes it. A gate operation's `timeout_s` is at most 86400 seconds, so a
gate run that hangs frees Studio's locks within a day, and a reap's `grace_s`
is at most 86400 seconds. The status operation's report keeps the
`fp8_matrix_mult` setting and its source, as `dgxm status --json` prints them.
Gate inspect and gate repair preview list at most 4,096 rows, the newest ones,
and `omitted_rows` counts the older ones left out. An uninstall review that
cannot be applied says which hosts, by their place in cluster.toml, did not
answer or hold a Worker unit that dgxm does not manage; the companion's own
output names each cause. A setup with verify on runs the cluster smoke in a
process of its own for at most 600 seconds and keeps its result under `smoke`,
so the companion never becomes a client of the Workers and a failed attach does
not hold back the next setup.

An action refused by a check just before it acts records failed with the reason
under `refusal`, and nothing was changed: the unit, the configuration, the plan
or the companion's authority changed after the review, a file the check reads
is gone or cannot be used, or another `dgxm` command holds the configuration's
lock. Review it again. Guided setup takes that lock and looks at the hosts once
more itself; when one of these two refuses, the receipt names the reason under
`failure`, as `config_lock_unavailable` or `live_readiness_changed`, and
nothing was changed either. Once an action began, a result Studio cannot
confirm records unknown, with the cause it knows under `reason`. A command
without a report of its own, such as a Worker start, a reap or a doctor repair,
leaves the last 200 lines it printed under `output`, cleaned of addresses and
paths; `complete` says whether they are all of them. A host whose name the
cleaning would redact, such as `spark-b`, is named there by its place in
cluster.toml, counted from 1. Status and doctor leave their error lines there
when no report came.

The optional `--driver-service` setting names an already installed owner-managed
ComfyUI systemd user unit. It neither installs a unit nor grants permissions.
`[studio] driver_service` passes it, and also orders the Studio unit after
that driver unit ([Start Studio with the driver](#start-studio-with-the-driver)).
The companion refuses unrecognized driver ownership and does not interpret
Worker-service controls as driver controls. The selected unit must serve the
`--driver` origin: Studio reads its ComfyUI `--listen`, `--port` and TLS options
(ComfyUI's default is 127.0.0.1 port 8188) and refuses a unit that serves
another address, port or scheme. A wildcard listen address matches only a
loopback or local origin. Management controls expose typed review plans and
retained receipts.

Update needs both `--config` and `--driver-service`, so in Studio it needs
ComfyUI to run from an existing systemd user unit rather than the foreground
launcher; `dgxm update` on the command line has no such requirement. Without
either setting, Studio lists update as unavailable and names the missing one. It
refuses a checkout other than the one the driver unit's ComfyUI imports, the
target of its `custom_nodes/dgx-monarch`, and refuses when the companion's own
dgx_monarch source differs from that checkout. The default verified mode runs
the existing verified transaction. Legacy mode runs the original in-place
update, and its review first refuses a cluster whose Workers run from release
slots. Both modes run in a frozen controller with the driver unit's interpreter.
Before stopping a running driver unit, Studio checks ComfyUI's queue and
checks it again after verifying the service identity. A running or queued
prompt or an unreadable queue stops the update and leaves ComfyUI running.
For a `localhost` origin both checks use the same loopback address served
by the unit, preferring IPv4 when the unit serves both families. The HTTP
host and TLS name stay `localhost`. A listener specified only by name
does not establish an address family, so Studio refuses the automatic
stop. Manual controls are unchanged.
Pause submissions from all clients during the update because ComfyUI can
still accept a prompt between the final queue snapshot and the stop.
Studio starts the driver again only after a successful update or a backend
refusal before changing the checkout, packages or Workers. In both cases
the stopped driver identity must still match. A legacy fetch can move
remote-tracking refs before the backend refuses a changed target.
For any other update outcome, Studio leaves the driver stopped and keeps
the controller and the backend's reason for recovery.
A receipt path is checked at review, again before the driver stops
and once more in the controller, and a path that is taken or cannot be written
refuses before any change. A path taken after those checks never changes the
outcome: the update reads as it ended, the driver starts again as above, and
the operation record keeps the receipt and says, under `receipt_publication`,
whether the file was written, was not, or cannot be told. The record shows,
whole and apart from the update's message, the sentence that
says which release each host runs after an update that stopped short. Another
`dgxm update` that holds the checkout's update lock is a refusal before any
change.

The generated inventory maps all 126 CLI command and option rows. 101 map to
typed actions, parameters, selectors, launch context or presentation behavior.
The 25 rows of `dgxm studio` start, stop, open or reach the companion itself;
the inventory waives them with that reason.
Diagnostics capture and capabilities, last-gate inspection, reap grace,
Worker synchronization choices and recording/replay controls have explicit
mappings. Inventory validation rejects missing mappings and mismatched
advertised defaults or choices. Panel handlers and TUI bindings meet the same
closed check: each maps to a Studio operation, route or equivalent control, or
carries a written waiver. Node schema and node input rows record source
coverage only, because Studio reads them from the driver's live object_info. Live availability still depends on the
selected configuration, permissions and backend guards.

## Configure Studio in cluster.toml

`dgxm studio` reads an optional `[studio]` table from the cluster.toml that
every `dgxm` command uses: `--config` (before or after the word `studio`),
else `$DGXM_CLUSTER_TOML`, else `./cluster.toml`, else
`~/.config/dgx-monarch/cluster.toml`. It never probes ports or looks for a
driver. Before anything else it prints the file and where the driver origin
came from:

```text
Config: /home/user/.config/dgx-monarch/cluster.toml
Driver: http://127.0.0.1:8188 (from [studio] driver)
```

A file found in the working directory reads
`Config: /home/user/work/cluster.toml (from the working directory)`, and a
typed `--driver` reads `(from --driver)`.

```toml
[studio]
driver = "http://127.0.0.1:8188"
port = 8220
driver_service = "comfyui-driver.service"
driver_command = "bash /home/user/start-comfyui.sh"
```

| Key | Default | Meaning and rule |
|---|---|---|
| `driver` | none | The ComfyUI driver origin on this computer. An `http` or `https` origin with a host and nothing else: no user, password, path (not even `/`), query, fragment or `%`. The host is a `127.0.0.0/8` address, `[::1]` or `localhost`; a listen address such as `0.0.0.0` is refused. It must already be in canonical form (lowercase host, no default port), and a refusal names the canonical spelling. |
| `port` | `8220` | Studio's own loopback port, 1024 to 65535. The SSH tunnel forwards this port. |
| `driver_service` | none | A ComfyUI systemd user unit that the Studio unit starts first ([Start Studio with the driver](#start-studio-with-the-driver)). It must name a `.service` unit, not the Worker unit `dgxm-worker.service` and not `dgxm-studio.service`; "worker" elsewhere in a name you chose is fine. |
| `driver_command` | none | Text the Driver not running panel shows as the command that starts your driver ([When the driver is not running](#when-the-driver-is-not-running)). 1 to 512 printable ASCII characters. Studio never runs it, and every token holder can read it, so it must hold no secret. |

Prefer `127.0.0.1` to `localhost`; they are different origins to Studio. A
driver on another computer needs a typed `dgxm studio --driver <origin>` or
`dgxm-studio --driver`: a cluster.toml can be picked up from the working
directory, so a file may not send Studio's prompts and uploads to another
computer. There is no key for management, the state directory, the bind host or
a token file. Management stays the typed `--allow-management` flag, and the
bind host is always `127.0.0.1`.

Only `dgxm studio` commands check the table. Every other reader, the driver's
nodes and the Workers included, admits it and ignores its contents, so a typo
there never stops a render. A broken table exits 2 with a message that names
the file and the key; [CLUSTER.md](CLUSTER.md#studio-optional) lists the same
rules.

Studio reads cluster.toml only when it is a regular file you own that no other
account can write; a group counts as yours when it is your primary group, has
your account's name and lists nobody else. `dgxm studio`
and `dgxm-studio --config` refuse to start on a file that they can open and
that breaks this rule, and on a symbolic link, with or without
`--allow-management`. When another account gains write access while Studio
runs, every operation that reads the file stays unavailable, with that reason,
until you correct its mode. `doctor.repair` waits too, because it runs Doctor
on the file's hosts once it has corrected the mode: check what the file says,
then run `chmod 600` on it. `dgxm studio up` takes no file from the working
directory: a service outlives the shell that chose it, so pass `--config` with
the path to use such a file. A cluster.toml without `[[hosts]]` still gives
Studio its table; cluster actions then stay unavailable, and Studio says so.

The first start on a fresh state directory needs `[studio] driver` or
`--driver`. Studio refuses to guess, because it keeps its records for the first
driver address it uses. A state directory already bound to
`http://127.0.0.1:8188`, the `dgxm-studio --driver` default, keeps starting
without one. A new driver address needs fresh records: Studio then refuses the
start and prints the `mv` command that sets the old records aside, and an export
of the library from the old directory carries them into the new one
([Install and start](#install-and-start)).

Adding the table has three consequences:

1. Deploy order. Releases before 1.3.0 refuse a cluster.toml that holds
   `[studio]`, in every reader: the CLI, the driver's Init node, mesh setup,
   service observations, the TUI and Studio's management actions. Add the
   table only after every checkout that reads the file runs 1.3.0 or newer and
   the driver has restarted on it, and when no render runs.
2. A byte edit retires the fleet. In cluster mode the Init node fingerprints
   the file's bytes on every Queue, and any byte change, a comment included,
   retires the old fleet before attaching a replacement. Edit `[studio]` when
   no render runs.
3. A rewrite keeps the table, but not the comments in it. `dgxm setup --apply`,
   `dgxm init` and Studio's init action carry `[studio]` into the new file, show
   the difference before they write, and name a table that cannot be kept
   ([CLUSTER](CLUSTER.md#re-running-setup)). An installed Studio service
   keeps the values it was written with, and `dgxm studio open` names the
   fields that differ.

## Keep Studio running

`dgxm studio up` installs `dgxm-studio.service`, a systemd user unit that runs
the companion with the settings of the `[studio]` table, enables it, and starts
or restarts it. Run it from the environment and with the config you want the
service to use:

```sh
dgxm studio up
```

On a terminal it prints:

```text
Config: /home/user/.config/dgx-monarch/cluster.toml
Driver: http://127.0.0.1:8188 (from [studio] driver)
Interpreter: /home/user/monarch-env/bin/python
Source: /home/user/projects/dgx-monarch/src
Wrote /home/user/.config/systemd/user/dgxm-studio.service (starts with comfyui-driver.service)
Started dgxm-studio.service on http://127.0.0.1:8220.
Also started comfyui-driver.service: the Studio service wants it.
Sign-in link:
  http://127.0.0.1:8220/#token=<token>
Run dgxm studio or dgxm studio open to open it in a browser.
```

`Wrote` reads `Unchanged` when the unit already holds the same text. `up` never
starts a browser, and without a terminal it prints the token file's path in
place of the link. Nothing is written until every check has passed: the config,
the interpreter and source paths, the state directory's driver binding, a
preflight run of the exact service command with `--check`, the driver unit, the
unit path and its drop-ins, a companion already running on the state
directory, and the port. `up` then waits up to 30 seconds for the service to
write its token file and sign-in page. A start that fails prints the service's
journal lines and leaves the unit installed and enabled.

The other actions:

- `dgxm studio` while the service runs acts as `dgxm studio open`. It refuses
  `--driver`, `--state-dir` and `--allow-management` then, because they would
  not reach the service.
- `dgxm studio open` prints the sign-in link of the running Studio and opens it
  when this session has a display. While the service is starting it waits up to
  30 seconds for a sign-in page newer than the service's start. When the state
  directory is on a file server whose clock is behind this host's, `up`, `open`
  and `token --rotate` allow for the difference.
- `dgxm studio token` prints where the token file is. `--value` also prints the
  token itself, on a terminal only. `--rotate` restarts the service for a new
  token; tabs signed in with the old one need the new link.
- `dgxm studio down` stops, disables and removes the unit and leaves Studio's
  records in the state directory; `dgxm studio up` starts it again. It never
  stops the driver unit.

`up` always restarts the service, so every `up` issues a new token. Run
`dgxm studio up` after `dgxm update`, which does not restart Studio. A
long-running service imports some modules on first use, so after an update
replaces the code on disk it can mix old and new code until it restarts.
`dgxm studio open` says when the code on disk changed after the service
started, and names the settings that differ from what `up` would write now.

The unit text, with `driver_service` set and without management:

```ini
# dgxm-managed-studio-unit-v1
# dgxm-studio-state=/home/user/.local/state/dgx-monarch/studio
# dgxm-studio-port=8220
# dgxm-studio-driver=http://127.0.0.1:8188
# dgxm-studio-config=/home/user/.config/dgx-monarch/cluster.toml
# dgxm-studio-driver-service=comfyui-driver.service
# dgxm-studio-management=no
# dgxm-studio-interpreter=/home/user/monarch-env/bin/python
# dgxm-studio-pythonpath=/home/user/projects/dgx-monarch/src:/home/user/monarch-env/lib/python3.12/site-packages
# dgxm-studio-source=<64 hex characters>
[Unit]
Description=DGX Monarch Studio companion
Documentation=https://github.com/Deen-Media/dgx-monarch/blob/main/docs/STUDIO.md#keep-studio-running
Wants=comfyui-driver.service
After=comfyui-driver.service
StartLimitIntervalSec=60
StartLimitBurst=5

[Service]
UnsetEnvironment=PYTHONHOME PYTHONUSERBASE PYTHONSTARTUP PYTHONINSPECT PYTHONWARNINGS LD_ASSUME_KERNEL LD_AUDIT LD_BIND_NOT LD_BIND_NOW LD_DEBUG LD_DEBUG_OUTPUT LD_DYNAMIC_WEAK LD_HWCAP_MASK LD_LIBRARY_PATH LD_ORIGIN_PATH LD_POINTER_GUARD LD_PREFER_MAP_32BIT_EXEC LD_PRELOAD LD_PROFILE LD_PROFILE_OUTPUT LD_SHOW_AUXV LD_TRACE_LOADED_OBJECTS LD_TRACE_PRELINKING LD_USE_LOAD_BIAS LD_VERBOSE LD_WARN GLIBC_TUNABLES GCONV_PATH LOCPATH NLSPATH
WorkingDirectory=/
ExecStart="/usr/bin/env" "-i" "HOME=%h" "USER=%u" "LOGNAME=%u" "XDG_RUNTIME_DIR=%t" "PATH=/usr/bin:/bin" "LANG=C.UTF-8" "PYTHONPATH=/home/user/projects/dgx-monarch/src:/home/user/monarch-env/lib/python3.12/site-packages" "PYTHONNOUSERSITE=1" "PYTHONSAFEPATH=1" "PYTHONDONTWRITEBYTECODE=1" "PYTHONPYCACHEPREFIX=/proc/self/fd/2147483647" "/home/user/monarch-env/bin/python" "-S" "-P" "-s" "-B" "-m" "dgx_monarch.studio" "--host" "127.0.0.1" "--port" "8220" "--driver" "http://127.0.0.1:8188" "--state-dir" "/home/user/.local/state/dgx-monarch/studio" "--config" "/home/user/.config/dgx-monarch/cluster.toml" "--driver-service" "comfyui-driver.service" "--no-open"
UMask=0077
NoNewPrivileges=yes
Restart=on-failure
RestartSec=3
KillMode=control-group
SendSIGKILL=yes
TimeoutStopSec=75

[Install]
WantedBy=default.target
```

Line by line:

- The first line marks a unit dgxm wrote. `up` and `down` refuse any other file
  at that path and a symbolic link. `up` also refuses any file in a
  `dgxm-studio.service.d` or `dgxm-.service.d` drop-in directory; `down` removes
  the unit all the same and names the files it left there. After the reload, `up` reads back where
  systemd loaded the unit from and refuses a unit that systemd loads from
  another file or with a drop-in from a directory this account or the
  administrator writes; a vendor drop-in under `/usr/lib/systemd/user` only
  prints a note.
- The `# dgxm-studio-` lines record the settings; systemd ignores them. `open`,
  `token` and `tunnel` read the state directory and port from them, and `open`
  compares them with what `up` would write now. `# dgxm-studio-source=` is a
  digest of the dgx_monarch source the service imports.
- `Wants=` and `After=` appear only with `[studio] driver_service`.
- `StartLimitIntervalSec=60` and `StartLimitBurst=5` stop a restart loop after
  five failed starts in a minute; `up` clears a tripped limit with
  `systemctl --user reset-failed` before it restarts the unit.
- `UnsetEnvironment=` and `/usr/bin/env -i` empty the environment, as in the
  hardened Worker unit. The service gets no `DISPLAY`, so it never starts a
  browser, and no `XDG_STATE_HOME`, `DGXM_CLUSTER_TOML` or value that
  `systemctl --user set-environment` placed in the user manager.
  `XDG_RUNTIME_DIR=%t` lets the companion reach the user manager for
  `--driver-service`.
- `PYTHONPATH` names the source and dependency directories of the `dgxm` that
  ran `up`, so the service imports the same checkout as that `dgxm`. On an
  editable install that is the checkout the driver imports, which Studio update
  requires. `up` refuses while `PYTHONPATH` is set in its own environment, so a
  service started at boot never runs a worktree by accident, and it refuses an
  interpreter, source or dependency path that another account can change. A
  group-writable entry that carries a POSIX access list counts as one another
  account can change.
- `WorkingDirectory=/` matches the preflight run of the service command.
  `NoNewPrivileges=yes` and `UMask=0077` need no privilege.
- `KillMode=control-group` ends every process the companion started when the
  service stops. `TimeoutStopSec=75` exceeds aiohttp's 60-second graceful
  shutdown, so a normal stop removes the token file and the sign-in page.
- Every companion flag is explicit and absolute. `--no-open` is always there;
  `--allow-management` appears only after `dgxm studio up --allow-management`.
  The unit holds no token.

Linger. Without linger the service runs only while you are logged in: it starts
at your first login and stops when your last session ends, and `up` prints a
note. To keep it running from boot, run `sudo loginctl enable-linger $USER`.

Journal. The unit's output goes to the user journal: at each start the plain
address, the token file path and the sign-in page path, plus any startup
refusal. The token, the link and the content of `sign-in.html` never reach it.
`journalctl --user -u dgxm-studio.service -n 20` shows the latest lines.

Lock and busy check. `up`, `down` and `token --rotate` take a lock against
each other, `studio-unit.lock` in the dgx-monarch folder of the config home
the unit lives under (`~/.config/dgx-monarch/studio-unit.lock`), so two shells
with different state homes still take turns. It is a regular file opened for
writing, as flock needs on an NFS home, and a lock that cannot be taken is a
refusal that names the file and the cause. Before
they stop or restart the service, they take `operations.lock` in its state
directory, which the companion holds for each review it prepares and each
operation it runs, from the moment it accepts one until it settles. While a
review or operation holds it they refuse; once they hold it, the companion
refuses new reviews and operations with `operation_unavailable` until the
restart or stop has finished. They create both lock files when they are
missing, and a command that ends for any reason releases both locks. A
group-writable unit or lock folder counts as safe only when its group is your
own by that same rule, as everywhere else in Studio. They also read the service's control group and
refuse while any process other than the companion runs there, such as an
update controller, a management command or a status report, and print one
line per process. Wait for it to finish, or stop the service yourself with
`systemctl --user stop dgxm-studio.service`. `down` removes the unit file only
after systemd reports the service stopped; when the stop fails it keeps the
file and says so.

A stop from outside dgxm, such as `systemctl --user stop`, a logout without
linger or a shutdown, ends any management command the companion started, and
so does a crash of the companion. systemd then stops the unit's whole control
group, which ends a Studio update's controller. After a crash systemd restarts
Studio three seconds later (`Restart=on-failure`), and `Wants=` starts the
driver unit again, possibly on a checkout whose update was cut off. After
`systemctl --user stop` Studio stays stopped until you start it or until your
next login or boot. After a logout without linger or a shutdown it starts again
at the next login or boot, and `Wants=` starts the driver unit with it. Studio
records the interrupted operation as unknown; check the checkout and the
cluster before you render again.

Run `dgxm studio down` before `dgxm uninstall`; uninstall refuses while the
unit is installed. The page's own uninstall operation, under
`--allow-management`, makes no such check and leaves the Studio unit in place.

`dgxm studio up --allow-management` writes `--allow-management` into the unit.
Its token is then code execution as the worker account on every host for the
life of the service, and the token file is a standing credential until the
service restarts. Such a service never signs in by link: `up`, `open` and
`token --value` print the token on a terminal, and the page takes it only
through its form. Running `up` again without the flag removes it, and `up`
says so.

A foreground `dgxm studio --state-dir /absolute/path` is invisible to `open`,
`token` and `tunnel`, which read the unit's state directory or the default
one. On a terminal it prints its own link or token.

## Reach Studio from another computer

The companion listens on `127.0.0.1` only, and its Host check accepts only the
literal `127.0.0.1:<port>` it bound. A browser on another computer reaches it
through an SSH local forward of the same port to the same address. The first
time, from a laptop:

1. On the laptop, open an SSH session with the forward:
   `ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:8220:127.0.0.1:8220 user@studio-host`.
2. In that session, run `dgxm studio`, or nothing new when the service already
   runs: `dgxm studio` then acts as `dgxm studio open`. The session is an SSH
   session, so Studio prints the sign-in link and the line to run on the
   laptop, which is harmless when the forward already exists.
3. Click or paste the link in the laptop's browser. It loads
   `http://127.0.0.1:8220/` through the forward, takes the token from the link
   and connects. Pasted over an open Studio page, the link signs that page in
   without a reload, so the draft, a chosen image and a painted mask stay.

`dgxm studio tunnel [HOST]` prints that line. Run inside the SSH session on the
Studio host, it fills in the address you connected to and the running Studio's
port, and prints the sign-in link:

```text
Port: 8220 (from the running Studio)
On the computer with the browser, run:
  ssh -o ExitOnForwardFailure=yes -L 127.0.0.1:8220:127.0.0.1:8220 user@192.0.2.10
If you reach this host another way, add -L 127.0.0.1:8220:127.0.0.1:8220 to the ssh command you use, or set a local forward in your SSH app that listens on 127.0.0.1 port 8220 and goes to 127.0.0.1:8220.
Then browse: http://127.0.0.1:8220/
Sign in with this link in that browser:
  http://127.0.0.1:8220/#token=<token>
Keep 127.0.0.1 and the same port on both ends; Studio refuses localhost and any other port.
If ssh says "Address already in use" or "Could not request local forwarding", another program on that computer holds the port: close the session if it opened, free the port, and do not open the sign-in link until the tunnel works, because a page served on that port would read the token from the link.
```

With a named host, on another computer, without a terminal, with `--run`, or
when no Studio runs, the two sign-in lines become one that points at `dgxm
studio open` in an SSH session on the Studio host; for a management service it
points at `dgxm studio token --value`. A Studio that you started in a terminal
over SSH leaves no sign-in page that this command can read. It then prints the
port of the config, or the default, and says that only that terminal shows the
Studio's own port and its sign-in link or token: if that port is another one,
run the command again with `--port`. `Then browse:` and the
"another way" line always print: a jump host, a router port forward, a stale
SSH session variable in an old tmux pane or a phone SSH app can make the
derived line wrong.

- `HOST` is a name, an SSH config alias, an IP address or `user@host`. Spaces,
  shell characters, an IPv6 zone (`%`) and a leading `-` are refused, so the
  printed line is safe to paste into a shell. With a named host, `tunnel`
  never reads this computer's Studio state, so it can run on the browser
  computer too.
- The port comes from `--port`, then from the running Studio (only for the host
  read from the SSH session), then from `[studio] port`, then 8220. Each source
  is named on the `Port:` line.
- `--run` runs the ssh command itself, with no shell, after it prints the
  other lines, except `On the computer with the browser, run:`, to standard
  error, and never prints a link. It needs `ssh` on `PATH`
  and dgx-monarch on the browser computer, such as a Linux laptop or a second
  Spark; most laptops paste the printed line. Its exit code is ssh's, and
  Ctrl+C closes the tunnel.
- The printed command has no `-N`, so the same session gives a shell on the
  Studio host, where `dgxm studio open` prints the link.

The printed command names `127.0.0.1` as the address the forward listens on
and carries `-o ExitOnForwardFailure=yes`: when another program on the browser
computer already holds that port, ssh prints `Address already in use` and
`Could not request local forwarding` and exits instead of opening the session
without the forward. A forward written without that address, as in many ssh
commands and SSH apps set up another way, listens on both `127.0.0.1` and
`::1`, opens the session when either one is free, and prints only the
`Address already in use` line; the last line of the output is for that case.
A page served on that port then reads the token from the link, so do not open
the link after either message; free the port and connect again. The token crosses the SSH connection inside the terminal
session and lands in the laptop terminal's scrollback and the laptop browser,
its history included.

Out of scope: a `--trusted-origin` list, Tailscale Serve and a LAN bind. Studio
sets none of them up, and a different local port or `localhost` in the address
bar fails the Host check.

## Start Studio with the driver

With `[studio] driver_service`, the Studio unit declares `Wants=` and `After=`
on that ComfyUI user unit. Starting Studio, at boot with linger or through
`up` or `--rotate`, then starts the driver first, and `http://127.0.0.1:8220`,
opened with `dgxm studio`, is the one address you need. With linger, the
enabled Studio unit pulls the driver in at boot even when the driver unit is
not enabled itself. The driver unit's file is never edited, and there is no
`Requires=`, `BindsTo=` or `PartOf=`: stopping the driver leaves Studio
running with the Driver not running panel, and `dgxm studio down` never stops
the driver. A restart of Studio starts a stopped driver unit again, so a driver
you stopped to free memory comes back; `up` and `--rotate` then print
`Also started <unit>: the Studio service wants it.`

Studio's driver controls and Studio update accept a driver unit that runs an
absolute Python and an absolute ComfyUI `main.py` directly, with no
`ExecStartPre` or other extra commands, no `EnvironmentFile=`,
`KillMode=control-group` (systemd's default) or `mixed`, no dependency on another `.service` in either direction
(another service's `PartOf=`, `BindsTo=`, `Requires=`, `Requisite=`,
`Upholds=` or `Conflicts=` naming the driver refuses too; the Studio unit's
own `Wants=` does not), no socket, timer or path unit that triggers it and no
unit whose `OnFailure=` or `OnSuccess=` names it (either would start the
driver again after a stop), and a name other than `dgxm-worker.service` or
`dgxm-studio.service`. Its file and its
drop-ins must sit in `~/.config/systemd/user` (or under an absolute
`XDG_CONFIG_HOME` that the Studio process itself sees), except a drop-in the
distribution ships under `/usr/lib/systemd/user` or
`/usr/local/lib/systemd/user`, which the review records like the unit file.
The unit file, its drop-ins and the ComfyUI source files Studio reads
must be regular files you own (root may own a distribution's drop-in), and the
interpreter yours or root's; another account may write none of them, and a
group-writable one that carries a POSIX access list counts as writable.
No argument of its `ExecStart` may contain a space, such as an output folder
named `my renders`: systemd reports the command without its quotes, so Studio
cannot match it with the running process and refuses the unit while it runs.
This one copies the exports and the arguments of
`scripts/comfy-driver.sh`. Replace `/home/user` and the interpreter with yours:

```ini
# ~/.config/systemd/user/comfyui-driver.service
[Unit]
Description=ComfyUI driver with DGX Monarch

[Service]
WorkingDirectory=/home/user/ComfyUI
Environment=CUDA_CACHE_MAXSIZE=4294967296 CUDA_MODULE_LOADING=LAZY OMP_NUM_THREADS=16 MIMALLOC_PURGE_DELAY=0 MIMALLOC_PURGE_DECOMMITS=0
Environment=TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas DGXM_CLUSTER_TOML=/home/user/.config/dgx-monarch/cluster.toml
UnsetEnvironment=NCCL_P2P_DISABLE NCCL_PROTO
ExecStart=/home/user/monarch-env/bin/python /home/user/ComfyUI/main.py --listen 127.0.0.1 --port 8188 --disable-pinned-memory --disable-async-offload --reserve-vram 2 --bf16-vae --bf16-text-enc --dont-upcast-attention --disable-auto-launch
KillMode=mixed
Restart=on-failure

[Install]
WantedBy=default.target
```

Then add the table, reload the user manager and install Studio:

```toml
[studio]
driver = "http://127.0.0.1:8188"
driver_service = "comfyui-driver.service"
```

```sh
systemctl --user daemon-reload
dgxm studio up
sudo loginctl enable-linger $USER
```

The last command starts both at boot. Once `driver_service` is set, start
ComfyUI only through that unit; a second launch on the same port makes the
unit fail. `up` checks that the unit serves `[studio] driver` before it writes
the Studio unit, and refuses a unit that the user manager does not know.

A unit whose `ExecStart` runs a wrapper script, such as your own launcher,
works for the ordering (`Wants=` and `After=`), for the command the Driver not
running panel shows and for starting Studio. Studio cannot read the address
such a command serves, so `up` prints a note, and Studio's own driver stop,
start and restart, and Studio update, refuse the unit. A unit in the form above
is needed only for those.

## When the driver is not running

While nothing accepts a connection at the driver origin, the connected page
shows a Driver not running panel in place of the yellow notice, and the footer
and Settings read `not running`. The panel names the origin and shows the
command that starts the driver with a Copy button and the place the command
came from. For a driver unit it names both `driver_service` in cluster.toml and
the `--driver-service` option when Studio has a configuration file, since
either can name the unit. It also says that if ComfyUI already runs at another
address, `driver` in the `[studio]` table must name that address, and that the
records belong to the current origin, so a new address needs fresh records
([Install and start](#install-and-start)). Generate and Review settings stay
disabled until the driver answers. Studio checks every few seconds and connects
by itself when the driver answers: the workspace reads the catalog and inspects
the restored draft again, with no click.

The command, first match wins:

1. `[studio] driver_service`: `systemctl --user start <unit>`, with the
   journal command to read if the start fails.
2. `[studio] driver_command` in the companion's `--config`, shown verbatim
   with the config path it came from. Studio reads it when it starts, so restart
   Studio after an edit, and edit cluster.toml when no render runs.
3. The repository launcher, with the Python that runs Studio, when the origin
   is on this computer and a ComfyUI checkout is known: dgx-monarch is
   installed under `<comfy>/custom_nodes` as [INSTALL.md](INSTALL.md)
   describes, or `[cluster] comfy_dir` names the checkout. The command is
   `bash <script> --comfy-dir <comfy> --python <python> --listen 127.0.0.1 --port <port> --no-browser`,
   where `<script>` is that checkout's `scripts/comfy-driver.sh`, plus
   `--cluster-config <config>` when the companion has `--config`. Run it in a
   terminal you keep open.
4. Otherwise the panel asks you to start your driver so it listens at the
   origin, and suggests `driver_command` to show your own command there.

When Studio cannot use the companion's `--config`, for example because it is
not valid TOML, neither 2 nor 3 applies, since the launcher command would pass
that file on; the panel shows the text of 4.

With `--allow-management` and `--driver-service` the panel adds that Operations
can start the driver too. Operations refuses a unit that systemd shows as
failed, and names the commands that show the cause and clear the state; it also
refuses a unit that runs a wrapper script ([Start Studio with the
driver](#start-studio-with-the-driver)). Studio never runs the panel's command:
the page shows it as text, and only a token holder reads it, with any home
paths in it. The catalog and workflow inspection answer HTTP 503 with the code
`driver_not_running`, which Studio uses only for a refused connection; a
timeout or a DNS or TLS failure stays unavailable with `driver_unknown`. The page
disables Generate and Review settings while no driver listens. A job that was
sent just then settles `failed` with `driver_not_running`: its prompt never
reached a driver, so start the driver and use Retry as new job.

## Workspace controls and media

Use the navigation rail or Ctrl/Cmd+K to open a view; the key does nothing on
the Connect screen, before a token is accepted. The rail lists Create,
Gallery, Queue, Utilities, Library and Settings. Utilities holds Grids, Fleet
and Operations as tabs, each with one line on what it is for, and opens on the
tab you used last, Grids at first. The palette lists each tab by name under
Utilities, and a button that opens one, such as Grant and retry, opens that tab.
The command palette takes keyboard focus immediately; Tab chooses a result and
Enter opens it. It also
lists operations to review and, once you type, packaged workflows to load, as
[Working with workflows](#working-with-workflows) describes. Escape
closes dialogs or leaves presentation mode. In Recent Outputs, Left and Right
on a focused output select the previous or next one and show it in the viewer,
as a click does. Arrow keys keep their usual use in text fields, selects, the
viewer frame and video controls. Project selectors include the full
bounded project catalog, including projects outside the recent snapshot.
The Telemetry and Console buttons in the footer show and hide the Spark
telemetry panel and the event console, and Settings has a checkbox for each.
The browser keeps that choice, and a saved session records it.

The telemetry panel lists every host in the driver's latest sample side by
side: the driver's own box and each Worker's, with what runs there, such as
Driver · Worker rank 0 of 2. Each host shows available memory against its
total, GPU memory, GPU utilization, GPU power and GPU temperature, with the
names, units and precision of the shared presentation contract. An unknown
value reads unknown, and memory categories are never added into one total.
Available memory above 20 GiB carries a green mark and 20 GiB or less a yellow
one, the display rule `dgxm top` and the ComfyUI panel use; the mark decides
nothing. A host reading more than 3 seconds older than the sample says Stale
reading. When the companion's telemetry polls fail it keeps the last sample,
and when Studio loses the companion it keeps the last snapshot. The panel and
the Fleet page then say so above the hosts and label each host and readiness
row stale, with its age on the companion's clock when the companion still
answers. Below the hosts, Worker service, Attached mesh and Render session show
the driver's readiness report as the ComfyUI panel's card does, with an active
layer in yellow. Workers report their hosts only while a Monarch render's mesh
is attached, so with no mesh attached, for example before the first Monarch
render after the driver starts, the panel lists the driver's host alone and
says why. Metric history charts one series at a time. Host picks a host or
Render progress, the driver's step count, step time and the duration of the
last render that finished; Metric picks one of that host's metrics, with a rail
rate for each rail. A choice with a single option shows as text, and the chart
opens on GPU utilization. A reading whose host or rail clock runs more than 5
seconds ahead of the companion's adds no point, as a whole sample from the
future adds none, so a Worker clock set right again charts at once.

The telemetry panel keeps the job rows, a Readiness line and both hosts in view.
Readiness, under the driver's state, gives the worst state among the readiness
layers, such as active, and names the layers in it; it never reads better than
the driver's own verdict. Detailed telemetry, under the hosts, holds the
readiness rows with the driver's sentences, the metric history with its Host and
Metric choices, sample inspection, the sample table, export and the raw host
sample. It starts closed, and the browser keeps it open or closed with the
other layout preferences. The Fleet page shows all of it at once. Inspect
sample holds the reading you choose while new samples arrive; at its right end
it follows the newest one.

Phone layouts use a scrolling bottom navigation rail, larger touch controls and
stacked panels. Expanded viewer details remain reachable without clipping the
output area. Dialogs and disclosures use short transitions; generation adds a
subtle activity border around the viewer. Reduced-motion preferences disable
these animations and the activity logo.

The output viewer follows one job: the latest one this tab submitted, or the
newest active job when this tab has submitted none. A status line under the
viewer title names its state: Submitting, Queued, Running, Cancel requested,
Finished, Failed, Cancelled, Lost or Outcome unknown. A running job shows the step
count and node from the driver's latest progress report, with a bar that fills
to that count. When ComfyUI starts the next node, the companion clears that
count, so neither the status line nor the Queue row shows one node's steps while
another runs; many nodes, such as a VAE decode, report none. When no step count
applies, the bar sweeps and never fills; with reduced motion it stays still and
dim. Studio never merges the steps of different nodes into one share. Running
time counts on the companion's clock from when the companion first saw the job
run, not from the driver's start time, since the driver may run on another host
with its own clock; a job that ended shows the driver's own time from start to
end. Running time needs the companion's start time and its clock, and a total
needs both driver times; when one is missing no time shows, and Studio never
estimates the time left. A failed job shows the first sentence of its reason and
a link to Queue, and
[Read a failure and grant a consent](#read-a-failure-and-grant-a-consent) says
what else it shows. An unknown outcome links to Queue, where you can reconcile
it. Either link opens Queue on that job's row, expanded and scrolled into view.
Queue loads its newest history first; when that leaves the job out, Queue reads
the one job by its identity and shows its row above the history pages. A link
applies once, so a later visit to Queue opens on no row. Create counts unknown
outcomes with active jobs, as Queue does, until you reconcile them; only jobs in
flight animate the viewer border and the logo.

When the viewer begins to follow a job in flight, such as one you just
submitted, it stops showing the earlier output, its file name and its media
label. The heading names the job's workflow, by its title when it is a packaged
workflow, the status line shows its progress, and the frame says that the new
output appears there when the job finishes. A tab that submitted nothing does
the same for the newest job in flight. An open comparison stays, and so does a
result you choose while the job runs. A job that fails or is cancelled leaves
the frame without an output, and Recent Outputs keeps the earlier outputs. When
a job ends and Recent Outputs holds no image or video from it, the frame says
so and names the first other file the companion recorded for the job, with
their number when there are several. When the job has an output that is not
shown, as after a reload or a saved session that holds no chosen output, the
frame says where to choose it.

When the followed job succeeds, the viewer shows its last final image or video,
unless you chose another result or a comparison after the job began, or a
comparison is open. An EXR file, which no browser draws, counts as stored
before the job's other outputs, and so does a file that a node reports under a
key of its own before what it reports as its images or videos. When the
snapshot leaves that output out, Studio asks for the job's outputs, at most
three times. The answer lists them most recently stored first, as the snapshot
does, so the viewer shows the same output either way. This changes only the
viewer, never the draft. A job this page submitted counts as new even when its
submit reply was lost. After a reload Studio shows no result of a job that had
already ended, so an earlier result never shows as new. The recent outputs
strip shows previews of job outputs only: uploads, masks and live previews stay
out of it, and an intermediate output carries a Preview label. It holds the
newest eight and, when there are more in the snapshot, says so, as in "Showing
8 of 23 outputs"; the Gallery has the others; clear Current project there to
see every project's. Where the companion stores more outputs than the snapshot
lists, that line says "at least". The telemetry panel names this tab's job, or
the newest active job, with its state and time, and while it runs the step
count and node the status line shows; it never ties
the driver's last render to a job. The raw host sample stays closed until you
open it.

A video's preview in the strip, the Gallery and Queue is its first frame, drawn
in the browser, with its length from the video's own metadata in the corner. To
draw it Studio downloads the video, two videos at a time, within
the viewer's 64 MiB limit. The page keeps the 64 frames used last, and a tile
whose frame it does not hold downloads the video again. A tile that gets no frame, after a failed download or
for a file with no picture, says No thumbnail, with the length when known. Only
a video the browser cannot decode says Cannot play in this browser.

Over an image in the output viewer, the mouse wheel zooms in and out around the
point under the pointer, between 10% and 800% as the zoom buttons do, and the
first step from Fit starts at the size Fit shows. While the pointer is over the
image the wheel never scrolls the page. Anywhere else, over a video, or for a
sideways scroll, the wheel scrolls as before, and Fit, 1:1, drag to pan and the
arrow keys on the focused frame work as before. The zoom buttons step by a
quarter of the actual size, also from the size Fit shows, for an image and a
video. The label beside them reads Fit while the output is fitted, and the
percentage of the actual size otherwise. An image smaller than the frame stays
in its middle at any zoom.

Image previews retain their source proportions across portrait, landscape and
extreme aspect ratios. The mask canvas follows the displayed source bounds, so
painted positions map to the uploaded mask. An uploaded input or mask can be bound to
image upload widgets that read the input store. It joins that widget's choices
for the request that names it, at inspection and review; any other value outside
the driver's list is still refused. An upload attaches only if the input still
holds what it held when the upload began, so Clear bound input, or an edit of
that input, during the upload is not undone when the upload finishes.
Studio refuses an empty mask before upload. Switching tabs keeps your paint.
When a replacement image loads, Studio clears the previous mask even if you
reopened Assets while the image was loading. Paint the new mask or choose
**Mask all** before uploading it.

Video frame controls wait for valid
metadata; native playback, mute and loop controls remain available. The viewer
reports a decode failure only for the output on screen, so an image chosen
after a video shows at once. The
[interface QA record](STUDIO_INTERFACE_QA.md) describes the tested fixtures and
browser viewports without extending those results to every device or codec.

An output's `created_at` is the time the driver's history reports it finished;
when history carries no completion time it is the time the companion imported
it. `observed_at` is always the import time, and `created_at_source` says which
applied. Width and height filters apply to uploaded inputs and masks, because
ComfyUI does not report the size of generated outputs; the gallery shows those
filters only when a loaded output carries its size. Intermediate previews have
their own status option, and uploads have their own media kinds.

Studio lists each saved image and video that a job's nodes report to ComfyUI
as PNG, JPEG, WebP, GIF, AVIF, EXR, MP4, WebM, MOV or MKV, whatever key the
node reports it under. When the browser cannot show one, such as an EXR image,
the viewer says so and you can download the file. Any other saved file they
report, such as FLAC audio, a latent or a 3D model, stays where ComfyUI saved
it and is not listed. The job's record then holds `skipped_outputs`: how many
files were left out, and the name, folder and reason of the first 32. A file
whose name starts with `blake3:` is left out too, because ComfyUI reads such a
name as an asset hash. Some nodes, such as ComfyUI's Save Checkpoint, save a
file and report nothing. Studio does not learn of such a file, so neither the
list nor the job's record names it.

Studio sends a file name prefix as it is typed. ComfyUI's server fills in
`%year%`, `%month%`, `%day%`, `%hour%`, `%minute%`, `%second%`, `%width%` and
`%height%`. A token that only ComfyUI's page fills in, such as
`%date:yyyy-MM-dd%` or `%Empty Latent Image.width%`, stays in the name of the
file or folder as it is.

## Working with workflows

Choose one of the 77 packaged workflows or import a ComfyUI UI workflow/API
prompt. Supported inputs appear as typed controls; connected inputs remain
graph connections. The Inputs tab lists the inputs of the workflow's App Mode
layout, in its order, and a workflow without one opens on All inputs. Each
packaged workflow carries a layout, and ComfyUI's App Mode shows the same one.
It lists, where the graph has them: the prompt, the negative prompt, the seed,
the image size, steps, CFG and any Flux guidance, sampler and scheduler, the
denoise or strength of an upscale, the input image, video or audio, the LoRA
strength and the model file. A graph that samples at CFG 1 leaves the negative
prompt under All inputs when its sampler does not read it there. A graph
that samples in two stages, or holds the
size on two nodes, lists each copy side by side; change them together. All inputs lists every supported
primitive field, such as the DGX Monarch Init settings, the frame count and the
VAE and text encoder files. The Layout tab changes which inputs are
prominent, their labels and their order without changing binding identity, and
its edits also update the workflow repair text. While that box holds text you typed
and have not validated, the layout controls wait, and the tab says so: validate the
text or discard it first. Undo keeps such text or brings it back. Validating
unchanged source
preserves edits made in typed controls; intentional JSON changes use the edited
workflow's defaults. A workflow loaded from the Workflow list, Import JSON,
Library or Send to edit, and a JSON change validated here, starts without the
prompt inputs chosen for styles and without a LoRA insertion boundary; the
styles and the LoRA stack stay with the draft. The notice line names what the
load dropped, and says when the LoRA stack will replace the workflow's own
LoRAs. Changing a dynamic choice, such as the codec or encoding
mode of SaveVideo, inspects the workflow again with the draft's values: the
controls for the new choice's inputs appear, those of the old choice leave the
draft, and review accepts edits to the new inputs. Inside a subgraph, Studio
lists only the inputs of the saved choice. Multiline fields retain line breaks, and import controls
allow selecting the same file again after a success or error. Undo on Create
restores the draft as it was before the last change, with the Workflow choice
it came from, and stays available after a render: it is off only while there is
no earlier draft to restore.

The prompt boxes read Prompt and Negative prompt. The inputs chosen under
Ordered prompt styles take those roles; otherwise the graph decides: the text
that reaches a sampler's `positive` input, or the one `conditioning` input of
a Basic Guider, is the prompt, and the text that reaches its `negative` input
is the negative prompt. Text reaches the sampler through a node only by the
inputs that hold its content. Each stock ComfyUI node that passes text or
conditioning on has a list, read from its source: a switch, Branch or text node
passes on the text it works on, but not a pattern, a find or replacement
string, a separator, a template or a key, and ComfyUI's text generators pass on
nothing, so what you ask one reads by its node. A node pack's node passes on
linked text and multi-line typed text (a node pack's encoder takes its one-line
text too) unless a word of the input's name says it shapes or locates the text,
such as system, pattern, find, replace, separator, instruction, path, file,
folder, key, format or template. An input named for the negative prompt keeps
that name, and on a node with both a prompt and a negative prompt box each
keeps its own. In the API prompt that Reuse settings and Upscale load, a
switch's branches take any type, and Studio follows a branch when it comes
straight from a text output, so a reused job of a packaged workflow names the
same prompt as its workflow. A node that encodes both
texts, such as Qwen Image 2.1's, gives each the role its input name says. When
several boxes share a role, each adds its input name or its node. Any other
multi-line text box, and a text box whose input name another one repeats, reads
its node's title or class and its input name, such as `CLIPTextEncode · text`,
with the node id when two would still read the same. Every other field keeps its
input name, and pointing at a name shows the field's node. The prompt box starts
taller and grows with its text up to a limit, then scrolls. On Inputs, an empty
negative prompt waits behind Add negative prompt, and the raw types, such as
STRING, INT and COMBO, show only on All inputs.

Reuse settings, Send to edit and Upscale record the output they start from as
the draft's input lineage, and each asset you upload on the Assets tab joins it.
Inputs and All inputs list each lineage id in full under Input lineage, wrapped
to fit, with a Copy button that copies the whole id and shows it when you point
at it. Clear lineage empties the list. Lineage records ancestry; the asset
controls set the input the job reads. Create's pane never scrolls sideways, at
any pane width: ids, file names and labels wrap, and fields narrow to fit. Only
the row of tabs scrolls along its own line when the pane is too narrow for all
five. On a short window the field list keeps at least 280 pixels, or 40 percent
of the window's height when that is less, and the pane scrolls instead, with
Generate pinned at its foot. A field brought into view stops above Generate,
and the prompt box grows no taller than 30 percent of the window's height.

The Workflow list names each packaged workflow by the title of its Note node,
in title order, and shows the chosen workflow's file name in small type under
the list. A template without a titled Note appears under its file name, with the
`dgx-monarch-` prefix dropped and dashes shown as spaces. Type in the box above
the list to filter it: a workflow stays listed when each word you type appears
in its title or file name, in upper or lower case and in any order. The loaded
workflow stays listed and selected while the filter hides it, and a line says
when no workflow matches. Enter loads the first match while no packaged
workflow is loaded, and Escape or Clear empties the box. In the command
palette, type part of a title or file name and choose a Load workflow row; it
opens Create and loads that workflow as the list does. Drafts, exports and
records still use the file name.

Under the list, an Output line says what a run saves. Studio reads it from the
graph's save nodes and the draft's format choices, for example "PNG image",
"PNG frames plus separate FLAC audio" or "one MP4 video with sound". Save Image
writes frames when the graph makes video. Save Video at format auto writes the
container its codec picks, as ComfyUI does: WebM for AV1, MOV for ProRes and
MP4 otherwise. A saved video has sound when the
Create Video node that feeds it takes an audio input; when another node makes
the video, the line does not say. A preview node saves no file.

The Job category select sets the job's operation. It labels the job, and Queue,
the gallery filter and the job record keep that label. The loaded workflow
decides what runs, as the line under the select says, so Image and Workflow run
the same graph. The select lists only the operations the loaded graph supports,
read from the nodes that run. Muted and bypassed nodes do not count, and neither
does a subgraph that no running instance reaches:

- **Image** needs a node that saves or previews an image, in a graph that makes
  no video.
- **Video** needs a clip frame count, a video input, a Create Video node or a
  video output, and a node that saves or previews frames or a video. A clip
  frame count is a `length` input on a node that also sets a width and a height,
  such as a video latent.
- **Edit** needs an image, video or mask input node, such as Load Image or Load
  Image (as Mask).
- **Upscale** needs an image or video input node and a node that enlarges by a
  factor or a model, such as Upscale Image By or PiD Conditioning. Studio knows
  ComfyUI's own nodes of that kind, and Ultimate SD Upscale. A resize to a
  fixed size does not count, because it also shrinks.
- **Fleet** needs the Fleet KSampler (DGX Monarch) node.
- **Workflow** fits every graph.

Loading a workflow keeps the draft's operation when the graph supports it, and
otherwise picks the first one it supports of Fleet, Upscale, Video, Edit and
Image. For a graph that makes a clip without a video input it leaves Upscale out of
that order, so such a graph opens as Video also when one of its steps enlarges the
latent. A draft can still hold an operation its graph lacks, for example after
Upscale on an output of a text to image workflow. The select then marks it not
supported, and a line under it names the input the operation needs. That line
does not stop Generate. An operation you choose while a workflow loads stays as
you chose it. Until Studio has inspected the graph, it lists every operation.

MiniMax H3 and LTX graphs get a Duration control after their last size field,
or at the end of the list, on Inputs and on All inputs. These families hold one
clip's frame count on more than one node. Duration shows the count in frames
and in seconds, takes a new value in either, and writes one count to every node
that holds it. It rounds the value to the nearest count the model renders
exactly. MiniMax H3 holds the count on its conditioning node and its latent
node, renders 5 plus a multiple of 17 frames and runs at 24 fps, so 124 frames
is 5.17 s. LTX holds it on the video latent and the audio latent, renders 1 plus
a multiple of 8 frames, and takes its frame rate from its `frame_rate` inputs.
When those disagree, or a wire from anything but a primitive node sets one,
Duration shows frames only.

A clip is the set of these nodes that feed the same sampler. A graph with two
clips, or a subgraph used twice, gets one numbered Duration control for each
clip, and each writes only its own nodes. When Studio cannot find the sampler a
count feeds, it shows no control for that count. When the counts of a clip
differ, Duration shows each one, and a new value sets them all. When a wire
feeds one of them, no value can set it, so Studio shows no Duration control.
Under All inputs, each of these fields names its node, its clip when there are
several, and its unit, frames, and says how it relates to the other. Any other
clip frame count also reads frames, with its node when another frame count
shares its name.

Compilation preserves the original workflow and extension metadata. Unknown
widgets, ambiguous bindings and unsupported graph constructs refuse execution
with a repair reason. As in ComfyUI, only the nodes that an output node reaches are
checked: a spare node may have open inputs, but its type must be one the driver
knows. A muted node feeds nothing, and a bypassed one hands on the input that
ComfyUI's page picks. A required input that is left without a source this way is
refused, and the message names both nodes. Repeated nested subgraphs have separate execution and
input-binding identities, so changing one instance leaves the others intact.
Bindings identify the root graph, host-instance path, node and typed input;
legacy definition bindings remain aliases only when they identify one instance.
Studio does not execute imported widget JavaScript.

A subgraph instance saves its own values for the widgets it shows, and Studio
reads them as ComfyUI does: one value for each interface input that reaches a
widget inside, in the order of the interface. An input that feeds only a plain
socket holds no value. An instance with the older `proxyWidgets` list saves its
values in the order of that list. A widget with no saved value keeps the value
of the first widget inside that it feeds, and everything else the input feeds
receives the same value. When the saved values do not fit the widgets, or the
mapping of a saved value is ambiguous, names something missing or is not
supported, Studio refuses the workflow and names the instance: open and save
the workflow again in a current ComfyUI, or import its Export (API). Inside a
subgraph, an input that the interface feeds shows as connected, so change that
value on the subgraph node in ComfyUI and import the workflow again.

Some choices add inputs of their own, such as the resize type of Resize
Image/Mask. The node inside keeps the inputs of the choice saved on it. When
the subgraph node holds another choice, a value for an input that only the
saved choice has is left out, and a required input that only the other choice
has is missing. ComfyUI refuses a workflow with such a missing input and so
does Studio, except when the input is a further choice: then both go on without
it, and the node may fail. When the subgraph node shows inputs of the choice
but not the choice itself, you can pick another choice in Studio. As on
ComfyUI's page, the inputs that only the old choice had then leave the node,
with any wire into them, and a new input starts at its default. A new input
that needs a wire, such as the picture of `match size`, is refused as missing:
connect it in ComfyUI. Another value for such a choice in an older
`proxyWidgets` list is refused too, and the message names the input that only
the saved choice has: pick the choice in Studio, or change it inside the
subgraph in ComfyUI. Save the same choice on both nodes. When a primitive node
feeds the choice on the subgraph node, Studio uses the primitive's value.
Inside the subgraph a connected choice is greyed
out: disconnect it there, pick the choice, and connect it again.

Studio sends prompt text as typed. When the ComfyUI page queues a prompt typed
on the text node itself, it picks one choice from braces such as `{day|night}`
and removes `//` and `/* */` comments. Studio does neither, so choose the words
and take the comments out before you generate. A prompt held by a subgraph node
goes out as typed in both.

Preview resolves values and seed policy and freezes the submission. Styles
require explicit positive/negative prompt bindings. LoRA stacks fill and extend
a single supported loader chain. A stack may replace a LoRA name that this machine
does not have; a name that stays in a slot has to be one the driver lists. For a workflow without slots, select the
loader and exact connected consumers that should receive the new chain.
Core loaders require `MODEL` sockets; `DGXMonarchLoraLoader` requires
`DGXM_MODEL`. A loader with text-encoder support also requires the corresponding
`CLIP` connections. Other branches keep their original inputs. Preview freezes
the inserted node identities, connection boundaries, asset names and strengths.
Multiple ambiguous chains or incompatible typed connections refuse execution.
An invalid LoRA strength, a removed LoRA or an out-of-range inserted loader is
refused with `lora_binding` when Generate checks the draft, naming the slot and
input. A stack on a workflow without LoRA slots is refused with `lora_binding`:
first with "Choose an explicit LoRA loader type.", then, once the loader is
chosen, with "Choose an actual model consumer for the inserted LoRA chain.",
until you choose the loader and its consumers.
The LoRA list comes from the driver catalog Studio reads at connect. Studio
reads it again when the driver connects again or the companion restarts, and
once more after a failed read while the driver stays connected. Refresh list on
the LoRA tab reads it on demand, for example after adding LoRA files. The tab
shows the first 100 matching entries, and says how many there are when it
leaves some out; type in the box above the list to narrow it. File names never
establish model compatibility. Execution-time guards still check the actual
model and topology. A schema-only preview is not a memory-admission, topology
or identity-gate PASS.

Prompt styles change the text of the prompt input, and of the optional negative
prompt input, that you choose under Ordered prompt styles on Create. Studio
applies the styles from top to bottom, to the prompt and the negative prompt
separately. Each `{prompt}` in a style's text stands for the text so far. A
style whose text has no `{prompt}` adds that text after the text so far, with a
comma and a space between them, and an empty style text leaves the text as it
was. For example, the prompt "a red fox" with the style "oil painting" and then
the style "(({prompt}))" gives "((a red fox, oil painting))"; in the other order
it gives "((a red fox)), oil painting". Make styles in Library under styles, and
add one to the draft with Append style, which puts it at the bottom. Move up and
Move down on Create change the order. Each move is one draft change, so Undo
puts the style back. Submission review shows the effective text, and the
submission also keeps the text as it was before the styles. Studio skips a draft
entry whose `enabled` field is false; Create has no control that sets it. Style
records saved before Library dropped its Style mode select may carry a `mode`
field, `append` or `template`. Studio ignores it, and only `{prompt}` decides.

Generate checks the draft and starts the job in one action. Studio first checks
each field against the inputs the driver reports. While a field fails, Generate
stays off, and the line under it names the first such field, by the name the
field shows, and the problem, for example "Fix unet_name: Choose an available
value." A dropdown whose saved value the driver no longer offers, such as a
model file that is gone, shows Choose an available value in the box.
If choices have the same spelling, Studio shows their types, for example
`1 (number)` and `1 (string)`, and sends the type you choose. If a name
already includes that hint, Studio numbers the conflicting labels. An empty
string is a choice of its own. Losing the selection keeps the previous value.
A number box you empty stays empty, with "Enter a finite number." under it, through the
next inspection and a change of a dynamic choice; the workflow's own number
does not come back on its own. The line adds the field's node, such as "seed on node 10", only when another
field shows the same name. Show field opens the tab that lists the field, Inputs or All inputs, scrolls to it and
focuses it. With more than one issue, a list of them all opens under the line,
each with its own Show field, and these controls stay on while Generate and
Review settings are off. When only the workflow check reports a problem, the
line starts with Check and Generate stays on. Workflow needs attention, under the
fields, lists what the companion found when it inspected the workflow with the
draft's values. After you edit a value, Studio inspects the draft again once
your edits pause, so a problem you fixed, such as a model file the driver lacks,
leaves the list and the line, and one that remains stays. Generate then asks
the companion for the job's immutable submission record. The companion checks
the draft again, applies styles and LoRAs, sets the seeds by the seed policy
and freezes the prompt. When nothing needs a person, Studio submits that record at once, and the
line under the button says the job was submitted. That line clears itself after
five seconds. The viewer follows the job, and Queue lists it with its identifier
and its details. Generate again with unchanged settings starts another job the
same way, with no dialog.

Review settings, beside Generate, makes the same record and shows it in a
dialog before anything starts. Generate opens that dialog by itself only when
something needs a person:

- **A warning.** When the companion reports a warning for the job, such as a
  resource warning, the dialog lists it under Needs your decision with its own
  box. Generate in the dialog stays off until you tick each one, and Adjust the
  draft closes the dialog instead. Today the companion reports no warning when
  it checks a draft, so this case does not arise yet.
- **A refused draft.** When the companion refuses the draft, the dialog says no
  job started and shows the refusal with its error code. Its button opens the
  Create tab that holds the cause: LoRAs for `lora_binding`, Inputs for a
  style, seed or lineage refusal, All inputs for a refused workflow input,
  including an input of a node inside a subgraph and a dynamic option's input
  such as Save Video's `format.codec`, and Layout for any other workflow
  refusal.
- **An error in the record.** The status line reads Blocked with the error, and
  Generate stays off.

A consent point never opens the dialog. The driver decides consent when it
loads a model for the job, so a job that needs one fails with its typed refusal
and the consent card, as
[Read a failure and grant a consent](#read-a-failure-and-grant-a-consent)
describes, and granting it stays a reviewed operation.

The dialog starts with a status line: ready to generate, a warning that needs
your decision, or what blocks the job. A summary follows with the workflow and
operation, the model files, the seeds, the prompt text the job sends, the
requested topology, one line on checks and the time the review expires. The
checks line says that Studio checked the values against the driver's inputs and
that the backend checks memory, topology, identity and consent when the job
runs. The prompt text lists each multi-line text input, a text that a subgraph
node or a primitive node holds for an input included, and any input a style
rewrote. A text that is sent as typed says so, and one whose braces or comments
ComfyUI's own page would have changed says that too. When a style changed a text,
the summary also shows your draft text.
A workflow with no multi-line text input lists every text input. No checkbox
appears unless a warning asks for one.

The full record the job keeps sits closed under Immutable submission record
(JSON). Studio renders it only when you open it, and it scrolls inside a short
box. Once the job is accepted, open its row in Queue: the same record sits
there, also closed, beside the full provenance.

A review expires 10 minutes after the companion made it. The expiry does not
bind the review to the driver's inputs: submit checks the node definitions and
each chosen file against the live driver whatever the review's age. The expiry
bounds how old the driver runtime that the record freezes can be, and it lets
the companion delete reviews that were never submitted. Generate submits within
the same action, so only a review left open in the dialog can expire. The
dialog says when it expires and why. Once it has, Generate in the dialog stays
off: close it and press Generate for a fresh record. The dialog keeps the
companion's clock, starting from the time the companion made the review, and
reads it every minute and at the expiry moment. The companion's own check at
submit decides, so a submit in the last second or two can still be refused as
expired. The dialog closes after every submit attempt. A definite refusal
lets you review the draft again. For an unknown outcome, use
**Reconcile request** to look up the original job. Only when the companion confirms
it has no accepted request does **Retry retained request** appear. It sends
the same preview ID and request key.

New drafts use the Random seed policy. For each job the companion picks a new
value for each integer `seed` and `noise_seed` input and freezes it in the
record. When a node such as ComfyUI's Int feeds seed inputs and nothing else,
the companion picks one new value for that node, within the range of every
input it feeds, and records it as that node's value. A seed input fed by any
other node, or by an Int node that also sets something else, keeps the value it
is given. A primitive node and a subgraph's own widgets are not part of the
prompt, so each seed input they feed gets a new value of its own. Your seed
fields keep their values, but under Random each one is off and reads Random
each run, with a line that says to choose Fixed to set it. A seed field with a
value Studio cannot submit stays open until you repair it. The number of an Int
node or a primitive that feeds seed inputs and nothing else is a seed field
too. Fixed makes the seed fields editable and sends them as they are. A saved
draft or record keeps its own policy, and one that names no policy restores as
Fixed, the companion's default. Review settings shows the seeds the job will
use. It also names each seed input that another node feeds and that the policy
leaves as it is. After the job runs, the viewer footer shows the seed of the
selected output, Queue rows show the seeds of each job, and Copy seed in the
gallery copies the seeds alone: one seed as a plain number, several as JSON
keyed by node and input. Copy named inputs still copies every input of the
recorded prompt. Job summaries in the snapshot and in history carry the
recorded seeds, so these views read them without the full record. A job
imported from another interface has no frozen seed list, so its summary lists
the integer `seed` and `noise_seed` inputs of the prompt the driver ran. An
output whose job the snapshot leaves out reads that job's summary once, with
the `job_id` filter of the job history. ComfyUI seeds reach 18446744073709551615.
The largest safe integer in the browser is 9007199254740991, so a summary sends
a larger seed as a string of its digits. Queue, the viewer, the review and Copy
seed show every digit, and the companion keeps the frozen number exact. Use
this seed, in the viewer footer, puts the output's seed into the matching seed
field of the current draft and sets the policy to Fixed. Undo reverts both. It
matches a seed field by node and input, and a single seed also fits a draft
with a single seed field. When no field matches, it changes nothing and says
why; Reuse settings loads the recorded workflow instead. If the workflow, its
values or the connection change while Reuse settings, Upscale or Load workflow
reads the record, the draft stays as it is and a notice says so; a change to
another draft control is replaced by the record, and Undo brings it back. An
uploaded input has no job, so these actions say that no settings are recorded
for it. **Use this seed** refuses seeds above 9007199254740991. Copy named inputs, Copy API prompt and Export
provenance read the job's full record with every digit of each whole number, so
a seed above 9007199254740991 comes out exact in the prompt, the frozen seed
list and the workflow's widget values. A grid cell's Inspect full submission
and Export cell, a grid's export and the parameter differences under a
comparison read the same way, so two seeds one apart still differ there. The
differences table compares a field nested deeper than 12 levels as one value
and says so under the table. It names each field by its path. A map's key joins
with a dot as in `prompt.3.inputs.seed`, and a list uses indices as in
`loras[0]`. A dot, opening square bracket or backslash inside a key has a
backslash before it. An empty key appears as `\0`. An empty list or map is a
value of its own, so it differs from a missing field and from the other kind.

Submitted jobs keep requested and effective settings, the workflow and its
digest, adapter version and lineage. Missing fingerprints and execution facts
are labelled unavailable. Reproduction reconstructs configuration; it does not
promise deterministic pixels across hardware and software versions.
Reuse loads the recorded executable prompt with its resolved seeds as a fixed
draft. Already expanded styles and inserted LoRAs remain in that prompt and are
not applied twice; the job's record retains the original workflow separately. A
recorded prompt or workflow with integers outside the safe range of
-9007199254740991 to 9007199254740991 does not load. Reuse settings, Upscale
and Load workflow name each such input with its digits and leave the draft
unchanged. Import draft in Settings, Import JSON on Create and the workflow text
editor on Layout read such numbers digit for digit, as Export draft and Export on
Create write them, and Studio sends them unchanged. An integer field that holds
one shows every digit, and Generate sends it exactly when it lies within the
input's own minimum and maximum. A number typed into the field must still lie
inside the safe range. A number written with a fraction or an exponent is a
float by its own text and loads as before, unless it is too large for the
browser to hold at all, such as 1e400. That file is refused, the message names
the first such number by place and digits, and nothing is read; a library file
that holds one is refused alike. Reuse settings accepts a recorded float of
magnitude 1e21 or greater, such as 1e22, because the draft holds it as the
record does and sends it in exponent form. Studio checks nested numbers without
relying on the browser's call stack. An integer literal longer than 4,300 digits
is refused. A tiny fraction can still become zero when a draft loads it.

When a save node writes ComfyUI's metadata into a file, the file carries your
workflow with its widgets set to the values the job ran: your edits, the text
the styles wrote, the LoRAs in its loaders and the seeds. A value that a
subgraph shows on its outside or that a primitive node holds is set there.
Opened in ComfyUI, the file shows those settings in the layout you loaded, with
its groups and notes. The job's record keeps the workflow as you loaded it.

Studio cannot set every value that way. Examples are a LoRA loader that Studio
added, a value inside a subgraph changed for one of its two instances, one seed
on a subgraph's outside or in a primitive node that feeds several inputs when
the Random seed policy gives them different values, a changed choice that
brings more or fewer inputs with it, and a new value for a widget that the
workflow file has no saved value for, as when the node gained that widget later.
A job made after Reuse settings starts from a recorded prompt and has no
workflow. Such a job sends no workflow, and its files carry only the prompt,
which holds every setting that ran but no layout, groups or notes; ComfyUI's
page then opens that prompt. A custom node that needs the workflow while it
runs, such as one that looks up another node's widget by its title, fails in
such a job, as it does for any prompt sent to ComfyUI's API without a workflow;
run that graph from ComfyUI's page.

ComfyUI's page reads neither from an MKV or EXR file. A file saved by an earlier
Studio carries the workflow as it was loaded, without the job's edits, and one
made after Reuse settings carries a workflow that ComfyUI's page cannot open.
The `prompt` metadata of both holds what ran.

Send to edit, in the viewer footer and on a gallery card, puts an image output
into the image input of a workflow that edits images. When the workflow in
Create supports Edit and has an image input that Studio can set, Send to edit
keeps it. Otherwise it looks in the Workflow list for an editing workflow: one
that loads an image from the driver's input store, makes no video, has no
upscale or Fleet node and uses only node classes the driver lists. When it
finds one, it loads it. When it finds several, a dialog lists them, and the
draft stays as it is until you choose one. When it finds none, the dialog says
why and names where editing workflows come from: the Workflow list, Import JSON
and workflows saved in Library. The draft and the selected output stay as they
are. The companion copies the output into the driver's input store as an
upload of its own, and Studio binds the copy to the image input that the
workflow's App Mode layout lists first, never to a mask input. It sets Job
category to Edit, opens the tab that lists the prompt and the image, and
records the output and its copy as lineage, after any lineage a kept workflow
already has. One Undo restores the earlier draft.
Send to edit takes no video output or uploaded mask. Under Edit, Generate and
Review settings stay off until the image input holds an image the driver
offers, and the line under Generate says why.

A review binds to the definitions of the node classes its prompt uses, without
their file lists, so adding a model, LoRA or input file does not void it.
Submission still checks each selected file or option against the live driver and
refuses a missing one with `choice_unavailable`. A confirmed retry does not need
a fresh review: Studio reads the driver schema again, checks the frozen
submission against it the same way and keeps the frozen request unchanged. It
records the driver version and runtime the retry ran against in `retry_runtime`,
which a grid's full record also shows per cell, and comparisons of a retry read
those recorded versions.

To run a grid, load a workflow in Create and set its inputs there: each cell is
that Create draft with the axis values filled in. On Grids, pick an input for
Axis A and list its values as a JSON array, for example `[20, 30, 40]` for steps
20, 30 and 40. An optional Axis B multiplies the cells, so three values on Axis
A and two on Axis B make six cells. Press Validate every cell, tick the review
box and press Submit reviewed grid. When a cell finishes, Inspect full
submission lists its outputs; View shows one, and Compare sets it as the
comparison for the output in view. The value fields start empty. Validate every
cell stays disabled until the draft has a workflow, Axis A names an input and
each chosen axis holds a JSON array with at least one value; the line beside the
button names what is missing. It also stays disabled while an integer on
either axis is outside the safe range of -9007199254740991 to 9007199254740991
or the base seed of an incrementing grid is above 9007199254740991. While the
draft holds a LoRA stack, an axis on the file or a strength of a LoRA loader holds
the button too, also when every entry of the stack is off: the stack writes those
inputs in every cell. The axis says so as soon as a LoRA joins the draft, and
names the loader. Set the strength in the stack, or remove every LoRA from it on
the LoRAs tab. Outside the safe range,
two adjacent seeds can become the same number. The
line names the offending integers up to 4,300 digits and reports the limit
for longer ones. Studio also checks numbers inside nested values on both
axes. It refuses overflow such as `1e400` and decimals whose value would
change when sent, including `1e-400`, which would become zero. Quoted text
stays text. A float such as `1e22` can be sent unchanged in exponent form.
A value such as `1e20` would be sent as an integer, so the safe integer
range applies. An incrementing grid also needs its
seed input chosen and a base seed that is a whole number from 0 up; the base
seed box keeps the seed it showed when it is emptied. The box takes each whole
number as it is typed, so 1.5 typed over a seed leaves the seed 1. Pasting
1.5 in one step keeps the previous seed. Studio checks the decimal digits
before conversion, even when the browser would round a fraction to a whole
number. For example, `1.5e1` means 15 and `4.9999999999999999` cannot set
the seed to 5. While the
box has the cursor and shows text that is not the grid's base seed, the line
beside the button names the box and the seed in use, and the button stays
disabled; once the cursor leaves the box, the box shows that seed again and a
line says which text the box did not take. Typing in the box again, or a
change of the base seed, takes that line away. The companion adds each cell's
number to the base seed as a whole number of any size, so a cell's seed can
pass 9007199254740991; the cell list and each cell's detail show every digit
of it. An excluded cell number must be a positive whole number that the
browser holds exactly. Studio checks these decimal digits too. A fractional
entry stops the entire preview request.

A cell whose job ComfyUI queued without one of its outputs says so below its
heading, with the first input at fault and how many more there are. The run says
how many of its cells did and names the first by its number, since the view shows
40 cells at a time; excluded cells are not counted. Such a cell can still read
succeeded, and a succeeded cell offers no retry.

The retry button counts the selected cells. A selected lost cell gets a note
beside the button: the driver holds its prompt in neither its queue nor its
history, so Studio cannot tell whether it ran, and Retry runs it again as a new
job.

Grids opens on what a grid does, a worked example and a first comparison to
try. In the example, steps [20, 30, 40] on Axis A and cfg [3.5, 5] on Axis B
make six cells with the same prompt and seed. Axis B changes first: cell 1 is
20 steps at CFG 3.5, cell 2 is 20 steps at CFG 5 and cell 6 is 40 steps at CFG
5. The first comparison puts steps [20, 40] on Axis A alone with the Fixed
draft seeds policy, so its two cells differ only in steps. View cell 1's output
and Compare cell 2's, and the viewer shows them side by side above their
recorded parameter differences. Even identical settings can produce different
pictures. The comparison alone cannot tell you what caused a difference.

Parameter grids use typed workflow inputs or named style stacks as axes. A
style-axis value is an ordered list of saved style IDs; an empty list selects
no styles. Each cell freezes the selected definitions and revisions before
expanding its prompt. Later library edits do not change that submission or its
retry. Fixed seed mode preserves draft seeds; incrementing mode requires an
explicit seed binding and base value. Invalid cells remain visible and block
dispatch until corrected or explicitly excluded. When one axis picks a choice that
brings inputs of its own and the other axis is one of those inputs, a cell whose
choice lacks that input is invalid and says "This cell would not send `<input>` of
node `<id>` as its heading says: the choice it makes has no such input. Exclude
this cell." Each accepted cell has its
own immutable submission and outcome, with selective failed, cancelled or lost retries
through the existing ComfyUI queue.
Changing a grid definition invalidates its reviewed preview and confirmation;
validate the edited cells again before submission. Grids keeps an identity of
the draft and grid fields each preview came from. When Grids opens again, or the
page reloads, it restores a saved preview only if the draft and fields still
match; otherwise it drops the preview and asks for validation again. A dispatch
whose outcome is unknown keeps its preview and request ID so it can be
reconciled, and Grids says when that review came from an earlier draft.

## Workflow sources and updates

The Workflow list is the bundled set, read from one file: the workflow catalog
in the installed dgx-monarch package. `tools/gen_studio_inventory.py` builds it
from the checkout's `example_workflows` folder, which ComfyUI lists under
Browse Templates. Studio scans no folder at run time, neither that one nor
ComfyUI's saved workflows. Studio reads the catalog once when it starts and
serves that copy, so an update under a running Studio shows its templates
after the restart the update makes, with the page built for them.

Any other workflow comes in through Import JSON on Create: a UI workflow that
ComfyUI saves or exports, or an API prompt from its Export (API). The driver's
`/object_info` must list every node class the graph uses, and the graph needs a
save or preview node. Studio edits INT, FLOAT, STRING, BOOLEAN and COMBO
widgets, dynamic choices included. A wired input stays a connection, and an
unknown custom widget refuses with a repair reason. A graph needs no DGX
Monarch node to run, but only DGX Monarch nodes render across the Sparks
([QUICKSTART](QUICKSTART.md#2-only-some-nodes-move-to-the-cluster)). App Mode
is optional. `extra.linearData.inputs` lists the prominent inputs in order,
each as a `[node id, widget name]` pair or a `graphId:nodeId:name` identity,
with an optional configuration object. `extra.linearData.outputs` lists save
node ids. Each input must name an editable widget that no wire feeds;
otherwise Generate's check refuses the draft until you repair it on Layout. A
graph without App Mode opens on All inputs.

The companion checks the stored workflow first. More than 10,000 nodes,
including nodes in unused definitions, gives "Workflow exceeds 10000 nodes".
The companion then counts the root and every instance it opens. A workflow
that fits in storage can still give "Expanded workflow exceeds 10000 nodes".
Neither workflow can run.

Create leaves an instance unopened if it would take the expanded count past
10,000. A note under the Workflow list explains that field names and prompt
roles may be incomplete. A flat workflow has no instances to omit, so it
can appear in full even when the companion refuses it.
Create reads the root and counts its wired inputs. It skips a subgraph
instance if opening it would take the root and open instances past 200,000
wired inputs. A smaller instance may still fit later. The page warns you
and sends the whole workflow. A workflow past both bounds gets the note
about nodes because the companion refuses it. Studio still counts the nodes
under an instance it skips for its wires.

An update replaces the bundled templates and the catalog with the new
release's copies. Studio never writes to either, and your edits live in copies
that an update leaves alone. The draft stays in this browser. Presets, sessions
and workflows saved in Library, and each job's submitted workflow, stay in the
companion's [state directory](#state-reconciliation-and-limits). Files you
export stay where you saved them. A copy keeps the version it was made from;
load the template again to get the new one. ComfyUI saves a template you
changed as a new file in its own user workflows folder.

Do not edit or add files in the checkout's `example_workflows`.
`dgxm update --verify` refuses a checkout with local changes (`repo_dirty`).
A plain `dgxm update` stops at its merge when the new release changes the same
file, and otherwise keeps your edit, which the Workflow list still does not
show. To keep a workflow with its Layout, save it in Library under workflows.
To keep its input values too, save a preset. Load into draft brings either
back.

## Run many prompts with Fleet

Fleet, a tab under Utilities, runs a workflow whose `DGXMonarchFleetKSampler`
node turns each line of its prompts input into its own job. The jobs go to the
GPUs in turn, one per GPU at a time, and share the model, size, steps, CFG,
sampler and scheduler. Line 1 uses seed `noise_seed`, line 2 `noise_seed + 1`
and so on, and the outputs come back in prompt order. Use it for more pictures
per hour, such as many prompts on one model. It does not make one picture
faster, and on one GPU it gains nothing; a normal Monarch workflow can split
one render across the GPUs instead.

The page says this and gives the first step. Set up Fleet in Create loads the
packaged workflow "Fleet: many prompts, one per GPU" into Create, unless the
draft already holds a Fleet sampler, sets the draft's Job category to Fleet and
opens Create. A notice there names the next step: put your prompts in the
prompts input, one per line, then generate as usual. The load and the Fleet
label are one draft change: when the load replaces a workflow, one Undo in
Create brings that workflow back with the Job category it had, and when the
load fails the page stays on Fleet with the error and leaves the draft, and
what Undo restores, as they were. If you
leave Fleet while the workflow loads, the draft still takes it, the notice
still appears, and Studio stays on the page you chose.
Job category only labels the job, for the Gallery filter and the Fleet page's
list of graph tasks: a workflow without a Fleet sampler runs as one ordinary
job whatever its Job category says. When the packaged workflow is missing from
the catalog, the button sets the label, opens Create and says to load a
workflow with a Fleet sampler; a loaded workflow
without one shows Fleet as not supported.

A run takes up to 1,024 jobs, and the negative prompt is one value for every
job or exactly one per job. The run is one ComfyUI task: no job in it can be
paused, reordered or retried alone, so Queue retries the whole run. The page
also shows the reporting hosts as the telemetry panel does, the metric history,
the runtime evidence of each recorded Fleet graph task, and the driver's last
Fleet queue snapshot and Worker sample, closed until you open them.

## Read a failure and grant a consent

Studio reads a failed job's recorded error the way dgx-monarch writes it and
shows only what the record holds. When the message carries a refusal class tag,
the viewer status line and the Queue row start with the class, such as
"Refused, class C (capacity-protective)", then the first sentence after the tag.
The classes are those of
[DESIGN.md section 5.9](DESIGN.md#59-refusal-taxonomy-what-a-typed-refusal-is-allowed-to-do):
P physics, C capacity-protective, U unproven correctness and K known-wrong math.
Any other message shows its error code and its first sentence. When ComfyUI
refused the prompt before it queued it, the line then names the first input at
fault, as in "Node 12 (LoadImage), input image: the node refused the value, and
4 more." The expanded Queue row lists the first 8 and counts the rest. Full
provenance holds the first 64. Where checking a node raised an error, the line
names that node and gives ComfyUI's own reason. A code that Studio has no words for shows as
ComfyUI wrote it. When the message
names the driver's panel and headless remedy, the status line shows it. When a
model loaded earlier is in the way, the message says which old model
is still loaded on which box, and its remedy names the ComfyUI panel's Old
model in the way card and its Clear and retry button, or Reset attached mesh,
then queue again. A companion started with `--allow-management` can do both under
Operations: Consent apply lists the card among the pending requests and accepts
it, and the attached-mesh reset is the panel's own. Without that flag, use the
ComfyUI panel. Then retry the job. The card's Always clear and retry box and its
Dismiss button have no control in Studio. Expand
the Queue row for the full text, the guard, the error code and a link to the
docs/TROUBLESHOOTING.md entry the message cites. The link opens that page, so
find the entry by its number. When the companion shortens a long message it
keeps the class tag and the text after it, the remedy and the consent block,
even for a worker refusal that arrives after Monarch's remote traceback. Full
provenance in the expanded row still holds the raw record. A Queue row also
shows a 64 pixel thumbnail of the job's newest final output when the snapshot
holds one, and nothing when it does not. The preview downloads once the row
scrolls within 200 pixels of the visible area. A browser that does not know
the `scrollMargin` option of an IntersectionObserver downloads it when the row
comes into view.

A refusal that a consent can clear names the ComfyUI panel button that grants
it. The samplers, Fleet KSampler, the UNET loaders and Identity Gate end the
error with that sentence and drop the machine consent block
([DESIGN.md section 5.9](DESIGN.md#59-refusal-taxonomy-what-a-typed-refusal-is-allowed-to-do)),
so for those the status line shows the remedy and no consent request: open
Operations and choose consent apply, which lists the driver's pending requests.
A recorded error that still carries a consent request, such as one from an
older driver, shows its reason and the label of the ComfyUI panel button that
grants it, with a Grant and retry button. That button opens Operations with
consent apply chosen and its key and id empty, beside the request's model, kind
and consent id. Review it: with one pending request the review selects it, and
with several it lists each one with its consent id. Above the plan's own text the
review shows each request as a card that says what the card in the ComfyUI panel
says, in the same order: the accuracy waiver mark, the title, the model and its
figures, the request's own sentence, the risk, the evidence, what was measured,
the label of the panel's button, how often it was asked when that is more than
once, and the key and id. For the Old model in the way request it also says that
accepting resets the attached mesh at once, so every model loaded on it goes.
Studio says whether the
chosen request carries the job's consent id, and offers to fill the key and id of
the listed request that does. Studio never grants a consent by itself. You
review the exact plan and confirm it, as for any operation. After the grant
succeeds, retry the job from Queue. The driver keeps a pending request for 30
minutes after the refusal that raised it, and forgets every one when it
restarts, so an older failure can find none pending. Retry the job to ask
again. A companion started without `--allow-management` lists consent apply as
unavailable, and the button reads Review consent. Grant the consent in the
ComfyUI panel instead, or start Studio again with `--allow-management`, which
for the managed service is `dgxm studio up --allow-management`. The management
paragraphs of [Install and start](#install-and-start) say what that flag
authorizes.

## Runtime evidence

Expand a queue entry's Monarch evidence view to inspect per-render outcomes
or exact runtime events. These records use the Comfy prompt ID, executing node
ID and list index, plus a Monarch render ID and optional Fleet item index.
Capture requires ComfyUI's `get_executing_context()` boundary. If that API or an
executing context is absent, Studio leaves the facts unavailable. It never
assigns the global last-render or last-Fleet snapshot to a particular job.

A dispatch observation establishes that the driver's guards and dispatch
returned; it does not establish Worker acceptance or successful output.
Validated Worker results supply their actual setup generation, topology,
software versions and available process-lifetime source manifest. Dispatch
attention is labelled as the driver's selection; Worker results report both
selected and effective attention where available. Model/LoRA identities reuse
the existing parity-validated start/middle/end fingerprints, not full-file
content hashes. Latent statistics retain the runtime's full-byte digest.

Output validation, resource retirement and graph completion are separate facts.
A render or Fleet item is complete only after its output is validated and its
existing resource retirement succeeds. Native owner ACKs are recorded only
after the existing validator checks the response count, generation/token and
exactly one owner; they are not inferred from a returned tensor or graph
success. The journal stores a SHA-256 identity for an owner token, never the
raw capability. The separate opt-in resident-adoption evidence is not copied
into this journal. Unknown outcomes remain unknown. Late verified facts may
enrich an ended job without changing its terminal graph state or submitted
settings.

The companion polls the Monarch-owned `/dgxm/execution-events` route and grants
a 30-second observer lease. Without a lease, hooks skip context lookup,
fingerprinting and event serialization; no driver journal is written to disk.
Requests already marked for observation can still finish collecting their
Worker identity after the companion stops. Ordinary callback and context
handling remain, so this is not a claim of zero runtime overhead.

Driver replay retains at most 8,192 events and 8 MiB of encoded event payload.
Event data is limited to 32 KiB plus sequencing metadata; a page budgets 2 MiB
for event data and at most 128 rows, with additional sequencing and response
metadata. These are payload
bounds, not measurements of Python process memory. Producer restarts, expired
leases, eviction and omitted events create explicit coverage gaps. Capture is
not retroactive, and reconnecting cannot reconstruct a missing native ACK.
The companion checks each page whole before it stores any of it, then stores
its events, any gap and the new cursor together, so a page it refuses leaves
nothing behind and a corrected replay of the same sequence numbers is accepted.

The owner-private companion database retains received events and complete
per-render records. Deduplication and producer watermarks survive replay-window
and display-summary eviction. Each job displays at most 32 render summaries,
limited to 4 KiB each, with complete outcome counts and a count of omitted
summaries. Full outcomes and events remain available through the evidence view
and authenticated `/api/v1/jobs/{id}/runtime` pages. Durable history is not
silently pruned; its long-session disk growth remains a measurement gate.
Runtime records can contain Worker hostnames and model filenames. The driver's
existing trusted-network/authentication boundary and the companion's owner
boundary protect those details.

## State, reconciliation and limits

Owner state defaults to `$XDG_STATE_HOME/dgx-monarch/studio`, or
`~/.local/state/dgx-monarch/studio`. An empty `XDG_STATE_HOME` counts as unset.
The companion refuses a relative `XDG_STATE_HOME` or `--state-dir`, so launching
from another directory never opens a second database. Use `--state-dir` to
choose another private directory. Directories must be owner-only (0700); the
SQLite database uses 0600, WAL and full synchronous transactions. A process lock
permits one companion per state directory. One connection serves the event loop
and the worker threads that settle driver history and write live and operation
previews. Every use of it, closing included, holds one lock, and shutdown waits
for those threads before the database closes. A schema mismatch refuses startup;
this first schema has no older migration. A state directory, lock or database
refusal exits with one line. Preserve the directory to preserve shared records.

Projects, presets, styles, sessions, imported workflows and experiments use
optimistic revisions. A stale save returns a conflict, retaining the newer
record. Browser-local drafts and layout survive connection loss. If a saved
draft cannot be restored, Studio pauses automatic saves and offers the stored
text for export before anything replaces it. If the browser refuses a write,
Studio says so and offers an export of the current draft. A second tab raises a
conflict only when it saves a different draft. Exported records retain unknown
metadata.

Remove in Library deletes one saved record for good, after a second press on
the record. Export it first to keep a copy. Studio removes the revision on
screen: a record that another tab or client saved since is listed again, and
you press Remove again. A record made again under the same ID, as by an import,
goes on from the removed one's revision, so a tab that still shows the old
record cannot save over the new one or remove it. A record that another tab
removed while its form was open here is refused once; the next Save makes it
again, with the text, the projects and the content that the form holds. Jobs,
outputs, grid runs and receipts are not records, so Remove never touches them.
A script removes a record with `DELETE /api/v1/records/<kind>/<id>`, the owner
token and the body `{"revision": <n>}`.

Studio keeps a project while a saved record or an output names it, and says how
many do. Take them out of the project first, with Edit in Library for a record
and Output project membership in Gallery for an output. Edit does not change
the draft inside a preset or session, so one that was saved in the project
still loads with it as the Active project, shown as "not in catalog". A job
review, a grid cell, a saved record or an output membership that names a
project the library does not have is refused with its ID: choose another Active
project, or All projects for none. An import lists such a project for repair. A
job or grid reviewed before the removal, and a retry of it, still puts its
output in the removed project; take it out in Gallery.

Durable jobs and operation receipts are not silently deleted. Expired
previews can be recreated; review a new preview after capabilities change. The
companion deletes expired job and grid previews at startup and on later preview
writes, at most once every five minutes, and keeps the preview each dispatched
grid was reviewed from. A submit of a deleted preview is refused as expired.
Each preview and each job stores its workflow once, and reads return the same
requested, effective and workflow fields. A stored workflow stays while any
preview or job names it.

Renaming a saved preset, session or workflow, or changing its membership,
preserves its saved content. Save a new record to capture the current workspace.

Saved records support explicit project memberships and project filtering;
artifact memberships have their own revision checks. An experiment opened from
Library stays listed on Grids when it belongs to another project than the
active one. A record can be shared across projects without moving its source
assets. Portable library export includes records, extension metadata and source
references, for the entire library or one project. Import first creates a
review plan. Preserve-ID mode requires an explicit keep/replace decision for
conflicts; copy mode creates new record IDs and remaps project/style
references. Applying the reviewed digest checks revisions again and commits
atomically with an idempotency key. Missing media or job references remain on a
repair list. Studio keeps 2,000 such references and 2,000 entries of fields it
does not know, up to 16 MiB of each, and only an export reads them. When an
import needs the room, the oldest leave; its review says how many, and an
import that would push out more by then is refused for a new review. Each
import receipt keeps its own repair list. A library that brings more than the
limit by itself is refused. Import does not copy media, dispatch jobs or
recreate missing source provenance. Library documents are limited to 4 MiB in
the companion's compact JSON, which escapes non-ASCII text. Studio reads files
up to 64 MiB so that indentation can be removed. The entire review request must
also fit in 4 MiB of UTF-8. Before saving an export, Studio checks that it fits
with the initial review details. Each conflict choice takes more space. Studio
checks the request again before sending it. If it is too large, export smaller
projects separately. Applying an approved plan sends its identity and
confirmation without the library. Studio preserves the spelling of
floating-point values such as `1e+20` in the library so they stay compact and
keep their type. Export and import keep every digit of a whole number above
9007199254740991, such as a seed a script recorded: the page reads those
numbers exactly and sends them exactly. Choosing a new file drops the earlier
plan and its confirmation before the file is read, so a file that cannot be
read leaves nothing to import, and the same file can be chosen again after a
correction. Starting another review clears the old approval, even if the review
fails. Unresolved choices stay editable if the request is too large to send.
Check the new list of repairs and confirm the new plan. An import the companion
refuses takes its plan with it. Review the library again before another try.
Exports leave out each artifact's search text, which the companion derives from
the job that made it. One export holds at most 2,000 rows per collection, the
most one import accepts, and refuses beyond that or beyond 4 MiB, naming the
collection to split. Import keeps a reference only when it needs repair, once,
with its reason.

Save a durable grid as a named experiment to retain its definition, observed
cell outcomes and source references in the project library. Loading the
definition replaces the editable draft and axes and requires a fresh preview;
resuming a local run reads its existing jobs. An imported experiment can retain
its frozen definition while its original run is unavailable. Saving or importing
an experiment never submits those historical jobs again.

A request has a caller idempotency key and a server-issued identity. Repeat
requests must have identical bodies. After a lost response, reconcile by the
key; never invent a new key and resubmit an uncertain job. The companion
reconciles its submissions and other interfaces' jobs from driver queue and
history snapshots. External jobs contain only provenance the driver supplied,
so the companion refuses to retry one and the Queue offers no Retry for it:
reuse and review its workflow to run it again.
The companion issues each prompt identity (a UUID) before it submits, so a lost
or malformed acknowledgement reconciles through that prompt's exact history.

A job the driver no longer holds is settled once, from exact evidence: it is
missing from a successful queue snapshot and its own history lookup answers with
no entry. A queued job whose cancellation the driver acknowledged then becomes
cancelled. A job whose cancel was a queue deletion becomes lost, since that
deletion never said whether it removed anything. Any other such job becomes
unknown with the reason `absent_from_driver`. None of them is looked up again. The recent-history window is
never used as proof. The adapter halves that window when a response exceeds the
4 MiB budget and doubles it again after three pages in a row under half that
budget; a doubled window that overflows waits twice as long before the next try.
It also queries missing known prompts individually. A history failure shows a
warning while successful queue observations remain available. When the queue
response passes its budget, the driver stays connected, the queue shows
`over_budget`, and history reconciliation continues without settling absent
jobs. A driver row that cannot be read is skipped and counted in the driver
state, and a non-finite number in a driver response reads as null.

A 4xx refusal of a prompt marks its job failed with the failing nodes (node,
class, input and type only, and ComfyUI's own reason where checking a node raised
an error). A refused connection marks it failed too, because the
prompt was never sent. A 5xx, a lost response or an unreadable
acknowledgement stays unknown. A prompt the driver queued with node errors stays
queued with a warning: ComfyUI can queue a prompt and leave out an output whose
nodes failed validation. The viewer's status line and the Queue row then say so
in yellow, with the node, its input and what failed, while the job runs and after
it has ended, whatever its outcome. While the viewer has no output of the job to
show, its frame says that the job was queued without some of its outputs. In
Grids the cell says so below its heading, and the run counts such cells. Only a
job that Studio submitted has this warning. The driver state carries `code` and `since` while it is
unavailable, `queue.state`, the current `history.limit`, a count of skipped
driver rows, and the event watcher's state while it waits to reconnect.
Background failures are logged and retried with a growing pause of up to 30
seconds.

Events have durable cursors and server timestamps. A replay gap requires a new
snapshot. The snapshot is authoritative. The event feed is a notification log:
it names created jobs, operations and artifacts and the fields an update
changed. A field too large for an event is listed under `omitted_fields`; read
it from the snapshot or the record. Terminal job state never regresses; a late
submission response cannot replace a running state with queued. When the
driver's history or a cancel's outcome disagrees with a job that already
ended, the job keeps its state and records the driver's status and the cancel's
outcome beside it, once. A queue reply without both of its lists counts as no
snapshot, so nothing reads absent that cycle. A job reads
succeeded only once the companion has stored the outputs that the driver's
history lists for it, so a snapshot never shows a succeeded job without them.
Restarted in-flight operations become unknown and are never automatically re-executed.
Before a cancel Studio reads the driver's queue and history, but not its
telemetry, so neither a cancel nor the live progress waits for a Worker that does
not answer.
A cancel settles as cancelled only when the driver's prompt-specific route
acknowledged it while the job was queued and the prompt has left both the queue
and its history. Queue deletion, the fallback on a driver without that route,
never says whether it removed anything: the prompt may have started, or a
restart may have dropped it. Its job reads unknown, with a note saying so, until
the driver shows the prompt gone from both its queue and its history, and then
reads lost, never cancelled. Studio cannot tell whether a lost prompt ran
first, since the driver's history is bounded and can drop a finished prompt
before Studio looks; a lost job can be retried as a new job. A job with no queue
deletion behind it that the driver shows gone stays unknown, for the same
reason. A job an earlier release settled as cancelled this way keeps that
state. Running-job cancellation uses the driver's atomic
prompt-specific cancellation route when available. On a driver without that
route, a queued job falls back to queue deletion under the same cancellation
intent; a running job is refused, and its intent and every key that joined it
stay unspent. Studio skips the missing route for a minute after the driver
answers 404 or 405 for it, then asks again, so a ComfyUI updated under a
running Studio gains running-job cancellation without a Studio restart. The
adapter never falls back to a global interrupt. Each job retains one durable
cancellation intent, including after a lost acknowledgement or companion
restart. Repeating that intent cannot dispatch it again. A reviewed management
operation is single-use; its original request key reconciles the receipt. Fresh
execution requires a fresh review. A setup review hashes every listed file on
every host, a first Sol install review builds the wheels there, and an update
review reads each host, so a review can take minutes. The page waits for it
without a limit of its own and says so; stay on Operations meanwhile, because
Studio can apply only a plan the page received. A browser or a proxy can still
end a request that gets no answer for some minutes. Use `dgxm setup` or `dgxm
sol-install` on the driver then. Apply sends only the plan reviewed for the
action and values on screen: choosing another action, or a review that answers
after it, never leaves an earlier plan to apply. When the companion answers an
apply with a definite refusal (the plan is gone, was already used, needs a new
review, or its key belongs to another request), the panel frees itself for a
new review. For a first attempt it says the request was not applied. An answer
that leaves the outcome unknown keeps the request, and the button reads
"Reconcile retained operation". When that retry is refused, the panel does not
say the request was not applied: the earlier attempt may have run, and a
companion that started on a new state folder holds no record of it, so the
panel says to check the host itself. "Use its key and id" is off while an apply
is in flight or its outcome is unknown. The plan and full operation receipt
preserve every digit of integer literals. They can change how floats are
written. For example, `1e+20` appears as `100000000000000000000` and `1e+21`
stays in exponent form.

The capabilities response publishes the companion's request, event, console,
chart, thumbnail, page, preview, grid and `/object_info` limits in its `limits`
object. A JSON request and a driver response are limited to 4 MiB, except the
driver's `/object_info` schema, which has its own 16 MiB budget
(`object_info_bytes`); a refusal names the endpoint and its budget. The
companion's browser event feed replays at most 4,096 events and 8 MiB of event
payload (`event_count` and `event_bytes`), and each event is limited to 64 KiB
(`event_max_bytes`). A telemetry recording file holds at most 4 MiB. On two
Workers whose timing lists are full, that can be fewer than the default 60
samples: the recording then stops early, keeps the samples it has, and its
receipt reads `"stop_reason": "byte_limit"` with a message that gives the
count. Other limits are 400 browser console lines/128 KiB, 240 chart samples
and one hour, a 32 MiB thumbnail cache budget, a 64 MiB media display limit,
and 1,024 grid combinations. A media file streams at the browser's pace with no
total time limit; it ends only when the driver sends nothing for 20 seconds.
With the driver down, the file and thumbnail routes answer `driver_not_running`
or `driver_unknown` (503). Media reads from the driver (a file, a thumbnail
source, a Send to edit copy) run on a connection pool of their own, apart from
the one Studio reads the queue on, and at most 8 at once, so a browser that
stops reading can never block Studio's own reads; a ninth answers `media_busy`
(503) at once rather than waiting. Every companion error, including the 4 MiB
request limit and an unexpected failure, returns JSON `{"error": {"code",
"message"}}`. Workflow and draft import read files up to twice `request_bytes`
and refuse an encoded request above `request_bytes`.

Snapshots return compact windows of up to 200 rows per kind under a shared byte
budget, prioritizing unresolved jobs and reporting omitted counts. Job history
returns summaries; full job provenance and operation receipts load by identity
when opened or exported. Artifact lists omit only the derived search index.
Queue's search and the Gallery's search and Model filter match text in any
script. They ignore case for the letters a to z only. Record and history pages
are limited to 8 MiB, counted for records as the browser counts its window:
compact JSON in UTF-8. Cursors advance by actual returned rows. Artifact pages
list outputs with equal creation times most recently stored first, as snapshots
do. Record storage permits 2,000 editable records per kind. The browser bounds
loaded record windows and catalogs to 8 MiB and 2,000 rows, and the companion
refuses a save or a library import that would take a kind's catalog past that 8
MiB window before it commits. Remove in Library makes room under either limit.
A new record keeps one identity per form until its save is confirmed, so a
retried save that already committed reads as saved.

Studio decodes at most 16 megapixels (4096 x 4096 pixels) per image, for input
uploads and thumbnails alike, and checks that from the file header before it
decodes. Input uploads accept PNG, JPEG or WebP files of at most 2 MiB, keep
mask alpha, and store an orientation-normalized RGBA PNG with 8 bits a sample;
a larger image is refused with a request to downscale it. A 16-bit grey image,
such as a depth map, is scaled to 8 bits, so it keeps its shades but not its
finer steps. An EXIF block that cannot be read is ignored, and the image keeps
its pixels as they are stored. Send to edit stores its copy of an output the
same way, read from the driver's file, so the 2 MiB limit on what a browser
sends does not apply to it. The copy waits for one of the two decode slots that
thumbnails also use. Studio keeps one copy per output: Send to edit again on
the same output, while its copy runs or after, binds that copy and makes no
other. The page stops waiting for a companion request after 20 seconds, except
for the review of an operation or a grid, and the companion finishes a copy the
page stopped waiting for. So on a busy driver the first press can end with "The
companion did not answer within 20 seconds. It may still finish this request."
and the next press binds the copy it made. Before it binds a stored copy,
Studio asks the driver whether it still serves that file. When the driver
answers that the file is gone, as after a cleanup of ComfyUI's input folder,
Studio copies the output again into the same record. When the driver cannot be
asked, or answers anything but the file or that it is gone, Send to edit fails
and binds nothing. Thumbnails return at most 320 pixels per edge and run at
most two decodes at once. A 65 MiB ceiling on the normalized upload and on a
thumbnail's source file is only a backstop that no 8-bit image within the pixel
limit reaches. Live previews retain at most 16 identity-bound frames. Expanded
style text and complete submission previews each have a 4 MiB JSON budget.

Grid expansion is bounded before copying parameters. All cell previews and the
grid review commit together under a combined 32 MiB budget; failure leaves no
partial previews. Previews and jobs store each workflow once, so the budget
counts each distinct workflow once and each cell for its compiled prompt and
settings. The same budget bounds what submitting the grid writes: a job for each
cell and the grid run. Grids whose compiled prompt passes about 30 KB reach that
byte budget before 1,024 cells. Excluded cells are not expanded, so they have no
preview to inspect. Grid history and polling use compact views
under an 8 MiB budget, with full records fetched only for explicit export.
Random seeds honor the installed bounds of every input they reach and
JavaScript's exact integer range, so the generated seed can be reused without
rounding. Definitive pre-acceptance refusals release pending review controls.
Incomplete or malformed acknowledgements, authentication failures and transport
timeouts retain the exact request identity for reconciliation. Corrupt optional
draft or layout storage cannot clear that protection. Unreadable saved
operation, grid or import identities block new requests until the user checks
durable records and explicitly clears the unreadable entry. Storage access
failures leave authentication available in memory, but requests requiring a
saved recovery identity remain blocked. Malformed imported draft controls are
rejected before replacing the working draft. A 401 while polling returns to the
token form, because a restarted companion issues a new token. A sign-in link
from before a restart stops working the same way; `dgxm studio open` prints a
new one. Disconnect and forget token, in Settings, also lets go of what the
page held about the session: the job the viewer followed, the chosen result and
comparison, the asset editor's upload receipt and the drawn video posters. An
image chosen in the asset editor and a painted mask stay. Another token
accepted in the token form, after the companion refused the one the tab held,
lets go of the same things. Reconnecting to the same running companion with its
still valid token keeps them all. A reconnect reads the draft's inputs again
and is no draft change: Undo, the Workflow choice, the open Create tab and the
workflow JSON box on Layout stay as they were. Only the first read of a draft's
inputs fills that box, when it is empty, and opens All inputs in place of an
Inputs tab with nothing to show. If the session ends while Studio reads an
image or encodes a mask, it sends no upload. If it already sent the upload, the
reply attaches nothing and reports nothing. Choosing a replacement image
cancels any earlier pending choice, even if Studio refuses the new file. The
existing source and paint stay until a replacement loads. Closing the picker
without choosing a file leaves any pending choice alone.

Leaving Operations, Library or Grids keeps any saved pending request.
Responses to the closed panel leave the new panel's recovery details alone
and cannot start an export. Reconnecting while a job request is in flight
keeps Generate, Queue actions and reconciliation disabled until it finishes.
If the outcome remains unknown, use the retained request to check what ran.

When Operations, Library, Queue or Generate receives a receipt or a
definite refusal, Studio clears the saved request. If the browser refuses
removal, Studio tries to replace the matching entry with an empty marker.
If storage also blocks that change, Studio ignores the completed request
while this page stays open. Reloading may bring the old request back.
Check the companion's records before sending another request. If Queue
pauses after repeated cleanup failures, restore browser storage access.

A job the companion accepted is followed even when the status read just
after it fails; the next poll reads the status again. A workflow inspection or job review is discarded, with a
notice, when the workflow, its values or the connection change while it runs;
edits to other draft controls do not discard an inspection. The inspection Create
runs again after a value edit is dropped without a notice in the same cases, and
the next edit runs it again.

Snapshot refreshes preserve the event replay cursor so bursts spanning several
pages reach the console. Evicted replay gaps are labelled explicitly. Media
decoding failures retain a download action, and frame stepping waits for valid
duration and frame-rate metadata.

## Development

```sh
cd studio
npm ci
npm run check
npm test
npm run build
cd ..
python tools/gen_studio_inventory.py
python tools/gen_studio_inventory.py --check
python -m pytest -q tests/test_studio_inventory.py tests/test_studio_workflows.py \
  tests/test_studio_preview.py tests/test_studio_backend.py
python -m build
```

The checked-in Vite output is under `src/dgx_monarch/studio/static`, outside
ComfyUI's `WEB_DIRECTORY`. Both package formats include the compiled assets,
inventory and workflow catalog. The source archive also includes the complete
frontend source and lockfile. Builds do not download assets at runtime or use a
CDN. Release acceptance requires the full specification, not just these checks.

After each bundle build, regenerate `src/dgx_monarch/studio/resource_hashes.py`
and `web/js/dgx_monarch_presentation.js` with the inventory tool. Its literal SHA-256 table is covered by the Python source
manifest. Setup and update validation check the listed resource bytes;
source-sync cleanup permits those exact files only after verifying the reviewed
source digest. Extra files, changed assets and symlinks remain refusal cases.

## Troubleshooting

If the page is unavailable, start or recover the companion itself. A browser
cannot restart its entirely unavailable host. If only the driver is unavailable,
the page and durable records remain accessible. A stale telemetry timestamp is
not a live observation. If a schema changes, refresh capabilities and re-preview
the job; if a record revision conflicts, reload and explicitly reapply changes.
For startup, Host, Origin and token refusals, see
[TROUBLESHOOTING #123](TROUBLESHOOTING.md#123-studio-refuses-to-start-or-refuses-the-browsers-host-origin-or-token).
For the Driver not running panel, see
[#131](TROUBLESHOOTING.md#131-studio-shows-driver-not-running); for
`dgxm studio up` and the always-on Studio, see
[#132](TROUBLESHOOTING.md#132-dgxm-studio-up-refuses-or-the-always-on-studio-does-not-start);
and for a sign-in link or `dgxm studio tunnel`, see
[#133](TROUBLESHOOTING.md#133-the-sign-in-link-does-not-open-studio).

Do not delete state, resubmit uncertain jobs, bypass guards or restart Workers
as a connection-repair shortcut. An operation receipt reports only the boundary
that actually completed. A CLI exit code or a mocked test is not render fidelity
or hardware acceptance.
