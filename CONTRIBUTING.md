# Contributing

Keep each PR focused. Explain the problem, resulting behavior and validation.
Read the [developer skill](skills/dgx-monarch-dev/SKILL.md) for development or
the [setup skill](skills/dgx-monarch/SKILL.md) for installation.

## Set up a development environment

Follow the Torch-constraint procedure in
[docs/INSTALL.md](docs/INSTALL.md). Use `-e "$REPO_DIR[dev]"` in both the
reviewed dry run and the install command. Keep the temporary constraint
directory until installation finishes. The dev tools are listed in `pyproject.toml`.

Use the Python environment you selected throughout. Preserve ComfyUI's working
CUDA Torch build and the repository's exact Monarch pin; an older Monarch can
lack required APIs such as `concurrent_endpoint`. For development without a
GPU, follow the dependency setup in [.github/workflows/ci.yml](.github/workflows/ci.yml)
in a separate environment. Its CPU runner uses a CUDA-linked Torch wheel
because FakeTensor tests exercise CUDA device guards. This does not run GPU
workloads.

On Ubuntu, install `libcairo2` and `fonts-dejavu-core`, as CI does, for the
brand and card checks. In an environment without the dev extra's CairoSVG the
run leaves out `tests/test_brand_assets.py` and `tests/test_template_cards.py`
and names them at its end; rely on CI for those two files.

## Check your change

Run these from the checkout in the development environment for Python changes:

```bash
ruff check __init__.py src tests benchmark tools studio/tests
mypy -p dgx_monarch
bash scripts/test_cpu.sh
```

The wrapper runs ruff, mypy and the other CI gate checks that can run on
your box before the suite
([scripts/README.md](scripts/README.md#cpu-test-wrapper)); the two commands
above it also run alone. A green run covers those gates and the suite, not
all of CI: `tests/test_cpu_gates.py` names the steps only CI runs, and CI's
tools can be other versions than yours.
`DGXM_TEST_PYTHON` selects the interpreter. The wrapper uses this checkout's
source, preserves the caller's umask, defaults OMP/MKL to one thread and reports
the 25 slowest tests; its 120-second warning is advisory. Its `compileall` gate
isolates bytecode caches under a scratch `PYTHONPYCACHEPREFIX`, and the test
suite runs identically whether `PYTHONDONTWRITEBYTECODE` is unset or `1`.
`HYPOTHESIS_PROFILE=ci` uses deterministic generation without deadlines or an
example database. Bare pytest has different defaults.

CI runs the suite in three parts side by side, because one run of it takes most
of an hour there. `bash scripts/test_cpu.sh 1/3` runs the first part here
([scripts/README.md](scripts/README.md#cpu-test-wrapper)).

Choose additional checks based on the files and behavior you changed:

| Change | Validation |
|---|---|
| Documentation or comments | Run the affected documentation tests, check links and examples, and verify any source citations. No hardware run is needed for wording alone. |
| Nodes or browser UI | Run the node contracts and relevant UI tests; preserve saved-workflow compatibility. Check JavaScript syntax and segment mappings. Then regenerate and check the Studio inventory, as described below. |
| Workflow templates or model-file lists | Regenerate changed templates, then run the template checks and `python tools/check_artifacts.py --strict`. Fill each new manifest row from a public file that matches the tested file byte for byte, or mark it a placeholder with a note. Never invent a model hash. Then regenerate and check the Studio inventory. |
| Studio interface (`studio/`) | Follow the [Studio development steps](docs/STUDIO.md#development), which build the bundle and then regenerate and check the Studio inventory. After a visible Studio layout change, capture `docs/media/dgxm-studio.png` again as [BRANDING](docs/BRANDING.md) describes. |
| Logos or workflow cards | Run the brand-asset and template-card generators' checks. After a `dgxm top` layout change, run `python tools/gen_dgxm_top_image.py` and render `docs/media/dgxm-top.png` again as [BRANDING](docs/BRANDING.md) describes. |
| Runtime or distributed behavior | Run the CPU suite and relevant regression tests. A render-path change also needs an authorized hardware run before claiming it works on hardware. |
| Model adapters or topology | Run the required cross-rank and reference comparisons described below. CPU success does not establish model accuracy. |

The Studio inventory records the CLI flags, config fields, panel actions,
workflow templates and shared presentation rules that Studio presents, and the
hashes of the bundled frontend. A change to any of them, or to the Studio
frontend, makes it stale. Regenerate it, then check it:

```bash
python tools/gen_studio_inventory.py
python tools/gen_studio_inventory.py --check
```

Commit the regenerated `src/dgx_monarch/studio/data/*.json`,
`src/dgx_monarch/studio/resource_hashes.py` and
`web/js/dgx_monarch_presentation.js`, and the rebuilt bundle under
`src/dgx_monarch/studio/static/`, with the source change. Verify
`dgxm-studio --check` from both installed package formats after a Studio
change. [Studio acceptance](docs/STUDIO_ACCEPTANCE.md) remains separate from
CPU and mocked HTTP coverage.

CI still runs its full required checks for every PR. The workflows under
`.github/workflows/` are the complete command reference; their additional
checks include:

```bash
python tools/leak_check.py
python tools/repin_trust_citations.py --check
python tools/check_protected_tests.py --check
python tools/gen_templates.py --check
python tools/gen_brand_assets.py --check
python tools/gen_template_cards.py --check
python tools/check_artifacts.py --strict
python tools/gen_studio_inventory.py --check  # after regenerating it, as above
python -m compileall -q __init__.py src benchmark tests tools studio/tests
for script in scripts/*.sh; do bash -n "$script"; done
shellcheck scripts/*.sh
for asset in web/js/*.js; do node --check "$asset"; done
node tools/check_dgx_monarch_segments.mjs
```

Run `python tools/check_dependencies.py` in the test environment. CI runs
the same tool; see the [verified upstream exception](docs/TROUBLESHOOTING.md#109-pip-check-reports-cusparselt-is-not-supported-on-this-platform)
if it prints a known platform-tag failure. CI also checks the refusal ledger
and builds and inspects both package artifacts on x64. Its jobs are `lint`,
every check but the suite, once for each Python version; `unit`, the suite on
x64, one job for each Python version and part; `unit-arm64`, the suite on
Ubuntu 24.04 ARM64 with Python 3.12, also in parts; and `lint-and-unit`, which
passes only when `lint` and every `unit` job passed. To check the ledger locally, run
`PYTHONPATH=src python tests/test_refusal_classes.py --check`, the command CI
and `scripts/test_cpu.sh` run: it prints any difference and writes nothing.
After a reviewed change, regenerate the ledger with `--write` in place of
`--check` and review the diff in `tests/refusal_class_ledger.json`. An
unexpected diff must be resolved, not committed just to make the check pass.

### Test and citation maintenance

Tests must restore `os.environ`: use `monkeypatch.setenv` or, when the tested
code writes it, `isolated_environ`. The test guard reports and restores leaks.
Tests must also hand back the root logger, the `dgx_monarch` loggers and
`logging.disable` as they found them, and so must code that runs in the test
process: a second guard fails the test that leaves any of them changed, by
name, and restores them. Placeholder hosts such as `worker` skip DNS; the worker import policy resets
after each test. Synchronize processes through events with timeouts, not fixed
sleeps, and share expensive deterministic setup across tests.

Tests never touch the machine's own Worker. For the whole session `systemctl`,
`systemd-run`, `loginctl` and `journalctl` meet a stand-in that fails the test
(request `no_user_manager`, or put your own fake first on `PATH`). The session
runs with a private `HOME` of its own, holding links to `~/ComfyUI` and
`~/monarch-env` so the tests that find those checkouts still run; `git`
config, `~/.cache`, inherited `XDG_CONFIG_HOME`, `XDG_STATE_HOME`,
`XDG_DATA_HOME`, `XDG_CACHE_HOME`, `DGXM_CLUSTER_TOML`, and
`DGXM_FAMILY_MEMO_PATH` (redirected per test to `tmp_path`), and user
site-packages are cleared or absent there. It is
`/tmp/dgxm-h<pid>-<random>`: a session killed before it exits cleanly leaves
it behind, as it leaves the service guard's `dgxm-service-guard-*` folder; a
later session removes either once no session holds the lock file inside
it. Nothing may write
under the operator's own `~/.local/state/dgx-monarch`, `~/.config/systemd/user`,
`~/.config/dgx-monarch` or `~/.local/share/dgx-monarch`: an in-process file write,
metadata mutation, Unix socket bind, or SQLite connection targeting those folders
(including through symbolic links or supported `dir_fd` events, and starting before
session or module fixture setup) is refused and fails the test by name. A real actor
ledger that names the test process or one of its children, or a leaked live
`dgxm-actor-ledger` daemon thread, also fails the test by name. The verdict
stands for a test marked `xfail` too. What else changes there during a run is
listed once at its end, charged to no test, since a live Worker or another
test run on the machine writes there too. Listed: an entry added, removed or
changed directly in one of the four folders or in one of their subfolders
(including `os.open` relative to a `dir_fd`, whose CPython audit event carries no
folder, and child processes that resolve the operator home through the password
database when `HOME` is unset or overridden), and a change of the loop the actor
ledger names (the notice gives the loop before and after, each by pid and start
time). Not covered: writes through the `~/ComfyUI` and `~/monarch-env` checkout
links (which stand outside the four guarded live state folders), a file rewritten
in place two levels down or deeper, anything in the Worker's own `runtime`
and `hardware-evidence` folders, the ledger's lock file, and a rewrite of the
ledger that keeps the same loop, as the Worker's own heartbeat does. Stand in for
anything that starts the actor ledger tracker, a daemon thread that outlives its
test. Ranks that bind a port picked earlier
take theirs through `tests/rank_port_helpers.py`, which starts them again on a
new port when another process took it first.

Protected tests are listed in `tests/protected_test_inventory.json`. Their
digests cover normalized test source and the module-level helpers, fixtures,
marks and tables they use. After reviewing a deliberate change, run
`python tools/check_protected_tests.py --write`, include the inventory diff,
and list added, removed or changed protected tests in the PR. A digest detects
change; it does not prove equivalent coverage or track imported helpers,
conftest fixtures or runtime code. It counts the common ways a skip runs as the
module imports, as a tripwire and not a proof. These import-time skips are not
seen: one through `getattr(pytest, "skip")(...)`; one reached through an
attribute call on a module the test module imports, such as
`helpers.require()`; one reached through a class of the module, by its
constructor or a method called at import, that method used as a decorator, or
the class given as a metaclass; and one in a function or lambda that a module
function defines and calls itself.

For moved source or test citations, run
`python tools/repin_trust_citations.py --base <rev>` and review the
`docs/TRUST.md` diff. The optional `pre-commit install` hook runs the same
citation check as CI. Gate changes must also be reviewed against the numbered
invariants in [TRUST](docs/TRUST.md).

## Preserve the public API and dependency boundaries

The 1.x API must keep existing workflows loading. `NODE_CLASS_MAPPINGS` keys
and ordered input names, types and defaults are public API. Review
`tests/node_input_contract.json` and `tests/test_node_contract.py` when adding
a node or changing its definition. New inputs must be optional or hidden and
appended at the end. Patch releases fix bugs; minor releases add compatible
features. A breaking API change requires a major version and a migration plan.
See [versioning policy](docs/DESIGN.md#63-versioning-and-compatibility-policy).

Submit original work or material you have the right to contribute. Identify
external specifications, APIs or behavior that informed the change. Do not
copy or vendor dependency implementations; the compiled Studio bundle is build
output, listed in [LICENSE-NOTES.md](LICENSE-NOTES.md#studio-frontend-bundle),
and the one vendored source file, the MIT INT8 GEMM kernel, is listed under
[Vendored INT8 GEMM kernel](LICENSE-NOTES.md#vendored-int8-gemm-kernel).
xFuser remains external: it comes from the package index, and neither a
wheel nor dependency source belongs in the repository.

External contributions require a DCO sign-off on each commit with
`git commit -s`. There is no Contributor License Agreement. See
[LICENSE-NOTES.md](LICENSE-NOTES.md).

Keep machine addresses and other host-specific settings out of `src/`; use
`cluster.toml` or a fabric profile. Approximate caching or staleness
accelerators such as TeaCache are outside project scope.

## Pull requests and hardware validation

Add a changelog bullet as [Changelog entries](#changelog-entries) describes.
Document new failure modes in a numbered [troubleshooting entry](docs/TROUBLESHOOTING.md). A fix for
an upstream ComfyUI break follows [DESIGN §5.10](docs/DESIGN.md): add a behavioral
test for the affected stock API to `tests/canary/comfy_seam_contracts.py`.

Name the checks, hardware class, configuration and limits. Support correctness
claims with identity-gate results or fidelity measurements as required by
[ADAPTERS](docs/ADAPTERS.md). A new family's template-derived cases must run through the
[sweep harness](docs/SWEEP.md) on a real pair against a single-GPU reference.
Attach reviewed, sanitized results.

The public repository has no hardware-runner route. Follow the manual
[hardware-smoke contract](docs/THREAT_MODEL.md#github-actions-to-trusted-hardware):
use reviewed hand-run scripts and tools from this repository, with
operator authorization, exact source commit and manifest verification on every
host, and passive idle and ownership checks. CI, Actions runners and scheduled
jobs must never execute on protected hardware. A client must not stop persistent
Worker services as cleanup. Service stops or restarts require explicit
maintenance authorization and verified restoration.

Use the validation protocol in [VALIDATION](docs/VALIDATION.md), the
[sweep harness](docs/SWEEP.md) and the tools under `benchmark/` and `tools/`;
no archive or separate hardware-control repository is required. Keep
host-specific wrappers, configuration and raw evidence in a private workspace.
Review any wrapper before execution.

Keep raw evidence private. Record **NOT RUN** for a check without a clean
recorded run. Publish measured claims in [VALIDATION](docs/VALIDATION.md) with
the actual run date and settings; a documentation edit is not a hardware test.
Cross-rank agreement alone does not prove agreement with native ComfyUI.
Native latent RDMA remains off by default; actor messaging is the normal
return path. [Selected-rail qualification](docs/VALIDATION.md#native-rdma)
covers only its recorded scope, not untested cancellation or fabric-failure
recovery. Do not generalize one passing configuration to another workload.

### Reports from clusters larger than ours

The project runs two DGX Sparks. A cluster of three to eight Sparks, and any
other hardware DESIGN 2.2 lists in that tier, sits in the "designed for, needs community
validation" tier of [DESIGN section 2.2](docs/DESIGN.md#22-hardware-targets),
and it stays there whatever a report shows. Use the
[larger-cluster report form](.github/ISSUE_TEMPLATE/larger-cluster-report.yml)
to send one.

For the project to act on a report, it must carry:

- the versions: dgx-monarch, ComfyUI, torch, NCCL, torchmonarch and xFuser;
- the graph's shape: the family, quantization, canvas, frame count, steps,
  cfg, the LoRA count and strengths, and every Init node switch that differs
  from its default;
- the driver's own topology line, `render topology: ... (preset|auto: ...)`,
  and the full text of the refusal if there was one;
- the latent's sha256 from the rank stats, both on the layout under report
  and on a layout this project has validated, for the same graph and seed: a
  two-Spark pair on its `auto` layout, or one GPU with `mode=local`;
- the rank identity line (`cross-rank latent identity: ...`);
- at least two shapes or lengths, one of which needs a divisibility pad row
  where the family has that guard.

A render refused before sampling has no hash and no identity line. For such a
report send the full text of the refusal, and write
`n/a (refused before sampling)` for the hashes, the identity line and the
second shape.

Timings are welcome, with the box's clock state and whether the render was
cold or warm.

What the project does with a report:

1. A crash, a stall, or a refusal that should not happen is fixed where a
   reading of the code finds the fault, and the fix is held by CPU tests.
2. An `auto` row or fold changes only where the layout is exact by
   construction, which means it computes what a validated layout computes
   (for example a higher Ulysses degree whose heads tile and whose pad
   exclusion is the same), and at least two independent reports show a latent
   identical to a validated layout's. Such a row says in its note and in the
   docs that it rests on community runs and was not run on the project's own
   hardware.
3. Speed figures are recorded as reported, never as validated, and no
   default is chosen on speed alone.
4. A layout that changes the arithmetic, such as a cfg composite no row
   names, ring or hybrid attention on a padded sequence, or data parallelism
   on a packed family, never becomes a default on reports alone.

Two folds at four Sparks do not meet rule 2, and their notes and the docs say
so:

- MiniMax H3 folds into `uly4` (issue #188) on one report of a latent identical
  to a pair's `uly2` and one report of one-step checks within 0.10 of one GPU,
  which is closeness, not an identical latent. The maintainer allowed it as an
  exception for that case.
- A render whose sharded streams the driver can count folds into `uly4`, not
  `uly2+ring2`, for the families that
  [DESIGN 5.4](docs/DESIGN.md#54-topology--auto-mode) lists: since 1.5.0 where a
  stream would pad, since 1.5.1 also where none does. The layout is exact
  by construction, and each row is proved on CPU against stock at four ranks.
  One report backs it, for Krea2 INT8
  ([BENCHMARKS](docs/BENCHMARKS.md#a-third-report-release-150-on-four-sparks)).

Reports name nobody: the docs say "community four-Spark users" and state what
was read. A person is named only to credit an enhancement in the code. The
identity gate's first-use check compares renders on the reader's own mesh and
layout only; it never tests a layout against a validated one, so a report's
two hashes are the only check of that kind.

### Changelog entries

Give each change a user can see one bullet under `## [Unreleased]` in
[CHANGELOG.md](CHANGELOG.md); add that heading if it is missing. A change
earns a bullet when a user or operator would notice it: a new model,
workflow, node input, command, flag, refusal, Doctor row, metric or config
key; a fixed defect they could hit; a changed default, dependency pin or
ComfyUI minimum; or a new support or validation claim. Refactors, test-only
changes and doc wording fixes earn none.

Keep each bullet to two or three lines at 80 columns. Say what changed and
what the user does about it, in the active voice. Link the troubleshooting
entry, issue or doc section that holds the detail; the pull request keeps the
narrative, the test list and the measurements. A later pull request that
changes the same feature before release edits that bullet instead of adding
one.

At release, fold `[Unreleased]` into the version's section, grouped as
Everyday use, Installation and updates, Compatibility and verification,
Rendering, Operations, Development and Limits. Open it with an "Upgrading
from" paragraph when an update needs manual steps. Every user-visible change
keeps a clause; merge related bullets, fold internal work into one line per
group or drop it, and keep the section within about 200 lines.

## Release checks

Release maintainers must complete these checks on the intended release commit:

1. CI and the [ComfyUI canary](.github/workflows/comfy-canary.yml) pass against
   both ComfyUI master and the newest release tag.
   The canary checks node-pack import, schemas, adapters, bake/slab behavior,
   every committed template and the stock API contracts in
   `tests/canary/comfy_seam_contracts.py` on CPU. Run the full consent
   enumeration too, which CI leaves out:
   `DGXM_CONSENT_ENUMERATION_FULL=1 python -m pytest -q tests/test_no_material_consent_enumeration.py`
   reads every gate-ledger sequence of up to three events (about seven
   minutes on one core of a DGX Spark).
2. `python -m build` succeeds. Inspect both artifacts and install them only in
   disposable validation environments. The wheel contains the package and CLI;
   the source checkout provides the complete ComfyUI node pack. This project
   does not publish package artifacts.
3. Complete the authorized manual hardware checks above, including reference
   comparisons for render-path or topology changes. Preserve their scope and
   report anything unperformed as **NOT RUN**.
4. Fold `[Unreleased]` into the release section as
   [Changelog entries](#changelog-entries) describes, regenerate workflow
   templates, and check that dependency declarations and runtime checks agree.
   `dgxm update` changes only the exact torchmonarch pin and dgx-monarch, both
   with `--no-deps`; it must not replace Torch, NCCL, xFuser, yunchang or
   optional extras.
5. Follow the [developer skill's release checklist](skills/dgx-monarch-dev/SKILL.md#release-checklist)
   for the version, changelog, final node API review and source-install smoke.
   Tag only the checked commit and repeat the source-install smoke from that tag.

## Report a problem

Use the bug-report form with sanitized Doctor output, relevant Worker logs,
model, precision, topology and troubleshooting steps already tried. Follow its
redaction instructions before posting diagnostics.

Report security vulnerabilities through the private GitHub Security Advisory
process in [SECURITY.md](SECURITY.md), not a public issue. This is a
solo-maintainer project; responses are best effort, with security reports and
regressions on documented hardware paths taking priority.
