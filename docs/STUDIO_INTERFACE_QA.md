# Studio interface QA

Date: 2026-10-20; browser rows repeated on 2026-10-21, twice on 2026-10-22, on 2026-10-28 and on 2026-11-03, with two rows added on 2026-10-22, fourteen on 2026-10-28 and tester round 4 rows from 2026-10-30, checked again on 2026-11-03, on 2026-11-15 five apex review rows and the 26 browser rows again, on 2026-12-28 the 26 rows once more, with new checks, and on 2026-12-29 all of these but the apex review rows on the shipped bundle, with further new checks. Status: **scoped local validation; on 2026-12-29 the 26 browser rows, the nineteen checks of 2026-12-16, the eleven tester round 4 rows and the new checks ran headless on the shipped bundle, `index-CESGslym.js`, and passed; the five apex review rows last ran on the bundle of 2026-11-15, `index-BFnkXPeL.js`, and passed; the bundle with the review fixes of 2026-11-16, `index-Ct66OJHZ.js`, has no browser run; the three faults that the 2026-10-28 round found, the two of the 2026-12-28 round and the three of [2026-12-29](#browser-evidence-2026-12-29) are fixed; Studio's acceptance remains incomplete, as [Remaining acceptance](#remaining-acceptance) lists**.

The bundle this checkout ships, which `RESOURCE_SHA256` names, is
`index-CESGslym.js` with `index-BJcPSQ7P.css`. On 2026-12-29 the 26 rows, the
nineteen checks of 2026-12-16, the eleven tester round 4 rows and the new checks
all ran on it in one round and passed.
[Browser evidence, 2026-12-29](#browser-evidence-2026-12-29) has the readings and
the faults that were found on the bundles before it. It has not run with a live
ComfyUI; an earlier bundle, `index-DUvN6q0B.js`, did, in the narrow checks of
[2026-12-27](#checks-on-hardware-2026-12-27). Each note and round below names the
bundle it ran on.

Added 2026-12-01: the bundle of that day, `index-CtkGiVr7.js`, has no browser
run. In it a Queue row offers no Retry for a job another ComfyUI client queued,
and a job whose cancel was a queue deletion reads unknown, with a note, and then
lost, with Retry offered.

Added 2026-12-08: the bundle `index-DhEEb5uh.js` has no browser run either. Its
changes to the Operations panel, library transfer, grids, late replies, Undo,
dropdowns, the media type list and the reconnect with another owner token are covered by the frontend tests only.

Added 2026-12-16: the bundle `index-CxpVWZ6O.js`, which replaces it, ran the
nineteen checks of
[Operations and views checks, 2026-12-16](#operations-and-views-checks-2026-12-16)
headless in Firefox and passed. The 26 rows of the browser procedure are
**NOT RUN** on it.

The replacement bundle `index-OSCD-vDN.js` passed the same nineteen checks
with additional grid and library cases. The 26 rows of the separate browser
procedure remain **NOT RUN** on this bundle.

The bundle `index-DUxjudvi.js` passed the nineteen checks and
[additional checks for dropdowns and grid values](#dropdowns-and-grid-values-2026-12-16).
The separate 26 rows remain **NOT RUN** on it.

The earlier bundle `index-CNVU-JJp.js` passed the nineteen checks and
[75 additional assertions](#literal-dropdown-names-and-empty-choices-2026-12-16).
The separate 26 rows remain **NOT RUN** on this bundle.

The bundle `index-BatyBEbV.js` replaced `index-DZ4fiMNR.js`. Six checks
failed when Assets reopened during image replacement. The bundle after it,
`index-FSDPTsIv.js`, passed all 486 focused
[mask and session checks](#masks-and-session-recovery-2026-12-17).
The separate 26 rows remain **NOT RUN** on this bundle.

This pass inventoried every authored interactive control in `studio/src` and
traced its handler, conditional visibility, disabled state and recovery path.
The browser checks below used a disposable synthetic CPU fixture. Source
inspection and browser execution are separate evidence: this record does **not**
claim every control and state combination was manually exercised.

## Source coverage

At this audit snapshot, the Svelte sources contain 127 button tags, 32 selects,
54 inputs, seven textareas, 18 disclosure summaries, two links and two video
elements. These are authored tags, not runtime control counts: loops repeat
controls for inputs, artifacts, jobs, records, hosts and grid cells. Native video
controls and pointer interactions were reviewed separately. Later changes added
controls that these counts and this audit do not cover: the job review summary
with its record disclosure, Use this seed in the viewer footer and a second copy
action on gallery cards. The counts also predate these changes: the telemetry
panel and the event console lost their close buttons, Create gained Move up and
Move down for each applied style, Library lost its style mode select, and Grids
gained a how-to and a line that says why Validate every cell is disabled. The
2026-10-28 browser round ran rows on each control these changes added; this
source audit has not traced them.

| Surface | Controls and state branches inspected |
|---|---|
| Shell and connection | All eight routes; home; project selector; presentation; palette; telemetry and console toggles; console clearing; token form; reconnect; notices; cross-tab draft conflict; pending-request reconciliation and quarantine. |
| Palette and review dialogs | Search, navigation and operation choices, no matches, opening/closing, keyboard entry, focus restoration, consent, busy and unavailable states, expired review and retained request identity. Added after this audit and browser-checked on 2026-10-28: the job review opens with a summary, keeps the record closed, says why Submit is off, says when it has expired and closes after a submit, and the palette has a Load a workflow group. A refused or unknown submit outcome was not tried. |
| Generation | Workflow selection/import/export/undo; operation and seed choices; all five control sections; typed choices, numbers, booleans and text; required/unresolved fields; prompt bindings; style removal; lineage; submission review. Added after this audit and browser-checked on 2026-10-28: new drafts default to Random, seed fields say when review chooses their value, and the workflow list has a filter box with a Clear button and lists workflows in title order. |
| Workflow layout and App Mode | Prominence, labels, grouping and order; explicit rebinding; raw JSON repair; invalid JSON; metadata preservation; required unresolved selections; unchanged-source validation and intentional source edits. |
| Assets and LoRAs | File selection/replacement/clearing; input binding; mask size, brush, erase, all/clear and upload; stale upload completion; LoRA search, add/remove, strength, enable and reorder; insertion loader and consumer boundaries. |
| Output viewer | Fit, actual size, zoom, panning, fullscreen, metadata, download, reuse/edit/upscale, side-by-side/wipe comparison, difference disclosure, video playback, frame stepping, mute, loop, synchronization and decode failures. Added after this audit and browser-checked on 2026-10-28: the footer shows the recorded seed and Use this seed, and a failed job's status line shows its refusal class and reason, the driver's remedy or consent request, a troubleshooting link and Review consent. Grant and retry, which needs `--allow-management`, was not run. |
| Gallery | Search, media/sort and expanded filters; project membership; card actions; comparison; provenance/clipboard/download; virtual scrolling, pagination and bounded windows. Added after this audit and browser-checked on 2026-10-28: Copy seed and Copy named inputs replace the combined copy action. |
| Queue and runtime evidence | Search/state filters, refresh, job expansion, cancellation/retry availability, full provenance, evidence type and pages, recorded-fact disclosures and retained request identities. Added after this audit and browser-checked on 2026-10-28: rows show the recorded seeds, a 64 pixel output thumbnail and a failure reason, and the expanded row shows the full failure and its consent request. Review consent, tried from the viewer's status line, opens Operations with the job's request; matching it to pending requests was not run, since a companion without `--allow-management` reads no pending list. |
| Grids and Fleet | Axes and typed values; named styles; seed policy; exclusions; preview/confirmation/dispatch; saved runs and experiments; per-cell details; selective retries; manifests; Fleet task selection and evidence. |
| Operations | Capability selection, all parameter shapes, host add/remove, review, exact-plan consent, pending recovery, unavailable/refused states and full receipt disclosure/export. |
| Project library | All six record kinds; filtering, membership, apply/edit/export/save/cancel, revisions, bounded pages, merge/copy imports, conflict choices, source repairs and import uncertainty. |
| Settings and telemetry | Layout width, panel visibility, draft import/export, disconnect, capability disclosure, metric selection, sample inspection, table disclosure and history export. |

After this audit the viewer gained a job status line with a Queue link and a
step bar, and it now shows a finished job's result unless the user chose
another. The recent outputs strip shows thumbnails of job outputs only, and the
telemetry panel gained a row for this tab's job and keeps the raw sample
closed. The 2026-10-28 browser round ran rows on them, though not on the case
where the user chose another result; no source pass has traced them.

The control audit found and corrected stale workflow repair text, loss of typed
edits when validating unchanged source, incomplete project selectors, repeated
file-selection handling, multiline editing and record updates that could replace
saved content with an unrelated active draft. Grid definition edits invalidate
the confirmed preview. Full project catalogs are bounded and shared by client
and revision rather than fetched on every snapshot poll.

## Browser evidence

This section records the rounds up to 2026-10-22. The
[2026-10-28 round](#browser-evidence-2026-10-28) on the release candidate
follows it, with its own table, and the
[tester round 4 rows](#tester-round-4-checks-2026-10-30) follow that. The
[2026-11-03 round](#browser-evidence-2026-11-03) and its
[tester round 4 re-check](#tester-round-4-checks-again-2026-11-03) come next,
then the [2026-11-15 round](#browser-evidence-2026-11-15) of all 26 rows, the
narrower checks of [2026-12-16](#operations-and-views-checks-2026-12-16) and
[2026-12-17](#masks-and-session-recovery-2026-12-17), and the
[2026-12-28 round](#browser-evidence-2026-12-28) of all 26 rows, with its
[new checks](#new-checks-2026-12-28). The last of all 26 rows is the
[2026-12-29 round](#browser-evidence-2026-12-29), with its own
[new checks](#new-checks-2026-12-29). The narrow checks of
[2026-12-27](#checks-on-hardware-2026-12-27) ran with a live ComfyUI.

On 2026-10-22 all twelve rows below ran again on the bundle rebuilt after two
review fixes: Review generation takes empty text in a required input, and a
library import that the companion refuses with `record_window_limit` no longer
stays pending. The rows followed the
[browser procedure](../studio/tests/README.md#browser-checks).
The bundle was the set that `RESOURCE_SHA256` named on that date:
`index-BAFK232V.js`
(`2a35c594d11aff6563cfe2ec9b89982556580db46e08a889219a0e8e9b50f505`),
`index-DNoOs9Sm.css`
(`36e26466b55bed1f628f85576de439d43a6be8e2b1f862207e4e57604de0e25a`) and
`index.html` (`f122a293b96e90a39f28ee0cd9d47f05e901d083549e1523b0abf3541b5e1f5b`).
The companion served those bytes unchanged. The browser was Mozilla Firefox
158.0, build 20261007201254, headless on Ubuntu 24.04.5 LTS for arm64, driven
through WebDriver BiDi with real pointer and key input. The first ten rows ran
at 360×800, 390×844, 768×1024 and 1024×600 viewports, and the motion rows ran
again in a profile that reports reduced motion. The Sign-in link and Driver not
running rows ran at 1440×900 and 390×844, each with companions, a fixture and
new browser profiles of its own. No run logged a console message, and in each
of the six browsers the launch rows started, a capture self-test caught both a
`console.error` call and an uncaught exception. The results file holds every
measurement and names a screenshot for each row and viewport. It is kept in the
maintainer's private evidence store, outside the repository and the packages,
and its SHA-256 is
`3addd3b09e1fb092e2208e53b3b9cf44b4af594093eefe4175c03b52bd69cb8f`. Every row
passed at each viewport where its check applies. The video row first ran before
any fixture job had finished and found no video to play, a harness order, not a
Studio fault. It ran again after the generation row, and so did the Responsive
routes and Phone controls rows, so that they opened every route after jobs,
uploads, grids, presets and operation reviews existed. The results file holds
those later runs.

The first 2026-10-22 run used the launch bundle, `index-Db4Yq18N.js`
(`9bbb542027ab717e60a29b58f4d16beccd3b19ffa7a17d578fea70933ae61c34`), and
every row passed (results SHA-256
`7aaa73cb7f9e0edc5aad4875affd98f90139eaf65bd5fad35c75da434e4373c6`). Two
first attempts in that run failed because of the harness, not Studio: the video
row ran before any fixture job had finished, and the Sign-in link checks looked
for the stale-link sentence inside the token card instead of the page's error
notice.

The 2026-10-21 runs used earlier builds of the bundle. The first found the
video metadata panel at zero height at 1024×600; the viewer fix that the video
row describes was made, and the ten rows then passed on the rebuilt bundle
(results SHA-256
`4298bdb94bda062ccd2652648c9b1403e2df6379e4abbe943ac85ba25764797e`). Runs
before 2026-10-21 recorded no browser, browser version or bundle hash.

| Check | Observed result and scope |
|---|---|
| Responsive routes | All eight routes were opened at all four viewports after jobs, uploads, grids, presets and operation reviews existed. Page and main-content horizontal overflow measured zero for every route. Arbitrary user content and other expanded states remain additional combinations. The controls added since are measured in the 2026-10-28 round below. |
| Phone controls | At 360 and 390 pixels wide, all 34 visible inputs, selects and textareas across the eight routes used 16px text and at least 44px height. The rule applies up to 760 pixels wide, so the 768×1024 and 1024×600 viewports keep desktop sizing. Native phone operating-system behavior was not tested. |
| Palette and motion | The Load a workflow group came after this run; the 2026-10-28 round covers it. Palette search held focus two frames after a pointer click or Ctrl+K opened the palette, and took focus 3ms to 5ms after a scripted open. Escape closed the palette and returned focus to its button. The dialog and backdrop reveals were declared at 200ms, and the dialog's finished 201ms to 203ms after opening. With reduced motion enabled, neither animated. A disclosure-closing sample captured 35 to 39 frames with a longest interval of 17.1ms to 17.5ms in headless Firefox's software compositor; this is local interaction evidence, not a frame-rate guarantee. |
| Image previews | Portrait 120×480, landscape 480×120, square 256×256, wide 1024×64 and tall 64×1024 previews filled their frames at every viewport, with at most 0.053 percent aspect-ratio error and 0.017px centering error. |
| Image upload | At every viewport the uploaded portrait came back from the fixture as 120×480 RGBA, 230,400 decoded bytes, with pixels and file bytes identical to the source. |
| Mask alignment | Canvas bounds matched the source preview at every viewport. A pointer press at the canvas center gave a transparent box 32 or 33 pixels a side, `(44, 224, 76, 256)` at three viewports and `(43, 224, 76, 256)` at 390×844, centered within 0.03 pixels of the press. Center alpha was 0 and corner alpha 255, matching the inverse-alpha mask convention. |
| Video controls | A 2-second 24fps H.264 clip decoded, played, paused, muted and looped in the viewer. Frame stepping stayed disabled, because ComfyUI reports no frame rate for the videos it saves. Details opened the metadata panel at its full 260px at every viewport. The panel no longer shrinks, and in a short window the viewer column scrolls to it; before that fix the panel collapsed to zero height at 1024×600. This does not establish synchronization across codecs or real devices. |
| Generation activity | While a 30-second fixture job ran, the viewer border ran a 2.4-second opacity animation and passed clicks through to the viewer at every viewport. The logo animated at 768 and 1024 pixels wide; the phone layout hides it. Reduced motion stopped both. The status line and its sweeping bar came later; the 2026-10-28 round covers them, the still bar under reduced motion included. |
| Editing and saved state | Editing a reviewed two-cell grid removed its confirmation and submit control. Renaming a preset while a different draft was active kept the preset's original values. Enter kept two lines in the prompt field, also after a tab switch. |
| Operation review | The read-only version review and its durable record were opened at every viewport. No host operation was applied. The receipt list shows the oldest receipt first. |
| Sign-in link | Opening `sign-in.html` by its `file://` path connected the workspace without typing in 0.30 to 0.31 seconds. `location.hash` was empty, and the token the tab kept matched the companion's token file by SHA-256. None of the 30 requests recorded at each viewport carried the token in its request line or a `Referer` header; Firefox reported the document address with its fragment in that event, and a browser never sends the fragment. A reload stayed connected. After a restart, the old link showed the stale-link sentence in the page's error notice, above the token form. The closed profile's history database held one row for `token=`: the old link, visited twice, so the link stays in browser history. A companion started with `--allow-management` wrote no `sign-in.html` and showed the token form. |
| Driver not running | Against a closed driver port and a mode-0600 configuration whose `driver_command` is `echo start-the-fixture`, the page showed the Driver not running panel with that command, a source line naming the configuration file, the paragraph about another address and a disabled Review generation button, with no red banner, at both viewports. The catalog answered 503 with `driver_not_running`, and the restored draft waited uninspected. 1.78 seconds after the fixture listened on that port, the panel was gone, the button was enabled and the draft's three fields showed, without a reload; the catalog then answered 200. |

On 2026-10-22 the live service ran on the driver Spark of the maintainer's rig,
from the code of the `dgxm studio` launch, with a mode-0600 copy of
cluster.toml whose `[studio]` table named the driver at `127.0.0.1:8191`, port
8220 and the driver's start command. `dgxm studio up` wrote, enabled and
started `dgxm-studio.service`; a second `up` left the unit file unchanged,
issued a new token and started a new process. The unit file was mode 600 with
its marker line, loaded, active and enabled, with no drop-ins, no
`--allow-management` and no `Wants=`. Port 8220 belonged to its main process,
the token file and `sign-in.html` were mode 600 in a mode-700 directory, and
the journal named the address and both files but never the token. The
companion answered `/` with 200, its Content-Security-Policy and
`Referrer-Policy: no-referrer`. It refused a request without the token with
401 and the host name `localhost` with 403, reported the configured start
command and configuration file, and read the running driver as connected.
With its output sent to a file, `dgxm studio open` wrote the sign-in page and
printed its path, and against the real cluster.toml it named the fields that
differ. In a terminal it printed the link and opened no browser, because that
desktop opens `.html` files with another program than its web browser. The one
word acted as `open`. `--driver` beside the running unit, `token --value` to a
file and `tunnel` without a host refused with their texts. `tunnel studio-host`
and `tunnel` inside an SSH session printed the bound forward and no link.
`dgxm studio down` stopped and removed the unit and its link, left no token
file or page, and kept `studio.sqlite3` bound to the driver origin; a second
`down` changed nothing. No output, log or record held the token. The results
file is kept in the maintainer's private evidence store, and its SHA-256 is
`9b57551debc32d832399fa966151796d7c739f2c3e8596616b16fadd70a2d3f8`.
`dgxm studio token --rotate` and a restart after the process is killed are
**NOT RUN** on a rig.

Headless Firefox could not show Chromium or Safari behavior, native phone
operating-system behavior, native select pop-ups or video control internals, or
frame timing under hardware composition. The run set select values and fired
`change` instead of using the pop-up. Firefox 158 lacks `interpolate-size`, so
it never applies the disclosure transition, and the run could not show that
transition's reduced-motion change.

The earlier [acceptance record](STUDIO_ACCEPTANCE.md) separately records corrupt
request quarantine, invalid draft refusal, corrupt image/video errors, frame
controls before valid metadata, effective-setting reuse and keyboard recovery.
Those observations are not expanded into untested claims here.

## Browser evidence, 2026-10-28

On 2026-10-28 the twelve rows of the
[browser procedure](../studio/tests/README.md#browser-checks) ran on the release
candidate, and fourteen new rows covered the controls that had no browser row.
The bundle under test was the set that `RESOURCE_SHA256` named at commit
`0511b0f`: `index-CDzfDgak.js`
(`f8dc110216c2e7db8329981eacf18efcf40824a0e4718b857ba2dc0302ab2e9a`),
`index-iQ6-YgZG.css`
(`883db08d214e7c51dd3afb91989236d7f1d6aa08b6d996490dd50c2931b57225`) and
`index.html` (`455daffa9062a26f2b8b83172d98a5650eaaf0a106480c3c10028b43de878682`).
The round's companions for that bundle served those bytes unchanged. The browser
was Mozilla Firefox 159.0, build 20261022150525, headless on Ubuntu 24.04.5 LTS
for arm64, driven through WebDriver BiDi with real pointer and key input. Its profiles turned off
hardware video decoding, WebGL and GPU compositing, and no process the round
started could see a CUDA device. The rows ran at 360×800, 390×844, 768×1024 and
1024×600 viewports. The motion and job rows ran again in a profile that reports
reduced motion, a review waited out its expiry at 390×844 in a profile of its
own, and the Sign-in link and Driver not running rows ran at 1440×900 and
390×844 with companions, a fixture and new browser profiles of their own.

Most rows used the CPU fixture with a 30-second job, a 2-second 24fps 320×240
H.264 clip made for this round, and a companion on port 18221. That fixture has
no event socket and writes only successful history entries, so it cannot report
a step count or fail a prompt. The step bar, failure details, the Queue link and
App Mode with typed widgets ran instead against a QA-side subclass of the same
fixture, with its own companion on port 18225. This change commits that fixture
as `studio/tests/event_driver.py`, and the last re-run used it. For each
prompt it sends the events ComfyUI v0.43.0 sends: `execution_start`,
`executing` for node 1, `progress` 1 to 20 of 20 on node 1, `executing` for
node 2, which reports no progress, then `execution_success` or
`execution_error`. It fails a prompt that names one of two refusals built with
dgx_monarch's own refusal and consent builders, answers `/object_info` with the
recorded bundled schema and, as run here, returns PNG outputs only. For the large seed rows, a
prompt whose seed is 18446744073709551615 went straight to the CPU fixture's
`/prompt`, and the companion recorded it as an imported job.

No row logged a console message, and the browsers' own logs show no page error
besides the self-test's. In each of the thirteen browsers, a capture self-test
caught both a `console.error` call and an uncaught exception. A scan of the
evidence for the 18 owner tokens the browsers used found none outside the token
files. The results file holds every measurement and names a screenshot for each
row and viewport. It is kept in the maintainer's private evidence store,
outside the repository and the packages, and its SHA-256 is
`5bb8ac669b793811c4533e5a134e11e2eae1af31691f3dc479e3740ffe88a992`.

Six harness checks were wrong at first, and the results file marks each
correction. On the event fixture a job can read Running before the first sample,
since its start event arrives at once. Strip tiles past the strip's own scroll
edge stay unloaded by design, so the reduced-motion job rows at 360×800 and
390×844 ran again. A row that the snapshot holds is pinned in Queue without a
request. The rebuilt menu's scroll-box check now brings the whole card into view
first. The last re-run's class P text is the committed fixture's, and the job
listing that placed its oldest job stops at 200 rows.

The round found three faults from before this release train, and this change
fixes all three:

1. An open gallery Actions menu lay over its own Actions summary at every
   viewport, with no background, because `--panel` is defined nowhere. A real
   click on the summary landed on the menu, so it stayed open, and at
   768×1024 and 1024×600 the click ran Save output membership; an earlier probe
   ran Copy named inputs the same way. The menu now opens above the card's
   buttons on the surface color, at most 220 pixels tall, so it stays inside its
   card and the gallery's scroll box never clips it.
2. With saved styles, opening Grids' Saved prompt-style axes made the main area
   scroll sideways, by 71 pixels at 360×800 and 41 pixels at 390×844, because a
   style's record id cannot break and pushed Use as axis A and Use as axis B
   past the edge. The line now wraps anywhere.
3. Once later jobs pushed this tab's job out of the companion's 200-job
   snapshot, 205 of them here, the status line went empty, so a failed job's
   line, its failure text and its Open Queue link disappeared from Create while
   the job remained in Queue. The tracker read the followed job only from the
   snapshot. It now reads the job by its identity when a truncated snapshot
   leaves it out: once per snapshot while the job may still change, once after
   it has ended, and never while the snapshot carries it.

The first two fixes rebuilt the bundle as `index-DabLBaeh.js`
(`71af9af581370fd5bc5a6b7e938da9484e4f499f1a7529fd5f9d831e60cb41fc`),
`index-CEknEx1W.css`
(`c14bbf38052bfda21bf2e0e2866881b9883b63ec0363aac85a29050e4df45e09`) and
`index.html` (`ec5f0fcc86ad518187b35bff7118b714222bef37b0c891ee2b1a87e44da17aa8`).
The same toolchain writes the release candidate's bundle byte for byte from the
unchanged source, so the two style changes are the whole difference. A
companion started from this change's tree served the rebuilt bytes. On it the
Gallery actions row passed at the four viewports and 1440×900, and the style
axes, seeds, large seed, Responsive routes and Phone controls rows passed at
the four viewports, as did one full job at 390×844.

The third fix gave the bundle shipped then: `index-DVitiTw1.js`
(`8304db137947757aa73c228ce57d00f41a2682c0cfcfe310bb1488416c2b53ad`), the same
`index-CEknEx1W.css` and `index.html`
(`07d963762ba3cba985be4e02f024ae4e73420153ebdbd352981ed286d92af069`). Two
companions started from this change's tree served those bytes, one on the CPU
fixture and one on `studio/tests/event_driver.py`. On them the Viewer status
line, Step bar and Failure details and Queue link rows passed again at the four
viewports, with the telemetry row for this tab's job and Review consent, and
the Queue link passed with 45, 105 and 205 newer jobs at 1024×600.

| Check | Observed result and scope |
|---|---|
| Responsive routes | Page and main-content horizontal overflow measured zero on all eight routes at all four viewports, after jobs, failures, uploads, grids, styles, presets and operation reviews existed and with every disclosure closed. The newer controls fit their boxes: the status line was 16.5px tall for a finished job, the viewer footer kept its seed and buttons in view, and on the event fixture, with failed jobs, Create and Queue measured zero too, with a consent request's status line wrapped to 395px at 360×800 and Queue reason lines wrapped beside 64×64 pixel thumbnails. A new check of each control's right edge flagged two Grids buttons at 360 and 390 pixels wide inside the closed Saved prompt-style axes disclosure, which led to fault 2. |
| Phone controls | At 360 and 390 pixels wide, all 35 visible inputs, selects and textareas across the eight routes used 16px text and at least 44px height, one more than in the last run, on Create. The 768×1024 and 1024×600 viewports keep desktop sizing. |
| Palette and motion | Palette search held focus after a pointer click and after Ctrl+K, and took focus 2ms to 5ms after a scripted open. Escape closed the palette and returned focus to its button. The dialog reveal was declared at 200ms and finished 201ms to 216ms after opening; with reduced motion neither the dialog nor the backdrop animated. A disclosure-closing sample captured 35 or 36 frames with a longest interval of 17.2ms to 17.6ms. Firefox 159 still lacks `interpolate-size`, so the disclosure transition never applies. |
| Image previews | The five test images filled their frames at every viewport, with at most 0.053 percent aspect-ratio error and 0.017px centering error. |
| Image upload | At every viewport the uploaded portrait came back from the fixture as 120×480 RGBA, 230,400 decoded bytes, with pixels and file bytes identical to the source. |
| Mask alignment | Canvas bounds matched the preview. A press at the canvas center gave a transparent box of `(44, 224, 76, 256)` at 768×1024 and 1024×600 and `(43, 224, 76, 256)` at 360×800 and 390×844, centered within 0.022 pixels of the press, with center alpha 0 and corner alpha 255. |
| Video controls | The clip decoded, played, paused, muted and looped in the viewer. Frame stepping stayed disabled, because ComfyUI reports no frame rate for the videos it saves, and Details opened the metadata panel at its full 260px at every viewport. |
| Generation activity | While a 30-second job ran, the viewer border ran its 2.4-second animation and passed clicks through to the viewer at every viewport, and the logo animated at 768 and 1024 pixels wide. With reduced motion both stood still, and the status line's bar became a dim full-width bar at opacity 0.35. |
| Editing and saved state | Editing a reviewed two-cell grid removed its confirmation and submit control. Renaming a preset while a different draft was active kept the preset's values. Enter kept two lines in the prompt field, also after a tab switch. |
| Operation review | The read-only version review and its durable record opened at every viewport, and each new receipt joined the end of the list. No host operation was applied. |
| Sign-in link | The `sign-in.html` page connected the workspace without typing in 0.27 seconds at both viewports. `location.hash` was empty and the stored token matched the token file by SHA-256. None of the 42 and 30 recorded requests carried the token in its request line or a `Referer` header. A reload stayed connected, an old link after a restart showed the stale-link sentence above the token form, the closed profile's history held one `token=` row for the old link, visited twice, and a companion started with `--allow-management` wrote no `sign-in.html` and showed the token form. |
| Driver not running | With nothing on the driver port, the page showed the panel with `echo start-the-fixture`, the source line naming the configuration file, the paragraph about another address and a disabled Review generation button, with no red banner, and the catalog answered 503 `driver_not_running`. 1.77 and 1.78 seconds after the fixture listened, the panel was gone, the button was enabled and the draft's three fields showed without a reload; the catalog then answered 200. |
| Viewer status line | After Submit the dialog closed within 0.22 seconds and the line read Queued, then Running with the elapsed time as m:ss, counting from 0:00 or 0:01 to 0:28 to 0:31 on the companion's clock, beside a sweeping bar labelled "Job progress, no step count reported". It then read "Finished in 0:30", the driver's own start to end time, and the bar went away. The telemetry panel's "This tab's job" row matched the line while running and after, and its raw sample stayed closed. The shipped bundle repeated all of it at the four viewports. |
| Step bar | On the event fixture the line read "Running 0:02" with "step 2 of 20 on node 1" beside it, rising to step 20, with a determinate bar whose fill matched the step share of its 314 to 590 pixel track within 0.01 pixels. When node 2 began, the step text and the count went away and the bar swept until the job finished. The shipped bundle repeated it at the four viewports. |
| Newest result | Within 0.03 seconds of "Finished", the viewer showed the job's last stored output without a click, and the metadata panel named the job. The recent outputs strip held up to eight job outputs and no upload or mask, marked the one in view, and showed 128×96 thumbnails for images. A video tile showed the video mark and "Preview unavailable", because the companion makes thumbnails from images only, and tiles past the strip's own scroll edge waited, unloaded, as off-screen thumbnails do. |
| Review summary and expiry | The review opened on "Ready to submit. Confirm below." with the workflow, model files, seeds, prompt text, topology, checks still to run and "This review expires at 1:33:43 AM, 10 minutes after it was made. After that, review again." and similar, with the immutable record closed until opened. Submit stayed off with "Submit is off until you check the box above." until the box was ticked. A review left open past its 600 seconds then read "Blocked: this review expired at 1:29:52 AM.", its Expiry line turned to the past tense, and Submit stayed off with the expiry reason even with the box ticked. |
| Seeds | New drafts used the Random policy, with notes saying review chooses the seeds. After a run, the review's seed, the viewer footer, the Queue row and Copy seed's clipboard all held the same digits. Use this seed put them in the seed field with the Fixed policy and said so, and one Undo restored Random and the old value. |
| Workflow filter and palette | Create listed all 71 packaged workflows by title in title order. "flux" kept the six that match by title or file name, a filter with no match said so, Escape cleared the filter, Enter loaded the first "z-image" match while no packaged workflow was chosen and did nothing once one was, and Clear emptied the box and kept focus there. The palette showed its LOAD A WORKFLOW group with a hint on an empty search, listed the 14 matches for "wan", and loaded the chosen one in Create. |
| Prompt styles and Grids how-to | Create explained style order with its worked example. With two saved styles applied, the ends of the list had Move up or Move down off with "Already first" and "Already last", review showed "((a red fox, oil painting))", Move up turned it into "((a red fox)), oil painting", and Undo restored the order. Grids opened on its five-step how-to with empty value fields, and the line under Validate every cell named each missing or malformed value, and the missing workflow in a new profile, until the axis was valid. |
| App Mode inputs | At 1024×600, each of the 71 packaged templates opened Create on the Inputs tab with its App Mode inputs in the order of its layout, 8 to 21 inputs each, all typed controls and no alert, against the recorded schema; Flux 1 text to image did the same at the other three viewports. Against the CPU fixture, whose schema lacks the templates' nodes, Flux 1 text to image showed the same ten inputs in order, each marked as missing from `object_info`. |
| Failure details and Queue link | A class P refusal read "Failed after 0:10 · Refused, class P (physics): ..." with its first sentence, Open Queue and "Troubleshooting #135". A class C rescue added the consent request, the panel button's name, Review consent and why this companion cannot grant it; Review consent opened Operations on `consent.apply` with the job, model and consent id, and nothing was applied. Open Queue opened the job's row expanded with its summary in view within 0.33 seconds, a second visit to Queue opened no row, and the row showed the full refusal. With 45 newer jobs Queue turned to History page 2 for it; with 105, outside the first 100-row load, it pinned the row above the history from the snapshot. With 205, past the companion's 200-job snapshot, the release candidate's status line went empty (fault 3). On the shipped bundle it kept "Failed after 0:10" and its link after the tracker read the job once by its identity, and the link made Queue read the job by its identity and pin its row, open and in view within 0.32 seconds. |
| Queue thumbnails | With 30 to 37 rows, Queue fetched thumbnails only for rows within reach when it opened, and none for the 23 to 26 rows further down until scrolling brought them near. Where the page scrolls, at 360 and 390 pixels wide, a row's request began 135 to 193 pixels below the visible area. Where the main area scrolls, at 768 and 1024 pixels wide, it began only once the row was 8 to 66 pixels inside the visible area, so the 200 pixel margin does not reach inside the main area. Thumbnails measured 64×64 pixels. On the event fixture they showed the images; on the CPU fixture each job's newest output is its video, so its rows showed the video mark. |
| Large seeds | For the job with seed 18446744073709551615, Copy named inputs, Copy API prompt and Export provenance kept every digit: the 101-byte and 167-byte clipboard texts and the exported file, which holds the seed in the prompt and the effective prompt, parsed back to the exact number, with no rounded form. Copy seed wrote the digits alone and the viewer footer showed them. Reuse settings, from the card and from the viewer, refused with "Settings not loaded: 1.seed is 18446744073709551615." and why, Use this seed refused with its own message, and the draft stayed unchanged each time. |
| Gallery actions | Fault 1 above, on the release candidate at all four viewports. On the rebuilt bundle a real click on Actions opened the menu above the buttons, 8 pixels or more below the card's top, on an opaque background, and a second click on Actions closed it with no action and no clipboard change, at all four viewports and 1440×900. |
| Grids style axes | Fault 2 above, at 360×800 and 390×844 on the release candidate; the list fit at 768×1024 and 1024×600. On the rebuilt bundle the open list fit at all four viewports, with every Use as axis button in view and under the pointer. |
| Panels | The telemetry panel has no close button and the event console only Clear view. The footer's Telemetry and Console toggles showed and hid them with matching `aria-expanded`, and the Settings checkboxes did the same at every viewport. |

**NOT RUN:** a step count or a failure on the CPU fixture, which cannot produce
either; Grant and retry, which needs `--allow-management` and a host operation;
Reconcile in Queue for an unknown outcome; the review expiry at any viewport
but 390×844; and Chromium, Safari, physical phones, assistive technology and GPU
rendering, as before.

## Tester round 4 checks, 2026-10-30

Issue #116 lists a Studio tester's fourth round. Each change for it adds its
rows here, run headless against the CPU event fixture on the bundle that change
built. These rows check one change each, not a full round, so the
[browser procedure](../studio/tests/README.md#browser-checks) still lists the
rows of the 2026-10-28 round.

The validation rows ran on 2026-10-30 on `index-R1VZxs78.js`
(`1a96401ad171340a55e151b403978474431046453dd9c4405869bda173a52625`),
`index-Dzp3gAvP.css`
(`66451f61bfd3028a3ab81ae4ca76c78cce1698bf41166ba7fe916c6d2d03badf`) and
`index.html` (`50224c3d0a3d4223d4a2deca153a5e0eb93dea9ad16b54e2b52905cdb6a39291`),
in Mozilla Firefox 159.0, headless on Ubuntu 24.04.5 LTS for arm64, driven
through WebDriver BiDi with real pointer and key input, at 1440×900, 1024×600,
768×1024 and 390×844. `studio/tests/event_driver.py` served the recorded schema
of the packaged templates without `kromoss_bf16.safetensors`, so the packaged
Kromoss text to image template, loaded from the Create filter, showed the
tester's `3.unet_name: Value is not an available choice`. A second companion
served the dev bundle, `index-DOGuRWwd.js`, from the same fixture for the
height comparison. No row logged a console error or warning. The results file is
kept in the maintainer's private evidence store, outside the repository and the
packages, and its SHA-256 is
`807187da603fe272aa6ad0ae302b986baaaeece4e2beccece800997864cf8a91`.

The viewer, telemetry and video tile rows ran headless on 2026-10-30 on this change's bundle:
`index-DU5xDZ_U.js`
(`c27df9b2bb5a184f723501455376fecd7a81ee55650dde3894d41024993f959a`),
`index-DswKAz5H.css`
(`e5d45b1d5dd60b2780503ab2931f818ed3414a9c5bd456bc291eab8181c6ff11`) and
`index.html` (`b5c4c10bbae9b767ea4730b6a2fd6d0c922c57024ceb12632530d6f23c218b4c`).
A companion started from this change's tree served those bytes. The browser was
Mozilla Firefox 159.0, driven through WebDriver BiDi with real pointer, wheel
and key input, at 1440×900, 1024×600, 768×1024 and 390×844, and again at
1024×600 in a profile that reports reduced motion. A second companion served the
dev bundle at `e277238`, `index-DOGuRWwd.js`, for the before readings at
1440×900 and 1024×600.

The driver was a QA-side subclass of the CPU fixture. It sent a synthetic
two-host telemetry sample with placeholder host names and a readiness report
with an active mesh and render session, and it returned one clip per prompt
beside the PNG: the round's 2-second 128×96 H.264 and VP9 clips, a 4.2-second
640×360 H.264 clip, an audio-only MP4 and a file of MP4 header bytes and filler.
A 1600×1000 test pattern, uploaded as an input image, stood in for a large
output. No run logged a console message. The results file is kept in the
maintainer's private evidence store, outside the repository and the packages,
and its SHA-256 is
`939b7119b7a1e2c2fd73b7f10679fc6049db54d8aa3b3a7611c939e5d229048b`.

| Check | Observed result and scope |
|---|---|
| Resolved workflow issue (QA-09) | After the template loaded, Workflow needs attention listed the `3.unet_name` error. Typing 40 into steps sent one inspection, with steps at 40 in its values, and 0.77 seconds after the last key the check had ended with the error still listed, as a remaining error should be. Typing "kroma-v" into the focused unet_name select picked `kroma-v0.3.1-turbo-opd.safetensors`, Create sent one inspection with that file, and 442 ms after the change the card and the footer's issue line were gone and Generate was on. A job then ran to "Finished in 0:06" and the card stayed gone. |
| Invalid field summary (QA-08) | At load, Generate and Review settings were off, each with `aria-describedby` naming the summary, which read "Fix unet_name on node 3: Choose an available value." beside a Show field button that was on. From the Assets tab, Show field opened Inputs, scrolled the field list 908 pixels and focused the select, inside the list's visible box. With denoise at 5 and steps at 0 as well, the line named steps, and All 3 issues listed steps, unet_name and denoise, each with a Show field that stayed on. From the LoRAs tab, the Show field for denoise closed the list, opened All inputs and focused denoise in view. At 768×1024 and 390×844 Show field focused the select in view, and on a phone the line scrolls clear of the bottom navigation. At 1024×600 it focused the select, but the field list there is 20 pixels tall, on the dev bundle too, so the field stays partly hidden. No viewport scrolled sideways. At 1440×900 the field list is 116 pixels tall with the line against 181 on dev, since the line and the job category sentence take room. |
| Random seed field (QA-05) | A new draft under Random showed the seed field off, reading Random each run, with "Choose the Fixed seed policy to set this seed." A click and a typed 5 changed nothing. Fixed turned it into a number field holding 42 that took 123, and Random locked it again. After the job, Use this seed set Fixed and put the job's seed, 1308273264083596, in the editable field. |
| Job category (QA-02) | The select read Job category, with "Labels the job in Queue, the gallery and its record, while the workflow decides what runs." under it, named by its `aria-describedby`. |
| Send to edit | Bundle `index-CJY0lZqa.js` (`8f040e40c6ec6d4e3da8cc9b0aac789970ea9107b7874fe1a69178b08ae284b7`), `index-C_Y8FigT.css` (`4928dd9879020d7cd45433566c28335b4102077279e692f727c67e0afa0e31e8`) and `index.html` (`8a5bb97fc7d9f22041a625f9fcdcf6a41de19a594375d63aa996a511b39c44d5`), at 1440×900 and 390×844, with 2-second jobs. On `studio/tests/event_driver.py` serving the recorded bundled schema without `ConditioningZeroOut`, `TextEncodeMageFlowEdit` and `TextEncodeQwenImage21`, so that FLUX.3 Klein Base image editing is the one packaged editing workflow it runs, Send to edit on a FLUX.3 Klein Base text to image output opened no dialog. It loaded the editing workflow, set the Operation to Edit, opened Inputs with the prompt and bound a `studio/` copy to node 8's image, listed and valid, with the output and the copy in the lineage. The fixture's input store held the copy as an RGBA PNG with the output's pixels. One Undo restored the text to image draft. After a second Send to edit, Generate submitted the edit with the copy as node 8's image, and after Clear bound input on the Assets tab, Generate and Review settings were off with "Edit needs an image in the image input on node 8." under Generate once the five-second submit line cleared. With the full recorded schema, the dialog listed the six packaged editing workflows in title order with focus on the first, and the stored draft stayed the same while it was open and after Cancel. Choosing the masked RGBA reference edit bound node 6's image and left the mask loader on node 7 alone, and Send to edit on that edit's output kept the workflow with no dialog and added the new output and copy to the lineage. On `studio/tests/mock_driver.py`, which runs no packaged editing workflow, the dialog said why and named where editing workflows come from, with focus on Open Create, and the draft and the selected output stayed as they were. Pages and dialogs measured no horizontal overflow, and no console error appeared. The results file, kept in the maintainer's private evidence store, has SHA-256 `f604f08babf235d33dacb48a9aa6af7549d2d07a631f366cd26687dc5f07573a`. |
| Input pane width | Bundle `index-7Kng0dI4.js` (`37b3d360900beec2858062ad4ca4a5babfbf4fbe3ca347de602cf8c42891c459`), `index-B9Dz3Fwu.css` (`08669cb8ed1c350d74fd729d102927831b88a5690d15c28ad70736ec8bf992db`) and `index.html` (`22c87d0c9bed12d83a7de6bf0dc4b2d0020a8ac314f30f3823a3bf85fa1f2825`), against dev `16e481b` served from the same fixture. A draft imported through Settings held two lineage ids, a UUID and a 152-character id with nowhere to break, a 170-character workflow file name, and model file names of 145 and 127 characters added to the fixture's schema. On dev the lineage line ran 827 pixels past the scroll box at the default 340-pixel pane, 887 at the narrowest 280-pixel pane, 873 at 1024×600 and 780 at 390×844, so the box scrolled sideways, and LTX 2.5's frame rate label ran 28 pixels past it at 280 pixels. On the bundle, at 340 and 280 pixels on a 1440×900 viewport, at 1024×600 and at 390×844, no element or text of the pane passed its edge on Inputs, All inputs, Assets, LoRAs or Layout, for Krea 2 and for LTX 2.5 with its Duration fields, and the pane and its scroll box measured a scroll width equal to their width. Each id wrapped beside a Copy button whose title held the whole id; with the clipboard replaced by a recorder, Copy wrote the 152-character id exactly and said so. Clear lineage stayed in the pane and took the pointer at every size. The tab row keeps its own sideways scroll at 280 and 300 pixels, by design. Results SHA-256 `e6c53e3ae7212ef9c96f401ff348d4654ead0a8004bed53dc72e07b6c5025d79`. |
| Prompt fields | Same bundle and results file. On dev the Krea 2 template's Inputs tab showed two boxes called `text` and tagged STRING, 106 pixels tall at 1440×900, the first scrolling its text. On the bundle it showed Prompt and an Add negative prompt button, with `aria-expanded` false and the box's id in `aria-controls`, and no raw type on any field. The folded field showed only that button: it rendered no label, and its box computed `display: none`. The prompt box opened at its ceiling for the template's prompt, 30 percent of the viewport height, and scrolled as 14 more lines were typed: 270 pixels at 1440×900, 180 at 1024×600 and 253 at 390×844, each lower than the field list. Add negative prompt opened the empty box with the focus in it. All inputs showed Prompt and Negative prompt with the raw types, and pointing at a name showed its node, such as `CLIPTextEncode · text · node 5`. No console message appeared. |
| Short window and Show field | Same bundle and results file, against dev `16e481b`. Field list and prompt box, dev then bundle: at 1440×900 with the 340-pixel pane, list 127 and 280 pixels, prompt 106 and 270; at 1024×600, list 20 and 240, prompt 106 and 180; at 390×844, where the page scrolls, list 480 and 480, prompt 126 and 253. On the bundle the pane scrolls instead and its footer stays flush with the pane's foot. At 1024×600 the pane is 490 pixels tall, between the header and the status bar, because the tablet rule in `responsive.css` no longer holds it at 600 pixels; with that minimum the pinned footer sat under the status bar, and a click on Show field landed on the bar. With a missing model file the footer read "Fix unet_name: Choose an available value.", one row at 1440×900 and 390×844 and two at 1024×600, where dev read "Fix unet_name on node 3: Choose an available value." in two rows at each size. The Job category line, "Labels the job; the workflow decides what runs.", took one row at 1440×900 and 390×844 and two at 1024×600; dev's took two, three and two. From the Assets tab with every scroll at its top, Show field opened Inputs and focused the model field inside the list, clear of the footer and under the pointer, at all three sizes; on dev at 1024×600 the field ended outside the 20-pixel list and under the footer. Tab from the field before it moved the focus to the last field clear of the footer on Inputs at all three sizes and on All inputs at 1440×900 and 390×844; at 1024×600 the last All inputs box ended 7 pixels under the footer's top edge, where dev's ended under the footer on both tabs. Headless Firefox fires no focus events, even after `browsingContext.activate`, so the footer action's correction for that case, which waits for a focus to settle and scrolls a control left under the footer clear of it, is covered by its CPU test only. This host renders DejaVu Sans, a wide fallback font, so a narrower system font fits more on each row. |
| Wheel zoom | The test pattern opened in Fit at 15.8% to 21.4%. One wheel step up over it zoomed to 1.19 times that scale, and the pixel under the pointer moved at most 0.18 pixels along the axis the image then filled; along the other the image stayed centered. Ten more steps in and out, with the image filling the frame, moved that pixel at most 0.46 pixels. The zoom stopped at 800%, and below Fit the image sat in the middle of the frame within 0.01 pixels. While the pointer was over the image, the viewer column, the page and every other scroll box kept their positions. Over the toolbar, over the frame beside the image and over a video, a step down zoomed nothing and scrolled what holds the pointer: the viewer column, the main area for the toolbar and the frame at 768×1024, and the page at 390×844. Fit, 1:1, Zoom in and Zoom out read 100%, 100%, 125%, then 100% and 75%, as before. A drag of 80 by 50 pixels panned the zoomed image by exactly that, and Down, Down and Right scrolled the focused frame by 102 and 41 pixels. The reduced-motion profile gave the same readings. On the dev bundle a step down over the image scrolled the viewer column by 44 pixels at 1440×900 and 100 at 1024×600, and the zoom stayed at 100%. |
| Telemetry details | A new profile opened the panel with Detailed telemetry closed. The panel showed the job rows, "Readiness ! active" with "Attached mesh, Render session" 163 to 217 pixels below its top, and both host cards with all five readings. The readiness rows, the chart, Inspect sample and Export history stayed hidden. The panel's content measured 831 pixels at 1440×900, in a panel 792 pixels tall, against 1,589 on the dev bundle, which showed everything at once, and 397 against 1,099 at 1024×600. A click on Detailed telemetry showed the readiness rows with their sentences, the Host and Metric choices, the chart, Inspect sample and Export history, and the stored layout gained `"telemetryDetails": true` beside its width, showTelemetry and showConsole. A reload kept it open, and after a click closed it a reload kept it closed, with the other three keys intact. Every viewport and the reduced-motion profile gave the same results. |
| Video tiles | In Recent Outputs, the Gallery and Queue, the H.264 and VP9 clips showed 128×96 posters marked "▶ 0:02", and the 640×360 clip a 320×180 poster marked "▶ 0:04". Each poster's centre pixel read 236, 230, 110, a JPEG of the yellow, 255, 241, 2, that Firefox decoded at the centre of the clips' first frame. The audio-only file said "No thumbnail · 0:02", and the header-only file "Cannot play in this browser"; Firefox refused only that file, with MediaError 4. Image tiles kept the companion's thumbnails. Tiles beyond the near-viewport margin stayed unloaded, by design, and every other tile read the same at every viewport and with reduced motion. On the dev bundle every video tile said "Preview unavailable". |

**NOT RUN:** a refresh the companion fails or answers late, a field issue
inside a subgraph instance, arrow keys on a select, which left it unchanged in
this headless Firefox, and Chromium, Safari, physical phones and assistive
technology.

## Browser evidence, 2026-11-03

On 2026-11-03 the 26 rows of the
[browser procedure](../studio/tests/README.md#browser-checks) ran on the bundle
dev builds at commit `14d7e90`, which was then meant to be the release's. It is
not: the bundle was rebuilt on 2026-11-05 (`index-Bn-Upbjn.js`) and on
2026-11-07 (`index-D8bgqF8A.js`), and the commit `35bb775` of 2026-11-14, named
Release 1.5.0, carries the last of these. Neither of the two had a round of all
26 rows; `index-D8bgqF8A.js` served only comparison readings in November. The
next full round is that of [2026-11-15](#browser-evidence-2026-11-15), on the
bundle rebuilt that day. This round's bundle is the set that `RESOURCE_SHA256`
names at `14d7e90`:
`index-u89IKTnP.js`
(`8d2b9a6fa6c18847bb64f5d3cdef82d596303b5f1e79063b538b242dc6493bd0`),
`index-DZRUgSeS.css`
(`2b07ca82a5ce27a8f7853831d60d95e24ce8bd2040940d03a6e1ce79e0f9b854`) and
`index.html` (`e408cec995f6f6e5686efd0373c8a2ce00fe15a58a58e55c80e403f22c936c0b`).
`npm ci` and `npm run build` in that checkout wrote the same bytes, the
inventory check passed, and the round's companions served those bytes
unchanged. The browser was Mozilla Firefox 159.0.1, build 20261102214503, the
snap package, headless on Ubuntu 24.04.5 LTS for arm64, driven through
WebDriver BiDi with real pointer and key input. Its profiles turned off
hardware video decoding, WebGL and GPU compositing, and no process the round
started could see a CUDA device. The snap draws Studio's text in Noto Sans,
where the Firefox of the earlier rounds drew DejaVu Sans, so wrapped text can
take fewer rows than those rounds record. The rows ran at 360×800, 390×844,
768×1024 and 1024×600 viewports, and Gallery actions at 1440×900 too. The
palette and job rows ran again in a profile that reports reduced motion, a
review waited out its expiry at 390×844 in a profile of its own, and the
Sign-in link and Driver not running rows ran at 1440×900 and 390×844 with
companions, a fixture and new browser profiles of their own.

Most rows used `studio/tests/mock_driver.py` with a 30-second job and the
2-second 24fps 320×240 H.264 clip of the 2026-10-28 round, each session with a
fixture and a companion of its own. That fixture has no event socket and writes
only successful history entries, so the Step bar, App Mode inputs and Failure
details and Queue link rows, and the failure states of the Responsive routes
row, ran on `studio/tests/event_driver.py` with a 30-second job and the
recorded schema of the packaged templates. For the Large seeds row, a prompt
whose seed is 18446744073709551615 went straight to the CPU fixture's
`/prompt`.

No row logged a console message. In each of the ten browsers, a capture
self-test caught both a `console.error` call and an uncaught exception. A scan
of the evidence for the 14 owner tokens this round's companions issued, and 6
left by the earlier runs that day, found none outside the token files. Each row names its results files,
`<row>_<viewport>.json`, which list the row's screenshots. They and the merged
results file are kept in the maintainer's private evidence store, outside the
repository and the packages, and the merged file's SHA-256 is
`be658e0f5af70c3128cff2258407433b09b01d1d43136afbcfad9d2ae590c36e`.

A first attempt on the same bundle and browser stopped partway when the host's
desktop session closed and took its browsers down, which is no Studio fault.
In that attempt one harness check was wrong: the Queue link check at 205 newer
jobs read one 200-row page of the job listing to place the job, which that page
cannot hold, so the check failed while the row's other checks passed. This
run's check follows the listing's cursor. The first attempt's results agree
with this run's and are kept beside them; this record cites only this run.

The round found no Studio fault. Every row passed at each viewport where its
check applies.

| Check | Observed result and scope |
|---|---|
| Responsive routes | PASS. Page and main-content horizontal overflow measured zero on all eight routes at all four viewports, after jobs, uploads, grids, styles, presets and operation reviews existed and with every disclosure closed. On the event fixture, with failed jobs, Create and Queue measured zero too: a consent request's status line wrapped inside 314 pixels at 360×800, and Queue reason lines wrapped beside 64×64 pixel thumbnails. Evidence: `responsive_<viewport>.json` and `responsive_failure_<viewport>.json`. |
| Phone controls | PASS. At 360 and 390 pixels wide, all 34 visible inputs, selects and textareas across the eight routes used 16px text and at least 44px height, one fewer than in the 2026-10-28 run. The 768×1024 and 1024×600 viewports keep desktop sizing, where the rule does not apply. Evidence: `phone_controls_<viewport>.json`. |
| Palette and motion | PASS. Palette search held focus after a pointer click and after Ctrl+K, and took focus 3ms to 7ms after a scripted open. Escape closed the palette and returned focus to its button. The dialog reveal was declared at 200ms and finished 200ms to 217ms after opening; with reduced motion neither the dialog nor the backdrop animated. A disclosure-closing sample captured 35 or 36 frames with a longest interval of 17.2ms to 17.5ms. Firefox 159 still lacks `interpolate-size`, so the disclosure transition never applies. Evidence: `palette_<viewport>.json` in the default and the reduced-motion session. |
| Image previews | PASS. The five test images filled their frames at every viewport, with at most 0.053 percent aspect-ratio error and no centering error. Evidence: `image_previews_<viewport>.json`. |
| Image upload | PASS. At every viewport the uploaded portrait came back from the fixture as 120×480 RGBA, 230,400 decoded bytes, with pixels and file bytes identical to the source. Evidence: `image_upload_<viewport>.json`. |
| Mask alignment | PASS. Canvas bounds matched the preview. A press at the canvas center gave a transparent box of `(44, 224, 76, 256)` at 768×1024 and 1024×600 and `(43, 224, 76, 256)` at 360×800 and 390×844, centered within 0.022 pixels of the press, with center alpha 0 and corner alpha 255. Evidence: `mask_alignment_<viewport>.json`. |
| Video controls | PASS. The clip decoded, played and paused in the viewer, and Mute and Loop each changed state. Frame stepping stayed disabled, with "Frame stepping needs valid duration and frame rate; use native seek controls", because ComfyUI reports no frame rate for the videos it saves, and Details opened the metadata panel at its full 260px at every viewport. Evidence: `video_controls_<viewport>.json`. |
| Generation activity | PASS. While a 30-second job ran, the viewer border ran its 2.4-second animation and passed clicks through to the viewer at every viewport, and the logo animated at 768 and 1024 pixels wide; the phone layout hides it. With reduced motion both stood still, and the status line's bar became a dim full-width bar at opacity 0.35. Evidence: `generation_activity_<viewport>.json` in both sessions. |
| Editing and saved state | PASS. Editing a reviewed two-cell grid removed its confirmation and submit control and said "Grid definition changed. Validate every cell again before submission." Renaming a preset while a different draft was active kept the preset's values. Enter kept two lines in the prompt field, also after a tab switch. Evidence: `editing_saved_state_<viewport>.json`. |
| Operation review | PASS. The read-only version review and its durable record opened at every viewport, and each new receipt joined the end of the list. No host operation was applied. Evidence: `operation_review_<viewport>.json`. |
| Sign-in link | PASS at 1440×900 and 390×844. The `sign-in.html` page connected the workspace without typing in 0.28 seconds at both viewports. `location.hash` was empty and the stored token matched the token file by SHA-256. None of the 30 requests recorded at each viewport carried the token in its request line or a `Referer` header. A reload stayed connected, an old link after a restart showed the stale-link sentence and the token form, the closed profile's history held one `token=` row for the old link, visited twice, and a companion started with `--allow-management` wrote no `sign-in.html` and showed the token form. Evidence: `sign_in_link_<viewport>.json`. |
| Driver not running | PASS at 1440×900 and 390×844. With nothing on the driver port, the page showed the panel with `echo start-the-fixture`, the source line naming the configuration file, the paragraph about another address and disabled Generate and Review settings buttons, with no red banner, and the catalog answered 503 `driver_not_running`. 1.77 seconds after the fixture listened, at both viewports, the panel was gone, both buttons were enabled and the restored draft showed its inputs without a reload; the catalog then answered 200. Evidence: `driver_not_running_<viewport>.json`. |
| Viewer status line | PASS. Generate started the job with no dialog, and the submitted line named no job. The line read Queued, then Running with the elapsed time as m:ss, counting from 0:00 or 0:01 to 0:29 to 0:31, beside a sweeping indeterminate bar, then "Finished in 0:30", 16.5px tall, and the bar went away. The telemetry panel's "This tab's job" row matched the line while running and after, and its raw sample stayed closed. Under reduced motion the bar stood still. Evidence: `status_line_<viewport>.json` and `telemetry_job_<viewport>.json`. |
| Step bar | PASS. On the event fixture the line read Running with "step 2 of 20 on node 1" and so on beside the elapsed time, rising to step 20, with a determinate bar whose fill matched the step share of its 314 to 590 pixel track to within 0.001 pixels. When node 2 began, the step text and the count went away and the bar swept until the job finished. Evidence: `status_line_steps_<viewport>.json`. |
| Newest result | PASS. Within 0.02 to 0.11 seconds of "Finished", the viewer showed the job's last stored output without a click, and the metadata panel named the job. The recent outputs strip held up to eight job outputs and no upload or mask, marked the one in view, and showed 128×96 thumbnails for images and 320×240 posters marked "▶ 0:02" for the clip, where the 2026-10-28 bundle showed "Preview unavailable". Evidence: `newest_result_<viewport>.json` and `newest_result_steps_<viewport>.json`. |
| Review summary and expiry | PASS. Generate started a job with no dialog, and a line under the button said it was submitted, named no identifier and cleared itself 5.12 to 5.16 seconds later; a second Generate started another job the same way. Review settings opened on "Ready to generate." with the workflow, model files, seeds, prompt text, topology, one checks line and "This review expires at 4:33:04 PM, 10 minutes after Studio made it, because it records the driver's runtime as it was then." and similar, with no checkbox and the immutable record closed until opened; opened, it scrolled inside a short box. A style appended without its prompt input opened the dialog on "Choose an explicit prompt input for the selected styles." with Open Inputs, and no job started. A review left open past its 600 seconds at 390×844 then read "This review expired at 4:28:53 PM. Close it and generate again for a fresh one.", its Expiry line turned to the past tense, and Generate stayed off. Evidence: `review_summary_<viewport>.json`, `expiry_open_390x844.json` and `review_expiry_390x844.json`. |
| Seeds | PASS. New drafts used the Random policy, with "Random: each job gets new seeds. Review settings shows them before it starts." After a run from Review settings, the review's seed, the viewer footer, the Queue row and the clipboard after Copy seed in the gallery held the same digits. Use this seed put them in the seed field with the Fixed policy and said so, and one Undo restored Random. Evidence: `seeds_<viewport>.json`. |
| Workflow filter and palette | PASS. Create listed all 71 packaged workflows by title in title order. "flux" kept the six that match by title or file name, a filter with no match said "No packaged workflow matches this filter.", Escape cleared the filter, Enter loaded the first "z-image" match while no packaged workflow was chosen and did nothing once one was, and Clear emptied the box and kept focus there. The palette showed its LOAD A WORKFLOW group with "Type a title or file name to find a packaged workflow." on an empty search, listed the 14 matches for "wan", and loaded the chosen one in Create. Evidence: `workflow_filter_<viewport>.json`. |
| Prompt styles and Grids how-to | PASS. Create explained style order with its worked example. With two saved styles applied, the ends of the list had Move up or Move down off with "Already first" and "Already last", review showed "((a red fox, oil painting))", Move up turned it into "((a red fox)), oil painting", and Undo restored the order. Grids opened on its five-step how-to with empty value fields, and the line under Validate every cell named the missing workflow in a new profile, then no axis, empty, invalid, non-list and empty-list values and an empty style axis B, until the axes were valid. Evidence: `prompt_styles_<viewport>.json`, `grids_guide_<viewport>.json` and `grids_no_workflow_390x844.json`. |
| App Mode inputs | PASS. At 1024×600, each of the 71 packaged templates opened Create on the Inputs tab with its App Mode inputs in the order of its layout, 8 to 21 inputs each, all typed controls and no alert, against the recorded schema; Flux 1 text to image did the same at the other three viewports. Against the CPU fixture, whose schema lacks the templates' nodes, Flux 1 text to image showed the same ten inputs in order, each marked as missing from `object_info`. Evidence: `app_mode_recorded_schema_<viewport>.json` and `app_mode_fixture_schema_<viewport>.json`. |
| Failure details and Queue link | PASS. A class P refusal read "Failed after 0:10" with "Refused, class P (physics): CPU fixture: a synthetic class P refusal for the browser checks.", Open Queue and "Troubleshooting #135". A class C rescue added the consent request, the panel button's name, "Load with slab residency", Review consent and why this companion cannot grant it; Review consent opened Operations on `consent.apply` with the job, model and consent id, and nothing was applied. Open Queue opened the job's row expanded with its summary in view within 0.32 to 0.37 seconds, a second visit to Queue opened no row, and the row showed the full refusal. At 1024×600, with 45 newer jobs Queue turned to History page 2 for it; with 105, outside the first 100-row load, it pinned the row above the history from the snapshot; with 205, past the companion's 200-job snapshot, the status line kept "Failed after 0:10" and its link made Queue read the job by its identity and pin its row, open and in view within 0.33 seconds. Evidence: `failure_p_<viewport>.json`, `failure_c_<viewport>.json`, `consent_review_<viewport>.json`, `open_queue_page2_1024x600.json`, `open_queue_pinned_1024x600.json` and `open_queue_identity_1024x600.json`. |
| Queue thumbnails | PASS. With 37 and 40 rows, Queue fetched thumbnails only for the rows within reach when it opened, at most five, and none for the rest until scrolling brought them near. Where the page scrolls, at 360 and 390 pixels wide, a row's request began 135 to 193 pixels below the visible area. Where the main area scrolls, at 768 and 1024 pixels wide, it began only once the row was 8 to 66 pixels inside the visible area, as on 2026-10-28. Thumbnails measured 64×64 pixels. On the event fixture they showed the images; on the CPU fixture, where each job's newest output is its video, they showed posters marked "▶ 0:02". Evidence: `queue_thumbnails_<viewport>.json` in both sessions. |
| Large seeds | PASS. For the job with seed 18446744073709551615, Copy named inputs, Copy API prompt and Export provenance kept every digit: the 101-byte and 167-byte clipboard texts and the 1,528-byte exported file, which holds the seed twice, parsed back to the exact number, with no rounded form. Copy seed wrote the 20 digits alone and the viewer footer showed them. Reuse settings, from the card and from the viewer, refused with "Settings not loaded: 1.seed is 18446744073709551615." and why, Use this seed refused with "Seed 18446744073709551615 is too large for a draft field" and why, and the draft stayed unchanged each time. Evidence: `large_seed_<viewport>.json`. |
| Gallery actions | PASS at the four viewports and 1440×900. A real click on Actions opened the menu above the card's buttons, 8 pixels or more below the card's top and inside its card, on an opaque background, and a second click on Actions closed it with no action and no clipboard change. Evidence: `gallery_actions_<viewport>.json`. |
| Grids style axes | PASS. With saved styles, the open Saved prompt-style axes list fit at all four viewports with zero page and main overflow, and every Use as axis button stayed in view and under the pointer. Evidence: `style_axes_<viewport>.json`. |
| Panels | PASS. The telemetry panel has no close button and the event console only Clear view. The footer's Telemetry and Console toggles showed and hid them with matching `aria-expanded`, and the Settings checkboxes did the same at every viewport. Evidence: `panels_<viewport>.json`. |

**NOT RUN:** a step count or a failure on the CPU fixture, which cannot produce
either; Grant and retry, which needs `--allow-management` and a host operation;
Reconcile in Queue for an unknown outcome; the review expiry at any viewport
but 390×844; and Chromium, Safari, physical phones, assistive technology and GPU
rendering, as before.

## Tester round 4 checks again, 2026-11-03

On 2026-11-03 the eleven rows of the
[tester round 4 checks](#tester-round-4-checks-2026-10-30) ran again on the
bundle of the [round above](#browser-evidence-2026-11-03), from the same
commit and in the same Firefox 159.0.1 snap, headless and driven through
WebDriver BiDi with real pointer, wheel and key input. They ran earlier that
day than the round above. Each row used the fixture its change used, each
schema made again from the checkout's recorded schema and equal to the
2026-10-30 one: `studio/tests/event_driver.py` with 6-second jobs and the
recorded schema without `kromoss_bf16.safetensors` for the four validation
rows; for Send to edit, the event fixture with the full schema, the event
fixture with that schema less `ConditioningZeroOut`, `TextEncodeMageFlowEdit`
and `TextEncodeQwenImage21`, and `studio/tests/mock_driver.py`, each with
2-second jobs; the event fixture with the two long model file names added to
its schema for the input pane rows; and the QA-side subclass of the CPU fixture
with the synthetic two-host telemetry sample, placeholder host names and one
clip per prompt for the viewer, telemetry and video tile rows. These rows check
the bundle against what the 2026-10-30 rows recorded and make no new
comparison with a dev bundle. Every row passed, and no run logged a console
message. Each row names its screenshots, which sit beside the results file in
the maintainer's private evidence store, outside the repository and the
packages; the results file's SHA-256 is
`92ec8ee6603c4d1900d9d07a36f923fdfecb1fc59fe422983b62973011747411`.

| Check | Observed result and scope |
|---|---|
| Resolved workflow issue (QA-09) | PASS at 1440×900, 1024×600, 768×1024 and 390×844. After the template loaded, Workflow needs attention listed `3.unet_name: Value is not an available choice`. Typing 40 into steps sent one inspection with steps at 40, and 0.76 to 0.78 seconds after the last key the check had ended with the error still listed. Typing "kroma-v" into the focused unet_name select picked `kroma-v0.3.1-turbo-opd.safetensors`, Create sent one inspection, and 440 to 460 ms after the change the card and the issue line were gone and Generate was on. A job then ran to "Finished in 0:06" and the card stayed gone. Evidence: `01-template-loaded.png` to `11-use-this-seed.png` for each viewport. |
| Invalid field summary (QA-08) | PASS at the same four viewports. At load, Generate and Review settings were off, each with `aria-describedby` naming the summary, which read "Fix unet_name: Choose an available value." beside a Show field button that was on; the line no longer names the node since the input pane change. From the Assets tab, Show field opened Inputs, scrolled the field list 884 to 912 pixels and focused the select inside the list's visible box. With denoise at 5 and steps at 0 as well, the line named steps, and All 3 issues listed steps, unet_name and denoise, each with a Show field that stayed on; the Show field for denoise closed the list, opened All inputs and focused denoise in view. The field list measured 280 pixels at 1440×900 and 768×1024, 480 at 390×844 and 240 at 1024×600, where the 2026-10-30 run found 20. No viewport scrolled sideways. Evidence: `02-show-field-from-assets.png` to `05-show-denoise.png`. |
| Random seed field (QA-05) | PASS at the same four viewports. A new draft under Random showed the seed field off, reading "Random each run", with "Choose the Fixed seed policy to set this seed.", and a typed value changed nothing. Fixed turned it into a number field holding 42 that took 123, and Random locked it again. After the job, Use this seed set Fixed and put the job's seed, 16 digits each time, in the editable field. Evidence: `08-seed-fixed.png`, `09-seed-random-again.png` and `11-use-this-seed.png`. |
| Job category (QA-02) | PASS at the same four viewports. The select read Job category, with "Labels the job; the workflow decides what runs." under it, named by its `aria-describedby`; the input pane change shortened the 2026-10-30 sentence to this one. Evidence: the row's entries in the results file. |
| Send to edit | PASS at 1440×900 and 390×844. On the event fixture whose schema leaves FLUX.3 Klein Base image editing as the one packaged editing workflow it runs, Send to edit on a FLUX.3 Klein Base text to image output opened no dialog. It loaded the editing workflow, set the Operation to Edit, opened Inputs and bound a `studio/` copy to node 8's image, listed and valid, with the output and the copy in the lineage, and the fixture's input store held the copy with the output's pixels. One Undo restored the text to image draft. After a second Send to edit, Generate submitted the edit with the copy as node 8's image, and with that image cleared on the Assets tab, Generate was off with "Edit needs an image in the image input on node 8." and how to fill it. With the full schema, the dialog listed the six packaged editing workflows in title order with focus on the first, and the draft stayed the same while it was open and after Cancel. The masked RGBA reference edit bound node 6's image and left the mask loader on node 7 alone, and Send to edit on that edit's output kept the workflow with no dialog and added the new output and copy to the lineage. On `studio/tests/mock_driver.py` the dialog read "No workflow can edit this output" and said why, with focus on Open Create, and the draft and the selected output stayed as they were. Dialogs and pages measured no horizontal overflow. Evidence: `01-fixture-output-in-view.png` to `09-after-Open-Create.png`, `03-after-Send-to-edit,-one-candidate.png` to `18-image-input-cleared-on-the-Assets-tab.png` and `02-choice-offered.png` to `13-keep:-Send-to-edit-on-the-edit's-output.png`. |
| Input pane width | PASS at 1440×900 with the pane at 340 and 280 pixels, at 1024×600 and at 390×844, with the long lineage ids, workflow file name and model file names of the 2026-10-30 row. No element or text of the pane passed its edge on Inputs, All inputs, Assets, LoRAs or Layout, for Krea 2 and for LTX 2.5, and the pane and its scroll box measured a scroll width equal to their width. Copy beside the 152-character id wrote it exactly and said "Copied the whole id.", and Clear lineage stayed in the pane and took the pointer at every size. The tab row keeps its own sideways scroll at 280 and 300 pixels, by design. Evidence: `10-Inputs-340-top.png` to `11-Layout-280-end.png` at 1440×900, `10-Inputs-layout-top.png` to `10-Layout-layout-end.png` at the other sizes, and `30-ltx-Inputs.png` and `30-ltx-All-inputs.png`. |
| Prompt fields | PASS at 1440×900, 1024×600 and 390×844. The Krea 2 template's Inputs tab showed Prompt and an Add negative prompt button, with `aria-expanded` false and the box's id in `aria-controls`, and no raw type on any field. The folded field rendered no label, and its box computed `display: none`. The prompt box opened at its ceiling for the template's prompt, 270, 180 and 253 pixels, and kept that height and scrolled as more lines were typed. Add negative prompt opened the empty box with the focus in it. All inputs showed Prompt and Negative prompt with the raw types, and pointing at a name showed its node, such as `CLIPTextEncode · text · node 5`. Evidence: `01-krea2-inputs.png`, `02-krea2-all-inputs.png` and `03-prompt-grown.png`. |
| Short window and Show field | PASS at 1440×900, 1024×600 and 390×844. Field list and prompt box measured 280 and 270 pixels at 1440×900, 240 and 180 at 1024×600 and 480 and 253 at 390×844, the bundle readings of 2026-10-30, and the pane's footer stayed within a pixel of the pane's foot. With a missing model file the footer read "Fix unet_name: Choose an available value.", one row at 1440×900 and 390×844 and two at 1024×600. The Job category line took one row at all three sizes, where the 2026-10-30 run took two at 1024×600, because this Firefox draws Noto Sans, which is narrower than the DejaVu Sans of that run. From the Assets tab, Show field focused the model field inside the list, clear of the footer and under the pointer, at all three sizes. Tab to the last field left it clear of the footer on Inputs at all three sizes and on All inputs at 1440×900 and 390×844; at 1024×600 the last All inputs box ended 8 pixels under the footer's top edge, the gap the 2026-10-30 row records at 7 pixels. Evidence: `01-loaded.png`, `02-issue.png` and `03-show-field.png` for each size. |
| Wheel zoom | PASS at 1440×900, 1024×600, 768×1024 and 390×844 and in a reduced-motion profile at 1024×600. The 1600×1000 test pattern opened in Fit at 15.8% at 1440×900 and 1024×600, 16.7% at 768×1024 and 21.4% at 390×844. One wheel step up over it zoomed to 1.19 times that scale, and the pixel under the pointer moved at most 0.18 pixels along the axis the image then filled. Ten more steps in and out, with the image filling the frame, moved that pixel at most 0.46 pixels. The zoom stopped at 800%, and below Fit the image sat in the middle of the frame within 0.01 pixels. Over the toolbar, over the frame beside the image and over a video, a step down zoomed nothing and scrolled what holds the pointer. A drag of 80 by 50 pixels panned the zoomed image by exactly that, and Down, Down and Right scrolled the focused frame by 108 and 40 pixels, 120 and 40 at 390×844. Fit, 1:1, Zoom in and Zoom out read 100%, 100%, 125%, then 100% and 75%. Evidence: `qa01-1-fit.png`, `qa01-2-zoomed.png` and `qa01-3-below-fit.png`. |
| Telemetry details | PASS at the same four viewports and with reduced motion. A new profile opened the panel with Detailed telemetry closed. The panel showed the job rows, "Readiness ! active" with "Attached mesh, Render session" 163 to 217 pixels below its top, and both placeholder host cards with all five readings, while the readiness rows, the chart, Inspect sample and Export history stayed hidden. Its content measured 831 pixels at 1440×900, in a panel 792 pixels tall, and 397 at 1024×600, as on 2026-10-30. A click on Detailed telemetry showed the rest, and the stored layout gained `"telemetryDetails": true`. A reload kept it open, and after a click closed it a reload kept it closed, with the other three keys intact. Evidence: `qa06-1-collapsed.png` and `qa06-2-open.png`. |
| Video tiles | PASS at the same four viewports and with reduced motion. In Recent Outputs, the Gallery and Queue, the H.264 and VP9 clips showed 128×96 posters marked "▶ 0:02", and the 640×360 clip a 320×180 poster marked "▶ 0:04". Each poster's centre pixel read 236, 230, 110. The audio-only file said "No thumbnail · 0:02", and the header-only file "Cannot play in this browser". Image tiles kept the companion's thumbnails, and tiles beyond the near-viewport margin stayed unloaded, by design. Evidence: `qa07-1-recent-outputs.png`, `qa07-2-gallery.png`, `qa07-2-gallery-end.png` and `qa07-3-queue.png`. |

**NOT RUN:** the dev bundle readings, which the 2026-10-30 rows hold and this
re-check did not repeat; a refresh the companion fails or answers late; a field
issue inside a subgraph instance; arrow keys on a select; and Chromium, Safari,
physical phones and assistive technology.

## Apex review checks, 2026-11-15

The apex review of the 1.5 release found that a workflow Send to edit loads
kept the previous workflow's style input and LoRA insertion targets, so the
companion could refuse Generate over an input or node the new workflow does not
have. The fix starts a workflow loaded by Send to edit, the Workflow list or an
edited workflow JSON without them, and the companion now refuses a LoRA stack
on a workflow with no LoRA chain and no insertion boundary as `lora_binding`.
The independent review then asked for two notices: one naming the style input
or insertion boundary a load drops, and one saying when the LoRA stack will
replace a loaded workflow's own LoRAs. The full browser procedure then found
the recorded driver schema too old for three templates new in 1.5; recorded
again on ComfyUI 0.45.0, it showed Studio naming the prompt expander's patterns
and instructions Prompt, which was fixed, and it let Send to edit offer
MiniMax-H3-Image image editing as a seventh editing workflow, which the fifth
row checks. A later review widened that naming fix, so that a typed prompt
keeps its name through node-pack text nodes and Soft Switch, and the reviews
after it gave every stock text node a list of the inputs it passes on, kept a
negative prompt box's name, and let a reused job of a packaged workflow name
the same prompt as the workflow. These rows check those changes; the full
procedure ran too, in
[Browser evidence, 2026-11-15](#browser-evidence-2026-11-15).

The rows ran seven times on 2026-11-15, in Mozilla Firefox 159.0.1, headless on
Ubuntu 24.04.5 LTS for arm64, driven through WebDriver BiDi with real pointer
and key input, at 1440×900 and 390×844. Selects took their value through a
change event, since headless Firefox draws no native pop-up, and each JSON edit
went into the Layout box the same way. No screenshot was taken: each reading is
the page's state, the autosaved draft and the companion's job records. No run
logged a console error. Each round's results file is kept in the maintainer's
private evidence store, outside the repository and the packages.

- The first round ran the first two rows on `index-BERoqH-z.js`
  (`8783f2e35df91f3dd4950f0c73ae12b192af3237f2fe1ea8543e518f1d2825ab`), before
  the notices. A second companion served the dev bundle at `35bb775`,
  `index-D8bgqF8A.js`, for the before readings at 1440×900; every dev reading
  below is from that round. Its first Workflow list run at 1440×900 stopped at
  a script step, because Validate edited workflow returns Create to Inputs; the
  script then reopened Layout, and the run was repeated. Results SHA-256
  `375a82c7629330cacf0e6cf0b622c384229af700560eac73b7d3bb99c29c9652`.
- The second and third rounds ran all four rows on two earlier builds of the
  notices, `index-BijBSOvt.js` and `index-TUKjqnV0.js`, and passed. The first
  was superseded to keep each source module under 500 lines, and the second
  because its notice asked for an insertion boundary on a workflow with LoRA
  loaders of its own, where the companion refuses or ignores one. The second
  round's first LoRA slots run at 1440×900 stopped at a script step, because
  Enter in the workflow filter loads nothing once a packaged workflow is chosen;
  the script then chose through the select, and the run was repeated. Results
  SHA-256 `76f838a3d25d91e99d7c10a20eaad193fbc9fcc54c9aa0bfdc38b5ec1187835e`
  and `de2b603deb45e3c829d2a0ceb3f706f50a5dcc010e4856fcf084904fb864d09d`.
- The fourth round ran all four rows on `index-C-bf88vi.js`
  (`4d1337ad3193be91115ff824f74a548b6467ed7b9bcdf1cc86453db6bfc49951`), the
  bundle of the notices, against the 2026-10-20 recorded schema, and passed on
  every first try. It was superseded by the field naming fix. Results SHA-256
  `c7b5c3df8cd78d9d984f9272d37aebfec61aaf57fdd1c58e8deed4b6bfa239c0`.
- The fifth round ran all five rows on `index-O8HuyxL5.js`
  (`49d0928e355c9a50ccedd5a6f72ace0a301c01740de9f1fb0464be3e269e95d0`), against
  the schema recorded on 2026-11-15, and passed on every first try. It was
  superseded by the wider naming rule. Results SHA-256
  `389b758c6bc0a35362b7235969455e59019414e4fa2cf2fb71707dd81fa9054d`.
- The sixth round ran all five rows on `index-DFUxnqsH.js`
  (`2f989be06d7bfafdb4ea3082d6f6f1bae995123acb7287de4122c52250d661a0`),
  against the schema recorded on 2026-11-15, and passed on every first try. It
  was superseded by the rows for every stock text node and the review fixes
  after them. Results SHA-256
  `151909b98a388d84d10e29cf27944f19dc618d0fd55cf37a79ffe730fcf0aea5`.
- The seventh round ran all five rows on the shipping bundle of that day,
  `index-BFnkXPeL.js`
  (`4e272d22d305229fb86f0b8dfe6bcf41d7612b9718ade662ecaaa96395b23fd8`),
  `index-DZRUgSeS.css`
  (`2b07ca82a5ce27a8f7853831d60d95e24ce8bd2040940d03a6e1ce79e0f9b854`) and
  `index.html` (`3d4bda1ce0c9ecc3d2b3f4486e6d3d9f2a7700440c7ee4219b8f14fbaba94cd2`),
  against the schema recorded on 2026-11-15. Both companions, started from the
  change's tree, served those bytes; the served copies were kept and hash the
  same. Every run passed on its first try, and every branch reading below is
  from this round. Results SHA-256
  `98a88ecac0ff64d6e52b9f3d43796076c80efc4510a9025a17e1147dcd506727`.

`studio/tests/event_driver.py` served, with 2-second jobs, the recorded schema
of the packaged templates without `ConditioningZeroOut`,
`TextEncodeMageFlowEdit` and `TextEncodeQwenImage21`, so FLUX.3 Klein Base
image editing was the one packaged editing workflow it ran. The LoRA slots row
and the MiniMax-H3-Image edit row used a second fixture with the full recorded
schema, where the packaged LoRA workflows and all seven editing workflows run.

| Check | Observed result and scope |
|---|---|
| Send to edit with a style and an inserted LoRA | PASS at 1440×900 and 390×844 on `index-BFnkXPeL.js`, as on `index-BERoqH-z.js`, `index-C-bf88vi.js`, `index-O8HuyxL5.js` and `index-DFUxnqsH.js`. On FLUX.3 Klein Base text to image, a saved style, "ink wash, {prompt}", was appended with node 6's prompt as its input, and the LoRA stack held `your_first_lora.safetensors` behind a `DGXMonarchLoraLoader` boundary on node 9's model input. Generate submitted a job whose node 6 text began "ink wash, " and whose node 9 read its model from the inserted loader. Send to edit on that output loaded FLUX.3 Klein Base image editing with the Operation Edit, and the notice line ended "This workflow starts from its own values. Choose the prompt input for styles and the LoRA insertion boundary again." Prompt input read "Choose the prompt binding", Loader type read "Use existing chain" with no consumer ticked, and the autosaved draft held no style input, no insertion target and no id of the text to image graph; the style card and the LoRA stayed. Generate opened the review on "Choose an explicit prompt input for the selected styles." with Error code style_binding and Open Inputs, and no job started. With node 6 chosen, Generate opened it on "Choose an explicit LoRA loader type." with Error code lora_binding and Open LoRAs, and no job started; each button opened its tab. With the loader and node 14's model input chosen, Generate submitted the edit with the style, the inserted loader before node 14 and the stored copy as node 8's image. No page or review scrolled sideways. On the dev bundle the same steps left the old prompt input and the node 9 target in the draft while Prompt input read blank and Loader type read `DGXMonarchLoraLoader` with no consumer ticked, and Generate was refused with "Styles require resolved STRING workflow input bindings." and then "Insertion target must be a connected DGXM_MODEL input.". Evidence: the row's entries in the results file. |
| Workflow list and Validate edited workflow | PASS at 1440×900 and 390×844 on `index-BFnkXPeL.js`, as on `index-BERoqH-z.js`, `index-C-bf88vi.js`, `index-O8HuyxL5.js` and `index-DFUxnqsH.js`. With the same style input and boundary on the text to image draft, a reload kept both. Choosing FLUX.3 Klein Base image editing in the Workflow list started it with Prompt input at "Choose the prompt binding", Loader type at "Use existing chain" and neither control in the draft, and kept the style and the LoRA; Generate opened the review on the style refusal, and no job started. On the editing workflow, with node 6 as the style input, node 14's model input as the boundary and "a red fox, QA edit" typed as the prompt, Validate edited workflow on the unchanged JSON kept all three. After node 6's title changed in the JSON, Validate edited workflow showed Inputs with the graph's own prompt, Prompt input at "Choose the prompt binding" and no boundary, and kept the style and the LoRA; the notice the next row records said so, where `index-BERoqH-z.js` showed none. No page scrolled sideways. On the dev bundle the Workflow list kept the old prompt input and the node 9 target, Generate was refused with "Styles require resolved STRING workflow input bindings.", and the edited JSON kept the style input and the boundary. Evidence: the row's entries in the results file. |
| Notice for dropped controls | PASS at 1440×900 and 390×844 on `index-BFnkXPeL.js`, as on `index-C-bf88vi.js`, `index-O8HuyxL5.js` and `index-DFUxnqsH.js`. Choosing the editing workflow in the Workflow list with a style input and a boundary held set the notice line to "This workflow starts from its own values. Choose the prompt input for styles and the LoRA insertion boundary again.", and Validate edited workflow after a JSON edit set the same words. With only a style input held, a second JSON edit set "This workflow starts from its own values. Choose the prompt input for styles again." A reload and Validate edited workflow on unchanged JSON, which drop nothing, set no notice. Send to edit appends the same words to its own notice, as the first row records. Evidence: the row's entries in the results file. |
| Notice for a stack over a workflow's own LoRAs | PASS at 1440×900 and 390×844 on `index-BFnkXPeL.js`, as on `index-C-bf88vi.js`, `index-O8HuyxL5.js` and `index-DFUxnqsH.js`, on the fixture with the full schema. With `your_second_lora.safetensors` in the LoRA stack of FLUX.3 Klein Base text to image, choosing LoRA stack with low-RSS mode, whose own loaders hold `your_first_lora.safetensors` at 0.8 on node 9 and `your_second_lora.safetensors` at 0.5 on node 10, set the notice line to "This workflow has LoRAs of its own. At Generate, the LoRA stack replaces them by position, and those it does not reach run at strength 0. Remove the stack on the LoRAs tab to keep them." The stack stayed on the LoRAs tab. Generate submitted node 9 as `your_second_lora.safetensors` at 1 and node 10 at strength 0, as the notice says. After the stack entry was removed, Generate submitted the workflow's own LoRAs, node 9 at 0.8 and node 10 at 0.5. Back on the text to image workflow, with a `DGXMonarchLoraLoader` boundary on node 9's model input and `your_first_lora.safetensors` in the stack, choosing the same LoRA workflow set "This workflow starts from its own values. This workflow has LoRAs of its own, so the LoRA insertion boundary is cleared." followed by the stack sentence above, and asked for no boundary; Generate submitted node 9 as `your_first_lora.safetensors` at 1 and node 10 at strength 0. No page scrolled sideways. Evidence: the row's entries in the results file. |
| Send to edit into MiniMax-H3-Image image editing | PASS at 1440×900 and 390×844 on `index-BFnkXPeL.js`, as on `index-O8HuyxL5.js` and `index-DFUxnqsH.js`, on the fixture with the full schema. Send to edit on a MiniMax-H3-Image text to image output opened the choice with the seven packaged editing workflows in title order, MiniMax-H3-Image image editing fifth. Choosing it loaded the workflow with the Operation Edit and put a `studio/` copy of the output on node 11's image, the input its layout lists, listed and valid; the notice named node 11 of MiniMax-H3-Image image editing, and Generate was on with nothing under it about an image. Generate submitted the edit with the copy as node 11's image. No page scrolled sideways. Evidence: the row's entries in the results file. |

**NOT RUN:** 1024×600 and 768×1024; Import JSON, the command palette, Fleet
and a saved Library workflow, which load a workflow through the same inspection
as the Workflow list (a unit test holds Fleet's next step and the load notice
together); the dev bundle at 390×844; and Chromium, Safari, physical phones and
assistive technology.

## Browser evidence, 2026-11-15

On 2026-11-15 the 26 rows of the
[browser procedure](../studio/tests/README.md#browser-checks) ran on the
shipping bundle of that day, which `RESOURCE_SHA256` names at dev commit
`07cc6369`. (This record named the commits of a branch that dev took as that one
commit, so they are not in its history.) The bundle:
`index-BFnkXPeL.js`
(`4e272d22d305229fb86f0b8dfe6bcf41d7612b9718ade662ecaaa96395b23fd8`),
`index-DZRUgSeS.css`
(`2b07ca82a5ce27a8f7853831d60d95e24ce8bd2040940d03a6e1ce79e0f9b854`) and
`index.html` (`3d4bda1ce0c9ecc3d2b3f4486e6d3d9f2a7700440c7ee4219b8f14fbaba94cd2`).
`npm run build` in that checkout wrote the same bytes, the inventory check
passed, and every companion of the round served those bytes unchanged. The
browser was Mozilla Firefox 159.0.1, build 20261102214503, the snap package,
headless on Ubuntu 24.04.5 LTS for arm64, driven through WebDriver BiDi with
real pointer and key input. Its profiles turned off hardware video decoding,
WebGL and GPU compositing, and no process the round started could see a CUDA
device. The harness and its fixtures are the 2026-11-03 round's, with only
their folders changed, and the sessions, viewports and fixtures are the same:
the four viewports, Gallery actions at 1440×900 too, a reduced-motion profile
for the palette and job rows, the review expiry at 390×844 in a profile of its
own, and the Sign-in link and Driver not running rows at 1440×900 and 390×844
with companions, a fixture and new profiles of their own. The event fixture
served the driver schema recorded on 2026-11-15, on ComfyUI 0.45.0.

No row logged a console message. Fourteen capture self-tests, at the start and
end of each of the four session browsers and in each of the six launch-row
browsers, each caught both a `console.error` call and an uncaught exception. A scan of the evidence for the 14 owner tokens
this round's companions issued found none outside the token files, in 648
evidence files and the 51 browser-side files. Each row names its results files,
`<row>_<viewport>.json`. They and the merged results file are kept in the
maintainer's private evidence store, outside the repository and the packages,
and the merged file's SHA-256 is
`76e6d494628e0f9965a367d6b9b63b9253990d32e208c07617d4dea1a5410942`.

In a first attempt at this run every session stopped, or its row failed, at its
first file upload, because the browser-side copy of the fixtures had not been
made, and the snap browser reads files only from its own folder. Every process
was stopped, the copy was made, and the run started again from new profiles and
new companion state. No reading of that attempt is cited; its files, kept with
the evidence, are among the 648 the token scan read.

This is the day's fourth full run. The first, on `index-C-bf88vi.js`, passed every row but one: App Mode inputs at 1024×600, where three
templates new in 1.5 showed two inputs each as missing from `object_info`,
because the recorded schema of 2026-10-20 lacked their node classes. That run's
bundle and the dev bundle at `35bb775` behaved the same, and the companion's own
inspection gave the same answer, so the fault lay in the fixture. The schema was
recorded again on ComfyUI 0.45.0, which also brought out a field naming fault on
the H3-Image templates that was then fixed. The second run, on
`index-O8HuyxL5.js`, passed every row; a review then widened
the naming fix to node-pack text nodes and Soft Switch. The third run, on
`index-DFUxnqsH.js`, passed every row; the reviews then gave
every stock text node a list of the inputs it passes on and fixed three wrong
or missing names, which gave this bundle.
The superseded bundles of the day were `index-BERoqH-z.js`, `index-BijBSOvt.js`,
`index-TUKjqnV0.js`, `index-C-bf88vi.js`, `index-O8HuyxL5.js`,
`index-DFUxnqsH.js`, `index-DWF-livi.js` and `index-DpWxrJDL.js`; the last two
were built for review and ran no browser round. This record cites this run
only.

The round found no Studio fault. Every row passed at each viewport where its
check applies: 171 row results, 168 passing and three that record readings
without a verdict by design (Phone controls at 768×1024 and 1024×600, where the
phone rule does not apply, and the first half of the review expiry, whose
second half passed).

| Check | Observed result and scope |
|---|---|
| Responsive routes | PASS. Page and main-content horizontal overflow measured zero on all eight routes at all four viewports, after jobs, uploads, grids, styles, presets and operation reviews existed and with every disclosure closed. On the event fixture, with failed jobs, Create and Queue measured zero too: a consent request's status line wrapped inside 314 pixels at 360×800. Evidence: `responsive_<viewport>.json` and `responsive_failure_<viewport>.json`. |
| Phone controls | PASS. At 360 and 390 pixels wide, all 34 visible inputs, selects and textareas across the eight routes used 16px text and at least 44px height. The 768×1024 and 1024×600 viewports keep desktop sizing, where the rule does not apply. Evidence: `phone_controls_<viewport>.json`. |
| Palette and motion | PASS. Palette search held focus after a pointer click and after Ctrl+K, and took focus 4ms to 7ms after a scripted open. Escape closed the palette and returned focus to its button. The dialog reveal was declared at 200ms and finished 200ms to 202ms after opening; with reduced motion neither the dialog nor the backdrop animated. A disclosure-closing sample captured 35 or 36 frames with a longest interval of 17.2ms to 17.5ms. Evidence: `palette_<viewport>.json` in the default and the reduced-motion session. |
| Image previews | PASS. The five test images filled their frames at every viewport, with at most 0.053 percent aspect-ratio error and no centering error. Evidence: `image_previews_<viewport>.json`. |
| Image upload | PASS. At every viewport the uploaded portrait came back from the fixture as 120×480 RGBA, 230,400 decoded bytes, with pixels and file bytes identical to the source. Evidence: `image_upload_<viewport>.json`. |
| Mask alignment | PASS. Canvas bounds matched the preview. A press at the canvas center gave a transparent box of `(44, 224, 76, 256)` at 768×1024 and 1024×600 and `(43, 224, 76, 256)` at 360×800 and 390×844, centered within 0.022 pixels of the press, with center alpha 0 and corner alpha 255. Evidence: `mask_alignment_<viewport>.json`. |
| Video controls | PASS. The 320×240 clip decoded, played and paused in the viewer, and Mute and Loop each changed state. Frame stepping stayed disabled, with "Frame stepping needs valid duration and frame rate; use native seek controls", because ComfyUI reports no frame rate for the videos it saves, and Details opened the metadata panel at its full 260px. Evidence: `video_controls_<viewport>.json`. |
| Generation activity | PASS. While a 30-second job ran, the viewer border ran its 2.4-second animation and passed clicks through to the viewer at every viewport, and the logo animated at 768 and 1024 pixels wide; the phone layout hides it. With reduced motion both stood still, and the status line's bar became a dim full-width bar at opacity 0.35. Evidence: `generation_activity_<viewport>.json` in both sessions. |
| Editing and saved state | PASS. Editing a reviewed two-cell grid removed its confirmation and submit control. Renaming a preset while a different draft was active kept the preset's values. Enter kept two lines in the prompt field. Evidence: `editing_saved_state_<viewport>.json`. |
| Operation review | PASS. The read-only version review and its durable record opened at every viewport, and each new receipt joined the end of the list. No host operation was applied. Evidence: `operation_review_<viewport>.json`. |
| Sign-in link | PASS at 1440×900 and 390×844. The `sign-in.html` page connected the workspace without typing in 0.27 seconds at 1440×900 and 0.28 seconds at 390×844. `location.hash` was empty and the stored token matched the token file by SHA-256. None of the 30 requests recorded at each viewport carried the token in its request line or a `Referer` header. A reload stayed connected, an old link after a restart showed the stale-link sentence and the token form, the closed profile's history held one `token=` row for the old link, visited twice, and a companion started with `--allow-management` wrote no `sign-in.html` and showed the token form. Evidence: `sign_in_link_<viewport>.json`. |
| Driver not running | PASS at 1440×900 and 390×844. With nothing on the driver port, the page showed the panel with `echo start-the-fixture`, the source line naming the configuration file, the paragraph about another address and disabled Generate and Review settings buttons, with no red banner. 1.78 seconds after the fixture listened at 1440×900 and 1.77 seconds at 390×844, the panel was gone, both buttons were enabled and the restored draft showed its inputs without a reload. Evidence: `driver_not_running_<viewport>.json`. |
| Viewer status line | PASS. Generate started the job with no dialog. The line read Queued, then Running with the elapsed time as m:ss, counting from 0:00 or 0:01 to 0:29 or 0:30, beside a sweeping indeterminate bar, then "Finished in 0:30", and the bar went away. The telemetry panel's "This tab's job" row matched the line while running and after, and its raw sample stayed closed. Under reduced motion the bar stood still. Evidence: `status_line_<viewport>.json` and `telemetry_job_<viewport>.json`. |
| Step bar | PASS. On the event fixture the line read Running with "step N of 20 on node 1" beside the elapsed time, rising to step 20, with a determinate bar whose fill matched the step share of its track to within a pixel's millionth. When node 2 began, the step text and the count went away and the bar swept until the job finished. Evidence: `status_line_steps_<viewport>.json`. |
| Newest result | PASS. Within 0.02 to 0.07 seconds of "Finished", the viewer showed the job's last stored output without a click, and the metadata panel named the job. The recent outputs strip held up to eight job outputs and no upload or mask, marked the one in view, and showed 128×96 thumbnails for images and 320×240 posters marked "▶ 0:02" for the clip. Evidence: `newest_result_<viewport>.json` and `newest_result_steps_<viewport>.json`. |
| Review summary and expiry | PASS. Generate started a job with no dialog, and a line under the button said it was submitted, named no identifier and cleared itself 5.08 to 5.12 seconds later; a second Generate started another job the same way. Review settings opened on "Ready to generate." with the workflow, model files, seeds, prompt text, topology, one checks line and "This review expires at 1:30:15 PM, 10 minutes after Studio made it, because it records the driver's runtime as it was then." and similar, with no checkbox and the immutable record closed until opened. A style appended without its prompt input opened the dialog on its refusal with Open Inputs, and no job started. A review left open past its 600 seconds at 390×844 then read "This review expired at 1:26:44 PM. Close it and generate again for a fresh one.", its Expiry line turned to the past tense, and Generate stayed off. Evidence: `review_summary_<viewport>.json`, `expiry_open_390x844.json` and `review_expiry_390x844.json`. |
| Seeds | PASS. New drafts used the Random policy, with "Random: each job gets new seeds. Review settings shows them before it starts." After a run from Review settings, the review's seed, the viewer footer, the Queue row and the clipboard after Copy seed in the gallery held the same digits. Use this seed put them in the seed field with the Fixed policy, and one Undo restored Random. Evidence: `seeds_<viewport>.json`. |
| Workflow filter and palette | PASS. Create listed all 75 packaged workflows by title in title order. "flux" kept the six that match by title or file name, a filter with no match said so, Escape cleared the filter, Enter loaded the first "z-image" match while no packaged workflow was chosen and did nothing once one was, and Clear emptied the box and kept focus there. The palette showed its LOAD A WORKFLOW group on an empty search, listed the 15 matches for "wan", and loaded the chosen one in Create. Evidence: `workflow_filter_<viewport>.json`. |
| Prompt styles and Grids how-to | PASS. Create explained style order with its worked example. With two saved styles applied, the ends of the list had Move up or Move down off with "Already first" and "Already last", review showed each order's prompt text, and Undo restored the order. Grids opened on its how-to with empty value fields, and the line under Validate every cell named the missing workflow in a new profile ("Load a workflow in Create first. A grid varies the Create draft."), then no axis, empty, invalid, non-list and empty-list values and an empty style axis B, until the axes were valid. Evidence: `prompt_styles_<viewport>.json`, `grids_guide_<viewport>.json` and `grids_no_workflow_390x844.json`. |
| App Mode inputs | PASS. At 1024×600, each of the 75 packaged templates opened Create on the Inputs tab with its App Mode inputs in the order of its layout, 6 to 21 inputs each, all typed controls and no alert, against the schema recorded on 2026-11-15; Flux 1 text to image did the same at the other three viewports. Against the CPU fixture, whose schema lacks the templates' nodes, Flux 1 text to image showed the same ten inputs in order, each marked as missing from `object_info`. Evidence: `app_mode_recorded_schema_<viewport>.json` and `app_mode_fixture_schema_<viewport>.json`. |
| Failure details and Queue link | PASS. A class P refusal read "Failed after 0:10" with its refusal class and first sentence, Open Queue and "Troubleshooting #135". A class C rescue added the consent request, the panel button's name, "Load with slab residency", Review consent and why this companion cannot grant it; Review consent opened Operations on `consent.apply` with the job's request, and nothing was applied. Open Queue opened the job's row expanded with its summary in view within 0.32 to 0.33 seconds, and a second visit to Queue opened no row. At 1024×600, with 45 newer jobs Queue turned to History page 2 for it; with 105 it pinned the row above the history from the snapshot; with 205, past the companion's 200-job snapshot, the status line kept "Failed after 0:10" and its link made Queue read the job by its identity and pin its row, open and in view within 0.33 seconds. Evidence: `failure_p_<viewport>.json`, `failure_c_<viewport>.json`, `consent_review_<viewport>.json`, `open_queue_page2_1024x600.json`, `open_queue_pinned_1024x600.json` and `open_queue_identity_1024x600.json`. |
| Queue thumbnails | PASS. With 37 and 40 rows, Queue fetched thumbnails only for the rows within reach when it opened, at most five, and none for the rest until scrolling brought them near. Where the page scrolls, at 360 and 390 pixels wide, a row's request began 135 to 193 pixels below the visible area. Where the main area scrolls, at 768 and 1024 pixels wide, it began only once the row was 8 to 66 pixels inside the visible area, as on 2026-10-28 and 2026-11-03. Thumbnails measured 64×64 pixels. Evidence: `queue_thumbnails_<viewport>.json` in both sessions. |
| Large seeds | PASS. For the job with seed 18446744073709551615, Copy named inputs, Copy API prompt and Export provenance kept every digit: the 101-byte and 167-byte clipboard texts and the 1,528-byte exported file, which holds the seed twice, parsed back to the exact number, with no rounded form. Copy seed wrote the digits alone. Reuse settings, from the card and from the viewer, and Use this seed refused by name and left the draft unchanged. Evidence: `large_seed_<viewport>.json`. |
| Gallery actions | PASS at the four viewports and 1440×900. A real click on Actions opened the menu above the card's buttons, 8 pixels or more below the card's top and inside its card, on an opaque background, and a second click on Actions closed it with no action. Evidence: `gallery_actions_<viewport>.json`. |
| Grids style axes | PASS. With saved styles, the open Saved prompt-style axes list fit at all four viewports with zero page and main overflow, and every Use as axis button stayed in view and under the pointer. Evidence: `style_axes_<viewport>.json`. |
| Panels | PASS. The telemetry panel has no close button and the event console only Clear view. The footer's Telemetry and Console toggles showed and hid them with matching `aria-expanded`, and the Settings checkboxes did the same at every viewport. Evidence: `panels_<viewport>.json`. |

**NOT RUN:** a step count or a failure on the CPU fixture, which cannot produce
either; Grant and retry, which needs `--allow-management` and a host operation;
Reconcile in Queue for an unknown outcome; the review expiry at any viewport
but 390×844; and Chromium, Safari, physical phones, assistive technology and GPU
rendering, as before.

## Review fixes, 2026-11-16

Four Studio changes made after the review of the 1.5.0 diff have unit and
companion tests and no browser run. **NOT RUN** in a browser: the Output line
for Save Video at format auto with the ProRes codec, which now reads MOV; the
refused-draft button for a value of a node inside a subgraph or of a dotted
dynamic input, which now opens All inputs; one Undo after Set up Fleet in
Create, which now brings back the old workflow with its own Job category, and
a refused Fleet load, after which Undo restores what it did before; and Send to
edit on a driver slow enough that the browser stops waiting, then pressed
again, which binds the one copy the companion made.

## Operations and views checks, 2026-12-16

Nineteen browser checks covered Operations, library transfer, grids, the output
library and Create on 2026-12-16 on the bundle `index-CxpVWZ6O.js`
(`3bad1f6960b33e9107719e48852a7a3349f47f239b023c25977d54d2c1eed02a`), in
Mozilla Firefox 162.0, headless on Ubuntu 24.04.5 LTS for arm64, driven through
WebDriver BiDi with real pointer and key input at 1440×900. Selects took their
value through a change event, since headless Firefox draws no native pop-up.
No screenshot was taken and no output picture or video was opened: each
reading is the page's state, the tab's session store, a request the page made
or a file it wrote. For row 9 the page's own `fetch` was wrapped, to read the
body of each grid preview request. The run made 132 readings and all passed.
The results file is kept in the maintainer's private evidence store, outside
the repository and the packages; its SHA-256 is
`7bcec24621209c7df0cff2570e2554328b0b897549639298f371d0acb6648ed4`.

This is the second run of the day. The first ran the same rows on
`index-BE3k6c6b.js` and passed with 121 readings. For 1.5, the first run
checked the box only after focus left it and found the seed 1. A
frontend test then showed that the box showed 1.5 while it had the cursor and
the grid held 1, with nothing on the page to say so. That was fixed, the fix
changed the bundle, and the whole run was made again. A rehearsal of the whole
run came before the first run, and rehearsals of row 9 alone came before the
second.

Two companions served the bundle. One ran on `studio/tests/mock_driver.py`
without management. The other ran with `--allow-management` on
`studio/tests/event_driver.py` with the recorded schema and, for this run,
stand-ins for the driver's two consent routes. The consent and gate rows cannot
run without management. The only operations applied there were `consent.apply`
and `gate.last`, and both reach the fixture alone; on the first companion only
`diagnostics` and `diagnostics.capabilities` were applied. Where a row needs a
slow or cut connection, a network intercept held or failed the request, or
held the companion's answer. Chrome, Safari and physical devices are
**NOT RUN**.

| Check | Result |
|---|---|
| 1. A review in flight, then another operation chosen from the command palette | PASS. The second operation's fields showed at once with no plan and no Apply, and stayed so after the first review answered. |
| 2. A reviewed plan through a reload, a changed field and a companion restart | PASS. The plan came back after a reload with Apply on. A changed field took the plan and Apply away. An Apply with the companion stopped left "Reconcile retained operation"; the plan and that button came back after the restart and the new owner token, and the reconcile was accepted on the same state folder. |
| 3. A gated plan and its receipt that hold seed 18446744073709551615 | PASS. The `gate.last` plan, the receipt on screen and the exported file held every digit. The fixture writes no gate report, so the gate settled as unknown. |
| 4. Export of a library and of a receipt | PASS in Firefox. A library of about 3 MB and a receipt arrived whole, with the size and SHA-256 of the page's own data, though the link was released about one second after it was made. Chrome **NOT RUN**. |
| 5. Library import after a confirmed file | PASS. A broken file, and a file over the 4 MiB limit, left no Import, named no library and sent no request. The same file chosen twice in a row was read twice. |
| 6. The output library after Reconnect | PASS. The list was read again after Reconnect from the status bar, and not before it. |
| 7. A dropdown whose saved value is gone | PASS. It showed "Choose an available value", not a blank box, and Generate stayed off until a value was chosen. |
| 8. Ctrl+K | PASS. Nothing opened on the Connect screen. A second Ctrl+K on the open palette emptied the search box and logged no error. |
| 9. The grid's base seed box | PASS. `1.5` typed key by key left the box showing 1.5 and the grid holding 1, the whole number the typing passed through. The line beside Validate every cell named the box, the text and that seed, the button was off, and neither a click that left the cursor in the box nor Enter sent a request. Once the box was left it showed 1, a line said that it did not take 1.5, and Validate every cell sent base seed 1. A pointer press on the button while the box showed 1.5 took the cursor out of the box and then validated with base seed 1, with that line beside it. `-1`, an emptied box, and `-1` and `1.5` put in whole were each named the same way and left seed 123; a made input event stood in for the paste. |
| 10. A video tile scrolled away before its turn | PASS. With the first media requests held, no request went out for a tile scrolled away while it waited; the tiles then in view got theirs, and so did the first tiles once scrolled back. |
| 11. A workflow nested past the node bound | PASS. The note and the list of what stops the draft carried "Expanded workflow exceeds 10000 nodes". Generate and Review settings answered with the same words and started no job. |
| 12. A refused retry on a new state folder | PASS. The panel freed itself and said the retry was refused, that whether the earlier attempt was applied cannot be told from here, and to check the host itself. It did not say the request was not applied. |
| 13. A refused first attempt on a new state folder | PASS. The panel freed itself and said "This request was not applied and cannot be retried." |
| 14. "Use its key and id" | PASS. Pressed on a listing, it filled the key and id of the request the job asked for; the plan reviewed from them was reconciled after a companion restart, and exactly one accept reached the fixture. The companion never offers the button beside a plan that can be applied, so its off state was read against a stand-in review answer, the companion's own listing marked available: the button was off while the apply was in flight and after it failed, and on again after a new review. |
| 15. An upload that answers after Disconnect | PASS. With the companion's answer held back through a Disconnect and a new sign-in, the asset editor showed no receipt and no error, and the input kept its value. The same upload without a Disconnect bound the input. |
| 16. A workflow past the wire budget | PASS. The wire note showed, and did not say that the companion refuses the workflow. |
| 17. A number too large for a double | PASS at all three doors. Import draft, Import JSON and the library import each named 1e400 and loaded nothing, and the library import sent no request. |
| 18. The guide's button names | PASS. The guide names "Reconcile retained operation" and "Use its key and id", and rows 2 and 14 read both on the page. |
| 19. A library import whose outcome is unknown, through a reload | PASS. The page still held the import with its plan and offered no new file choice. The plan showed every digit of seed 18446744073709551615, and the retry under the same identity settled the import. |

### Decimal seeds and fresh library confirmation, 2026-12-16

All nineteen rows ran again in headless Firefox 162.0.1 at 1440×900 with
software rendering and isolated CPU fixtures. All 144 assertions passed.
The JavaScript bundle `index-OSCD-vDN.js` has SHA-256
`703875005c3267d0b698530ec32ee044ef972a3fdffcde9ced86f78bf60ee969`.
The results JSON has SHA-256
`18020212d94063bd7a0d7090fecbf54430f305d28162b5b8b936ca147e1bcee9`.

- Row 5 held a simulated second review open. The old plan and checkbox
  disappeared. A replacement plan with a different repair list needed a
  new confirmation before the page sent its ID and digest to the stand-in.
- Row 9 typed `4.9999999999999999` and `4503599627370497.5` one key at a
  time. The focused box named the discrepancy and held validation back.
  Leaving it restored 4 and 4503599627370497, respectively. Each fraction
  and `1e-400` entered as a single synthetic paste event kept seed 7.
  A pointer press with `1.5` visible restored 1 before sending 1, as above.
  Exclusions `1.0000000000000001` and `1, 1.9999999999999999` each showed
  an error and sent nothing. Excluding `2.0` sent index 1 with seed 7.
- Row 10 measured requests for video tiles with placeholder bytes. It
  provides no evidence of video playback.

### Dropdowns and grid values, 2026-12-16

The nineteen rows above passed again, including all 144 assertions, on
`index-DUxjudvi.js` (SHA-256
`a7308cc04f0cc5a19489a260082f4907e11d93f86ce2fab6541eb02aa2a7c0a2`).
The results JSON has SHA-256
`21fed7fce777c349dbb6132f0ae6c6c68a2e3d9925cc7779dcf064318024d100`.
The same isolated setup with software rendering in headless Firefox 162.0.1
at 1440×900 passed another 29 assertions. Their results JSON has SHA-256
`950351effe527d5e080eacbeb530a1ad795af5d8fdc5eccfc0e94267d43d8903`.

- A synthetic workflow offered the number 1 and the string "1", the
  boolean true and the string "true", an empty string, an ordinary name
  and the old placeholder text. Each pair appeared in both orders with
  its types visible. The fixture expanded the select to seven visible
  rows for pointer clicks. Each click selected the intended row and
  Review settings sent the expected type and value.
- On each axis, simulated input of `1e400`, `-1e400`, nested overflow,
  `1e-400` and integers of 4,300 and 4,301 digits left validation off.
  The page identified the axis and reason and sent no request. The
  arrays `[1e22,-2]` and `["1e400",1.25]` reached the preview request
  with both numbers and text intact.

The additional checks captured request bodies in the browser and used
simulated replies. They do not establish whether a driver would accept
those values or how a native dropdown popup behaves.

### Literal dropdown names and empty choices, 2026-12-16

The JavaScript bundle `index-CNVU-JJp.js` has SHA-256
`0835baf4efa37daeb1d91c4712d730692023cb2122b7f92ed5de8bfd0726478f`.
In headless Firefox 162.0.1 at 1440×900 with isolated CPU fixtures and
software rendering, all 144 assertions across the nineteen rows passed.
Their results JSON has SHA-256
`472cdb2f4843f34e80da2a8acf7cf84ce6f9f1a03114f3a8b79718e443ee9448`.
All 75 additional assertions passed in the same setup. Their results JSON
has SHA-256
`fb845af6587978530c70dab5d407090dff7903c9253e36587cd818085ec2fe3e`.

- The 29 dropdown and grid assertions above ran again. Two more dropdowns
  offered the same 19 choices in opposite orders. These included repeated
  values, spaces and tabs, and literal names such as "1 (number)" and
  "1 (number) (2)". Different values had different displayed names and each
  row had a distinct key. All 38 pointer clicks selected the expected value
  and Review settings sent its original type and value.
- A missing saved choice had a disabled placeholder distinct from a real
  choice with the same text. The fixture cleared the selected index and
  dispatched a change event. The placeholder stayed selected and review
  stayed disabled. With an ordinary value selected, the same event restored
  that value and the request kept it. Clicking the old marker or an empty
  string sent the literal choice.

The dropdown checks used expanded rows and captured requests with simulated
replies. The artificial change event checks a guard. It does not establish
that ordinary mouse or keyboard input can leave the control with no selection.

### Pending requests and restored drafts (2026-12-16)

These checks passed on 2026-12-16, in headless Firefox 162.0.1 at 1440×900 with
software rendering and synthetic responses, on `index-DZ4fiMNR.js` (SHA-256
`199f69c2ab424cc9e7f3c39ef83f9f6947eb382d1c6d34bd1d03e0d6a7941ef7`). All 48
assertions on left panels, reconnects, restored drafts and held cancellations
passed (results JSON SHA-256
`24681ab692638cab26ea3121b7468d1c5a97910b4fdcb39e05cd8908802e4f32`), and all 113
on storage failures
(`ed0081ef1cbce0b556cec515c6dd790cfb26cd9e939d09a17b577e84d044b6f6`). Seven
separate runs of 451 assertions on the same bundle passed too, and passed again
on the bundle of [2026-12-17](#masks-and-session-recovery-2026-12-17).

The checks
hold a request while the user leaves Operations, Library or Grids and
opens the panel again. They compare the saved request, the visible
controls and the identity sent for reconciliation. They also check that
an export cannot start a download after the user leaves Library.

For Queue and Generate the fixture interrupts event polling, reconnects
while a request is outstanding and checks both acceptance and refusal.
For Create it restores two drafts. Both expand beyond 10,000 nodes.
One also exceeds 10,000 stored nodes because of an unused definition.
The earlier stored-node check can refuse that draft before expansion.
The warning explains both checks while the companion supplies the
specific reason.

The storage checks hold replies in Operations, Library, Queue and Generate.
After the send they deny access to session storage, deny reads, deny
removal or deny both removal and replacement. They check that receipts
still trigger a refresh and refusal messages retain the companion's reason.
After access returns, a refused import must require a new review. A lost
reply must still allow recovery with the original identity.

## Masks and session recovery, 2026-12-17

The browser checks used Firefox 162.0.1 at 1440×900, software rendering
and an isolated local fixture with simulated replies. The fixture counted
painted pixels on the canvas and intercepted requests. It used a dummy
encoder, so a request shows an upload attempt. The browser checks did
not inspect an encoded mask or send it to a real service.

On `index-BatyBEbV.js`, 29 of 35 assertions passed. The fixture painted
a mask, held the decode of a replacement source image of the same size,
then left Assets and reopened it before the image loaded. It tried this
both with and without cancelling a subsequent file choice. In each case,
the old paint remained when the source changed and after another tab switch.
Pressing the upload button then started a mask request.
Replacing the source without leaving Assets cleared the paint.

Separate Node tests used a three-pixel canvas and passed synthetic alpha
bytes through a stand-in encoder and reader. Before the fix, 8 of 15
tests failed. The intercepted mask contained `[0, 255, 255]` when the
empty mask should have blocked the upload. After a
new stroke, it contained `[0, 0, 255]` instead of `[255, 0, 255]`. A late
teardown could also save old paint again. All 15 tests passed after the fix.
These tests cover mask conversion and request handling. They omit PNG encoding.

On `index-FSDPTsIv.js` (SHA-256
`86de13b3b70ac4b9914f920a5eb329793e9188eb6da5eba5f9ad8f37ad543024`),
all 35 browser assertions passed. Both replacement cases left zero painted
pixels on the current canvas and after reopening Assets. Neither empty mask
started an upload. The same run checked invalid choices, session changes
during file reading, mask preparation and reply handling, grid numbers
and the warning for wired inputs. Its results JSON has SHA-256
`db0daa5140793a8a640fbb8fa0f97b53216c65600d720b37639a33773d4f8658`.

Seven more runs repeated 451 earlier browser assertions on this bundle.
All passed. They covered reopening panels with pending requests (110),
receipts, refusals and storage failures (39 and 264), observed jobs and
blocked writes (13), changing owners (16), a delayed reconnect (5) and
cancellation (4). These checks observed controls and requests. They do
not establish what appeared in every painted frame. The separate 26-row
browser procedure remains **NOT RUN** on this bundle.

## Browser evidence, 2026-12-28

On 2026-12-28 the 26 rows of the
[browser procedure](../studio/tests/README.md#browser-checks), the nineteen
[checks of 2026-12-16](#operations-and-views-checks-2026-12-16), the eleven
[tester round 4 rows](#tester-round-4-checks-2026-10-30) and
[new checks](#new-checks-2026-12-28) for the changes since then ran on two
bundles, the second with the corrections that the round on the first led to.
Neither was the bundle shipped that day.

- First: `index-CzKuAcsG.js`
  (`358531d96a68216729db3c74321ad8f76859019161e565603ce5b256943c429a`),
  `index-Cpf7HfXD.css`
  (`564848a0c6026bd3f36f57584e3ee1e7cfa96a285e63f0442fee4a43f7725c7c`) and
  `index.html`
  (`1baf20c79a6d60b5636fd0539ff9985db73b663f93262a03718642d36435d7a7`).
- Second: `index-BnbBLzWm.js`
  (`4e0f38d12a0af61e2aa0d5a74cd0f0e44e4a47692261f2de3ae7d4236c8d809d`),
  `index-CsKWO3hO.css`
  (`e65a06fe16abcd53164cd3843d66fc1f65e44c45a1f3af832e9433a5a308b283`) and
  `index.html`
  (`34efd91b95b39998c72af0966638ed43c1f7236788c12a1a702107a3b2ba0338`).

The bundle of that day's end was built after these runs, and nothing below is a
result of it: on `index-B7P8iOoJ.js` only one check ran, which found the first
fault of [2026-12-29](#browser-evidence-2026-12-29). The script's SHA-256 is
`7214faf2ad3315fdcf442150c221473cc8c5ccb44cffe5a18d12bfc66b8214e1`, that of
`index.html` is
`21c69f8e0c3a5ffc9fb2cb50a9a642175fbb5135af542444ddc3e8c04886d528`, and the
style sheet is the second bundle's. It corrects one fault of the second bundle:
for a job without recorded evidence, the evidence panel of the Fleet view showed
a count of 0 renders instead of saying that no evidence has been observed.

The round found two faults, both corrected in the second bundle:

- At any zoom, the second picture of an image wipe was drawn beside the first
  and not on it: with 512×512 and 1024×1024 one wheel step up, 129 pixels aside
  in a 1440 pixel window and 219 in one of 2560. In Fit it was right.
- The review of `init` showed neither its notes nor its "Changes to the file".

The browser was Mozilla Firefox 162.0.1, build 20261214154921, headless on
Ubuntu 24.04.5 LTS for arm64, driven through WebDriver BiDi with real pointer,
wheel and key input. Its profiles turned off hardware video decoding, WebGL and
GPU compositing, no process could see a CUDA device, and the runs had a network
of their own with nothing but loopback. Only the disposable fixtures ran, with
made-up pictures and clips. Selects took their value through a change event,
since headless Firefox draws no native pop-up.

The 26 rows gave 171 results at 360×800, 390×844, 768×1024 and 1024×600, with
Gallery actions at 1440×900 too and Sign-in link and Driver not running at
1440×900 and 390×844, and none failed or logged a console message. Those last
two rows ran in a second session: the first had stopped before them, because a
tool of the round could not read the commit of its own copy.
Eight capture self-tests, at the start and end of the four session browsers,
each caught a `console.error` call and an uncaught exception. A scan of the
evidence of these rows found no owner token outside the token files; the other
runs kept no token to scan for. The nineteen checks made 132 readings, all
passed on the second bundle. On the first, three failed because the check
itself was out of date: row 7's workflow had no output node, which Studio now
names first, and row 17 expected older wording. The merged results file is kept
in the maintainer's private evidence store, outside the repository and the
packages; its SHA-256 is
`f6321daa9b0b6c21bb9a8197178605eb3ef4139e5280a771b9216dca06a6af27`. The runs
that found the two faults are not in it.

### The 26 rows

These ran on the first bundle. The three rows that the corrections touch, Image
previews, Video controls and Operation review, ran again on the second one at
the same four viewports, and so did Generation activity, Viewer status line and
Newest result; all passed. Video controls had failed there at first, at all four
viewports, with no clip in Recent outputs: no row that makes one had run before
it in that session. It passed once they had.

| Check | Observed result and scope |
|---|---|
| Responsive routes | PASS. No page or main overflow on any route, also with a failed job on the status line. |
| Phone controls | PASS at 360×800 and 390×844. The 16 pixel text and 44 pixel height rule does not apply at the two wider viewports, where the sizes were only recorded. |
| Palette and motion | PASS, with and without reduced motion. The palette took the focus, Escape gave it back, and Ctrl+K opened it. |
| Image previews | PASS. Each picture kept its aspect and stood centred within 0.02 pixels. |
| Image upload | PASS. The stored file equalled the source byte for byte, and the input was bound to it. |
| Mask alignment | PASS. The painted spot lay in the mask at the point under the pointer. |
| Video controls | PASS. Native controls, play, pause, mute and loop worked. With no recorded frame rate the frame step buttons were off, with the reason. |
| Generation activity | PASS. The frame and the logo moved while a job ran and let the pointer through. |
| Editing and saved state | PASS. An edited grid lost its confirmation and Submit, a renamed preset kept its values, and a two-line prompt kept both lines. |
| Operation review | PASS. The review of `version` came first in the list and nothing was applied. |
| Sign-in link | PASS at 1440×900 and 390×844. |
| Driver not running | PASS at 1440×900 and 390×844. |
| Viewer status line | PASS. Queued, then Running with a clock that counted up, then "Finished in 0:30" with no bar. |
| Step bar | PASS on the event fixture. The bar's fill matched the step share, up to step 20. |
| Newest result | PASS. The job's last output stood in the viewer by the first reading after the end, without a click. |
| Review summary and expiry | PASS. Generate started a job with no dialog; Review settings opened on "Ready to generate."; a refused draft offered Open Inputs. At 390×844 a review left open for ten minutes read "This review expired at 6:32:51 AM. Close it and generate again for a fresh one." and Generate stayed off. |
| Seeds | PASS. The review, the viewer, the Queue row and Copy seed gave the same digits; Use this seed set Fixed, and Undo brought Random back. |
| Workflow filter and palette | PASS. 75 packaged workflows in title order; the filter, Enter, Escape and Clear worked, and the palette loaded a workflow. |
| Prompt styles and Grids how-to | PASS. Both orders of two styles gave the texts of the worked example, and the line under Validate every cell named each missing or wrong value. |
| App Mode inputs | PASS. All 75 templates opened on Inputs in the order of their layout with no alert at 1024×600, and Flux 1 text to image at the other three. |
| Failure details and Queue link | PASS. Class P and class C failures read as before, Review consent opened `consent.apply` and applied nothing, and Open Queue showed the row within 0.32 seconds, also with 45, 105 and 205 newer jobs at 1024×600. |
| Queue thumbnails | PASS. A row's thumbnail was asked for once the row was 135 to 193 pixels below the visible area at all four viewports, and not before. In earlier rounds the two wider ones waited until the row was in view. |
| Large seeds | PASS. Copy named inputs, Copy API prompt, Copy seed and Export provenance kept every digit of 18446744073709551615. Reuse settings and Use this seed still refuse it by name. |
| Gallery actions | PASS, at 1440×900 too. The menu left its own button free and closed without an action. |
| Grids style axes | PASS. The list fit and its buttons were in reach. |
| Panels | PASS. The footer and Settings showed and hid both panels. |

## New checks, 2026-12-28

These checks are for changes since the last round. They ran with the
[rows above](#browser-evidence-2026-12-28), all on the second bundle,
`index-BnbBLzWm.js`, at 1440×900 unless the row says otherwise.

| Check | Observed result and scope |
|---|---|
| Comparison, two pictures | PASS at 1440×900, 2560×1440 and 390×844, with 512×512 beside 1024×1024 and 480×832 beside 960×1664. In Fit both are drawn at one size. One wheel step over either picture enlarges both alike. At 1:1, side by side draws each at its own pixels, and a wipe draws the second in the box of the first. A single 300×200 picture is not enlarged. |
| Comparison, clips and fullscreen | PASS. The same clip twice side by side, and 512×512 with 1024×1024 in fullscreen side by side and as a wipe, each in Fit, at 100% and at 200%. The zoom buttons are out of reach in fullscreen, so a script pressed them. |
| Comparison, words | PASS. Compare on the output in view asks for a second one. The line of differences reads "Parameter differences (loading)" until both jobs are read, then gives the count. The first run was marked failed with these same readings, by a condition of the check that was then corrected. |
| Wheel zoom, telemetry details and video tiles | PASS at 1440×900, 1024×600, 768×1024 and 390×844 and with reduced motion. The point under the pointer stayed put, posters showed their length, and a broken clip read "Cannot play in this browser". On the first bundle one run at 390×844 waited 30 seconds for a clip and stopped; the three later runs there passed. |
| Gallery in a narrow window | PASS at 360, 390, 760 and 761 pixels wide. Nothing overflowed and no button left its card. |
| Project picker after a failed read | PASS. The header showed Read projects again whole and inside the bar at 1440, 1024 and 761 pixels, and the picker read again by itself after two seconds. A press brought the projects back. At 760 pixels and below the header has no picker; the Gallery's own one showed the reason and the button. |
| Layout edits beside typed JSON | PASS. With unchecked text every layout field was off and a line said why. Discard and Validate each turned them on again, and an edit after Validate kept the checked value. |
| Prompt styles without a text input | PASS. The panel stayed, said that the workflow has no prompt input a style could change, and Remove worked. |
| Operations | PASS. Another operation showed nothing of the last one's refusal. The review of `init` on an existing file showed the note about the kept table and the difference line by line above the plan, and wrote nothing. |
| Seed 18446744073709551615 | PASS. Import JSON, the seed field, Export, the exported file read back, Generate, what the driver received, the job's record and the viewer all held every digit. 18446744073709551616 was shown whole, refused with the input's maximum, and Generate was off. |
| History and saved grids after a failed read | PASS. Both said so and Try again read them. |
| Library import, a record changed after the choice | PASS. The page showed the new revision, asked to choose again, and the new choice was imported. |
| Every view | PASS for all eight views and the palette, at 1440×900 and 390×844, in a browser that prefers dark and in one that prefers light: no console message, no alert, no sideways overflow. The page has one dark theme and looks the same in both. At 1440×900 no request was refused or went to another address. |
| Keyboard, names and contrast | PASS for what a script can measure. Names and contrast on the eight views at four sizes; Tab order and focus marks on Create, Gallery and Operations at 1440×900 and 390×844. |

The other eight tester round 4 rows and checks of refused media, a stopped
driver, a slow 50 MiB clip and the media route ran on the first bundle only and
passed.

**NOT RUN:** Chrome, Safari, physical phones, native select pop-ups, assistive
technology and GPU rendering; two clips of different sizes beside each other;
the difference in a review of `setup`; applying `init`; the one-hour limit of
the metric charts; and Grant and retry. The console was not judged in the
project picker, history and library checks, where the browser itself logs each
request that was cut or refused on purpose.

## Browser evidence, 2026-12-29

On 2026-12-29 the 26 rows of the
[browser procedure](../studio/tests/README.md#browser-checks), the nineteen
[checks of 2026-12-16](#operations-and-views-checks-2026-12-16), the eleven
[tester round 4 rows](#tester-round-4-checks-2026-10-30), the
[checks of 2026-12-28](#new-checks-2026-12-28) and
[new checks](#new-checks-2026-12-29) ran in one round on the bundle this checkout
ships, and none failed:

- `index-CESGslym.js`
  (`c36a0e4f9594496e58438103d50b2d11cfdd5dc0b3f4d38b9685721c0902515a`),
- `index-BJcPSQ7P.css`
  (`24a92b8f25ef62f8a62aed990957d4040f8b1f4f47b5cbd83cf3bbfc1684471b`) and
- `index.html`
  (`67192e2f0d553b99b34bffc75135dd8e2135ec2749a3cd4e0841b0c97aaf60dc`).

Three faults of the page were found on the bundles between that of 2026-12-28 and
this one, and are corrected in it:

- At 1:1 and above, an output wider than the viewer lost its left part, and no
  scrolling reached it. On `index-B7P8iOoJ.js` 20 of 36 readings failed.
- With a LoRA in the stack, an axis on a LoRA loader's own field and no values
  yet, the line beside Validate every cell asked for values, though no value
  makes such an axis usable. On `index-Nz07rPLo.js` 1 of 14 readings failed. The
  line now names the stack first.
- On a phone, a text of one long word made Grids scroll sideways: the digest in
  the line of a preview by 70 to 106 pixels at 360 and 390 wide, on
  `index-D3ioROCM.js`. A search with a word of 64 characters then found the same
  in other places that show a name, a path or a digest, among them saved records,
  the workflow's name beside the heading of Grids and the command palette. Such a
  word now wraps.

A full round on `index-D3ioROCM.js` earlier that day passed but for that fault and
one check that was itself wrong: it reviewed `setup` on a machine that could not
be told to be one of the cluster's hosts. The check now answers that question, and
passed.

The browser was Mozilla Firefox 162.0.1, build 20261214154921, headless on
Ubuntu 24.04.5 LTS for arm64, driven through WebDriver BiDi with real pointer,
wheel and key input. Its profiles turned off hardware video decoding, WebGL and
GPU compositing, no process could see a CUDA device, and the runs had a network
of their own with nothing but loopback. Only the disposable fixtures ran, with
made-up pictures and clips. Selects took their value through a change event,
since headless Firefox draws no native pop-up.

The 26 rows gave 171 results at 360×800, 390×844, 768×1024 and 1024×600, with
Gallery actions at 1440×900 too and Sign-in link and Driver not running at
1440×900 and 390×844, and none failed or logged a console message. Eight capture
self-tests, at the start and end of the four session browsers, each caught a
`console.error` call and an uncaught exception. A scan of the 283 evidence files
of these rows found no owner token outside the token files; the other runs kept
no token to scan for. The nineteen checks made 132 readings, the tester round 4
rows 68, and the checks of 2026-12-28 and the new ones 434 (the eight checks of the
review of `setup` ran twice and are counted once). The merged results
file is kept in the maintainer's private evidence store, outside the repository
and the packages; its SHA-256 is
`c8c0a83a65d3232b18be9d796be2655909a1457b4d12f5946d7e6bef4f190e02`. The leg for the
notes of `setup` ran after it, with 13 readings, all passed; its results file has
the SHA-256 `40413c98501c67867d37edf329859d91eede0a015ef0c00c53efd585ba673e4a`.

### The 26 rows, 2026-12-29

| Check | Observed result and scope |
|---|---|
| Responsive routes | PASS. No page or main overflow on any route, also with a failed job on the status line. |
| Phone controls | PASS at 360×800 and 390×844. The 16 pixel text and 44 pixel height rule does not apply at the two wider viewports, where the sizes were only recorded. |
| Palette and motion | PASS, with and without reduced motion. |
| Image previews | PASS. Each picture kept its aspect and stood centred within 0.02 pixels. |
| Image upload | PASS. The stored file equalled the source byte for byte. |
| Mask alignment | PASS. The painted spot lay in the mask within 0.03 pixels of the point under the pointer. |
| Video controls | PASS. |
| Generation activity | PASS. The frame moved while a job ran and let the pointer through. |
| Editing and saved state | PASS. |
| Operation review | PASS. Nothing was applied. |
| Sign-in link | PASS at 1440×900 and 390×844. |
| Driver not running | PASS at 1440×900 and 390×844. |
| Viewer status line | PASS. Queued, then Running with a clock that counted up, then "Finished in 0:30" with no bar. |
| Step bar | PASS on the event fixture. |
| Newest result | PASS. The job's last output stood in the viewer by the first reading after the end, without a click. |
| Review summary and expiry | PASS. At 390×844 a review left open for ten minutes read "This review expired at 12:28:37 PM. Close it and generate again for a fresh one." |
| Seeds | PASS. |
| Workflow filter and palette | PASS, with 75 packaged workflows in title order. |
| Prompt styles and Grids how-to | PASS. |
| App Mode inputs | PASS. All 75 templates opened on Inputs in the order of their layout with no alert at 1024×600, and one of them at the other three. |
| Failure details and Queue link | PASS. Open Queue showed the row within 0.32 seconds, also with 45, 105 and 205 newer jobs at 1024×600. |
| Queue thumbnails | PASS. A row's thumbnail was asked for once the row was 135 to 193 pixels below the visible area, and not before. |
| Large seeds | PASS. Every copy and export kept every digit of 18446744073709551615. |
| Gallery actions | PASS, at 1440×900 too. |
| Grids style axes | PASS. |
| Panels | PASS. |

## New checks, 2026-12-29

The checks of [2026-12-28](#new-checks-2026-12-28) and those of refused media, a
stopped driver, a slow 50 MiB clip and the media route ran again and passed. These
are new, on the same bundle:

| Check | Observed result and scope |
|---|---|
| A refused prompt | PASS with 1, 12 and 100 faults. The status line names the first and counts the rest, as in "Node 12 (LoadImage), input image: the value is not one of the choices, and 11 more." The opened Queue row lists eight and counts the rest, without the value ComfyUI got. What was raised while a node was checked stands at that node, with ComfyUI's reason. |
| A prompt queued in part | PASS. The status line and the Queue row warn while the job runs and after it has ended. A job without faults shows no warning. |
| A grid queued in part | PASS for two cells, dispatched and followed to the end. Each cell says what failed first, and the run says "The driver queued 2 of 2 cells without some outputs that failed validation. Cell 1 is the first; each of them says what failed first." |
| An axis under a LoRA stack | PASS. The page says at the axis why it cannot be used and names it before missing values. Without a stack the loader's strength is an axis like any other. |
| Review of a pending consent | PASS at 1440 and 390 wide. It shows all that the card in ComfyUI's panel says. |
| Grids from phone to desktop | PASS at 360, 390, 768, 1024 and 1440 wide, with a reviewed preview and with a finished run. Nothing overflowed sideways. |
| Long words on a phone | PASS at 360 wide in 32 states of the page: sign-in, Create with its five tabs and five job outcomes, the review of settings, the palette, Gallery, Queue with every row open, the six lists of Library, an import, Grids, Fleet, Operations and Settings. Each visible text in turn was replaced by a word of 64 characters. The page's own fixed labels, dates, field kinds, operation names and buttons are not judged. |
| Scrolling to every edge | PASS at 1440×900, 2560×1440 and 390×844, for a picture, a clip, two of each and a wipe, at 100% and 200%. |
| Clips of two sizes | PASS. 128×96 beside 640×360 in Fit, at 100% and at 200%. |
| Review of `setup` | PASS on an existing file. The page shows the difference line by line above the plan, and the review wrote nothing. |
| Notes of `setup` | PASS at 360, 390, 768 and 1440 wide, in a leg of its own after the round, on the same bundle. Setup writes its notes into its receipt, not into its plan. A setup that the doctor could not verify was applied to a disposable file, with stand-ins for the hosts, the Worker services, the doctor, the config lock and the receipt's file. The receipt's two notes stood whole and wrapped, the longer one with the command `dgxm doctor` in it, and the same two texts did so as sentences beside a plan. |
| Fleet task without evidence | PASS. The panel says that no evidence has been observed and gives no count. |

**NOT RUN:** Chrome, Safari, physical phones, native select pop-ups, assistive
technology and GPU rendering; applying `init`; applying `setup` to real hosts; the
one-hour limit of the metric charts; and Grant and retry.

## Checks on hardware, 2026-12-27

On 2026-12-27 the bundle `index-DUvN6q0B.js`
(`4a778858df14a7c2abc7793c4b3fa61c068b7e091a906b8fe1f0d32d6cd4923e`) ran on dev
`6f90cb91` against a live ComfyUI with two Sparks, in headless Firefox 162.0.1 at
1600x1000. The browser was refused every picture, clip, preview and output file, so
these checks read words, values and states only. The bundle this checkout ships came
later. It changed Operations, the saved records, the saving of a draft and the
gallery, so every row below ran before a change to what it shows.

| Check | Result |
|---|---|
| Gate inspection in Operations | PASS. Reviewed and applied in the page, its receipt held the same 1075 rows as `dgxm gate --list`. |
| Saved preset, and the draft after a reload | PASS. Load into draft set the steps to the saved 6. Changed to 7, the field still read 7 after a reload. |
| Gallery | PASS. One card, with the name of the job's file and the state succeeded. |
| Driver start, restart, stop and start | PASS. Each was reviewed, confirmed and applied once in Operations, and systemd agreed with each receipt. |
| Update, verified, to the installed commit | PASS. Its receipt read succeeded after 93 s, and ComfyUI answered 11 s later. |

The jobs, the grid, the library and the lease ran that day through the HTTP
interface and not in the page ([record](VALIDATION.md#studio-2026-12-27)).
**NOT RUN** on this bundle: the 26 rows, the eleven tester round 4 rows and the five
apex review rows; any check of what a picture, clip or preview looks like; a driver
button that is refused or fails; and other window sizes. The shipped bundle,
`index-CESGslym.js`, ran the 26 rows and the eleven on
[2026-12-29](#browser-evidence-2026-12-29), on the CPU fixture.

## Remaining acceptance

Physical iOS and Android devices, Safari, Chromium, assistive technology,
comprehensive keyboard and contrast coverage, every control/state combination,
full long-session performance and, but for the checks of
[2026-12-27](#checks-on-hardware-2026-12-27), real hardware and service workflows
in the page remain **NOT RUN**. Browser viewport sizing is not physical-device
qualification. Representative inference, Worker acknowledgements, native return and fidelity
acceptance retain their separate gates in
[Studio acceptance](STUDIO_ACCEPTANCE.md) and the
[performance record](STUDIO_PERFORMANCE.md).
