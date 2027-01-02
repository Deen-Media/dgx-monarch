# Engine measurements: campaign A

These scripts find out how fast two DGX Sparks can run the engine's work. Everything uses random numbers. No model, no
weights and no clip is involved, except in A14, A15, A17 and A19, which read published files and say so below. The result is
a table of our own numbers that replaces the estimates in the engine plan.

Two folders beside them are not part of the campaign and do use real files: [`formats/`](formats/README.md) proves how a
published weight file is read, and [`magi2/`](magi2/README.md) scores one step of MAGI-2 on a real clip.

## What every script does for safety

A script is started once and becomes two processes: a small one that watches, and one that measures.

It refuses to start, with exit code 2, when one of these is true:

- `ENGINE_CLOCK_SERVICE` names a clock cap service, the run is on the head, and the service is not active. The script only
  reads the service. If it is not active, tell the owner and stop. Do not start it yourself.
- `--role worker` was given on the machine that this service is meant for.
- The state of this service cannot be read, in either role.
- `ENGINE_CLOCK_SERVICE` is set without `ENGINE_CLOCK_LIMIT_MHZ`, or the limit is not a number above 0.
- Another measurement, or the building of the environment, holds the lock. One of them runs at a time.
- Another compute program is on the GPU, or the driver does not answer.
- Less memory is available than the planned amount plus 12 GiB.

It ends the measurement, with exit code 3, when less than 10 GiB of memory are available, when the time limit is reached,
when you press Ctrl+C, or when the other Spark is gone. On the head it also ends when the clock cap service is no longer
active, when nobody could read its state for 30 seconds, or when the GPU runs above `ENGINE_CLOCK_LIMIT_MHZ`.

### A machine with a clock cap

Some machines run a service that caps the GPU clock. Two settings tell the scripts about it:

| Setting | Meaning | Unset |
|---|---|---|
| `ENGINE_CLOCK_SERVICE` | the name of the systemd service | no service is checked, and a warning says so |
| `ENGINE_CLOCK_LIMIT_MHZ` | the highest clock the cap allows | no clock is too high |

"Head" is the Spark with the cap, if one has it. If both or neither have one, choose the roles yourself and keep them.
The unit file's `ConditionHost=` tells the scripts which machine the service is meant for, so the same two settings can be
used on both Sparks: the worker checks that the service is not meant for it and leaves the limit aside. A limit without a
service also holds, on the head only.

**If a machine has a cap and the settings are missing, nothing checks it, and a wrong `--role` is not noticed.** The run
still starts. Every start without `ENGINE_CLOCK_SERVICE` prints a warning, in both roles and with `--check-only` too. Stop
there if one of your Sparks has a cap. Every record says under `clock_cap` what the settings were. It never holds the name
of the service.

On all these ways out the temporary files are removed and the memory is given back. There is one exception: if the
watching process itself is killed with SIGKILL, the measurement dies with it, but a folder `running-...` stays in `--out`.
The next run with the same `--out` removes it.

The lock is `dgx-monarch-engine.lock` in `/run/user/` and your user number. To share a lock with other work that needs the
GPU, name its file in `ENGINE_LOCK`, or with `--lock`.

`--check-only` tells you whether a run may start and then stops. Use it first.

Every result is one JSON file in the folder given with `--out`. It holds every single sample, the versions, the commit,
the settings, and the memory, temperatures and clock during the measurement. It names the machine only as `head` or
`worker`. Warm-up and compile time are reported apart. Each run also leaves a record of its watcher.

Compare digests only between records with the same `record_version`. Up to version 1 turned INT8 weights used the sign
table `sylvester`, since version 2 they use `regular`, so the forms `int8-pass`, `int8-inside` and `fast-turned` give other
bytes. The records of A5 and A6 also name the table, as `sign_table`. Up to version 2 the streams were mixed in the form
`rounds`, since version 3 in the form `softmax-rounds`, so A13 and the whole path of A3 with `--streams` give other bytes.
Their records also name all settings of the pass, as `recipe`. Since version 4 the rounds after the
softmax begin with shares over the largest of them, as in the network itself. That changes the last digits of the tables.

`PASS` and `MISS` are about a mark of the plan. `INFO` has no mark. `NO VERDICT` means that the run could not show what it
was meant to show, and says why; it does not count as passed.

## Before the first run

Do this on **both** Sparks, from the top folder of this checkout, with the same commit on both.

```bash
export PYTHONPATH=src
ENV=/path/to/engine-env          # a new folder, made by the next command
FILE=/path/to/engine-test.bin    # on the drive to be measured, outside every folder that is copied between the Sparks
OUT=/path/to/engine-records
export ENGINE_CLOCK_SERVICE=NAME ENGINE_CLOCK_LIMIT_MHZ=MHZ    # only where a service caps the clock of a Spark
```

1. Make the environment. It needs the network, a CUDA 13 toolkit and 36 GiB of free memory, and takes a while because
   SageAttention is compiled. The compiler may take 24 GiB and one hour, then it is ended. `SAGE_COMMIT` is a full commit
   that contains `591d810e`; the script refuses others. It writes the commit into the environment, and A10 gives no
   verdict on 8-bit attention without it.

   ```bash
   bash benchmark/engine/env/make_env.sh "$ENV" SAGE_COMMIT
   ```

   Compare `$ENV/installed.txt` on both Sparks. The two files must be equal.

2. Make the test file of 187.1 GiB. It is refused if less than 150 GiB would stay free. A smaller file (`--gib 7`) is good
   for trying things out, but A1, A2 and A8 give no verdict with it.

   ```bash
   "$ENV/bin/python" -m dgx_monarch.engine.weights.testfile make --path "$FILE"
   ```

3. Compile the kernels once on the CPU. This finds kernels that do not build before any GPU time is used.

   ```bash
   "$ENV/bin/python" -m benchmark.engine.compile_kernels
   ```

## The sizes

Every script that depends on the size of a clip runs the two sizes at 25 frames a second first. They have no marks until
the first results are in, so for them only speed, time and memory are reported. Equal bytes are asked of every size.

| Name | Tokens | Rows of the first Spark | Marks |
|---|---:|---:|---|
| `540p-25fps` | 57,617 | 28,800 | none yet |
| `720p-25fps` | 115,473 | 57,728 | none yet |
| `720p6s` | 72,547 | 36,352 | yes, for comparison with others |
| `540p` | 30,737 | 15,360 | yes, for comparison with others |

`--clips` takes names and `--tokens` takes any token count, for example `--tokens 57617`. For the Layer Rig the names are
`540p-25fps`, `720p-25fps`, `720p6s-high` and `540p-standard`, given with `--shape`, and `--tokens` changes the count.

## The order

A3 and A5 decide the shape of the engine, so they come first. A10 comes before every 8-bit run with other lanes at work.
Write `head` or `worker` for `ROLE`. Steps 1 to 6 and step 8 need one Spark. Run them on both, because a clock cap on one
of them changes its speed. Each script names its largest need and its time limit with `--check-only`.

| Step | Experiment | Question | Time |
|---:|---|---|---|
| 1 | A3 | Do both halves of an attention give the bytes of the whole? | half an hour |
| 2 | A5 | How fast are the 16-bit experts, and how much memory do they take? | 1 to 1.5 hours |
| 3 | A4 | How fast is attention, in 16 and in 8 bits? | half an hour |
| 4 | A1 | How fast does our reader fill the slots? | 10 minutes |
| 5 | A10 | Is a slot really free when its event has passed? | half an hour |
| 6 | A6, A9 | How fast are the 8-bit experts, and does each kernel always give the same bytes? | A6 1 hour, A9 up to 2 |
| 7 | A2, A7 | Do drive and cable keep their speed when everything works? | 35 and 15 minutes |
| after 2 | A11 | What do the 16-bit experts wait for, and what can each way to make them quicker save? | under 10 minutes |
| after 2 | A12 | How many experts should be unpacked at a time, and does that beat unpacking a whole head? | three sessions, each under 10 minutes |
| after 2 | A14 | What does it cost to read a published 4-bit file where the drive put it? | under 10 minutes |
| after 2 | A18 | Are the small passes between the products right, and is each quicker than plain torch a few rows at a time? | under 10 minutes |
| any time | A15 | How long do the picture and sound decoders take, and do two ranks give the bytes of one? | 3 minutes |
| any time | A17 | How long does the text stage take, and how near is it to features made elsewhere? | under 5 minutes |
| any time | A19 | Does the engine's weight source bring every bank in time and unchanged, with no maths behind it? | at most 4 minutes |
| after 7 | A16 | Does the engine's own link give the bytes of the plain one, and what does it hide behind other work? | at most 3 minutes |
| 8 | A13 | How long is one pass over the streams, and which design is the quickest? | 10 minutes at most |
| 9 | A8 | How long is one step? | 30 minutes for each setting, and up to 40 more for warm-up and the last step |

### One Spark

```bash
run() { "$ENV/bin/python" -m "benchmark.engine.$1" --role ROLE --out "$OUT" "${@:2}"; }

run a03_attention_cut
run a05_experts_bf16
run a04_attention_speed
run a01_drive --file "$FILE"
run a10_slot_overwrite
run a06_experts_int8
run a09_repeats
run a11_expert_probes
run a12_expert_groups
run a13_streams
```

A13 times the pass between two sublayers: it writes the four streams after one and reads them for the next. It first
compares each design with the plain twin, then asks for equal bytes with shuffled rows and with very uneven shares, and
only then times the designs beside a version in plain torch. Its times have no marks. The record `choice` of a shape names
the quickest design. The first design in `TILES` (`engine/kernels/streams.py`) is the one that the Layer Rig takes when you
do not name one with `--streams`, and a test holds the two together. Today that is `streams-again`.

Measured on the worker Spark on 2027-01-01, without a clock cap, at 2,509 MHz in the median, in ms for one pass with one
matrix for all rows (the median of 3 seconds):

| Design | `540p-standard` | `540p-25fps` | `720p6s-high` | Numbers from FP64, at most | Normed values unlike the plain twin |
|---|---:|---:|---:|---:|---:|
| `again`, 8 rows, 64 channels | 10.9 | 20.3 | 25.5 | 2.5e-6 | 1.0 in 10,000 |
| `two`, 16 rows, 32 channels | 13.9 | 26.1 | 33.0 | 5.9e-6 | 1.4 in 10,000 |
| `held`, 1 row | 24.1 | 44.5 | 57.2 | 6.4e-7 | 0.8 in 10,000 |
| plain torch | 172.1 | 323.9 | 402.5 | | |
| `again`, a matrix for each class | 12.5 | 23.5 | 29.6 | 2.5e-6 | 1.0 in 10,000 |
| `again`, only the read | 6.8 | 12.9 | 16.2 | | |
| only the write | 7.8 | 14.8 | 18.6 | | |

The two columns on the right are the largest distances in this session, on rows of normal random numbers. Another seed, a
few very large channels or a matrix that follows the rows gave up to 6.2e-6 for `again`, 7.4e-6 for `two` and 1.0e-6 for
`held`. The distance follows the size of what is added up: with positive numbers only, where the results have a size of
117, `again` was 1.9e-4 away and the plain twin 5e-5. So the mark of 1e-5 is one for numbers of size 1 to 6.

The mixing tables have three forms, named by `mixing` in the recipe: `rounds` (the exponentials, then the rounds over
columns and rows), `softmax` (the softmax of each row and nothing more) and `softmax-rounds` (the rounds on those shares).
Tests with the real weights chose `softmax-rounds` for MAGI-2 (2027-01-01). A13 and the rig take the recipe at the top of
`stream_cases.py`, so `mixing="..."` there is the one place to change for both. The times above were taken with `rounds`.
All tables of a pass take under 0.1 ms, so the form does not change the times. The rounds alone and the rounds after
a softmax run towards the same table, because a softmax only divides each row by a number. What is left between them is
what 20 rounds have not evened out.

A5 and A6 print a second time beside the median. The router in them is a stand-in, one product and a top 8, and the marks
of the plan contain an allowance for a real one. The second time has that allowance in place of the stand-in. Compare it
with the mark as well before you call the experts quick enough.

4-bit weights with a level table (`w4a8`) are a form of their own, without a mark. They are timed on request, both with a
separate pass to INT8 and with the work done inside the kernel. The two must give equal bytes, and when both are run the
script compares them:

```bash
run a05_experts_bf16 --forms w4a8-pass w4a8-inside
run a06_experts_int8 --forms fast-w4a8-pass fast-w4a8-inside
run a09_repeats --kernels experts-w4a8-pass experts-w4a8-inside experts-fast-w4a8-pass experts-fast-w4a8-inside
```

Weights of this form, and turned INT8, use the sign table called `regular`. The kernels also know `sylvester`; a file can be
read only with its own table, and the wrong one gives noise without an error.

The forms `fp4` and `w4a8` have the low half of a byte first and their scales row by row. Published NVFP4 files have the
high half first, and most keep their block scales in tiles. The kernels have forms of their own for them (`nvfp4_tiled`,
`nvfp4_plain` and `nvfp4_parts`), which read the file where the drive put it, from any byte on. Reading one order as the
other gives noise without an error. A5 times made-up weights in the published order with `--forms nvfp4-pass nvfp4-inside`,
and A14 reads a real file.

A5 and A6 time what the engine runs: the tiles fixed for each form, and rows that gate and up read
from the inputs by their number. `--tiles first` takes the tiles that were timed first, `--tiles half-step` those with
half the inputs at each step, `--gathered` makes the sorted copy of the rows that the engine no longer makes, and
`--every-tile` times every candidate. With the 16-bit kernels none of them may change a byte of the result, and the
digests in the records show it. With the 8-bit kernels two choices do change the bytes, and that is no fault. They keep one
scale for each block of columns in the middle result, so a gate and up tile with other columns gives other bytes. And down
applies that scale at every step and adds in FP32, so a down tile with another step rounds in another order. `--tiles
half-step` therefore gives other bytes there than the engine's tiles. Compare digests of 8-bit forms only between records
that name the same two tiles.

4-bit weights with block scales give other bytes with `fp4-inside` than with `fp4-pass`, with equal tiles too. The
values of the weights are the same, but the compiler deals the input columns to the tensor cores in other groups, so the
sums round in another order. `compile_kernels` prints this as `k widths`. A clip must use one of the two forms from
start to end, on both Sparks. DESIGN.md section 12.7 has the rule.

A11 takes the experts of A5 apart. Some of its cases compute wrong numbers on purpose, so that a part of the memory
traffic goes away. Their records say so, their names contain `PROBE`, and they have no mark and no digest. Never quote
their time as the speed of a kernel. At the end A11 prints one table and what it means. "Today's form" in it is the pass
form as A5 timed it first, with the first tiles and the sorted copy. It runs first and last, and if its two times differ
by more than 2 percent the session does not count.

```bash
run a11_expert_probes --cases d-540p f      # only these, for example to go on after a stop; a letter is all its cases
run a11_expert_probes --session 2           # only if d shows nothing: where a block of gate and up spends its time
run a11_expert_probes --session 3           # what the engine runs now against today's form, with a mark for equal bytes
```

With `--table` added it measures nothing and prints the table of the records in `--out`, also of a session that was
stopped. The table joins records of the same Spark, seed, commit and `--seconds`. It cannot see an edit that was not
committed, so give a real session an empty folder. `n-540p` changes nothing but the way to the rows. It runs only when
it is named.

A12 unpacks a few experts at a time into one small buffer that the GPU's cache can hold, multiplies their rows, and uses
the buffer again. With two buffers every other group runs on a second stream. The bytes must be those of the full
unpacking, and each record has a mark for that. The first session finds the best sizes at 540p. The second takes
them to the larger sizes, the third to INT8 weights and to registered and pinned slots. Without `--groups` both read the
best sizes from the records of the first session, so give all three the same folder:

```bash
run a12_expert_groups --session 1
run a12_expert_groups --session 2 --groups 2 4 --buffers 2    # leave --groups out to take the best of session 1
run a12_expert_groups --session 3 --groups 2 4 --buffers 2
run a09_repeats --kernels experts-fp4-pass-in-groups experts-fast-from-fp4-in-groups    # does the order hold under load?
```

The table at the end names the winner, its lead over today's form and over the next best, and the time the CPU needs to
start a kernel. It says NO VERDICT when today's form drifted by more than 2 percent between its start and its end, and IN
DOUBT when the CPU did not stay ahead of the GPU. Only the runs of today's form around the cases count, so a rerun that
stopped before its first case changes no verdict. The goal of 270 ms is judged once, for the quickest 540p layer of all
three sessions, today's form included. It comes with a second figure that has the plan's allowance for a real router.
`--groups` and `--buffers` also work for A5 and A6, with the forms that have a separate unpacking, and for the expert
kernels of A8 whose names end in `-groups`. No choice here is the engine's default yet.

A14 needs a file of a published 4-bit set with one expert layer in it. It reads 8 heads with direct reads into a slot, where
every plane keeps the odd start that it has in the file. Then it compares every unpacked weight with the slow reader of
`formats/nvfp4.py`, and times the expert layer on the slot as it lies, on aligned copies in both orders, and with a copy
of each group to an aligned GPU buffer. All ways run in turn and must give the same bytes. The last part reads regions of
several sizes over and over, which shows what kinds of memory the GPU's cache keeps.

```bash
run a14_published_form --file "$NVFP4_FILE"
run a14_published_form --file "$NVFP4_FILE" --first-head 8 --parts bytes    # the other half of the layer
```

A18 needs no file. It takes the passes that stand between the large products: the norm and turn of queries and keys, the head
gates, the gated activation, the sum of three parts and the choice of experts. Each is compared with FP64 and with the plain
operations, run on shuffled rows and uneven shares, and timed against plain torch that takes the rows in pieces. A kernel is
worth its code when it saves 0.1 s in a step of 40 layers. The power stays low in this run, because these passes wait for the
memory and not for the arithmetic; look at the clock in the records, not at the watts:

```bash
run a18_small_passes
```

On 2027-01-01, on one Spark at its full clock, every mark was met. Seconds in a step of 40 layers, each against the best of four
piece sizes in torch:

| Pass | 15,360 rows | 28,800 rows | 36,352 rows |
|---|---:|---:|---:|
| Queries, norm and turn | 0.09, torch 0.66 | 0.17, torch 1.27 | 0.22, torch 1.62 |
| Keys, norm and turn | 0.01, torch 0.08 | 0.02, torch 0.16 | 0.03, torch 0.20 |
| Gated activation, shared and class experts | 0.06, torch 0.27 | 0.12, torch 0.51 | 0.15, torch 0.67 |
| Gated activation, dense layers | 0.03, torch 0.15 | 0.05, torch 0.28 | 0.06, torch 0.35 |
| Sum of three parts | 0.12, torch 0.17 | 0.23, torch 0.31 | 0.29, torch 0.41 |
| Choice of experts, 16 heads | 0.07, torch 1.12 | 0.12, torch 2.08 | 0.15, torch 2.64 |
| Head gates, one call of torch | 0.10 | 0.18 | 0.23 |

The sum is the one close case. Its kernel saves 0.05, 0.09 and 0.12 s against torch in two calls a piece, so only the
largest size is past the mark. It stays all the same: torch needs 240 calls for the same work in a layer of 15,360 rows,
and the one thread that makes them has to keep the GPU busy. The kernel does it in one call and frees that thread. With a
factor for each part, as the engine asks for, torch needs three calls a piece and took 0.18, 0.35 and 0.45 s. The
kernel's time does not change.
The head gates need no kernel: torch does them in one pass over the memory when it writes BF16 directly.

A15 needs two real things: the last latents of a clip and the published decoders. It writes a film and shows nothing of
it. The fast decoder always runs. The case `slow` also needs `--slow`, the folder of the Wan 2.2
picture coder; this run leaves it out. `--clip` takes a saved step of the engine, whose sound lies as [channels, rows], or
a file that holds it as [rows, channels]. With as many rows as channels, `--sound-layout` has to say which it is:

```bash
run a15_decoders --clip latents.safetensors --fast turbo_vae --sound ear_vae_44k.pyt --scale audio_latent_stats.safetensors --film film.mp4 --cases fp32 film
```

A17 needs the published folder of the text encoder and a folder of test clips: `clips.json` with a caption for each name,
and `text-NAME.safetensors` with the stored features. It reads each text once. Its bounds and their reason stand at the
top of the script, and were written there before the first comparison:

```bash
run a17_text --encoder text_encoder --clips test-clips
```

A19 opens a whole published 4-bit set as a job does, and takes the banks of some steps in the order of a plan. The GPU only
sums their bytes, so the times are those of the drive, the slots and the order. Each step has its seconds, how long it
waited and its longest wait. The first step is shown apart, since the source looks at every block scale in it. Then every
bank of one more step goes through the GPU and is compared with an ordinary read. `--pace-ms` holds each bank for as long as the
maths would, and then the waits should go to zero:

```bash
run a19_weight_source --weights "$NVFP4_FOLDER"
run a19_weight_source --weights "$NVFP4_FOLDER" --parts times --pace-ms 900
```

Take the quickest backend of A1 for everything below, for example `threads-8` or `queue-32`:

```bash
BEST=threads-8
```

If two backends are equally quick, take the one whose slowest layer is better.

The slots are made of registered memory: ordinary memory in large pages that CUDA was told about. `--memory` changes
that for A1, A2 and A8. The GPU's cache does not keep what it reads from pinned memory. An expert kernel reads packed
weights again for every tile of rows, so those that read them in the slot (`experts-bf16-inside`, `experts-int8-turned`)
refuse `--memory pinned`. `experts-bf16-pass` and the kernels that end in `-groups` read each slot once and take any
kind.

The drive under load, and the rig without the cable, also run on one Spark:

```bash
run a02_drive_busy --file "$FILE" --backend "$BEST"
run a08_layer_rig --file "$FILE" --backend "$BEST" --lanes maths+drive --layers 8 --seconds 60    # a short trial
run a08_layer_rig --file "$FILE" --backend "$BEST" --lanes maths+drive
```

### Two Sparks

Start each command on both Sparks within two minutes. `ADDRESS` is the head's address on the direct cable, the same value
on both. Rank 0 is the head. It opens its port on that address only, and an address outside the cable's network is
refused.

If one Spark's run ends early, the other notices within about half a minute and ends too, with exit code 3. After such an
end, look at **both** Sparks before you go on: run the next command with `--check-only` on each. If one of them answers that
a program is on the GPU, that run did not end.

```bash
# on the head
PAIR="--world 2 --rank 0 --address ADDRESS"
# on the worker
PAIR="--world 2 --rank 1 --address ADDRESS"
```

Then, on both, one after the other:

```bash
run a07_cable $PAIR                                                             # the cable alone
run a07_cable $PAIR --route collective --cases gather                           # the other way to gather
run a07_cable $PAIR --busy drive,gpu --file "$FILE" --backend "$BEST"           # with drive and GPU at work
run a02_drive_busy $PAIR --file "$FILE" --backend "$BEST"                       # half an hour with everything at work
```

A7 gives a verdict only in the third form, because the mark of 15 GB/s is for the cable while drive and GPU work. A2 needs
the cable too: on one Spark it reports its figures and gives no verdict. Both begin to measure once every lane has finished
two samples. A lane that fails ends the run without a judged record. If a lane beside the measured one stood still during the
measurement, on either Spark, the record gives no verdict and says why. Standing still means that it finished nothing for ten
of its usual samples and for 3 seconds. Before its last word, the output of A7 shows how much each network adapter carried.
Both rails must have a similar share.

A16 runs the link that the engine itself uses, with exchanges that are only started while the GPU goes on. Start it on both
Sparks within half a minute:

```bash
run a16_link $PAIR
```

It first compares the bytes of 13 exchanges, all of them open at once and with their input dropped at once, with those of
the plain link between two processes of the same Spark, and ends with an error on both Sparks if one of them differs. Then
it times the three exchanges of a 540p clip and a note. `more` is what an exchange adds to the products beside it, and
`hidden` how much of the shorter one of the two costs no time. `host held` is how long Python stood still to start an exchange and to wait for it behind a full queue. It
has a `MISS` when that is more than half of the queue, because then the wait is one of the host and not of the stream.

The Layer Rig runs the engine's own kernels: `--attention`, `--experts` and `--streams` take the name on a card. Those
kernels have the cards, the tiles and the rows by number of the engine, so their times are those of the product. The slow
stand-ins `standin-experts` and `standin-streams` need no kernel of ours. They run only when you name them, and then the
rig gives no verdict. Use them to see that everything works, then run the real kernels:

```bash
run a08_layer_rig $PAIR --file "$FILE" --backend "$BEST" --experts standin-experts --streams standin-streams --layers 8 --seconds 60    # a short trial
run a08_layer_rig $PAIR --file "$FILE" --backend "$BEST" --experts experts-bf16-inside --shape 540p-25fps
run a08_layer_rig $PAIR --file "$FILE" --backend "$BEST" --experts experts-bf16-inside --shape 720p-25fps
run a08_layer_rig $PAIR --file "$FILE" --backend "$BEST" --experts experts-bf16-pass             # the table below
run a08_layer_rig $PAIR --file "$FILE" --backend "$BEST" --experts experts-bf16-inside           # unpacking inside
run a08_layer_rig $PAIR --file "$FILE" --backend "$BEST" --experts experts-bf16-groups --groups 2 4 --buffers 2
```

At 720p and 25 frames only three expert layers stay in memory, so 33 are read in each step. The test file holds 31; two of
them are read twice. The record names the number of distinct layers.

Then the price of shared memory, each with the better of the two kernels:

```bash
run a08_layer_rig $PAIR --file "$FILE" --backend "$BEST" --experts experts-bf16-pass --lanes maths
run a08_layer_rig $PAIR --file "$FILE" --backend "$BEST" --experts experts-bf16-pass --lanes maths+drive
run a08_layer_rig $PAIR --file "$FILE" --backend "$BEST" --experts experts-bf16-pass --lanes maths+cable
```

`--shape 540p-standard` runs the smaller size. `--attention attention-int8` and `--experts experts-int8-turned` run the
8-bit kernels, after A10 has passed.

## How to read the Layer Rig

It prints the time of every step and its parts, the most memory that was in use on the whole machine, and for
`720p6s-high` the table that decides about 720p:

| Seconds per step | Clip | What happens |
|---|---|---|
| 96 or less | up to 25:50 | The promised time stands |
| 96 to 104 | up to 27:58 | The range stands, and the public time becomes the measured one |
| 104 to 115 | up to 30:54 | The promised range is broken; the owner is told and decides |
| over 115 | over 30:54 | Stop; the lead brings a written choice |

The table counts only for a full run with both Sparks, every lane on, the uneven load and the engine's own 16-bit
kernels. The script says so when a run does not count, and why. Take the slower Spark's time. They wait for each other at
every exchange, so the two times are close, and the wait of the quicker one shows up in its `cable` part.

A Spark can hold its GPU back: it is busy, but it gets little power and runs slowly. The rig looks at the samples in which
the GPU was busy for 90 percent or more. If their median power is under 60 W, it prints `HELD BACK`, shows no table and gives
no verdict. The times of such a run do not count, so run it again. The record has the numbers under `power`. If the driver
tells no power, the rig says that it is unknown and judges as always. A run that was held back for less than half of its
time keeps its verdict, because the time of a step is a median too. The rig then says how many of the busy samples were
under 60 W. Look at the single steps if there are many.

- `waiting for reads` is time in which the GPU stood still until a layer had arrived from the drive. It is measured on the
  GPU's own clock, between the work before the layer's experts and the experts. If it is more than a few seconds in a
  step, the reading is not hidden, and the step would be quicker with a quicker drive or more resident layers.
- `host_waited_for_reads` in the record is how long Python waited for a slot. It is not lost time by itself, because
  Python runs ahead of the GPU.
- `experts` has the stand-in for the router inside, as in A5.
- `streams` is the pass over the residual streams: one before the first sublayer, one between any two, and a write
  after the last. Its matrices, answers and scales are random.
- The dense part is equal work of a simpler kind: 240 products of 6,144 by 8,192 in each step. The numbers in all
  buffers are noise. Only time and memory mean something.
- INT8 scales are read from the file like everything else, but the kernels get a fixed set, because random bytes are
  no usable scales.

## Afterwards

Remove the test file on **both** Sparks. Nothing removes it for you, because four experiments share it. The command
touches only files that the record beside them marks as ours, also after a `make` that was killed.

```bash
"$ENV/bin/python" -m dgx_monarch.engine.weights.testfile remove --path "$FILE"
```

`testfile check --path "$FILE"` reads the whole file and compares every checksum. Use it if a reader reports damage.

## The files

| File | Job |
|---|---|
| `guard.py`, `machine.py`, `records.py` | The guard, the readings it needs, and the records |
| `arguments.py`, `lanes.py` | What the scripts share: options, and threads that keep drive, GPU and cable busy |
| `shapes.py`, `loads.py` | Sizes, memory plan and verdict table; random loads with a known imbalance |
| `kernel_table.py` | The kernels the rig can run, by the name on their card |
| `rig.py` | The Layer Rig itself |
| `a01_drive.py` to `a19_weight_source.py` | One script for each experiment |
| `gathered_rows.py` | The sorted copy of the rows, for timing and for comparing bytes |
| `expert_probes.py`, `probe_kernels.py`, `probe_table.py` | The probes of A11, the two kernels only they use, and the table with its reading rules |
| `published_bank.py` | Reads experts of a published 4-bit file for A14 and makes the copies it compares them with |
| `group_table.py` | The table of A12 and its verdicts |
| `kernel_bench.py`, `kernel_cases.py`, `kernel_stress.py`, `expert_runs.py`, `expert_layer.py`, `layer_path.py` | Shared parts of the kernel experiments |
| `stream_cases.py` | Inputs, stand-in and comparison for the pass over the streams |
| `compile_kernels.py` | Compiles every kernel on the CPU |
| `env/` | The environment: pinned versions and the script that builds it |
