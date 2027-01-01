# Proving a weight format on real bytes

One page for whoever adds a format. The steps: fetch two or more experts, decode them with the plain reader, compare every possible reading with the original weights, and let the rule decide.

Run everything from the repository root with both folders on the path, on the CPU:

```bash
export PYTHONPATH=src:benchmark/engine/formats CUDA_VISIBLE_DEVICES=
python benchmark/engine/formats/fetch.py total
```

## 1. Fetch

`fetch.py` is the only way to read from the hubs. It needs no login, reads byte ranges, pins the revision of the weight set card, checks every answer, and keeps each piece in `~/engine-samples`. A piece that is there costs nothing. All users share one ledger with a hard limit of 4.8 GB, and waste counts too. Files of program source are refused.

```bash
python benchmark/engine/formats/fetch.py list Q7              # files and sizes
python benchmark/engine/formats/fetch.py header Q7 model-00004-of-00041.safetensors moe_mlp
python benchmark/engine/formats/fetch.py text Q30 reference.json
```

The keys (`ORIG`, `A`, `B`, `C`, `Q1` to `Q38`, `M1` to `M3`, and `Q19a-first`, `Q30-first`, `Q33-first`) are in `src/dgx_monarch/engine/models/magi2/weight_sets.py`. Q10d and Q10e carry their bits: `Q10d-3.4`, `Q10e-2.2`. From Python:

```python
from fetch import Store
store = Store()
codes = store.tensor("A", file, name + ".weight", 2504)        # expert 2504, axis kept: [1, OUT, IN / 2]
scale = store.tensor("Q21", file, scale_name, 9, (0, 8), (first, end))   # a number or (first, end) per leading axis
marker = store.marker("A", file, name + ".comfy_quant")
raw = store.piece("Q10d-3", file, start, end)                  # bytes, end not included
```

FP8 tensors come back as plain bytes. An index that cuts several axes costs one request for each unbroken range.

## 2. The samples

| What | Keys |
|---|---|
| Expert layers | 2, 20, 36. In the original, layer l is in file l + 2, `samples.original_file(l)` |
| Experts, as row of the bank of 4,096 | **17** (routing head 0, expert 17) and **2504** (head 9, expert 200) |
| Banks | `samples.bank(l, "gate_up")` is [4096, 4096, 512], gate rows first. `samples.bank(l, "down")` is [4096, 512, 2048] |
| Dense | `samples.DENSE`, layer 2, [6144, 2048] |

`samples.original(store, layer, expert)` returns `gate`, `up` and `down` in BF16. `samples.original_dense(store)` returns the dense matrix. They are on disk already (63 MB).

Some sets cut, sort or drop experts (S-FMT-2, 8, 9). Find the place of experts 17 and 2504 first, and say so if one is gone.

## 3. Write the reader

A format is one new file in `src/dgx_monarch/engine/formats/` that ends with `READERS = (Reader(CARD, matches, slow), ...)`. Add its name to `MODULES` in `registry.py`; a test fails if it is missing there. `bf16.py` is the shortest example.

- `matches(stored)`: True or False, or it calls `refuse_damaged(...)` when the file names this format and breaks its rule. Look at marker, metadata, manifest, names, types and shapes, never at a repository name. `Stored.collect` gathers the parts of a matrix. Compare entries with `checks.same`, `count_in` and `counts_in`, never with `==` or by truth: to Python the text `"false"` is true, and `true` is 1. `checks.only_parts` names the parts, with `marked=False` for a format without a marker, and `checks.marker_keys` names every entry that a marker may have.
- `slow(planes, experts)`: tensors by part name with the experts on the first axis. Returns a `Landing` with numbers, scales and turns. It starts with `checks.check_planes`, which puts the questions of `matches` to the planes themselves, so types and shapes are written down once. Write the rest from the rule text, value by value.
- A narrower type comes only from `to_bf16` and `to_int8` in `number_types.py`. They refuse a number that does not fit. JSON in a file is read only by `packing.json_entries` or `marker_of`.
- Shared already: `turn` and `turn_table` (`regular`, `sylvester`), `Landing.weight()` and `.bf16()`, and in `number_types.py` `e4m3`, `e2m1`, `e8m0` and `nibbles(raw, "low" or "high")`.
- Tests use made up data and no network: `tests/test_engine_formats_<name>.py`. Add a small good file to `FILES` in `tests/test_engine_formats_damage.py`, where every plane and every entry is spoiled in turn. `tests/test_engine_formats_fuzz.py` takes it from there. It damages sizes, types, parts, bytes and numbers one at a time, and its table `FREE` needs a line if a size is fixed by no other part.

## 4. Judge

The reading that is judged as the rule is always the landing that the reader returned, and never a second decoder in the script. Only the rivals are made in the script.

Three questions, each on gate, up, down, each tier and the dense matrix **on their own**:

1. **Error.** `judge.relative_error` against the original. Is it in the band of its bits, and has every other reading at least twice that error? Then it is proven (S-FMT-6).
2. **Pull.** Some right readings cannot pass that, because another reading differs in a few weights or only in its scales, or because the file lies outside the estimated bands. `judge.pull(winner, rival, original)` asks how much of the original the rival still explains beside the winner. 0: the winner has it all. 1: the rival. About one half: both are wrong in the same way. Up to 0.25 the rival is ruled out. No band is needed.
3. **Gain and bend.** Pull sees only the rivals it is given, so it counts only if the best factor (`judge.gain`) is between 0.8 and 1.25 and the original follows the restored weights in a straight line (`judge.bend`, at most 0.1). A rule that cut the largest weights of one set was found that way.

`report.Report` does all three and prints one line for a part, with the error and the pull of every rival. `BY PULL` marks a part that the error alone could not decide. A script gives it the rivals of its format: bit order, tile order, turn, factors. **The close ones are mandatory**: `report.close_rivals` adds the scales of the next row and group and the numbers one step higher, and a format with groups also needs a group edge one column off. Without them, a reading that is wrong only in its scales would pass.

- `wrong_rule` means that even the best reading fails, or that a rival is better than the rule.
- Calibrated, smoothed or pruned files may lie above the band. Report the number. Do not move a band or a limit to let a file pass.
- At 1 to 1.7 bits some right readings are refused: calibration moves the gain below 0.8, and a coder that saves bits bends the line. Say so and leave them open.
- `judge.error_by_position` finds a wrong order of scales. Compare in the turned form, since undoing a turn spreads an edge error and hides it.
- Sorted neurons (Q3, Q4, Q5) are put in order first: Q3 and Q4 follow the order that their cards state, and for Q5 each neuron is found by its likeness to the original.

`write_again.py` is a second test without a band: the original is encoded again with the scales in the file, and the codes must be equal. It also shows steps that the error cannot see, such as the rounding to INT8. Calibrated files choose other codes on purpose, so a low share says nothing there.

Only a run on real bytes sets `proof=Proof.REAL_BYTES`, with date and numbers in `proof_record`, and with the parts that were not accepted. All else is `ARITHMETIC` or `NONE` with its `open_point`, and `registry.identify` refuses it. A proof script asks with `unproven=True`.

## 5. Known good run

INT8 with one scale per row and the regular turn of 256 (set C), all six experts and the dense matrix: gate and up 0.74 to 0.75 percent, down 0.82 to 0.84, dense 0.83. Numbers one step higher 2.7 or more, no turn 137, the Sylvester table 141. If your tools give these numbers, they work.

## 6. The proof scripts

| Script | Formats | Keys |
|---|---|---|
| `prove_plain.py` | INT8, INT4, FP8, NVFP4, MXFP4, packed level codes | A B C Q1 Q2 Q7 Q8 Q10a Q10f Q11 Q12 Q14 Q15 Q16 Q17 Q20 Q24 (dense) M1 |
| `prove_coded.py` | EntroPack, EXL3 | Q10d-1.7 to Q10d-3.4, Q10e-1.8 to Q10e-3.4, Q10g Q10h Q18 Q28 Q29 |
| `prove_sn.py` | SwiGLU 5-3-5, SN-LM, SN-QTIP | Q6 Q3 Q4 Q5 |
| `prove_nested.py` | nested trellis | Q24 |
| `prove_fitq.py` | FITQ | Q26a Q26b Q27 dense codes |
| `prove_groups.py` | INT4 with zero points or input factors, MXFP4 and NVFP4 with a turn of 32, E8P | Q21 Q19a Q19a-first Q19b Q19c Q13 |
| `prove_rows.py` | trellis along the row | Q10b Q10c Q30 Q30-first Q33 Q33-first M3 Q32 |

Each takes the keys on the command line, fetches what is missing (up to 32 MB a set), and ends a set with two lines: `SUM` with the verdict, and `MEASURED` with the largest error of each kind, which goes into the weight set card. The exit code is 1 if a part was not accepted. That is the case for Q10d-1.7, Q10e-1.8, Q24 and Q26b and for `codes`, as their cards say.
