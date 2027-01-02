# One step of MAGI-2 on a real clip

`first_step` answers one question: does the network, as it is written in `src/dgx_monarch/engine/models/magi2`, understand
the published weights? It takes the last latents of a clip, mixes them with known noise at a known level, runs the
network once, and compares the answer with noise minus clean. Conventions that nobody has published are tried side by
side as variants. Nothing is decoded and no picture is made. The result is numbers.

## A run

From the root of the repository, in the environment of the engine measurements, with `PYTHONPATH=src`:

```
python -m benchmark.engine.magi2.first_step --role head --out RECORDS \
    --clips CLIPS --clip NAME --text FEATURES --other-text FEATURES_OF_ANOTHER_CAPTION \
    --picture-statistics CONFIG_OF_THE_PICTURE_ENCODER --weights FOLDER \
    --variants benchmark/engine/magi2/variants.txt --cells 16 28
```

On the GPU it runs under the guard of `benchmark/engine/README.md`: it refuses an unsafe start, and it ends a run that
takes too much memory. `--check-only` says whether it may start. `--device cpu` runs without the guard.

| Option | Meaning |
|---|---|
| `--clips`, `--clip` | a folder with `clips.json`, and the name of a clip in it. The file holds `picture` [channels, slices, rows, columns] and `sound` [latents, channels] |
| `--text`, `--other-text` | text features, one file for each caption. A tensor is named by prompt form and closing rows, for example `bare, closed \| 2`. The notes of the file hold `caption_sha256` |
| `--other-clip` | the name of another clip. Only `sound=other` needs it |
| `--picture-statistics` | `config.json` of the picture encoder. Only variants with raw latents need it |
| `--sound-statistics` | the model's sound statistics. Only `stored_latents=raw` needs it |
| `--weights` or `--small-copy SEED` | the published weights, or the small copy with random ones |
| `--variants FILE`, `--variant TEXT` | the variants, see below. `--base TEXT` stands under all of them |
| `--points` | grid points of the 16 steps, 10 if nothing is said. Every variant runs at each of them, in the same walk |
| `--cells HEIGHT WIDTH`, `--cut-from` | cut a piece out, from the centre or the first corner. It is then a clip of its own, with its own origin |
| `--slices` | take only the first slices. The sound is cut to the same time |
| `--seed` | seed of the noise. The noise follows S-NOISE-3 for the size of the piece and is the same for all variants |
| `--expert-layers` | layers whose expert loads go into the record. First, middle and last if nothing is said |

## Variants

One line is one variant: a name, a colon, and the fields that differ from the first candidates.

```
first candidates:
write first and table turned: coefficient_order=write read mix,mixing_direction=column is output
```

The fields are those of `Choices` and `Around` in `choices.py`. `variants.txt` holds the order of work of the
specification. A field that one step without references cannot show is refused. So are two variants with the same
fields. Four fields belong to this tool:

| Field | Options | Use |
|---|---|---|
| `caption` | `own`, `other`, `none` | a control: the caption of another clip, or no text rows at all |
| `sound` | `own`, `other` | a control: the sound of another clip, in the input and in the target. Compare its score with the one that the same sound has in its own clip |
| `picture_rows` | `in order`, `shuffled` | a control: the cells stand at each other's places, and each keeps its values and target |
| `stored_latents` | `normalized`, `raw` | what the clip's file is taken to hold |

## How it works

The weights do not fit into memory. So every variant runs the model folder's own `forward` on a thread of its own, and
the threads take turns. All stop in front of a layer and in front of each expert head. Then the tensors before are let
go, and one after the other runs on. A tensor is read once for all variants. They share nothing else. A test compares
every variant with a run of its own, byte for byte.

After each layer the tool prints the root mean square of the four streams for each variant. A number that grows from
layer to layer, or `nan`, means a state that explodes. A variant that fails is named in the record, and the others go on.
The record is written at the end, so a run that is ended early leaves only what was printed.

## Reading the marks

The record is one JSON file. For every variant at every level it holds, for picture and sound apart:

| Mark | Meaning |
|---|---|
| `score` | sum of (answer - target) squared over sum of target squared. 0 is perfect, 1 is an answer of zero, 4 is the right answer with the wrong sign |
| `cosine` | the direction alone. The size of the answer does not matter |
| `size` | size of the answer over size of the target |
| `best_factor`, `score_at_best_factor` | the single factor that fits best, and the score with it. A negative factor means a wrong sign |
| `by_slice`, `by_quarter_of_channels` | the score in pieces. The sound is cut into as many stretches as the picture has slices |
| `cosine_with_clean`, `cosine_with_noise` | what the answer is made of |
| `picture_without_a_network`, `sound_without_a_network` | the scores of zero (1), of the target with its sign turned (4), and of `input_at_best_factor` |

**`input_at_best_factor` is the mark to beat.** The noisy input alone, times one number, already scores below 1, because
most of it is noise. A network that only passes its input on can reach that. So "below 1" shows nothing yet.

**Raw and normalized latents have different targets.** Their scores are shares of different sums. Compare each with its
own `input_at_best_factor`, and not with the other score.

**A small difference means nothing, least of all in the sound.** One clip with the same
noise and level was run twice, with inputs that differed by rounding only. The picture scored 0.1059 and 0.1061, the
sound 0.1529 and 0.1593. A likely reason, not measured, is that a row close to a tie then takes another expert. Compare only variants of one clip, seed and level, and ask for the
same winner on other clips and seeds.

`expert_loads` says how evenly the rows went over the experts of a head: `evenness` is 1 for equal loads and 0 when one
expert took everything, `fullest` is the largest load over the mean one.

The record also holds the times for reading and running, the memory, the digests of all inputs, and the identity of the
weights.

## Time and memory

The tool prints an estimate before it starts. It is arithmetic in `estimate.py`, with speeds taken from two records.
