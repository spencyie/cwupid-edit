# The RL reward (plan section 8.3)

The reward of the plan of record, `CURRENT_PLAN_LABELS_AND_REWARD.md` version 2026-11-24.80, built as a
self-contained package. Allowed by register item `code.reward_now` (25 Nov 2026) on one condition: every
weight and threshold lives in one settings file.

**In the trainer: the similarity-only mode, behind an option that is off by default** (`--reward similarity`,
below). Without it `training/fast/rl_train.py` pays "valid = 1, invalid = 0" as before. The full mode (checks,
judge, Cwupid) is not wired. Nothing here has been run on a GPU, on a real photo or on a real label file. No
run was started and nothing was spent.

```
U = 0                    invalid or stopped
U = 1 + c + u            valid;  c = the weakest critical measured check (1 if there is none), 0 <= u < 1
u = (1 - wJ) x v + wJ x J    v = weighted mean of similarity F, measured effect E, gated quality Q
F = exp(-D)              D = distance to the comparison image, in units of the SFT editor's typical distance
Q paid = gate1 x gate2 x Q   gate1 = adherence, gate2 = similarity window; Q = Cwupid gain, 0.5 = unchanged
```

Roles: specific, general, open. Not built, by decision: the selective role, the exact-number role, the
reference-set bonus, any remix as a reference. The comparison image is Lightroom's exported final, because RL
pairs carry no edit settings. The editor's own self-assessment is not an input.

## Files

| File | What it is |
|---|---|
| `settings.json` | Every weight, threshold and scale, each with its register id and that item's status |
| `settings.py`, `show_settings.py` | Loads and checks the file; lists it |
| `labels.py` | What the reward reads from a label; the pinning number; a reader for the labeling run's rows |
| `parts.py` | The raw parts of one result (distances, measured changes, judge grade, Cwupid scores) and the log line |
| `formula.py` | The arithmetic above. Pure Python. The only numbers in it are 0 and 1 |
| `interfaces.py` | The four things to be measured, as interfaces, with stand-ins for tests |
| `adapters.py` | Thin real adapters behind those interfaces |
| `scorer.py` | `RewardScorer`, the entry point for a caller that holds the images |
| `pool_reward.py` | The similarity-only reward of the first pilot rung, measured in the render pool: the worker half, the trainer half, the control shuffle, the per-update log |
| `rescore.py` | Tool: score a log again under a different settings file |
| `reward_check.py` | Tool: the reward check of proposal section 4.2, from a reward log |
| `check_files.py` | Tool: the same check from a folder of rendered results, measured here |
| `facts.py` | The measured checks on pixels, with the labels' own measuring code |
| `vendor/luna_reward_20261110/` | That code, byte-identical, with its commit and SHA-256 in `SOURCE.json` |
| `test_*.py` | 249 CPU tests; `training/fast/test_rl_reward.py` adds 8 that run `rl_train.run` on the tiny model |

## Calling it

```python
from training.fast.reward import RewardScorer, Settings, label_from_export

scorer = RewardScorer(Settings.load(), mode='full',            # or mode='similarity_only'
                      metrics=..., effects=..., quality=..., judge=...)
label = label_from_export(visit_row, pair_edit_facts)           # one request of one pair
pair = scorer.prepare_pair(label, untouched, comparison)        # once per photo and request
parts, result = scorer.score(pair, status='complete', result=rendered)   # once per draw
result.utility                                                  # U
scorer.log_line(parts, result)                                  # one JSON line: every raw and scored part
```

- A judge grade or Cwupid scores computed elsewhere can be handed in (`judge_grade=`, `quality_result=`), as
  can distances and measured changes. What is not handed in is asked of the adapter.
- In full mode, a part the formula needs with neither a value nor an adapter stops the run at the first result.
  A part whose adapter answered "could not measure" scores as unresolved and is named in `result.unresolved`.
- **Two modes.** `similarity_only` (first pilot rung): a valid result scores 2 + F. `full`: the formula above.
  `collect='all'` measures everything in either mode, so a rung-A log can be re-scored in full.

## Rung A in the trainer: `--reward similarity`

The trainer never sees rendered pixels, so the render pool worker measures each valid final render against the
pair's comparison image and hands back the raw distances; the trainer scores them (`similarity_only`: a valid
edit is paid 2 + F, an invalid or stopped one 0) and logs them.

| Option | What it does |
|---|---|
| `--reward similarity` | Turns it on. Default `valid`: 1 for a valid edit, 0 otherwise |
| `--reward-finals DIR` | Comparison images, one per pair, named by the manifest row's `final_sha256` |
| `--reward-overrides FILE` | JSON of setting name -> value laid over `settings.json`, for measured numbers |
| `--reward-settings FILE` | Another settings file instead of `settings.json` |
| `--reward-log DIR` | Per-update logs (default `<out>/reward_log`) |
| `--reward-control-seed N` | Control run: each photo of an update is paid another photo's four rewards |

**Comparison images.** `<final_sha256>.jpg`, the stored final unmodified (its bytes are checked against the
name), or `<final_sha256>.png`, a smaller 8-bit copy that keeps the final's embedded colour profile:

```bash
python -m training.fast.reward.pool_reward prepare --stored <stored finals> --out <finals folder> --long-edge 512
```

Any size works: the worker resizes the final to the render's exact size with `cv2.INTER_AREA`. Every image is
brought to sRGB by its own embedded profile before measuring (the corpus JPEGs and the stored finals seen so
far are Display P3; our renders hold their source's encoding). A file with no profile is read as sRGB.

**Which distances.** Those with weight above 0 in `similarity.metric_weight`. CIEDE2000 is numpy only. FLIP
needs `flip_evaluator`, LPIPS needs `lpips`. If a requested one is not installed the run refuses to start; to
run on CIEDE2000 alone, say so in the overrides file:

```json
{"similarity.metric_weight": {"ciede2000": 1.0, "flip": 0.0, "lpips": 0.0},
 "similarity.metric_scale": {"ciede2000": 3.6, "flip": 0.12, "lpips": 0.15}}
```

**Before the pool starts** the run checks the packages, the folder and that every pair it will visit has a
comparison image. A comparison image that turns out unreadable mid-run does not stop the run: that photo's
four draws get no similarity (they tie) and the update's entry counts it (`valid_unresolved`).

**Logs.** `<out>/reward_log/reward_NNNNNN.jsonl.gz`, one line per result with every raw part, and
`<out>/REWARD_SETTINGS.json`, the settings the run scored with. To re-score offline:

```bash
python -m training.fast.reward.rescore --log <out>/reward_log/reward_000000.jsonl.gz --settings other.json --mode similarity_only
```

Each update's entry in `RL_UPDATES.jsonl` gets a `reward` block: mean D, mean D of the untouched photo, the
share of valid draws closer to the final than the untouched photo, seconds per result in the worker.

## Labels for the full reward

A per-pair label file has one JSON line per pair and request; `labels.label_from_pair_row` reads exactly:

| Field | From | Read |
|---|---|---|
| `pair_id` | the pair | |
| `edit_facts` | the pair's note decision (`note-decisions.jsonl.gz`) | `id`, `scope`, `attribute`, `direction`, `tier` |
| `notes` (optional) | the same note decision | `n`, `facts` (which note each fact was grouped into) |
| `visit` | the RL visit row | `role`, `wording_style`, `source`, `slot`, `length_class`, `language`, `request`; `measured_facts` (Luna rows) or `requirements` (`rid`, `mode`) and `verified_fact_ids` (old clause lists) |

`check_files.py` also reads `before_sha256`, `final_sha256`, optional `measured_whole` (the label row's 12 Nov
whole-picture numbers, to show the box measures the same) and optional `results` (the folder name).

On the 2,000 real RL label rows of the export sample every row parses. Measured checks per request:

| Role / wording | Rows | With at least one check | Checks, mean | Critical, mean |
|---|---:|---:|---:|---:|
| general / plain | 667 | 91.2% | 3.0 | 3.2 (of rows with a check) |
| general / feeling, scene | 667 | 0% | 0 | 0 |
| specific / plain, vision | 666 | 92.8% | 4.7 | 4.9 (of rows with a check) |

Over all 251,032 RL visits the same shares hold (general plain 92.0%, specific 93.4%); old clause lists carry
7.2 facts each, open requests none. 20 asked black-and-white facts get no check (no scale).

## Measured checks on pixels

`facts.FactMeter` measures with `measure.py` and `measured_sheet.measure_fact`, the code the RL labels were
measured with on 12 Nov (`measure_final_box.measure_files`: each image in its own colour space, both at 512
on the long edge, masks from the untouched photo). They are vendored byte-identical from pt_renderer,
branch `claude/editor-labels-20261115`, commit `6cecf4fd` (last changed 11 Nov), and loading refuses a copy
whose SHA-256 differs from `SOURCE.json`. Vendored rather than imported because that checkout is not on the box.

On the 48 stored pairs of the 25 Nov preview run (SFT validation pairs, whose facts were measured on our
render of the person's settings): our render passes 167 of its 175 critical checks (95%), the Lightroom final
164 of 175 (94%). These are not RL pairs; RL pairs' photos are not on this Mac.

## The reward check from files

```bash
python -m training.fast.reward.check_files --root DIR --overrides scales.json --mode full
```

`DIR/pairs.jsonl`, `DIR/sources/<before_sha256>.jpg`, `DIR/finals/<final_sha256>.jpg` and, per pair,
`DIR/results/<pair_id with ":" as "__">/<candidate>.png` (or `.jpg`, `.npy`, or an empty `.invalid`) plus an
optional `scores.json` with judge grades and Cwupid parts. Candidates: `do_nothing`, `own_edit`,
`most_likely`, `draw_<k>`, `own_quarter`, `own_half`, `most_likely_quarter`, `most_likely_half`. Missing
`do_nothing` is the untouched photo; missing `own_edit` is the Lightroom final measured as on 12 Nov. It writes
`check_log.jsonl.gz` (re-score with `rescore.py`, or re-run `reward_check.py --log`) and `check_report.json`.

## The settings file

```bash
python -m training.fast.reward.show_settings --open
```

lists every entry that is not DECIDED or MEASURED: 63 of 84 today. Decided on 25 Nov and in force: the ramp
at the band edge (`reward.band_ramp`) and the pinning number (`label.pinning_formula_human`).
A test compares every register id and status in the file with the plan's register when that file is on the
machine.

Both candidate rules of proposal section 4.8, for requests that name nothing, are settings and are **off**:
`nothing_named_rules.closer_than_untouched` (the quality bonus only for a result closer to the comparison
image than the untouched photo) and `nothing_named_rules.min_visible_change`.

## The tools

```bash
python -m training.fast.reward.rescore --log results.jsonl --settings other.json --mode full --out rescored.jsonl
```

```bash
python -m training.fast.reward.reward_check --log check.jsonl --settings settings.json --json report.json
```

The reward check reads one log line per candidate (`candidate` = `do_nothing`, `own_edit`, `most_likely`,
`draw`, `own_quarter`, `own_half`, `most_likely_quarter`, `most_likely_half`) and reports, by role and
wording style, how often the person's own edit ranks first, how often do-nothing or a shrunken edit ranks
above it, and how often the person's own edit passes its own measured checks. The plan sets no pass rate, so
it gives rates and no verdict.

### Which measured checks can lower the reward band

The 25 November coordinator's proposal for owner review sets `checks.critical_rule` to
`per_note_whole_first`. A cited note contributes its largest whole-image fact when it has one, or its
largest zone or colour-band fact otherwise. The export supplies ordinal size tiers. Ties retain the
fact order in the published note. The chosen fact must meet `checks.critical_tiers` to count as
critical. All named, measurable facts still enter the measured-effect average. Gate 1 uses the
weakest critical satisfaction when any critical check exists, and the average when none exists.

The alternatives are `per_fact` (all named measurable facts), `per_note_largest` (one per note,
irrespective of scope) and `whole_only` (only whole-image facts). The same size threshold applies to
each. Historical clause lists spell out individual requirements, so each verified clause is its own
unit for the per-note rules. Ungrouped facts count individually. An archived settings file that
predates this option retains its original per-fact behavior. The file and log reward-check tools
show each rule's pass count and denominator for the person's edit and the available quarter and half
edits. Denominators include only requests that have a critical check under that rule.

### The upper cap of a check whose request states no amount

`checks.unstated_cap_rule` (PROPOSAL, the coordinating session's decision of 26 Nov for the owner's review:
the cap must never sit below what the person did). The default stays `plan` until the owner decides.

| Value | Upper cap when no amount is stated |
|---|---|
| `plan` (default) | The plausible cap, as before. Scores are exactly what they were (a test compares 600 scorings) |
| `none` | No upper cap |
| `own_factor` | The larger of the plausible cap and `checks.unstated_cap_own_factor` (1.5, at least 1) times the person's own change for that fact, with the plausible cap's ramp fraction |

A stated amount keeps its size tier under every value. A fact whose own change could not be measured keeps
the plausible cap; a kind of change with no cap stays without one.

**Where the person's own change lives: on the raw parts** (`RewardParts.own_measurements`, change id →
value), not on the label. It is a measurement made at run time, like the untouched photo's distance to the
final that the parts already carry, while the label holds only what the label file says. Carried on every
result, a log line can be re-scored under any cap rule on its own.

- In the pool worker (`--reward full`), measured once per photo: the stored final resized to the render's
  frame, against the untouched photo at that frame, each in its own colour space. That is the same
  measurement a result gets, so the two are compared like for like. It is not `measure_files`'s 12 Nov
  frame; on JPEG pairs the two differ only by resampling.
- In `check_files`: the supplied `own_edit` render when there is one (a pair with edit settings), else the
  Lightroom final measured as on 12 Nov.

The reward check reports, under each value side by side (with the settings' critical rule): how often the
person's own edit passes every critical check, and how often a shrunken edit outranks it.

### Blends, and the overdone check

When `own_quarter`, `own_half` or `own_overdone` has no render, `check_files` makes it as a blend in CIELAB
from the untouched photo toward the person's edit (the supplied `own_edit` render, else the Lightroom final)
at 0.25, 0.5 and 1.5; `most_likely_quarter` and `most_likely_half` likewise toward `most_likely` when that
has a render. Both images are brought to sRGB by their own profile at the untouched photo's working size,
L, a and b are interpolated (1.5 extrapolates; the result is clipped to sRGB), and the blend is measured as an
sRGB image. A supplied render always wins. Every blend is marked `blend` in the log (what it goes toward, the
factor), counted per candidate in the report (`candidate_sources`, `<candidate>_is_blend`), and written to
`results/<folder>/blends/<candidate>.png` so the judge and Cwupid can score it. `--no-blends` turns them off.
On RL pairs, which have no edit settings, the blends are the only quarter, half and overdone versions of the
person's edit: they are blends toward the final, not shrunken settings.

`own_overdone` is ranked against the person's edit on its own, never among its competitors: the report gives
`own_overdone_above_own`, and, under each `checks.unstated_cap_rule` value, how often it outranks the
person's edit. That is the question the saved cases cannot answer: whether removing or raising the cap lets an
overdone edit win.

**What a caller supplies for the overdone check on the 1,095 scoreboard pairs** (SFT validation pairs, which
have the person's settings), in one folder `DIR`:

- `DIR/pairs.jsonl`: per pair `pair_id`, `before_sha256`, `final_sha256`, `edit_facts` and `notes` (from the
  pair's validation note plan), and `visit`, the request the scoreboard uses (the pass-4 specific slot).
- `DIR/sources/<before_sha256>.jpg` and `DIR/finals/<final_sha256>.jpg`: the stored originals and Lightroom
  finals; the final is the distance reference.
- `DIR/results/<pair_id with every ":" as "__">/`, renders as 8-bit RGB PNGs of our renderer's output as
  rendered (512 on the long edge):
  - `own_edit.png`: the person's settings at full strength. With it, the person's own change for the cap
    rule and the end point of the blends are this render, not the Lightroom final.
  - `own_overdone.png`: the same settings at 1.5 times, scaled as the quarter and half were
    (`candidates.apply(program, all_controls(program), 1.5, check_program)`, pt_renderer `be679f59`); or an
    empty `own_overdone.invalid` when the scaled program fails validation. Without either, a 1.5 blend toward
    `own_edit.png` is made and marked.
  - `own_quarter.png`, `own_half.png`, `most_likely.png`, `most_likely_quarter.png`,
    `most_likely_half.png`, `draw_<k>.png`, as for the reward check.
  - `scores.json`: for every candidate, including `own_overdone`, and for `untouched`: `judge_grade` (H1b's
    level 1 to 5 under the visit's request) and `quality` (`aesthetic_appeal` and `para_look`, standardized
    as the reward's Cwupid scorer gives them). A candidate without them is scored with the judge's share and
    the quality bonus unresolved, which would decide the overdone question by omission. For blends: run once,
    score the PNGs under `blends/`, add them to `scores.json` under the candidate's name, run again.

```bash
python -m training.fast.reward.check_files --root DIR --overrides scales.json --mode full
```

Read "overdone above own" in the main table and in the cap-rule table under `plan`, `none` and `own_factor`.

## The full reward without holding the trainer (26 November 2026)

Rung B spent 9.0 of every 18.9 seconds per update inside `UpdateReward._ensure_models`, on the trainer's main
thread: the judge and Cwupid were called there and waited for. Three trainer options change where that work
happens. All are off by default, and a run without them is what both pilot rungs were. What a result is paid
does not depend on them: `test_pool_reward.Streamed` and `test_rl_reward.FullReward` pay the same seed all
three ways and compare every result.

| Option | What it does |
|---|---|
| `--reward-worker-inputs 1` | The render worker prepares the model scorers' inputs beside the render and hands their paths back (`WorkerReward._inputs`; the scorers say how through `worker_inputs()`). The trainer then asks the scorers through `quality_start` / `judge_start`, which return tickets (`ready()`, `result()`) |
| `--reward-stream 1` | `UpdateReward.pump` queues one batch of model passes when a learning unit's results are all in, and reads a batch when the card has answered. The learning pass of a unit waits for `models_in`, not for the trainer. A reward read earlier than that still waits for the card, so nothing can be paid a missing score |
| `--pool-balance 1` | Not the reward's, but it decides when the reward's measurements come back: an update's photos are dealt out over the render workers in visit order (`RenderPool.assign`). In a shuffled visit order, a photo's worker was its record number modulo the worker count, and the fullest of 20 workers got four or five of an update's 32 photos |

Also changed, with no option because no value can move:

- The untouched photo's files and its cached Cwupid parts are dropped four updates after the photo's last visit
  (`TrainerReward.forget_untouched`). Before, they were kept for the whole run: a pass over the whole pool
  would have left about 131 GB of them in memory-backed storage.
- A pair's final is decoded once per photo. The person's own change (`_own`) used to decode it a second time.
- A render worker frees a photo it drops (`pool._source`). A dropped photo's context sat in a reference cycle
  and stayed in memory until Python's collector ran a full pass, which is rare in a process that size: the
  "leak" both pilot rungs worked around by restarting the workers every 15 updates.

## Tests

```bash
python -m unittest discover -s training/fast/reward -t .
```

249 tests, CPU only, about 20 seconds. On the Mac they were written on: 247 pass, 2 skipped.
`python -B -m unittest training.fast.test_rl_reward` (6 tests, about 30 seconds, needs the renderer's local
test resources) runs the reward through `rl_train.run` on the tiny model: the inline pool, and once the real
pool with two worker processes.

## What was not tested, and why

| Part | State |
|---|---|
| LPIPS adapter | Not run. The `lpips` package is not installed here. Its test is skipped |
| FLIP adapter | Not run. The `flip_evaluator` package is not installed here. Its test is skipped |
| Cwupid | No model is loaded. `CwupidQuality` takes the function that runs Cwupid and the standardizing constants from the caller; only its combining arithmetic is tested |
| The judge (H1b) | No model is loaded. `CallableJudge` passes a function through |
| Measured changes on real photos | `PairMeasureMeter` wraps the labeling code's `measure_pair` and `measure_fact`, which are on branch `claude/editor-labels-20261115`, not here. Tested with stand-ins, and once by hand against the real functions on a synthetic 96-pixel image |
| CIEDE2000 on real photos | The numpy version is tested against Sharma's published pairs and scikit-image, on synthetic images only |
| `--reward similarity` on the box | Run only on the tiny model, on the CPU, with 48-pixel synthetic photos stored as `.npy` (inline pool, and once two real pool processes). Never with real JPEGs, real finals, the real editor or a GPU |
| The reader for label rows | Tested on rows shaped like the labeling run's files, with made-up values; never on the finished RL visit files |
| Speed | Not measured |

## Known problem, kept on purpose

Under the default settings a do-nothing edit on an open request scores 2.5 of 3 (a test documents it). The
same holds for feeling and scene requests. The two candidate rules above are the proposal's answers; the
owner decides between them on the evidence of the no-update measurement.

## Readings by the session that wrote this (not decisions)

Each is a setting or a line of `labels.py`, and each can be changed without touching the formula.

1. **Whether a request states an amount.** A Luna label row has no field for it. Without one, every
   Luna-written request counts as "asked for, no amount", so its pinning is at most 0.5. Old clause lists
   carry the field. `label_from_export(..., amount_stated=...)` takes it when it exists.
2. **Size words on the labels use the old edges.** The labels' slight / moderate / strong were assigned with
   lightness edges 4 and 8 (`reward.amount_tiers`, PLACEHOLDER), not the measured 5.4 and 11.5. The settings
   keep the old edges so a check agrees with its own label, and take the measured overshoot caps.
3. **Width of the ramp.** The register decides the ramp, not its width. Below the visibility threshold it
   spans half the threshold; at an amount edge a quarter of the edge; above the cap a quarter of the cap.
4. **Black and white, and a named tint, get no measured check.** No interval exists for them.
5. **Similarity-only mode** pays a valid result 2 + F (`similarity_only_mode.c_value`).
6. **Rule (b)** makes a result with no visible change fail a critical check (`acts_as`); the alternative only
   closes the quality bonus.
7. **The judge's side of gate 1** is linear between level 2 (closed) and level 3 (open).
8. **Feeling and scene requests pin nothing**, so their pinning is 0.
9. **Pinning's denominator** is every measured change of the pair, including ones Luna's check did not see.
10. **A missing judge grade** where the judge counts earns J = 0 and does not close the quality bonus.
11. **`quality_applies`** (`reward.quality_off_looks`) is a field on the label that nothing sets yet.

Not done: the plan's register still has an empty `code_pins` list; this package declares
`PLAN_VERSION = '2026-11-24.80'` and refuses a settings file written for another version.
