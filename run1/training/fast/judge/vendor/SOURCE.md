# Vendored code

Copied unedited on 11 November 2026 from the labeling session's worktree
`pt_renderer-luna-reward-20261110`, branch `claude/luna-reward-20261110`, commit `cbb52c07` (first copy was `1d687dc4`;
only `measured_sheet.py` changed since: colour-word angles calibrated on the training rows),
folder `research/jarvisevo_successor/luna_reward_20261110/`. Do not edit here; re-copy and update the hashes.

| File | sha256 | What it is |
|---|---|---|
| `fact_sheet.py` | 2fa413e5e59169d7c40df4814dc3f930b088ce9729fcb5ea6c752ed6aa56c7a1 | Program fact sheet and request wording (`fs-prog-v0`) |
| `measure.py` | 36f63533a5470ddb39f0c70cf62063a4233243dc164a007c51aa2c49091be28e | CIELAB measurement of two renders (`meas-v1`), numpy |
| `measured_sheet.py` | 55aaeb873b28c228f81e91f2a89aeee837183e541901ba3c817227f5437709e8 | Measured fact sheet, requests v1 and v2, bounds (`fs-meas-v1`, and `fs-meas-v2` with `amounts='net'`). Re-copied on 12 November from commit `bde0d8c1`; the v1 path is byte-identical in its outputs (their statement, 51 tests). M1 and M2 used `ebce375b...` from `cbb52c07` |
| `measure_box.py` | db150650456294f886e02e2a9b7bdaa4f3a9c1337946bc421467828df24d022a | Their box worker; kept for reference, not imported |

`training/fast/judge_e4/`, `training/fast/test_judge_e4.py` and `training/fast/ops/judge_e4/` were taken with
`git checkout` from branch `claude/step1-frozen-control-20261111` at commit `33863dd4` (the E4 test).
