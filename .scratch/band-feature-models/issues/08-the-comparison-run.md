# 08: The comparison run

**Type:** task
**Status:** resolved
**Blocked by:** 04, 05, 06, 07

## Question

Run the agreed candidates against the linear quadrant classifier under the agreed protocol and settings, and apply the win rule. Report each model's three figures with their spread across participants, the paired differences the win rule asks for, how long a run took, and the verdict: which model wins, or that the linear classifier stays.

Throwaway code on a `prototype/` branch that calls `cross_validate` with each candidate's `make_model`; nothing under `backend/src/cortexdj/` changes. Not the build.

## Answer

Resolved 2026-11-23. **The linear classifier stays.** Both candidates scored below it, on every one of the ten fold seeds, and the bigger the model the worse it did.

Code: `prototypes/band-feature-models/compare.py` on branch `refs/heads/prototype/band-feature-models-comparison` (commit 734167e, local only, never merged). Output: `evidence/comparison.log` and `evidence/comparison.json` (every model's per-participant figures). Run with `uv run --directory backend python ../prototypes/band-feature-models/compare.py run data/deap <out.json>`.

**Setup.** As tickets 04 to 07 set it: the three models on fold seeds 0 to 9 with the init seed fixed, each participant's score averaged over the 10; settings from ticket 06's table; the channel-graph model copied from LibEER's `DGCNN.py` as it runs for 32 electrodes (128 values per channel, ticket 06's comment). Before the run, only training loss was looked at, on participant 1: after 300 epochs the linear classifier's was 0.448, the MLP's 0.026 and the graph model's 0.132.

| model | weights | arousal | valence | mean | sd of the mean across participants | held-out scores below 0.1 or above 0.9 | time per full run |
|---|---|---|---|---|---|---|---|
| linear | 258 | 0.561 | 0.601 | 0.581 | 0.051 | 7% | 8 s |
| plain MLP | 8,386 | 0.547 | 0.579 | 0.563 | 0.048 | 70% | 18 s |
| channel-graph | 1,051,523 | 0.539 | 0.554 | 0.547 | 0.045 | 36% | 33 min |

Against the linear classifier, on the mean, from the 32 per-participant differences:

| candidate | gain | 95% interval | arousal | valence | participants better / worse | Wilcoxon one-sided p |
|---|---|---|---|---|---|---|
| plain MLP | -0.018 | -0.025 to -0.010 | -0.013 | -0.022 | 6 / 26 | 1.00 |
| channel-graph | -0.034 | -0.042 to -0.026 | -0.021 | -0.047 | 2 / 30 | 1.00 |

**The win rule (ticket 07), applied.**

1. *Worth:* both intervals are wholly below 0.03, and wholly below zero. The linear classifier stays.
2. *Real:* neither passes the paired test; the differences lean the other way.
3. *Neither axis gives way:* both candidates fall more than 0.01 below the linear classifier on both axes, so each would be rejected on this alone.
4. *Both clear:* does not apply. For the record, the graph model is 0.016 below the MLP (interval -0.022 to -0.011).
5. *Near miss:* not one. These are losses, not small gains.

**The figure nested over participants** is 0.581, the linear classifier's own: it was the best model on the other 31 for every one of the 32 participants, so the selection never wavered and there is no optimism to remove.

**What else the run shows.**

- **The spread of paired differences is about 0.02** (0.020 for the MLP, 0.023 for the graph model), a standard error near 0.004. This is the number tickets 03 and 07 lacked: a gain of about 0.01 is detectable with 32 participants and 10 seeds, and a later stage can use it.
- **The candidates' scores pile up at the ends**, as ticket 06 warned: 70% of the MLP's held-out scores are below 0.1 or above 0.9, against 7% for the linear classifier. Moot with no winner.
- **The graph model takes 33 minutes a run on CPU** with eight runs sharing ten cores, against 18 seconds for the MLP. Anything this size belongs on Modal.

**Limits.** This tests the two candidates as declared, with settings fixed in advance, not bigger models in general. Both were trained with a light weight decay for 300 epochs and no early stopping, and the MLP's training loss of 0.026 shows it memorized its training windows, so a differently regularized MLP might do better. The protocol rules out trying that here: it would be a new candidate. The result agrees with the published evidence (ticket 02), which found no feature-vector model reliably ahead of a simple classifier on DEAP. One init seed; the graph model is a copy of LibEER's code, read once, not checked against LibEER's own numbers.

## Comments

- 2026-11-23: tickets 04, 05 and 06 resolved. Run the linear classifier and both candidates on fold seeds 0 to 9 with the init seed fixed, average each participant over the 10, and report the figure nested over participants (ticket 04). Settings are the table in ticket 06; before building the channel-graph model, read LibEER's DGCNN source and its DEAP config to copy the layers exactly. Also report each model's share of held-out scores below 0.1 or above 0.9. While building, look at training loss only.
