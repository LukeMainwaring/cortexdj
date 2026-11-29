# 09: Where the result is recorded

**Type:** grilling
**Status:** resolved

## Question

The linear classifier stays (ticket 08). Where does that result live once this map is done, and what else changes? Decide: whether the comparison gets a short note under `docs/research/` or a line in an existing doc, with which numbers; how `docs/ROADMAP.md`'s Phase 4 bake-off line is rewritten into the stages that remain (raw-window models, then a fine-tuned CBraMod) and what it says stage 1 found; whether the README's 0.58 gains a word on the partition drift ticket 01 measured (0.583 on the shipped partition, 0.581 averaged over ten); and whether the two prototype branches and the two research branches are kept or deleted. Say whether this is small enough to do without a spec.

## Answer

Resolved 2026-11-29, in a grilling session with the user.

- **The comparison ticket is the detailed record.** No new note under `docs/`: ticket 08 already holds the tables, the protocol and the limits, tickets stay where they are, and `docs/research/` is for outside sources, not our own runs.
- **The durable docs carry one sentence each.** `docs/ROADMAP.md` says what stage 1 found and links ticket 08. The README's classifier bullet gains a clause that a small neural network and a channel-graph model on the same features scored lower.
- **The roadmap's bake-off line becomes two stages:** models trained from scratch on raw windows (a real EEGNet or similar), then a fine-tuned CBraMod, each starting only if the user still wants more after the one before. Both reuse stage 1's comparison rules (ten fold seeds, the 0.03 threshold, a gain of about 0.01 now detectable) and run on Modal. Direction only. The recipe-search line stays as it is.
- **The 0.58 does not change.** The README's 0.58 and `DEVELOPMENT.md`'s 0.583 ± 0.053 stay as they are, with no mention of partition drift: 0.583 on the shipped partition and 0.581 over ten both round to 0.58, and `DEVELOPMENT.md`'s figure is what a rerun is checked against.
- **Branches:** the two prototype branches are pushed with no PR. The two research branches stay as they are. The two agent worktrees from this effort are removed once checked for uncommitted work; the older `ml-rebuild` worktree is left alone.
- **No spec.** The change is a few lines in two files, made directly on the same draft PR as this map.

## Comments
