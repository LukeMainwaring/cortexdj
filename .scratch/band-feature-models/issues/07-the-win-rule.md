# 07: The win rule

**Type:** grilling
**Status:** resolved
**Blocked by:** 01, 04

## Question

What does a candidate have to show to replace the linear classifier? The starting rule is a gain of about 0.03 on the single number (the mean of arousal and valence balanced accuracy over the 32 participants). Decide whether that margin holds against how far the headline moves by chance, whether the gain must also hold as a paired difference across participants, what happens when a candidate wins one axis and loses the other, and what a tie means given that the linear classifier is the one that can be explained weight by weight.

## Answer

Resolved 2026-11-23, in a grilling session with the user.

**Where 0.03 came from.** `ml-rebuild`'s "which model survives" ticket wrote "wins by about 0.03", settled by argument on a day no model had been run. It is a judgment about worth, not a measurement, and this ticket records it as one.

**Two jobs, kept apart.**

- *Is the gain real?* Measurable, and the floor is about 0.01: the same model on two partitions differs per participant with a spread of about 0.025 (ticket 01), a standard error near 0.004 over 32 participants. The paired test below does this job with the spread the run measures.
- *Is the gain worth a more complicated model?* A judgment. The reasons for 0.03: the `ml-rebuild` map prefers the model that is easier to explain "over one that gains a point or two", and 0.03 is the smallest round number above that; published gains of about 2 points on band features shrank or vanished on reproduction (ticket 02); the linear classifier sits 0.08 above chance, so 0.03 is over a third more signal. Anything from 0.02 to 0.03 is about equally defensible.

**The rule.** A candidate's gain is its 10-seed figure nested over participants minus the linear classifier's 10-seed figure (ticket 04), on the single number, reported with a 95% interval from the 32 per-participant differences.

1. **Worth:** if the whole interval is above 0.03, the candidate clears the threshold. If the whole interval is below 0.03, the linear classifier stays. If the interval straddles 0.03, the rule does not decide: the result goes back to the user with the numbers, including how the gain splits across axes and participants.
2. **Real:** the gain must also pass a one-sided Wilcoxon signed-rank test at 5% on the 32 per-participant differences (candidate minus linear, each a 10-seed average), Holm-adjusted for two candidates. This catches a gain carried by three or four participants.
3. **Neither axis gives way:** a candidate is rejected if arousal or valence comes out more than 0.01 below the linear classifier's, whatever the mean does. The app shows both axes as a quadrant.
4. **If both candidates clear all three:** the plain MLP ships unless the channel-graph model beats the MLP under the same rule, MLP in the linear classifier's place.
5. **A near miss** (the whole interval below 0.03, some gain): the linear classifier stays, the result is recorded, and there is no rerun under other settings in this map. It becomes a note for the next stage.

**Not decided here:** a candidate that wins with scores piled up at 0 and 1 has won the comparison and cannot ship as trained. That stays in the map's Not yet specified until there is a winner.

The interval's form (a t-interval on the 32 paired differences of the selected candidate against the linear classifier) is this ticket's detail, not something the user was asked.

## Comments
