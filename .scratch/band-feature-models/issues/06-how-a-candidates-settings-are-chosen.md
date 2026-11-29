# 06: How a candidate's settings are chosen

**Type:** grilling
**Status:** resolved
**Blocked by:** 04, 05

## Question

A bigger model has settings the linear classifier does not (hidden size, dropout) and may want its own learning rate, epochs and weight decay. How are they set without a search on the folds the comparison is scored on: fixed from the research, picked once on data the comparison protocol sets aside, or a small stated grid inside that protocol? Say whether the linear classifier's own settings stay as they are for the comparison.

## Answer

Resolved 2026-11-23, in a grilling session with the user.

- **No search.** Each candidate's settings are fixed once from published values and written down before any candidate is scored. No grid and no second try: a second try that looks at held-out scores is a new candidate, and both slots are used.
- **Weight decay: 1e-4 for both candidates**, the published value (LibEER's DGCNN on DEAP), with dropout of 0.5 as the regularizer. The recipe's 3.0 shrinks every weight hard at every step and would likely stop a hidden layer learning.
- **The known cost of a light decay:** it is what pushed 30 to 50% of the linear classifier's held-out scores to the ends before `ml-rebuild 12` fixed the decay. Balanced accuracy reads only which side of 0.5 a score falls, so the comparison is unaffected, but a winner may not be shippable as trained. The comparison run reports each model's share of held-out scores below 0.1 or above 0.9.
- **Learning rate 0.01 and 300 epochs for both candidates**, the recipe's values, so a candidate differs from the linear classifier only in the model and the weight decay. 0.01 matches the published value. The epoch count is a guess: the published 150 came with an epoch picked on validation trials, which is ruled out here, so neither 150 nor 300 has evidence behind it.
- **The channel-graph model copies LibEER's DGCNN configuration for DEAP as its source code has it:** one graph layer, 64 values per channel, Chebyshev order 2, dropout of 0.5 on the dense layer, and its way of starting and normalizing the connection table. Where the config file has 64 and a comment says 128, take the 64 the code runs. Our `Standardize` replaces its input normalization. The comparison run reads LibEER's source to pin the output layers exactly; reading their code is not looking at our scores.
- **The plain MLP** is as ticket 05 gave it (64 hidden units, dropout 0.5), with the settings above.
- **The linear classifier runs with its shipped recipe unchanged.** Tuning it is the recipe search this map rules out.

| | linear | plain MLP | channel-graph |
|---|---|---|---|
| learning rate | 0.01 | 0.01 | 0.01 |
| epochs | 300 | 300 | 300 |
| weight decay | 3.0 | 1e-4 | 1e-4 |
| dropout | none | 0.5 | 0.5 |

## Comments

- 2026-11-23: amended while building ticket 08. Reading `LibEER/models/DGCNN.py` showed the premise of "take the 64 the code runs" was wrong: the config file has 64, but the constructor overrides it to 128 whenever there are 32 electrodes, so 128 is what runs on DEAP. The comparison uses 128, following the decision's reason (copy what the code runs) over its number. The output layers, also from the source: the 32 by 128 values flattened to 4,096, a dense layer to 256, then a dense layer to the 2 logits with no nonlinearity between them, and dropout of 0.5 after the graph layer, after flattening and after the first dense layer. About 1.05 million weights. The user was told, not asked.
