# 05: Which candidates enter

**Type:** grilling
**Status:** resolved
**Blocked by:** 02

## Question

Which models are compared against the linear quadrant classifier, and how many? Each reads one window's 128 band features and is a torch module with one logit per axis. Name each candidate's shape (layers, widths, what regularizes it) closely enough that the comparison run can build it, and keep the list short: every extra candidate is another chance for a lucky winner.

## Answer

Resolved 2026-11-23, in a grilling session with the user. Two candidates against the linear quadrant classifier; the third slot the protocol allows stays empty.

- **Candidate one, the plain MLP:** the same `Standardize` in front, then `Linear(128, 64)`, ReLU, dropout of 0.5, `Linear(64, 2)`. About 8,400 weights against the linear classifier's 258. It asks one question: does any nonlinearity help. 64 is the low end of what the trial-safe studies used (ticket 02); wider only overfits more on 480 windows.
- **Candidate two, the channel-graph model:** the same `Standardize` in front, then the 128 features read as 32 channels with 4 band values each; a learned 32-by-32 table of how strongly each pair of channels is connected; one graph layer that mixes each channel's values with its neighbours' through that table; ReLU; then the channels flattened into a small output layer giving the 2 logits. Plain torch, no new library. It is the only family with a repeatable published gain on band features (DGCNN and GCBNet, on SEED; -0.7 to +2.0 macro-F1 on DEAP, ticket 02).
- **The user accepted what candidate two costs:** it is well past "slightly more complicated", and if it won, the app would ship a graph model in place of one that can be explained weight by weight. The win rule (ticket 07) is where that cost is weighed.
- **No second MLP.** A wider or deeper MLP tests candidate one's idea with a different setting, which is a settings search under a candidate's name.
- **One training loop.** Both candidates train through `cross_validate`'s fit as it stands: every window in one batch, a fixed number of epochs, no early stopping, no validation trials. They may differ from the linear classifier only in learning rate, epochs and weight decay. Early stopping would cost a fifth of a participant's training trials for a gain the research put at 1 to 3 points inside a 20-point spread, and a winner ships through the training code unchanged.
- **Left to ticket 06:** the graph model's remaining numbers (features per channel after the graph layer, how many steps of neighbours the layer reaches, how the connection table starts and is normalized, where its dropout sits), and each candidate's learning rate, epochs and weight decay. The recipe's weight decay of 3.0 was chosen for the linear layer and would likely flatten either candidate.

## Comments
