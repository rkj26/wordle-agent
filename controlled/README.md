# Fresh PPO comparisons

[Progress](../runs/controlled_1000/progress.csv) | [Policy settings](../runs/controlled_1000/policies.csv) | [Paired results](../runs/controlled_1000/comparisons.csv) | [Comparison notes](../runs/controlled_1000/comparison_notes.md)

The question for each comparison is how many additional answers the agent solved when I changed one setting. The first comparison uses the same 16 training answers and the same four held-out answers. Only the legal guesses expand from 20 to 8,507. The second keeps those 8,507 guesses and expands the training pool to 6,806. Both policies in that comparison play the same 1,701 held-out answers. Four puzzles allow only 25-point steps in the win rate, so read those results as counts.

## What stays fixed

- Every new run uses 1,000 iterations, 16 environments, 128 guesses per environment, four PPO epochs and minibatches of 256. That totals 2,048,000 guesses and 32,000 optimiser updates per run.
- AdamW starts at 0.0003 with linear decay over 1,000 iterations. The clip range is 0.8–1.2, the value coefficient is 0.5 and the entropy coefficient is 0.002. Gamma and lambda are both 1. Different action distributions can have different entropy scales even at the same coefficient.
- The actor seed is 42 and the critic seed is 43. Each policy uses a fresh action generator seeded with 42. Environment seeds run from 0 to 15. A separate generator for minibatch permutations uses 44 plus the zero-based iteration. All actors see the same 417 features and play up to five guesses.
- The queue records intermediate scores at 100 and 500 for diagnostics. Only matched scores at 1,000 appear in the comparisons. I compare greedy wins because the rewards differ between experiments. Scores on familiar and held-out answers stay separate.

## How to read the comparisons

The [design](design.py) checks each training pair for exactly one differing setting. The full list also includes fixed-weight changes at evaluation and reproducibility checks. Each pair has its own reference policy. Consecutive lines of the raw results file need not be comparable.

- The word-ID head grows with its vocabulary. The summed-letter head uses 130 logits. Both can rank the same legal words, which isolates the choice of scoring model.
- For free versus constrained training, both MLPs play with the same dictionary decoder at evaluation. The GRU comparison uses the same prefix mask in both evaluations. The native scores show what each agent does with its training decoder.
- The cost for absent letters, repeating a yellow in place and breaking a green enter separately. The fixed and increasing turn penalties have the same total cost. The change to per-position clipping precedes marginal credit. For dictionary actions the position ratios use conditional prefix probabilities.
- The expanded Experiment 2 and Experiment 3 settings coincide. So do 8B and 9A. Each runs independently as a reproducibility check. The small Experiment 2 has a second check where only the reference dictionary changes, which cannot restrict a free-letter action.
- This is a single-seed comparison. The earlier experiments already informed the choices here. The held-out words serve as a development set. Comparing different actors changes their number of parameters and the same number of guesses can span different numbers of games.

## Reproduction

The output folder is separate from both earlier queues. On this Mac, the low-priority local job runs while the login session is active and the computer is awake. The first pass saves one fresh update per policy. Two workers then finish runs in design order. A restart restores only this queue’s own saved states, including unfinished games, RNGs and optimizer state. Progress is saved after iteration 1 and every 25 iterations.

From the project root, run the tests with `.venv/bin/python -B -m controlled.test_design -v`. When the job is inactive, resume it with `.venv/bin/python -B -u -m controlled.run` or reload the generated launchd job. A lock prevents simultaneous writers. Keep the training files and word list unchanged while runs are in progress.
