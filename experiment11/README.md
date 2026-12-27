# Experiment 11 — Is the dictionary enough?

The primary comparison is between `3_plain` and `3_dict` at iteration 1,000. Both use the Experiment 3 environment, the original discovery reward, the same MLP, one GAE estimate per turn and one clipped joint ratio. Neither uses a green bias. The only intervention is conditioning the action distribution on the dictionary during training. Both actors also play the evaluation games with the same dictionary decoder.

Read [progress](../runs/11/progress.csv), [win rates](../runs/11/win_rates.csv) and [paired changes in percentage points](../runs/11/comparisons.csv). A blank is a pending evaluation. A positive difference means the second policy won more games. Compare the same iteration and split. The live tables include existing 9B and 10_long control rows from [the original runs](../feedback_probes/dictionary.csv).

## Three questions

1. **Does the dictionary help during training?** Compare the dictionary rows for `3_plain` and `3_dict`. The free and dictionary rows of `3_plain` separately measure the gain from changing only the decoder at play time.
2. **How much do the later changes add?** Compare `3_dict` with `10_long`. Cross the two rewards with the two green biases using `3_dict_bias` and `10_no_bias`. A bias could help under one reward and hurt under another.
3. **Can we remove all intermediate rewards?** Compare `terminal` and `terminal_bias` with the corresponding discovery and 8B policies. These two agents receive +1 for solving, −1 for exhausting the five guesses, and zero otherwise. The board still reports feedback every turn.

All new runs use seed 42, 16 environments, 128 steps, four PPO epochs, minibatches of 256 and linear learning-rate decay from 0.0003 over 1,000 iterations. Scores are greedy wins on all 6,806 training answers and all 1,701 held-out answers. Held-out answers are legal guesses throughout. One seed measures what happened in this run. A small gap by itself cannot establish equivalence.

## Credit assignment controls

All six policies below use the 8B reward and a +3 green bias. To compare training, use dictionary decoding for every row.

| PPO update | Free letters during training | Dictionary during training |
|---|---|---|
| Five ratios, leave-one-out credit | 9b | 10_credit |
| Five ratios, shared advantage | 9b_shared | 10_prefix |
| One joint ratio, shared advantage | 9b_joint | 10_long |

All six compute the same GAE recursion. Leave-one-out credit subtracts the immediate reward of the remaining four letters, excluding terminal rewards. Comparing the first two rows within a column isolates that subtraction. The next comparison isolates the clipping rule. The bottom row gives the closest test of dictionary training with the later reward and bias.

For dictionary actions, the five factors are conditional probabilities. For example, the probability of P after A equals the total probability of all AP words divided by that of all A words. The product of the five factors recovers the sampled word probability. Entropy stays over whole words. Because the suffix depends on earlier letters, leave-one-out credit is a heuristic here and can bias the gradient. See [credit.py](credit.py).

## Earlier versions

| Runs | Change tested |
|---|---|
| 4_plain, 4_dict | GRU with and without a valid-next-letter mask during sampling and teacher forcing. This is a separate comparison because greedy prefix decoding differs from the MLP's global word ranking. |
| 5_dict | Fixed clue penalties and a joint ratio |
| 6_dict | Same reward with five conditional ratios and leave-one-out credit |
| 7a_dict, 7b_dict | Increasing and constant green penalties |
| 8a_dict, 8b_dict | Removal of green penalties, then addition of the retention bonus |
| 10_credit | Adds the 9B green bias to 8b_dict. 9A and 8B have the same settings. |

[Playback](playback.csv) measures how the finished 9B and 10 policies respond when each aid is removed at evaluation. It cannot tell us what a policy trained without that aid would learn.

## Reproduction

Run from the project root. The ablation queue uses two low-priority workers when started by the local macOS job. The separate 10k queue can continue. Leave the code and vocabulary unchanged while jobs are running.

```sh
.venv/bin/python -B -m unittest experiment11.test_ablations
.venv/bin/python -B -m experiment11.playback
.venv/bin/python -B -u -m experiment11.run
```

The runner checks a lock and resumes each policy from its saved state. It requires the original initialization checkpoints for 4 and 10_long and the previous dictionary CSV. Every policy gets an evaluation at 100 before the queue moves on to the longer blocks. Additional evaluations occur at 250, 500, 750 and 1,000. The full state is saved after the first update and every 25 iterations.

On this Mac the job runs during the active login session and pauses during sleep. Inspect [the log](../runs/11/queue.log) and [errors](../runs/11/errors.log). To stop just this job, run

```sh
launchctl bootout "gui/$(id -u)/local.wordleagent.ppo11"
```

To resume it after a logout or stop, run

```sh
launchctl bootstrap "gui/$(id -u)" "$PWD/runs/11/queue.plist"
```

## No-repeat evaluation ablation

Run `python -m experiment11.no_repeat` to evaluate the saved Experiment 10 actor on all 1,701 held-out answers. The mask only removes previously guessed words. It keeps the original weights, green bias and five-turn limit. All new code is marked with EXPERIMENT 11 comments.

| Rule | Wins | Win rate | Repeated guesses |
| --- | --- | --- | --- |
| Original | 1,196 | 70.31% | 90 |
| No-repeat mask | 1,250 | 73.49% | 0 |

The increase is 54 wins, or 3.17 percentage points. This test changes evaluation only. Training with the rule would need the recorded mask at each PPO update. Per-game results are in `no_repeat_games.csv`, with totals in `no_repeat_summary.csv`.

## No-repeat training

`agent_v11.py` and `trainer_v11.py` apply the same mask during sampling and PPO updates. Each stored turn includes up to four earlier word indices, padded with -1. The buffer shuffles this history with the observation and action. The environment clears history after a win or fifth-turn loss. A rollout boundary does not clear it. Changes are marked with EXPERIMENT 11 comments.

Run `.venv/bin/python -u -m experiment11.train_no_repeat` from the project root. This trains a fresh policy for 1,000 iterations, using the original Experiment 10 initialization, seed, answer split, networks, reward and hyperparameters. It does not fine-tune the finished Experiment 10 policy. The only policy change is the history mask. GAE and returns stay the same.

Check `runs/11_no_repeat/status.json` for progress. Checkpoints and full resume state stay in that directory. The script resumes automatically and uses a lock to prevent duplicate runs. At completion, `scores.csv` compares the original and retrained actors, each with the mask on and off, on all 6,806 training answers and 1,701 held-out answers. `games.csv` contains every guess sequence. Mask-off evaluation tests dependence on the constraint. It does not represent how the new policy trained.

The actor's probability now depends on the board and its guess history through the mask. The critic still sees only the 417 board features, so it approximates the value without the complete action history.

Run `.venv/bin/python -m unittest experiment11.test_training_no_repeat experiment11.test_no_repeat experiment10.test_dictionary_v10 -v` to check PPO probabilities, finite gradients, reset behaviour and exact checkpoint resume.

The 1,000-iteration run completed. With no-repeat decoding on for both policies, Experiment 10 solved 5,960/6,806 training answers (87.57%) and 1,250/1,701 held-out answers (73.49%). Experiment 11 solved 5,900 training answers (86.69%) and 1,217 held-out answers (71.55%). Both made zero repeats. The retrained policy gained 218 held-out wins but lost 251, a net decrease of 33 wins or 1.94 percentage points. This single-seed run did not improve on applying the rule only at evaluation.
