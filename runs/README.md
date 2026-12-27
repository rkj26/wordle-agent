# Full-vocabulary PPO runs

The [10,000-iteration runner](../feedback_probes/train_10k.py) uses the same 8,507 words for every policy. The answer split is 6,806 training words and 1,701 held-out words. Each run starts at seed 42, with 16 environment seeds from 0 to 15 and a learning rate that decays to zero over 10,000 iterations.

- [Progress](10k/progress.csv) shows the last saved iteration for each policy. Four workers rotate through all 13 policies. A queued policy can already have a saved checkpoint.
- [Win rates](10k/win_rates.csv) contains greedy results from iteration 100 onwards, by policy, iteration and answer split. The win percentage is comparable across rows. Rewards are specific to each experiment.
- [Queue log](10k/queue.log) records completed blocks. [Errors](10k/errors.log) contains any worker failures.

`1_expanded` and `2_expanded` use the original Experiment 1 and 2 agents, rewards and entropy coefficients with the larger vocabulary. Under that change, `2_expanded` and `3` are equivalent. The other runs are `4`, `5`, `6`, `7a`, `7b`, `8a`, `8b`, `9a`, `9b` and `10`. The `_dict` and `_off` rows in the win-rate table are additional evaluations of the same trained weights.

Each policy writes a full `resume.pt` at iteration 10 and every 25 iterations thereafter. The saved state includes the actor, critic, optimiser, scheduler, random generators and unfinished games. Actor-only checkpoints and scores are saved at 100, 250, 500 and every 1,000 iterations through 10,000. An interruption can lose updates since the last full save.

## Managing this local run

The one-time macOS job runs while this Mac is awake and the user session is active. It has no automatic login startup. Use the project root as the working directory.

To inspect the queue, open the CSV files or run

```sh
cat runs/10k/progress.csv
tail runs/10k/queue.log
```

To stop the current background job without deleting any checkpoints, run

```sh
launchctl bootout "gui/$(id -u)/local.wordleagent.ppo10k"
```

To resume after stopping or logging back in, use the job file created on this Mac

```sh
launchctl bootstrap "gui/$(id -u)" "$PWD/runs/10k/queue.plist"
```

Alternatively, run `.venv/bin/python -B -u -m feedback_probes.train_10k` in the foreground. The runner checks a lock before starting workers, skips completed policies and resumes the others. Keep the experiment code and vocabulary unchanged during the comparison.
