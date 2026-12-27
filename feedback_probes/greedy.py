"""Run python -m feedback_probes.greedy for greedy games on a common reward scale."""

import csv
from pathlib import Path

import torch as t

from experiment6.main_v6 import Agent, Environment, Trainer, load_vocabulary
from feedback_probes.policies import DICTIONARY_MODES, MODES, load_actor


# EXPERIMENT 7 — Compare the same greedy policies using one reward scale.
# The actors have identical architectures. Use the Experiment 6 environment
# for every checkpoint so a broken green always costs 0.05 during this probe.
def compare():
    root = Path(__file__).parent
    vocabulary, training, held_out = load_vocabulary()
    agent = Agent([Environment(vocabulary, seed=0, answers=training)])
    rows = []
    # EXPERIMENT 9 — Load the actor itself so its fixed green bias is preserved.
    for version in ("6", "7a", "7b", "8a", "8b", *MODES, "10", *DICTIONARY_MODES):
        agent.actor = load_actor(version)
        for split, answers in [("held_out", held_out), ("training", sorted(training))]:
            trainer = Trainer(
                agent=agent, num_iterations=100, v_coeff=0.5, clip_coeff=0.2,
                e_coeff=0.002, timesteps=128, batch_size=256, eval_words=answers,
            )
            metrics = trainer.evaluate()
            row = {
                "experiment": version,
                "split": split,
                "games": len(answers),
                "wins": sum(metrics["wins_by_turn"].values()),
                "avg_reward_v6": metrics["avg_reward"],
                "avg_greens": metrics["avg_greens"],
                "avg_unresolved": metrics["avg_unresolved"],
                "repeat_rate": metrics["repeat_rate"],
                "vocabulary_rate": metrics["vocabulary_rate"],
            }
            print(row, flush=True)
            rows.append(row)

    with (root / "greedy.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    t.set_num_threads(1)
    compare()
