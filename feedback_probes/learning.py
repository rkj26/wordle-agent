"""Evaluate the saved Experiment 9 and 10 actors on the same held-out games and clues."""

import argparse
import csv
from pathlib import Path

import torch as t

from experiment9.main_v9 import Agent, Environment, Trainer, load_vocabulary
from feedback_probes.policies import ITERATIONS, LONG_MODES, load_actor
from feedback_probes.violations import letter_probabilities, probe_boards


# EXPERIMENT 9 — Every point uses the same answers and 8B reward. The fixed
# boards isolate the policy's response to a clue from the guesses it generates.
def compare(iterations=ITERATIONS, modes=LONG_MODES):
    vocabulary, training, held_out = load_vocabulary()
    agent = Agent([Environment(vocabulary, seed=0, answers=training)])
    opening, last = probe_boards()
    opening_green = opening[:, 1:131].reshape(-1, 5, 26).bool()
    last_green = last[:, 1:131].reshape(-1, 5, 26).bool()
    rows = []
    for step in iterations:
        for mode in modes:
            actor = load_actor(mode, step)
            agent.actor = actor
            trainer = Trainer(agent, 1000, 0.5, 0.2, 0.002, 128, 256, eval_words=held_out)
            metrics = trainer.evaluate()
            with t.no_grad():
                # EXPERIMENT 10 — Convert word probabilities to letter marginals.
                opening_probs, _ = letter_probabilities(actor, opening)
                last_probs, _ = letter_probabilities(actor, last)
            row = {
                "iteration": step,
                "experiment": mode,
                "green_bias": actor.green_bias,
                "games": len(held_out),
                "wins": sum(metrics["wins_by_turn"].values()),
                "avg_reward_v8b": metrics["avg_reward"],
                "avg_greens": metrics["avg_greens"],
                "repeat_rate": metrics["repeat_rate"],
                "vocabulary_rate": metrics["vocabulary_rate"],
                "keep_green": opening_probs[opening_green].mean().item(),
                "last_board_green": last_probs[last_green].mean().item(),
            }
            print(row, flush=True)
            rows.append(row)

    # Partial runs are for inspecting training progress. Leave the full CSV intact.
    if tuple(iterations) == ITERATIONS and tuple(modes) == LONG_MODES:
        with Path(__file__).with_name("learning.csv").open("w", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", nargs="+", type=int, choices=ITERATIONS, default=ITERATIONS)
    parser.add_argument("--modes", nargs="+", choices=LONG_MODES, default=LONG_MODES)
    t.set_num_threads(1)
    args = parser.parse_args()
    compare(args.iterations, args.modes)
