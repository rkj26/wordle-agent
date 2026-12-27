"""Evaluate existing letter policies with dictionary-only guesses, without training."""

import csv
from pathlib import Path

import torch as t

from experiment10.main_v10 import Agent, Environment, Trainer, load_vocabulary
from feedback_probes.policies import ITERATIONS, LONG_RUN, MODES, load_actor


@t.inference_mode()
def word_marginals(actor, obs):
    # EXPERIMENT 10 — Sum probability over words containing a letter. The
    # independent-slot shortcut would count repeated letters incorrectly.
    letters = actor.word_letters
    one_hot = t.nn.functional.one_hot(letters, num_classes=26).float()
    contains = one_hot.amax(dim=1)
    starts_q = letters[:, 0] == 16
    second_u = letters[starts_q, 1] == 20
    positions, anywhere, greedy, u_after_q = [], [], [], []
    for batch in obs.split(256):
        logits = actor(batch)
        probs = logits.softmax(-1)
        slot_probs = probs @ one_hot.flatten(start_dim=1)
        positions.append(slot_probs.view(-1, 5, 26))
        anywhere.append(probs @ contains)
        greedy.append(letters[logits.argmax(dim=-1)])
        # Renormalize within Q-initial words to measure P(U in slot 2 | Q in slot 1).
        conditional = logits[:, starts_q].softmax(-1)
        u_after_q.append(conditional[:, second_u].sum(-1))
    return t.cat(positions), t.cat(anywhere), t.cat(greedy), t.cat(u_after_q)


def compare(sources=None):
    vocabulary, training, held_out = load_vocabulary()
    env = Environment(vocabulary, seed=0, answers=training)
    rows = []
    full_run = sources is None
    if full_run:
        sources = [(mode, ITERATIONS[-1]) for mode in MODES]
        sources.extend([("9b", 100), ("10", 100)])
        # EXPERIMENT 10 — Compare training and held-out answers at matched
        # checkpoints. 9B uses the dictionary only when playing these games.
        for step in ITERATIONS:
            if step not in (100, ITERATIONS[-1]):
                sources.append(("9b", step))
            sources.append((LONG_RUN, step))
    for mode, iteration in sources:
        # EXPERIMENT 10 — Load the exact Experiment 9 weights. Only decoding
        # changes. The allowed guesses include all 8,507 words in both splits.
        letters = load_actor(mode, iteration)
        agent = Agent([env], green_bias=letters.green_bias)
        agent.actor.load_state_dict(letters.state_dict())
        for split, answers in [("held_out", held_out), ("training", sorted(training))]:
            schedule = 100 if mode == "10" else ITERATIONS[-1]
            trainer = Trainer(agent, schedule, 0.5, 0.2, 0.002, 128, 256, eval_words=answers)
            metrics = trainer.evaluate()
            assert metrics["vocabulary_rate"] == 1.0
            row = {
                "source": mode,
                "iteration": iteration,
                "split": split,
                "games": len(answers),
                "wins": sum(metrics["wins_by_turn"].values()),
                "avg_reward_v8b": metrics["avg_reward"],
                "avg_greens": metrics["avg_greens"],
                "repeat_rate": metrics["repeat_rate"],
                "vocabulary_rate": metrics["vocabulary_rate"],
            }
            rows.append(row)
            print(row, flush=True)

    if full_run:
        with Path(__file__).with_name("dictionary.csv").open("w", newline="") as dest:
            writer = csv.DictWriter(dest, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__ == "__main__":
    t.set_num_threads(1)
    compare()
