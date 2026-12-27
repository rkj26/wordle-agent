"""Run python -m feedback_probes.violations to compare the MLPs on identical boards."""

import csv
from pathlib import Path
from random import Random

import torch as t

from experiment5.main_v5 import Environment, load_vocabulary
from feedback_probes.policies import DICTIONARY_MODES, MODES, checkpoint_path, load_actor
from feedback_probes.dictionary import word_marginals
from experiment10.agent_v10 import Actor as DictionaryActor


# EXPERIMENT 5 — Use the same first guesses to test the penalties across the alphabet.
def probe_boards():
    vocabulary, training, evaluation = load_vocabulary()
    env = Environment(vocabulary, seed=42, auto_reset=False)
    rng = Random(42)
    guesses = sorted(training)
    boards = []
    last_boards = []
    for answer in evaluation:
        opening_guesses = rng.sample(guesses, 4)
        for guess in opening_guesses:
            env.reset(answer)
            obs, _, done = env.guess(guess)
            assert not done
            boards.append(obs.as_tensor())

        # EXPERIMENT 6 — Play the same four guesses in sequence. On the last
        # turn, breaking a green can no longer help a future guess.
        env.reset(answer)
        for guess in opening_guesses:
            obs, _, done = env.guess(guess)
            assert not done
        last_boards.append(obs.as_tensor())
    return t.stack(boards), t.stack(last_boards)


# EXPERIMENT 10 — Return the same letter statistics under either action space.
def letter_probabilities(actor, boards):
    if isinstance(actor, DictionaryActor):
        probs, anywhere, _, _ = word_marginals(actor, boards)
        return probs, anywhere
    probs = actor(boards).softmax(-1)
    return probs, 1 - (1 - probs).prod(dim=1)


# EXPERIMENT 7 — Hold C, M, I and F fixed. Only the normalized number of
# completed guesses changes. Repeating the same opener would yield these boards.
def same_board_retention(actor, boards, green):
    fixed = boards.clone()
    retention = {}
    for turn in range(2, Environment.MAX_TURNS + 1):
        fixed[:, 0] = (turn - 1) / Environment.MAX_TURNS
        probabilities, _ = letter_probabilities(actor, fixed)
        retention[f"fixed_turn_{turn}"] = probabilities[green].mean().item()
    return retention


@t.inference_mode()
def compare():
    directory = Path(__file__).with_name("checkpoints")
    original = t.load(directory / "actor_v3_0.pt", weights_only=True)

    boards, last_boards = probe_boards()
    last_green = last_boards[:, 1:131].reshape(-1, 5, 26).bool()
    print(f"{len(last_boards)} last-turn boards, {last_green.sum()} greens")
    _, green, yellow, grey, frequency = boards.split([1, 130, 130, 130, 26], dim=1)
    green = green.reshape(-1, 5, 26).bool()
    yellow = yellow.reshape(-1, 5, 26).bool()
    absent = grey.reshape(-1, 5, 26).bool().any(dim=1) & (frequency == 0)
    print(f"{len(boards)} boards, {green.sum()} greens, {yellow.sum()} yellows, {absent.sum()} absent letters")

    # EXPERIMENT 9 — 9B uses the same weights twice, toggling the fixed offset.
    rows = []
    for version in (3, 5, 6, "7a", "7b", "8a", "8b", *MODES, "10", *DICTIONARY_MODES):
        initial = t.load(checkpoint_path(version, 0), weights_only=True)
        t.testing.assert_close(original, initial, atol=0, rtol=0)
        actor = load_actor(version)
        probs, used_anywhere = letter_probabilities(actor, boards)
        last_probs, _ = letter_probabilities(actor, last_boards)
        row = {
            "experiment": version,
            "keep_green": probs[green].mean().item(),
            "repeat_yellow": probs[yellow].mean().item(),
            "reuse_absent": used_anywhere[absent].mean().item(),
            "last_board_green": last_probs[last_green].mean().item(),
        }
        row.update(same_board_retention(actor, boards, green))
        rows.append(row)
        print(f"Experiment {version}")
        for metric, value in row.items():
            if metric != "experiment":
                print(f"{metric:20} {value:.3%}")

    with Path(__file__).with_name("violations.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    t.set_num_threads(1)
    compare()
