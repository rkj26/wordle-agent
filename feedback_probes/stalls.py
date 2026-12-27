"""Check what happens after the board reveals four greens with time to spare."""

import csv
from pathlib import Path

import torch as t

from experiment10.main_v10 import Environment, load_vocabulary
from feedback_probes.policies import LONG_RUN, load_actor


@t.inference_mode()
def measure(actor, env, answers):
    # EXPERIMENT 10 — Count games, so repeating a word three times still
    # counts as just one game with a repeat. Only earlier guesses are visible.
    wins = 0
    games_with_repeat = 0
    wins_with_repeat = 0
    reached_four = 0
    won_after_four = 0
    repeated_after_four = 0
    for answer in answers:
        obs = env.reset(answer)
        seen = set()
        repeated = False
        had_four = False
        repeated_with_four = False
        for _ in range(env.MAX_TURNS):
            # Check before the action. A fourth green found on the last guess
            # leaves no opportunity to act on that clue.
            if obs.C.sum().item() == 4:
                had_four = True
            action = actor(obs.as_tensor()).argmax(dim=-1)
            word = env.decode_action(action)
            if word in seen:
                repeated = True
                if had_four:
                    repeated_with_four = True
            seen.add(word)
            obs, _, done = env.guess(word)
            if done:
                break
        won = word == answer
        wins += won
        games_with_repeat += repeated
        wins_with_repeat += won and repeated
        reached_four += had_four
        won_after_four += had_four and won
        repeated_after_four += repeated_with_four
    return {
        "games": len(answers),
        "wins": wins,
        "games_with_repeat": games_with_repeat,
        "wins_with_repeat": wins_with_repeat,
        "games_with_four_before_guess": reached_four,
        "wins_after_four": won_after_four,
        "games_repeating_after_four": repeated_after_four,
    }


def compare():
    vocabulary, training, held_out = load_vocabulary()
    env = Environment(vocabulary, seed=0, auto_reset=False)
    rows = []
    for mode in ("10", "9b_dict", LONG_RUN):
        actor = load_actor(mode)
        for split, answers in [("held_out", held_out), ("training", sorted(training))]:
            row = {"experiment": mode, "split": split, **measure(actor, env, answers)}
            print(row, flush=True)
            rows.append(row)
    with Path(__file__).with_name("stalls.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    t.set_num_threads(1)
    compare()
