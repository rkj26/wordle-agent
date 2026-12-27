"""Compare greedy dictionary decoding with and without repeated guesses."""
import csv
from pathlib import Path

import torch

from experiment10.environment_v10 import Environment
from experiment10.main_v10 import load_vocabulary
from feedback_probes.policies import load_actor


# ============================================================================
# EXPERIMENT 11 — NO-REPEAT ABLATION
# Use identical actor weights, answers, green bias and five-turn limit.
# Mask only words already played in this game. Other dictionary words remain
# available, including words that conflict with clues. This is evaluation only.
# Training with this rule would also need each stored turn's original mask
# when PPO recomputes its log probabilities and entropy.
# ============================================================================
def mask_previous_guesses(logits, previous_actions):
    masked_logits = logits.clone()
    if previous_actions:
        masked_logits[list(previous_actions)] = -torch.inf
    return masked_logits


@torch.no_grad()
def evaluate():
    torch.set_num_threads(1)
    actor = load_actor("10_long", 1000)
    vocabulary, _, held_out = load_vocabulary()
    env = Environment(vocabulary, auto_reset=False)
    rows = []
    summaries = []
    for avoid_repeats in (False, True):
        wins = repeats = guesses = 0
        for answer in sorted(held_out):
            env.reset(answer)
            previous_actions = set()
            game_repeats = 0
            for turn in range(1, 6):
                logits = actor(env.state.as_tensor())
                if avoid_repeats:
                    logits = mask_previous_guesses(logits, previous_actions)
                # Categorical would renormalise these logits for sampling.
                # Greedy evaluation needs only their argmax.
                action = logits.argmax()
                repeated = action.item() in previous_actions
                game_repeats += int(repeated)
                previous_actions.add(action.item())
                _, _, done = env.guess(action)
                if done:
                    break
            won = env.history[-1][0] == answer
            wins += int(won)
            repeats += game_repeats
            guesses += turn
            rows.append({
                "avoid_repeats": avoid_repeats, "answer": answer,
                "won": won, "turns": turn, "repeated_guesses": game_repeats,
                "guesses": " ".join(word for word, _ in env.history),
            })
        summary = {"avoid_repeats": avoid_repeats, "games": len(held_out),
                   "wins": wins, "win_rate": wins / len(held_out),
                   "guesses": guesses, "repeated_guesses": repeats}
        summaries.append(summary)
        print(summary, flush=True)
    root = Path(__file__).parent
    for name, data in (("no_repeat_games.csv", rows), ("no_repeat_summary.csv", summaries)):
        with (root / name).open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
    return summaries
# END EXPERIMENT 11 — NO-REPEAT ABLATION


if __name__ == "__main__":
    evaluate()
