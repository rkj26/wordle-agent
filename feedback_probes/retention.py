"""Run python -m feedback_probes.retention for retention with new discoveries."""

import csv
from pathlib import Path

import torch as t

from experiment8.main_v8 import Environment, load_vocabulary
from feedback_probes.policies import DICTIONARY_MODES, MODES, load_actor


# EXPERIMENT 8 — Follow each actor's own greedy games and count the turns
# when keeping a known green coincides with making a new discovery.
@t.inference_mode()
def measure(actor, env, answers):
    opportunities = 0
    retained = 0
    retained_with_progress = 0
    for answer in answers:
        obs = env.reset(answer)
        seen = set()
        for _ in range(env.MAX_TURNS):
            action = actor(obs.as_tensor()).argmax(dim=-1)
            word = env.decode_action(action)
            # Read the clues before guess() mutates them. This check uses the
            # chosen letters directly, independently of the bonus calculation.
            had_green = obs.C.any().item()
            # EXPERIMENT 10 — Compare the decoded letters for both word IDs and vectors.
            letters = [ord(c) - ord("a") for c in word]
            kept_green = obs.C[t.arange(env.WORD_LENGTH), letters].any().item()
            previous = env.discovery_score()
            obs, _, done = env.guess(word)
            progressed = (env.discovery_score() > previous).item()
            if word in seen:
                assert not progressed
            seen.add(word)
            opportunities += had_green
            retained += kept_green
            retained_with_progress += kept_green and progressed
            if done:
                break

    return {
        "turns_with_known_green": opportunities,
        "kept_at_least_one": retained,
        "kept_and_discovered": retained_with_progress,
    }


def compare():
    root = Path(__file__).parent
    vocabulary, _, held_out = load_vocabulary()
    env = Environment(vocabulary, seed=0, auto_reset=False, variant="8b")
    rows = []
    # EXPERIMENT 9 — Include both inference settings for 9B.
    for version in ("6", "8a", "8b", *MODES, "10", *DICTIONARY_MODES):
        actor = load_actor(version)
        row = {"experiment": version, **measure(actor, env, held_out)}
        rows.append(row)
        print(row, flush=True)

    with (root / "retention.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    t.set_num_threads(1)
    compare()
