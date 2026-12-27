import argparse
import csv
import fcntl
import json
import time
from pathlib import Path

import torch as t

from experiment10.environment_v10 import Environment
from experiment10.main_v10 import load_vocabulary
from feedback_probes.policies import checkpoint_path, load_actor
from feedback_probes.train_10k import resume, save_atomic, save_state, update
from .agent_v11 import Agent, masked_logits
from .trainer_v11 import Trainer


# ============================================================================
# EXPERIMENT 11 — Fresh 1,000-iteration run matched to Experiment 10_long.
# Only the action mask changes. Keep this run separate from older ablations.
# ============================================================================
ROOT = Path(__file__).resolve().parents[1] / "runs" / "11_no_repeat"


def build():
    t.manual_seed(42)
    vocabulary, training, held_out = load_vocabulary()
    envs = [Environment(vocabulary, seed=i, answers=training) for i in range(16)]
    agent = Agent(envs, green_bias=3.0)
    trainer = Trainer(agent, num_iterations=1000, ppo_epochs=4, timesteps=128,
                      batch_size=256, v_coeff=0.5, clip_coeff=0.2, e_coeff=0.002,
                      eval_words=held_out)
    initial = t.load(checkpoint_path("10_long", 0), weights_only=True)
    t.testing.assert_close(agent.actor.state_dict(), initial, rtol=0, atol=0)
    return trainer, {"held_out": sorted(held_out), "training": sorted(training)}


@t.no_grad()
def evaluate(actor, splits, policy):
    vocabulary, _, _ = load_vocabulary()
    env = Environment(vocabulary, auto_reset=False, seed=0)
    summaries, games = [], []
    for avoid_repeats in (False, True):
        for split, answers in splits.items():
            wins = repeats = guesses = 0
            for answer in answers:
                env.reset(answer)
                previous = t.full((4,), -1, dtype=t.long)
                seen = set()
                for turn in range(5):
                    logits = actor(env.state.as_tensor())
                    if avoid_repeats:
                        logits = masked_logits(logits, previous)
                    action = logits.argmax()
                    repeats += int(action.item() in seen)
                    seen.add(action.item())
                    guesses += 1
                    _, _, done = env.guess(action)
                    if done:
                        break
                    previous[turn] = action
                won = env.history[-1][0] == answer
                wins += int(won)
                games.append(dict(policy=policy, avoid_repeats=avoid_repeats,
                                  split=split, answer=answer, won=won,
                                  guesses=" ".join(word for word, _ in env.history)))
            row = dict(policy=policy, iteration=1000, avoid_repeats=avoid_repeats,
                       split=split, games=len(answers), wins=wins,
                       win_percent=100 * wins / len(answers),
                       guesses=guesses, repeated_guesses=repeats)
            summaries.append(row)
            print(row, flush=True)
    return summaries, games


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main(stop=1000):
    t.set_num_threads(1)
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    trainer, splits = build()
    start = resume(trainer, ROOT / "resume.pt")
    started = time.monotonic()

    def status(step, state):
        elapsed = time.monotonic() - started
        data = dict(iteration=step, target=1000, status=state,
                    seconds_this_session=round(elapsed, 1),
                    seconds_per_iteration=round(elapsed / max(1, step - start), 2))
        temporary = ROOT / "status.tmp"
        temporary.write_text(json.dumps(data) + "\n")
        temporary.replace(ROOT / "status.json")
        print(data, flush=True)

    status(start, "training")
    for step in range(start + 1, stop + 1):
        update(trainer)
        if step == 1 or step % 25 == 0 or step == stop:
            save_state(trainer, step, ROOT / "resume.pt")
            status(step, "training")
        if step in (100, 250, 500, 750, 1000):
            save_atomic(trainer.agent.actor.state_dict(), ROOT / f"actor_{step}.pt")
    if stop < 1000:
        status(stop, "paused")
        return
    status(1000, "evaluating")
    all_scores, all_games = [], []
    for policy, actor in (("10_long", load_actor("10_long", 1000)),
                          ("11_no_repeat", trainer.agent.actor)):
        scores, games = evaluate(actor, splits, policy)
        all_scores.extend(scores)
        all_games.extend(games)
        write_csv(ROOT / "scores.csv", all_scores)
        write_csv(ROOT / "games.csv", all_games)
    status(1000, "finished")
# END EXPERIMENT 11


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stop", type=int, default=1000)
    main(parser.parse_args().stop)
