"""Run or resume the 1,000 iteration ablations with python -m experiment11.run."""

import csv
import fcntl
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch as t

from experiment10.agent_v10 import Actor
from experiment10.environment_v10 import Environment
from feedback_probes.policies import ITERATIONS, checkpoint_path
from feedback_probes.train_10k import resume, save_atomic, save_state, update
from .variants import RUNS, build


ROOT = Path(__file__).resolve().parents[1] / "runs" / "11"


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data) + "\n")
    temporary.replace(path)


@t.inference_mode()
def score(trainer, splits, name, step):
    # All MLPs play the same greedy dictionary game. Also measure free
    # decoding for policies trained on independent letters.
    trained = trainer.agent.actor
    modes = {"dictionary": trained}
    if RUNS[name].update in ("gru", "masked_gru"):
        modes = {"prefix_mask" if name == "4_dict" else "free": trained}
    elif RUNS[name].update in ("joint_letters", "shared_letters"):
        dictionary = Actor(trainer.agent.envs[0].words, green_bias=trained.green_bias)
        dictionary.load_state_dict(trained.state_dict())
        modes = {"dictionary": dictionary, "free": trained}
    old_env, old_words = trainer.eval_env, trainer.eval_words
    rows = []
    try:
        for mode, actor in modes.items():
            trainer.agent.actor = actor
            env_type = Environment if mode == "dictionary" else type(old_env)
            trainer.eval_env = env_type(old_env.vocabulary, auto_reset=False, seed=0)
            for split, answers in splits.items():
                trainer.eval_words = answers
                metrics = trainer.evaluate()
                if mode != "free" and metrics["vocabulary_rate"] != 1:
                    raise ValueError("Invalid dictionary guess")
                wins = sum(metrics["wins_by_turn"].values())
                rows.append(result(name, mode, step, split, len(answers), wins,
                                   metrics["repeat_rate"], metrics["vocabulary_rate"]))
    finally:
        trainer.agent.actor = trained
        trainer.eval_env, trainer.eval_words = old_env, old_words
    return rows


def result(name, mode, step, split, games, wins, repeat_rate, valid_rate):
    return dict(policy=name, decoding=mode, iteration=step, split=split, games=games,
                wins=wins, win_percent=round(100 * wins / games, 4),
                repeat_rate=repeat_rate, vocabulary_rate=valid_rate)


def controls():
    with (ROOT.parents[1] / "feedback_probes/dictionary.csv").open() as file:
        for row in csv.DictReader(file):
            if row["source"] in ("9b", "10_long"):
                yield result(row["source"], "dictionary", int(row["iteration"]), row["split"],
                             int(row["games"]), int(row["wins"]), float(row["repeat_rate"]),
                             float(row["vocabulary_rate"]))


def comparisons(rows):
    # Only compare equal budgets, answer splits and greedy dictionary decoding.
    pairs = [
        ("Dictionary training on 3", "3_plain", "3_dict"),
        ("All later changes together", "3_dict", "10_long"),
        ("Dictionary training with 8B reward and bias", "9b_joint", "10_long"),
        ("Shared credit on free letters", "9b", "9b_shared"),
        ("Joint clipping on free letters", "9b_shared", "9b_joint"),
        ("Per-letter credit on dictionary", "10_prefix", "10_credit"),
        ("Joint clipping on dictionary", "10_prefix", "10_long"),
        ("Green bias with 3 reward", "3_dict", "3_dict_bias"),
        ("Green bias with 8B reward", "10_no_bias", "10_long"),
        ("8B reward without bias", "3_dict", "10_no_bias"),
        ("8B reward with bias", "3_dict_bias", "10_long"),
        ("Terminal only without bias", "3_dict", "terminal"),
        ("Terminal only with bias", "10_long", "terminal_bias"),
        ("Green bias with terminal reward", "terminal", "terminal_bias"),
        ("Fixed penalties", "3_dict", "5_dict"),
        ("Increasing vs constant green cost", "7b_dict", "7a_dict"),
        ("Retention bonus", "8a_dict", "8b_dict"),
        ("Green bias with per-letter credit", "8b_dict", "10_credit"),
    ]
    scores = {(r["policy"], r["iteration"], r["split"]): r for r in rows
              if r["decoding"] == "dictionary"}
    for step in ITERATIONS[1:]:
        for label, before, after in pairs:
            for split in ("held_out", "training"):
                a = scores.get((before, step, split))
                b = scores.get((after, step, split))
                difference = ""
                if a and b:
                    difference = round(100 * (b["wins"] - a["wins"]) / a["games"], 4)
                yield dict(iteration=step, split=split, comparison=label, before=before,
                           after=after, before_pct=a["win_percent"] if a else "",
                           after_pct=b["win_percent"] if b else "", change_points=difference)


def export():
    rows = list(controls())
    progress = []
    for name in RUNS:
        folder = ROOT / name
        status = folder / "status.json"
        progress.append(json.loads(status.read_text()) if status.exists() else
                        dict(policy=name, iteration=0, status="queued"))
        for step in ITERATIONS[1:]:
            path = folder / f"scores_{step}.json"
            if path.exists():
                rows.extend(json.loads(path.read_text()))
    for filename, data in (("progress", progress), ("win_rates", rows),
                           ("comparisons", list(comparisons(rows)))):
        temporary = ROOT / f"{filename}.tmp"
        with temporary.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
        temporary.replace(ROOT / f"{filename}.csv")


def train(name, stop):
    t.set_num_threads(1)
    folder = ROOT / name
    folder.mkdir(exist_ok=True)
    path = folder / "resume.pt"
    trainer, splits = build(name)
    reference = "4" if name in ("4_dict", "4_plain") else "10_long"
    initial = t.load(checkpoint_path(reference, 0), weights_only=True)
    t.testing.assert_close(trainer.agent.actor.state_dict(), initial, rtol=0, atol=0)
    start = resume(trainer, path)
    if start >= stop:
        return

    def status(step, state):
        write_json(folder / "status.json", dict(policy=name, iteration=step, status=state))

    status(start, "training")
    print(name, "starting", start, "to", stop, flush=True)
    for step in range(start + 1, stop + 1):
        update(trainer)
        if step in ITERATIONS:
            status(step, "evaluating")
            save_atomic(trainer.agent.actor.state_dict(), folder / f"actor_{step}.pt")
            rows = score(trainer, splits, name, step)
            write_json(folder / f"scores_{step}.json", rows)
            print(name, step, "held-out win %", rows[0]["win_percent"], flush=True)
        if step == 1 or step % 25 == 0:
            save_state(trainer, step, path)
            status(step, "training")
    status(stop, "finished" if stop == trainer.num_iterations else "queued")


def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    lock = (ROOT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    export()
    with ProcessPoolExecutor(max_workers=2) as pool:
        # Prioritise the plain 3 versus 3 + dictionary test, then the
        # terminal and credit comparisons. Keep the 10k queue independent.
        for stop in (100, 1000):
            pending = [pool.submit(train, name, stop) for name in RUNS]
            while pending:
                for future in pending.copy():
                    if future.done():
                        future.result()
                        pending.remove(future)
                export()
                if pending:
                    time.sleep(10)
    print("Finished all Experiment 11 comparisons", flush=True)


if __name__ == "__main__":
    main()
