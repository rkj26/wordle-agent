"""Run or resume the full-vocabulary PPO comparison with python -m feedback_probes.train_10k."""

import csv
import fcntl
import heapq
import json
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from importlib import import_module
from pathlib import Path

import torch as t

from experiment9.main_v9 import load_vocabulary


ROOT = Path(__file__).resolve().parents[1] / "runs" / "10k"
RUNS = ("1_expanded", "2_expanded", "3", "4", "5", "6", "7a", "7b",
        "8a", "8b", "9a", "9b", "10")
TARGET = 10_000
EVALUATIONS = (100, 250, 500, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, TARGET)


def build(version):
    # 1_expanded and 2_expanded reuse the original agents and rewards. All
    # experiments draw answers from exactly the same full-vocabulary split.
    number = version.split("_")[0].rstrip("ab")
    module_name = "experiment1.main" if number == "1" else f"experiment{number}.main_v{number}"
    experiment = import_module(module_name)
    t.manual_seed(42)
    vocabulary, training, held_out = load_vocabulary()
    options = {}
    if number in ("7", "8"):
        options["variant"] = version
    elif number == "9":
        options["variant"] = "8b"
    envs = []
    for seed in range(16):
        envs.append(experiment.Environment(vocabulary, seed=seed, answers=training, **options))
    if number == "9":
        agent = experiment.Agent(envs, green_bias=experiment.GREEN_BIASES[version])
    else:
        agent = experiment.Agent(envs)
    trainer = experiment.Trainer(
        agent=agent, num_iterations=TARGET, ppo_epochs=4, timesteps=128, batch_size=256,
        v_coeff=0.5, clip_coeff=0.2, e_coeff=0.01 if number == "1" else 0.002,
        eval_words=held_out,
    )
    # Both splits can be evaluated without changing any training environment.
    trainer.eval_env = experiment.Environment(vocabulary, seed=0, auto_reset=False, **options)
    return trainer, {"training": sorted(training), "held_out": held_out}


def update(trainer):
    # Same rollout, PPO and scheduler order as Trainer.train(). A checkpoint
    # is always taken after the last minibatch and the learning-rate step.
    agent = trainer.agent
    agent.record_buffer(trainer.timesteps)
    for _ in range(trainer.ppo_epochs):
        for batch in agent.get_minibatches(trainer.batch_size):
            trainer.optimiser.zero_grad()
            objective = trainer.compute_objective(batch)
            objective.backward()
            trainer.optimiser.step()
    trainer.scheduler.step()


def save_atomic(data, path):
    temporary = path.with_suffix(".tmp")
    t.save(data, temporary)
    temporary.replace(path)


def save_state(trainer, step, path):
    # A rollout can stop halfway through a game. Save every board and RNG
    # along with the optimiser so a resumed run continues the same trajectory.
    agent = trainer.agent
    env_states = []
    for env in agent.envs:
        env_states.append((env.correct_word, tuple(env.state), env.history, env.rng.get_state()))
    save_atomic({
        "iteration": step,
        "actor": agent.actor.state_dict(), "critic": agent.critic.state_dict(),
        "optimiser": trainer.optimiser.state_dict(), "scheduler": trainer.scheduler.state_dict(),
        "torch_rng": t.get_rng_state(), "agent_rng": agent.rng.get_state(),
        "env_states": env_states,
    }, path)


def resume(trainer, path):
    if not path.exists():
        return 0
    state = t.load(path, map_location="cpu", weights_only=True)
    agent = trainer.agent
    agent.actor.load_state_dict(state["actor"])
    agent.critic.load_state_dict(state["critic"])
    trainer.optimiser.load_state_dict(state["optimiser"])
    trainer.scheduler.load_state_dict(state["scheduler"])
    t.set_rng_state(state["torch_rng"])
    agent.rng.set_state(state["agent_rng"])
    for env, saved in zip(agent.envs, state["env_states"], strict=True):
        env.correct_word, fields, env.history, rng = saved
        env.state = type(env.state)(*fields)
        env.rng.set_state(rng)
    return state["iteration"]


def evaluate(trainer, splits, version, step):
    scores = []
    trained_actor = trainer.agent.actor
    modes = {version: trained_actor}
    # Reuse the original 9A/9B controls without training duplicate models.
    if version in ("9a", "9b"):
        from experiment9.agent_v9 import Actor
        from experiment10.agent_v10 import Actor as DictionaryActor
        words = trainer.eval_env.words
        modes[version + "_dict"] = DictionaryActor(words, trained_actor.green_bias)
        if version == "9b":
            modes["9b_off"] = Actor(green_bias=0.0)
            modes["9b_off_dict"] = DictionaryActor(words, green_bias=0.0)
    try:
        for mode, actor in modes.items():
            if actor is not trained_actor:
                actor.load_state_dict(trained_actor.state_dict())
            trainer.agent.actor = actor
            for split, answers in splits.items():
                trainer.eval_words = answers
                metrics = trainer.evaluate()
                wins = sum(metrics["wins_by_turn"].values())
                scores.append({
                    "policy": mode, "iteration": step, "split": split,
                    "games": len(answers), "wins": wins, "win_percent": round(100 * wins / len(answers), 4),
                    "avg_reward": metrics["avg_reward"], "repeat_rate": metrics.get("repeat_rate"),
                })
    finally:
        trainer.agent.actor = trained_actor
        trainer.eval_words = splits["held_out"]
    return scores


def write_status(folder, step, status):
    data = {"policy": folder.name, "iteration": step, "target": TARGET, "status": status,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
    temporary = folder / "status.tmp"
    temporary.write_text(json.dumps(data) + "\n")
    temporary.replace(folder / "status.json")


def run_block(version, stop):
    # Rotate between policies, keeping memory and CPU bounded on a laptop.
    t.set_num_threads(2 if version in ("1_expanded", "10") else 1)
    folder = ROOT / version
    trainer, splits = build(version)
    path = folder / "resume.pt"
    start = resume(trainer, path)
    write_status(folder, start, "training")
    for step in range(start + 1, stop + 1):
        update(trainer)
        if step in EVALUATIONS:
            write_status(folder, step, "evaluating")
            scores = evaluate(trainer, splits, version, step)
            save_atomic(trainer.agent.actor.state_dict(), folder / f"actor_{step}.pt")
            temporary = folder / "scores.tmp"
            temporary.write_text(json.dumps(scores) + "\n")
            temporary.replace(folder / f"scores_{step}.json")
        if step % 25 == 0 or step == stop:
            save_state(trainer, step, path)
            write_status(folder, step, "training")
    write_status(folder, stop, "finished" if stop == TARGET else "queued")
    return stop


def export_tables():
    progress = []
    scores = []
    for version in RUNS:
        folder = ROOT / version
        progress.append(json.loads((folder / "status.json").read_text()))
        for step in EVALUATIONS:
            path = folder / f"scores_{step}.json"
            if path.exists():
                scores.extend(json.loads(path.read_text()))
    for name, rows in [("progress", progress), ("win_rates", scores)]:
        if rows:
            temporary = ROOT / f"{name}.tmp"
            with temporary.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(ROOT / f"{name}.csv")


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    queue = []
    for index, version in enumerate(RUNS):
        folder = ROOT / version
        folder.mkdir(exist_ok=True)
        path = folder / "resume.pt"
        step = t.load(path, weights_only=True)["iteration"] if path.exists() else 0
        write_status(folder, step, "finished" if step == TARGET else "queued")
        if step < TARGET:
            heapq.heappush(queue, (step, index, version))
    print(f"Queue started, PID {os.getpid()}, {len(queue)} runs remaining", flush=True)
    export_tables()
    active = {}
    failed = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        while queue or active:
            while queue and len(active) < 4:
                step, index, version = heapq.heappop(queue)
                # Give every policy an early checkpoint before running longer blocks.
                stop = 10 if step < 10 else min((step // 100 + 1) * 100, TARGET)
                active[pool.submit(run_block, version, stop)] = (step, index, version)
            done, _ = wait(active, timeout=30, return_when=FIRST_COMPLETED)
            for future in done:
                step, index, version = active.pop(future)
                try:
                    step = future.result()
                except Exception:
                    traceback.print_exc()
                    failed.append(version)
                    folder = ROOT / version
                    state = json.loads((folder / "status.json").read_text())
                    write_status(folder, state["iteration"], "failed")
                    continue
                print(f"{version} saved iteration {step}", flush=True)
                if step < TARGET:
                    heapq.heappush(queue, (step, index, version))
            export_tables()
    if failed:
        raise RuntimeError(f"Could not complete {failed}")
    print("All 13 policies completed 10,000 iterations.", flush=True)


if __name__ == "__main__":
    main()
