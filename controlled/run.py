"""Run from the project root with .venv/bin/python -B -u -m controlled.run."""
import fcntl
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import torch

from feedback_probes.train_10k import resume, save_state, save_atomic
from .design import POLICIES, STEPS, build, update
from .evaluate import evaluate
from .report import ROOT, export, CHECKS, manifest


def status(folder, step, state):
    write_json(folder / "status.json", dict(policy=folder.name, iteration=step,
               status=state, updated=time.strftime("%Y-%m-%d %H:%M:%S")))


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def train(name, stop):
    torch.set_num_threads(1)
    folder = ROOT / name
    path = folder / "resume.pt"
    trainer, splits = build(name)
    start = resume(trainer, path)
    if start == 0:
        initial = dict(actor=trainer.agent.actor.state_dict(), critic=trainer.agent.critic.state_dict())
        save_atomic(initial, folder / "initial.pt")
    status(folder, start, "training")
    for step in range(start + 1, stop + 1):
        update(trainer, step)
        if step in CHECKS:
            status(folder, step, "evaluating")
            scores = evaluate(trainer, splits, name, step)
            save_atomic(trainer.agent.actor.state_dict(), folder / f"actor_{step}.pt")
            write_json(folder / f"scores_{step}.json", scores)
        if step in (1, stop) or step % 25 == 0:
            save_state(trainer, step, path)
            status(folder, step, "training")
    status(folder, stop, "finished" if stop == STEPS else "queued")
    return name, stop


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    spec = ROOT / "manifest.json"
    if spec.exists() and json.loads(spec.read_text()) != manifest():
        raise RuntimeError("The comparison design changed. Use a new results folder.")
    write_json(spec, manifest())
    saved = {}
    for name in POLICIES:
        folder = ROOT / name
        folder.mkdir(exist_ok=True)
        path = folder / "resume.pt"
        step = torch.load(path, weights_only=True)["iteration"] if path.exists() else 0
        saved[name] = step
        status(folder, step, "finished" if step == STEPS else "queued")
    export()
    print(f"Started {len(saved)} policies, PID {os.getpid()}", flush=True)
    failed = set()
    # Start all configurations from scratch, then finish paired comparisons in design order.
    with ProcessPoolExecutor(max_workers=2) as pool:
        for stop in (1, STEPS):
            jobs = {pool.submit(train, n, stop): n for n, step in saved.items()
                    if step < stop and n not in failed}
            while jobs:
                done, _ = wait(jobs, timeout=15, return_when=FIRST_COMPLETED)
                for job in done:
                    name = jobs.pop(job)
                    try:
                        _, saved[name] = job.result()
                        print(name, "saved", saved[name], flush=True)
                    except Exception:
                        traceback.print_exc()
                        failed.add(name)
                        folder = ROOT / name
                        state = json.loads((folder / "status.json").read_text())
                        status(folder, state["iteration"], "failed")
                export()
    if failed:
        raise RuntimeError(f"Failed policies: {sorted(failed)}")
    export()
    print("Completed all comparisons", flush=True)


if __name__ == "__main__":
    main()
