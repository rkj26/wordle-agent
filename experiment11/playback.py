"""Disable the fixed green bias and dictionary independently at evaluation."""

import csv
from pathlib import Path

import torch as t

from feedback_probes.policies import checkpoint_path
from .run import score
from .variants import build


def compare():
    t.set_num_threads(1)
    trainer, splits = build("9b_joint")
    rows = []
    for source in ("10_long", "9b"):
        weights = t.load(checkpoint_path(source, 1000), weights_only=True)
        trainer.agent.actor.load_state_dict(weights)
        for bias in (0.0, 3.0):
            trainer.agent.actor.green_bias = bias
            # The joint_letters evaluator can read either checkpoint. Both
            # actors learn the same 130 scores before dictionary decoding.
            for row in score(trainer, splits, "9b_joint", 1000):
                row["policy"] = source
                row["green_bias"] = bias
                rows.append(row)
                print(row, flush=True)
    with Path(__file__).with_name("playback.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    compare()
