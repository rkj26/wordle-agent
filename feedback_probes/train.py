"""Run python -m feedback_probes.train with an experiment number, e.g. 9b."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch

from experiment3 import main_v3
from experiment4 import main_v4
from experiment5 import main_v5
from experiment6 import main_v6
from experiment7 import main_v7
from experiment8 import main_v8
from experiment9 import main_v9
from experiment10 import main_v10
from feedback_probes.policies import ITERATIONS, LONG_RUN


def train(version):
    # EXPERIMENT 8 — Each reward variant gets its own checkpoint.
    version = str(version).lower()
    experiment = {"3": main_v3, "4": main_v4, "5": main_v5, "6": main_v6,
                  "7a": main_v7, "7b": main_v7, "8a": main_v8, "8b": main_v8,
                  "9a": main_v9, "9b": main_v9, "10": main_v10, LONG_RUN: main_v10}[version]
    # EXPERIMENT 10 — Save the same six checkpoints as 9A and 9B.
    checkpoints = ITERATIONS if experiment is main_v9 or version == LONG_RUN else (0, 100)
    if version == "4":
        torch.set_num_threads(1)
    directory = Path(__file__).with_name("checkpoints")
    directory.mkdir(exist_ok=True)

    class ProbeTrainer(experiment.Trainer):
        def report_evaluation(self, iteration):
            print(f"Experiment {version}, iteration {iteration}", flush=True)
            if iteration in checkpoints or iteration == self.num_iterations:
                path = directory / f"actor_v{version}_{iteration}.pt"
                torch.save(self.agent.actor.state_dict(), path)
            if iteration == self.num_iterations:
                print(self.evaluate(), flush=True)

    # Skip intermediate greedy reports. They consume neither training data nor policy RNG.
    with patch.object(experiment, "Trainer", ProbeTrainer):
        if experiment is main_v10:
            experiment.main(num_iterations=1000 if version == LONG_RUN else 100)
        elif experiment in (main_v7, main_v8, main_v9):
            experiment.main(variant=version)
        else:
            experiment.main()


if __name__ == "__main__":
    train(sys.argv[1])
