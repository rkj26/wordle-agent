from pathlib import Path

import torch as t

from experiment3.agent_v3 import Actor as OriginalActor
from experiment4.agent_v4 import Actor as GRUActor
from experiment5.agent_v5 import Actor as PenalisedActor
from experiment6.agent_v6 import Actor as LetterActor
from experiment7.agent_v7 import Actor as ScheduleActor
from experiment8.agent_v8 import Actor as RetentionActor
from experiment9.agent_v9 import Actor, GREEN_BIASES
from experiment10.agent_v10 import Actor as DictionaryActor
from experiment10.main_v10 import load_vocabulary


# EXPERIMENT 9 — 9b_off is an inference setting, not a third training run.
CHECKPOINTS = Path(__file__).with_name("checkpoints")
ITERATIONS = (0, 100, 250, 500, 750, 1000)
MODES = ("9a", "9b", "9b_off")
# EXPERIMENT 10 — Keep the original 100-iteration schedule and the first 100
# iterations of the longer schedule in separate files.
LONG_RUN = "10_long"
# Compare the two long runs using the same dictionary at evaluation time.
DICTIONARY_MODES = ("9b_dict", LONG_RUN)
LONG_MODES = (*MODES, *DICTIONARY_MODES)


def checkpoint_path(version, iteration):
    source = "9b" if version in ("9b_off", "9b_dict") else version
    return CHECKPOINTS / f"actor_v{source}_{iteration}.pt"


def load_actor(version, iteration=None):
    if iteration is None:
        iteration = ITERATIONS[-1] if version in LONG_MODES else 100
    if version in MODES:
        bias = 0.0 if version == "9b_off" else GREEN_BIASES[version]
        actor = Actor(green_bias=bias)
    elif str(version) == "10" or version in DICTIONARY_MODES:
        vocabulary, _, _ = load_vocabulary()
        actor = DictionaryActor(tuple(sorted(vocabulary)), green_bias=GREEN_BIASES["9b"])
    else:
        actor_type = {
            "3": OriginalActor, "4": GRUActor, "5": PenalisedActor, "6": LetterActor,
            "7a": ScheduleActor, "7b": ScheduleActor,
            "8a": RetentionActor, "8b": RetentionActor,
        }[str(version)]
        actor = actor_type()
    path = checkpoint_path(version, iteration)
    actor.load_state_dict(t.load(path, map_location="cpu", weights_only=True))
    return actor.eval()
