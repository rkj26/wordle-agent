import argparse

import torch as t

from experiment9.main_v9 import load_vocabulary
from .agent_v10 import Agent
from .environment_v10 import Environment
from .trainer_v10 import Trainer


def main(num_iterations: int = 1000) -> None:
    t.manual_seed(42)
    vocabulary, training_answers, eval_words = load_vocabulary()
    # EXPERIMENT 10 — Use 9B's green bias and 8B's reward with dictionary actions.
    envs = []
    for seed in range(16):
        envs.append(Environment(vocabulary, seed=seed, answers=training_answers))
    agent = Agent(envs, green_bias=3.0)
    trainer = Trainer(
        agent=agent,
        # EXPERIMENT 10 — LinearLR decays over the full run, starting from seed 42.
        num_iterations=num_iterations,
        ppo_epochs=4,
        timesteps=128,
        batch_size=256,
        v_coeff=0.5,
        clip_coeff=0.2,
        e_coeff=0.002,
        eval_interval=50 if num_iterations == 1000 else 10,
        eval_words=eval_words,
    )
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, choices=(100, 1000), default=1000)
    main(parser.parse_args().iterations)
