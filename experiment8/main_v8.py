import argparse
from pathlib import Path
from random import Random

import torch as t

if __package__:
    from .agent_v8 import Agent
    from .environment_v8 import Environment
    from .trainer_v8 import Trainer
else:
    from agent_v8 import Agent
    from environment_v8 import Environment
    from trainer_v8 import Trainer


def load_vocabulary():
    vocabulary = set(Path(__file__).with_name("words.txt").read_text().splitlines())
    original_training = {
        "apple", "alley", "crane", "eerie", "issue",
        "sands", "sandy", "sling", "bread", "cloud",
        "flame", "grape", "house", "lemon", "light",
        "plant",
    }
    eval_words = ["river", "smile", "stone", "tiger"]
    new_words = sorted(vocabulary - original_training - set(eval_words))
    extra_eval_count = len(vocabulary) // 5 - len(eval_words)
    eval_words.extend(Random(42).sample(new_words, extra_eval_count))
    training_answers = vocabulary - set(eval_words)
    return vocabulary, training_answers, eval_words


def main(variant: str = "8a") -> None:
    t.manual_seed(42)
    vocabulary, training_answers, eval_words = load_vocabulary()
    print(f"{len(vocabulary)} words | {len(training_answers)} training | {len(eval_words)} held out")
    envs = []
    for seed in range(16):
        # EXPERIMENT 8 — Only the retention bonus changes between runs.
        envs.append(Environment(vocabulary, seed=seed, answers=training_answers, variant=variant))

    agent = Agent(envs)
    trainer = Trainer(
        agent=agent,
        num_iterations=100,
        ppo_epochs=4,
        timesteps=128,
        batch_size=256,
        v_coeff=0.5,
        clip_coeff=0.2,
        e_coeff=0.002,
        eval_interval=10,
        eval_words=eval_words,
    )
    trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=Environment.RETENTION_COEFFICIENTS)
    main(parser.parse_args().variant)
