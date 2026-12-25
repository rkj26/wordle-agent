import torch as t

from agent import Agent
from environment import Environment
from trainer import Trainer


def main() -> None:
    t.manual_seed(42)
    vocabulary = {
        "apple", "alley", "crane", "eerie", "issue",
        "sands", "sandy", "sling", "bread", "cloud",
        "flame", "grape", "house", "lemon", "light",
        "plant", "river", "smile", "stone", "tiger",
    }
    envs = []
    for seed in range(16):
        envs.append(Environment(vocabulary, seed=seed))

    agent = Agent(envs)
    trainer = Trainer(
        agent=agent,
        num_iterations=20,
        ppo_epochs=4,
        timesteps=128,
        batch_size=256,
        v_coeff=0.5,
        clip_coeff=0.2,
        e_coeff=0.01,
        eval_interval=10,
    )
    trainer.train()


if __name__ == "__main__":
    main()
