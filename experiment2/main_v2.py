import torch as t

if __package__:
    from .agent_v2 import Agent
    from .environment_v2 import Environment
    from .trainer_v2 import Trainer
else:
    from agent_v2 import Agent
    from environment_v2 import Environment
    from trainer_v2 import Trainer


def main() -> None:
    t.manual_seed(42)
    vocabulary = {
        "apple", "alley", "crane", "eerie", "issue",
        "sands", "sandy", "sling", "bread", "cloud",
        "flame", "grape", "house", "lemon", "light",
        "plant", "river", "smile", "stone", "tiger",
    }
    eval_words = ["river", "smile", "stone", "tiger"]
    training_answers = vocabulary - set(eval_words)
    envs = []
    for seed in range(16):
        envs.append(Environment(vocabulary, seed=seed, answers=training_answers))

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
    main()
