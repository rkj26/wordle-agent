"""Experiment 11. Compare the dictionary with each change to the original MLP."""

from typing import NamedTuple

import torch as t

from experiment3 import main_v3 as original
from experiment4 import main_v4 as recurrent
from experiment6.environment_v6 import Environment as FixedCosts
from experiment7.environment_v7 import Environment as ScheduledCosts
from experiment9 import main_v9 as letters
from experiment10 import main_v10 as words
from .credit import PrefixAgent, PrefixTrainer
from .gru import MaskedGRU


class Variant(NamedTuple):
    reward: str
    bias: float
    update: str = "word"


# Experiment 11. The two existing 1,000-iteration controls are 9B and 10.
# 8B and 9A are identical when the fixed green bias is zero.
RUNS = {
    "3_dict": Variant("3", 0),
    "3_plain": Variant("3", 0, "joint_letters"),
    "terminal": Variant("terminal", 0),
    "terminal_bias": Variant("terminal", 3),
    "9b_joint": Variant("8b", 3, "joint_letters"),
    "9b_shared": Variant("8b", 3, "shared_letters"),
    "10_prefix": Variant("8b", 3, "prefix"),
    "10_credit": Variant("8b", 3, "prefix_credit"),
    "10_no_bias": Variant("8b", 0),
    "3_dict_bias": Variant("3", 3),
    "5_dict": Variant("5", 0),
    "6_dict": Variant("5", 0, "prefix_credit"),
    "7a_dict": Variant("7a", 0, "prefix_credit"),
    "7b_dict": Variant("7b", 0, "prefix_credit"),
    "8a_dict": Variant("8a", 0, "prefix_credit"),
    "8b_dict": Variant("8b", 0, "prefix_credit"),
    "4_dict": Variant("3", 0, "masked_gru"),
    "4_plain": Variant("3", 0, "gru"),
}


class TerminalOnly(words.Environment):
    def guess(self, word):
        # Capture the answer before auto-reset can draw another one.
        if isinstance(word, t.Tensor):
            word = self.decode_action(word)
        won = word == self.correct_word
        obs, _, done = super().guess(word)
        reward = 1.0 if won else (-1.0 if done else 0.0)
        return obs, t.tensor(reward), done


class SharedLetters(letters.Environment):
    def other_letter_rewards(self, word):
        # 9B subtracts these five numbers from GAE. Zero keeps shared GAE.
        return t.zeros(self.WORD_LENGTH)


class JointLetters(letters.Agent):
    # Keep the 9B network and reuse 3's joint log probability and shared GAE.
    play_for_timesteps = original.Agent.play_for_timesteps


class FixedReward(FixedCosts):
    # Experiment 6 uses 5's reward and also implements leave-one-out scores.
    def __init__(self, *args, variant="5", **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = variant


def build(name):
    config = RUNS[name]
    t.manual_seed(42)
    vocabulary, training, held_out = letters.load_vocabulary()
    env_type = words.Environment
    options = {}
    if config.reward == "3":
        env_type = original.Environment
    elif config.reward == "terminal":
        env_type = TerminalOnly
    elif config.reward == "5":
        env_type = FixedReward
    elif config.reward in ("7a", "7b"):
        env_type = ScheduledCosts
        options["variant"] = config.reward
    elif config.update == "shared_letters":
        env_type = SharedLetters
    elif config.update == "joint_letters":
        env_type = letters.Environment
    else:
        options["variant"] = config.reward

    envs = [env_type(vocabulary, seed=i, answers=training, **options) for i in range(16)]
    if config.update in ("gru", "masked_gru"):
        agent = recurrent.Agent(envs)
        if config.update == "masked_gru":
            masked = MaskedGRU(envs[0].words)
            masked.load_state_dict(agent.actor.state_dict())
            agent.actor = masked
        trainer_type = recurrent.Trainer
    elif config.update == "joint_letters":
        agent = JointLetters(envs, green_bias=config.bias)
        trainer_type = original.Trainer
    elif config.update == "shared_letters":
        agent = letters.Agent(envs, green_bias=config.bias)
        trainer_type = letters.Trainer
    elif config.update in ("prefix", "prefix_credit"):
        agent = PrefixAgent(envs, config.bias, letter_credit=config.update == "prefix_credit")
        trainer_type = PrefixTrainer
    else:
        agent = words.Agent(envs, green_bias=config.bias)
        trainer_type = DiscoveryTrainer if config.reward == "3" else words.Trainer

    trainer = trainer_type(agent, num_iterations=1000, ppo_epochs=4, timesteps=128,
                           batch_size=256, v_coeff=0.5, clip_coeff=0.2, e_coeff=0.002,
                           eval_words=held_out)
    return trainer, {"held_out": held_out, "training": sorted(training)}


class DiscoveryTrainer(original.Trainer):
    # 3's environment has no reward variant argument. Only change the PPO
    # likelihood and entropy to those of the categorical dictionary action.
    compute_clipped_objective_and_entropy_bonus = words.Trainer.compute_clipped_objective_and_entropy_bonus
