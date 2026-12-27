import torch as t
from torch.distributions import Categorical

from experiment9.trainer_v9 import Trainer as LetterTrainer


class Trainer(LetterTrainer):
    def compute_clipped_objective_and_entropy_bonus(self, minibatch):
        # EXPERIMENT 10 — Conditioning on the dictionary couples the letters.
        # The PPO ratio and entropy both belong to the whole word distribution.
        logits = self.agent.actor(minibatch["obs"])
        dist = Categorical(logits=logits)
        new_log_probs = dist.log_prob(minibatch["actions"])
        ratio = (new_log_probs - minibatch["log_probs"]).exp()
        clipped_ratio = ratio.clamp(1 - self.clip_coeff, 1 + self.clip_coeff)
        unclipped = ratio * minibatch["advantages"]
        clipped = clipped_ratio * minibatch["advantages"]
        policy_objective = t.minimum(unclipped, clipped).mean()
        entropy_bonus = self.e_coeff * dist.entropy().mean()
        return policy_objective + entropy_bonus
