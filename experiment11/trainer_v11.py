import torch as t
from torch.distributions import Categorical

from experiment10.trainer_v10 import Trainer as DictionaryTrainer
from .agent_v11 import masked_logits


# ============================================================================
# EXPERIMENT 11 — Reuse the rollout's mask for both PPO likelihood and entropy.
# Never reconstruct a past mask from an environment that has since moved on.
# ============================================================================
class Trainer(DictionaryTrainer):
    def compute_clipped_objective_and_entropy_bonus(self, minibatch):
        logits = self.agent.actor(minibatch["obs"])
        logits = masked_logits(logits, minibatch["previous_actions"])
        dist = Categorical(logits=logits)
        new_log_probs = dist.log_prob(minibatch["actions"])
        ratio = (new_log_probs - minibatch["log_probs"]).exp()
        clipped_ratio = ratio.clamp(1 - self.clip_coeff, 1 + self.clip_coeff)
        unclipped = ratio * minibatch["advantages"]
        clipped = clipped_ratio * minibatch["advantages"]
        policy_objective = t.minimum(unclipped, clipped).mean()
        entropy_bonus = self.e_coeff * dist.entropy().mean()
        return policy_objective + entropy_bonus
# END EXPERIMENT 11
