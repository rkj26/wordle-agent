"""Experiment 11. Split dictionary log probabilities into five conditional terms."""

import torch as t
from torch.distributions import Categorical

from experiment9.agent_v9 import OBS_SIZE
from experiment10.agent_v10 import Agent as WordAgent
from experiment10.trainer_v10 import Trainer as WordTrainer


class PrefixGroups:
    def __init__(self, words):
        # Group dictionary indices by their first 1, 2, 3 and 4 letters.
        self.tables = []
        for length in range(1, 5):
            groups = {}
            members = []
            group_ids = []
            for index, word in enumerate(words):
                prefix = word[:length]
                if prefix not in groups:
                    groups[prefix] = len(members)
                    members.append([])
                group = groups[prefix]
                members[group].append(index)
                group_ids.append(group)
            # Pad with a sentinel pointing at a zero-probability word.
            width = max(map(len, members))
            table = t.full((len(members), width), len(words), dtype=t.long)
            for group, indices in enumerate(members):
                table[group, :len(indices)] = t.tensor(indices)
            self.tables.append((t.tensor(group_ids), table))

    def log_probs(self, dist, actions):
        # log P(P | A) = log P(AP...) - log P(A...). Each prefix mass
        # sums ALL its valid completions under the actual word distribution.
        padded = t.nn.functional.pad(dist.logits, (0, 1), value=-t.inf)
        previous = t.zeros_like(actions, dtype=padded.dtype)
        terms = []
        for group_ids, table in self.tables:
            indices = table[group_ids[actions]]
            current = padded.gather(-1, indices).logsumexp(-1)
            terms.append(current - previous)
            previous = current
        terms.append(dist.log_prob(actions) - previous)
        return t.stack(terms, dim=-1)


class PrefixAgent(WordAgent):
    def __init__(self, envs, green_bias, letter_credit):
        super().__init__(envs, green_bias=green_bias)
        self.prefixes = PrefixGroups(self.actor.words)
        self.letter_credit = letter_credit

    @t.no_grad()
    def play_for_timesteps(self, env, timesteps):
        observations = t.empty(timesteps, OBS_SIZE)
        actions = t.empty(timesteps, dtype=t.long)
        log_probs = t.empty(timesteps, 5)
        other_rewards = t.zeros_like(log_probs)
        rewards = t.empty(timesteps)
        dones = t.empty(timesteps, dtype=t.bool)
        values = t.empty(timesteps)

        for i in range(timesteps):
            obs = env.state.as_tensor()
            observations[i] = obs
            values[i] = self.critic(obs)
            dist = Categorical(logits=self.actor(obs))
            action = t.multinomial(dist.probs, 1, generator=self.rng).squeeze(-1)
            actions[i] = action
            log_probs[i] = self.prefixes.log_probs(dist, action)
            if self.letter_credit:
                # Same leave-one-out rule as 9B, before guess can reset the board.
                # The suffix depends on this letter, so this is a heuristic.
                other_rewards[i] = env.other_letter_rewards(env.decode_action(action))
            next_obs, reward, done = env.guess(action)
            rewards[i] = reward
            dones[i] = done

        next_value = self.critic(next_obs.as_tensor())
        shared = self.compute_advantage(timesteps, rewards, values, dones, next_value)
        advantages = shared.unsqueeze(-1) - other_rewards
        returns = self.compute_returns(timesteps, rewards, dones, next_value)
        return observations, actions, returns, advantages, log_probs


class PrefixTrainer(WordTrainer):
    def compute_clipped_objective_and_entropy_bonus(self, minibatch):
        dist = Categorical(logits=self.agent.actor(minibatch["obs"]))
        current = self.agent.prefixes.log_probs(dist, minibatch["actions"])
        ratios = (current - minibatch["log_probs"]).exp()
        clipped = ratios.clamp(1 - self.clip_coeff, 1 + self.clip_coeff)
        advantages = minibatch["advantages"]
        terms = t.minimum(ratios * advantages, clipped * advantages)
        # Only the ratio clipping and credit change. Entropy stays over words.
        return terms.sum(-1).mean() + self.e_coeff * dist.entropy().mean()
