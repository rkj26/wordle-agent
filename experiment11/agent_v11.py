import torch as t
from torch.distributions import Categorical

from experiment10.agent_v10 import Agent as DictionaryAgent, OBS_SIZE


# ============================================================================
# EXPERIMENT 11 — Exclude previous guesses during rollout and PPO optimisation.
# Keep the same observation, networks, rewards, GAE and return calculation.
# Store four previous word indices per turn, padded with -1, beside the state.
# ============================================================================
def masked_logits(logits, previous_actions):
    masked = logits.clone()
    rows = masked.reshape(-1, masked.shape[-1])
    history = previous_actions.reshape(rows.shape[0], -1)
    row, slot = (history >= 0).nonzero(as_tuple=True)
    rows[row, history[row, slot]] = -t.inf
    return masked


class Agent(DictionaryAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.word_indices = {word: index for index, word in enumerate(self.envs[0].words)}

    def previous_actions(self, env):
        previous = t.full((env.MAX_TURNS - 1,), -1, dtype=t.long)
        for slot, (word, _) in enumerate(env.history):
            previous[slot] = self.word_indices[word]
        return previous

    @t.no_grad()
    def play_for_timesteps(self, env, timesteps):
        observations = t.zeros(timesteps, OBS_SIZE)
        actions = t.zeros(timesteps, dtype=t.long)
        previous_actions = t.full((timesteps, env.MAX_TURNS - 1), -1, dtype=t.long)
        log_probs = t.zeros(timesteps)
        dones = t.zeros(timesteps, dtype=t.bool)
        values = t.zeros(timesteps)
        rewards = t.zeros(timesteps)

        for i in range(timesteps):
            obs = env.state.as_tensor()
            observations[i] = obs
            values[i] = self.critic(obs)
            # Read the board history before guess() can reset the environment.
            previous_actions[i] = self.previous_actions(env)
            logits = masked_logits(self.actor(obs), previous_actions[i])
            dist = Categorical(logits=logits)
            action = t.multinomial(dist.probs, 1, generator=self.rng).squeeze(-1)
            actions[i] = action
            log_probs[i] = dist.log_prob(action)
            next_obs, reward, done = env.guess(action)
            rewards[i] = reward
            dones[i] = done

        next_value = self.critic(next_obs.as_tensor())
        advantages = self.compute_advantage(timesteps, rewards, values, dones, next_value)
        returns = self.compute_returns(timesteps, rewards, dones, next_value)
        return observations, actions, returns, advantages, log_probs, previous_actions

    def record_buffer(self, timesteps):
        all_observations = []
        all_actions = []
        all_returns = []
        all_advantages = []
        all_log_probs = []
        all_previous_actions = []
        for env in self.envs:
            observations, actions, returns, advantages, log_probs, previous_actions = self.play_for_timesteps(env, timesteps)
            all_observations.append(observations)
            all_actions.append(actions)
            all_returns.append(returns)
            all_advantages.append(advantages)
            all_log_probs.append(log_probs)
            all_previous_actions.append(previous_actions)
        self.buffer = {
            "obs": t.cat(all_observations),
            "actions": t.cat(all_actions),
            "returns": t.cat(all_returns),
            "advantages": t.cat(all_advantages),
            "log_probs": t.cat(all_log_probs),
            "previous_actions": t.cat(all_previous_actions),
            "size": timesteps * len(self.envs),
        }

    def get_minibatches(self, batch_size):
        indices = t.randperm(self.buffer["size"], generator=self.rng)
        minibatches = []
        for batch_indices in indices.split(batch_size):
            minibatches.append({
                "obs": self.buffer["obs"][batch_indices],
                "actions": self.buffer["actions"][batch_indices],
                "returns": self.buffer["returns"][batch_indices],
                "advantages": self.buffer["advantages"][batch_indices],
                "log_probs": self.buffer["log_probs"][batch_indices],
                "previous_actions": self.buffer["previous_actions"][batch_indices],
            })
        return minibatches
# END EXPERIMENT 11
