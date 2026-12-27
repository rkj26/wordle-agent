import torch as t
from torch import nn
from torch.distributions import Categorical

if __package__:
    from .environment_v7 import Environment
else:
    from environment_v7 import Environment


OBS_SIZE = 417


def _linear(inputs: int, outputs: int, gain: float = 2**0.5) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        output_size = Environment.WORD_LENGTH * Environment.ALPHABET_SIZE
        self.model = nn.Sequential(
            _linear(OBS_SIZE, 256),
            nn.Tanh(),
            _linear(256, 256),
            nn.Tanh(),
            _linear(256, output_size, gain=0.01),
        )

    def forward(self, obs: t.Tensor) -> t.Tensor:
        logits = self.model(obs)
        return logits.unflatten(-1, (Environment.WORD_LENGTH, Environment.ALPHABET_SIZE))


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            _linear(OBS_SIZE, 256),
            nn.Tanh(),
            _linear(256, 256),
            nn.Tanh(),
            _linear(256, 1, gain=1.0),
        )

    def forward(self, obs: t.Tensor) -> t.Tensor:
        """Return one value per observation, preserving all batch dimensions."""
        return self.model(obs).squeeze(-1)


class Agent:
    def __init__(self, envs: list[Environment], gamma=1, lambda_=1):
        self.envs = envs
        self.actor = Actor()
        self.critic = Critic()
        self.rng = t.Generator()
        self.buffer = {}
        self.gamma = gamma
        self.lambda_ = lambda_

    def record_buffer(self, timesteps):
        """Collect T steps per environment, then concatenate along the time axis."""
        all_observations = []
        all_actions = []
        all_returns = []
        all_advantages = []
        all_log_probs = []

        for env in self.envs:
            observations, actions, returns, advantages, log_probs = self.play_for_timesteps(
                env, timesteps
            )
            all_observations.append(observations)
            all_actions.append(actions)
            all_returns.append(returns)
            all_advantages.append(advantages)
            all_log_probs.append(log_probs)

        # EXPERIMENT 6 — Actions, advantages and log probabilities each have five columns.
        # The critic still gets one return per board.
        self.buffer = {
            "obs": t.cat(all_observations, dim=0),
            "actions": t.cat(all_actions, dim=0),
            "returns": t.cat(all_returns, dim=0),
            "advantages": t.cat(all_advantages, dim=0),
            "log_probs": t.cat(all_log_probs, dim=0),
            "size": timesteps * len(self.envs),
        }

    def get_minibatches(self, batch_size):
        """Shuffle once per epoch and use the same row indices for every field."""
        minibatches = []
        indices = t.randperm(self.buffer["size"], generator=self.rng)

        for batch_indices in indices.split(batch_size):
            minibatch = {
                "obs": self.buffer["obs"][batch_indices],
                "actions": self.buffer["actions"][batch_indices],
                "returns": self.buffer["returns"][batch_indices],
                "advantages": self.buffer["advantages"][batch_indices],
                "log_probs": self.buffer["log_probs"][batch_indices],
            }
            minibatches.append(minibatch)

        return minibatches

    @t.no_grad()
    def play_for_timesteps(self, env, timesteps):
        observations = t.zeros((timesteps, OBS_SIZE), dtype=t.float32)
        actions = t.zeros((timesteps, Environment.WORD_LENGTH), dtype=t.long)
        dones = t.zeros(timesteps, dtype=t.bool)
        # EXPERIMENT 6 — Record one old log probability and baseline per position.
        log_probs = t.zeros((timesteps, Environment.WORD_LENGTH))
        other_rewards = t.zeros_like(log_probs)
        values = t.zeros(timesteps)
        rewards = t.zeros(timesteps)

        for i in range(timesteps):
            obs = env.state.as_tensor()
            observations[i] = obs
            action_logits = self.actor(obs)
            value = self.critic(obs)
            dist = Categorical(logits=action_logits)
            action = t.multinomial(dist.probs, 1, generator=self.rng).squeeze(-1)
            # EXPERIMENT 6 — Score on the original board before guess() can reset it.
            word = env.decode_action(action)
            other_rewards[i] = env.other_letter_rewards(word)
            next_obs, reward, next_done = env.guess(word)
            actions[i] = action
            dones[i] = next_done
            log_probs[i] = dist.log_prob(action)
            values[i] = value
            rewards[i] = reward
            
        next_value = self.critic(next_obs.as_tensor())
        # EXPERIMENT 6 — Replace immediate discovery and costs with each letter's
        # marginal contribution. Terminal rewards and future credit remain shared.
        shared_advantages = self.compute_advantage(timesteps, rewards, values, dones, next_value)
        # EXPERIMENT 7 — Same credit rule as 6. Each column subtracts the immediate
        # score with that slot blank, including the other slots' costs for this turn.
        # AXXXX vs APPLE earns 0.20. Without A it earns 0, without any X it earns 0.20.
        # If GAE is 0.30, the five actor advantages are [0.30, 0.10, 0.10, 0.10, 0.10].
        advantages = shared_advantages.unsqueeze(-1) - other_rewards
        returns = self.compute_returns(timesteps, rewards, dones, next_value)
        return observations, actions, returns, advantages, log_probs

    def compute_advantage(self, timesteps, rewards, values, dones, next_value):
        advantages = t.zeros_like(rewards)
        discount = self.gamma * dones.logical_not()
        advantages[-1] = rewards[-1] - values[-1] + discount[-1] * next_value
        for i in reversed(range(timesteps - 1)):
            delta = rewards[i] - values[i] + discount[i] * values[i + 1]
            advantages[i] = delta + discount[i] * self.lambda_ * advantages[i + 1]
        return advantages

    def compute_returns(self, timesteps, rewards, dones, next_value):
        returns = t.zeros_like(rewards)
        discount = self.gamma * dones.logical_not()
        returns[-1] = rewards[-1] + discount[-1] * next_value
        for i in reversed(range(timesteps - 1)):
            returns[i] = rewards[i] + discount[i] * returns[i + 1]
        return returns
