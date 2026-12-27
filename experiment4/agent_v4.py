import torch as t
from torch import nn
from torch.distributions import Categorical

if __package__:
    from .environment_v4 import Environment
else:
    from environment_v4 import Environment


OBS_SIZE = 417


def _linear(inputs: int, outputs: int, gain: float = 2**0.5) -> nn.Linear:
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


# EXPERIMENT 4 — The board supplies the initial memory for each five-letter guess.
class Actor(nn.Module):
    SOS = Environment.ALPHABET_SIZE

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            _linear(OBS_SIZE, 256),
            nn.Tanh(),
            _linear(256, 256),
            nn.Tanh(),
        )
        self.embedding = nn.Embedding(Environment.ALPHABET_SIZE + 1, 32)
        self.gru = nn.GRU(input_size=32, hidden_size=256, batch_first=True)
        self.output = _linear(256, Environment.ALPHABET_SIZE, gain=0.01)

    # EXPERIMENT 4 — Rollout and evaluation generate one letter at a time.
    @t.no_grad()
    def generate(self, obs: t.Tensor, *, generator=None, greedy=False):
        # For a batch of B boards, hidden is [1, B, 256]. The 1 is the GRU layer count.
        hidden = self.encoder(obs).unsqueeze(0)
        token = t.full((*obs.shape[:-1], 1), self.SOS, dtype=t.long, device=obs.device)
        letters = []
        letter_log_probs = []

        for position in range(Environment.WORD_LENGTH):
            # Feed one token [B, 1] at a time. The output scores only this position.
            embedded = self.embedding(token)
            output, hidden = self.gru(embedded, hidden)
            logits = self.output(output.squeeze(-2))
            dist = Categorical(logits=logits)

            if greedy:
                letter = logits.argmax(dim=-1)
            else:
                letter = t.multinomial(dist.probs, 1, generator=generator).squeeze(-1)

            letters.append(letter)
            letter_log_probs.append(dist.log_prob(letter))
            # The next distribution depends on this letter and the prefix in hidden.
            token = letter.unsqueeze(-1)

        action = t.stack(letters, dim=-1)
        log_prob = t.stack(letter_log_probs, dim=-1).sum(dim=-1)
        return action, log_prob

    # EXPERIMENT 4 — Teacher forcing scores the stored guess without sampling again.
    def forward(self, obs: t.Tensor, actions: t.Tensor) -> t.Tensor:
        hidden = self.encoder(obs).unsqueeze(0)
        # To score TIGER, feed [SOS, T, I, G, E]. Each target stays one step ahead.
        start = t.full_like(actions[..., :1], self.SOS)
        tokens = t.cat((start, actions[..., :-1]), dim=-1)
        # All five inputs are known. The GRU still processes them left to right.
        embedded = self.embedding(tokens)
        outputs, _ = self.gru(embedded, hidden)  # [B, 5, 256]
        return self.output(outputs)  # [B, 5, 26]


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

        # N tensors of shape (T, 417) become (N*T, 417). Scalar fields become (N*T,).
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
        log_probs = t.zeros(timesteps)
        values = t.zeros(timesteps)
        rewards = t.zeros(timesteps)

        for i in range(timesteps):
            obs = env.state.as_tensor()
            observations[i] = obs
            # EXPERIMENT 4 — Five GRU steps still give one action and one PPO log probability.
            action, log_prob = self.actor.generate(obs, generator=self.rng)
            value = self.critic(obs)
            next_obs, reward, next_done = env.guess(action)
            actions[i] = action
            dones[i] = next_done
            log_probs[i] = log_prob
            values[i] = value
            rewards[i] = reward
            
        next_value = self.critic(next_obs.as_tensor())
        advantages = self.compute_advantage(timesteps, rewards, values, dones, next_value)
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
