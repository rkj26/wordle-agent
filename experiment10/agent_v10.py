import torch as t
from torch.distributions import Categorical

from experiment9.agent_v9 import Actor as LetterActor
from experiment9.agent_v9 import Agent as LetterAgent
from experiment9.agent_v9 import Critic, OBS_SIZE
from .environment_v10 import Environment


class Actor(LetterActor):
    def __init__(self, words: tuple[str, ...], green_bias: float = 3.0):
        super().__init__(green_bias=green_bias)
        # EXPERIMENT 10 — Row j contains the five letter IDs of env.words[j].
        # Build this table once from the dictionary. It has no learned weights.
        self.words = words
        letters = [[ord(c) - ord("a") for c in word] for word in words]
        self.register_buffer("word_letters", t.tensor(letters, dtype=t.long), persistent=False)

    def forward(self, obs: t.Tensor) -> t.Tensor:
        # EXPERIMENT 10 — Keep 9B's letter logits and add up the five matching
        # scores for every word. Categorical then normalizes over legal words.
        letter_logits = super().forward(obs)
        word_logits = letter_logits[..., 0, :].index_select(-1, self.word_letters[:, 0])
        for position in range(1, Environment.WORD_LENGTH):
            letters = self.word_letters[:, position]
            scores = letter_logits[..., position, :].index_select(-1, letters)
            word_logits = word_logits + scores
        return word_logits


class Agent(LetterAgent):
    def __init__(self, envs: list[Environment], gamma=1, lambda_=1, *, green_bias=3.0):
        # The same index must name the same word in every environment.
        if any(env.words != envs[0].words for env in envs[1:]):
            raise ValueError("All environments must share the same guess dictionary")
        self.envs = envs
        self.actor = Actor(envs[0].words, green_bias)
        self.critic = Critic()
        self.rng = t.Generator()
        self.buffer = {}
        self.gamma = gamma
        self.lambda_ = lambda_

    @t.no_grad()
    def play_for_timesteps(self, env, timesteps):
        # EXPERIMENT 10 — One sampled word, one log probability, one advantage.
        # Reuse the rollout buffer, GAE and return calculations from Experiment 9.
        observations = t.zeros(timesteps, OBS_SIZE)
        actions = t.zeros(timesteps, dtype=t.long)
        log_probs = t.zeros(timesteps)
        dones = t.zeros(timesteps, dtype=t.bool)
        values = t.zeros(timesteps)
        rewards = t.zeros(timesteps)

        for i in range(timesteps):
            obs = env.state.as_tensor()
            observations[i] = obs
            values[i] = self.critic(obs)
            dist = Categorical(logits=self.actor(obs))
            action = t.multinomial(dist.probs, 1, generator=self.rng).squeeze(-1)
            actions[i] = action
            log_probs[i] = dist.log_prob(action)
            next_obs, reward, done = env.guess(action)
            rewards[i] = reward
            dones[i] = done

        next_value = self.critic(next_obs.as_tensor())
        advantages = self.compute_advantage(timesteps, rewards, values, dones, next_value)
        returns = self.compute_returns(timesteps, rewards, dones, next_value)
        return observations, actions, returns, advantages, log_probs
