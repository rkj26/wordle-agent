from itertools import chain

import torch as t
from torch.distributions import Categorical

if __package__:
    from .agent_v9 import Agent
else:
    from agent_v9 import Agent


class Trainer:
    def __init__(
        self,
        agent: Agent,
        num_iterations: int,
        v_coeff: float,
        clip_coeff: float,
        e_coeff: float,
        timesteps: int,
        batch_size: int,
        lr: float = 3e-4,
        *,
        ppo_epochs: int = 4,
        eval_interval: int = 10,
        eval_words: list[str] | None = None,
    ):
        self.num_iterations = num_iterations
        self.ppo_epochs = ppo_epochs
        self.v_coeff = v_coeff
        self.clip_coeff = clip_coeff
        self.e_coeff = e_coeff
        self.agent = agent
        self.timesteps = timesteps
        self.batch_size = batch_size

        self.eval_interval = eval_interval
        # EXPERIMENT 9 — Preserve the training environment's action decoder when
        # this loop is reused for the dictionary policy in Experiment 10.
        self.eval_env = type(agent.envs[0])(
            agent.envs[0].vocabulary,
            # EXPERIMENT 8 — Score evaluation games with the same retention bonus.
            variant=agent.envs[0].variant,
            seed=0,
            auto_reset=False,
            answers=set(eval_words) if eval_words is not None else None,
        )
        if eval_words is None:
            words = self.eval_env.words
            indices = t.randperm(len(words), generator=self.eval_env.rng)
            eval_words = [words[i] for i in indices[:100].tolist()]
        self.eval_words = tuple(eval_words)
        self.eval_history = []

        self.optimiser = t.optim.AdamW(
            chain(self.agent.actor.parameters(), self.agent.critic.parameters()),
            lr=lr,
            eps=1e-5,
            maximize=True,
        )
        self.scheduler = t.optim.lr_scheduler.LinearLR(
            self.optimiser,
            start_factor=1.0,
            end_factor=0.0,
            total_iters=self.num_iterations,
        )

    def train(self):
        self.report_evaluation(iteration=0)
        for iteration in range(1, self.num_iterations + 1):
            self.agent.record_buffer(self.timesteps)
            for epoch in range(self.ppo_epochs):
                minibatches = self.agent.get_minibatches(self.batch_size)
                for minibatch in minibatches:
                    self.optimiser.zero_grad()
                    objective = self.compute_objective(minibatch)
                    objective.backward()
                    self.optimiser.step()

            self.scheduler.step()
            if iteration % self.eval_interval == 0 or iteration == self.num_iterations:
                self.report_evaluation(iteration)

    @t.no_grad()
    def evaluate(self, display: bool = False):
        actor = self.agent.actor
        was_training = actor.training
        actor.eval()
        wins = 0
        winning_turns = 0
        total_reward = 0.0
        total_greens = 0
        total_unresolved = 0
        total_guesses = 0
        vocabulary_guesses = 0
        repeated_guesses = 0
        wins_by_turn = dict.fromkeys(range(1, self.eval_env.MAX_TURNS + 1), 0)

        try:
            for game, answer in enumerate(self.eval_words):
                obs = self.eval_env.reset(answer)
                seen = set()
                for turn in range(1, self.eval_env.MAX_TURNS + 1):
                    logits = actor(obs.as_tensor())
                    action = logits.argmax(dim=-1)
                    obs, reward, done = self.eval_env.guess(action)
                    guess = self.eval_env.history[-1][0]
                    total_guesses += 1
                    vocabulary_guesses += guess in self.eval_env.vocabulary
                    repeated_guesses += guess in seen
                    seen.add(guess)
                    total_reward += reward.item()
                    if done:
                        if guess == answer:
                            wins += 1
                            winning_turns += turn
                            wins_by_turn[turn] += 1
                        break

                greens_by_letter = obs.C.sum(dim=0)
                total_greens += greens_by_letter.sum().item()
                total_unresolved += (obs.F - greens_by_letter).clamp_min(0).sum().item()

                if display and game == 0:
                    self.eval_env.display()
                    print(f"Answer was {answer.upper()}")
        finally:
            actor.train(was_training)

        return {
            "win_rate": wins / len(self.eval_words),
            "avg_guesses_on_wins": winning_turns / wins if wins else None,
            "avg_reward": total_reward / len(self.eval_words),
            "wins_by_turn": wins_by_turn,
            "avg_greens": total_greens / len(self.eval_words),
            "avg_unresolved": total_unresolved / len(self.eval_words),
            "vocabulary_rate": vocabulary_guesses / total_guesses,
            "repeat_rate": repeated_guesses / total_guesses,
        }

    def report_evaluation(self, iteration: int):
        print(f"\nIteration {iteration} | {len(self.eval_words)} evaluation games")
        metrics = self.evaluate(display=True)
        self.eval_history.append({"iteration": iteration, **metrics})
        guesses = metrics["avg_guesses_on_wins"]
        average = f"{guesses:.2f}" if guesses is not None else "N/A"
        print(
            f"Win rate {metrics['win_rate']:.1%} | Guesses per win {average} | "
            f"Mean reward {metrics['avg_reward']:.3f} | Wins by turn {metrics['wins_by_turn']}"
        )
        print(
            f"Mean greens {metrics['avg_greens']:.2f} | Mean unresolved {metrics['avg_unresolved']:.2f} | "
            f"In vocabulary {metrics['vocabulary_rate']:.1%} | Repeated {metrics['repeat_rate']:.1%}"
        )

    def compute_objective(self, minibatch):
        ce = self.compute_clipped_objective_and_entropy_bonus(minibatch)
        v = self.compute_value_loss(minibatch)
        return ce - v
    
    def compute_clipped_objective_and_entropy_bonus(self, minibatch):
        logits = self.agent.actor(minibatch["obs"])
        dist = Categorical(logits=logits)
        # EXPERIMENT 6 — Keep [batch, 5] so each advantage updates its own letter.
        new_log_probs = dist.log_prob(minibatch["actions"])
        old_log_probs = minibatch["log_probs"]
        r = t.exp(new_log_probs - old_log_probs)
        r_clipped = r.clip(min=1 - self.clip_coeff, max=1 + self.clip_coeff)
        unclipped = r * minibatch["advantages"]
        clipped = r_clipped * minibatch["advantages"]
        # Clip per position, sum the five policy terms, then average over boards.
        # At the rollout policy, equal advantages give the same gradient as joint PPO.
        letter_objectives = t.minimum(unclipped, clipped)
        policy_objective = letter_objectives.sum(dim=-1).mean()
        letter_entropies = dist.entropy()
        joint_entropy = letter_entropies.sum(dim=-1)
        entropy_bonus = self.e_coeff * joint_entropy.mean()
        return policy_objective + entropy_bonus

    def compute_value_loss(self, minibatch):
        estimate = self.agent.critic(minibatch["obs"])
        actual = minibatch["returns"]
        loss = self.v_coeff * (estimate - actual).pow(2).mean()
        return loss
