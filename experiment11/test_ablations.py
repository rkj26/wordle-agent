import tempfile
import unittest
from pathlib import Path

import torch as t
from torch.distributions import Categorical

from experiment3.environment_v3 import Environment as Original
from feedback_probes.train_10k import resume, save_state, update
from .credit import PrefixGroups
from .run import score
from .variants import RUNS, TerminalOnly, build


class Ablations(unittest.TestCase):
    def test_terminal_only_even_across_auto_reset(self):
        env = TerminalOnly({"apple", "alley"}, answers={"apple"})
        for step in range(5):
            _, reward, done = env.guess("alley")
            self.assertEqual(reward.item(), -1 if step == 4 else 0)
            self.assertEqual(bool(done), step == 4)
        self.assertEqual(env.state.t.item(), 0)
        _, reward, done = env.guess(t.tensor(env.words.index("apple")))
        self.assertEqual(reward.item(), 1)
        self.assertTrue(done)

    def test_chain_rule_including_gradients(self):
        groups = PrefixGroups(("alley", "apple", "apply", "smile"))
        logits = t.tensor([[1., 2., 3., 4.], [2., 4., 3., 1.]], requires_grad=True)
        dist = Categorical(logits=logits)
        actions = t.tensor([1, 3])
        terms = groups.log_probs(dist, actions)
        self.assertEqual(terms.shape, (2, 5))
        t.testing.assert_close(terms[0, 0].exp(), dist.probs[0, :3].sum())
        t.testing.assert_close(terms[0, 4].exp(), dist.probs[0, 1] / dist.probs[0, 1:3].sum())
        t.testing.assert_close(terms[1, 1:], t.zeros(4))
        joint = dist.log_prob(actions)
        t.testing.assert_close(terms.sum(-1), joint)
        first = t.autograd.grad(terms.sum(), logits, retain_graph=True)[0]
        second = t.autograd.grad(joint.sum(), logits)[0]
        t.testing.assert_close(first, second)

    def test_dictionary_changes_only_action_distribution_in_experiment_three(self):
        plain, splits = build("3_plain")
        dictionary, other = build("3_dict")
        self.assertEqual(splits, other)
        for trainer in (plain, dictionary):
            self.assertIs(type(trainer.agent.envs[0]), Original)
            self.assertEqual(trainer.agent.actor.green_bias, 0)
            self.assertEqual(trainer.scheduler.total_iters, 1000)
        for module in ("actor", "critic"):
            t.testing.assert_close(getattr(plain.agent, module).state_dict(),
                                   getattr(dictionary.agent, module).state_dict(), rtol=0, atol=0)
        self.assertEqual([e.correct_word for e in plain.agent.envs],
                         [e.correct_word for e in dictionary.agent.envs])

    def test_prefix_credit_matches_the_original_subtraction(self):
        agents = [build(name)[0].agent for name in ("10_prefix", "10_credit")]
        for agent in agents:
            agent.envs = agent.envs[:1]
            agent.record_buffer(7)
        shared, adjusted = (agent.buffer for agent in agents)
        for key in ("obs", "actions", "returns", "log_probs"):
            t.testing.assert_close(shared[key], adjusted[key])
        t.testing.assert_close(shared["advantages"], shared["advantages"][:, :1].expand(-1, 5))
        env = build("10_credit")[0].agent.envs[0]
        for i, action in enumerate(shared["actions"]):
            other = env.other_letter_rewards(env.decode_action(action))
            t.testing.assert_close(adjusted["advantages"][i], shared["advantages"][i] - other)
            env.guess(action)

    def test_updates_and_both_evaluation_splits(self):
        for name in RUNS:
            with self.subTest(name=name):
                trainer, splits = build(name)
                trainer.agent.envs = trainer.agent.envs[:2]
                trainer.timesteps = 3
                trainer.batch_size = 6
                update(trainer)
                self.assertTrue(all(t.isfinite(p).all() for p in trainer.agent.actor.parameters()))
                rows = score(trainer, {k: v[:2] for k, v in splits.items()}, name, 1)
                self.assertEqual([r["split"] for r in rows[:2]], ["held_out", "training"])
                self.assertTrue(all(r["vocabulary_rate"] == 1 for r in rows if r["decoding"] != "free"))

    def test_gru_masks_match_during_replay(self):
        agent = build("4_dict")[0].agent
        agent.envs = agent.envs[:1]
        agent.record_buffer(10)
        batch = agent.buffer
        logits = agent.actor(batch["obs"], batch["actions"])
        current = Categorical(logits=logits).log_prob(batch["actions"]).sum(-1)
        t.testing.assert_close(current, batch["log_probs"])
        for action in batch["actions"]:
            self.assertIn(agent.envs[0].decode_action(action), agent.envs[0].vocabulary)

    def test_prefix_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "resume.pt"
            first, _ = build("10_credit")
            second, _ = build("10_credit")
            for trainer in (first, second):
                trainer.agent.envs = trainer.agent.envs[:1]
                trainer.timesteps = 2
                trainer.batch_size = 2
            update(first)
            save_state(first, 1, path)
            update(first)
            self.assertEqual(resume(second, path), 1)
            update(second)
            t.testing.assert_close(first.agent.actor.state_dict(), second.agent.actor.state_dict(),
                                   rtol=0, atol=0)
