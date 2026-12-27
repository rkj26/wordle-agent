import tempfile
import unittest
from pathlib import Path

import torch as t

from .train_10k import RUNS, TARGET, build, evaluate, resume, save_state, update


class QueueTests(unittest.TestCase):
    def test_all_full_splits_and_evaluation_modes(self):
        for version in RUNS:
            with self.subTest(version=version):
                trainer, splits = build(version)
                train = splits["training"]
                held = splits["held_out"]
                self.assertEqual((len(train), len(held)), (6806, 1701))
                self.assertTrue(set(train).isdisjoint(held))
                self.assertEqual(trainer.scheduler.total_iters, TARGET)
                self.assertEqual(len(trainer.agent.envs), 16)
                for env in trainer.agent.envs:
                    self.assertEqual(env.answers, tuple(train))
                    self.assertEqual(len(env.words), 8507)
                small = {key: words[:2] for key, words in splits.items()}
                rows = evaluate(trainer, small, version, 0)
                self.assertEqual(len(rows), {"9a": 4, "9b": 8}.get(version, 2))
                self.assertTrue(all(row["games"] == 2 for row in rows))

    def test_resuming_mid_episode_reproduces_the_next_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "resume.pt"
            for version in RUNS:
                with self.subTest(version=version):
                    first, _ = build(version)
                    second, _ = build(version)
                    for trainer in (first, second):
                        trainer.agent.envs = trainer.agent.envs[:2]
                        trainer.timesteps = 3
                        trainer.batch_size = 6
                        trainer.ppo_epochs = 1
                    update(first)
                    save_state(first, 1, path)
                    update(first)
                    self.assertEqual(resume(second, path), 1)
                    update(second)
                    for name in ("actor", "critic"):
                        expected = getattr(first.agent, name).state_dict()
                        actual = getattr(second.agent, name).state_dict()
                        t.testing.assert_close(actual, expected, atol=0, rtol=0)
                    self.assertEqual(first.scheduler.last_epoch, second.scheduler.last_epoch)
                    self.assertEqual(first.agent.envs[0].history, second.agent.envs[0].history)
