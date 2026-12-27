import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from experiment6.environment_v6 import Environment as Fixed
from experiment7.environment_v7 import Environment as Scheduled
from experiment9.environment_v9 import Environment as Retention
from feedback_probes.train_10k import resume, save_state
from .design import Board, POLICIES, PAIRS, PPO, STEPS, TWENTY, FOUR, SIXTEEN, build, update
from .evaluate import evaluate
from .report import compare, manifest, notes
from . import run, report


def mini(name):
    trainer, _ = build(name)
    trainer.timesteps = 3
    trainer.batch_size = 6
    trainer.agent.envs = trainer.agent.envs[:2]
    return trainer


class Controls(unittest.TestCase):
    def test_all_variants_and_pair_scores(self):
        common = None
        rows = []
        for name, cfg in POLICIES.items():
            with self.subTest(policy=name):
                trainer, splits = build(name)
                agent = trainer.agent
                self.assertEqual(len(agent.envs), 16)
                self.assertEqual(trainer.scheduler.total_iters, STEPS)
                self.assertEqual(trainer.optimiser.param_groups[0]["lr"], PPO["lr"])
                self.assertEqual(trainer.e_coeff, .002)
                self.assertEqual(len(agent.envs[0].words), cfg.guesses)
                self.assertEqual(len(agent.envs[0].answers), cfg.answers)
                self.assertEqual(set(agent.envs[0].answers), set(splits["training"]))
                self.assertTrue(set(splits["training"]).isdisjoint(splits.get("held_out", [])))
                if common is None:
                    common = {k:v.clone() for k,v in agent.critic.state_dict().items()}
                torch.testing.assert_close(agent.critic.state_dict(), common, rtol=0, atol=0)
                trainer.timesteps, trainer.batch_size = 3, 6
                agent.envs = agent.envs[:2]
                update(trainer, 1)
                sample = {k: [a for a in v if a in TWENTY] for k,v in splits.items()}
                rng = torch.get_rng_state()
                observed = evaluate(trainer, sample, name, STEPS)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                rows.extend(observed)
                for row in observed:
                    self.assertLessEqual(row["wins"], row["games"])
                    self.assertLessEqual(row["guesses"], row["games"] * 5)
        pairs = list(compare(rows))
        self.assertTrue(all(p["status"] == "complete" for p in pairs))
        self.assertTrue(all(p["status"] == "pending" for p in compare([])))
        self.assertIn("Reading the results", notes([{"status":"finished"}]*len(POLICIES),rows,pairs))
        self.assertEqual(json.loads(json.dumps(manifest())), manifest())

    def test_reward_matches_originals(self):
        for name, baseline in [("6",Fixed(TWENTY)), ("7a",Scheduled(TWENTY, variant="7a")),
                               ("7b",Scheduled(TWENTY, variant="7b")),
                               ("8a",Retention(TWENTY, variant="8a")), ("8b",Retention(TWENTY))]:
            fresh = Board(TWENTY, variant=POLICIES[name])
            for env in (fresh, baseline):
                env.reset("apple")
            for guess in ["alley","eerie","crane","sands","apple"]:
                torch.testing.assert_close(fresh.other_letter_rewards(guess), baseline.other_letter_rewards(guess))
                torch.testing.assert_close(fresh.guess(guess),baseline.guess(guess))

    def test_restarts(self):
        for name in ("1_small", "3", "4_dict", "10_credit"):
            with tempfile.TemporaryDirectory() as tmp:
                first = mini(name)
                update(first, 1)
                path = Path(tmp) / "resume.pt"
                save_state(first,1,path)
                second = mini(name)
                self.assertEqual(resume(second,path),1)
                for trainer in (first,second):
                    update(trainer,2)
                torch.testing.assert_close(first.agent.actor.state_dict(),second.agent.actor.state_dict(),rtol=0,atol=0)

    def test_terminal_and_repeated_letters(self):
        board = Board(TWENTY, variant=POLICIES["free_terminal"], answers={"apple"})
        for turn in range(5):
            _,r,d = board.guess("alley")
            self.assertEqual(r.item(), -1 if turn==4 else 0)
            self.assertEqual(bool(d),turn==4)
        self.assertEqual(board.guess("apple")[1].item(),1)

    def test_write_reports_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(report,"ROOT",Path(tmp)), patch.object(run,"ROOT",Path(tmp)):
            for name in POLICIES:
                folder = Path(tmp) / name
                folder.mkdir()
                run.status(folder,0,"queued")
            report.export()
            run.train("1_small",1)
            run.train("1_small",2)
            report.export()
            self.assertIn("1_small,2,queued",(Path(tmp)/"progress.csv").read_text())


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
