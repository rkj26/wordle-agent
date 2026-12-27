"""Run with: python -m unittest -v experiment2.test_environment_v2"""

import atexit
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from math import prod

import torch

if __package__:
    from .environment_v2 import Environment, Observation
else:
    from environment_v2 import Environment, Observation


WORDS = {"apple", "alley", "crane", "eerie", "issue", "sands", "sandy", "sling"}


class SummarySuite(unittest.TestSuite):
    def run(self, result, debug=False):
        super().run(result, debug)
        # Wait for any other test modules to finish before counting the results.
        if not getattr(result, "_summary_registered", False):
            atexit.register(self.print_summary, result)
            result._summary_registered = True
        return result

    @staticmethod
    def print_summary(result):
        # Multiple failing subtests still belong to one test method.
        failed = {
            getattr(test, "test_case", test)
            for test, _ in result.failures + result.errors
        }
        skipped = len(result.skipped)
        passed = result.testsRun - len(failed) - skipped
        summary = f"Total: {result.testsRun} | Passed: {passed} | Failed: {len(failed)}"
        if skipped:
            summary += f" | Skipped: {skipped}"
        print(summary, file=sys.stderr)


def load_tests(loader, tests, pattern):
    return SummarySuite(tests)


class AsTensorTests(unittest.TestCase):
    def test_as_tensor_feature_order(self):
        obs = Environment(WORDS).reset("apple")
        obs.t[0] = 1
        obs.C[4, 4] = 1
        obs.M[2, 0] = 1
        obs.I[0, 2] = 1
        obs.F[15] = 2

        # The five blocks begin at indices 0, 1, 131, 261 and 391.
        expected = torch.zeros(417)
        expected[0] = 0.2
        expected[1 + 4 * 26 + 4] = 1
        expected[131 + 2 * 26] = 1
        expected[261 + 2] = 1
        expected[391 + 15] = 0.4
        torch.testing.assert_close(obs.as_tensor(), expected)

    def test_normalization_leaves_raw_counts_unchanged(self):
        obs = Environment(WORDS).reset("apple")
        obs.t[0] = 5
        obs.F[15] = 2
        features = obs.as_tensor()
        self.assertEqual(features[0].item(), 1.0)
        self.assertAlmostEqual(features[391 + 15].item(), 0.4)
        self.assertEqual(obs.t.item(), 5)
        self.assertEqual(obs.F[15].item(), 2)
        torch.testing.assert_close(obs.as_tensor(), features)

    def test_as_tensor_preserves_batch_dimensions_and_values(self):
        for batch in [(3,), (2, 3), (0,)]:
            with self.subTest(batch=batch):
                values = torch.arange(prod(batch) * 417, dtype=torch.float32)
                raw = values.reshape(*batch, 417)
                turn, c, m, i, f = raw.split([1, 130, 130, 130, 26], dim=-1)
                boards = [x.reshape(*batch, 5, 26) for x in (c, m, i)]
                obs = Observation(turn, *boards, f)
                expected = raw.clone()
                expected[..., 0] /= Environment.MAX_TURNS
                expected[..., 391:] /= Environment.WORD_LENGTH
                torch.testing.assert_close(obs.as_tensor(), expected)

    def test_as_tensor_is_a_snapshot_for_the_rollout(self):
        obs = Environment(WORDS).reset("apple")
        before = obs.as_tensor()
        obs.C[0, 0] = 1
        torch.testing.assert_close(before, torch.zeros(417))


class ObservationUpdateTests(unittest.TestCase):
    def test_update_keeps_multiple_misplaced_letters_at_one_position(self):
        obs = Environment(WORDS).reset("apple")
        for letter in (11, 4, 0):  # L, E and A, each misplaced at position 1
            obs.update({}, {1: letter}, {}, {letter: 1})
        self.assertEqual(obs.M[1].nonzero().flatten().tolist(), [0, 4, 11])

    def test_update_keeps_the_largest_confirmed_count(self):
        obs = Environment(WORDS).reset("issue")
        # SANDS confirms two S's. SANDY only shows one, but both still exist.
        obs.update({}, {0: 18, 4: 18}, {}, {18: 2})
        obs.update({}, {0: 18}, {}, {18: 1})
        self.assertEqual(obs.F[18].item(), 2)


class DisplayTests(unittest.TestCase):
    def test_empty_history_prints_nothing(self):
        env = Environment(WORDS)
        env.reset("apple")
        with redirect_stdout(StringIO()) as output:
            env.display()
        self.assertEqual(output.getvalue(), "")

    def test_display_shows_guesses_and_tiles_in_order_without_the_answer(self):
        env = Environment(WORDS)
        env.reset("apple")
        env.history = [("crane", "BBMBG"), ("alley", "GMBMB")]
        with redirect_stdout(StringIO()) as output:
            env.display()
        self.assertEqual(
            output.getvalue().splitlines(),
            ["C  R  A  N  E", "⬛ ⬛ 🟨 ⬛ 🟩", "A  L  L  E  Y", "🟩 🟨 ⬛ 🟨 ⬛"],
        )
        self.assertEqual(env.history, [("crane", "BBMBG"), ("alley", "GMBMB")])


class ResetTests(unittest.TestCase):
    def test_answer_pool_limits_resets_but_keeps_every_guess(self):
        env = Environment(WORDS, seed=42, answers={"apple"})
        self.assertEqual(env.words, tuple(sorted(WORDS)))
        self.assertEqual(env.correct_word, "apple")
        crane = torch.tensor(env.words.index("crane"))
        for _ in range(env.MAX_TURNS):
            _, reward, done = env.guess(crane)
        self.assertTrue(done)
        self.assertEqual(reward.item(), -1)
        self.assertEqual(env.correct_word, "apple")
        env.guess("apple")
        self.assertEqual(env.correct_word, "apple")
        with self.assertRaises(ValueError):
            env.reset("crane")

    def test_empty_vocabulary_is_rejected(self):
        with self.assertRaises(RuntimeError):
            Environment(set())

    def test_empty_answer_pool_does_not_fall_back_to_full_vocabulary(self):
        with self.assertRaises(RuntimeError):
            Environment(WORDS, answers=set())

    def test_reset_clears_previous_episode(self):
        env = Environment(WORDS)
        old = env.reset("apple")
        old.C[0, 0] = 1
        env.history.append(("crane", "BBMBG"))
        obs = env.reset("issue")
        self.assertEqual(env.correct_word, "issue")
        self.assertEqual(env.history, [])
        shapes = [(1,), (5, 26), (5, 26), (5, 26), (26,)]
        self.assertEqual([tuple(x.shape) for x in obs], shapes)
        for tensor in obs:
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(tensor.count_nonzero().item(), 0)

    def test_seed_replays_answers_and_explicit_answer_does_not_consume_a_draw(self):
        first = Environment(WORDS, seed=42)
        second = Environment(WORDS, seed=42)
        first.reset("apple")
        for _ in range(10):
            first.reset()
            second.reset()
            self.assertIn(first.correct_word, WORDS)
            self.assertEqual(first.correct_word, second.correct_word)


class FeedbackTests(unittest.TestCase):
    """Check the four encodings independently of guess() and state updates."""

    def setUp(self):
        self.env = Environment(WORDS)
        self.env.reset("apple")

    def test_mixed_guess_returns_correct_misplaced_incorrect_and_frequency(self):
        correct, misplaced, incorrect, frequency = self.env.find_relevant_encodings("crane")
        self.assertEqual(correct, {4: 4})
        self.assertEqual(misplaced, {2: 0})
        self.assertEqual(incorrect, {0: 2, 1: 17, 3: 13})
        self.assertEqual(frequency, {2: 0, 17: 0, 0: 1, 13: 0, 4: 1})

    def test_only_one_of_two_guessed_ls_can_be_misplaced(self):
        _, misplaced, _, _ = self.env.find_relevant_encodings("alley")
        self.assertEqual(misplaced, {1: 11, 3: 4})

    def test_extra_l_is_incorrect_after_the_first_l_is_misplaced(self):
        _, _, incorrect, _ = self.env.find_relevant_encodings("alley")
        self.assertEqual(incorrect, {2: 11, 4: 24})

    def test_two_misplaced_copies_are_valid_when_both_exist(self):
        self.env.reset("issue")
        _, misplaced, _, frequency = self.env.find_relevant_encodings("sands")
        self.assertEqual(misplaced, {0: 18, 4: 18})
        self.assertEqual(frequency[18], 2)

    def test_green_consumes_the_only_e_before_other_es_are_scored(self):
        correct, misplaced, incorrect, frequency = self.env.find_relevant_encodings("eerie")
        self.assertEqual(correct, {4: 4})
        self.assertEqual(misplaced, {})
        self.assertEqual(frequency[4], 1)
        self.assertEqual(incorrect, {0: 4, 1: 4, 2: 17, 3: 8})

    def test_frequency_excludes_excess_duplicates(self):
        _, _, _, frequency = self.env.find_relevant_encodings("alley")
        self.assertEqual(frequency[11], 1)  # One L in APPLE

    def test_history_marks_each_position(self):
        self.env.update_history("alley", {0: 0}, {1: 11, 3: 4}, {2: 11, 4: 24})
        self.assertEqual(tuple(self.env.history[-1]), ("alley", "GMBMB"))


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.env = Environment(WORDS, "apple", auto_reset=False)

    def test_training_auto_resets_after_win_and_loss(self):
        for word, turns, expected_reward in [("apple", 1, 2), ("crane", 5, -1)]:
            with self.subTest(word=word):
                env = Environment(WORDS, "apple")
                for _ in range(turns):
                    obs, reward, done = env.guess(word)
                self.assertTrue(done)
                self.assertEqual(reward.item(), expected_reward)
                self.assertEqual(env.history, [])
                torch.testing.assert_close(obs.as_tensor(), torch.zeros(417))

    def assert_step(self, action, expected_reward, expected_done):
        obs, reward, done = self.env.guess(action)
        torch.testing.assert_close(reward, torch.tensor(expected_reward, dtype=torch.float32))
        torch.testing.assert_close(done, torch.tensor(expected_done, dtype=torch.bool))
        return obs

    def test_wrong_guess_updates_all_five_features(self):
        obs = self.assert_step("crane", 0.25, False)
        self.assertEqual(obs.t.item(), 1)
        self.assertAlmostEqual(obs.as_tensor()[0].item(), 1 / 5)
        self.assertEqual(obs.C.nonzero().tolist(), [[4, 4]])
        self.assertEqual(obs.M.nonzero().tolist(), [[2, 0]])
        self.assertEqual(obs.I.nonzero().tolist(), [[0, 2], [1, 17], [3, 13]])
        expected = torch.zeros(26)
        expected[[0, 4]] = 1
        torch.testing.assert_close(obs.F, expected)
        self.assertEqual(tuple(self.env.history[-1]), ("crane", "BBMBG"))

    def test_tensor_action_can_win_on_first_turn(self):
        action = torch.tensor([0, 15, 15, 11, 4])
        self.assert_step(action, 2.0, True)
        self.assertEqual(tuple(self.env.history[-1]), ("apple", "GGGGG"))

    def test_out_of_vocabulary_actions_reward_only_new_discoveries(self):
        first = torch.tensor([0, 23, 23, 23, 15])
        second = torch.tensor([0, 15, 16, 4, 11])
        self.assert_step(first, 0.25, False)
        self.assertEqual(tuple(self.env.history[-1]), ("axxxp", "GBBBM"))
        self.assert_step(second, 0.25, False)
        self.assertEqual(tuple(self.env.history[-1]), ("apqel", "GGBMM"))
        self.assert_step(second, 0.0, False)
        self.assert_step("apple", 1.50, True)

    def test_relocated_yellow_only_earns_credit_when_resolved(self):
        self.assert_step("lxxxx", 0.05, False)
        self.assert_step("xlxxx", 0.0, False)
        self.assert_step("xxxlx", 0.15, False)

    def test_two_greens_found_separately_keep_other_yellow_credit(self):
        self.assert_step("lpxxx", 0.25, False)
        self.assert_step("xxpxx", 0.20, False)
        self.assert_step("apple", 1.55, True)

    def test_invalid_character_vectors_leave_board_unchanged(self):
        for ids in ([0, 1], [-1, 1, 2, 3, 4], [0, 1, 2, 3, 26]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.env.guess(torch.tensor(ids))
        self.assertEqual(self.env.history, [])
        self.assertEqual(self.env.state.t.item(), 0)

    def test_final_discovery_is_rewarded_before_auto_reset(self):
        env = Environment(WORDS, answers={"apple"})
        for _ in range(4):
            env.guess("zzzzz")
        obs, reward, done = env.guess("axxxp")
        self.assertTrue(done)
        self.assertEqual(reward.item(), -0.75)
        self.assertEqual(obs.t.item(), 0)
        _, reward, _ = env.guess("axxxp")
        self.assertEqual(reward.item(), 0.25)

    def test_fifth_wrong_guess_ends_episode_with_loss(self):
        self.assert_step("crane", 0.25, False)
        self.assert_step("sling", 0.05, False)
        self.assert_step("sandy", 0.0, False)
        self.assert_step("issue", 0.0, False)
        self.assert_step("alley", -0.85, True)
        self.assertEqual(len(self.env.history), 5)

    def test_correct_fifth_guess_still_wins(self):
        self.assert_step("crane", 0.25, False)
        self.assert_step("sling", 0.05, False)
        self.assert_step("sandy", 0.0, False)
        self.assert_step("issue", 0.0, False)
        self.assert_step("apple", 1.70, True)


if __name__ == "__main__":
    unittest.main()
