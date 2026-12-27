import unittest

if __package__:
    from .environment_v6 import Environment
    from .main_v6 import load_vocabulary
else:
    from environment_v6 import Environment
    from main_v6 import load_vocabulary


class VocabularyTests(unittest.TestCase):
    def test_split_is_reproducible_and_disjoint(self):
        vocabulary, training, evaluation = load_vocabulary()
        self.assertEqual((vocabulary, training, evaluation), load_vocabulary())
        self.assertEqual((len(vocabulary), len(training), len(evaluation)), (8507, 6806, 1701))
        self.assertTrue(training.isdisjoint(evaluation))
        self.assertEqual(training.union(evaluation), vocabulary)
        self.assertEqual(evaluation[:4], ["river", "smile", "stone", "tiger"])
        for word in vocabulary:
            self.assertRegex(word, "^[a-z]{5}$")

    def test_training_covers_all_held_out_letter_positions(self):
        _, training, evaluation = load_vocabulary()
        for i in range(Environment.WORD_LENGTH):
            train_letters = {word[i] for word in training}
            eval_letters = {word[i] for word in evaluation}
            self.assertTrue(eval_letters.issubset(train_letters))

    def test_auto_reset_draws_from_training_only(self):
        vocabulary, training, evaluation = load_vocabulary()
        env = Environment(vocabulary, seed=42, answers=training)
        for _ in range(100):
            self.assertIn(env.correct_word, training)
            env.guess(env.correct_word)
        self.assertTrue(set(evaluation).issubset(env.words))
