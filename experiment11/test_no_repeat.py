import unittest
import torch
from experiment11.no_repeat import mask_previous_guesses


# EXPERIMENT 11 — Check that the mask removes only repeated actions.
class NoRepeatTests(unittest.TestCase):
    def test_mask_renormalises_and_preserves_input(self):
        logits = torch.tensor([1., 4., 2., 3.])
        masked = mask_previous_guesses(logits, {1, 3})
        probabilities = masked.softmax(-1)
        self.assertEqual(probabilities[1].item(), 0.)
        self.assertEqual(probabilities[3].item(), 0.)
        self.assertAlmostEqual(probabilities.sum().item(), 1.)
        self.assertEqual(masked.argmax().item(), 2)
        torch.testing.assert_close(logits, torch.tensor([1., 4., 2., 3.]))
        torch.testing.assert_close(probabilities[[0, 2]], logits[[0, 2]].softmax(-1))

    def test_empty_history_preserves_policy(self):
        logits = torch.tensor([1., 2., 3.])
        torch.testing.assert_close(mask_previous_guesses(logits, set()), logits)
# END EXPERIMENT 11


if __name__ == '__main__':
    unittest.main()
