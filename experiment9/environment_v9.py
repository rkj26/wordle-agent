from typing import NamedTuple, Optional, Union

import torch as t
from torch import Tensor


class Observation(NamedTuple):
    """Float32 features. Matrix rows are positions and columns are A–Z."""

    t: Tensor  # (1,) Guesses used
    C: Tensor  # (5, 26) Correct letters at each position
    M: Tensor  # (5, 26) Misplaced letters at each position
    I: Tensor  # (5, 26) Grey feedback at each position
    F: Tensor  # (26,) Minimum confirmed count of each letter

    def as_tensor(self) -> Tensor:
        """Return 417 features per observation, normalizing only the turn and letter counts."""
        return t.cat(
            (
                self.t / Environment.MAX_TURNS,
                self.C.flatten(start_dim=-2),
                self.M.flatten(start_dim=-2),
                self.I.flatten(start_dim=-2),
                self.F / Environment.WORD_LENGTH,
            ),
            dim=-1,
        )

    def update(self, correct, misplaced, incorrect, frequency) -> None:
        self.t[0] += 1
        for i in correct:
            self.C[i, correct[i]] = 1
        for i in misplaced:
            self.M[i, misplaced[i]] = 1
        for i in incorrect:
            self.I[i, incorrect[i]] = 1
        for i in frequency:
            self.F[i] = max(self.F[i], frequency[i])




class Environment:
    MAX_TURNS = 5
    WORD_LENGTH = 5
    ALPHABET_SIZE = 26

    # EXPERIMENT 8 — Neither variant charges for breaking a green.
    # 8B pays up to 50% extra on new discoveries when known greens are retained.
    RETENTION_COEFFICIENTS = {"8a": 0.0, "8b": 0.5}
    ABSENT_LETTER_COST = 0.02
    REPEATED_YELLOW_COST = 0.02

    def __init__(
        self,
        vocabulary: set[str],
        correct_word: Optional[str] = None,
        seed: Optional[int] = None,
        *,
        auto_reset: bool = True,
        answers: Optional[set[str]] = None,
        # EXPERIMENT 9 — Use 8B by default for both actor variants.
        variant: str = "8b",
    ) -> None:
        self.variant = variant
        self.retention_coeff = self.RETENTION_COEFFICIENTS[variant]
        self.vocabulary = vocabulary
        self.words = tuple(sorted(vocabulary))  # Policy index to word
        self.answers = self.words if answers is None else tuple(sorted(vocabulary & answers))
        self.auto_reset = auto_reset
        self.history: list[tuple[str, str]] = []  # (guess, feedback) per turn
        self.rng = t.Generator()
        if seed is None:
            self.rng.seed()
        else:
            self.rng.manual_seed(seed)
        self.reset(correct_word)

    def reset(self, correct_word: Optional[str] = None) -> Observation:
        if correct_word is None:
            index = t.randint(len(self.answers), (), generator=self.rng).item()
        else:
            index = self.answers.index(correct_word)
        self.correct_word = self.answers[index]
        self.history.clear()
        shape = (self.WORD_LENGTH, self.ALPHABET_SIZE)
        self.state: Observation = Observation(
            t=t.zeros(1),
            C=t.zeros(shape),
            M=t.zeros(shape),
            I=t.zeros(shape),
            F=t.zeros(self.ALPHABET_SIZE),
        )

        return self.state

    def decode_action(self, action: Tensor) -> str:
        if action.ndim == 0:
            return self.words[action.item()]

        letters = action.tolist()
        return "".join(chr(ord("a") + i) for i in letters)

    def discovery_score(self, board=None) -> Tensor:
        if board is None:
            board = self.state
        greens_by_letter = board.C.sum(dim=0)
        greens = greens_by_letter.sum()
        unresolved = (board.F - greens_by_letter).clamp_min(0).sum()
        return 0.20 * greens + 0.05 * unresolved

    # EXPERIMENT 8 — Count greens on the board BEFORE applying the guess.
    # Only positions that were already green can count towards retention.
    def discovery_multiplier(self, correct: dict[int, int]) -> float:
        known = self.state.C.sum().item()
        if known == 0 or self.retention_coeff == 0:
            return 1.0
        kept = sum(self.state.C[pos, letter].item() for pos, letter in correct.items())
        return 1.0 + self.retention_coeff * (kept / known)

    def position_costs(self, word: str) -> list[float]:
        # A grey duplicate can coexist with a green or yellow copy, e.g. L in ALLEY vs APPLE.
        grey_letters = self.state.I.bool().any(dim=0)
        absent_letters = grey_letters & (self.state.F == 0)

        costs = [0.0] * self.WORD_LENGTH
        for position, letter in enumerate(word):
            index = ord(letter) - ord("a")
            # EXPERIMENT 8 — Grey and yellow costs still apply in every slot.
            if absent_letters[index]:
                costs[position] = self.ABSENT_LETTER_COST
            elif self.state.M[position, index]:
                costs[position] = self.REPEATED_YELLOW_COST
        return costs

    def violation_penalty(self, word: str) -> float:
        return sum(self.position_costs(word))

    # EXPERIMENT 6 — What would the other four letters earn without letter i?
    # No win/loss bonus, turn advancement or mutation of the real board.
    def other_letter_rewards(self, word: str) -> Tensor:
        costs = self.position_costs(word)
        previous_score = self.discovery_score()
        rewards = t.empty(self.WORD_LENGTH)
        for i in range(self.WORD_LENGTH):
            # Re-score the remaining letters so a duplicate can take the omitted match.
            C, M, I, F = self.find_relevant_encodings(word, omit=i)
            trial = Observation(*(field.clone() for field in self.state))
            trial.update(C, M, I, F)
            other_costs = sum(costs[:i]) + sum(costs[i + 1:])
            # EXPERIMENT 8 — Omitting a slot can change both discoveries and
            # retained greens. The number of known greens stays fixed.
            discovery = self.discovery_score(trial) - previous_score
            rewards[i] = discovery * self.discovery_multiplier(C) - other_costs
        return rewards

    def guess(self, word: Union[str, Tensor]) -> tuple[Observation, Tensor, Tensor]:
        if isinstance(word, Tensor):
            word = self.decode_action(word)

        # EXPERIMENT 5 — Compute the cost before update() mutates the board.
        penalty = self.violation_penalty(word)
        previous_score = self.discovery_score()
        C, M, I, F = self.find_relevant_encodings(word)
        multiplier = self.discovery_multiplier(C)
        self.state.update(C, M, I, F)
        self.update_history(word, C, M, I)

        # EXPERIMENT 8 — A repeated guess has zero discovery and earns no bonus.
        # Neither the clue penalties nor the terminal reward are multiplied.
        discovery = self.discovery_score() - previous_score
        reward = discovery * multiplier - penalty
        done = (self.state.t[0] >= self.MAX_TURNS) | (self.correct_word == word)

        if self.correct_word == word:
            reward += 1.0
        elif done:
            reward -= 1.0

        if done and self.auto_reset:
            self.reset()

        return self.state, reward, done

    def update_history(self, word, C, M, I) -> None:
        feedback = ['' for _ in range(len(word))]
        for x in C:
            feedback[x] = 'G'
        for x in M:
            feedback[x] = 'M'
        for x in I:
            feedback[x] = 'B'
        self.history.append([word, ''.join(feedback)])
        return

    def find_relevant_encodings(self, word, omit=None):
        correct = {}
        misplaced = {}
        incorrect = {}
        frequency = {}


        for c in word:
            frequency[ord(c) - ord('a')] = 0
        
        counter = {}
        for c in self.correct_word:
            if c not in counter:
                counter[c] = 0
            counter[c] += 1

        # EXPERIMENT 6 — The omitted slot is blank in all three feedback passes.
        positions = [(i, c) for i, c in enumerate(word) if i != omit]
        for i, c in positions:
            idx = ord(c) - ord('a')
            correct_idx = ord(self.correct_word[i]) - ord('a')
            if idx == correct_idx:
                counter[c] -= 1
                frequency[idx] += 1
                correct[i] = idx

        for i, c in positions:
            idx = ord(c) - ord('a')
            correct_idx = ord(self.correct_word[i]) - ord('a')
            if c in self.correct_word and i not in correct and counter[c] > 0:
                counter[c] -= 1
                frequency[idx] += 1
                misplaced[i] = idx

        for i, c in positions:
            idx = ord(c) - ord('a')
            if i not in misplaced and i not in correct:
                incorrect[i] = idx

        return correct, misplaced, incorrect, frequency


            

    def display(self) -> None:
        """Print the guesses and their feedback in turn order."""
        tiles = {"G": "🟩", "M": "🟨", "B": "⬛"}
        for word, feedback in self.history:
            print("  ".join(word.upper()))
            print(" ".join(tiles[mark] for mark in feedback))
