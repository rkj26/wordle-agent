import torch as t

from experiment9.environment_v9 import Environment as LetterEnvironment


class Environment(LetterEnvironment):
    # EXPERIMENT 10 — Every action is an index in the full sorted dictionary.
    # The training/held-out split limits answers only, never possible guesses.
    def decode_action(self, action: t.Tensor) -> str:
        if action.ndim != 0 or action.dtype != t.long:
            raise ValueError("Expected one integer dictionary index")
        index = action.item()
        if not 0 <= index < len(self.words):
            raise IndexError("Word index outside the dictionary")
        return self.words[index]

    def guess(self, word: str | t.Tensor):
        if isinstance(word, t.Tensor):
            word = self.decode_action(word)
        if word not in self.vocabulary:
            raise ValueError(f"{word!r} is outside the guess dictionary")
        return super().guess(word)
