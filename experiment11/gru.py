"""Experiment 4 side comparison. A prefix mask keeps every GRU guess valid."""

import torch as t
from torch.distributions import Categorical

from experiment4.agent_v4 import Actor


class MaskedGRU(Actor):
    def __init__(self, words):
        super().__init__()
        prefixes = {"": 0}
        for word in words:
            for length in range(1, 6):
                prefixes.setdefault(word[:length], len(prefixes))
        transitions = t.full((len(prefixes), 26), -1, dtype=t.long)
        for prefix, index in prefixes.items():
            if prefix:
                parent = prefixes[prefix[:-1]]
                letter = ord(prefix[-1]) - ord("a")
                transitions[parent, letter] = index
        self.register_buffer("transitions", transitions, persistent=False)

    @t.no_grad()
    def generate(self, obs, *, generator=None, greedy=False):
        hidden = self.encoder(obs).unsqueeze(0)
        node = t.zeros(obs.shape[:-1], dtype=t.long)
        token = t.full_like(node, self.SOS)
        letters, log_probs = [], []
        for _ in range(5):
            output, hidden = self.gru(self.embedding(token.unsqueeze(-1)), hidden)
            choices = self.transitions[node]
            logits = self.output(output.squeeze(-2)).masked_fill(choices < 0, -t.inf)
            dist = Categorical(logits=logits)
            if greedy:
                token = logits.argmax(-1)
            else:
                token = t.multinomial(dist.probs, 1, generator=generator).squeeze(-1)
            node = self.transitions[node, token]
            letters.append(token)
            log_probs.append(dist.log_prob(token))
        return t.stack(letters, -1), t.stack(log_probs, -1).sum(-1)

    def forward(self, obs, actions):
        # Replay exactly the same masks on the stored prefix during PPO.
        logits = super().forward(obs, actions)
        node = t.zeros(actions.shape[:-1], dtype=t.long)
        masks = []
        for token in actions.unbind(-1):
            masks.append(self.transitions[node] < 0)
            node = self.transitions[node, token]
        return logits.masked_fill(t.stack(masks, -2), -t.inf)
