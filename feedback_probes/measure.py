"""Run with python -m feedback_probes.measure after saving actors 3 through 10."""
import csv
import random
from pathlib import Path
from string import ascii_lowercase

import torch as t

from experiment3.main_v3 import Environment, load_vocabulary
from experiment4.main_v4 import load_vocabulary as load_v4
from experiment5.main_v5 import load_vocabulary as load_v5
from experiment6.main_v6 import load_vocabulary as load_v6
from experiment7.main_v7 import load_vocabulary as load_v7
from experiment8.main_v8 import load_vocabulary as load_v8
from experiment9.main_v9 import load_vocabulary as load_v9
from feedback_probes.policies import DICTIONARY_MODES, ITERATIONS, LONG_MODES, MODES, load_actor
from feedback_probes.dictionary import word_marginals

ROOT = Path(__file__).parent
CONTEXTS = 128
SAMPLES = 512
A, Q, U = 0, 16, 20


def make_boards():
    vocabulary, training, evaluation = load_vocabulary()
    # EXPERIMENT 9 — All policies use the same answer split and probe boards.
    for split in (load_v4, load_v5, load_v6, load_v7, load_v8, load_v9):
        assert (vocabulary, training, evaluation) == split()
    env = Environment(vocabulary, seed=42, auto_reset=False)
    rng = random.Random(73)
    later_rng = random.Random(74)
    states = {}

    def add(name, answer, guesses, feedback):
        assert answer in training
        obs = env.reset(answer)
        for guess, marks in zip(guesses, feedback, strict=True):
            obs, _, done = env.guess(guess)
            assert not done
            if marks is not None:
                assert env.history[-1][1] == marks
        states.setdefault(name, []).append(obs.as_tensor())

    # Each guess has four shared grey fillers. The control leaves A, Q and U untested.
    pool = sorted(training)
    fillers = [c for c in ascii_lowercase if c not in 'aqu']
    for _ in range(CONTEXTS):
        tail = rng.sample(fillers, 4)
        suffix = ''.join(tail)
        answers = [w for w in pool if set(w).isdisjoint(tail)]
        substitute = rng.choice(sorted({w[0] for w in answers} & set(fillers)))
        neutral = later_rng.choice([w for w in answers if substitute not in w and 'a' not in w and 'q' not in w])
        green_a = next(w for w in answers if w.startswith('a'))
        yellow_a = next(w for w in answers if 'a' in w[1:] and w[0] != 'a')
        green_q = next(w for w in answers if w.startswith('q'))
        control = next(w for w in answers if w.startswith(substitute))
        add('neutral', neutral, [substitute + suffix], ['BBBBB'])
        add('grey_a', neutral, ['a' + suffix], ['BBBBB'])
        add('green_a', green_a, ['a' + suffix], ['GBBBB'])
        add('yellow_a', yellow_a, ['a' + suffix], ['MBBBB'])
        add('green_q', green_q, ['q' + suffix], ['GBBBB'])
        add('other_green', control, [substitute + suffix], ['GBBBB'])

        # On the last turn there is no benefit to gathering information for a later guess.
        choices = sorted(set(ascii_lowercase) - {'a', substitute})
        shared = []
        while len(shared) < 3:
            guess = ''.join(later_rng.choices(choices, k=5))
            if guess != neutral:
                shared.append(guess)
        for label, letter in [('last_neutral', substitute), ('last_grey_a', 'a')]:
            add(label, neutral, [letter + suffix] + shared, ['BBBBB', None, None, None])

        # BANAL has two As. Identical grids and turn number, different confirmed counts.
        left, x, y, z, right = rng.sample(sorted(set(ascii_lowercase) - set('banal')), 5)
        middle = x + y + z
        add('one_a', 'banal', ['a'+middle+right, left+middle+'a'], ['MBBBB', 'BBBBM'])
        add('two_a', 'banal', ['a'+middle+'a', left+middle+right], ['MBBBM', 'BBBBB'])

    boards = {name: t.stack(rows) for name, rows in states.items()}
    for prefix in ('', 'last_'):
        changed = boards[prefix+'grey_a'] != boards[prefix+'neutral']
        assert (changed.sum(dim=1) == 2).all()
    diff = boards['two_a'] - boards['one_a']
    assert t.count_nonzero(diff) == CONTEXTS
    t.testing.assert_close(diff[:, -26], t.full((CONTEXTS,), 0.2))
    boards['empty'] = t.zeros(1, 417)
    return boards


def gru_marginals(actor, obs):
    # Enumerate all 26 possible first letters for exact slot-two probabilities.
    n = len(obs)
    initial = actor.encoder(obs).unsqueeze(0)
    start = t.full((n, 1), actor.SOS, dtype=t.long)
    first, memory = actor.gru(actor.embedding(start), initial)
    p1 = actor.output(first[:, 0]).softmax(-1)
    tokens = t.arange(26).repeat(n).view(-1, 1)
    second, _ = actor.gru(actor.embedding(tokens), memory.repeat_interleave(26, dim=1))
    conditional = actor.output(second[:, 0]).softmax(-1).view(n, 26, 26)
    p2 = (conditional * p1.unsqueeze(-1)).sum(1)
    a_probs = [p1[:, A], p2[:, A]]
    any_a = p1[:, A] + (p1[:, 1:] * conditional[:, 1:, A]).sum(1)

    # Average conditional probabilities over sampled prefixes for positions 3-5.
    # Use the same random uniforms for each matched condition.
    samples = SAMPLES if n > 1 else SAMPLES * CONTEXTS
    rng = t.Generator().manual_seed(1729)
    later = []
    for start in range(0, n * samples, 1024):
        rows = t.arange(start, min(start+1024, n*samples)) // samples
        hidden = memory[:, rows].contiguous()
        probs = p1[rows]
        no_a = t.ones(len(rows), dtype=t.bool)
        stats = []
        for position in range(1, 5):
            draw = t.rand(len(rows), 1, generator=rng)
            token = (probs.cumsum(-1) < draw).sum(-1).clamp_max(25)
            no_a &= token != A
            output, hidden = actor.gru(actor.embedding(token[:, None]), hidden)
            probs = actor.output(output[:, 0]).softmax(-1)
            if position >= 2:
                stats.extend([probs[:, A], no_a * probs[:, A]])
        later.append(t.stack(stats, -1))
    means = t.cat(later).view(n, samples, 6).mean(1)
    a_probs.extend(means[:, ::2].unbind(1))
    any_a += means[:, 1::2].sum(1)
    return t.stack(a_probs, 1), any_a, p2[:, U], conditional[:, Q, U]


@t.inference_mode()
def measure(version, iteration, boards):
    actor = load_actor(version, iteration)
    for name, obs in boards.items():
        # EXPERIMENT 10 — A whole-word categorical couples the five positions.
        if version == "10" or version in DICTIONARY_MODES:
            probs, anywhere, greedy, u_after_q = word_marginals(actor, obs)
            a = probs[:, :, A]
            any_a = anywhere[:, A]
            u = probs[:, 1, U]
        elif version != 4:
            probs = actor(obs).softmax(-1)
            a = probs[:, :, A]
            any_a = 1 - (1 - a).prod(-1)
            u = u_after_q = probs[:, 1, U]
            greedy = probs.argmax(-1)
        else:
            a, any_a, u, u_after_q = gru_marginals(actor, obs)
            greedy, _ = actor.generate(obs, greedy=True)
        metrics = dict(zip(['a1','a2','a3','a4','a5'],a.unbind(1)))
        metrics.update(any_a=any_a, mean_a_2_5=a[:, 1:].mean(1), mean_a_2_4=a[:, 1:4].mean(1),
                       u2=u, u2_if_play_q=u_after_q, greedy_any_a=(greedy == A).any(1).float())
        row = dict(experiment=version, iteration=iteration, board=name)
        row.update({key: value.mean().item() for key, value in metrics.items()})
        print(version, iteration, name, ' '.join(f'{key}={row[key]*100:.3f}%' for key in
              ('a1','mean_a_2_5','any_a','mean_a_2_4','u2','u2_if_play_q')), flush=True)
        yield row


if __name__ == '__main__':
    t.set_num_threads(1)
    boards = make_boards()
    rows = []
    for version in (3, 4, 5, 6, "7a", "7b", "8a", "8b", *MODES, "10", *DICTIONARY_MODES):
        for iteration in (ITERATIONS if version in LONG_MODES else (0, 100)):
            rows.extend(measure(version, iteration, boards))
    with (ROOT / 'results.csv').open('w', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
