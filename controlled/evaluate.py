
import torch

from experiment9.agent_v9 import Actor as LetterActor
from experiment10.agent_v10 import Actor as DictionaryActor
from experiment11.gru import MaskedGRU
from .design import Board, EIGHT, FOUR, POLICIES, SIXTEEN


def native(cfg):
    if cfg.actor == "word_id":
        return "word_id"
    if not cfg.constrained:
        return "free"
    return "prefix" if cfg.actor == "gru" else "dictionary"


def decoders(cfg, words, actor):
    yield native(cfg), actor
    if cfg.actor == "word_id":
        return
    if cfg.actor == "gru":
        if not cfg.constrained:
            masked = MaskedGRU(words)
            masked.load_state_dict(actor.state_dict())
            yield "prefix", masked
        return
    for bias in sorted({cfg.bias, 0}):
        suffix = "" if bias == cfg.bias else "_bias_off"
        for mode in ("free", "dictionary"):
            if not suffix and mode == native(cfg):
                continue
            other = LetterActor(bias) if mode == "free" else DictionaryActor(words, bias)
            other.load_state_dict(actor.state_dict())
            yield mode + suffix, other


def play(actor, answers, board):
    results = {}
    for start in range(0, len(answers), 128):
        batch = answers[start:start+128]
        # Reuse board objects across turns. All guesses use the same feedback rules.
        live = [(answer, env, set()) for answer, env in zip(batch, board)]
        for answer, env, _ in live:
            env.reset(answer)
        for turn in range(1, 6):
            if not live:
                break
            states = torch.stack([env.state.as_tensor() for _, env, _ in live])
            if hasattr(actor, "generate"):
                actions, _ = actor.generate(states, greedy=True)
            else:
                actions = actor(states).argmax(-1)
            remaining = []
            for (answer, env, seen), action in zip(live, actions, strict=True):
                word = env.decode_action(action)
                _, _, done = env.guess(word)
                result = results.setdefault(answer, [0, 0, 0, 0])
                result[1] += 1
                result[2] += int(word in seen)
                result[3] += int(word in env.vocabulary)
                seen.add(word)
                if done:
                    result[0] = int(word == answer)
                else:
                    remaining.append((answer, env, seen))
            live = remaining
    return results


@torch.inference_mode()
def evaluate(trainer, splits, name, step):
    cfg = POLICIES[name]
    ref = trainer.agent.envs[0]
    answers = [word for group in splits.values() for word in group]
    if len(answers) != len(set(answers)):
        raise ValueError("Answer splits overlap")
    subsets = dict(splits)
    for key, words in [("original_four", FOUR), ("original_eight", EIGHT), ("original_16", SIXTEEN)]:
        if set(words).issubset(answers):
            subsets[key] = sorted(words)

    # Rewards never enter evaluation. Score by exact answer and record actual guesses.
    boards = [Board(ref.vocabulary, variant=POLICIES["free_terminal"], seed=0, auto_reset=False)
              for _ in range(min(128, len(answers)))]
    rows = []
    with torch.random.fork_rng(devices=[]):
        for mode, actor in decoders(cfg, ref.words, trainer.agent.actor):
            results = play(actor, answers, boards)
            if set(results) != set(answers):
                raise ValueError("Incomplete evaluation")
            for cohort, words in subsets.items():
                wins, guesses, repeats, valid = map(sum, zip(*(results[w] for w in words)))
                if not mode.startswith("free") and valid != guesses:
                    raise ValueError("Invalid constrained guess")
                rows.append(dict(policy=name, iteration=step, decoder=mode,
                                 native=mode == native(cfg), cohort=cohort,
                                 wins=wins, games=len(words), win_percent=round(100*wins/len(words), 6),
                                 guesses=guesses, repeats=repeats, valid=valid))
    return rows
