from dataclasses import dataclass, replace
from functools import lru_cache

import torch

from experiment1 import main as word_ids
from experiment3 import main_v3 as joint
from experiment4 import main_v4 as recurrent
from experiment9 import main_v9 as letters
from experiment10 import main_v10 as dictionary
from experiment11.credit import PrefixAgent, PrefixTrainer
from experiment11.gru import MaskedGRU
from experiment11.variants import JointLetters

STEPS = 1000
PPO = dict(num_iterations=STEPS, timesteps=128, batch_size=256, ppo_epochs=4,
           lr=0.0003, clip_coeff=0.2, v_coeff=0.5, e_coeff=0.002)
EIGHT = set("apple alley crane eerie issue sands sandy sling".split())
FOUR = "river smile stone tiger".split()
SIXTEEN = EIGHT | set("bread cloud flame grape house lemon light plant".split())
TWENTY = SIXTEEN | set(FOUR)


@dataclass(frozen=True)
class Policy:
    guesses: int = 20
    answers: int = 16
    actor: str = "word_id"
    constrained: bool = True
    discovery: bool = False
    absent: bool = False
    yellow: bool = False
    green_cost: str = "none"
    retention: bool = False
    per_slot_clip: bool = False
    marginal_credit: bool = False
    bias: int = 0


POLICIES = {"1_small": Policy()}
PAIRS = []


def pair(a, b, label, mode="native", cohort="held_out"):
    left, right = POLICIES[a], POLICIES[b]
    changes = [key for key in vars(left) if getattr(left, key) != getattr(right, key)]
    if len(changes) != 1:
        raise ValueError((a, b, changes))
    PAIRS.append((a, b, changes[0], label, mode, cohort))


def arm(name, parent, label, *, mode="native", cohort="held_out", **changes):
    POLICIES[name] = replace(POLICIES[parent], **changes)
    pair(parent, name, label, mode, cohort)


# Hold the original answers fixed first. Both wide heads can then play all 1,701 tests.
arm("1_wide", "1_small", "Expand legal guesses from 20 to 8,507", guesses=8507, cohort="original_four")
arm("1_expanded", "1_wide", "Expand training answers from 16 to 6,806", answers=6806)
arm("terminal", "1_expanded", "Replace word IDs with summed letter scores", actor="letters")
arm("free_terminal", "terminal", "Allow arbitrary letters during training", constrained=False, mode="dictionary")
arm("3", "free_terminal", "Pay for new discoveries", discovery=True)
arm("3_dict", "3", "Require dictionary words in training", constrained=True, mode="dictionary")
arm("terminal_bias", "terminal", "Add green bias to terminal reward", bias=3)
arm("3_dict_bias", "3_dict", "Add green bias to discovery reward", bias=3)
pair("terminal", "3_dict", "Add discovery reward with legal guesses")
pair("terminal_bias", "3_dict_bias", "Add discovery reward with green bias")

# Each PPO change and each penalty gets its own control.
for suffix, parent, decoder in [("", "3", "free"), ("_dict", "3_dict", "dictionary")]:
    def add(name, base, label, **changes):
        arm(name + suffix, base + suffix, label, mode=decoder, **changes)

    add("absent", "3", "Charge 0.02 for absent letters", absent=True)
    add("yellow", "absent", "Charge 0.02 for misplaced letters repeated in place", yellow=True)
    add("5", "yellow", "Charge 0.05 for breaking a green", green_cost="small")
    add("5_clip", "5", "Clip each position separately", per_slot_clip=True)
    add("6", "5_clip", "Subtract other letters’ immediate rewards", marginal_credit=True)
    add("7b", "6", "Raise the fixed green penalty to 0.125", green_cost="large")
    add("7a", "7b", "Increase the penalty over turns at fixed mean", green_cost="rising")
    add("8a", "6", "Remove the green penalty", green_cost="none")
    add("8b", "8a", "Reward discoveries while keeping greens", retention=True)
    if suffix:
        arm("10_credit", "8b_dict", "Add green bias under marginal credit", bias=3)
        arm("10_prefix", "10_credit", "Share credit under conditional clipping", marginal_credit=False)
        arm("10", "10_prefix", "Use one joint ratio for dictionary words", per_slot_clip=False)
        arm("10_no_bias", "10", "Remove green bias during training and play", bias=0)
        pair("yellow_dict", "10_no_bias", "Add retention bonus under joint clipping")
    else:
        POLICIES["9a"] = POLICIES["8b"]
        arm("9b", "9a", "Add green bias under marginal credit", bias=3)
        arm("9b_shared", "9b", "Share credit under per-letter clipping", marginal_credit=False)
        arm("9b_joint", "9b_shared", "Use one joint ratio for free letters", per_slot_clip=False)
        arm("8b_joint", "yellow", "Add retention bonus under joint clipping", retention=True)
        pair("8b_joint", "9b_joint", "Add green bias under joint clipping")

for left, right in [("5","5_dict"), ("6","6_dict"), ("7a","7a_dict"), ("7b","7b_dict"),
                    ("8a","8a_dict"), ("8b","8b_dict"), ("9b","10_credit"),
                    ("9b_shared","10_prefix"), ("9b_joint","10"), ("8b_joint","10_no_bias")]:
    pair(left, right, "Require dictionary words in training", mode="dictionary")

arm("4", "3", "Replace the independent actor with a GRU", actor="gru")
arm("4_dict", "4", "Mask invalid prefixes during training", constrained=True, mode="prefix")
arm("2_small", "3", "Restrict training answers to the original 16", answers=16, cohort="original_four")
# The free actor never uses its word list to choose a guess. Use 20 entries for the original run.
POLICIES["2"] = replace(POLICIES["2_small"], guesses=20)
arm("1_all20", "1_small", "Allow the four test words as training answers", answers=20, cohort="original_four")
arm("1_eight_wide", "1_all20", "Restrict answers to the eight-word subset", answers=8, cohort="original_eight")
arm("1_eight", "1_eight_wide", "Restrict legal guesses to eight words", guesses=8, cohort="original_eight")
# Repeat identical configurations from scratch as reproducibility checks.
POLICIES["2_expanded"] = POLICIES["3"]
REPEATS = [("2_expanded", "3"), ("8b", "9a"), ("2", "2_small")]


@lru_cache
def pools():
    vocab, training, test = letters.load_vocabulary()
    assert len(vocab) == 8507 and len(training) == 6806 and len(test) == 1701
    assert SIXTEEN <= training and set(FOUR) <= set(test) and not training.intersection(test)
    return {8: EIGHT, 20: TWENTY, 8507: vocab}, {8: EIGHT, 16: SIXTEEN, 20: TWENTY, 6806: training}, test


class Board(letters.Environment):
    schedules = {"none": (0,)*5, "small": (0,)+(.05,)*4,
                 "large": (0,)+(.125,)*4, "rising": (0,.05,.10,.15,.20)}

    def __init__(self, vocabulary, *, variant, **kwargs):
        super().__init__(vocabulary, variant="8b" if variant.retention else "8a", **kwargs)
        self.variant = variant
        self.ABSENT_LETTER_COST = .02 if variant.absent else 0.
        self.REPEATED_YELLOW_COST = .02 if variant.yellow else 0.

    def discovery_score(self, board=None):
        if not self.variant.discovery:
            return torch.tensor(0.)
        return super().discovery_score(board)

    def position_costs(self, word):
        if not self.variant.absent:
            return [0.] * 5
        costs = super().position_costs(word)
        if self.variant.green_cost != "none":
            price = self.schedules[self.variant.green_cost][int(self.state.t.item())]
            known = self.state.C.bool().any(dim=1)
            for i, c in enumerate(word):
                if known[i] and not self.state.C[i, ord(c)-97]:
                    costs[i] = price
        return costs

    def other_letter_rewards(self, word):
        if not self.variant.marginal_credit:
            return torch.zeros(5)
        return super().other_letter_rewards(word)


def build(name):
    cfg = POLICIES[name]
    vocabularies, pools_by_size, held = pools()
    vocab, train = vocabularies[cfg.guesses], pools_by_size[cfg.answers]
    assert train <= vocab
    splits = {"training": sorted(train)}
    if cfg.guesses == 8507:
        splits["held_out"] = held
    elif cfg.answers == 16:
        splits["held_out"] = FOUR
    envs = [Board(vocab, variant=cfg, answers=train, seed=i) for i in range(16)]
    torch.manual_seed(42)
    if cfg.actor == "word_id":
        agent, trainer = word_ids.Agent(envs), word_ids.Trainer
    elif cfg.actor == "gru":
        agent, trainer = recurrent.Agent(envs), recurrent.Trainer
        if cfg.constrained:
            masked = MaskedGRU(envs[0].words)
            masked.load_state_dict(agent.actor.state_dict())
            agent.actor = masked
    elif cfg.constrained and cfg.per_slot_clip:
        agent = PrefixAgent(envs, cfg.bias, letter_credit=cfg.marginal_credit)
        trainer = PrefixTrainer
    elif cfg.constrained:
        agent, trainer = dictionary.Agent(envs, green_bias=cfg.bias), dictionary.Trainer
    elif cfg.per_slot_clip:
        agent, trainer = letters.Agent(envs, green_bias=cfg.bias), letters.Trainer
    else:
        agent, trainer = JointLetters(envs, green_bias=cfg.bias), joint.Trainer

    # Actor widths consume different numbers of draws. Initialise every critic independently.
    torch.manual_seed(43)
    agent.critic = type(agent.critic)()
    agent.rng.manual_seed(42)
    torch.manual_seed(44)
    return trainer(agent=agent, eval_words=sorted(vocab), **PPO), splits


def update(trainer, step):
    agent = trainer.agent
    agent.record_buffer(trainer.timesteps)
    # Action sampling consumes different numbers of draws for different actors.
    # Give all policies the same minibatch indices at a given iteration.
    sampler = agent.rng
    agent.rng = torch.Generator().manual_seed(44 + step - 1)
    try:
        for _ in range(trainer.ppo_epochs):
            for batch in agent.get_minibatches(trainer.batch_size):
                trainer.optimiser.zero_grad()
                objective = trainer.compute_objective(batch)
                if not torch.isfinite(objective):
                    raise FloatingPointError(f"Invalid objective at iteration {step}")
                objective.backward()
                trainer.optimiser.step()
    finally:
        agent.rng = sampler
    trainer.scheduler.step()
