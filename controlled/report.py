import csv
import json
from dataclasses import asdict
from pathlib import Path

from .design import PAIRS, POLICIES, PPO, REPEATS, STEPS, pools
from .evaluate import native

ROOT = Path(__file__).resolve().parents[1] / "runs" / "controlled_1000"
CHECKS = (100, 500, STEPS)


def manifest():
    vocabularies, training, test = pools()
    return dict(ppo=PPO, gamma=1, gae_lambda=1, optimizer="AdamW", epsilon=1e-5,
                weight_decay=0.01, schedule="linear to zero", actor_seed=42, critic_seed=43,
                sampling_seed=42, shuffle_seed="44 + zero-based iteration", environment_seeds=list(range(16)),
                checkpoints=list(CHECKS), policies={k: asdict(v) for k, v in POLICIES.items()},
                comparisons=[list(p) for p in PAIRS], repeats=[list(p) for p in REPEATS],
                small_vocabulary=sorted(vocabularies[20]), eight=sorted(training[8]),
                held_out=test, full_training=sorted(training[6806]))


def table(filename, rows, fields):
    path = ROOT / filename
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def compare(rows):
    lookup = {(r["policy"], r["decoder"], r["cohort"]): r for r in rows if r["iteration"] == STEPS}
    def difference(a, b, factor, title, da, db, cohort):
        before, after = lookup.get((a, da, cohort)), lookup.get((b, db, cohort))
        data = dict(change=title, factor=factor, before=a, after=b, before_decoder=da,
                    after_decoder=db, cohort=cohort, status="pending")
        if before and after:
            count = before["games"]
            if count != after["games"]:
                raise ValueError("Unmatched answer counts")
            delta = after["wins"] - before["wins"]
            data.update(status="complete", games=count, before_wins=before["wins"],
                        after_wins=after["wins"], delta_wins=delta, delta_pp=round(100*delta/count, 4))
        return data

    for a,b,factor,label,mode,cohort in PAIRS:
        da, db = (native(POLICIES[a]), native(POLICIES[b])) if mode == "native" else (mode, mode)
        yield difference(a,b,factor,label,da,db,cohort)
    for a,b in REPEATS:
        cohort = "original_four" if a == "2" else "held_out"
        yield difference(a,b,"repeat","Reproducibility check",native(POLICIES[a]),native(POLICIES[b]),cohort)
    for a in ("3", "9a", "9b", "10", "9b_joint", "terminal", "terminal_bias"):
        yield difference(a,a,"decoder","Apply dictionary at evaluation","free","dictionary","held_out")
    for a in ("9b","10","terminal_bias","3_dict_bias"):
        for mode in ("free","dictionary"):
            yield difference(a,a,"evaluation_bias","Apply green bias at evaluation",
                             mode+"_bias_off",mode,"held_out")


def notes(progress, rows, pairs):
    complete = [r for r in pairs if r["status"] == "complete"]
    done = sum(p["status"] == "finished" for p in progress)
    lines = ["# Wordle PPO at 1,000 iterations", "",
             f"{done} of {len(progress)} policies finished. {len(complete)} of {len(pairs)} comparisons ready.", "",
             "Every policy starts from fresh weights. Each sees 2,048,000 guesses and gets 32,000 optimiser updates. "
             "I score one greedy game per answer, with a five-guess limit. Only iteration 1,000 enters these notes.", "",
             "The first test changes how many words I can guess while keeping the same 16 training answers. "
             "The next changes how many answers I train on while keeping all 8,507 guesses. "
             "The original four are RIVER, SMILE, STONE and TIGER. In the all-20 control they are familiar answers. "
             "The original eight are the subset in the environment tests. The full split has 6,806 training and 1,701 held-out answers.", "",
             "I use the same decoder within a training comparison wherever possible. The word-ID and summed-letter heads both choose one legal word. "
             "The GRU mask operates on prefixes. Switching a decoder or bias at evaluation reuses the same weights. "
             "Each contrast is conditional on the other settings. One seed cannot tell us the variability across seeds.", ""]
    if complete:
        lines += ["## Paired results", ""]
        for r in complete:
            delta = r["delta_wins"]
            phrase = (f"{abs(delta)} more wins" if delta > 0 else
                      f"{abs(delta)} fewer wins" if delta < 0 else "the same win count")
            label = r["change"]
            if r["factor"] == "repeat":
                label += " (check both splits in the score file)"
            lines += [f"### {label} — {r['before']} → {r['after']}", "",
                      f"On {r['games']:,} answers ({r['cohort']}), {r['before']} with {r['before_decoder']} decoding solved "
                      f"{r['before_wins']:,}. {r['after']} with {r['after_decoder']} decoding solved {r['after_wins']:,}. "
                      f"That gives {phrase} ({r['delta_pp']:+.2f} percentage points).", ""]
    if done == len(progress):
        lines += ["## Reading the results", ""]
        for factor, title in [("constrained", "Dictionary training"), ("bias", "Green bias"),
                              ("marginal_credit", "Letter credit"), ("per_slot_clip", "Clipping")]:
            group = [r for r in complete if r["factor"] == factor and r["games"] == 1701]
            changes = []
            for r in group:
                sign = 1 if getattr(POLICIES[r["after"]], factor) else -1
                changes.append(sign * r["delta_pp"])
            if changes:
                lines += [f"{title} changed held-out win rate by {min(changes):+.2f} to {max(changes):+.2f} percentage points "
                          f"across {len(group)} matched pairs, measured with the feature enabled minus disabled.", ""]
    lines += ["[All observed scores](win_rates.csv) | [One-change comparisons](comparisons.csv) | [Progress](progress.csv) | [Settings](policies.csv)", ""]
    return "\n".join(lines)


def export():
    progress, scores = [], []
    for name in POLICIES:
        folder = ROOT / name
        status = json.loads((folder / "status.json").read_text())
        progress.append(status)
        for step in CHECKS:
            path = folder / f"scores_{step}.json"
            if path.exists() and (step != STEPS or status["status"] == "finished"):
                scores.extend(json.loads(path.read_text()))
    policies = [dict(policy=k, **asdict(v)) for k,v in POLICIES.items()]
    pairs = list(compare(scores))
    table("policies.csv", policies, list(policies[0]))
    table("progress.csv", progress, list(progress[0]))
    table("win_rates.csv", scores, "policy iteration decoder native cohort wins games win_percent guesses repeats valid".split())
    table("comparisons.csv", pairs, "change factor before after before_decoder after_decoder cohort status games before_wins after_wins delta_wins delta_pp".split())
    path = ROOT / "comparison_notes.md"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(notes(progress, scores, pairs))
    temporary.replace(path)
