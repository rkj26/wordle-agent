# Wordle Agent

A PPO agent that learns to play five-guess Wordle, built from scratch in PyTorch.

- [Read the post](https://www.rakshitjha.com/posts/training-an-rl-agent-to-work-on-wordle), or its Markdown source in [blogpost.md](blogpost.md)
- [Watch the agent play, or play yourself](https://www.rakshitjha.com/projects/wordle)

The best setting solves 1,250 of 1,701 held-out answers (73.49%) within five guesses. It trains on dictionary words with a bias towards known greens, then blocks repeated guesses at evaluation. Every comparison uses one training seed.

## Layout

| Path | Contents |
| --- | --- |
| `experiment1/` to `experiment11/` | One folder per experiment in the post |
| `feedback_probes/` | Board tests, learning curves and the 10,000-iteration runner |
| `controlled/` | Separate one-change-at-a-time reruns |
| `runs/` | Result tables |
| `blog-demo/` | The browser game |
| `output/wordle-latex/` | LaTeX source of the article and its figures |

Model checkpoints are not included. Scripts that evaluate saved weights, such as `experiment11/no_repeat.py`, need you to train the policy first.

## Run

With [uv](https://docs.astral.sh/uv/) installed, run these commands from the project root.

```sh
uv sync
uv run python -m experiment1.main
uv run python -m unittest experiment1.test_environment experiment10.test_dictionary_v10
```
