# Wordle Champion

A browser game with the saved Experiment 10 policy. Open `wordle-game.html` directly, or serve this folder and open `index.html`. The game has no runtime libraries, external requests or server inference.

## Controls

- Watch the agent with Next guess or Auto play.
- Select a completed row to inspect the probabilities before that turn.
- Select Play yourself to enter guesses with the input or on-screen keyboard.
- Show agent suggestions for hints on your own board.
- New game selects one of the 1,701 held-out answers.
- Try the STONE example replays the article's example through live inference.

Each game allows five guesses. The dictionary contains 8,507 words, including uncommon ones. Feedback allocates duplicate letters after exact matches. The agent picks the word with the highest probability. Those probabilities describe its policy, not its belief about the answer.

## Add it to a blog

Upload `wordle-game.html` to your blog's static assets. Embed the hosted file with an iframe. Replace the example path with its actual URL.

```html
<iframe
  src="/assets/wordle-game.html"
  title="A trained PPO agent playing Wordle"
  style="width:100%; height:1100px; border:0; border-radius:16px"
  loading="lazy"
></iframe>
```

The layout switches to one column on mobile. The iframe can scroll if its contents exceed the chosen height. A link to the HTML also works if the blog does not allow iframes. This package has not been published to a site.

## Model and validation

The demo uses `feedback_probes/checkpoints/actor_v10_long_1000.pt`, with the +3 green bias and dictionary decoding. This is the 70.31% held-out win-rate policy in the article. It is not the terminal-reward ablation. Training code and checkpoints are unchanged.

`export_model.py` exports the weights as base64 float32 data and creates PyTorch reference games. `engine.js` implements the observation encoding and the three linear layers in JavaScript. The policy only receives the public observation. The local game engine holds the answer to compute feedback.

From the project root, rebuild after a source change with the following command.

```sh
python3 blog-demo/build.py
```

To regenerate the model export, use the project's PyTorch environment.

```sh
.venv/bin/python -m blog-demo.export_model
node blog-demo/test_engine.cjs
python3 blog-demo/build.py
```

The parity suite checks 107 complete games, including all top-eight word rankings, probabilities, observations and tile feedback at each turn. It also checks three duplicate-letter examples. Floating-point arithmetic differs slightly between PyTorch and JavaScript. The accepted probability error is 0.00002.

## Experiment 11

The optional Avoid repeat guesses switch masks previous words before softmax. It restarts the same answer and applies only to the agent and hints. Human guesses remain unrestricted within the dictionary. The original Experiment 10 rule is the default.

On the same 1,701 held-out answers, the mask increased wins from 1,196 (70.31%) to 1,250 (73.49%). Repeated guesses decreased from 90 to zero. These are fixed-weight evaluation results, without retraining. The source changes are marked with EXPERIMENT 11 comments.

The browser test also checks all 1,701 masked games against PyTorch. There are 1,811 checks in total. Regenerate the masked reference data with `python -m experiment11.no_repeat` from the project root, then copy `experiment11/no_repeat_games.csv` into this directory.
