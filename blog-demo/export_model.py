"""Export the saved Experiment 10 actor and independent parity fixtures."""
import base64
import json
from pathlib import Path
import torch
from feedback_probes.policies import load_actor
from experiment10.main_v10 import load_vocabulary
from experiment10.environment_v10 import Environment

ROOT = Path(__file__).resolve().parent

def main():
    torch.set_num_threads(1)
    actor = load_actor("10_long", 1000)
    vocabulary, training, held_out = load_vocabulary()
    payload = {
        "name": "Experiment 10", "iterations": 1000, "greenBias": 3,
        "checkpoint": "feedback_probes/checkpoints/actor_v10_long_1000.pt",
        "words": sorted(vocabulary), "answers": sorted(held_out),
        "heldOutWins": 1196, "heldOutGames": 1701,
        "layers": [],
    }
    for index in (0, 2, 4):
        layer = actor.model[index]
        payload["layers"].append({
            "inputs": layer.in_features, "outputs": layer.out_features,
            "weight": base64.b64encode(layer.weight.detach().numpy().astype("<f4").tobytes()).decode(),
            "bias": base64.b64encode(layer.bias.detach().numpy().astype("<f4").tobytes()).decode(),
        })
    (ROOT / "model.js").write_text("window.WORDLE_MODEL=" + json.dumps(payload, separators=(",", ":")) + ";\n")
    fixtures = []
    answers = list(dict.fromkeys(["stone", "river", "tiger", "smile", "apple", "alley"] + sorted(held_out)[::17]))
    with torch.no_grad():
        for answer in answers:
            env = Environment(vocabulary, correct_word=answer, auto_reset=False)
            game = {"answer": answer, "turns": []}
            for _ in range(5):
                observation = env.state.as_tensor().clone()
                probabilities = actor(observation).softmax(-1)
                action = probabilities.argmax()
                indices = probabilities.argsort(descending=True)[:8]
                word = env.words[action.item()]
                _, _, done = env.guess(action)
                game["turns"].append({"observation": observation.tolist(), "word": word,
                    "feedback": env.history[-1][1],
                    "top": [[env.words[i], probabilities[i].item()] for i in indices.tolist()]})
                if done:
                    break
            fixtures.append(game)
    (ROOT / "fixtures.json").write_text(json.dumps(fixtures))
    print(f"Exported {len(vocabulary)} words, {len(held_out)} answers and {len(fixtures)} parity games.")

if __name__ == "__main__":
    main()
