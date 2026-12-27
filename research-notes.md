# Building a PPO agent for Wordle from scratch

I wanted to understand Proximal Policy Optimisation (PPO) well enough to build the whole training loop myself. Wordle seemed like a good place to start. I could play a game by hand, inspect exactly what the agent saw after each guess, and check whether the reward made sense.

My first design question was about the action. When I type **TIGER**, am I choosing one word or five letters? Either way, the environment gives me feedback exactly once. I started with one action ID per word. That let me focus on how to collect experience, estimate the value of a guess, and decide when to update the networks.

## What does the agent know before a guess?

In my [environment](experiment1/environment.py), the player gets five guesses. A win earns +1, a loss earns −1, and every intermediate guess earns 0. The agent gets no extra reward for solving a puzzle early. The environment knows the answer. The agent sees only the clues it has earned.

I wanted the agent to remember what it had learned across turns. If three different guesses rule out three letters at position one, a single slot for that position won't do. So I gave each position a slot for every letter.

| What the agent sees | Features |
|---|---:|
| Guesses used, divided by five | 1 |
| Green feedback by position and letter | 5 × 26 |
| Yellow feedback by position and letter | 5 × 26 |
| Grey feedback by position and letter | 5 × 26 |
| Minimum confirmed count of each letter, divided by five | 26 |
| **Total** | **417** |

Repeated letters made this interesting. Guess **ALLEY** against **APPLE** and the first L is yellow while the second L is grey. The pair tells me there's exactly one L. My count vector records a lower bound of one, and the positional grids keep both pieces of feedback.

Flattening these grids preserves position. A green E in slot five always lands at a different input index from a green E in slot one. A fully connected layer can use both clues in the same calculation.

## Two networks read the same board

I gave the [agent](experiment1/agent.py) an actor and a critic with separate weights. Both take the same 417 numbers as input. Each has two hidden layers of 256 units with Tanh activations.

| Network | Output for one board | How I use it |
|---|---|---|
| Actor | One logit per legal word | Sample a guess during training or take the highest-scoring word during evaluation |
| Critic | One scalar, $V(s_t)$ | Estimate the expected return from this board under the current policy |

With 20 words, the actor produces 20 logits. I turn them into a categorical distribution and sample one integer. Every environment uses the same sorted vocabulary, so a given integer always plays the same word.

The reward scheme makes the critic especially easy to interpret. With no discounting, the final return is either +1 or −1. If the agent wins 75% of games from a particular board, the expected return there is $0.75(1) + 0.25(-1) = 0.5$.

## Where a guess goes in the rollout buffer

At step $t$, I save the board $s_t$, sample $a_t$, and record the log probability of that exact guess and the critic's estimate. Playing the guess gives me reward $r_t$, a flag $d_{t+1}$ telling me whether the game ended, and the next observation.

The part that tripped me up was the last step of a rollout. Suppose I collect 128 guesses and the last one happens to be turn two of a game. I still need an estimate of how that game will end. I already have the next board, so I can ask the critic to value it without sampling a 129th guess.

If guess 128 ended the game, my training environment has already reset. The next board belongs to a different puzzle. The done flag prevents its value from leaking back into the game I just finished.

I use that same flag in Generalised Advantage Estimation (GAE). Working backwards through each environment's rollout, I compute

$$
\delta_t = r_t + \gamma(1-d_{t+1})V(s_{t+1}) - V(s_t)
$$

$$
\hat A_t = \delta_t + \gamma\lambda(1-d_{t+1})\hat A_{t+1}.
$$

I set the advantage beyond the rollout to zero. I also compute the critic's return target backwards, using the last board's value when the game is unfinished. In these runs, $\gamma = \lambda = 1$, so the advantage is the return target minus the old value estimate.

## When do I update the weights?

This was the distinction I kept getting tangled up in while writing the [trainer](experiment1/trainer.py).

| Loop | What happens | Count per training iteration |
|---|---|---:|
| Rollout collection | Collect 128 guesses from each of 16 environments | 2,048 transitions |
| PPO epoch | Shuffle the same transitions and visit each once | 4 passes |
| Minibatch | Average the objective over 256 transitions, backpropagate, and update both networks | 32 updates |

I need the steps in order while computing advantages and returns. Once those targets are attached to each guess, I can mix rows from different games and environments. The old log probabilities, advantages, and return targets stay fixed across all four passes.

To see why I saved the old log probability, suppose the agent played TIGER with probability 0.10. A few updates later, the actor gives TIGER probability 0.15 on that same board. PPO compares the two policies on the **same recorded guess**. The ratio is $0.15 / 0.10 = 1.5$.

For a positive advantage, clipping at 1.2 limits how much credit the objective gives that increase. For a negative advantage, the other side of the clip matters. I take the smaller of the two terms for each row before averaging.

$$
\rho_t = \exp\big(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\mathrm{old}}(a_t \mid s_t)\big)
$$

$$
J = \operatorname{mean}_t\left[
\min\big(\rho_t \hat A_t,\ \operatorname{clip}(\rho_t, 0.8, 1.2)\hat A_t\big)
+ 0.01 H(\pi_\theta(\cdot \mid s_t))
- 0.5\big(V(s_t)-R_t\big)^2
\right].
$$

The entropy term rewards keeping some uncertainty in the policy. The squared error trains the critic towards its return target $R_t$. I use AdamW in maximisation mode, so the value error enters with a minus sign.

After the fourth pass I step the learning-rate scheduler and replace the buffer with fresh experience. Over 20 iterations, that works out to 40,960 guesses and 640 optimiser updates.

## The first two runs

I started with eight words, then expanded to twenty. In both runs, every legal guess could also be the answer. I used a separate evaluation environment and played each answer once at each checkpoint.

| Iteration | 8 words solved | 20 words solved |
|---:|---:|---:|
| 0 | 1/8 | 2/20 |
| 10 | 8/8 | 16/20 |
| 20 | 8/8 | 18/20 |

In the 20-word run, the agent solved one word on turn one, eight on turn two, and nine on turn three. It lost the other two games. That's **2.44 guesses per win**, with both losses excluded.

I was happy with 90%. Then I realised that a separate environment gave me a fresh board while drawing from exactly the same answers. What would happen if I changed which words could win a training game?

## Holding out four answers

I kept all 20 actions in the same order and reserved **RIVER, SMILE, STONE, and TIGER** for evaluation. The agent could still play any of them to gather information during training. It could never win by guessing one.

I measured greedy play on both groups using the same model at each checkpoint.

| Iteration | Training answers solved | Held-out answers solved |
|---:|---:|---:|
| 0 | 2/16 | 0/4 |
| 10 | 12/16 | 0/4 |
| 20 | 15/16 | 0/4 |

Here's every guess from the last four games.

| Answer | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| RIVER | CRANE | LEMON | ISSUE | EERIE | LIGHT |
| SMILE | CRANE | ISSUE | ISSUE | ISSUE | ISSUE |
| STONE | CRANE | ISSUE | HOUSE | ISSUE | ISSUE |
| TIGER | CRANE | LEMON | ISSUE | EERIE | LIGHT |

Across those 20 guesses, **the agent never picked a single held-out word**. In the earlier 20-word run it had solved TIGER in two guesses, opening with SANDS and getting five grey tiles. This time it never tried TIGER at all.

## Could I have solved those boards from the same clues?

I replayed each sequence against every word in the vocabulary. After each turn, I kept only the answers that would have produced exactly the feedback the agent saw.

| Actual answer | Possible answers after CRANE | Possible answers after turn two |
|---|---|---|
| RIVER | RIVER, TIGER | RIVER, TIGER |
| SMILE | HOUSE, ISSUE, SMILE | SMILE |
| STONE | STONE | STONE |
| TIGER | RIVER, TIGER | RIVER, TIGER |

**STONE was uniquely determined after one guess.** CRANE came back ⬛ ⬛ ⬛ 🟩 🟩. Of the 20 words, only STONE fit. The agent had four guesses left and spent three of them on ISSUE.

For SMILE, the first ISSUE was useful. It narrowed three candidates down to one. The next three copies gave exactly the same feedback. Only the turn counter changed.

RIVER and TIGER were a different story. The agent got identical feedback on CRANE, LEMON, ISSUE, and EERIE in both games. LIGHT finally distinguished them on turn five, when there was no guess left. It could have tried RIVER on turn two and, if that failed, TIGER on turn three.

## What does zero out of four tell me?

The agent learned to solve 15 of the 16 answers it could encounter during training. That success didn't carry over to these four words. One more win would move the held-out score by 25 percentage points, so I'd like to repeat this across several splits and seeds.

My first suspicion was the word-level output layer. But there's another explanation. Under the training rules, assigning a low probability to TIGER as a final guess makes perfect sense. Even a policy that understands the clues has an incentive to favour the 16 words that can actually win. In fact, the very first feedback on CRANE in the STONE game was impossible to get from any of those 16 answers.

## What if one action were a vector of five letters?

I'd like to keep the 417 inputs and the critic exactly as they are. The simplest character actor would end in a linear layer with 130 outputs, reshaped into a $5 \times 26$ table of logits. Each row scores the alphabet for one position.

Sampling one letter per row gives a **single action** $a_t = [x_1, x_2, x_3, x_4, x_5]$. With A encoded as 0, TIGER becomes $[19, 8, 6, 4, 17]$. The environment would decode those five IDs into a string, play it once, and return one reward. A minibatch of 256 guesses would store actions of shape $[256, 5]$ and 256 old log probabilities.

The interesting question is how to link positions. The shared hidden layers already let every position use the entire board. But if I sample all five rows independently, the third draw has no idea which letter I just picked for the first.

Take the board where only RIVER and TIGER fit. Both have I, E, and R in the same places. If the actor gives equal probability to R or T in slot one and V or G in slot three, independent sampling can produce **RIVER, TIGER, RIGER, or TIVER**. Half the probability goes to guesses outside my vocabulary, even though each individual letter makes sense.

The smallest change I'd try is to sample the rows in order. After each draw, I'd mask out any next letter that leaves no legal word starting with the chosen prefix. With our 20 words, RI can only continue with V and TI can only continue with G. The mask uses the full vocabulary, including all four held-out words. It checks spelling without solving the clues for the agent.

That links the samples through a rule. If I want the network itself to learn how earlier choices affect later ones, I can also feed the sampled prefix back into the actor. This gives me an **autoregressive actor** that computes a fresh set of 26 logits at each position.

PPO still needs one log probability for the whole guess. I would add the five conditional log probabilities after applying the masks.

$$
\log \pi_\theta(a_t \mid s_t)
= \sum_{i=1}^{5} \log \pi_\theta(x_i \mid s_t, x_1, \ldots, x_{i-1}).
$$

During an update I'd replay the stored letters in order, using the same prefixes and masks. That gives me one new log probability, one ratio, and one clipped policy term per guess. The five letters still share a single advantage.

Before trying a mask or a recurrent network, I wanted to see what five independent draws could learn if I let the agent guess any string.

## Experiment 2 — Why does it keep guessing SLANE?

I kept the same 16 training answers and four held-out answers. The [character actor](experiment2/agent_v2.py) samples five letters independently given the board. The [environment](experiment2/environment_v2.py) accepts any five-letter guess. It awards 0.20 for each known green position and 0.05 for each confirmed letter occurrence still waiting for a position. Each turn earns the change in that score, plus the original win or loss reward.

For independent draws, both the log probabilities and the entropies add across positions. I changed the entropy bonus from 0.01 times the mean letter entropy to 0.002 times the sum. With five positions, those expressions give the same bonus.

After 20 iterations, I tested the greedy policy on all 20 answers. It played **SLANE on all 100 turns** and won zero games. Then I counted how often the agent had actually sampled SLANE during training. Just **once in 40,960 guesses**.

| Position | Most frequent letter there in the training answers | Count out of 16 | Actor probability on a blank board |
|---|---|---:|---:|
| 1 | S | 3 | 6.1% |
| 2 | L | 5 | 8.1% |
| 3 | A | 4 | 6.8% |
| 4 | N | 3 | 6.2% |
| 5 | E | 7 | 8.7% |

Every letter ranked first in its row. Multiplying those five probabilities gives SLANE only about **0.00018%** probability on the opening turn. Sampling explores plenty of alternatives. Greedy play always takes the winner of each row, however narrow the lead.

That explains the opening. The puzzle is why the agent sticks with it. Against RIVER, the first SLANE got four greys and a yellow E. Even after that clue, the probability of E in the last slot rose from 8.7% to 17.2%. The feedback changed the scores without changing the winning letters. The next three guesses earned zero, and the fifth earned −1.

My working hypothesis is that the reward for greens made common letters in common positions useful early in training. This run shows a close match to those frequencies. To test how much the agent uses the board, I'd compare the probabilities it assigns to ruled-out letters before and after seeing feedback across several seeds.

### What changed after 100 iterations?

I started a fresh run with the same seed and extended the training schedule to 100 iterations. The learning rate now reached zero at iteration 100, so even the first 20 iterations followed a different schedule.

| Iteration in the longer run | Training answers solved | Held-out answers solved | Repeated guesses on held-out boards |
|---:|---:|---:|---:|
| 20 | 1/16 | 0/4 | 9/20 |
| 50 | 7/16 | 0/4 | 5/20 |
| 80 | 9/16 | 0/4 | 1/20 |
| 100 | 10/16 | 0/4 | 3/20 |

After 204,800 training guesses and 3,200 optimiser updates, the greedy agent opened every game with ALANE. It never played SLANE in the final evaluation. All three repeated guesses on the held-out boards came from one game. Against SMILE, it played ALANE and then EEMIN four times.

Longer training helped the agent solve familiar answers. It also broke the habit of repeating one guess on every board. Neither improvement produced a win on the four held-out answers in this run.

## Experiment 3 — Would more English words help?

I expanded the answer pool from 20 to 8,507 words. I took the 8,506 entries in the local Webster's `web2` dictionary matching `[a-z]{5}` and added SANDS, the one original answer missing from that list. The [word list](experiment3/words.txt) includes uncommon words. Each entry gets equal weight, so the frequencies here describe dictionary entries, not how often people use those words.

I kept the original 16 training and four evaluation answers on their respective sides of the split. Every letter-position pair in the held-out set now occurs in the training pool. I kept the five independent letter distributions, discovery rewards, and 100-iteration training budget from Experiment 2.

| Greedy evaluation after 100 iterations | Games solved | Mean green positions per game | Guesses in the dictionary |
|---|---:|---:|---:|
| Training answers | 2/6,806 | 1.75 | 0.53% |
| Held-out answers | 0/1,701 | 1.74 | 0.63% |

The agent opened with SAOEY. Against RIVER it followed up with SEIEE, SIIIY, SOOIY, and SIIIY. It discovered both the I and the E in their correct positions over the course of the game, but never played them in those positions together.

The bigger vocabulary solved a coverage problem and introduced a training-budget problem. With roughly 41,000 five-turn games across 6,806 possible answers, each answer gets about six games on average. Even the training answers were difficult to solve. That makes it hard to draw conclusions about generalisation from the zero held-out wins.

### How much does the previous letter tell us?

I counted letters in the training words. U appeared in the second slot in 598 of 6,806 words (8.8%). Among the 44 words starting with Q, **all 44 had U next**.

I tested two simple spelling predictors on positions two through five of the held-out words. One always chose the most frequent training letter for that position. The other also looked at the actual preceding letter, with ties broken alphabetically in both cases.

| Information available | Correct next letters |
|---|---:|
| Position alone | 977/6,804 (14.4%) |
| Position and previous letter | 1,487/6,804 (21.9%) |

This measures predictability in English spelling. It leaves open whether PPO can learn the same patterns from game rewards alone. For Experiment 4, I'd give a GRU the board and the letters it has already sampled, keeping the same answer split and reward function. The question is whether conditioning on the agent's own prefix improves both spelling and wins.

## Experiment 4 — Letting one letter change the next

I replaced the five independent draws with a [GRU actor](experiment4/agent_v4.py). I kept the same boards, training answers, rewards, and budget. I left every letter available at every step, even when the prefix couldn't lead to a dictionary word.

I found it easiest to trace the second letter. The board encoder gives the GRU its initial hidden state. The GRU reads a start token, updates its hidden state, and produces the first 26 scores. Suppose I draw Q. On the next step the GRU gets both that hidden state and the embedding of Q. Drawing S on the same board would send a different embedding into the second step. That's where the conditional probability comes from.

| Position | GRU input when playing TIGER | Probability used by PPO |
|---|---|---|
| 1 | Start token | P(T given board) |
| 2 | T | P(I given board, T) |
| 3 | I | P(G given board, TI) |
| 4 | G | P(E given board, TIG) |
| 5 | E | P(R given board, TIGE) |

The GRU carries the earlier letters in its hidden state. The environment sees one guess after all five draws. When the next board arrives, I initialise a new hidden state from that board.

During PPO optimisation I already know the five letters that were played. I feed the shifted input sequence into the GRU in one call. The [trainer](experiment4/trainer_v4.py) looks up the five recorded letters in the resulting distributions, sums their log probabilities, and clips one ratio for the entire guess. I estimate the entropy bonus by summing the conditional entropies along those recorded prefixes.

My favourite [sanity check](experiment4/test_agent_v4.py) is to shuffle the rollout and replay it before touching the weights. If generation and teacher forcing agree, every PPO ratio should be one. I also changed the first letter while holding the board fixed. The first distribution stayed identical and the second changed. That proves the dependency works. Whether the policy learns useful spelling patterns is a separate question.

### Did the GRU learn QU?

After 100 iterations I gave the trained actor a blank board and supplied two different first letters. The probability of U in slot two was **6.37% after Q** and **6.54% after S**. All 44 training answers beginning with Q start with QU, yet the actor gave U slightly less probability after Q than after S.

| Greedy evaluation after 3,200 updates | Independent letters | GRU |
|---|---:|---:|
| Training answers solved | 2/6,806 | 0/6,806 |
| Held-out answers solved | 0/1,701 | 0/1,701 |
| Mean greens on held-out boards | 1.74 | 1.56 |
| Held-out guesses in the dictionary | 0.63% | 0.00% |
| Repeated guesses on held-out boards | 9.6% | 18.5% |

The GRU opened with SOAEE. Against RIVER it followed up with LIIYY and then played SOIYY three times. The second guess had already put I in the right place, but the next three guesses moved it away.

There's an important difference between my spelling test and PPO. The spelling test supplied the actual preceding letter of the answer. The GRU conditions on a letter it chose itself. Even if I guess Q first, the hidden answer could still be RIVER. The reward pays for discoveries and wins, with no direct bonus for spelling QU. This single run showed no advantage from recurrence under those incentives.

## Did the agents learn to use the clues?

I started by asking whether the GRU favoured U after it chose Q. But choosing Q tells the player nothing about the answer. **Seeing a green Q** is the interesting test.

I retrained both actors with the original seed because the earlier runs hadn't saved weights. Both reproduced their previous held-out metrics. I left rewards unchanged and used the [same 128 sets of clues](feedback_probes/measure.py) for both actors. Each first guess had four identical grey fillers across conditions. I varied the first tile to leave A untested, rule it out with a single grey A, or show a green or yellow A. All boards came from the actual environment.

| Probability in the next sampled guess | Independent MLP | GRU |
|---|---:|---:|
| Any A, untested → confirmed absent | 49.6% → 34.3% | 59.1% → 36.2% |
| A in slot one, untested → green there | 7.7% → 6.9% | 13.7% → 11.2% |
| A in slot one, untested → yellow there | 7.7% → 7.9% | 13.7% → 18.5% |
| A per slot across positions 2–5, untested → yellow in slot one | 14.1% → 21.8% | 16.2% → 29.0% |
| U in slot two, another green initial → green Q | 5.21% → 5.22% | 6.44% → 6.37% |

Before training, both actors put about 17.8% probability on including A somewhere, whether A was untested or grey. Training made A popular. It also made both actors sensitive to its absence, although they still spent substantial probability on a letter they could rule out. On the final turn, with three more identical guesses in each pair, the chance of sampling an absent A was 40.3% for the MLP and 44.7% for the GRU.

Greedy play tells a different story. On the first set of grey-A boards, the MLP's top guess included A on 10 of 128 boards and the GRU's on 7 of 128. A letter can fall below the top choice in every position and still have a sizeable chance of appearing somewhere when we sample.

The yellow test was revealing. Both agents favoured A in the remaining slots, yet neither reduced the chance of playing it in the original slot. A green A also earned no boost relative to the untested control. Our discovery reward pays once for a new green. Playing it again can help win, but earns no further discovery credit. That's one possible explanation to investigate.

### Does the frequency vector matter?

Against BANAL, compare AXXXA followed by XXXXX with AXXXX followed by XXXXA. Both histories leave the same green, yellow and grey grids. Only the first history confirms two copies of A in one guess. The frequency feature for A is therefore 0.4 in the first case and 0.2 in the second.

I varied the filler letters across 128 such pairs and verified that only this one input feature changed. Going from one confirmed A to two raised the mean probability of A across slots 2–4 from 32.4% to 33.7% for the MLP and from 36.8% to 38.5% for the GRU. Both networks respond to the count, though that doesn't establish that they can reliably place two copies.

The [full results](feedback_probes/results.csv) include the blank board and each position separately. I computed the MLP probabilities directly. For the GRU I enumerated all first letters to obtain exact probabilities for slot two and averaged over 512 sampled prefixes per board for later slots. These probes describe one seed and selected clues. They don't establish that other letters behave the same way.

## Experiment 5 — What if ignoring a clue costs points?

Against RIVER, the new agent opened with ROOIR. Both Rs were green. On turn two it played EAIEE, throwing away both of them. Each broken green now cost 0.05. Was that enough to change how the agent played across many games?

I went back to Experiment 3's independent MLP. I checked that both actors started with identical weights and used the same vocabulary, split, and 100-iteration schedule. In the [new environment](experiment5/environment_v5.py) I kept discovery and terminal rewards, then charged for violating clues known **before** the guess.

| Violation | Cost per position |
|---|---:|
| Replace a known green | 0.05 |
| Reuse a letter confirmed absent | 0.02 |
| Put a yellow back in the same position | 0.02 |

Only the strongest cost applies in each position. A grey copy of a letter with a confirmed match elsewhere doesn't make the letter absent. The [reward tests](experiment5/test_rewards_v5.py) walk through these cases.

### The same 128 matched contexts

| Probability in the next sampled guess | Experiment 3 | Experiment 5 |
|---|---:|---:|
| Any A, untested → confirmed absent | 49.61% → 34.28% | 36.91% → 22.48% |
| Any A on the last turn, untested → confirmed absent | 52.87% → 40.32% | 62.36% → 47.06% |
| A in slot one, untested → green there | 7.66% → 6.93% | 7.99% → 8.29% |
| A in slot one, untested → yellow there | 7.66% → 7.91% | 7.99% → 9.41% |
| A per slot across positions 2–5, untested → yellow in slot one | 14.07% → 21.78% | 9.10% → 16.61% |
| U in slot two, another green initial → green Q | 5.21% → 5.22% | 3.89% → 4.08% |
| A per slot across positions 2–4, one → two confirmed copies | 32.39% → 33.70% | 25.90% → 28.13% |

The drop from 34.28% to 22.48% for an absent A looked promising until I checked the controls. Experiment 5 also played A less when it was untested. The grey clue itself reduced the probability by 15.33 percentage points in Experiment 3 and 14.42 points in Experiment 5. On the last turn the new agent still had a 47% chance of playing an A it knew was absent.

### Beyond A

I also gave both MLPs the same [6,804 boards](feedback_probes/violations.py), four opening guesses drawn from the training vocabulary for each of the 1,701 held-out answers. I measured the next-guess probability for each observed clue.

| Behaviour | Experiment 3 | Experiment 5 |
|---|---:|---:|
| Keep a green in its position | 9.74% | 8.34% |
| Repeat a yellow in its position | 8.65% | 5.94% |
| Include a given absent letter anywhere | 18.42% | 15.71% |

On these boards the new policy made two kinds of mistakes less often, but kept fewer greens. In greedy play it solved 0 of 6,806 training answers and 0 of 1,701 held-out answers. Experiment 3 had solved two training answers and no held-out answers. These are single-seed results with three penalties introduced together, so I can't isolate what each penalty contributed.

## Experiment 6 — Which letter earned the reward?

If the answer is APPLE and the first guess is AXXXX, the A earns 0.20. In Experiment 5, PPO used the same advantage for the entire guess. I wanted to see what would happen if the actor could tell which letter made the difference.

I kept the independent MLP and all three penalties. For each slot, the [environment](experiment6/environment_v6.py) scores the other four letters on a copy of the board, leaving that slot blank. I call this score $L_{-i}$. It includes new discoveries and penalties, with the win or loss left out.

The [agent](experiment6/agent_v6.py) computes GAE once per guess. Then it gives each slot its own advantage.

$$
A_i = A_{\text{guess}} - L_{-i}
$$

For AXXXX, leaving out A gives zero. Leaving out any X still earns 0.20. So the immediate discovery credit is `[0.20, 0, 0, 0, 0]`. All five positions still share future rewards and the terminal bonus or penalty. The critic predicts one return for the whole board.

There's a wrinkle with duplicates. In ALLEY against APPLE, either L could earn the same yellow. Removing either one leaves the other to earn it, so each L gets zero marginal credit. These five contributions don't always add up to the original reward.

The [trainer](experiment6/trainer_v6.py) also clips five separate probability ratios, sums the five policy terms and averages over boards. That changes how PPO limits updates. This run tests the combined effect of the new advantages and clipping. A separate run with per-letter clipping and a shared advantage would help isolate the two effects.

### When is it worth breaking a green?

Early in a game, I might give up a green to test another letter. On the last turn there's no chance to use that information. So I added a [final-turn check](feedback_probes/violations.py). For each held-out answer I played the same four opening guesses in sequence, then measured the probability of keeping each known green on turn five.

Both actors started with identical weights. After 100 iterations, I compared them on the same 6,804 boards after one guess and 1,701 boards after four guesses.

| Probability under the policy | Experiment 5 | Experiment 6 |
|---|---:|---:|
| Keep a known green on turn two | 8.34% | 12.68% |
| Repeat a yellow in its slot on turn two | 5.94% | 5.47% |
| Reuse a given absent letter on turn two | 15.71% | 14.87% |
| Keep a known green on turn five | 19.63% | 28.20% |

The biggest improvement was on the last turn, up 8.57 percentage points across 2,117 known greens. The policy still broke roughly seven out of ten greens when doing so made a win impossible. These boards have different amounts of information on turns two and five, so the comparison across turns can't tell me whether the actor learned to use the turn number.

In the [128 matched contexts](feedback_probes/results.csv), marking A absent cut its chance of appearing anywhere from 35.23% to 17.65% in Experiment 6. Marking A green in slot one barely moved its probability there, from 7.33% to 7.42%. The broader improvement in green retention didn't show up equally for every clue.

### Did it win more games?

| Greedy play on held-out answers | Experiment 5 | Experiment 6 |
|---|---:|---:|
| Wins | 0 / 1,701 | 0 / 1,701 |
| Mean reward per game | −0.804 | −0.747 |
| Mean green positions discovered | 1.72 | 1.75 |
| Guesses already played in the same game | 13.59% | 3.42% |

Experiment 6 also solved 0 of 6,806 training answers. Against STONE, it guessed `JGZZB → AOOAY → SEOIE → SOOEE → SOOAY`. It had S, O and E in the right slots by turn three, then threw away the final E on turn five. That's the behaviour I'd target next. I'd test a stronger final-turn penalty while keeping early exploration cheap. These results come from one training seed.

## Experiments 7A and 7B — Does timing the penalty matter?

I wanted to make it expensive to break a green on the final turn. But if I raised the penalty late in the game and the agent improved, how would I know whether the timing mattered? I trained two policies with the same average cost across turns two through five.

| Cost for each broken green | Turn 2 | Turn 3 | Turn 4 | Turn 5 |
|---|---:|---:|---:|---:|
| 6 | 0.05 | 0.05 | 0.05 | 0.05 |
| 7A | 0.05 | 0.10 | 0.15 | 0.20 |
| 7B | 0.125 | 0.125 | 0.125 | 0.125 |

The [environment](experiment7/environment_v7.py) looks up the cost before applying the guess. On the fifth turn, the board says four guesses have been used. The other two violations still cost 0.02 each. Equal average coefficients don't guarantee equal penalties paid. That depends on when the actor finds greens and how often it breaks them.

### How can one GAE calculation give five advantages?

I still run GAE once over time, with a single reward and critic prediction per guess. The [agent](experiment7/agent_v7.py) then asks a second question for each position. How much of this turn's immediate score could the other four letters have earned on their own?

Let $L$ be the full guess's discovery reward minus its clue penalties. Let $L_{-i}$ be that score with position $i$ left blank. Neither score includes a terminal bonus or penalty. I can rewrite the actor update as

$$
A_{t,i} = A_t^{\mathrm{GAE}} - L_{-i}
        = \underbrace{(A_t^{\mathrm{GAE}}-L)}_{\text{shared part}}
        + \underbrace{(L-L_{-i})}_{\text{what slot }i\text{ added}}.
$$

In the [worked test](experiment7/test_schedules_v7.py), the guess is AXXXX against APPLE. The rollout stops after this guess while the game is still going. The critic predicts 0 for the starting board and 0.10 for the next board. With a discount of 1, GAE gives $0.20 + 0.10 - 0 = 0.30$.

| Slot under consideration | Guess with that slot blank | Immediate score of the other four | Advantage for that slot |
|---|---|---:|---:|
| A | _XXXX | 0.00 | 0.30 − 0.00 = 0.30 |
| First X | A_XXX | 0.20 | 0.30 − 0.20 = 0.10 |

The remaining Xs work the same way. They all share the 0.10 from the critic, and only A keeps the 0.20 for finding the green. A positive advantage for X doesn't prove that X helped. This method only separates immediate credit. It doesn't replay the rest of the game to find out which letter led to a future win.

The subtraction also works for costs. Suppose I break one green on turn five in 7A, discover nothing, and lose. With a critic prediction of zero, GAE gives −1.20. Leaving out the offending letter removes the 0.20 cost, so that letter keeps −1.20. Leaving out an innocent letter leaves a score of −0.20, so its advantage becomes −1.20 − (−0.20) = −1.00. Every position shares the loss.

### Does the actor respond to the clock?

I started all three actors from identical weights and trained each for 100 iterations. I took 6,804 boards after one guess and kept the four clue tensors fixed. I changed only the normalized number of guesses used, from 0.2 to 0.8. On each pass, I averaged the probability of keeping a green across the same 2,463 green positions.

| Same clues, different turn | 6 | 7A | 7B |
|---|---:|---:|---:|
| Turn 2 | 12.68% | 3.30% | 2.98% |
| Turn 3 | 14.32% | 3.53% | 3.89% |
| Turn 4 | 15.92% | 3.78% | 5.01% |
| Turn 5 | 17.44% | 4.05% | 6.34% |

All three actors were more likely to keep a green as time ran out. The increasing penalty produced the smallest change, just 0.75 percentage points from turn two to five. Experiment 6 already responded more strongly to the turn number.

For a second check, I let the clues accumulate by playing four different opening guesses for each held-out answer. These 1,701 boards contained 2,117 green positions. The result was even clearer.

| Probability under the policy | 6 | 7A | 7B |
|---|---:|---:|---:|
| Keep a green after four different guesses | 28.20% | 7.07% | 20.30% |
| Repeat a yellow in its slot after one guess | 5.47% | 3.00% | 2.34% |
| Reuse a given absent letter after one guess | 14.87% | 15.81% | 13.69% |

Individual letters could give a different impression. In the 128 matched contexts, showing 7A a green A in slot one raised its probability there from 4.40% to 8.59%. Experiment 6 went from 7.33% to 7.42%. Looking only at A would have hidden how poorly 7A kept greens across the alphabet.

### What happened in full games?

I played each policy greedily and scored all three with Experiment 6's reward function. This keeps the price of each mistake identical across the comparison.

| Held-out games | 6 | 7A | 7B |
|---|---:|---:|---:|
| Wins out of 1,701 | 0 | 0 | 0 |
| Mean reward under Experiment 6 rules | −0.747 | −0.972 | −0.858 |
| Mean green positions discovered | 1.75 | 0.73 | 1.15 |
| Repeated guesses | 3.42% | 18.79% | 10.36% |

All three also solved zero of 6,806 training answers. On STONE, 7A played `IGZZP → NSMEA → ARMEA → AHMEE → APMEE`. It kept the E it found on turn four, but it never placed the S or N it had discovered on turn two.

One possible explanation is that discovering a green early creates a future cost for an actor that can't reliably copy it. A new green on turn one earns 0.20. Breaking it on every remaining turn costs 0.50 in both 7A and 7B, compared with 0.20 in Experiment 6. Even the first guess gets that future cost through GAE. This is a hypothesis about the incentive. A single training seed can't establish why the policies changed.

## Experiments 8A and 8B — Can I reward progress without paying for repeats?

If APPLE is the answer and I play APPLY five times, I keep four greens on every turn after the first. A flat reward of 0.05 per retained green would pay another 0.80 for those four identical guesses. I wanted to pay for keeping greens only when the agent learned something new.

I returned to Experiment 6's actor, critic and per-letter PPO update. I removed the broken-green cost in both runs. The [environment](experiment8/environment_v8.py) still charges 0.02 for a confirmed absent letter or a yellow repeated in the same position, even if that letter replaces a green.

| Variant | Broken-green cost | Retention bonus |
|---|---:|---|
| 6 | 0.05 | None |
| 8A | 0 | None |
| 8B | 0 | Up to 50% of the discovery reward |

Let $G$ be the number of known greens before the guess, $K$ the number kept and $\Delta\Phi$ the change in the discovery score. In 8B the bonus is

$$
B = 0.5\,\frac{K}{\max(1,G)}\,\Delta\Phi.
$$

If I repeat a guess, $\Delta\Phi=0$. The bonus is zero even if I keep every green. Winning, losing and clue penalties are scored separately.

### Which letters get credit for the bonus?

Suppose AP is already green and the answer is APPLE. Each guess below starts from the same board after APXXX. Each finds the second P in the right position.

| Guess | Known greens kept | 8A reward | 8B reward |
|---|---:|---:|---:|
| APPBC | 2 of 2 | 0.20 | 0.30 |
| ABPCD | 1 of 2 | 0.20 | 0.25 |
| BCPDF | 0 of 2 | 0.20 | 0.20 |

The [agent](experiment8/agent_v8.py) still calculates GAE once per guess. For APPBC, leaving out A drops the score from 0.30 to 0.25. Leaving out the newly discovered P drops it to zero. The immediate contributions are therefore **[0.05, 0.05, 0.30, 0, 0]**. The two retained letters and the new P all helped earn the same bonus, so their contributions overlap. The [tests](experiment8/test_retention_v8.py) check the full reward and each of these five contributions.

### Did the bonus improve retention?

I checked that all three actors started from identical weights and used the same answer split. Across 980 matched guesses in 200 test games, the reward difference between 8B and 8A matched the formula every time. The bonus was positive on 221 guesses.

After 100 iterations I compared the probability of keeping each known green on the same 6,804 opening boards. For the first four rows, I changed only the turn feature. The last row uses 1,701 boards with clues from four different guesses.

| Probability of keeping a known green | 6 | 8A | 8B |
|---|---:|---:|---:|
| Fixed clues, turn 2 | 12.68% | 10.48% | 17.56% |
| Fixed clues, turn 3 | 14.32% | 10.94% | 18.12% |
| Fixed clues, turn 4 | 15.92% | 11.38% | 18.63% |
| Fixed clues, turn 5 | 17.44% | 11.80% | 19.10% |
| Accumulated clues, turn 5 | 28.20% | 19.59% | 25.66% |

8B kept greens more often than 8A in every row. Experiment 6 still did best with four guesses' worth of clues. On the opening boards, 8B also repeated a yellow in its original slot 10.04% of the time, compared with 9.56% for 8A and 5.47% for Experiment 6. The [matched contexts](feedback_probes/results.csv) show one example. Giving 8B a yellow A in slot one raised the probability of A in that same slot from 13.76% to 24.02%.

### Did it keep greens while learning something new?

For the next check, I played each actor greedily on all 1,701 held-out answers. The [retention probe](feedback_probes/retention.py) counts turns where a green was already known. Each policy reached different boards, so the opportunity counts matter.

| Greedy play on held-out answers | 6 | 8A | 8B |
|---|---:|---:|---:|
| Turns starting with a known green | 3,838 | 5,780 | 5,503 |
| Kept at least one green on those turns | 72.49% | 50.93% | 64.44% |
| Kept a green and discovered something on those turns | 22.07% | 12.18% | 17.50% |
| Mean green positions discovered per game | 1.75 | 2.15 | 2.02 |
| Repeated guesses across all turns | 3.42% | 3.55% | 3.90% |
| Mean reward under Experiment 6 rules | −0.747 | −0.841 | −0.785 |

8B kept a green and made progress on 963 turns, compared with 704 for 8A. It still repeated slightly more guesses. The bonus paid zero on every repeat, but that alone didn't eliminate repeats.

### Three wins, all on the last turn

8B solved 3 of 6,806 training answers. I replayed all three wins in its own environment.

| Answer | Guesses |
|---|---|
| ARRIE | SAEEE → COOIA → AIAIA → TIIIY → ARRIE |
| CARER | SAEEE → CARIA → CORIY → CARIR → CARER |
| COOEE | SAEEE → ROOOE → EOOXT → HOOOE → COOEE |

Experiment 6 and 8A solved no training answers. All three solved zero held-out answers. In this single-seed run, the bonus improved retention over 8A at the cost of finding slightly fewer green positions per game. The three wins give me examples to inspect, but no evidence yet that the agent can solve unseen answers.

## Experiments 9A and 9B — What happens if I help the actor copy a green?

The board already has one entry for each letter at each position. The actor produces a logit for each of those same entries. I wanted to see what happens when I connect the two directly.

In [the actor](experiment9/agent_v9.py), $C$ is the existing 5 × 26 matrix of known greens. Before sampling a guess, I adjust the logits.

$$
z_{i,c} = \mathrm{MLP}(s)_{i,c} + \beta C_{i,c}.
$$

9A uses $\beta=0$ and 9B uses $\beta=3$. In a known green slot, this multiplies the odds of the correct letter against each alternative by $e^3$, about 20.1. If all 26 logits start equal, its probability rises from 3.85% to 44.55%. The network can still choose a different letter. On a blank board the offset is zero.

I kept Experiment 8B's rewards and per-letter PPO update. The actor applies the offset during rollout collection, PPO updates and greedy play. Both runs used identical starting weights and a learning rate decaying over 1,000 iterations. That works out to 2,048,000 guesses and 32,000 optimiser steps per run. A checkpoint at iteration 100 still has 90% of its initial learning rate left, so it differs from the end of Experiment 8B's shorter schedule.

### What happens when I remove the bias?

For every saved 9B checkpoint I ran [two evaluations](feedback_probes/policies.py) using exactly the same weights. I left the fixed offset on in one and set it to zero in the other. Both still see the green matrix as an input. Comparing the two tells me how much the policy relies on that direct connection. Comparing 9B with the offset removed against 9A tells me how the learned networks behave after training under different conditions.

![Games solved, green retention, green discoveries and repeated guesses at six training checkpoints](feedback_probes/figures/fig_learning.png)

| Iteration | 9A wins | 9B wins | 9B wins with bias off |
|---|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 100 | 1 | 9 | 0 |
| 250 | 17 | 53 | 13 |
| 500 | 82 | 186 | 114 |
| 750 | 167 | 264 | 181 |
| 1,000 | 197 | 293 | 233 |

On 1,701 held-out answers, removing the bias from the final 9B checkpoint cost 60 wins. That same network still solved 36 more answers than 9A. How much of this was the network learning to copy greens?

### Testing the same boards

I compared the probabilities of the next sampled guess on the same 6,804 opening boards and the same 1,701 boards after four guesses. These probabilities describe what the actor would sample. For full games I used greedy guesses.

| Probability at iteration 1,000 | 9A | 9B | 9B with bias off |
|---|---:|---:|---:|
| Keep a green after one guess | 35.55% | 35.64% | 20.13% |
| Keep a green after four guesses | 56.07% | 64.45% | 36.89% |
| Repeat a yellow in its slot after one guess | 0.86% | 2.16% | 2.16% |
| Reuse a given absent letter after one guess | 15.50% | 14.36% | 14.58% |

With the offset removed, 9B kept greens much less often than 9A despite winning more games. That makes it hard to explain the extra wins by copying alone. In the [matched letter probes](feedback_probes/results.csv), marking A absent reduced 9B's chance of using it from 8.11% to 1.32%. For 9A that probability actually rose from 92.55% to 95.44%. Those A-specific results look very different from the averages across the alphabet.

The turn number had a small effect when I kept the clues fixed. Changing only the turn from two to five moved 9B's green retention from 35.64% to 36.12%. With four guesses' worth of clues, retention reached 64.45%. The size of that gap is a good reason to keep both probes.

## Experiment 10 — Can a character actor play only dictionary words?

The [dictionary actor](experiment10/agent_v10.py) starts with the same five distributions over letters. For every word in the dictionary, I add up the five logits that spell it. For APPLE that means taking A from the first row, P from the second, P from the third, L from the fourth and E from the fifth.

$$
S(w) = \sum_{i=1}^5 z_{i,w_i},
\qquad
\pi(w\mid s)=\frac{\exp S(w)}{\sum_{u\in D}\exp S(u)}.
$$

This gives the original character policy conditioned on spelling a word in $D$. The actor still learns 130 logits per board. The dictionary turns them into 8,507 word scores. All 8,507 are available as guesses, even though only 6,806 can be answers during training.

The constraint links the positions. Picking a particular letter in slot one changes which letters can appear in the other slots. The [rollout](experiment10/agent_v10.py) therefore stores one word index, one log probability and one GAE advantage per guess. The [trainer](experiment10/trainer_v10.py) uses a single PPO ratio and computes entropy across valid words. The critic still predicts one value per board.

For [the dictionary comparison](feedback_probes/dictionary.py), I also took the Experiment 9 checkpoints and required their greedy guesses to be valid words. This changes which guesses the actor can make without changing any learned parameters. Experiment 10 trained from scratch for 100 iterations with that same constraint and the +3 green bias. Its learning rate reached zero at 100, while 9B still had 900 iterations left at the same checkpoint.

The feedback probes now sum probabilities over all words containing the letter of interest. For example, to measure how often a guess includes P, I count the probability of APPLE once even though it has two Ps. The same calculation works for individual positions and for conditional probabilities such as a U in slot two given a Q in slot one.

### How much did the dictionary help at iteration 100?

| Greedy policy | Held-out wins | Win rate | Repeated guesses |
|---|---:|---:|---:|
| 9B with independent letters | 9 / 1,701 | 0.53% | 3.42% |
| Same 9B weights with dictionary decoding | 77 / 1,701 | 4.53% | 14.96% |
| 10 trained with dictionary actions | 194 / 1,701 | 11.41% | 14.99% |

The first two rows isolate the effect of restricting guesses at evaluation. The third changes the training objective and schedule as well. All three use the same +3 offset and Experiment 8B rewards.

Experiment 10 solved CHALK in four guesses, `CORSE → CANAL → CLACK → CHALK`. On RIVER it played `CORSE → REVER → RAVER → REVER → REVER`. After two guesses it already had four greens, but it kept going back to a word it knew was wrong.

Out of 1,701 games, 768 contained at least one repeated guess. Only one of those games ended in a win. The 14.99% figure counts repeated guesses across all turns, while 768 counts games affected. Harder boards might also cause more repetition, so these counts alone can't predict what a ban on repeats would do.

### How did the short run compare with Experiment 9?

I tried each final Experiment 9 actor twice, first with independent greedy letters and then with the highest-scoring dictionary word. The weights were identical across each row. All results below are wins out of 1,701 held-out games.

| Policy | Independent letters | Dictionary guesses |
|---|---:|---:|
| 9A, 1,000 iterations | 197 (11.58%) | 416 (24.46%) |
| 9B, 1,000 iterations | 293 (17.23%) | **460 (27.04%)** |
| Same 9B weights, bias off | 233 (13.70%) | 316 (18.58%) |
| 10, 100 iterations | — | 194 (11.41%) |

Restricting 9B's final guesses to the dictionary produced 167 extra wins. Turning off the bias while keeping the dictionary cost 144 wins. The best combination solved 1,989 of the 6,806 training answers, too.

The 100-iteration Experiment 10 policy kept a known green with 75.95% probability after four guesses. Yet it won fewer games than the longer runs. I wanted to see what happened when both policies had the same training budget.

### Experiment 10 at 1,000 iterations

I restarted Experiment 10 from the same seed with a linear decay over 1,000 iterations. I checked that its initial weights matched both 9B and the original 100-iteration run. I kept the original checkpoint separate because its learning rate had already reached zero. The new schedule still had 90% of its initial learning rate left at iteration 100.

For the closest comparison, I let both policies guess from the same 8,507 words during evaluation. 9B trained by sampling letters independently, while Experiment 10 trained by sampling a single dictionary word. Both saw 2,048,000 guesses, used 32,000 optimiser updates and had the same +3 green bias. Their PPO updates differ because one has five letter actions and the other has one word action.

![Training and held-out win rates, held-out reward and repeated guesses for 9B and 10](feedback_probes/figures/fig_dictionary.png)

| Iteration | 9B training | 9B held out | 10 training | 10 held out |
|---:|---:|---:|---:|---:|
| 0 | 0.54% | 0.47% | 0.54% | 0.47% |
| 100 | 4.94% | 4.53% | 18.28% | 16.70% |
| 250 | 13.87% | 12.35% | 55.26% | 48.79% |
| 500 | 21.07% | 18.69% | 78.06% | 64.55% |
| 750 | 27.06% | 24.10% | 84.38% | 69.02% |
| 1,000 | 29.22% | 27.04% | 86.86% | 70.31% |

Experiment 10 solved **1,196 of 1,701 held-out games**, 736 more than 9B with dictionary decoding. Both policies produced valid words on every turn because the decoder guaranteed it. The difference tells me how well these two training setups learned to choose among those words. With one seed and a change in how PPO assigns credit, I can't isolate how much each change helped.

On the 6,806 training answers, Experiment 10 won 5,912 games. That leaves a 16.55 percentage point gap between training and held-out win rates. Held-out wins increased by 76 from iteration 500 to 750 and by 22 over the final 250 iterations. The learning rate was approaching zero, so I still wanted to try a longer schedule.

### Did it still get stuck with four greens?

I counted [games with four known greens and at least one guess left](feedback_probes/stalls.csv). A game that first revealed its fourth green on the last turn didn't qualify.

| Policy | Qualifying held-out games | Solved after four greens | Repeated a guess after four greens |
|---|---:|---:|---:|
| 10, original 100 iterations | 222 | 44 (19.82%) | 150 (67.57%) |
| 9B, dictionary decoding at 1,000 | 405 | 128 (31.60%) | 129 (31.85%) |
| 10, 1,000 iterations | 518 | 318 (61.39%) | 63 (12.16%) |

Each policy reached different boards, so these rates describe its own games. Of the 200 games Experiment 10 still lost after finding four greens, at least 137 ended without a repeated guess after that point. I'd also want to know how many candidate words remained and how many guesses the agent had left.

On the [same fixed boards](feedback_probes/violations.csv), Experiment 10 was less likely than 9B with dictionary decoding to keep a green after the opening guess (27.24% versus 37.97%). After four guesses it was more likely to keep one (68.65% versus 63.73%). These are probabilities under the sampling policy. The win rates above come from greedy play.

### A full-vocabulary comparison at 10,000 iterations

I started [13 runs](feedback_probes/train_10k.py) with the same 6,806 training answers and 1,701 held-out answers. Each starts from scratch with its own 10,000-iteration learning-rate schedule. The [run guide](runs/README.md) links to the live progress and win rates.

`1_expanded` gives the original word actor 8,507 actions. `2_expanded` keeps the original five character distributions and draws answers from the larger vocabulary. This makes `2_expanded` equivalent to Experiment 3. With the same seed, their weights matched at iteration 100, so I count them as a reproducibility check. The original 20-word experiments remain available separately.

## Experiment 11 — Could I have gone straight from 3 to the dictionary?

Experiment 3 already had the character MLP, a single advantage per guess and a reward for discovering greens and yellows. What if I had kept all of that and simply required every guess to be a dictionary word?

### What does the trained policy rely on?

I first [replayed the saved 1,000-iteration policies](experiment11/playback.py) on the same 1,701 held-out answers. I switched off the green bias, the dictionary decoder or both. Within each row the learned weights stayed fixed.

| Trained policy | Free letters, bias off | Free letters, bias on | Dictionary, bias off | Dictionary, bias on |
|---|---:|---:|---:|---:|
| 9B | 13.70% | 17.23% | 18.58% | 27.04% |
| 10 | 4.59% | 8.05% | 60.32% | 70.31% |

Experiment 10 won 1,196 games with both aids. Removing the green bias cost 170 wins. Keeping the bias and letting each position choose its own letter cost 1,059 wins. Only 28.34% of guesses in that last setting were dictionary words. In the [training-answer games](experiment11/playback.csv), the same decoder change took the win rate from 86.86% to 10.05%.

The ranking actually flips. With independent greedy letters and the bias on, 9B beats 10. With dictionary decoding, 10 wins by 43.27 percentage points. A network trained to rank valid words can give a high score to a five-letter string that never competes with them. Removing the decoder exposes those scores.

I saw this on STONE. I played the dictionary policy and checked what the same network would have picked independently on each of those exact boards.

| Board after | Highest-scoring dictionary word | Best letter in each slot |
|---|---|---|
| No guesses | STALE | STALE |
| STALE | STINE | STRNE |
| STALE, STINE | STONE | STENE |

On the last board, the network preferred E to O in the middle. Once I required the five scores to spell an allowed word, STONE came out ahead. The decoder only checked dictionary membership. It never looked at the answer or filtered candidates using the clues.

### What did it need during training?

The [new runs](experiment11/README.md) start from the same seed and follow the 1,000-iteration schedule. The first pair trains Experiment 3 twice, once with free letters and once with dictionary actions. Both are evaluated with dictionary decoding. This lets me separate the effect of training with the constraint from the immediate benefit of applying it at evaluation.

I can then compare the simpler dictionary policy with Experiment 10. Two more runs swap the reward and the green bias individually. The most stripped-down agents get zero on intermediate turns, +1 for a win and −1 for a loss. They still see the full board on every turn.

I also want to separate two PPO changes. Both 9B and 10 calculate GAE the same way. 9B subtracts the other four letters' immediate rewards from that estimate for each position, then clips five probability ratios separately. Experiment 10 uses the shared estimate and clips one ratio. I can remove the subtraction first, then switch to joint clipping.

To try that in reverse with dictionary words, I [factor the word probability](experiment11/credit.py) into five conditional probabilities. For example, the probability of the second P in APPLE given AP is the probability mass of all APP words divided by the mass of all AP words. The five factors multiply back to the probability of APPLE. The other letters now depend on which prefix was chosen, so subtracting their rewards can bias the learning signal. A control keeps the same five ratios and gives each the shared advantage.

The [paired comparisons](runs/11/comparisons.csv) fill in as matching checkpoints finish. Each row gives the second policy's win rate minus the first in percentage points. I use the held-out games as the main comparison and report the training split alongside them.

## Reproducing the runs

I used PyTorch seed 42 and environment seeds 0 through 15. The learning rate decayed linearly from 0.0003 to zero.

The [training script](experiment1/main.py) runs the 16/4 split and reports the four held-out games. I measured the training-answer column separately. Git commit `03d1478` contains the earlier 20-word setup where every word could be an answer.

The [Experiment 2 script](experiment2/main_v2.py) uses the same split and now runs for 100 iterations. Set `num_iterations=20` to repeat the shorter schedule.

Run `python -m experiment3.main_v3` from the repository root for the [larger vocabulary](experiment3/main_v3.py). The split uses a separate random generator seeded with 42. The script evaluates the held-out set every ten iterations. I measured training-set performance separately after the final update.

Run `python -m experiment4.main_v4` for the GRU version. The [entry point](experiment4/main_v4.py) uses the same split and PPO settings as Experiment 3. Search for `# EXPERIMENT 4` to find the changes.

Run `python -m experiment5.main_v5` for the penalised MLP. Search for `# EXPERIMENT 5` to find the changes.

Run `python -m experiment6.main_v6` for per-letter credit. Search for `# EXPERIMENT 6` to find the changes. Run `python -m unittest discover -s experiment6 -t .` for the tests.

Run `python -m experiment7.main_v7 7a` for the increasing cost or `python -m experiment7.main_v7 7b` for the constant cost. Both use the [same training loop](experiment7/main_v7.py). Search for `# EXPERIMENT 7` to find the changes. Run `python -m unittest experiment7.test_schedules_v7` to check both schedules, the GAE example and the turn probe.

Run `python -m experiment8.main_v8 8a` for the control or `python -m experiment8.main_v8 8b` for the discovery bonus. Search for `# EXPERIMENT 8` to find the changes. Run `python -m unittest experiment8.test_retention_v8` to check the rewards, per-letter advantages and retention probe.

Run `python -m experiment9.main_v9 9a` or `python -m experiment9.main_v9 9b` to train the two policies. The checkpoint commands below also train them and save the six actors per run needed for the curves. Run `python -m unittest experiment9.test_bias_v9 experiment10.test_dictionary_v10` to check both experiments.

Run `python -m experiment10.main_v10` for the 1,000-iteration dictionary policy. Add `--iterations 100` to reproduce the original shorter schedule. For saved checkpoints, `python -m feedback_probes.train 10_long` runs the longer schedule and `python -m feedback_probes.train 10` runs the shorter one. Each saves distinct files.

To save the actors locally for the feedback probes, run these commands from the repository root.

```sh
for version in 3 4 5 6 7a 7b 8a 8b 9a 9b 10 10_long
do
    python -m feedback_probes.train "$version"
done
python -m feedback_probes.measure
python -m feedback_probes.violations
python -m feedback_probes.greedy
python -m feedback_probes.retention
python -m feedback_probes.learning
python -m feedback_probes.dictionary
python -m feedback_probes.stalls
```

The probes write [matched contexts](feedback_probes/results.csv), [clue and turn comparisons](feedback_probes/violations.csv), [greedy games scored with Experiment 6 rewards](feedback_probes/greedy.csv) and [retention with new discoveries](feedback_probes/retention.csv).

The [learning curves](feedback_probes/learning.csv) and [dictionary comparison](feedback_probes/dictionary.csv) use Experiment 8B rewards. The [four-green probe](feedback_probes/stalls.csv) counts games where four greens were known before a guess. Run `python feedback_probes/figures/gen_fig_learning.py` with Matplotlib available to regenerate the green bias figure. Add `--dictionary` for the comparison between 9B and Experiment 10.
