# Training an RL Agent to Work on Wordle

This post explains how to train a reinforcement learning agent to play Wordle with Proximal Policy Optimisation (PPO). The project began as a bonus exercise in ARENA, a course on neural networks and reinforcement learning.

We define the states, actions and rewards, then build separate actor and critic networks. We compare the agents by their win rates and the guesses they make.

Experiment 1 defines the environment, networks and PPO update. It then reports results on a small vocabulary and explains the limits of that model. Experiments 2–11 test changes to the agent. Each section gives the reason for a change, the results and the remaining problems. The ablation study tests which changes improve win rate.

## Experiment 1 — One action per word

The first task is to define what the agent can do, what it can observe and how it receives rewards. In this implementation, the agent has five turns to guess a hidden five-letter word. Standard Wordle allows six. The environment selects each answer with equal probability from the training set. A correct guess or an incorrect fifth guess ends the game.

The first model uses 20 legal words. This small vocabulary lets us test every answer and inspect each guess. One action selects one complete word.

### Action space

An action is an index into a sorted dictionary $D$. The 20 legal guesses have indices from 0 to 19. The index for TIGER makes the environment play TIGER. Some legal guesses can be excluded from the training answers.

### State representation

The agent cannot see the answer. It receives the turn count, three grids of letter clues and one count for each letter. The guess ALLEY against APPLE shows why it needs both positions and counts.

#### Tile feedback

Green marks a letter in the correct position. Yellow marks a letter in the answer but in a different position. Grey marks an absent letter or an extra copy. The environment assigns green tiles first. It then assigns yellow tiles from left to right, using only the remaining copies in the answer.

![In ALLEY against APPLE, the first L accounts for the only L in the answer. The second L is grey even though the answer contains an L.](output/wordle-latex/figures/alley.png)

*Figure 1. In ALLEY against APPLE, the first L accounts for the only L in the answer. The second L is grey even though the answer contains an L.*

#### Positional constraints

A yellow L in position two means that L occurs elsewhere. Later guesses can exclude other letters from position two. The state must keep all these clues.

Three $5\times 26$ grids store green ($C$), yellow ($M$) and grey ($I$) feedback. Each row represents a position, and each column represents a letter. A clue sets an entry to 1. Later guesses add entries without removing earlier clues.

![The two Ls share a column. One marks row two of the yellow grid and the other marks row three of the grey grid.](output/wordle-latex/figures/positions.png)

*Figure 2. The two Ls share a column. One marks row two of the yellow grid and the other marks row three of the grey grid.*

#### Letter counts

One yellow L and one grey L in the same guess confirm exactly one L. The vector $F$ stores the minimum known count for each letter. It uses the largest number of green and yellow copies found in any single guess. One yellow L on each of three turns still confirms only one L.

#### Observation vector

Flattening the three grids and joining them to the turn count and the 26 letter counts gives a 417-dimensional observation.

$$
\begin{aligned}
s_t&=(t,C,M,I,F), &\dim s_t &=1+3(5\times26)+26=417,\\
C,M,I&\in\{0,1\}^{5\times26}, &F &\in\{0,1,2,3,4,5\}^{26}.
\end{aligned}
$$

*Figure 3. Each grid contributes 130 entries. The turn count and the frequency vector contribute the remaining 27. The same letter in different positions has distinct input indices.*

All experiments use this observation format. It stores the clues but does not list the possible answers.

### Reward model

The reward measures whether the agent solves the puzzle within five guesses. Intermediate feedback changes the observation but contributes no reward in this baseline. A win on any turn earns $+1$, and an incorrect fifth guess earns $-1$.

$$
r_t=\begin{cases}
+1 & \text{correct guess},\\
-1 & \text{incorrect fifth guess},\\
0 & \text{otherwise}.
\end{cases}
$$

*Figure 4. The initial reward is $+1$ for solving, $-1$ for exhausting all five guesses and zero otherwise. A win on turn two pays the same as a win on turn five.*

### Actor and critic

The actor and critic are separate feedforward networks. Both receive the same observation. Before the network input, we divide the turn count and each letter count by five. All input values are then between 0 and 1.

![The actor and critic read the same 417 inputs. Each has its own weights and two hidden layers of 256 units with tanh activations.](output/wordle-latex/figures/actor-critic.png)

*Figure 5. The actor and critic read the same 417 inputs. Each has its own weights and two hidden layers of 256 units with tanh activations.*

In equation form, with $h'$ computed in the same way as $h$ from the critic’s own weights,

$$
\begin{aligned}
x_t&=(t/5,\,C,\,M,\,I,\,F/5)\in\mathbb{R}^{417},\\
h&=\tanh\!\left(W_2\tanh(W_1x_t+b_1)+b_2\right)\in\mathbb{R}^{256},\\
\pi_\theta(\cdot\mid s_t)&=\operatorname{softmax}(W_3h+b_3)\in\mathbb{R}^{20},\\
V_\phi(s_t)&=w^\top h'+b\in\mathbb{R}.
\end{aligned}
$$

The actor applies softmax to its scores to give a probability for each guess. The critic estimates the expected return from the current board. With the initial reward, a 75% win probability gives an expected return of $0.75\times 1 + 0.25\times(-1) = 0.5$.

### The PPO update

The advantage compares the observed return with the critic’s estimate. Suppose the critic predicts 0.5 and the complete return is available. A win gives an advantage of $+0.5$. A loss gives $-1.5$.

PPO divides the current probability of the recorded action by its probability at collection time. The collection probability stays fixed during all four passes through the rollout. This ratio changes the action’s contribution to the policy objective.

$$
\begin{aligned}
N &= 16\times128=2{,}048,\qquad 4(N/256)=32\ \text{updates},\\
\widehat A_t &= G_t - V_{\mathrm{old}}(s_t) \qquad (\gamma=\lambda=1),\\
\rho_t &= \frac{\pi_\theta(a_t\mid s_t)}{\pi_{\mathrm{old}}(a_t\mid s_t)},
\qquad \rho_{\mathrm{TIGER}}=\frac{0.15}{0.10}=1.5,\\
L_t &= \min\!\left(\rho_t\widehat A_t,\ \operatorname{clip}(\rho_t,0.8,1.2)\widehat A_t\right),\\
J &= \operatorname{mean}_t\!\left[L_t+0.01\,H(\pi_\theta(\cdot\mid s_t))
  -0.5\,(V(s_t)-G_t)^2\right].
\end{aligned}
$$

*Figure 6. Each rollout contains $16\times128$ guesses. Four passes of eight minibatches give 32 optimiser updates. $G$ denotes the return, $\widehat A$ the estimated advantage and $H$ the policy entropy. The coefficients shown are for the word-level baseline.*

The discount $\gamma$ and GAE parameter $\lambda$ are both 1. Thus, the advantage is the return minus the value estimate from data collection. If the rollout ends during a game, the critic estimates the remaining return. If the game ends, the remaining return is zero.

Suppose the probability of TIGER increases from 10% to 15%. The ratio is then 1.5. With an advantage of +0.5, the unclipped objective is 0.75 and the clipped objective is 0.60. PPO uses 0.60. For this sample, an increase above 12% gives no further benefit in the objective. Other updates can still increase the probability.

AdamW starts with a learning rate of 0.0003, $\epsilon$ of 0.00001 and weight decay of 0.01. The learning rate decreases linearly to zero over 20 iterations. Each iteration collects 2,048 transitions and runs four PPO epochs with minibatches of 256. The clipping, value-loss and entropy coefficients are 0.2, 0.5 and 0.01. Both $\gamma$ and $\lambda$ are 1.

During training, the agent samples an action from the policy. During evaluation, it selects the action with the highest score. Win rate is the fraction of answers solved in one game per answer.

### Results on familiar and held-out answers

When every legal guess could also be a training answer, the policy solved 18 of 20 puzzles after 20 iterations. On an eight-word vocabulary it solved all eight.

| Training iterations | Wins with 8 words | Wins with 20 words |
| --- | --- | --- |
| 0 | 1/8 | 2/20 |
| 10 | 8/8 | 16/20 |
| 20 | 8/8 | 18/20 |

These scores measure performance on training answers. A new game clears the clues but uses the same answer set.

The next test reserves RIVER, SMILE, STONE and TIGER for evaluation. All 20 words remain legal guesses. Only the other 16 words can be training answers.

| Training iterations | Training answers solved | Held-out answers solved |
| --- | --- | --- |
| 0 | 2/16 | 0/4 |
| 10 | 12/16 | 0/4 |
| 20 | 15/16 | 0/4 |

The policy solved 15 of the 16 training answers and none of the four held-out answers. Across all 20 held-out turns, it never played any of the four target words.

| Answer | Guesses |
| --- | --- |
| RIVER | CRANE → LEMON → ISSUE → EERIE → LIGHT |
| SMILE | CRANE → ISSUE → ISSUE → ISSUE → ISSUE |
| STONE | CRANE → ISSUE → HOUSE → ISSUE → ISSUE |
| TIGER | CRANE → LEMON → ISSUE → EERIE → LIGHT |

### Limitations of word-level actions

- Against STONE, CRANE gave three greys, a green N and a green E. Only STONE matched these clues among the 20 legal words. The agent still used three of its four remaining turns to guess ISSUE.

- RIVER and TIGER gave identical feedback for the first four guesses. LIGHT separated them on the fifth turn. The agent then had no turn left to use that information.

- The agent failed to use a unique answer in the STONE game. It also failed to separate RIVER from TIGER early enough.

- Each word has a separate output score. During training, STONE can never earn a win because it is an excluded answer. These four games cannot identify the cause of failure. The reward, unfamiliar boards and action representation can all affect the result.

## Experiment 2 — One letter per position

A character actor shares the score for E in position five across all words. Training on CRANE can therefore affect the score for STONE. Experiment 2 tests whether this shared output helps the agent solve answers excluded from training.

### Action space and actor

The observation, critic and 16 training answers stay the same. The actor now outputs 130 scores in five rows of 26. Each row uses the full board to predict one letter. Given that board, the five letter choices are independent. Their probabilities multiply, so their log probabilities add.

### Reward for new clues

These outputs define probabilities for $26^5$ strings. Under a uniform policy, a specific answer has probability 1 in 11,881,376 per guess. Most early games therefore end with the same loss reward.

The discovery reward pays for new clues before the game ends. For example, AXXXX against APPLE earns 0.20 for the green A. The agent keeps that reward even if it later loses.

$$
\begin{aligned}
\mathrm{TIGER}&\longleftrightarrow(19,8,6,4,17),\\
\log\pi(w\mid s)&=\sum_{i=1}^5\log p_i(w_i\mid s),\\
r_t&=r_t^{\mathrm{end}}+\Delta\Phi_t,\qquad \Phi=0.20\,G+0.05\,Y.
\end{aligned}
$$

*Figure 7. With A encoded as 0, TIGER becomes five integers. $G$ counts known green slots and $Y$ counts confirmed letter copies whose positions are still unknown.*

The turn reward is the increase in the board score $\Phi$ plus the terminal reward. A new yellow earns 0.05. Finding its correct position later earns another 0.15. Repeating a known clue does not change $\Phi$.

### Results under sampling and greedy play

| Run | Training wins | Evaluation wins | Observed play |
| --- | --- | --- | --- |
| 20 iterations | 0/16 | 0/4 | SLANE on all 100 evaluation turns |
| 100 iterations | 10/16 | 0/4 | Separate longer run |

The training policy sampled SLANE only once in 40,960 guesses. Greedy evaluation selected it on every turn in the short run.

On an empty board, each highest-scoring letter was also among the most frequent letters in that position across the 16 training answers.

| Position | Most common letter there | Answers containing it there | Probability the agent sampled it |
| --- | --- | --- | --- |
| 1 | S | 3/16 | 6.1% |
| 2 | L | 5/16 | 8.1% |
| 3 | A | 4/16 | 6.8% |
| 4 | N | 3/16 | 6.2% |
| 5 | E | 7/16 | 8.7% |

Multiplying the five probabilities gives about 0.00018%. Thus, the sampled policy rarely plays SLANE. Greedy evaluation always selects the highest-scoring letter in each position. Those five letters form SLANE.

### Limitations of greedy evaluation

- The most probable guess can stay the same even when letter probabilities change.

- Against RIVER, the E in SLANE was yellow. The probability of E in the same position increased from 8.7% to 17.2%. The agent increased this probability despite the clue. The highest-scoring letter in each row stayed the same.

- Both the action space and reward differ from Experiment 1. These results do not separate their effects. The longer run still failed on all four answers excluded from training.

## Experiment 3 — A larger answer vocabulary

A shared letter score still needs training examples. Experiment 3 tests whether a larger vocabulary helps the agent use letter positions in unseen answers. The original 16 training answers leave gaps in every evaluation word.

| Held-out answer | Letter placements missing from every training answer |
| --- | --- |
| RIVER | R in slots 1 and 5, V in slot 3 |
| SMILE | M in slot 2 |
| STONE | T in slot 2 |
| TIGER | T in slot 1, R in slot 5 |

The letter V gives the clearest example. RIVER contains V, but none of the 16 training answers does. The agent can never earn a green-V reward during training.

### Training and evaluation split

The larger vocabulary has 8,507 five-letter words, mostly from Webster’s web2 dictionary. It uses 6,806 training answers and 1,701 evaluation answers. Every letter position in the evaluation set occurs in at least one training answer. The original 20 words remain on their previous sides of the split.

### Results at 100 iterations

Both vocabulary sizes used 100 iterations, independent letter predictions and the discovery reward. The actor could play any five letters in either condition.

| Answer pool | Training answers solved | Held-out answers solved |
| --- | --- | --- |
| 20 words | 10/16 | 0/4 |
| 8,507 words | 2/6,806 | 0/1,701 |

### Limitations of increasing coverage

- The larger vocabulary covers every evaluation letter position but gives fewer games per answer. About 41,000 games across 6,806 training answers give six games per answer on average. Only two training wins give little evidence about performance on unseen answers.

- Only 0.63% of guesses on evaluation boards were dictionary words. Independent letter choices often form strings that cannot be the answer.

## Experiment 4 — An autoregressive actor

Independent letter choices produced few legal words. A model that uses earlier letters in each guess can learn dependencies between positions. Consider RIVER and TIGER. Give R and T equal probability in position one, and V and G equal probability in position three.

| First letter | V in third slot | G in third slot |
| --- | --- | --- |
| R | RIVER | RIGER |
| T | TIVER | TIGER |

These probabilities match the individual letter frequencies. But half the probability goes to RIGER and TIVER, which are not either candidate.

### Architecture and action probabilities

A gated recurrent unit (GRU) stores information about earlier letters in the current guess. After TI, it can favour G. After RI, it can favour V. The board sets the GRU’s initial hidden state for each guess. The critic, action space and discovery reward stay the same.

![The GRU carries its memory across the five slots. Each step takes the preceding letter as input. The board supplies the initial memory for every new guess.](output/wordle-latex/figures/gru.png)

*Figure 8. The GRU carries its memory across the five slots. Each step takes the preceding letter as input. The board supplies the initial memory for every new guess.*

In equation form, with $w_0$ as the start token and $x_t$ as the network input from Experiment 1,

$$
\begin{aligned}
h_0&=\operatorname{MLP}(x_t)\in\mathbb{R}^{256},\\
h_i&=\operatorname{GRU}\!\left(\operatorname{emb}(w_{i-1}),\,h_{i-1}\right),\qquad \operatorname{emb}(\cdot)\in\mathbb{R}^{32},\\
\pi(w_i\mid s_t,w_{<i})&=\operatorname{softmax}(W_oh_i+b_o)_{w_i},\qquad i=1,\dots,5.
\end{aligned}
$$

During PPO, the actor must score the guess stored in the rollout buffer. Suppose that guess is TIGER. Feed the start token to score T, then feed the recorded T to score I. Continue with I, G and E to score G, E and R. Do not sample replacement letters during this update. This method is called teacher forcing because the stored letters supply each next input.

### Results on the QU dependency

The full training set still contains 6,806 answers. Exactly 44 of those answers start with Q, and all 44 start with QU. This subset lets us test whether the GRU favours U after Q. For this test, we supply Q or S as the first letter on an empty board.

| Supplied first letter | Probability of U next |
| --- | --- |
| Q | 6.37% |
| S | 6.54% |

### Results on board feedback

A supplied Q is part of the guess. It does not reveal the hidden answer. A green Q is feedback from the answer. The board test uses 128 matched pairs to check the response to that clue.

| Test after 100 iterations | Result |
| --- | --- |
| Training answers solved | 0/6,806 |
| Evaluation answers solved | 0/1,701 |
| U in position two after a green Q | 6.37% |
| U in position two after another green first letter | 6.44% |

### Limitations of the spelling reward

- For example, suppose the answer is RIVER and the actor starts its guess with Q. A following U earns no clue reward. If the answer is QUEEN, Q and U in the first two positions earn green rewards. The reward depends on the answer. It gives no separate payment for the common spelling QU. The GRU can represent this spelling pattern, but these rewards do not directly teach it.

## Experiment 5 — Penalties for ignoring clues

The GRU test showed little response to a green Q. Both actors also had another problem. The discovery reward pays once for a new clue, with no extra reward for keeping it. Experiment 5 adds penalties when a guess breaks a known clue.

For example, against RIVER, ROOIR finds the two green Rs. The next guess, EAIEE, discards both. An early guess can replace a green to test a new letter. On the final turn, any replacement of a known green prevents a win.

### Reward model

Experiments 5–8 use the independent letter actor, the full answer split and 100 iterations per policy. Experiment 5 subtracts a penalty from the discovery reward. The indicators below use only clues known before the guess.
$$
\begin{aligned}
g_{t,i}&=\mathbf{1}\{\text{guess replaces a known green in position }i\},\\
a_{t,i}&=\mathbf{1}\{\text{guessed letter is known to be absent}\},\\
y_{t,i}&=\mathbf{1}\{\text{guess repeats a yellow in position }i\},\\
p_{t,i}&=\max(0.05g_{t,i},\,0.02a_{t,i},\,0.02y_{t,i}),\\
r_t&=r_t^{\mathrm{end}}+\Delta\Phi_t-\sum_{i=1}^{5}p_{t,i}.
\end{aligned}
$$
Each indicator is 0 or 1. A grey duplicate of a confirmed letter does not count as absent. Only the largest penalty applies in each position.

### Results on the probability of including A

| Board condition (128 pairs) | No penalty | With penalties |
| --- | --- | --- |
| A not tested | 49.61% | 36.91% |
| A confirmed absent | 34.28% | 22.48% |
| Decrease after the absent-A clue | 15.3 points | 14.4 points |
| Evaluation games won | 0 | 0 |

### Limitations of the penalty

- The absent-A clue reduced the probability by 15.3 percentage points without penalties and 14.4 points with penalties. The penalty reduced the use of A on both board types. It did not increase the response to this clue. Neither policy solved an evaluation game after 100 iterations. The longer runs after Experiment 8 give a different result.

## Experiment 6 — Credit for individual letters

One advantage for the whole guess can reward unhelpful letters. For example, AXXXX against APPLE earns 0.20 for A. A positive advantage can also increase the probabilities of the four Xs.

### Position-specific advantages

The hypothesis is that a separate credit value for each letter gives a more useful training signal. The board, networks and rewards stay the same. PPO now uses a separate advantage and clipped probability ratio for each position.

$$
\widehat A_{t,i}=\widehat A_t-L_{-i}
$$

| Omitted letter in AXXXX | A | X | X | X | X |
| --- | --- | --- | --- | --- | --- |
| Reward of other four letters | 0 | 0.20 | 0.20 | 0.20 | 0.20 |
| Immediate credit | 0.20 | 0 | 0 | 0 | 0 |

*Figure 9. Each position receives the same generalised advantage estimate minus the immediate reward the other four letters would have earned. The terminal reward is excluded from the subtraction.*

Removing A removes the whole 0.20 reward. Removing one X does not change that reward. Each position keeps the same contribution from the value estimate, future rewards and game outcome.

### Results on repeated guesses

| Measure on evaluation games | Experiment 5 | Experiment 6 |
| --- | --- | --- |
| Repeated guesses | 13.59% | 3.42% |
| Games won | 0 | 0 |

### Limitations of marginal credit

- Against STONE, the agent found S, O and E by turn three but replaced the final E on turn five. Removing either L from ALLEY leaves another L to earn yellow feedback against APPLE. Thus, each L gets zero marginal credit, although the guess reveals an L. Also, both the credit rule and clipping rule changed. The repetition result does not separate their effects.

## Experiment 7 — Timing the penalty for breaking a green

Replacing a green on the final turn prevents a win. Earlier in the game, that position can test another letter. Experiment 7 tests whether a larger penalty on later turns improves green retention.

### Reward schedules

The increasing penalty (7A) and constant penalty (7B) have the same total cost across the four remaining turns. Only the timing differs. Experiment 6 provides a smaller fixed penalty for comparison. The actor and PPO update stay the same.

### Results on identical final-turn boards

Each policy receives the same 1,701 boards. Four fixed opening guesses create one board for each evaluation answer. Retention is the probability of selecting a known green in its correct position.

| Cost of breaking a green on turns 2–5 | Probability of keeping a green on turn 5 |
| --- | --- |
| 0.05 every turn | 28.20% |
| 0.05, 0.10, 0.15, 0.20 | 7.07% |
| 0.125 every turn | 20.30% |

A larger final-turn penalty did not improve retention in these runs.

### Limitations of delayed penalties

- A green found on turn one earns 0.20. Breaking it on every later turn costs 0.50 under both 7A and 7B. Without discounting, this sequence contributes $-0.30$ to the first turn’s return.

- In games from its own opening, 7A found 0.73 greens on average. The smaller fixed penalty found 1.75. Future penalties can outweigh a discovery reward when the policy rarely keeps greens. This calculation does not explain the difference between 7A and 7B, which have equal total costs.

## Experiment 8 — Rewarding retention without repetition

A bonus for keeping greens can offset the cost of future penalties. But a flat bonus can reward repeated guesses. Against APPLE, APPLY finds four greens. At 0.05 per retained green, four repeats earn another 0.80 without any new clue.

### Reward model

Both 8A and 8B remove the broken-green penalty. They keep the absent-letter and repeated-yellow penalties. Only 8B adds a bonus based on new clues and the fraction of greens kept. An identical guess finds no new clue and earns no bonus.

$$
B_t=\begin{cases}
0.5\,\Delta\Phi_t\,K/G & \text{if }G>0,\\
0 & \text{if }G=0,
\end{cases}
\qquad
\begin{aligned}
G&=\text{known greens before the guess},\\
K&=\text{previously known greens retained}.
\end{aligned}
$$

*Figure 10. With no known greens the bonus is zero. Otherwise, keeping every green adds 50% of the new discovery reward. Keeping half adds 25%.*

### Results on green retention

| Policy | Final-turn green retention |
| --- | --- |
| Small fixed penalty (6) | 28.20% |
| No broken-green penalty (8A) | 19.59% |
| Retention bonus (8B) | 25.66% |

### Limitations of rewarding progress

- The bonus increased green retention but produced no wins on the 1,701 evaluation answers. The three training wins all occurred on turn five.

### Results from longer training

The results for Experiments 5–8 stop at 100 iterations, when almost no policy wins a game. Separate runs train the same policies on a 10,000-iteration schedule. These runs are not complete. The table gives free-letter wins on the 1,701 evaluation answers at two checkpoints.

| Policy | Wins at iteration 1,000 | Wins at iteration 5,000 |
| --- | --- | --- |
| 3, discovery reward only | 3 | 10 (0.59%) |
| 5, clue penalties | 252 | 526 (30.92%) |
| 6, per-letter credit | 251 | 567 (33.33%) |
| 7A, increasing penalty | 53 | 218 (12.82%) |
| 7B, larger constant penalty | 93 | 254 (14.93%) |
| 8A, no broken-green penalty | 12 | 542 (31.86%) |
| 8B, retention bonus | 201 | 473 (27.81%) |

At iteration 5,000, the clue penalties of Experiment 5 increased wins from 10 to 526. The larger penalties of 7A and 7B gave fewer wins than the small penalty of Experiment 6. Policy 8A had few wins at iteration 1,000 but passed 8B by iteration 5,000. Thus, a result at 100 iterations does not predict the order of these policies later in training.

Each policy uses one seed. The learning rate decreases ten times more slowly than in a 1,000-iteration run, so equal iteration counts do not give equal training conditions.

## Experiment 9 — A direct bias towards confirmed letters

Even with the retention bonus, the agent often replaced a known green. The observation already records the correct letter in each green position. Experiment 9 adds a fixed positive value to that letter’s output score. The aim is to make known greens more likely without waiting for the network to learn this rule.

### Actor and training budget

The actor outputs a $5\times 26$ grid of logits, or scores before softmax. The green grid $C$ has the same shape. An entry $C_{i,c}$ is 1 when letter $c$ is a known green in position $i$, and 0 otherwise. Version 9A uses the original logits $z$. Version 9B uses $z' = z + 3C$ during both training and evaluation. Both versions keep 8B’s reward and the same PPO update.

Suppose CRANE gives a green E in position five. Add 3 to the E logit in that row. Leave the other 25 logits unchanged. Softmax then assigns more probability to E. If all 26 logits start equal, E’s probability increases from $\frac{1}{26}\approx3.85\%$ to $\frac{e^3}{e^3+25}\approx44.55\%$.

### Results with and without the bias

The bias shifts the softmax probabilities. Adding 3 multiplies E’s odds against each alternative by $e^3$, about 20. A different letter can still win if its network logit exceeds E’s logit by more than 3. On an empty board, $C$ is zero and the bias changes nothing. Both policies start from identical weights and train for 1,000 iterations. A second evaluation removes 9B’s bias but keeps its trained weights and full observation.

| Agent | Held-out games solved |
| --- | --- |
| 9A, trained without the green bias | 197/1,701 (11.58%) |
| 9B, trained with it | 293/1,701 (17.23%) |
| Same 9B weights, bias switched off for evaluation | 233/1,701 (13.70%) |

With the bias, 9B won 96 more games than 9A. Removing the bias from the trained 9B policy cost 60 wins. Its remaining 36-win lead compares networks trained under different conditions.

![The two 9B curves use identical weights at each checkpoint. The unbiased policy 9A improved from one held-out win at iteration 100 to 197 at iteration 1,000.](output/wordle-latex/figures/green-bias.png)

*Figure 11. The two 9B curves use identical weights at each checkpoint. The unbiased policy 9A improved from one held-out win at iteration 100 to 197 at iteration 1,000.*

### Limitations of copying greens

- Only about 14% of 9B’s guesses on evaluation answers were dictionary words. A nonword can reveal clues early, but it cannot win on the final turn.

## Experiment 10 — Dictionary-constrained guesses

Most of 9B’s guesses cannot win because they are absent from the dictionary. Experiment 10 restricts guesses to dictionary words. It keeps shared letter scores so that training on one word can affect others.

### Action space and policy

The actor keeps its 130 outputs, green bias and reward. Each dictionary word receives the sum of its five letter scores. The agent samples one word from the resulting distribution.

For APPLE, add the scores for A in position one, P in positions two and three, L in position four and E in position five. Softmax converts the word totals into probabilities.

This is the independent letter distribution conditioned on a dictionary word. Each word probability contains the same five softmax denominators. Those denominators cancel when we renormalise over legal words. The remaining expression uses the sum of the five logits.

$$
\pi(w\mid s)=
\frac{\exp\!\left(\sum_{i=1}^{5}z_{i,w_i}\right)}
{\displaystyle\sum_{u\in D}\exp\!\left(\sum_{i=1}^{5}z_{i,u_i}\right)}
\quad (w\in D).
$$

*Figure 12. The logit $z_{i,c}$ is the score for letter $c$ in position $i$. The 130 outputs of the character actor determine the probabilities of all 8,507 words in $D$.*

The dictionary restriction checks only word membership. It permits repeated guesses and words that conflict with known clues.

### Results at 1,000 iterations

During evaluation, the dictionary changes which guess the agent selects from its scores. During training, it also changes the sampled actions and their PPO probabilities.

The first two rows use the same weights. The last two use the same decoding rule. Each policy plays against the same 1,701 evaluation answers.

| How the agent trained | How it played | Held-out wins after 1,000 iterations |
| --- | --- | --- |
| Free letters (9B) | Free letters | 293 (17.23%) |
| Free letters (9B) | Dictionary | 460 (27.04%) |
| Dictionary (10) | Dictionary | 1,196 (70.31%) |

Dictionary decoding added 167 wins, from 17.23% to 27.04%. Training with the dictionary added another 736 wins, to 70.31%. The runs used the same initial weights, reward, green bias and budget of 2,048,000 guesses.

![Both agents chose from 8,507 words at evaluation. Only Experiment 10 used the dictionary during training.](output/wordle-latex/figures/dictionary.png)

*Figure 13. Both agents chose from 8,507 words at evaluation. Only Experiment 10 used the dictionary during training.*

### Limitations of the comparison

- The 736-win difference also includes a PPO change. The free-letter policy uses five adjusted advantages and five clipped ratios. The dictionary policy uses one advantage and one ratio per word. This comparison does not separate the effect of dictionary training from the PPO change.

## Experiment 11 — Excluding repeated guesses

The dictionary stops the agent from playing nonwords, but it still permits repeated guesses. An identical guess gives no new feedback. Experiment 11 first tests a no-repeat rule with fixed weights. A separate run then tests whether training with this rule improves performance.

### Action mask

The actor is the Experiment 10 checkpoint after 1,000 iterations. Its weights, green bias, reward and dictionary stay the same. Before each guess, the decoder sets the scores of previously played words to negative infinity. Softmax then gives those words zero probability and renormalises the remaining words. Greedy evaluation selects the remaining word with the highest score.

Let $G_t$ be the words already guessed. The remaining dictionary is $D_t$.

$$
D_t=D\setminus G_t,\qquad
\pi_{\mathrm{nr}}(w\mid s_t,G_t)=
\begin{cases}
\displaystyle\frac{\pi(w\mid s_t)}
{\sum_{u\in D_t}\pi(u\mid s_t)} & w\in D_t,\\[8pt]
0 & w\in G_t.
\end{cases}
$$

The mask uses only guess history. It does not remove words that conflict with green, yellow or grey clues. The environment, observation, actor and critic do not change.

### Results on the same answers

Both settings use greedy play, the same 1,701 held-out answers and a limit of five guesses. No network updates occur during this comparison.

| Evaluation rule | Wins / 1,701 | Win rate | Repeated guesses |
| --- | --- | --- | --- |
| Original dictionary policy | 1,196 | 70.31% | 90 |
| Exclude previous guesses | 1,250 | 73.49% | 0 |

The mask adds 54 wins, an increase of 3.17 percentage points. It retains every win from the original policy. The repeated-guess count includes each guess that repeats an earlier word in the same game.

### Example of a repeated guess

Against BRAKY, the first BRAXY guess finds four green letters. Its grey X rules out BRAXY as the answer. The original policy still selects BRAXY on both remaining turns.

| Turn | Original policy | No-repeat rule |
| --- | --- | --- |
| 1 | STALE | STALE |
| 2 | CRAIN | CRAIN |
| 3 | BRAXY | BRAXY |
| 4 | BRAXY | BRAKY — win |
| 5 | BRAXY — loss | Game complete |

The mask removes BRAXY after turn three. BRAKY then has the highest score among the remaining words, so the agent wins on turn four.

### Training with the no-repeat rule

A fresh policy trains for 1,000 iterations with the mask active on every turn. It starts from the same initial weights as Experiment 10. The answer split, 16 environments, reward, green bias and optimiser settings stay the same. Each iteration collects 2,048 guesses and runs four PPO epochs with minibatches of 256. This is a new training run, not fine-tuning of the finished policy.

The buffer stores up to four previous word indices beside each observation. PPO uses that recorded history when it recomputes probabilities and entropy. A win or fifth-turn loss clears the history. A rollout boundary does not. The advantage and return calculations stay the same.

The main comparison keeps no-repeat decoding on for both policies. Both play greedily against all 6,806 training answers and 1,701 held-out answers, with a five-turn limit. This isolates the effect of training with the rule from adding it only at evaluation.

| Policy with no-repeat evaluation | Training wins / 6,806 | Held-out wins / 1,701 |
| --- | --- | --- |
| Experiment 10, original training | 5,960 (87.57%) | 1,250 (73.49%) |
| Experiment 11, trained with no repeats | 5,900 (86.69%) | 1,217 (71.55%) |

Both policies made zero repeated guesses. Training with the rule gave 33 fewer held-out wins, a decrease of 1.94 percentage points. It solved 218 answers that the original policy missed, but failed on 251 that the original solved. It also gave 60 fewer training wins, a decrease of 0.88 percentage points.

The fixed-weight test shows a benefit from blocking repeats. This training run does not show an additional benefit from learning with that constraint. The stronger result remains the original Experiment 10 policy with no-repeat decoding.

A separate diagnostic removes the mask from the retrained policy. It then solves 1,059 held-out answers (62.26%) and makes 308 repeated guesses. This measures dependence on the rule. Normal evaluation and gameplay keep the mask on.

### Limitations of the no-repeat rule

- The training comparison uses one seed. Its result does not establish that training with the mask is generally better or worse.

- The mask prevents exact repeats but permits other unhelpful guesses. It does not enforce all known clues.

- The result uses one checkpoint and the same evaluation answers used during development. The 1,250 wins exceed the terminal-reward result by four games. That small gap does not establish a reliable ranking between the settings.

- The masked policy uses the board and guess history. The critic still receives only the 417 board features. It therefore estimates value without the complete guess history.

## Ablations — Sources of the improvement

With fixed weights, changing the decoder measures its effect during evaluation. With matched training settings, separate runs test how the action space affects learning.

### Removing the dictionary at evaluation

| Evaluation rule for the trained Experiment 10 policy | Wins / 1,701 | Win rate |
| --- | --- | --- |
| Dictionary, with green bias | 1,196 | 70.31% |
| Independent letters, with green bias | 137 | 8.05% |
| Dictionary, without green bias | 1,026 | 60.32% |

The STONE game shows how the decoding rules differ. Each row uses the board reached through the dictionary guesses in the right column. Both decoders then score that same board.

| Board after | Best letter in each slot | Highest-scoring word |
| --- | --- | --- |
| No guesses | STALE | STALE |
| STALE | STRNE | STINE |
| STALE, STINE | STENE | STONE |

On the final board, E scores higher than O in position three. Only three dictionary words match `ST_NE`. They are STANE, STINE and STONE.

The four common letters give the same contribution to each candidate. STONE beats STANE and STINE when O scores higher than A and I. E does not enter this comparison because STENE is absent from the dictionary.

The dictionary limits the available combinations. The network still ranks them. STONE was a legal guess throughout training but never a training answer.

![The word-level policy repeated ISSUE. The dictionary-trained character policy solved STONE in three turns. The two games illustrate behaviour under different training conditions.](output/wordle-latex/figures/stone.png)

*Figure 14. The word-level policy repeated ISSUE. The dictionary-trained character policy solved STONE in three turns. The two games illustrate behaviour under different training conditions.*

These evaluations keep the network weights fixed. They measure how much the trained policy depends on each component. They do not show how a policy trained without that component performs.

### Reward and green bias

The reward’s effect depends on the green bias. With dictionary training and the bias, the terminal reward gave the highest observed win rate. Without the bias, the terminal reward produced only one evaluation win.

The discovery reward pays for new clues. The later reward adds absent-letter and repeated-yellow penalties, plus the retention bonus. The terminal reward pays only for a win or loss. All three use the same coloured feedback in the observation.

#### Early performance

At iteration 100, these runs use one advantage and one clipped ratio per guess. Each run follows a 1,000-iteration schedule. Evaluation uses dictionary decoding on all 1,701 excluded answers. A dash marks an untested condition.

| Reward and green bias | Trained on free letters | Trained on dictionary words |
| --- | --- | --- |
| Original discovery reward, no bias | 22 wins (1.29%) | 39 wins (2.29%) |
| Later reward, +3 bias | 120 wins (7.05%) | 284 wins (16.70%) |
| Win or loss only, no bias | — | 1 win (0.06%) |
| Win or loss only, +3 bias | — | 29 wins (1.70%) |

| Reward with dictionary training and green bias | Wins at iteration 100 |
| --- | --- |
| Later reward | 284 |
| Terminal reward | 29 |
| Difference | 255 |

#### Performance after 1,000 iterations

| Reward with dictionary training | No green bias | With green bias |
| --- | --- | --- |
| Terminal | 1 (0.06%) | 1,246 (73.25%) |
| Discovery | 887 (52.15%) | 1,232 (72.43%) |
| Later | 962 (56.55%) | 1,196 (70.31%) |

![Held-out win rates for six dictionary-trained policies. Each panel uses the same scale. The terminal-reward policy remained near zero without the green bias.](output/wordle-latex/figures/reward.png)

*Figure 15. Held-out win rates for six dictionary-trained policies. Each panel uses the same scale. The terminal-reward policy remained near zero without the green bias.*

The terminal reward wins this comparison only when the green bias is present. With that bias, the discovery reward is 14 wins behind. These runs do not show a reliable difference between the two rewards.

### Controlling for credit assignment and clipping

| Training action space | Advantage and clipping | Wins / 1,701 |
| --- | --- | --- |
| Free letters | Per-letter credit and ratios | 460 |
| Free letters | Shared credit, per-letter ratios | 379 |
| Free letters | Shared credit, joint ratio | 492 |
| Dictionary | Shared credit, joint ratio | 1,196 |

All three free-letter policies use dictionary decoding at evaluation. Their scores differ by 113 wins. The best still loses to dictionary training by 704 wins under the same joint PPO update.

### Per-letter credit with dictionary training

The dictionary policy can also use per-letter credit. Its letter probabilities depend on the earlier letters in the word. The table gives wins on the 1,701 evaluation answers after 1,000 iterations. A dash marks an untested condition.

| Dictionary training | Shared credit, joint ratio | Shared credit, per-letter ratios | Per-letter credit and ratios |
| --- | --- | --- | --- |
| Experiment 5 reward, no bias | 994 (58.44%) | — | 343 (20.16%) |
| Later reward, +3 bias | 1,196 (70.31%) | 1,156 (67.96%) | 1,062 (62.43%) |

Per-letter credit and ratios gave fewer wins under both rewards. With the Experiment 5 reward, the loss was 651 wins. That row changes the credit and the ratios together. Under the later reward, the ratios cost 40 wins and the credit cost another 94. Free-letter training gave the opposite result for credit, with 460 wins against 379.

### Dictionary training with the discovery reward

| Policy with the discovery reward | Wins / 1,701 | Win rate |
| --- | --- | --- |
| Free-letter training, dictionary evaluation | 36 | 2.12% |
| Dictionary training | 887 | 52.15% |
| Dictionary training and green bias | 1,232 | 72.43% |

## Discussion and limitations

SLANE shows why sampling and greedy evaluation can look different. A string that training rarely samples can be the greedy choice on every turn. STONE shows how the dictionary changes this choice. It removes competing combinations that are not legal words.

The green bias gave the largest improvement under the terminal reward, from 1 to 1,246 wins. Under the discovery reward, it increased wins from 887 to 1,232. Dictionary training added 851 wins with the discovery reward and 704 with the later reward under matched PPO settings. Each effect depends on the other components. These gains cannot be added together.

The terminal-reward policy solved 5,826 of 6,806 training answers and 1,246 of 1,701 evaluation answers. These win rates are 85.60% and 73.25%. The original dictionary policy with no-repeat decoding solved 5,960 training answers (87.57%) and 1,250 evaluation answers (73.49%). Training with the no-repeat rule gave 5,900 training wins (86.69%) and 1,217 evaluation wins (71.55%). All evaluation answers remained legal guesses before each game.

- Each comparison uses one training seed. Repeated checks on the evaluation answers during development reduce their value as an independent test. The small gaps between the best settings do not establish a reliable ranking.

- The study does not compare PPO with a solver that removes answers inconsistent with the clues. It therefore tests changes to this agent but does not establish its performance against a standard Wordle solver.

### Code and data

The code and results are in the [Wordle Agent repository](https://github.com/rkj26/wordle-agent). The dictionary actor is in `experiment10/agent_v10.py`. The file `research-notes.md` records the observation format, rollout calculations and board tests.

The learning curves use `feedback_probes/learning.csv` and `feedback_probes/dictionary.csv`. Experiment 11’s no-repeat test is in `experiment11/no_repeat.py`. Its results are in `experiment11/no_repeat_games.csv` and `experiment11/no_repeat_summary.csv`. The file `experiment11/playback.csv` records the other fixed-weight evaluations. The reward comparisons use `runs/11/win_rates.csv`. The longer runs use `runs/10k/win_rates.csv`. This article excludes the separate controlled reruns.

The retraining code is in `experiment11/agent_v11.py`, `experiment11/trainer_v11.py` and `experiment11/train_no_repeat.py`. Final scores and guess sequences are in `runs/11_no_repeat/scores.csv` and `runs/11_no_repeat/games.csv`.
