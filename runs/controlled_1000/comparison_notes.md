# Wordle PPO at 1,000 iterations

15 of 44 policies finished. 23 of 72 comparisons ready.

Every policy starts from fresh weights. Each sees 2,048,000 guesses and gets 32,000 optimiser updates. I score one greedy game per answer, with a five-guess limit. Only iteration 1,000 enters these notes.

The first test changes how many words I can guess while keeping the same 16 training answers. The next changes how many answers I train on while keeping all 8,507 guesses. The original four are RIVER, SMILE, STONE and TIGER. In the all-20 control they are familiar answers. The original eight are the subset in the environment tests. The full split has 6,806 training and 1,701 held-out answers.

I use the same decoder within a training comparison wherever possible. The word-ID and summed-letter heads both choose one legal word. The GRU mask operates on prefixes. Switching a decoder or bias at evaluation reuses the same weights. Each contrast is conditional on the other settings. One seed cannot tell us the variability across seeds.

## Paired results

### Expand legal guesses from 20 to 8,507 — 1_small → 1_wide

On 4 answers (original_four), 1_small with word_id decoding solved 1. 1_wide with word_id decoding solved 0. That gives 1 fewer wins (-25.00 percentage points).

### Expand training answers from 16 to 6,806 — 1_wide → 1_expanded

On 1,701 answers (held_out), 1_wide with word_id decoding solved 1. 1_expanded with word_id decoding solved 1. That gives the same win count (+0.00 percentage points).

### Replace word IDs with summed letter scores — 1_expanded → terminal

On 1,701 answers (held_out), 1_expanded with word_id decoding solved 1. terminal with dictionary decoding solved 4. That gives 3 more wins (+0.18 percentage points).

### Allow arbitrary letters during training — terminal → free_terminal

On 1,701 answers (held_out), terminal with dictionary decoding solved 4. free_terminal with dictionary decoding solved 1. That gives 3 fewer wins (-0.18 percentage points).

### Pay for new discoveries — free_terminal → 3

On 1,701 answers (held_out), free_terminal with free decoding solved 0. 3 with free decoding solved 5. That gives 5 more wins (+0.29 percentage points).

### Require dictionary words in training — 3 → 3_dict

On 1,701 answers (held_out), 3 with dictionary decoding solved 41. 3_dict with dictionary decoding solved 915. That gives 874 more wins (+51.38 percentage points).

### Add green bias to terminal reward — terminal → terminal_bias

On 1,701 answers (held_out), terminal with dictionary decoding solved 4. terminal_bias with dictionary decoding solved 1,198. That gives 1194 more wins (+70.19 percentage points).

### Add green bias to discovery reward — 3_dict → 3_dict_bias

On 1,701 answers (held_out), 3_dict with dictionary decoding solved 915. 3_dict_bias with dictionary decoding solved 1,199. That gives 284 more wins (+16.70 percentage points).

### Add discovery reward with legal guesses — terminal → 3_dict

On 1,701 answers (held_out), terminal with dictionary decoding solved 4. 3_dict with dictionary decoding solved 915. That gives 911 more wins (+53.56 percentage points).

### Add discovery reward with green bias — terminal_bias → 3_dict_bias

On 1,701 answers (held_out), terminal_bias with dictionary decoding solved 1,198. 3_dict_bias with dictionary decoding solved 1,199. That gives 1 more wins (+0.06 percentage points).

### Charge 0.02 for absent letters — 3 → absent

On 1,701 answers (held_out), 3 with free decoding solved 5. absent with free decoding solved 7. That gives 2 more wins (+0.12 percentage points).

### Charge 0.02 for misplaced letters repeated in place — absent → yellow

On 1,701 answers (held_out), absent with free decoding solved 7. yellow with free decoding solved 5. That gives 2 fewer wins (-0.12 percentage points).

### Charge 0.05 for breaking a green — yellow → 5

On 1,701 answers (held_out), yellow with free decoding solved 5. 5 with free decoding solved 137. That gives 132 more wins (+7.76 percentage points).

### Clip each position separately — 5 → 5_clip

On 1,701 answers (held_out), 5 with free decoding solved 137. 5_clip with free decoding solved 126. That gives 11 fewer wins (-0.65 percentage points).

### Subtract other letters’ immediate rewards — 5_clip → 6

On 1,701 answers (held_out), 5_clip with free decoding solved 126. 6 with free decoding solved 132. That gives 6 more wins (+0.35 percentage points).

### Raise the fixed green penalty to 0.125 — 6 → 7b

On 1,701 answers (held_out), 6 with free decoding solved 132. 7b with free decoding solved 44. That gives 88 fewer wins (-5.17 percentage points).

### Apply dictionary at evaluation — 3 → 3

On 1,701 answers (held_out), 3 with free decoding solved 5. 3 with dictionary decoding solved 41. That gives 36 more wins (+2.12 percentage points).

### Apply dictionary at evaluation — terminal → terminal

On 1,701 answers (held_out), terminal with free decoding solved 0. terminal with dictionary decoding solved 4. That gives 4 more wins (+0.24 percentage points).

### Apply dictionary at evaluation — terminal_bias → terminal_bias

On 1,701 answers (held_out), terminal_bias with free decoding solved 100. terminal_bias with dictionary decoding solved 1,198. That gives 1098 more wins (+64.55 percentage points).

### Apply green bias at evaluation — terminal_bias → terminal_bias

On 1,701 answers (held_out), terminal_bias with free_bias_off decoding solved 44. terminal_bias with free decoding solved 100. That gives 56 more wins (+3.29 percentage points).

### Apply green bias at evaluation — terminal_bias → terminal_bias

On 1,701 answers (held_out), terminal_bias with dictionary_bias_off decoding solved 934. terminal_bias with dictionary decoding solved 1,198. That gives 264 more wins (+15.52 percentage points).

### Apply green bias at evaluation — 3_dict_bias → 3_dict_bias

On 1,701 answers (held_out), 3_dict_bias with free_bias_off decoding solved 76. 3_dict_bias with free decoding solved 140. That gives 64 more wins (+3.76 percentage points).

### Apply green bias at evaluation — 3_dict_bias → 3_dict_bias

On 1,701 answers (held_out), 3_dict_bias with dictionary_bias_off decoding solved 995. 3_dict_bias with dictionary decoding solved 1,199. That gives 204 more wins (+11.99 percentage points).

[All observed scores](win_rates.csv) | [One-change comparisons](comparisons.csv) | [Progress](progress.csv) | [Settings](policies.csv)
