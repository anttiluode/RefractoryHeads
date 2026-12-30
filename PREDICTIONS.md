# Predictions (written before any run, 29 Dec 2026)

Rule, from ReturnToGeometricNeuron: a unit beats when it has forgotten its last beat. Per attention head h of
frozen Qwen3-1.7B (28 x 16 = 448 heads), per generated token t:

- drive a_h(t) = |o_h(t)| / median over the prompt of |o_h|   (o_h = the head's 128-dim output, before o_proj)
- memory m_h decays by exp(-1/tau) per token, tau = 4
- beat: m_h < theta (0.15) and a_h > kappa (1.0)  ->  m_h <- 1
- gate: the head's output is multiplied by 1 - alpha * m_h (refractory: suppressed after a beat, recovering)

Refractory length tau ln(1/theta) = 7.6 tokens.

Arms: clean (alpha 0, beats only recorded), refractory alpha 0.5 and 1.0, a matched null (each head's alpha 0.5 gate
series replayed with a random circular shift, same duty, unlocked from content), and a metronome (kappa < 0, all heads
in phase, alpha 0.5); an alpha 0.25 arm added after the smoke test showed alpha 1.0 breaks the text (NLL > 6).

Measures: synchrony chi^2 = Var_t(P) / mean_h Var_t(s_h) with P the fraction of heads beating; peak-to-mean power of
P's spectrum; the same for a punctuation/newline series of the text; NLL of the text under the clean model.

My guesses:
1. Heads do not synchronize on their own: chi(alpha 1) - chi(clean) < 0.05. Their coupling through the residual
   stream is weak next to their content drive.
2. The text does not take on a rhythm at ~8 tokens in the refractory arms (no spectral peak above the clean arm's).
3. Refractory alpha 0.5 costs less NLL than the matched null (content-locked suppression hurts less than unlocked).
4. The metronome visibly breaks the text at its period.

Change before the full run: a smoke test showed every head beating together at the first generated token (all
memories started at 0), which alone makes a period-8 population rhythm. Memories now start at random values (fixed
seed) in every arm except the metronome, and all measures skip the first 32 tokens.

## Second probe: hearing (hear.py), written before it ran

The geometric neuron's coupling: a heard beat enters the listener's memory like its own. Here each layer's heads hear
the fraction f of heads in the layer below that beat at this token: m <- clamp(m + w f, 0, 1). w > 0 is the
geometric neuron's one sign (a heard beat makes the listener refractory, it delays). w < 0 is the opposite sign
(a heard beat erases memory, it advances the listener), added only as a contrast. alpha 0.5, w = +-3, +-8.

Pulse-coupled oscillator theory (Mirollo-Strogatz for advancing pulses; van Vreeswijk et al. for delaying ones)
predicts: 5. w < 0 synchronizes (chi rises well above refr05's 0.008). 6. w > 0, the geometric neuron's sign,
does not; if anything it spreads the heads apart (chi at or below refr05).

## Third probe: lagged hearing (written before the run, 2026-12-29)

`hear.py` turned out to couple in depth (layer l+1 hears layer l on the same token), which gave within-token
avalanches at w < 0. `hear_lag.py` couples in time instead: at token t every head's memory gets
m += w * P(t-1), where P(t-1) is the fraction of all 448 heads that beat on the previous token. Weak weights:
w = +0.3, +0.8, -0.3, -0.8, -2; alpha 0.5; same prompts, seeds and initial phases.

7. w < 0 (a heard beat advances the listener): the clocks phase-lock. chi^2 rises above 0.03 at w = -0.8 while the
   ISI CV stays below 0.3 (still clocks, now in step). If chi^2 rises with CV high, it is ignition again, not locking.
8. w > 0: chi^2 stays at or below the uncoupled value (about 0.008) and the CV rises.
9. Even if the heads lock, no peak appears at the beat period in the text's punctuation.

### Outcome of the third probe (added after the run)

- 7 failed. w < 0 did not lock: chi^2 0.012 (-0.3), 0.014 (-0.8); at -2 the refractory period vanishes (duty 0.99).
- 8 failed, and this is the result: w = +0.8 locks the clocks. chi^2 0.175 (0.16-0.20 on all 4 prompts), CV 0.13,
  rate halves, the population beats together every 16 tokens. w = +0.3 gives 0.042.
- 9 held: no peak at 16 tokens in the punctuation series.

## Fourth probe: modes over many seeds (`modes.py`, written before the run, 2026-12-29)

Prompted by reading the texts in eeg.html: coordinated suppression seemed to flip the village story into Qwen3's
assistant / riddle-solver voice ("Wait, the user is asking...", Chinese assistant text), while the shuffled null
stayed fiction. Three narrative prompts (the village prompt plus two new ones), six arms (clean, refr05, null =
refr05's own gates shifted in time per head, metro05, time hearing +0.8, depth hearing +8), 10 sampling seeds each,
192 tokens, temperature 0.8. Assistant-mode onset = first generated token at which a fixed marker list matches
(the user / Wait, / riddle / the answer / the question / significance / symboli / Let me / I need to / Okay, so /
maybe the story / analy / any CJK character). The list is fixed here and not tuned on the outputs.

10. Assistant-mode rate (share of runs with an onset) is higher in the coordinated arms (metro05, time +0.8,
    depth +8) than in the null, and higher in refr05 than in the null. Clean is lowest or tied with the null.
11. Precursor: in the 8 tokens before an onset, mean suppression (1 - gate, all 448 heads) is higher than in
    matched windows at the same token positions in runs of the same arm and prompt that have no onset by then.
    Permutation test over runs, one-sided 5%.
12. Exploratory, no threshold: which layers carry the pre-onset excess suppression.

Added during the run, before its results were read in full (after Gemini's review and a first look at 7 village
seeds, which showed exam-style questions in clean and null runs too): a seventh arm, `const`, multiplies every head
by refr05's mean gate on every token (the same amount of dimming, no pattern). Also an exploratory five-way mode
label per run, no threshold: loop (over half of 4-grams repeated), Chinese (any CJK), thinking monologue
(Okay, so / Wait, / Let me / I need to / Hmm), exam or riddle (riddle / the answer / the question / significance /
options lines A. B.), prose (none of these). First matching label in that order.

### Outcome of the fourth probe (added after the run)

- 10 failed: assistant/question onsets in 0.50 of clean runs, 0.40-0.57 in every gated arm (n = 30 each).
- 11 failed: no excess suppression before onsets in any arm (p 0.24-1.00). Metronome gates are identical across
  runs, so its test is empty.
- 12: no layer stands out.
- Exploratory: verbatim loops in 3/30 clean runs, 0/180 dimmed runs (const included).

## Fifth probe: where the dimming happens (written before the run, 2026-12-29)

Prompted by Antti's laminar picture (stable deep layer 6b, labile apical tufts in layer 1) and Gemini's version of
it. The same refractory rule, confined to a band of 10 of the 28 layers: bottom 0-9, middle 9-18, top 18-27, at
alpha 0.5 (bottom, top) and 1.0 (all three). Same 3 prompts, 10 seeds, temperature 0.8 and 192 tokens as the fourth
probe, so clean and all-layer refr05/refr10 runs are the references (refr10 = all layers, alpha 1.0, is run fresh
here for the same seeds). Measures: NLL of the generated text under the clean model (fluency), verbatim loops, the
five-way mode label, and the mean gate (to check the dimming is matched between bands).

13. Bottom-band gating hurts fluency more than top-band gating at the same alpha: mean NLL bot10 > top10 and
    bot05 > top05, on at least 2 of 3 prompts each.
14. Top-band gating still breaks verbatim loops: 0 loops in top05 and top10 (clean had 3 of 30).
15. Exploratory, no threshold: whether any band moves the mode mix away from clean's.

Added during the run, before any band result was read (after Gemini's review): two static arms, `cbot10` and
`ctop10`, each multiplying its band by the mean gate of the matching bot10 / top10 run (same seed and prompt),
every token, no rhythm. And a diversity measure: distinct 4-grams pooled over the 10 seeds of a prompt.

16. Exploratory, no threshold: static and rhythmic gating in the same band give similar NLL, loops and diversity
    (the fourth probe found const matched every rhythmic arm).

### Outcome of the fifth probe (added after the run)

- 13 failed: matched NLL. bot10 1.59 vs top10 1.60 (paired p 0.95), bot05 0.93 vs top05 0.99 (p 0.48); bottom
  higher on 1 of 3 prompts at each alpha.
- 14 held: top05 and top10 0 loops of 30 each (ctop10 also 0).
- 15: bottom gating at alpha 1.0 moved the mix toward thinking monologue and Chinese (18 of 30 vs 9 clean).
- 16: static = rhythmic at the top (NLL 1.56 vs 1.60, p 0.62); at the bottom static cost far less (0.88 vs 1.59,
  p < 0.001).
- Not predicted: diversity, top 0.90-0.94 vs bottom 0.62-0.69 on every prompt at alpha 1.0.

## Sixth probe: is it the sink layers? (written before the run, 2026-12-29)

The fifth probe found that rhythmic gating of layers 0-9 at alpha 1.0 degrades the text (diversity 0.66, thinking
and Chinese 18/30, NLL 1.59) while the same mean dimming held constant does not (0.88). Candidate: Qwen's attention
sinks and massive activations reportedly start around layers 5-6. Split the band: rhythmic alpha 1.0 on layers 0-4
(`b04`) and 5-9 (`b59`), plus static versions at each band's own mean gate (`cb04`, `cb59`). Same prompts, seeds,
temperature and length. Before the run, `sinks.py` measures each layer's mean attention to token 0 on the three
prompts (clean model), as an independent check of where the sinks are in Qwen3-1.7B.

17. If the sinks are the mechanism: b59 reproduces most of bot10's damage and b04 does not. NLL b59 > b04 and
    diversity b59 < b04, on at least 2 of 3 prompts each.
18. Both static versions stay near clean (NLL below 1.0).

Note added after `sinks.py`, before the band run: in Qwen3-1.7B attention to token 0 jumps at layer 3 (0.04 at
layer 2, 0.66 at layer 3) and is highest in layers 20-27 (0.61-0.74), the top band that tolerated flicker. So both
halves of the split contain sink layers (0-4 holds the onset), and "sink heads flickering" cannot by itself explain
why the bottom band is fragile and the top is not. Prediction 17 is run as written; the onset reading would instead
predict b04 >= b59 in damage.

### Outcome of the sixth probe (added after the run)

- 17 failed in the opposite direction: b04 NLL 1.42 vs b59 1.03 (higher on 3/3 prompts, paired p < 0.001),
  diversity lower on 3/3. The onset reading (b04 >= b59) held.
- 18 held: cb04 0.81, cb59 0.95. Rhythm hurts in 0-4 (1.42 vs 0.81, p < 0.001), not in 5-9 (1.03 vs 0.95, p 0.27).
- Not predicted: both 0-4 arms move 13/30 runs into the thinking monologue.

## Seventh probe: is it the clock heads? (written before the run, 2026-12-29)

Flickering layers 0-4 (rhythmic, alpha 1.0) cost NLL 1.42 and pushed runs into the thinking monologue; layers 5-9
cost 1.03. Layers 0-4 hold both the sink onset (layer 3) and most of ClockToContent's clock family (13 of its 32
heads: (0,0) (0,2) (0,4) (0,13) (1,2) (1,3) (1,7) (1,9) (1,14) (2,4) (2,12) (2,13) (3,7), found on induction text
in part 1 of ClockToContent, not chosen here). Four arms, alpha 1.0, same prompts, seeds, temperature and length:
`clk` the rule on those 13 heads only; `rnd` on 13 non-clock heads from layers 0-4 with the same count per layer,
redrawn for every run (seed 5000 + s); `nonclk` on the other 67 heads of layers 0-4; `cclk` the 13 clock heads
held at clk's own mean gate.

19. Clock heads matter more than matched random heads: NLL clk > rnd on at least 2 of 3 prompts, paired p < 0.05.
20. Clock heads are needed for the 0-4 damage: nonclk (67 heads, five times the dimming of clk) costs less than
    b04 (all 80): NLL nonclk < b04, paired p < 0.05.
21. Static clock heads stay near clean (NLL below 1.0).
If 19 and 20 fail, the 0-4 damage is spread over the early heads, and the sink onset or plain early-layer
fragility remain open.

### Outcome of the seventh probe (added after the run)

- 19 failed: clk 0.86 vs rnd 0.95 (paired p 0.34; clk higher on 1/3 prompts).
- 20 failed: nonclk 1.51 vs b04 1.42 (p 0.19; nonclk higher on 3/3).
- 21 held: cclk 0.88.
- Not predicted (count added after the run, from Observer Claude's reading): doubled words, 0/30 runs for clk,
  6/30 rnd, 27/30 nonclk, 25/30 b04, 0-1/30 for every static arm.

## Eighth probe: whose typos? (written before the run, 2026-12-29)

No gating. 30 story openings: the prompt plus the first 60 words that clean or statically dimmed Qwen wrote before
any mode marker (10 per prompt). Each in two versions: as written, and with a word doubled at 6 places ("the the";
about 1 in 10 words, the density of the worst flicker runs, positions fixed by seed). Three framings, one sample
each at temperature 0.8, seed 7000 + story:
- `plain`: raw text continuation, as in all earlier probes (192 tokens).
- `user`: chat template, the user's turn is "Continue this story:" plus the opening (384 tokens, thinking on).
- `own`: chat template, user "Write a short story.", the opening as Qwen's own earlier assistant turn, then user
  "Continue." (384 tokens, thinking on).
Measured: any error talk (typo, grammar, mistake, error, duplicat, repeat); in sentences with error talk, who is
blamed: self (I, my, me, apolog, sorry) or other (user, you, your); for `plain`, the mode markers of `analyze_modes.py`.

22. Stutter alone moves plain continuation out of the story: marker rate with doubles > without, and error talk
    appears in at least 5 of 30 stuttered plain runs (vs at most 1 clean).
23. In `user`, errors are blamed on the user/text (other > self).
24. The role tag acts as an efference copy: in `own`, among runs that talk about errors, self-blame is the majority.
If 24 fails (Qwen blames the user for text tagged as its own), the role tag does not carry authorship.

## Ninth probe: L0H3, the "now" head (preregistered by Observer Claude, 2026-12-29 20:25; copied here before any run)

Found post hoc on CPU from the seventh probe's saved data. Doubled-token measure: regex \b(\w+) \1\b, excluding
had/that/is/very; a run counts if it has at least one. Of the 10 random 13-head sets in `rnd` (seed 5000+s, the same set
on all 3 prompts), only seeds 1 and 3 double, on all 3 prompts each; the other 8 sets never do. The only head in both
doubling sets and in none of the 8 clean sets is L0H3. On a clean story L0H3 attends to its own position (0.96, mean
look-back 0.2 tokens); previous-token score rank 52/80, duplicate-token score rank 71/80. Duplicate-token heads (L1H15,
L2H11, L2H3, L1H8, L2H10, L3H11, L4H13) do not line up with doubling (seed 7 holds L1H15+L1H8+L2H11 and has 0), so that
guess is dropped. Side check: the top 10 previous-token heads in layers 0-4 are all ClockToContent clock heads.
L0H3 was picked after seeing the data, so it needs this fresh test.

Arms (alpha 1.0, refractory rule, same 3 prompts, seeds 0-9, temperature and length as the seventh probe):
- `h03`: the rule on L0H3 only
- `h0rnd`: the rule on ONE other layer-0 non-clock head, redrawn per seed (rng 6000+s), never L0H3
- `nonclkm`: the 66 non-clock heads of layers 0-4 minus L0H3

- P-L0H3-a: h03 doubles in >= 10/30 runs; h0rnd in <= 3/30.
- P-L0H3-b: nonclkm doubles in <= 8/30 runs (nonclk with L0H3 was 27/30).
- Report only: NLL of each arm, and proofreader turns ("grammar|typo|mistake|fix the|mixed up|incorrect").
If a fails: L0H3 alone isn't enough. If b fails: other heads can double too; L0H3 isn't required.

### Outcome of the eighth probe (added after the run; attribution read from the error sentences, not only the regex)

- 22 failed: plain error talk 2/30 with doubles vs 2/30 without; markers 11 vs 13. Instead the stutter is copied:
  7/30 stuttered plain runs write new doubles, 0/30 clean.
- 23 held: user framing, errors blamed on the user in 4 runs, on the model in 0.
- 24 failed: own framing, error talk in 6/30 stuttered runs, the user blamed in 3 (runs 13, 17, 25), self-blame in 0/30.

### Outcome of the ninth probe (added after the run)

- P-L0H3-a held: h03 doubles in 27/30 runs (32.5 per 1k words); h0rnd in 0/30 (heads drawn: 12,15,10,7,15,6,15,6,6,7).
- P-L0H3-b held: nonclkm doubles in 0/30 (nonclk 27/30).
- Report only: NLL h03 1.31, h0rnd 0.77, nonclkm 0.91, nonclk 1.51 (h03 - h0rnd +0.54, p < 0.001;
  nonclkm - nonclk -0.60, p < 0.001). Proofreader turns h03 5/30, h0rnd 0, nonclkm 0, nonclk 7.

## Tenth probe: what L0H3 does (preregistered by Observer Claude, hi.txt 2026-12-30 07:58 Helsinki; copied before any GPU run)

Same prompts, seeds 0-9, T_GEN 192, temperature 0.8 as modes.py. (Observer's note: `nonclkm` already is the
"keep L0H3 clean" test in gate form; patching activations from a separate clean run does not work in free
generation, since the texts diverge, so the causal version is teacher-forced, C below.)

- A. `ch03`: L0H3 only, gate fixed at its own mean gate from the matching h03 run.
  P-T1: doubles in <= 3/30 runs, NLL <= 0.85.
- B. `sh03`: L0H3 only, h03's own gate sequence for that prompt and seed, permuted over steps (rng 7000+s).
  P-T2: doubles in >= 10/30 (switching off itself does the damage, not its timing). Observer is least sure of this one.
- C. Teacher-forced knockout, no sampling: on the 30 clean texts, at each generated position k, L0H3's gate set to 0
  for that one forward pass only; read P(next token == current token). Compared with clean, and with the same
  knockout on each other layer-0 non-clock head.
  P-T3: L0H3 knockout raises mean P(repeat) >= 3x over clean; no other layer-0 head raises it >= 1.5x.
- D. (CPU, Observer) L0H3's gate at doubled steps in the saved h03 runs lower than at other steps
  (Mann-Whitney p < 0.01), median at doubled steps < 0.5.
Reported only: NLL and mode labels for A and B.

### Outcome of D (Observer Claude, CPU, `l0h3/gate_at_doubles.py`, posted before A-C ran)
185 doubled word-token steps in 26 of 30 h03 runs. L0H3's gate at doubled steps: median 0.22 (mean 0.31); at other
steps median 0.63 (mean 0.59); Mann-Whitney p = 1e-28. P-T4 held. Doubles per 1000 steps: gate 0 (the step right
after L0H3 fired) 137; 0.01-0.25: 56; 0.25-0.5: 20; 0.5-0.75: 17; 0.75-1: 14. Correlational.
Implementation note for C (before it ran): `tf_knockout.py` decodes each clean text with a KV cache, batch of 13 rows
(clean + 12 single-head knockouts: L0H3 and the 11 other layer-0 non-clock heads). The knockout zeroes the head's
o_proj input slice for the current pass only; after each step the knocked rows' newest KV is overwritten with the clean
row's, so every knockout sees a clean past. P(repeat) is read at each of the 192 generated positions.

### Outcome of the tenth probe, A-C (added after the runs)
- P-T1 held: ch03 doubles 0/30, NLL 0.81.
- P-T2 held: sh03 doubles 28/30 (34.4 per 1k words), NLL 1.22. Gate replay checked: same values and mean as h03.
- P-T3 held: one-pass knockout of L0H3 raises mean P(repeat) 7.0x (0.0206 -> 0.1438), higher on 29/30 texts,
  median per-text ratio ~3900x; each of the 11 other layer-0 non-clock heads 1.00x (per-text medians 1.00-1.07).

## Eleventh probe: does L0H3 push the current token down directly? (Observer Claude, CPU; prediction posted in hi.txt 2026-12-30 09:22 Helsinki, result 09:23)

Qwen3-1.7B ties its input and output embeddings, so a token's own embedding read through the unembedding should favour
predicting that same token. Guess: L0H3 writes the correction ("don't say what you are reading") directly.
Method (`l0h3/unembed.py`): layer 0 only, the 30 clean texts. For each position, a component c (the embedding e_t, or
one layer-0 head's output through its o_proj slice) is scored as W_U(gamma*c), gamma = final norm weight. The current
token's percentile among 20,000 random vocabulary ids. Direct path only.
- P-U1 (premise): e_t puts the current token in the top 1% at >= 90% of positions.
- P-U2: L0H3 puts the current token below the median at >= 80% of positions, mean percentile <= 10%.
- P-U3: L0H3 has the lowest mean current-token percentile of the 16 layer-0 heads.

### Outcome
6,300 positions. P-U1 held: e_t, mean 100.0%, top 1% at 100% of positions. P-U2 failed: L0H3 mean 34.5%, median 28.8%,
below the median at 69%. P-U3 failed: lowest are L0H12 20.0%, L0H7 33.9%, then L0H3 34.5%. L0H12 and L0H7 gave 1.00x
in the tenth probe's one-pass knockout.
