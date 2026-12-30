# RefractoryHeads

Edit: Check the html page: https://anttiluode.github.io/RefractoryHeads/eeg.html 

![pic](pic.png)

## The main finding: one head in layer 0 tells the model "this token is already written"

Ten probes and over a thousand generated texts later, the sharpest result here is not about rhythm. It is about one head.
Qwen3-1.7B's **layer 0, head 3 (L0H3)** attends to the token the model is on (0.96 of its attention) and passes that on.
The rest of the model uses it to avoid writing the current token again:

| what is done to L0H3 (nothing else touched) | runs with doubled words ("the the") | fluency cost (NLL, clean 0.77) |
|---|---|---|
| switched on and off by the refractory rule (0.1% of all head output) | **27 / 30** | 1.31 |
| one other layer-0 head, the same treatment | 0 / 30 | 0.77 |
| held steady at the same average dimming | **0 / 30** | 0.81 |
| its own on/off values, shuffled in time | 28 / 30 | 1.22 |
| left out while the other 66 early heads flicker | 0 / 30 (27 / 30 with it) | 0.91 (1.51 with it) |

Causal test, no sampling: on clean text, switching L0H3 off for a **single forward pass** (with an untouched past)
makes "the next token equals the current one" **7 times** more likely (0.021 -> 0.144, on 29 of 30 texts). Each of the
other 11 tested layer-0 heads: no change. Steady dimming is harmless; what breaks the text is L0H3 being off at the
moment of a step. It is a one-step efference copy, in one head. Nothing like it carries authorship further: shown its
own earlier chat turn with typos in it, Qwen notices them and blames "the user", never itself (0 of 30).

How we got there, and the probes that failed on the way (the clock heads, the attention sinks, the "emerging
personalities"), are below: [one head](#one-head-l0h3-the-now-head), [whose typos](#whose-typos-the-role-tag-does-not-carry-authorship).
L0H3 was found by Observer Claude from saved runs, then tested on fresh runs against pass lines written down first
([PREDICTIONS.md](PREDICTIONS.md), ninth and tenth probes).

## The original question

**Give every attention head of a frozen language model the geometric neuron's rule: it beats only when it has
forgotten its last beat. Does the model start to have rhythm?**

Not in its text. Inside, yes. Alone, the 448 heads become 448 independent clocks (about 10 tokens each). The
geometric neuron's own coupling (a heard beat enters the listener's memory like its own, so it can only delay) does
two opposite things depending on where the beat is heard:

- **heard through depth** (layer l+1 hears layer l on the same token): layers alternate and timing becomes irregular,
  with no synchrony;
- **heard through time** (every head hears the whole population's previous token): the clocks **cluster**. Each head
  beats every 16 tokens (CV 0.13), and the population bursts every ~5 tokens with up to 138-204 of 448 heads at once,
  roughly three groups taking turns (chi^2 0.175, against 0.008 uncoupled, on all four prompts). The rule does this
  by itself: the same equations driven by coin flips give the same synchrony (see the third probe).

That is the classic result that inhibition, not excitation, synchronizes when the signal arrives with a delay (van
Vreeswijk, Abbott and Ermentrout 1994). The opposite sign gives within-token avalanches through depth and nothing
locked through time. None of it reaches the text as meter.

Watch it: [eeg.html](eeg.html), an artificial EEG of every recorded run (serve the folder, for example
`py -3.13 -m http.server 8765`, and open `localhost:8765/eeg.html`).

Qwen3-1.7B, float32, RTX 3060, no training. Each probe takes about 5 minutes. Predictions were written before each
run: [PREDICTIONS.md](PREDICTIONS.md).

## The rule, per head h and generated token t

- drive a = |o_h(t)| / (median |o_h| over the prompt), where o_h is the head's 128-dim output before o_proj
- memory m decays by e^(-1/4) per token
- beat when m < 0.15 and a > 1, then m = 1
- the head's output is multiplied by 1 - alpha m (refractory: suppressed after a beat, recovering)
- hearing (second probe): m += w f, where f is the fraction of heads in the layer below that beat at this token

Refractory length 4 ln(1/0.15) = 7.6 tokens. Memories start at random values. A first smoke test started them all at
0, which made every head beat at token 0 and produced a fake period-8 population rhythm. All measures skip the first
32 tokens.

## Results (mean over 4 prompts, 160 scored tokens each)

| arm | beats per head per token | interval CV | synchrony chi^2 | NLL of text under the clean model |
|---|---|---|---|---|
| clean (beats recorded, no suppression) | 0.097 | 0.10 | 0.007 | 0.63 |
| refractory, alpha 0.25 | 0.098 | 0.09 | 0.007 | 0.72 |
| refractory, alpha 0.5 | 0.099 | 0.08 | 0.008 | 1.12 |
| refractory, alpha 1.0 | 0.102 | 0.04 | 0.011 | 3.88 |
| matched null (alpha 0.5 gates, shifted in time per head) | | | | 1.28 |
| metronome (all heads in phase, alpha 0.5) | 0.112 | 0.00 | 1.000 | 1.05 |
| **hearing w = +3** (geometric neuron's sign) | 0.056 | **0.56** | 0.010 | 1.60 |
| **hearing w = +8** | 0.057 | **0.67** | 0.009 | 1.82 |
| **hearing w = -3** (opposite sign) | 0.559 | 0.55 | **0.180** | 0.87 |
| hearing w = -8 | 0.640 | 0.60 | 0.018 | 0.83 |

chi^2 = Var_t(P) / mean_h Var_t(s_h), with P the fraction of heads beating. It is 1 for perfect synchrony. For
independent heads it is about 1/448 = 0.002. Interval CV is the coefficient of variation of each head's inter-beat
intervals, median over heads: 0 is a clock, about 1 is random (Poisson).

## Reading

1. **The rule alone makes clocks.** A head's drive is above its median about half the time, so it beats almost as
   soon as it recovers. The period is about 10 tokens, the CV 0.04-0.10. Content barely moves the timing.
2. **The residual stream does not couple them.** chi^2 stays at 0.007-0.011 in every no-hearing arm. Suppressing
   other heads' output does not pull a head into step. Prediction 1 held.
3. **The geometric neuron's coupling makes the heads irregular, not synchronous.** With w > 0 the rate halves, the
   CV rises from 0.08 to 0.56-0.67 and chi^2 does not move. This is the asynchronous irregular state of
   inhibition-dominated spiking networks (van Vreeswijk and Sompolinsky 1996; Brunel 2000): a pulse that delays the
   listener spreads phases instead of aligning them. Prediction 6 held for synchrony. Its "spreads them apart"
   part was not seen: chi^2 did not drop below the uncoupled value.
4. **The opposite sign makes avalanches, not phase-locked clocks.** w = -3 raises chi^2 23-fold, to 0.18, on every
   prompt (0.15-0.22). I first read this as Mirollo-Strogatz synchrony. It is not: see Correction. At w = -8
   memory is wiped at almost every token, the refractory period disappears (duty 1.00) and the gate is off.
   Prediction 5 held only in letter.
5. **None of it reaches the text as rhythm.** The spectrum of punctuation and newlines shows no peak at the beat
   period in any arm, the metronome included (all 448 heads cut by up to half, in phase, every ~9 tokens).
   Prediction 2 held. Prediction 4 failed: the metronome did not visibly break the text.
6. **Content-locked suppression vs the matched null:** NLL 1.12 vs 1.28 overall, but better on only 2 of 4 prompts.
   Prediction 3 is not supported at this size.

What it does to the text is texture, not meter. At alpha 1.0 the poem stutters ("through mist and foam, through foam
and foam"). Samples: [texts.json](texts.json), [texts_hear.json](texts_hear.json).

## Correction (after outside review of the saved rasters; no new runs)

Hearing in `hear.py` is read on the same token, layer to layer: layer l+1 hears layer l's beat fraction from the
pass that is still going up the stack. So it is coupling in depth, not in time.

- **w = -3 is a within-token avalanche.** One layer's beats erase the next layer's memory, which lets it fire, and
  so on upward. The population fraction P is bimodal (58% of tokens P > 0.6, 10% P < 0.2), adjacent-layer
  correlation is +0.80 (0.14 without hearing), the beat rate is 5.6x higher and the CV 0.55. That is ignition, not
  a shared 10-token beat. A real test of horizontal pulse-coupled sync needs hearing lagged by one token and weak
  weights (|w| about 0.2-0.8).
- **w = -8 switches the rule off.** Memory is clamped to 0 before the gate, so g = 1. On the village prompt the
  sampled tokens are identical to the clean run (100%), on inventions 50%.
- **w > 0 makes layers alternate.** With 16 heads per layer, one beat contributes 3/16 = 0.19 > theta, so a single
  beat in layer l blocks all of layer l+1 on that token. Adjacent-layer correlation turns negative (-0.14, vs
  +0.14 without hearing). The irregular-timing result (reading 3) stands, but its mechanism is this depth
  alternation, so the analogy to delayed coupling in a recurrent network is looser than stated.
- **Loops.** Share of repeated 4-grams per prompt (poem / village / sky / inventions): clean .02/.95/.04/.08,
  matched null .05/.00/.04/.15, refr05 .02/.02/.09/.74, hear+3 .00/.17/.04/.21, hear+8 .01/.05/.01/.11. Clean
  falls into a loop on the village prompt and NLL under the clean model rewards it, so the NLL column partly
  measures loopiness. Breaking that loop is not specific to hearing: the shuffled null breaks it too, and
  refr05 creates a new loop on inventions.

## Third probe: hearing through time (`hear_lag.py`)

At token t every head's memory gets m += w * P(t-1), where P(t-1) is the fraction of all 448 heads that beat on the
previous token. alpha 0.5, same prompts, seeds and starting phases. About 6 minutes.

| arm | rate | ISI CV | chi^2 | adjacent-layer r | P period (autocorr) | NLL |
|---|---|---|---|---|---|---|
| no hearing (alpha 0.5) | 0.099 | 0.08 | 0.008 | +0.14 | 9 | 1.12 |
| w = +0.3 | 0.072 | 0.07 | 0.042 | +0.41 | 13-25 | 1.29 |
| **w = +0.8** | 0.052 | 0.13 | **0.175** | **+0.76** | **16 per head, ~5 population** | 1.28 |
| w = -0.3 | 0.143 | 0.11 | 0.012 | | | 1.20 |
| w = -0.8 | 0.227 | 0.24 | 0.014 | +0.19 | 3-4 | 1.41 |
| w = -2 | 0.635 | 0.54 | 0.042 | +0.36 | | 0.57 |

Predictions 7 and 8 failed (I expected the advancing sign to lock and the delaying sign not to). Prediction 9 held.

Correction after outside review (Astra, Gemini) of the saved rasters, checked here: the population does not beat
in unison. The most common gap between a head's beats is 16 tokens, but the population spectrum peaks at 4.2-5.3
tokens, the largest burst is 138-204 heads, and only a third of tokens carry any beat. That is a cluster state of
about three groups taking turns (16 / 5.3 = 3). A burst of 84 heads adds 0.8 * 84/448 = 0.15 to every memory, which
silences the whole population on the next token.

The rule alone explains the synchrony. 448 units with the same equations, driven by independent coin flips instead
of the model (fire if m < theta and a coin with probability p comes up), give median chi^2 0.130 / 0.178 / 0.229
at p = 0.5 / 0.65 / 0.75 over 100 runs, and 0.002-0.005 without hearing. Qwen's 0.175 sits inside that range. What
the language model could still decide is which heads join which group. The saved runs say little about that yet:
a head's phase barely follows its random starting memory (r 0.1-0.2), and phases do not carry over from one prompt
to the next (mean phase agreement 0.02-0.12). Different prompts sort the heads differently, but these runs cannot
tell whether content does the sorting or the sampled text simply drifts apart. Testing that needs the same prompt
under several starting seeds, compared against a functional map of the heads.

Why the delaying sign clusters here: after a population beat, every head's memory is pushed up by the same amount.
Heads that were ready to fire are sent back to a common level and decay from it together, so they become ready
together, and the next burst is larger, until a burst is big enough to silence everyone for a token, which splits
the population into groups that take turns. A common delayed setback is a reset, and a shared reset aligns phases. Heard
on the same token through depth, the same setback lands on the very next layer before it can fire, which gives
alternation instead. The advancing sign at w = -0.8 does not lock: it shortens every head's refractory period
(rate x2.3, period 3-4) and makes the clocks noisier, and at -2 there is no refractory period left.

## What the text does instead: modes, not meter

The tables above measure beats and loops. Read as text in `eeg.html`, the runs on the village prompt fall into a
handful of distinct modes, and which mode a run lands in seems to depend on how the suppression is organised:

| mode | what the text does | arms where it shows (village prompt) |
|---|---|---|
| 1. verbatim loop | repeats the prompt word for word | clean (95% repeated 4-grams), depth -3 (avalanche), depth -8 (rule off) |
| 2. stutter loop | a short phrase locks: "He put it on the table. He put it on the table..." | time -0.3 (74%) |
| 3. free fiction | a story continues, often the best prose on the page | shuffled null, depth +3, time +0.3 |
| 4. riddle solver / analyst | stops telling the story and interprets it: "Maybe the story is about...", "Wait, the user is asking for an analysis", "To solve this riddle, we need to...", "The answer is a single word" | refractory alpha 0.5, metronome, time +0.8 (locked), time -0.8 |
| 5. language switch + assistant voice | switches to Chinese, then "好的，用户给了一个对话场景..." ("OK, the user gave a dialogue scenario..."), with a leaked instruction to translate into modern vernacular Chinese | depth +8 |

Modes 4 and 5 are Qwen3's post-trained assistant / thinking voice. Nothing asks for it: this is plain text
continuation with no chat template. In these samples it appears when the suppression is **coordinated** (all heads in
phase, time-locked clusters, whole layers blocked through depth). The shuffled null removes the same amount of output,
scrambled in time, and stays a storyteller. When nearly every head fires (avalanche, rule off) the gate is effectively
open and the clean run's verbatim loop returns.

Read this way, the gating is less a pulse than a push across the model's landscape of behaviours, which has a few deep
basins: loop, fiction, assistant / riddle solver, another language. The beat *timing* belongs to the rule (coin flips
reproduce the synchrony, see the third probe); the *modes* belong to Qwen.

**This reading did not survive counting.** It came from one sample per arm on one prompt. Over 210 runs the modes
turn out to belong to the prompts, not to the gating: see [Modes over many seeds](#modes-over-many-seeds).

## Modes over many seeds

`modes.py`, predictions 10-12 in [PREDICTIONS.md](PREDICTIONS.md), written before the run. Three narrative prompts
(village, lamp, train), 10 sampling seeds each, temperature 0.8, 192 tokens. Seven arms: clean, `const` (every head
multiplied by refr05's mean gate on every token: the same dimming with no pattern, added after Gemini's review),
null, refr05, metronome, time +0.8, depth +8. 210 runs, about 50 minutes. `analyze_modes.py` gives every number below.

**Share of runs that turn into questions, riddles or a thinking voice** (fixed marker list; n = 30 per arm):

| clean | const | null | refr05 | metronome | time +0.8 | depth +8 |
|---|---|---|---|---|---|---|
| 0.50 | 0.43 | 0.53 | 0.57 | 0.53 | 0.53 | 0.40 |

- **Prediction 10 failed.** Ungated Qwen already leaves the story in half the runs. No arm differs from clean beyond
  what 30 runs can resolve. The "assistant voice" in the screenshots was the model's own habit on these prompts.
- **Prediction 11 failed.** In the 8 tokens before a flip, suppression is no higher than at the same positions in
  runs that have not flipped (excess -0.003 to +0.001, p 0.24-1.00, 10-16 events per arm). The metronome's gates
  are the same in every run, so its test is empty by construction.
- **12, exploratory:** no layer carries a consistent pre-flip excess.

**Five-way label per run** (loop / prose / exam or riddle / thinking monologue / Chinese, first match in that order):
each prompt has its own mix. Lamp leans to the thinking monologue (4 of 10 clean), village to prose with
reading-comprehension questions ("What is the significance of the old man's words? A. ... B. ..."), train to prose.
That is pretraining's "story, then exam question" genre as much as post-training's assistant voice. Gating
shuffles individual runs between neighbouring modes but does not move the mix.

**The one effect that holds: dimming breaks verbatim loops.** Clean loops in 3 of 30 runs; every dimmed arm,
`const` included, in 0 of 180. So it is the amount of attention removed, not its rhythm, that does it, which fits
the earlier observation that the shuffled null breaks the village loop too.

What this leaves of the modes section: the model has basins (loop, prose, exam question, thinking monologue,
Chinese), and sampling alone moves it between them. The refractory rule, in any of its couplings, is not a
selector. A test of whether *where* the dimming happens matters (upper layers only vs lower layers only at matched
total dimming) is the natural next arm; nothing here predicts its outcome.

## Where the dimming happens: bottom, middle, top

Fifth probe, predictions 13-16 in [PREDICTIONS.md](PREDICTIONS.md), written before the run. Prompted by Antti's
laminar picture: a stable deep layer (6b) under labile apical tufts (layer 1). The same refractory rule confined to
10 of the 28 layers: bottom 0-9, middle 9-18, top 18-27, at alpha 0.5 and 1.0. Static versions (`cbot10`, `ctop10`)
multiply the band by the mean gate of the matching rhythmic run: the same dimming with no rhythm. Same 3 prompts,
10 seeds, temperature 0.8, 192 tokens. 240 new runs. `analyze_bands.py`, results in `results_bands.json`.

| arm | heads' output removed | NLL under clean model | diversity (distinct 4-grams pooled over seeds) | verbatim loops / 30 | prose / exam / thinking / Chinese |
|---|---|---|---|---|---|
| clean | 0 | 0.77 | 0.76 | 3 | 11 / 7 / 8 / 1 |
| bottom, alpha 0.5 | 6.6% | 0.93 | 0.79 | 1 | 15 / 11 / 3 / 0 |
| top, alpha 0.5 | 7.6% | 0.99 | 0.87 | 0 | 13 / 10 / 6 / 1 |
| bottom, alpha 1.0 | 13.4% | 1.59 | **0.66** | 2 | 6 / 4 / **13 / 5** |
| middle, alpha 1.0 | 15.4% | 1.19 | 0.69 | **4** | 13 / 4 / 9 / 0 |
| top, alpha 1.0 | 15.5% | 1.60 | **0.92** | 0 | 12 / 6 / 10 / 2 |
| bottom, static | 13.4% | **0.88** | 0.78 | 1 | 11 / 13 / 4 / 1 |
| top, static | 15.5% | 1.56 | 0.93 | 0 | 14 / 4 / 10 / 2 |
| all layers, alpha 1.0 | 41% | 3.57 | 0.93 | 0 | 3 / 1 / 14 / 12 |

- **Prediction 13 failed as written.** At matched dimming, bottom and top cost the same NLL (alpha 1.0: 1.59 vs 1.60,
  paired p 0.95; alpha 0.5: 0.93 vs 0.99, p 0.48). Bottom was higher on only 1 of 3 prompts at each alpha.
- **But the two ends spend that cost differently.** Top-band gating buys diversity: 0.90-0.94 on every prompt at
  alpha 1.0, as high as gating all 28 layers at a third of its dimming and less than half its NLL. Bottom-band
  gating lowers diversity below clean (0.62-0.69 on every prompt), pushes runs into the thinking monologue and
  Chinese (18 of 30), and degenerates: one village run ends counting "65.65.. 66. 67.. 68.". The middle band
  makes the most loops (4 of 30, more than clean). Same NLL, opposite kinds of text.
- **Prediction 14 held.** Top gating never loops (0 of 60 rhythmic, 0 of 30 static).
- **16: rhythm matters at the bottom, not at the top.** Static top gating matches rhythmic top gating (NLL 1.56 vs
  1.60, p 0.62; diversity 0.93 vs 0.92). At the bottom, the same mean dimming held constant costs almost nothing
  (NLL 0.88 vs 1.59, p < 0.001; diversity back to clean's). The bottom layers tolerate being turned down a little
  but not having heads intermittently cut to near zero, which is what the rule does at alpha 1.0 just after a beat.

So the laminar picture survives in a changed form. Not "the bottom must stay stable to stay fluent", since a
constant turn-down at the bottom is harmless. Rather: the bottom must not *flicker*, while the top can be
dimmed or flicker freely, and dimming it is what loosens the text. One candidate mechanism, untested here: Qwen's
attention sinks and massive activations are reported to switch on around layers 5-6 (Qwen's Gated Attention
paper, arXiv 2505.06708), inside the bottom band, so dropping those heads for a few tokens could be what breaks
the text. A band test of layers 0-4 vs 5-9 would check it.

## Splitting the bottom: layers 0-4 vs 5-9

Sixth probe, predictions 17-18. First `sinks.py` measured where Qwen3-1.7B's attention sinks are (mean attention
to token 0, clean model, `sinks.json`): almost none in layers 0-2 (0.006-0.044), an abrupt onset at layer 3
(0.66), 0.36-0.59 through the middle, and the highest values at the top (0.61-0.74 in layers 20-27). So the sinks
do not start at 5-6 here, and the top band, which tolerated flicker, is the most sink-dominated part of the model.

| arm (alpha 1.0) | heads' output removed | NLL | diversity per prompt | loops / 30 | prose / exam / thinking / Chinese |
|---|---|---|---|---|---|
| clean | 0 | 0.77 | 0.76 / 0.72 / 0.81 | 3 | 11 / 7 / 8 / 1 |
| layers 0-4, rhythmic | 6.2% | **1.42** | 0.72 / 0.63 / 0.61 | 5 | 7 / 4 / 13 / 1 |
| layers 5-9, rhythmic | 7.0% | 1.03 | 0.86 / 0.75 / 0.74 | 0 | 11 / 13 / 6 / 0 |
| layers 0-4, static | 6.2% | 0.81 | 0.61 / 0.71 / 0.79 | 3 | 5 / 8 / 13 / 1 |
| layers 5-9, static | 7.0% | 0.95 | 0.85 / 0.77 / 0.81 | 1 | 15 / 7 / 7 / 0 |
| layers 0-9, rhythmic (fifth probe) | 13.4% | 1.59 | 0.66 overall | 2 | 6 / 4 / 13 / 5 |

- **Prediction 17 failed, the other way round.** The damage is in layers 0-4, not 5-9: NLL 1.42 vs 1.03 (higher
  on all 3 prompts, paired p < 0.001), diversity lower on all 3. Layers 0-4 alone, with less than half the dimming,
  carry most of what the whole bottom band did.
- **Prediction 18 held.** Both static versions stay near clean (0.81, 0.95). Rhythm is what hurts in 0-4
  (1.42 vs 0.81, p < 0.001); in 5-9 it barely matters (1.03 vs 0.95, p 0.27).
- Not predicted: dimming layers 0-4 at all, even statically, pushes runs toward the thinking monologue (13 of 30
  in both 0-4 arms, against 6-7 for 5-9 and 8 for clean) and lowers diversity on two prompts. Flicker adds the
  fluency cost on top.

Two things sit in layers 0-4 and nowhere else in that form: the sink *onset* at layer 3, and the rotary clock heads,
which [ClockToContent](https://github.com/anttiluode/ClockToContent) found mostly in layers 0-2 (the heads that turn
position into "the token before" as content). The bottom-band failure looks like losing track of order: one run
ends counting "65.65.. 66. 67.. 68.". The test that separates the two is to flicker only the clock heads, against
the same number of random heads from layers 0-4, rhythmic and static.

## Is it the clock heads? No

Seventh probe, predictions 19-21. ClockToContent's clock family has 13 heads in layers 0-4 (of 80). Four arms at
alpha 1.0: the rule on the 13 clock heads only (`clk`), on 13 random non-clock heads from the same layers with the
same count per layer, redrawn for every run (`rnd`), on the other 67 heads of layers 0-4 (`nonclk`), and the clock
heads held at their own mean gate (`cclk`). The saved gates were checked: each arm dims exactly its heads. The clock
heads beat a little more often, so `clk` removes 1.19% of head output against `rnd`'s 0.89%.

Doubled words are counted as in Observer Claude's reading of the texts: a word written twice in a row
("the the", "in in"), per 1,000 words.

| arm | output removed | NLL | diversity | doubled words / 1k | runs with doubles |
|---|---|---|---|---|---|
| clean | 0 | 0.77 | 0.76 | 0.0 | 0 / 30 |
| layers 0-4, all 80 heads flickering | 6.2% | 1.42 | 0.65 | 19.3 | 25 / 30 |
| the 67 non-clock heads flickering | 5.1% | **1.51** | 0.67 | **24.0** | 27 / 30 |
| 13 random non-clock heads flickering | 0.9% | 0.95 | 0.77 | 2.4 | 6 / 30 |
| **13 clock heads flickering** | 1.2% | 0.86 | 0.72 | **0.0** | **0 / 30** |
| 13 clock heads static | 1.2% | 0.88 | 0.75 | 0.4 | 1 / 30 |
| layers 0-4 static | 6.2% | 0.81 | 0.70 | 0.9 | 1 / 30 |
| layers 5-9 flickering | 7.0% | 1.03 | 0.78 | 0.2 | 1 / 30 |
| top 18-27 flickering | 15.5% | 1.60 | 0.92 | 0.0 | 0 / 30 |

- **Prediction 19 failed.** Flickering the clock heads costs no more than flickering matched random heads
  (NLL 0.86 vs 0.95, p 0.34, higher on 1 of 3 prompts).
- **Prediction 20 failed.** Leaving the clock heads out does not rescue layers 0-4: the other 67 heads alone cost
  as much as all 80 (1.51 vs 1.42, p 0.19).
- **Prediction 21 held.** Static clock heads: 0.88.
- **The symptom of bottom flicker is doubled words, and the clock heads never produce it.** 0 of 30 runs with the
  clock heads flickering, 6 of 30 with 13 random early heads, 27 of 30 with the other 67. Doubling appears only
  when early non-clock heads flicker (layers 0-4; not 5-9, not the top, never when static). Reading "the token
  before" (the clock heads' job) and not writing it again are different jobs, done by different heads. Which
  heads do the second job is open; duplicate-token heads, known from circuit work on indirect-object tasks, are a
  candidate, not tested here.

Observer Claude also found, reading the texts, that the doubles usually come *before* the turns into proofreading
and exam questions in the bottom-flicker runs ("Please fix the grammar and punctuation errors in in the following
paragraph"; "The user provided a set of sentences ... with incorrect grammar and some typos"). Qwen detects the
errors, but reads them as someone else's text. The eighth probe below tested this with hand-made doubles and did not support it for plain text. That reading rests on only a handful of runs per arm, and the ungated
model leaves the story half the time anyway, so it explains part of the bottom band's extra mode shifts, not
the modes in general.

## One head: L0H3, the "now" head

Ninth probe, preregistered by Observer Claude ([`l0h3/`](l0h3/) holds its CPU scripts). Reading the seventh probe's
saved runs, Observer found that only 2 of the 10 random 13-head sets ever doubled words, and the one head in both and
in none of the other 8 was **layer 0, head 3**. On a clean story L0H3 attends to its own position (0.96, mean
look-back 0.2 tokens). It is not a previous-token head (rank 52 of 80) and not a duplicate-token head (rank 71 of
80); the known duplicate-token heads do not line up with doubling. Because the head was picked after seeing the
data, it got a fresh test with the pass lines written down first.

| arm (alpha 1.0) | output removed | NLL | runs with doubled words | doubles / 1k words | proofreader turns |
|---|---|---|---|---|---|
| clean | 0 | 0.77 | 0 / 30 | 0.0 | 1 / 30 |
| **L0H3 alone flickering** | **0.1%** | **1.31** | **27 / 30** | **32.5** | 5 / 30 |
| one other layer-0 head flickering (redrawn per seed) | 0.1% | 0.77 | 0 / 30 | 0.0 | 0 / 30 |
| 67 non-clock heads of layers 0-4 (L0H3 included) | 5.1% | 1.51 | 27 / 30 | 23.3 | 7 / 30 |
| the same 66 heads **without L0H3** | 5.1% | **0.91** | **0 / 30** | 0.0 | 0 / 30 |

- **P-L0H3-a held:** L0H3 alone doubles in 27 of 30 runs (pass line 10); a matched layer-0 head in 0 (pass line 3).
- **P-L0H3-b held:** without L0H3 the 66 other heads double in 0 of 30 runs (pass line 8; with it, 27).
- **Not predicted: L0H3 carries most of the fluency cost too.** Alone, at a fiftieth of the dimming, it costs NLL
  1.31 (p < 0.001 against the matched head, which costs nothing); taking it out of the 67 drops their cost from
  1.51 to 0.91 (p < 0.001). The thinking-monologue and Chinese drift follow it (11 + 3 runs alone, 5 + 0 without it).

Most of what this README called "the bottom must not flicker" is one head.

### What L0H3 does: it tells the model "this token is already written"

Tenth probe, also preregistered by Observer Claude.

| test | doubles / other measure | NLL |
|---|---|---|
| L0H3 flickering (h03, from above) | 27 / 30 runs | 1.31 |
| **L0H3 held steady at its own mean gate** | **0 / 30** | **0.81** |
| **L0H3 gets the same gate values, shuffled in time** | **28 / 30** | 1.22 |
| L0H3's gate at the steps that doubled, in the h03 runs (Observer, CPU) | median 0.22, against 0.63 at other steps (p = 1e-28); 137 doubles per 1,000 steps right after it fired (gate 0), 14 at full gate | |
| **teacher-forced: L0H3 switched off for one forward pass, on clean text** | P(next token = current token) **7.0x** clean (0.021 -> 0.144), higher on 29 of 30 texts | |
| the same one-pass knockout of each of the 11 other layer-0 non-clock heads | 1.00x each | |

- **Steady is harmless, switching is not, and timing does not matter.** At the same average dimming, L0H3 held
  steady never doubles; its own gate values in a random order double as much as the rule's own timing did. What
  hurts is L0H3 being *off* at the moment of a step, whatever made it go off.
- **The teacher-forced knockout is the causal test.** On clean text, with a clean past (every knocked pass reads the
  clean KV cache), removing L0H3's output from one forward pass raises the probability that the model writes the
  current token again sevenfold on average. Positions where that probability exceeds 0.1 go from 125 to 1,364 of 5,760.
  No other head in layer 0 moves it at all.

So L0H3 attends to the token it is sitting on and writes that into the residual stream, and the rest of the model uses
it to rule out "write the current token again". Without it, for that one step, the token the model is on and the token
it should write next are no longer told apart. In efference-copy terms, the model keeps a copy of what it just did, and
this copy is a single head in layer 0. It lasts one step. The authorship probe below shows that nothing like it reaches
the level of "who wrote this text".

The run scripts are `modes.py 10 ch03,sh03` and `tf_knockout.py`; Observer's CPU scripts are in [`l0h3/`](l0h3/).

### How it works: not a direct push (eleventh probe, Observer Claude, CPU)

Qwen3-1.7B uses the same matrix to read tokens in and to score them out, so every token's own embedding pulls
hard toward predicting itself: through the output layer, the current token is the top choice at all 6,300 positions
of the 30 clean texts. The guess was that L0H3 cancels that pull directly, writing "don't say what you are reading".
It does not. Scored the same way, L0H3's output ranks the current token at the 34.5th percentile on average (the
prediction needed 10% or lower), and two other layer-0 heads push it down more (L0H12 20.0%, L0H7 33.9%). Neither of
those causes any repeats when knocked out (1.00x). How hard a layer-0 head pushes the current token down tells
nothing about whether removing it makes the model stutter. L0H3 works through what later layers read from it. Which
layer turns its missing signal into a repeat is the next check: knock L0H3 out for one pass and read the current
token's score layer by layer (logit lens). Script: [`l0h3/unembed.py`](l0h3/unembed.py).

## Whose typos? The role tag does not carry authorship

Eighth probe, predictions 22-24, `authorship.py` and `analyze_authorship.py`, no gating at all. 30 story openings
(the prompt plus 60 words Qwen itself wrote), each as written and with a word doubled at 6 places ("the the"),
continued three ways: as plain text; in the chat template as the *user's* story ("Continue this story:"); and as
Qwen's *own* earlier assistant turn (user: "Write a short story." / assistant: the opening / user: "Continue.").
One sample each, 180 runs. Thinking was on in the chat framings, so the model's reading of the text is visible.

| framing | doubles inserted | talks about typos/mistakes/errors | blames the user ("the user made a typo") | blames itself ("I made", "my mistake", "sorry") | doubles in its own continuation |
|---|---|---|---|---|---|
| plain text | no | 2 / 30 | - | - | 0 / 30 runs |
| plain text | yes | 2 / 30 | - | - | **7 / 30 runs** |
| user's story | no | 4 / 30 | 0 | 0 | 0 |
| user's story | yes | 9 / 30 | 4 | 0 | 9 |
| **Qwen's own turn** | no | 1 / 30 | 0 | 0 | 0 |
| **Qwen's own turn** | yes | 6 / 30 | **3** | **0** | 6 |

- **Prediction 24 failed: text tagged as Qwen's own is still someone else's.** In the own framing Qwen sees its earlier
  turn as its own when it plans ("Let me check what I have so far", 4 stuttered runs refer to their own earlier
  writing). When it finds the doubles, nothing in 30 runs takes them as its own. Three name the user: "Maybe the
  user made a typo, but I should continue as if it's a coherent sentence"; "Wait, the user mentioned 'height of of
  4.2 4.2 meters.' That seems like a typo"; "the initial answer they provided seems to have a typo". The rest are
  impersonal ("the initial sentence had 'He He found' which is a typo"). The chat role marks whose turn it is; it does
  not make Qwen treat a mistake in that turn as its own.
- **Prediction 23 held, trivially.** In the user framing errors go to the user (4 runs) and never to the model.
- **Prediction 22 failed.** In plain continuation the inserted doubles did not raise error talk (2 vs 2 of 30) or
  mode markers (11 vs 13). Qwen does something else instead: **it copies the stutter.** In 7 of 30 stuttered runs
  its own continuation has new doubles ("a boat made of of iron ... made of of wood"), against 0 of 30 without.
  In context the stutter is a style to continue, not an error to flag.

The blame columns were read by hand from the error sentences. A regex for "I" in those sentences
gives 4-5 self-blame hits per stuttered chat arm, but all of them are lines like "I should continue" or "I need to avoid
that"; none attributes a typo to the model.

So this probe does not support "flicker makes typos, then Qwen reads them as someone else's and turns proofreader"
for plain text. Hand-made doubles at 4.9 per 1,000 words did not move plain continuation toward proofreading at
all. The gated runs had 19-33 per 1,000 and kept adding new ones, so a density or recency effect is not ruled out,
but it is not shown either. Error talk rose mainly once a chat frame was present (13 and 9 of 30 runs). When the doubles do get noticed (chat framings, with thinking), detection works
and authorship does not: no run says "I". This is the split that Frith's and Feinberg's corollary-discharge
account of hearing your own inner speech as a voice describes (noticing intact, the self-tag missing). Qwen has no
efference copy, and the role tag does not stand in for one.

## Why the sign matters

The geometric neuron colony ([ReturnToGeometricNeuron](https://github.com/anttiluode/ReturnToGeometricNeuron)) has
"only one sign": a heard beat makes the listener refractory. The colony comes out of a seizure out of step, and its
order lives in who beats after whom, not in a shared beat. The heads show the same thing at scale. With that sign, the
448 units never form a collective rhythm. They form an irregular, desynchronized population. A shared beat needs the
other sign, and in this implementation the other sign gave depth avalanches rather than a shared beat in time.
The third probe changes this: with the colony's own sign, heard one token late, the 448 heads form a clustered
population rhythm, and the rule alone is enough to make it.
What decides synchrony is not the sign alone but the sign together with the delay.

## Limits

One model, 4 prompts, 192 tokens, one rule setting (tau 4, theta 0.15, kappa 1). Hearing is a mean field from the
layer below, not head-to-head through the attention pattern. NLL is that of sampled text under the clean model, so it
mixes damage with style. The population-spectrum peak finder picks harmonics of spike trains and is not used in the
reading.

## Run

```
py -3.13 refractory.py 192    # clean, alpha 0.25/0.5/1.0, metronome, matched null  (~6 min)
py -3.13 hear.py 192          # depth hearing w = +-3, +-8                           (~5 min)
py -3.13 hear_lag.py 192      # time hearing w = +0.3, +0.8, -0.3, -0.8, -2          (~6 min)
py -3.13 export_eeg.py        # pack all recordings into eeg_data.js for eeg.html
```

py -3.13 modes.py 10          # fourth probe: 3 prompts x 6 arms x 10 seeds              (~45 min)
py -3.13 modes.py 10 const    # the constant-dimming arm, reuses the saved refr05 gates   (~7 min)
py -3.13 analyze_modes.py     # rates, five-way labels, pre-flip suppression -> results_modes.json

Rasters of every run (beats, gates, token ids) are in `runs/`, `runs_hear/`, `runs_lag/` and `runs_modes/`.
