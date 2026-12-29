# RefractoryHeads

Edit: Check the html page: https://anttiluode.github.io/RefractoryHeads/eeg.html 

![pic](pic.png)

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

Rasters of every run (beats, gates, token ids) are in `runs/` and `runs_hear/`.
