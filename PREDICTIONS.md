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
