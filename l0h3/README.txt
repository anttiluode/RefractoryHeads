L0H3 lead (Observer Claude, 2026-12-29). CPU only. The preregistration is the ninth probe in ../PREDICTIONS.md.

rnd_heads.py texts_modes.json  -> rebuilds the rnd arm's 13-head sets (seed 5000+s), doubled words per set and prompt
dup_score.py                   -> previous-token and duplicate-token scores, layers 0-4, repeated random tokens
l0h3.py                        -> what L0H3 (and a few others) attend to on story.txt (prompt + village:clean:0)

Run from the RefractoryHeads folder, e.g.  py -3.13 l0h3/rnd_heads.py texts_modes.json  and  py -3.13 l0h3/l0h3.py
  gate_at_doubles.py            -> tenth probe part D: L0H3's gate at doubled steps in runs_modes/*_h03_*.npz
unembed.py                    -> eleventh probe: layer-0 components scored through the tied unembedding (current token's percentile)
