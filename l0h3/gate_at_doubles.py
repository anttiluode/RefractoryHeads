"""Tenth probe, part D (preregistered in hi.txt 2026-12-30 07:57 Helsinki). Read-only, CPU.
For the saved h03 runs: L0H3's gate at steps that produce a doubled word token vs all other steps.
Step k's gate = gates[k,0,3]: the pass whose input is gen[k] and which samples gen[k+1]."""
import glob, sys
import numpy as np
from scipy.stats import mannwhitneyu
from transformers import AutoTokenizer

sys.stdout.reconfigure(encoding="utf-8")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
EXCL = {"had", "that", "is", "very"}
dbl, other, per_run = [], [], []
for fn in sorted(glob.glob("runs_modes/*_h03_*.npz")):
    z = np.load(fn)
    gen, g = z["gen"], z["gates"][:, 0, 3].astype(np.float32)
    n = 0
    for k in range(len(gen) - 1):
        t = tok.decode([int(gen[k])])
        w = t.strip().lower()
        is_dbl = gen[k + 1] == gen[k] and t.startswith(" ") and w.isalpha() and w not in EXCL
        (dbl if is_dbl else other).append(g[k])
        n += is_dbl
    per_run.append(n)
dbl, other = np.array(dbl), np.array(other)
print(f"runs {len(per_run)}, runs with a doubled token {sum(x > 0 for x in per_run)}, doubled steps {len(dbl)}")
print(f"gate at doubled steps: mean {dbl.mean():.3f} median {np.median(dbl):.3f}")
print(f"gate at other steps:   mean {other.mean():.3f} median {np.median(other):.3f}")
print(f"share of doubled steps with gate < 0.5: {np.mean(dbl < 0.5):.2f}  (other steps: {np.mean(other < 0.5):.2f})")
print(f"share with gate == 0 (step right after a fire): doubled {np.mean(dbl < 0.01):.2f}, other {np.mean(other < 0.01):.2f}")
print("Mann-Whitney (doubled < other): p =", f"{mannwhitneyu(dbl, other, alternative='less').pvalue:.2e}")
bins = [0, 0.01, 0.25, 0.5, 0.75, 1.01]
hd, _ = np.histogram(dbl, bins); ho, _ = np.histogram(other, bins)
for i in range(len(bins) - 1):
    print(f"  gate {bins[i]:.2f}-{min(bins[i+1],1):.2f}: doubled {hd[i]:3d}  other {ho[i]:5d}  rate {hd[i]/max(hd[i]+ho[i],1)*1000:.1f} per 1000 steps")
