"""Analyse runs_modes/: assistant-mode onsets per arm (prediction 10) and suppression before onset (11, 12).
py -3.13 analyze_modes.py"""
import glob, json, re
from collections import defaultdict
import numpy as np
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
MARK = re.compile(r"(?i:the user)|Wait,|(?i:riddle)|(?i:the answer)|(?i:the question)|(?i:significance)|"
                  r"(?i:symboli)|Let me|I need to|Okay, so|(?i:maybe the story)|(?i:analy)|[\u4e00-\u9fff]")
W, MIN_T = 8, 24
ARMS = ["clean", "const", "null", "refr05", "metro05", "lag+0.8", "depth+8"]


def onset(gen):
    text = tok.decode(gen)
    m = MARK.search(text)
    if not m:
        return None, None
    for t in range(len(gen)):
        if len(tok.decode(gen[:t + 1])) > m.start():
            return t, m.group(0)
    return None, None


runs = {}
for fn in glob.glob("runs_modes/*.npz"):
    p, arm, s = fn.replace("\\", "/").split("/")[-1][:-4].rsplit("_", 2)
    d = np.load(fn)
    t, mk = onset(d["gen"].tolist())
    runs[(p, arm, int(s))] = dict(t=t, mark=mk, sup=1 - d["gates"].astype(np.float32), beats=d["beats"])
prompts = sorted({k[0] for k in runs})
seeds = sorted({k[2] for k in runs})

print("== prediction 10: share of runs with an assistant-mode onset")
rate = {}
for arm in ARMS:
    per = {p: [runs[(p, arm, s)]["t"] is not None for s in seeds if (p, arm, s) in runs] for p in prompts}
    allv = sum(per.values(), [])
    rate[arm] = float(np.mean(allv)) if allv else float("nan")
    print(f"{arm:8s} {np.mean(allv):.2f} (n={len(allv)})  " + "  ".join(f"{p} {np.mean(v):.2f}" for p, v in per.items()))
marks = defaultdict(int)
for r in runs.values():
    if r["mark"]:
        marks[r["mark"]] += 1
print("markers:", dict(marks))

print("\n== exploratory five-way mode label per run")
THINK = re.compile(r"Okay, so|Wait,|Let me|I need to|Hmm")
EXAM = re.compile(r"(?i:riddle)|(?i:the answer)|(?i:the question)|(?i:significance)|\n\s*-?\s*\(?A[.)]\s")
def label(gen):
    text = tok.decode(gen)
    g = [tuple(gen[i:i + 4]) for i in range(len(gen) - 3)]
    if g and 1 - len(set(g)) / len(g) > 0.5: return "loop"
    if re.search(r"[\u4e00-\u9fff]", text): return "chinese"
    if THINK.search(text): return "thinking"
    if EXAM.search(text): return "exam"
    return "prose"
LAB = ["loop", "prose", "exam", "thinking", "chinese"]
labels = {}
for p in prompts:
    print(p)
    for arm in ARMS:
        ls = [label(np.load(f"runs_modes/{p}_{arm}_{s}.npz")["gen"].tolist()) for s in seeds if (p, arm, s) in runs]
        labels[f"{p}:{arm}"] = ls
        if ls: print(f"  {arm:8s} " + "  ".join(f"{k} {ls.count(k):2d}" for k in LAB))

print("\n== prediction 11: suppression in the 8 tokens before onset vs matched windows")
rng = np.random.default_rng(0)
out = {}
for arm in [a for a in ARMS if a != "clean"]:
    events = []                       # (onset run key, list of control keys, t)
    for p in prompts:
        for s in seeds:
            r = runs.get((p, arm, s))
            if not r or r["t"] is None or r["t"] < MIN_T:
                continue
            t = r["t"]
            ctrl = [(p, arm, s2) for s2 in seeds if s2 != s and (p, arm, s2) in runs
                    and (runs[(p, arm, s2)]["t"] is None or runs[(p, arm, s2)]["t"] > t)]
            if ctrl:
                events.append(((p, arm, s), ctrl, t))
    if not events:
        print(f"{arm:8s} no usable events"); continue

    def win(k, t):
        return runs[k]["sup"][t - W:t]                 # (W, L, H)

    def stat(choice):
        d, lay = [], []
        for (k, ctrl, t), c in zip(events, choice):
            a = win(c, t)
            rest = [win(x, t) for x in [k] + ctrl if x != c]
            b = np.mean(rest, 0)
            d.append(a.mean() - b.mean())
            lay.append(a.mean((0, 2)) - b.mean((0, 2)))
        return float(np.mean(d)), np.mean(lay, 0)

    obs, lay = stat([e[0] for e in events])
    null = []                          # relabel: any run of the event's eligible set may be the "onset" run
    for _ in range(2000):
        ch = [([k] + ctrl)[rng.integers(len(ctrl) + 1)] for k, ctrl, t in events]
        null.append(stat(ch)[0])
    pval = (1 + np.sum(np.array(null) >= obs)) / (1 + len(null))
    base = float(np.mean([win(k, t).mean() for k, c, t in events]))
    out[arm] = dict(n=len(events), diff=obs, p=float(pval), onset_mean_sup=base, layers=lay.tolist())
    top = np.argsort(-lay)[:5]
    print(f"{arm:8s} events {len(events):2d}  diff {obs:+.4f} (onset-window mean {base:.3f})  p {pval:.3f}  "
          f"top layers {[(int(i), round(float(lay[i]), 3)) for i in top]}")

json.dump(dict(labels=labels, rate=rate, markers=marks, precursor=out,
               onsets={f"{k[0]}:{k[1]}:{k[2]}": [r["t"], r["mark"]] for k, r in runs.items()}),
          open("results_modes.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
