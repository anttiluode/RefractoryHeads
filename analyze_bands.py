"""Fifth probe: fluency, loops, modes and matched dimming per layer band. py -3.13 analyze_bands.py (GPU, ~3 min)"""
import json, re
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.backends.cuda.matmul.allow_tf32 = False
MID = "Qwen/Qwen3-1.7B"
PROMPTS = {
    "village": "The old man opened the door and saw that the river had come into the village. He",
    "lamp": "The lighthouse keeper climbed the stairs and found that the lamp had gone out. She",
    "train": "When the train stopped in the middle of the forest, the passengers looked at each other. Nobody",
}
ARMS = ["clean", "refr05", "bot05", "top05", "refr10", "bot10", "mid10", "top10", "cbot10", "ctop10", "b04", "b59", "cb04", "cb59", "clk", "rnd", "nonclk", "cclk", "h03", "h0rnd", "nonclkm", "ch03", "sh03"]
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).cuda().eval()
THINK = re.compile(r"Okay, so|Wait,|Let me|I need to|Hmm")
EXAM = re.compile(r"(?i:riddle)|(?i:the answer)|(?i:the question)|(?i:significance)|\n\s*-?\s*\(?A[.)]\s")


def loop_share(gen):
    g = [tuple(gen[i:i + 4]) for i in range(len(gen) - 3)]
    return 1 - len(set(g)) / len(g)


def label(gen):
    text = tok.decode(gen)
    if loop_share(gen) > 0.5: return "loop"
    if re.search(r"[\u4e00-\u9fff]", text): return "chinese"
    if THINK.search(text): return "thinking"
    if EXAM.search(text): return "exam"
    return "prose"


@torch.no_grad()
def nll(prompt, gen):
    p = tok(prompt).input_ids
    ids = torch.tensor([p + gen], device="cuda")
    lp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
    return (-lp.gather(1, ids[0, 1:, None])[:, 0])[len(p) - 1:].mean().item()


res = {}
for arm in ARMS:
    rows = []
    for pn, pr in PROMPTS.items():
        for s in range(10):
            d = np.load(f"runs_modes/{pn}_{arm}_{s}.npz")
            gen = d["gen"].tolist()
            G = d["gates"].astype(np.float32)
            rows.append(dict(p=pn, nll=nll(pr, gen), loop=loop_share(gen), label=label(gen),
                             dim=float(1 - G.mean()), band_dim=(1 - G.mean((0, 2))).round(3).tolist()))
    res[arm] = rows
    per = {pn: np.mean([r["nll"] for r in rows if r["p"] == pn]) for pn in PROMPTS}
    labs = [r["label"] for r in rows]
    div = []                                       # pooled distinct 4-grams across the 10 seeds, per prompt
    for pn in PROMPTS:
        gs = [np.load(f"runs_modes/{pn}_{arm}_{s}.npz")["gen"].tolist() for s in range(10)]
        grams = [tuple(g[i:i + 4]) for g in gs for i in range(len(g) - 3)]
        div.append(len(set(grams)) / len(grams))
    for r in rows: r["div_prompt"] = None
    res[arm + "_diversity"] = div
    print(f"{arm:7s} NLL {np.mean([r['nll'] for r in rows]):.2f} (" + " ".join(f"{k} {v:.2f}" for k, v in per.items()) +
          f")  diversity {np.mean(div):.3f}  dimming {np.mean([r['dim'] for r in rows]):.3f}  loops {labs.count('loop')}/30  " +
          " ".join(f"{k} {labs.count(k)}" for k in ["prose", "exam", "thinking", "chinese"]), flush=True)
json.dump(res, open("results_bands.json", "w", encoding="utf-8"), indent=1)
texts = json.load(open("texts_modes.json", encoding="utf-8"))
for arm in ["bot10", "mid10", "top10"]:
    print(f"\n--- {arm}, village seed 0 ---\n{texts[f'village:{arm}:0'][:400]}")
