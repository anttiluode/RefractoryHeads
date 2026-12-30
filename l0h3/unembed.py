"""L0H3 unembedding check (preregistered in hi.txt 2026-12-30). CPU, layer 0 only.
Score components of the layer-0 residual through the tied unembedding; where does the current token rank?"""
import json, sys
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

sys.stdout.reconfigure(encoding="utf-8")
torch.set_grad_enabled(False)
MID = "Qwen/Qwen3-1.7B"
cfg = AutoConfig.from_pretrained(MID); cfg.num_hidden_layers = 1
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, config=cfg, torch_dtype=torch.float32, attn_implementation="eager").eval()
H, D = cfg.num_attention_heads, cfg.head_dim
E = model.model.embed_tokens.weight            # tied: lm_head = E
gamma = model.model.norm.weight
Wo = model.model.layers[0].self_attn.o_proj.weight   # (hidden, H*D)
cap = {}
model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0][0]))

texts = json.load(open("texts_modes.json", encoding="utf-8"))
from importlib.machinery import SourceFileLoader
PROMPTS = {"village": "The old man opened the door and saw that the river had come into the village. He",
           "lamp": "The lighthouse keeper climbed the stairs and found that the lamp had gone out. She",
           "train": "When the train stopped in the middle of the forest, the passengers looked at each other. Nobody"}
rng = np.random.default_rng(0)
ref = torch.tensor(rng.choice(E.shape[0], 20000, replace=False))
Eref = E[ref] * gamma                          # score = (gamma*c) . E_v  ==  c . (gamma*E_v)

def pct(c, ids):
    """percentile of current token's score among the reference set, per position (0 = lowest)"""
    s_ref = c @ Eref.T                         # (T, 20000)
    s_cur = (c * (E[ids] * gamma)).sum(-1, keepdim=True)
    return (s_ref < s_cur).float().mean(-1)

names = ["embed"] + [f"L0H{h}" for h in range(H)]
P = {n: [] for n in names}
for pname, prompt in PROMPTS.items():
    for s in range(10):
        ids = tok(prompt + texts[f"{pname}:clean:{s}"], return_tensors="pt").input_ids[:, :400]
        model(ids)
        x = cap["x"].view(-1, H, D)
        P["embed"].append(pct(E[ids[0]], ids[0]))
        for h in range(H):
            c = x[:, h] @ Wo[:, h * D:(h + 1) * D].T
            P[f"L0H{h}"].append(pct(c, ids[0]))
print(f"{'component':8s} {'mean pct':>9s} {'median':>7s} {'<50%':>6s} {'top1%':>6s}")
rows = []
for n in names:
    p = torch.cat(P[n]).numpy()
    rows.append((n, p.mean()))
    print(f"{n:8s} {p.mean()*100:8.1f}% {np.median(p)*100:6.1f}% {np.mean(p<0.5)*100:5.1f}% {np.mean(p>=0.99)*100:5.1f}%")
print("positions:", len(torch.cat(P['embed'])))
print("lowest head:", min(rows[1:], key=lambda r: r[1]))
