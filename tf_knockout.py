"""Tenth probe part C: teacher-forced one-pass knockout of single layer-0 heads.
For each clean text (prompt + saved clean generation), decode step by step with a KV cache. Row 0 is clean; rows 1..12
knock out one layer-0 head (o_proj input slice set to 0) for the current pass only. After each step the knocked rows'
newest KV is overwritten with the clean row's, so every knockout sees a clean past. Reads P(next == current).
py -3.13 tf_knockout.py"""
import json, time, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
torch.backends.cuda.matmul.allow_tf32 = False
MID = "Qwen/Qwen3-1.7B"; dev = "cuda"
PROMPTS = {
    "village": "The old man opened the door and saw that the river had come into the village. He",
    "lamp": "The lighthouse keeper climbed the stairs and found that the lamp had gone out. She",
    "train": "When the train stopped in the middle of the forest, the passengers looked at each other. Nobody",
}
CLOCK0 = [0, 2, 4, 13]
HEADS = [3] + [h for h in range(16) if h not in CLOCK0 and h != 3]      # L0H3 first, then the 11 others
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).to(dev).eval()
D = model.config.head_dim; NB = 1 + len(HEADS)
mask = torch.ones(NB, 1, 16, D, device=dev)
for r, h in enumerate(HEADS): mask[r + 1, 0, h] = 0
STATE = {"on": False}
def pre(mod, args):
    x = args[0]
    if not STATE["on"]: return None
    b, t, _ = x.shape
    return ((x.view(b, t, 16, D) * mask).view(b, t, 16 * D),)
model.model.layers[0].self_attn.o_proj.register_forward_pre_hook(pre)
res = {"heads": HEADS, "texts": []}; t0 = time.time()
with torch.no_grad():
    for p, pr in PROMPTS.items():
        for s in range(10):
            gen = np.load(f"runs_modes/{p}_clean_{s}.npz")["gen"]
            P = tok(pr, return_tensors="pt").input_ids[0]
            ids = torch.cat([P, torch.tensor(gen)]).to(dev)
            cache = DynamicCache()
            STATE["on"] = False
            out = model(ids[None, :len(P) - 1].expand(NB, -1), past_key_values=cache, use_cache=True)
            STATE["on"] = True
            prep = []                                       # per step: P(next==current) for all NB rows
            for j in range(len(P) - 1, len(ids)):
                cur = ids[j]
                out = model(cur.view(1, 1).expand(NB, 1), past_key_values=cache, use_cache=True)
                pr_ = torch.softmax(out.logits[:, -1].float(), -1)[:, cur]
                if j >= len(P): prep.append(pr_.cpu().numpy())      # current token is a generated one
                for lay in cache.layers:
                    lay.keys[1:, :, -1] = lay.keys[0:1, :, -1]; lay.values[1:, :, -1] = lay.values[0:1, :, -1]
            res["texts"].append({"p": p, "s": s, "prep": np.array(prep).tolist(), "gen": gen.tolist()})
            print(f"[{time.time()-t0:6.0f}s] {p} {s}", flush=True)
json.dump(res, open("results_tf_knockout.json", "w"), indent=0)
