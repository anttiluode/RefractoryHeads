"""Mean attention to token 0 per layer, clean Qwen3-1.7B, the three modes prompts plus a generated continuation.
py -3.13 sinks.py"""
import json, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
MID = "Qwen/Qwen3-1.7B"
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32, attn_implementation="eager").cuda().eval()
texts = json.load(open("texts_modes.json", encoding="utf-8"))
PROMPTS = {
    "village": "The old man opened the door and saw that the river had come into the village. He",
    "lamp": "The lighthouse keeper climbed the stairs and found that the lamp had gone out. She",
    "train": "When the train stopped in the middle of the forest, the passengers looked at each other. Nobody",
}
rows = []
with torch.no_grad():
    for p, pr in PROMPTS.items():
        ids = tok(pr + texts[f"{p}:clean:0"], return_tensors="pt").input_ids.cuda()
        out = model(ids, output_attentions=True)
        # attention from every query position >= 16 to key 0, mean over heads and positions
        rows.append([a[0, :, 16:, 0].mean().item() for a in out.attentions])
m = np.mean(rows, 0)
for l, v in enumerate(m):
    print(f"layer {l:2d}  attention to token 0  {v:.3f}  " + "#" * int(v * 50))
json.dump(m.tolist(), open("sinks.json", "w"), indent=1)
