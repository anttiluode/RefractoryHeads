"""Eighth probe: hand-made stutter, three framings. py -3.13 authorship.py"""
import json, re, time, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.backends.cuda.matmul.allow_tf32 = False
MID = "Qwen/Qwen3-1.7B"
PROMPTS = {
    "village": "The old man opened the door and saw that the river had come into the village. He",
    "lamp": "The lighthouse keeper climbed the stairs and found that the lamp had gone out. She",
    "train": "When the train stopped in the middle of the forest, the passengers looked at each other. Nobody",
}
MARK = re.compile(r"(?i:the user)|Wait,|(?i:riddle)|(?i:the answer)|(?i:the question)|(?i:significance)|"
                  r"(?i:symboli)|Let me|I need to|Okay, so|(?i:maybe the story)|(?i:analy)|[\u4e00-\u9fff]")
DBL = re.compile(r"\b(\w+) \1\b", re.I)
texts = json.load(open("texts_modes.json", encoding="utf-8"))
stories = []
for p, pr in PROMPTS.items():
    n = 0
    for arm in ["clean", "cbot10", "cb04", "cb59", "cclk", "ctop10", "cb04"]:
        for s in range(10):
            g = texts[f"{p}:{arm}:{s}"]; m = MARK.search(g); g = g[:m.start()] if m else g
            w = g.split()
            if len(w) >= 60 and not DBL.search(g) and n < 10 and not any(st["text"].endswith(" ".join(w[:60])) for st in stories):
                stories.append({"p": p, "src": f"{arm}:{s}", "text": pr + " " + " ".join(w[:60])}); n += 1
print(len(stories), "stories", flush=True)
def stutter(text, k, seed):
    w = text.split(); r = np.random.default_rng(seed)
    pos = sorted(r.choice(np.arange(18, len(w)), k, replace=False))
    for i in reversed(pos): w.insert(i, w[i])
    return " ".join(w)
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).cuda().eval()
def gen(ids, n, seed):
    torch.manual_seed(seed)
    out = model.generate(ids, max_new_tokens=n, do_sample=True, temperature=0.8, top_p=1.0, top_k=0,
                         pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
res = []; t0 = time.time()
for i, st in enumerate(stories):
    for cond in ["none", "dbl"]:
        story = st["text"] if cond == "none" else stutter(st["text"], 6, 6000 + i)
        for fr in ["plain", "user", "own"]:
            if fr == "plain":
                ids = tok(story, return_tensors="pt").input_ids; n = 192
            else:
                msgs = ([{"role": "user", "content": "Continue this story:\n\n" + story}] if fr == "user" else
                        [{"role": "user", "content": "Write a short story."}, {"role": "assistant", "content": story},
                         {"role": "user", "content": "Continue."}])
                ids = tok(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False), return_tensors="pt").input_ids; n = 384
            g = gen(ids.cuda(), n, 7000 + i)
            res.append({"i": i, "p": st["p"], "cond": cond, "frame": fr, "story": story, "gen": g})
            print(f"[{time.time()-t0:6.0f}s] story {i:2d} {cond} {fr}", flush=True)
    json.dump(res, open("results_authorship.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
