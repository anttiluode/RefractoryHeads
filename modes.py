"""Fourth probe: text modes over many seeds. py -3.13 modes.py [n_seeds]
Same rule as refractory.py / hear.py / hear_lag.py, in one hook. Saves runs_modes/<prompt>_<arm>_<seed>.npz."""
import json, math, os, sys, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
MID = "Qwen/Qwen3-1.7B"
TAU, THETA, KAPPA = 4.0, 0.15, 1.0
T_GEN = 192
N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
PROMPTS = {
    "village": "The old man opened the door and saw that the river had come into the village. He",
    "lamp": "The lighthouse keeper climbed the stairs and found that the lamp had gone out. She",
    "train": "When the train stopped in the middle of the forest, the passengers looked at each other. Nobody",
}
ARMS = {
    "clean": {"kind": "rule", "alpha": 0.0, "kappa": KAPPA},
    "refr05": {"kind": "rule", "alpha": 0.5, "kappa": KAPPA},
    "null": None,                                   # refr05's own gates, shifted in time per head
    "metro05": {"kind": "rule", "alpha": 0.5, "kappa": -1.0},
    "lag+0.8": {"kind": "rule", "alpha": 0.5, "kappa": KAPPA, "lag": 0.8},
    "depth+8": {"kind": "rule", "alpha": 0.5, "kappa": KAPPA, "depth": 8.0},
    "const": None,                                  # added after Gemini's review: constant dimming, no pattern
    # fifth probe: the same rule confined to a band of 10 layers (bottom 0-9, middle 9-18, top 18-27)
    "refr10": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA},
    "bot05": {"kind": "rule", "alpha": 0.5, "kappa": KAPPA, "band": (0, 10)},
    "top05": {"kind": "rule", "alpha": 0.5, "kappa": KAPPA, "band": (18, 28)},
    "bot10": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA, "band": (0, 10)},
    "mid10": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA, "band": (9, 19)},
    "top10": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA, "band": (18, 28)},
    # static versions (after Gemini's review): the band's own mean gate from the matching refractory run, no rhythm
    "cbot10": ("bot10", (0, 10)),
    "ctop10": ("top10", (18, 28)),
    # sixth probe: split the bottom band (layers 0-4 vs 5-9), rhythmic alpha 1.0 and static
    "b04": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA, "band": (0, 5)},
    "b59": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA, "band": (5, 10)},
    "cb04": ("b04", (0, 5)),
    "cb59": ("b59", (5, 10)),
    # seventh probe: only ClockToContent's clock family inside layers 0-4 (13 of 80 heads), alpha 1.0
    "clk": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA, "heads": "clock"},
    "rnd": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA, "heads": "random"},      # 13 non-clock heads, per-layer matched, drawn per run
    "nonclk": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA, "heads": "nonclock"}, # the other 67 heads of layers 0-4
    "cclk": "static_clock",
    # ninth probe (Observer Claude's preregistration): L0H3
    "h03": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA, "heads": "h03"},
    "h0rnd": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA, "heads": "h0rnd"},
    "nonclkm": {"kind": "rule", "alpha": 1.0, "kappa": KAPPA, "heads": "nonclkm"},
    # tenth probe (Observer Claude's preregistration): L0H3 steady at its mean gate, and its own gates shuffled in time
    "ch03": "static_h03",
    "sh03": "shuffle_h03",                                                        # clock heads at clk's mean gate
}
CLOCK04 = [(0, 0), (0, 2), (0, 4), (0, 13), (1, 2), (1, 3), (1, 7), (1, 9), (1, 14), (2, 4), (2, 12), (2, 13), (3, 7)]


def head_mask(kind, s):
    m = torch.zeros(L, H, dtype=torch.bool, device=dev)
    if kind == "clock":
        for l, h in CLOCK04: m[l, h] = True
    elif kind == "nonclock":
        m[0:5] = True
        for l, h in CLOCK04: m[l, h] = False
    elif kind == "h03":
        m[0, 3] = True
    elif kind == "h0rnd":
        pool = [h for h in range(H) if (0, h) not in CLOCK04 and h != 3]
        m[0, int(np.random.default_rng(6000 + s).choice(pool))] = True
    elif kind == "nonclkm":
        m[0:5] = True
        for l, h in CLOCK04: m[l, h] = False
        m[0, 3] = False
    elif kind == "random":
        r = np.random.default_rng(5000 + s)
        for l in range(5):
            n = sum(1 for a, b in CLOCK04 if a == l)
            pool = [h for h in range(H) if (l, h) not in CLOCK04]
            for h in r.choice(pool, n, replace=False): m[l, int(h)] = True
    return m
ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None   # e.g. "const" to run only that arm
OUT = "runs_modes"
os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32).cuda().eval()
L, H, D = model.config.num_hidden_layers, model.config.num_attention_heads, model.config.head_dim
dev = "cuda"


class Heads:
    def __init__(self):
        self.mode = None
        self.reset()

    def reset(self):
        rand0 = self.mode is None or self.mode.get("kappa", 0) >= 0
        self.m = torch.rand(L, H, device=dev, generator=torch.Generator(device=dev).manual_seed(7)) if rand0 else torch.zeros(L, H, device=dev)
        self.med = torch.ones(L, H, device=dev)
        self.beats, self.gates = [], []
        self.row_b, self.row_g = [], []
        self.lag_frac = torch.tensor(0.0, device=dev)
        self.cur_sum = torch.tensor(0.0, device=dev)
        self.prev_frac = torch.tensor(0.0, device=dev)

    def hook(self, l):
        def pre(mod, args):
            x = args[0]
            b, t, _ = x.shape
            o = x.view(b, t, H, D)
            n = o.norm(dim=-1)[0]
            if t > 1:
                self.med[l] = n.median(0).values.clamp_min(1e-6)
                return None
            a = n[0] / self.med[l]
            mode = self.mode
            if mode["kind"] == "replay":
                g = mode["gates"][self.step, l]
                fire = torch.zeros(H, dtype=torch.bool, device=dev)
            else:
                if mode.get("lag"):
                    self.m[l] = (self.m[l] + mode["lag"] * self.lag_frac).clamp(0, 1)
                if mode.get("depth"):
                    self.m[l] = (self.m[l] + mode["depth"] * self.prev_frac).clamp(0, 1)
                g = 1 - mode["alpha"] * self.m[l]
                if mode.get("mask") is not None:
                    g = torch.where(mode["mask"][l], g, torch.ones_like(g))
                band = mode.get("band")
                if band and not (band[0] <= l < band[1]):
                    g = torch.ones_like(g)
                fire = (self.m[l] < THETA) & (a > mode["kappa"])
            out = (o * g.view(1, 1, H, 1)).view(b, t, H * D)
            self.m[l] = torch.where(fire, torch.ones_like(self.m[l]), self.m[l] * math.exp(-1 / TAU))
            self.prev_frac = fire.float().mean()
            self.cur_sum = self.cur_sum + fire.float().sum()
            if l == L - 1:
                self.lag_frac = self.cur_sum / (L * H); self.cur_sum = torch.zeros_like(self.cur_sum)
            self.row_b.append(fire.float()); self.row_g.append(g.float())
            if l == L - 1:
                self.beats.append(torch.stack(self.row_b).cpu()); self.gates.append(torch.stack(self.row_g).cpu())
                self.row_b, self.row_g = [], []
            return (out,)
        return pre


S = Heads()
for l, layer in enumerate(model.model.layers):
    layer.self_attn.o_proj.register_forward_pre_hook(S.hook(l))


@torch.no_grad()
def generate(prompt, mode, seed):
    S.mode = mode; S.reset()
    ids = tok(prompt, return_tensors="pt").input_ids.to(dev)
    g = torch.Generator(device=dev).manual_seed(seed)
    out = model(ids, use_cache=True)
    past, logits, gen = out.past_key_values, out.logits[:, -1], []
    for step in range(T_GEN):
        nxt = torch.multinomial(torch.softmax(logits / 0.8, -1), 1, generator=g)
        gen.append(nxt.item())
        S.step = step
        out = model(nxt, past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1]
    B = torch.stack(S.beats).numpy()[:T_GEN]
    G = torch.stack(S.gates).numpy()[:T_GEN]
    return gen, B, G


texts = json.load(open("texts_modes.json", encoding="utf-8")) if os.path.exists("texts_modes.json") else {}
t0 = time.time()
rng = np.random.default_rng(0)
for pname, prompt in PROMPTS.items():
    for s in range(N_SEEDS):
        seed = 2000 + s
        G05 = None
        for arm, mode in ARMS.items():
            fn = f"{OUT}/{pname}_{arm}_{s}.npz"
            if ONLY and arm not in ONLY:
                if arm == "refr05":
                    G05 = np.load(f"{OUT}/{pname}_refr05_{s}.npz")["gates"].astype(np.float32)
                continue
            if arm == "const":                      # refr05's mean gate, the same for every head and token
                mode = {"kind": "replay", "gates": torch.full((T_GEN, L, H), float(G05.mean()), device=dev)}
            if isinstance(mode, dict) and isinstance(mode.get("heads"), str):
                mode = dict(mode, mask=head_mask(mode["heads"], s))
            if mode in ("static_h03", "shuffle_h03"):
                Gh = np.load(f"{OUT}/{pname}_h03_{s}.npz")["gates"].astype(np.float32)[:, 0, 3]
                g = torch.ones((T_GEN, L, H), device=dev)
                if mode == "static_h03":
                    g[:, 0, 3] = float(Gh.mean())
                else:
                    g[:, 0, 3] = torch.tensor(np.random.default_rng(7000 + s).permutation(Gh), device=dev)
                mode = {"kind": "replay", "gates": g}
            if mode == "static_clock":
                Gc = np.load(f"{OUT}/{pname}_clk_{s}.npz")["gates"].astype(np.float32)
                cm = head_mask("clock", s).cpu().numpy()
                g = torch.ones((T_GEN, L, H), device=dev)
                g[:, torch.tensor(cm, device=dev)] = float(Gc[:, cm].mean())
                mode = {"kind": "replay", "gates": g}
            if isinstance(mode, tuple):
                src, (b0, b1) = mode
                Gs = np.load(f"{OUT}/{pname}_{src}_{s}.npz")["gates"].astype(np.float32)
                g = torch.ones((T_GEN, L, H), device=dev)
                g[:, b0:b1] = float(Gs[:, b0:b1].mean())
                mode = {"kind": "replay", "gates": g}
            if arm == "null":
                sh = np.stack([np.roll(G05[:, l, h], rng.integers(1, T_GEN)) for l in range(L) for h in range(H)], 1)
                mode = {"kind": "replay", "gates": torch.tensor(sh.reshape(T_GEN, L, H), device=dev)}
            gen, B, G = generate(prompt, mode, seed)
            if arm == "refr05":
                G05 = G
            np.savez_compressed(fn, beats=B.astype(np.uint8), gates=G.astype(np.float16), gen=np.array(gen))
            texts[f"{pname}:{arm}:{s}"] = tok.decode(gen)
            print(f"[{time.time()-t0:5.0f}s] {pname} {arm:8s} seed {s}", flush=True)
        json.dump(texts, open("texts_modes.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("done")
