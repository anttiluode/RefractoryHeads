"""Lagged hearing: every head hears the whole population's beat fraction from the PREVIOUS token (coupling in time,
not depth). py -3.13 hear_lag.py 192"""
import json, math, sys, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
MID = "Qwen/Qwen3-1.7B"
TAU, THETA, KAPPA = 4.0, 0.15, 1.0
T_GEN = int(sys.argv[1]) if len(sys.argv) > 1 else 192
BURN = min(32, T_GEN // 4)   # metrics skip the first tokens
PROMPTS = [
    "Write a long poem about a lighthouse keeper who forgets the sea.\n\n",
    "The old man opened the door and saw that the river had come into the village. He",
    "Explain, step by step, why the sky is blue and why sunsets are red.",
    "Here is a list of strange inventions, each with a short description:\n1.",
]
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32).cuda().eval()
L, H, D = model.config.num_hidden_layers, model.config.num_attention_heads, model.config.head_dim
dev = "cuda"


class Heads:
    """State shared by the 28 o_proj pre-hooks."""
    def __init__(self):
        self.mode = None
        self.reset()

    def reset(self):
        rand0 = self.mode is None or self.mode.get("kappa", 0) >= 0   # metronome starts in phase, the rest at random phases
        self.m = torch.rand(L, H, device=dev, generator=torch.Generator(device=dev).manual_seed(7)) if rand0 else torch.zeros(L, H, device=dev)
        self.med = torch.ones(L, H, device=dev)
        self.beats, self.gates, self.drive = [], [], []
        self.row_b, self.row_g, self.row_a = [], [], []
        self.lag_frac = torch.tensor(0.0, device=dev)   # P(t-1), all 448 heads
        self.cur_sum = torch.tensor(0.0, device=dev)

    def hook(self, l):
        def pre(mod, args):
            x = args[0]
            b, t, _ = x.shape
            o = x.view(b, t, H, D)
            n = o.norm(dim=-1)[0]                      # (t, H)
            if t > 1:                                  # prefill: learn each head's median drive, no gating
                self.med[l] = n.median(0).values.clamp_min(1e-6)
                return None
            a = n[0] / self.med[l]
            mode = self.mode
            if mode["kind"] == "replay":
                g = mode["gates"][self.step, l]
                fire = torch.zeros(H, dtype=torch.bool, device=dev)
            else:
                w = mode.get("hear", 0.0)
                if w:
                    self.m[l] = (self.m[l] + w * self.lag_frac).clamp(0, 1)
                g = 1 - mode["alpha"] * self.m[l]
                fire = (self.m[l] < THETA) & (a > mode["kappa"])
            out = (o * g.view(1, 1, H, 1)).view(b, t, H * D)
            self.m[l] = torch.where(fire, torch.ones_like(self.m[l]), self.m[l] * math.exp(-1 / TAU))
            self.cur_sum = self.cur_sum + fire.float().sum()
            if l == L - 1:
                self.lag_frac = self.cur_sum / (L * H); self.cur_sum = torch.zeros_like(self.cur_sum)
            self.row_b.append(fire.float()); self.row_g.append(g.float()); self.row_a.append(a)
            if l == L - 1:
                self.beats.append(torch.stack(self.row_b).cpu()); self.gates.append(torch.stack(self.row_g).cpu())
                self.drive.append(torch.stack(self.row_a).cpu())
                self.row_b, self.row_g, self.row_a = [], [], []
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
    B = torch.stack(S.beats).numpy()[:T_GEN]        # (T, L, H)
    G = torch.stack(S.gates).numpy()[:T_GEN]
    return ids[0].tolist(), gen, B, G


@torch.no_grad()
def clean_nll(prompt_ids, gen):
    S.mode = {"kind": "rule", "alpha": 0.0, "kappa": KAPPA}; S.reset()
    ids = torch.tensor([prompt_ids + gen], device=dev)
    S.step = 0
    lp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
    tgt = ids[0, 1:]
    nll = -lp.gather(1, tgt[:, None])[:, 0]
    return nll[len(prompt_ids) - 1:].mean().item()


def peak(x):
    x = np.asarray(x, float) - np.mean(x)
    if x.std() == 0:
        return 0.0, 0.0
    p = np.abs(np.fft.rfft(x)) ** 2
    p = p[2:]                                       # drop DC and the slowest bin
    k = int(p.argmax()) + 2
    return float(p.max() / p.mean()), float(len(x) / k)


def synchrony(B):
    s = B.reshape(len(B), -1)
    P = s.mean(1)
    v = s.var(0).mean()
    return float(P.var() / v) if v > 0 else 0.0, P


def punct(gen):
    marks = set(".,;:!?\n")
    return [int(any(c in marks for c in tok.decode([i]))) for i in gen]


def isi_cv(B):
    cvs = []
    for h in B.reshape(len(B), -1).T:
        t = np.flatnonzero(h)
        if len(t) > 3:
            d = np.diff(t); cvs.append(d.std() / d.mean())
    return float(np.median(cvs)) if cvs else float("nan")


arms = {
    "refr05": {"kind": "rule", "alpha": 0.5, "kappa": KAPPA},
    "lag+0.3": {"kind": "rule", "alpha": 0.5, "kappa": KAPPA, "hear": 0.3},
    "lag+0.8": {"kind": "rule", "alpha": 0.5, "kappa": KAPPA, "hear": 0.8},
    "lag-0.3": {"kind": "rule", "alpha": 0.5, "kappa": KAPPA, "hear": -0.3},
    "lag-0.8": {"kind": "rule", "alpha": 0.5, "kappa": KAPPA, "hear": -0.8},
    "lag-2": {"kind": "rule", "alpha": 0.5, "kappa": KAPPA, "hear": -2.0},
}
rng = np.random.default_rng(0)
res, texts = {}, {}
t0 = time.time()
for pi, prompt in enumerate(PROMPTS):
    seed = 1000 + pi
    for name, mode in list(arms.items()):
        if name == "null":
            G10 = res[(pi, "refr05")]["G"]
            sh = np.stack([np.roll(G10[:, l, h], rng.integers(1, T_GEN)) for l in range(L) for h in range(H)], 1)
            mode = {"kind": "replay", "gates": torch.tensor(sh.reshape(T_GEN, L, H), device=dev)}
        pids, gen, B, G = generate(prompt, mode, seed)
        Bb = B[BURN:]
        chi, P = synchrony(Bb)
        np.savez_compressed(f"runs_lag/p{pi}_{name}.npz", beats=B.astype(np.uint8), gates=G.astype(np.float16), gen=np.array(gen))
        r = dict(G=G, chi=chi, pop_peak=peak(P), text_peak=peak(punct(gen)[BURN:]), cv=isi_cv(Bb),
                 rate=float(Bb.mean()), duty=float(G.mean()), nll=clean_nll(pids, gen), P=P.tolist())
        res[(pi, name)] = r
        texts[f"{pi}:{name}"] = tok.decode(gen)
        print(f"[{time.time()-t0:5.0f}s] p{pi} {name:7s} chi={chi:.3f} popPeak={r['pop_peak'][0]:.1f}@{r['pop_peak'][1]:.1f} "
              f"textPeak={r['text_peak'][0]:.1f}@{r['text_peak'][1]:.1f} cv={r['cv']:.2f} rate={r['rate']:.3f} "
              f"duty={r['duty']:.2f} nll={r['nll']:.2f}", flush=True)

names = list(arms)
summary = {n: {k: float(np.mean([res[(pi, n)][k] if not isinstance(res[(pi, n)][k], tuple) else res[(pi, n)][k][0]
                                 for pi in range(len(PROMPTS))]))
               for k in ["chi", "pop_peak", "text_peak", "cv", "rate", "duty", "nll"]} for n in names}
for n in names:
    print(n, {k: round(v, 3) for k, v in summary[n].items()})
json.dump({"params": dict(tau=TAU, theta=THETA, kappa=KAPPA, T=T_GEN, burn=BURN), "summary": summary,
           "per_run": {f"{pi}:{n}": {k: v for k, v in res[(pi, n)].items() if k != "G"} for (pi, n) in res}},
          open("results_lag.json", "w", encoding="utf-8"), indent=1)
json.dump(texts, open("texts_lag.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
