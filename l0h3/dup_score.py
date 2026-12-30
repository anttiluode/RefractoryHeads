import torch, sys
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
torch.manual_seed(0)
MID = "Qwen/Qwen3-1.7B"
cfg = AutoConfig.from_pretrained(MID); cfg.num_hidden_layers = 5
tok = AutoTokenizer.from_pretrained(MID)
m = AutoModelForCausalLM.from_pretrained(MID, config=cfg, torch_dtype=torch.float32, attn_implementation="eager").eval()
CLOCK = {(0,0),(0,2),(0,4),(0,13),(1,2),(1,3),(1,7),(1,9),(1,14),(2,4),(2,12),(2,13),(3,7)}
N, R = 60, 8
prev = torch.zeros(5,16); dup = torch.zeros(5,16)
for r in range(R):
    seq = torch.randint(1000, 30000, (N,))
    ids = torch.cat([torch.tensor([tok.bos_token_id or 151643]), seq, seq]).unsqueeze(0)
    with torch.no_grad(): out = m(ids, output_attentions=True)
    for l, A in enumerate(out.attentions):          # A: 1 x H x T x T
        A = A[0]
        q = torch.arange(N+1, 2*N+1)                 # second copy
        prev[l] += A[:, q, q-1].mean(-1) / R
        dup[l]  += A[:, q, q-N].mean(-1) / R          # same token, earlier copy
def show(name, S):
    flat = sorted(((S[l,h].item(), l, h) for l in range(5) for h in range(16)), reverse=True)
    print(f'\n{name}: top 10')
    for v,l,h in flat[:10]: print(f'  L{l}H{h:<2} {v:.3f}' + ('  clock' if (l,h) in CLOCK else ''))
    rank = {(l,h): i+1 for i,(v,l,h) in enumerate(flat)}
    for hh in [(0,3),(1,10),(1,13)]: print(f'  L{hh[0]}H{hh[1]} rank {rank[hh]}/80  {S[hh].item():.3f}')
show('previous-token score', prev)
show('duplicate-token score (attention to the earlier copy of the same token)', dup)
