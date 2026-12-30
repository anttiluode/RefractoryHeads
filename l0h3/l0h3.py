import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
MID="Qwen/Qwen3-1.7B"; cfg=AutoConfig.from_pretrained(MID); cfg.num_hidden_layers=5
tok=AutoTokenizer.from_pretrained(MID)
m=AutoModelForCausalLM.from_pretrained(MID,config=cfg,torch_dtype=torch.float32,attn_implementation="eager").eval()
txt=open(__import__("os").path.join(__import__("os").path.dirname(__file__), "story.txt"),encoding="utf-8").read()
ids=tok(txt,return_tensors="pt").input_ids
with torch.no_grad(): out=m(ids,output_attentions=True)
T=ids.shape[1]; toks=[tok.decode([i]) for i in ids[0]]
for (l,h) in [(0,3),(1,10),(1,13),(1,15),(2,11)]:
    A=out.attentions[l][0,h]
    self_=A.diagonal().mean().item(); first=A[1:,0].mean().item(); prev=A.diagonal(-1).mean().item()
    ent=-(A.clamp_min(1e-12).log()*A).sum(-1).mean().item()
    # distance profile
    pos=torch.arange(T).float(); dist=((pos[:,None]-pos[None,:]).clamp_min(0)*A).sum(-1)[10:].mean().item()
    print(f"L{l}H{h}: self {self_:.2f}  token0 {first:.2f}  prev {prev:.2f}  mean look-back {dist:.1f} tokens  entropy {ent:.2f}")
    if (l,h)==(0,3):
        for q in range(20,T,9):
            top=A[q].topk(3)
            print("   ",repr(toks[q]),"->",[(repr(toks[j]),round(v.item(),2)) for v,j in zip(top.values,top.indices)])
