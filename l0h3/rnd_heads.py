import json, re, sys, collections
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
H = 16
CLOCK04 = [(0,0),(0,2),(0,4),(0,13),(1,2),(1,3),(1,7),(1,9),(1,14),(2,4),(2,12),(2,13),(3,7)]
def rnd_heads(s):
    r = np.random.default_rng(5000 + s); out = []
    for l in range(5):
        n = sum(1 for a,b in CLOCK04 if a == l)
        pool = [h for h in range(H) if (l,h) not in CLOCK04]
        for h in r.choice(pool, n, replace=False): out.append((l,int(h)))
    return out
d = json.load(open(sys.argv[1], encoding='utf-8'))
dbl = re.compile(r'\b(\w+) \1\b', re.I)
def ndbl(t): return sum(1 for m in dbl.finditer(t) if m.group(1).lower() not in ('had','that','is','very'))
per_seed = {}
for s in range(10):
    c = [ndbl(d.get(f'{p}:rnd:{s}', '')) for p in ('village','lamp','train')]
    per_seed[s] = c
    print(s, 'doubles per prompt', c, 'heads', rnd_heads(s))
# per head: mean doubles when included vs not
score = collections.defaultdict(list)
allh = sorted({h for s in range(10) for h in rnd_heads(s)})
for h in allh:
    inc = [sum(per_seed[s]) for s in range(10) if h in rnd_heads(s)]
    exc = [sum(per_seed[s]) for s in range(10) if h not in rnd_heads(s)]
    score[h] = (np.mean(inc), len(inc), np.mean(exc))
print('\nheads whose inclusion goes with doubling (mean doubles/seed incl vs excl, n incl):')
for h,(a,n,b) in sorted(score.items(), key=lambda x: -x[1][0]+x[1][2])[:12]:
    print(h, f'{a:.1f} vs {b:.1f}  n={n}')
