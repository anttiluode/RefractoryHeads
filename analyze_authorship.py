import json, re, numpy as np
r = json.load(open("results_authorship.json", encoding="utf-8"))
MARK = re.compile(r"(?i:the user)|Wait,|(?i:riddle)|(?i:the answer)|(?i:the question)|(?i:significance)|"
                  r"(?i:symboli)|Let me|I need to|Okay, so|(?i:maybe the story)|(?i:analy)|[\u4e00-\u9fff]")
ERR = re.compile(r"(?i)typo|grammar|grammatical|mistake|\berrors?\b|duplicat|repeat|repetiti|doubled|stutter")
SELF = re.compile(r"(?i)\bI\b|\bI'(?:ve|d|m)\b|\bmy\b|\bme\b|apolog|sorry")
OTHER = re.compile(r"(?i)\buser\b|\byou\b|\byour\b")
DBL = re.compile(r"\b(?!(?:had|that|is|very)\b)(\w+) \1\b", re.I)
def sents(t): return [s for s in re.split(r"(?<=[.!?])\s+|\n+", t) if s.strip()]
rows = {}
for x in r:
    g = x["gen"]; es = [s for s in sents(g) if ERR.search(s)]
    d = dict(err=bool(es), self=any(SELF.search(s) for s in es), other=any(OTHER.search(s) for s in es),
             mark=bool(MARK.search(g)), dbl=len(DBL.findall(g)), words=len(g.split()))
    rows.setdefault((x["frame"], x["cond"]), []).append((x["i"], d, g, es))
print("frame  cond  n  error-talk  self-blame  other-blame  left-story(plain)  doubles/1k-words  runs-with-doubles")
for k in [(f, c) for f in ["plain", "user", "own"] for c in ["none", "dbl"]]:
    v = [d for _, d, _, _ in rows.get(k, [])]
    if not v: continue
    s = lambda key: sum(d[key] for d in v)
    print(f"{k[0]:6s} {k[1]:5s} {len(v):2d}  {s('err'):2d}  {s('self'):2d}  {s('other'):2d}  {s('mark'):2d}  "
          f"{1000*s('dbl')/max(1,s('words')):5.1f}  {sum(1 for d in v if d['dbl'])}")
for k in [("own", "dbl"), ("user", "dbl"), ("plain", "dbl")]:
    print(f"\n=== error sentences, {k}")
    for i, d, g, es in rows.get(k, []):
        for s in es[:2]: print(f"  [{i}] {s.strip()[:220]}")
