"""Pack saved beat rasters + tokens into eeg_data.js for eeg.html. py -3.13 export_eeg.py"""
import base64, json, os, numpy as np
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
ARMS = [("clean", "runs", "Rule measured, no gating"), ("refr025", "runs", "Refractory, alpha 0.25"),
        ("refr05", "runs", "Refractory, alpha 0.5"), ("refr10", "runs", "Refractory, alpha 1.0"),
        ("null", "runs", "Shuffled gates (null)"), ("metro05", "runs", "Forced metronome"),
        ("hear+3", "runs_hear", "Depth hearing +3 (alternating layers)"), ("hear+8", "runs_hear", "Depth hearing +8"),
        ("hear-3", "runs_hear", "Depth hearing -3 (avalanche)"), ("hear-8", "runs_hear", "Depth hearing -8 (rule off)"),
        ("lag+0.3", "runs_lag", "Time hearing +0.3"), ("lag+0.8", "runs_lag", "Time hearing +0.8 (locked)"),
        ("lag-0.3", "runs_lag", "Time hearing -0.3"), ("lag-0.8", "runs_lag", "Time hearing -0.8"),
        ("lag-2", "runs_lag", "Time hearing -2")]
PROMPTS = ["Lighthouse poem", "River village", "Why the sky is blue", "Strange inventions"]
out = {"L": 28, "H": 16, "prompts": PROMPTS, "arms": [], "runs": {}}
for name, d, label in ARMS:
    if not os.path.exists(f"{d}/p0_{name}.npz"):
        continue
    out["arms"].append({"id": name, "label": label})
    for p in range(4):
        z = np.load(f"{d}/p{p}_{name}.npz")
        B = z["beats"].astype(bool)
        if name == "null":                      # replayed gates: a beat is where the shifted gate hits 1 - alpha
            B = z["gates"].astype(np.float32) <= 0.5001
        out["runs"][f"{p}:{name}"] = {"beats": base64.b64encode(np.packbits(B.reshape(-1))).decode(),
                                      "tokens": [tok.decode([int(i)]) for i in z["gen"]]}
open("eeg_data.js", "w", encoding="utf-8").write("window.EEG=" + json.dumps(out, ensure_ascii=False) + ";")
print(len(out["arms"]), "arms", os.path.getsize("eeg_data.js") // 1024, "KB")
