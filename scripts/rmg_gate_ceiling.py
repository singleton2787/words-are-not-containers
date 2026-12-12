#!/usr/bin/env python3
"""
rmg_gate_ceiling.py — The best any pre-generation gate could do on these data.

Each prompt was sampled 12 times, and most objects produced both relation-preserving and
relation-breaking continuations. A signal computed before generation sees the prompt,
not the sample, so it cannot tell a prompt's good samples from its bad ones. Scoring each
generation by its own prompt's observed failure rate (in-sample, so an optimistic upper
bound) gives the ceiling for sensitivity at <= 10% false alarms.

Usage:  python3 scripts/rmg_gate_ceiling.py
Writes: results/assurance_tests/gate_ceiling.json
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SOURCES = {"Qwen2-7B": RES / "semiotic_accuracy_results" / "semiotic_accuracy_generations_qwen.csv",
           "Mistral-7B": RES / "semiotic_accuracy_results" / "semiotic_accuracy_generations_mistral.csv",
           "Gemma-7B": RES / "semiotic_accuracy_results_gemma" / "semiotic_accuracy_generations.csv"}
out = {}
for name, f in SOURCES.items():
    d = pd.read_csv(f)
    a = d[d.behavior_label != "ambiguous"].copy()
    a["y"] = (a.behavior_label != "correct").astype(int)
    s = a.groupby("object").y.transform("mean").to_numpy(); y = a.y.to_numpy()
    best = (0.0, 0.0)
    for t in np.unique(s):
        fpr = np.mean(s[y == 0] > t); sens = np.mean(s[y == 1] > t)
        if fpr <= 0.10 and sens > best[0]:
            best = (float(sens), float(fpr))
    mixed = int(a.groupby("object").y.agg(lambda v: 0 < v.mean() < 1).sum())
    out[name] = {"oracle_auc": round(float(roc_auc_score(y, s)), 3), "sensitivity_at_fpr_le_0.10": round(best[0], 3),
                 "fpr": round(best[1], 3), "objects_with_both_outcomes": mixed, "n_objects": int(a.object.nunique())}
    print(f"{name}: oracle AUC {out[name]['oracle_auc']}; best sensitivity at FPR<=10%: {best[0]:.2f} "
          f"(FPR {best[1]:.2f}); objects with both outcomes: {mixed}/{out[name]['n_objects']}")
p = RES / "assurance_tests" / "gate_ceiling.json"
p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(out, indent=2))
print(f"\nSaved {p.relative_to(ROOT)}")
