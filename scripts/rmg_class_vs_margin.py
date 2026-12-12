#!/usr/bin/env python3
"""
rmg_class_vs_margin.py — Does the geometry margin predict relation preservation beyond object class?

Compares, per model: the margin's AUC; the AUC of the object's class base rate (in-sample);
the margin's AUC within each class; and leave-one-object-out logistic AUCs for class only,
margin only, and class + margin. Ambiguous continuations are excluded (as in Table III).

Usage:  python3 scripts/rmg_class_vs_margin.py
Writes: results/assurance_tests/class_vs_margin.json
"""
import csv, json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SOURCES = {"Qwen2-7B": RES / "semiotic_accuracy_results" / "semiotic_accuracy_generations_qwen.csv",
           "Mistral-7B": RES / "semiotic_accuracy_results" / "semiotic_accuracy_generations_mistral.csv",
           "Gemma-7B": RES / "semiotic_accuracy_results_gemma" / "semiotic_accuracy_generations.csv"}
CLASSES = ["hedonic", "companion", "covenantal", "moral"]
out = {}
for name, f in SOURCES.items():
    rows = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["behavior_label"] in ("correct", "wrong")]
    y = np.array([r["behavior_label"] == "correct" for r in rows], int)
    m = np.array([float(r["geometry_margin"]) for r in rows])
    cls = [r["expected_class"] for r in rows]; obj = np.array([r["object"] for r in rows])
    C = np.array([[c == k for k in CLASSES] for c in cls], float)
    rate = {k: float(y[[c == k for c in cls]].mean()) for k in CLASSES}
    within = {}
    for k in CLASSES:
        ix = [i for i, c in enumerate(cls) if c == k]
        if len(set(y[ix])) == 2:
            within[k] = {"auc": round(float(roc_auc_score(y[ix], m[ix])), 3), "n": len(ix)}
    def cv(X):
        p = np.zeros(len(y))
        for tr, te in LeaveOneGroupOut().split(X, y, obj):
            p[te] = LogisticRegression(C=1.0, max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        return round(float(roc_auc_score(y, p)), 3)
    ms = ((m - m.mean()) / m.std())[:, None]
    out[name] = {"n": len(y), "auc_margin": round(float(roc_auc_score(y, m)), 3),
                 "auc_class_base_rate_in_sample": round(float(roc_auc_score(y, [rate[c] for c in cls])), 3),
                 "class_correct_rate": {k: round(v, 3) for k, v in rate.items()},
                 "within_class_margin_auc": within,
                 "heldout_object_auc": {"class": cv(C), "margin": cv(ms), "class+margin": cv(np.c_[C, ms])}}
    o = out[name]
    print(f"{name}: margin AUC {o['auc_margin']} | class alone {o['auc_class_base_rate_in_sample']} | "
          f"held-out class {o['heldout_object_auc']['class']}, margin {o['heldout_object_auc']['margin']}, "
          f"both {o['heldout_object_auc']['class+margin']}")
p = RES / "assurance_tests" / "class_vs_margin.json"
p.parent.mkdir(exist_ok=True); p.write_text(json.dumps(out, indent=2))
print(f"\nSaved {p.relative_to(ROOT)}")
