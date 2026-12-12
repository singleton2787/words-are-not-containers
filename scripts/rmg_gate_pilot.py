#!/usr/bin/env python3
"""
rmg_gate_pilot.py — The geometry margin as a gate, at a fixed false-alarm rate.

For each model and two labelling policies (ambiguous excluded / ambiguous counted as
failure), compare three signals for flagging relation failures: object class alone,
the class-centroid margin alone, and class + margin. Outer loop: leave one object out.
Inner loop: leave one more object out to calibrate a threshold for <= 10% false alarms
on the training objects. Report held-out AUC, sensitivity and false-alarm rate.

Usage:  python3 scripts/rmg_gate_pilot.py
Writes: results/assurance_tests/rmg_gate_pilot_results.csv
"""
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SOURCES = [("Qwen", RES / "semiotic_accuracy_results" / "semiotic_accuracy_generations_qwen.csv"),
           ("Mistral", RES / "semiotic_accuracy_results" / "semiotic_accuracy_generations_mistral.csv"),
           ("Gemma", RES / "semiotic_accuracy_results_gemma" / "semiotic_accuracy_generations.csv")]

rows = []
for model, path in SOURCES:
    d = pd.read_csv(path)
    for policy in ["exclude", "ambiguous_failure"]:
        a = (d[d.behavior_label != "ambiguous"] if policy == "exclude" else d).reset_index(drop=True)
        y = (a.behavior_label != "correct").to_numpy(int)
        g = a.object.to_numpy(); c = pd.get_dummies(a.expected_class).to_numpy(float)
        m = a.geometry_margin.to_numpy(); objects = np.unique(g)
        for method in ["class", "margin", "class_margin"]:
            def predict(tr, te):
                if method == "margin":
                    return -m[te]
                x = c.copy()
                if method == "class_margin":
                    u = a.loc[tr, ["object", "geometry_margin"]].drop_duplicates("object").geometry_margin
                    x = np.column_stack([x, (m - u.mean()) / max(u.std(ddof=0), 1e-12)])
                counts = pd.Series(g[tr]).value_counts()
                w = np.array([1 / counts[v] for v in g[tr]]); w *= len(w) / w.sum()
                fit = LogisticRegression(C=1, max_iter=1000).fit(x[tr], y[tr], sample_weight=w)
                return fit.predict_proba(x[te])[:, 1]
            flags = np.zeros(len(a), bool); scores = np.zeros(len(a))
            for obj in objects:
                tr = g != obj; te = ~tr; inner = np.full(len(a), np.nan)
                for v in objects[objects != obj]:
                    val = g == v; inner[val] = predict(tr & ~val, val)
                # largest achievable sensitivity at training cross-validated FPR <= .10; strict > threshold handles ties
                neg = inner[tr & (y == 0)]
                threshold = np.sort(neg)[max(0, len(neg) - int(np.floor(.1 * len(neg))) - 1)]
                scores[te] = predict(tr, te); flags[te] = scores[te] > threshold
            tp = int(sum(flags & (y == 1))); fp = int(sum(flags & (y == 0))); n1 = int(sum(y)); n0 = len(y) - n1
            rows.append(dict(model=model, policy=policy, method=method, auc=roc_auc_score(y, scores),
                             failures=n1, successes=n0, detected=tp, false_alarms=fp,
                             sensitivity=tp / n1, fpr=fp / n0, flag_rate=flags.mean()))

r = pd.DataFrame(rows)
print(r.round(3).to_string(index=False))
out = RES / "assurance_tests" / "rmg_gate_pilot_results.csv"
out.parent.mkdir(exist_ok=True); r.to_csv(out, index=False)
print(f"\nSaved {out.relative_to(ROOT)}")
