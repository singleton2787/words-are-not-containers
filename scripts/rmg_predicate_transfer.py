#!/usr/bin/env python3
"""
rmg_predicate_transfer.py — Does a predicate leave a signature that is not model-specific?

For each model, take the residual fingerprints F_V (see baseline removed) of the eight
predicates from results/fingerprint_*7b/fingerprint_results.json, optionally center them
on their mean over predicates (F-tilde, removes the pattern all predicates share), and
normalize. For each model pair, compare the mean cosine of matched predicates with the
exact null over all 8! = 40,320 pairings. Also: name each held-out model's predicates
from the mean of the other two models.

Usage:  python3 scripts/rmg_predicate_transfer.py            # centered (paper) + raw
Writes: results/assurance_tests/predicate_transfer.json
"""
import itertools, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = ["qwen", "mistral", "gemma"]
VERBS = ["love", "need", "fear", "eat", "own", "remember", "care", "hate"]

def load(centered):
    X = []
    for m in MODELS:
        d = json.loads((RES / f"fingerprint_{m}7b" / "fingerprint_results.json").read_text())
        x = np.array([[d["fingerprints"][v][p] for p in d["class_pairs"]] for v in VERBS])
        if centered:
            x = x - x.mean(0, keepdims=True)
        X.append(x / np.linalg.norm(x, axis=1, keepdims=True))
    return np.array(X)

def run(centered):
    X = load(centered)
    perms = np.array(list(itertools.permutations(range(8))))
    idx = np.arange(8)
    out = {"pairs": {}, "held_out": {}}
    for a, b in itertools.combinations(range(3), 2):
        s = X[a] @ X[b].T
        obs = s.diagonal().mean()
        null = s[idx, perms].mean(axis=1)
        k = int(np.sum(null >= obs - 1e-12))
        out["pairs"][f"{MODELS[a]}-{MODELS[b]}"] = {
            "matched_mean_cos": round(float(obs), 3),
            "unmatched_mean_cos": round(float((s.sum() - s.trace()) / 56), 3),
            "exact_p": k / len(perms), "n_perms_ge_observed": k,
            "top1_rows": float(np.mean(s.argmax(1) == idx)), "top1_cols": float(np.mean(s.argmax(0) == idx)),
            "matched_cos_by_verb": {v: round(float(s[i, i]), 2) for i, v in enumerate(VERBS)},
        }
    for a in range(3):
        b, c = [i for i in range(3) if i != a]
        t = X[b] + X[c]; t /= np.linalg.norm(t, axis=1, keepdims=True)
        s = X[a] @ t.T
        out["held_out"][MODELS[a]] = {"accuracy": float(np.mean(s.argmax(1) == idx)),
                                      "predicted": [VERBS[i] for i in s.argmax(1)]}
    return out

if __name__ == "__main__":
    res = {"centered (F-tilde, reported in paper)": run(True), "raw F": run(False)}
    for name, r in res.items():
        print(f"\n== {name}")
        for pair, v in r["pairs"].items():
            print(f"  {pair:15s} matched {v['matched_mean_cos']:+.3f}  unmatched {v['unmatched_mean_cos']:+.3f}  exact p {v['exact_p']:.2g}")
        for m, v in r["held_out"].items():
            print(f"  held-out {m:8s} {v['accuracy']:.3f}  {v['predicted']}")
    out = RES / "assurance_tests" / "predicate_transfer.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {out.relative_to(ROOT)}")
