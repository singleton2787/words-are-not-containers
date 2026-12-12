# Assurance tests (December 2026)

Outputs of four CPU-only scripts that separate semantic representation, relational integrity and operational assurance. See `docs/RESULTS.md` §19.

| File | Script | What it tests |
|---|---|---|
| `predicate_transfer.json` | `scripts/rmg_predicate_transfer.py` | Do predicate fingerprints match across Qwen, Mistral and Gemma? (exact 8! permutation test) |
| `class_vs_margin.json` | `scripts/rmg_class_vs_margin.py` | Does the geometry margin predict relation preservation beyond object class? |
| `rmg_gate_pilot_results.csv` | `scripts/rmg_gate_pilot.py` | Margin, class and both as a gate at ≤10% false alarms, objects held out |
| `gate_ceiling.json` | `scripts/rmg_gate_ceiling.py` | Best sensitivity any pre-generation gate could reach on these data |

Labels are the keyword classifier's; the blind human annotation will check them.
