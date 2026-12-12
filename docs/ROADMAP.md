# Roadmap and known issues

Status as of December 2026. Open items are listed honestly so anyone replicating this work knows where the soft spots are.

## Next

- [ ] **Blind human annotation (in progress, December 2026).** A stratified sample of 180 continuations (20 per keyword label per model, all 20 objects per model) is out with four reviewers on a one-click 0/1/2 scoring page. It answers three questions: does the margin predict human-rated correctness, is the class effect real or a keyword-scoring artifact, and what are the "ambiguous" continuations. The sampler and weighted analysis go into `annotation/` once the sheets are back, so the stratification can't unblind reviewers early. The original 150-item kit (`run_suite.py --component annotation`) remains available.
- [ ] **Directional relational contrast.** Measure Δh = h(s_expected) − h(s_counterfactual), averaged over many controlled pairs, separately for role reversal ("John trusts Mary" vs "Mary trusts John"), polarity and predicate substitution, read out at a fixed suffix so prompts end on the same tokens. Controls: meaning-preserving rewrites ("Mary is trusted by John") and meaning-reversing ones without a negation word ("John distrusts Mary"). It must beat a lexical baseline, object class, prompt NLL and a linear probe on held-out names, predicates and templates, then improve the gate against the ceiling in RESULTS §19. A hypothesis, not a result. Runs on Qwen2-0.5B/1.5B on CPU.
- [ ] **NLL and linear-probe baselines for the margin.** Needed before the margin can be credited with information a probe wouldn't recover.
- [ ] **Held-out OrdVec test:** *love*, *see* and *bought* on the same objects, K and layer fixed in advance, possessive balanced.
- [ ] **Fix the layer-role generation score.** `geo_margin()` in `scripts/hsg_ordvec_layer_role_test_2.py` measures the gap between the two nearest class centroids without checking which class is expected. It needs to be similarity to the expected centroid minus the best wrong one. After the fix, rerun with several generations per probe; two recovered runs show the 12-sample score swings by 0.25 per layer from sampling alone (`results/provenance/`). The Q_full and Q_ordvec columns aren't affected.
- [ ] **Exp B (predicate-licensed fields) on Mistral and Gemma.** Qwen only so far.
- [ ] **Layer sweep on Mistral and Gemma.** Does the mid-network peak seen in Qwen generalize?
- [ ] **Bigger idiom set.** Three phrases today, and "spill the beans" is near zero in every model. Ten to fifteen would make the result solid.
- [ ] **Directional margin at scale.** The 39% vs 14% pilot has 25 cases. The next step is 20+ scenarios with human annotation.
- [ ] **Reverse-inference reconstruction.** Designed and partly run.

## Known issues in working paper v0.9.3

- §4.2 defines the residual fingerprint against *see* only. The cross-model fear result uses an extra step that also subtracts the mean over predicates ([METHODS.md §3](METHODS.md)); the paper should say so.
- Fingerprint permutation tests use 1,000 permutations, so report p < 0.001 there, not p < 0.0002.

- The Qwen semiotic Mann-Whitney p is reported as "~0.0002". Recomputed from the recovered rows, it's 4.2e-8.
- The §8.3 layer table's Gen AUC column and the "three processing regimes" paragraph rest on the layer-role score above. Don't rely on them yet.
- The OrdVec K-sweep text and table disagree at K = 256 and K = 180.

## Data recovery notes

- The Qwen semiotic run was overwritten by a later Mistral run (the script used one filename for every model) and was recovered from a surviving CSV in November 2026. The summary was recomputed from its rows; the same method reproduces the Mistral and Gemma summaries exactly. The script now tags output by model.
- The wiki affordance field test and the relation-vs-control ablation outputs aren't in `results/`. Their numbers are reported in the paper.
- The directional-margin, matched-pairs and dimension-saturation experiments (June 20, 2026) aren't in this suite yet.
