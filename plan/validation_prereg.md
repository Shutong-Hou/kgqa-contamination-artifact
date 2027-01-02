# CLEAR validation prereg (frozen 2026-12-14, BEFORE validation runs)

Scope: frozen audited artifacts only (e2/e4/shuffle dumps). No new model inference
in this validation pass. All scripts in work/constructive/code; outputs in
work/constructive/results.

## Estimands and truth definitions
- Primary truth (selection target): clean-residue coverage-conditional precision
  r*_i = P(Y=1 | C=1, E=0), E(q)=1[G(q)∩E_train≠∅].
- Secondary truth (end-to-end target): clean Hits@1*_i = P(Y=1 | E=0) (abstain=miss).
- Ranking agreement: Kendall tau-b with average ties.
- Uncertainty: paired bootstrap over questions (resample questions with replacement,
  same resample for all systems), 1000 resamples, seeds 42/2026/2027; report widest
  95% CI and per-seed means.

## Methods compared
- A: Hits@1 (raw standard test)
- B: LC-Score = (Hits@1 - Mem)/c (paper's correction)
- R: coverage-conditional precision = Hits@1 / c
- Rcal: chance-calibrated residual (Hits - (Mem - Rand))/c  [negative-control candidate]
- C2 (clean): clean-residue r* (primary CLEAR score without order averaging)
- CLEAR (C1+C2+C3): order-averaged clean-residue coverage-conditional precision
  (validated where shuffle dumps exist: 3 LLMs × 2 pools on WebQSP).

## Experiments (all pre-listed; no cherry-picking)
1. 8-system internal leaderboards × 3 benchmarks (webqsp, cwq, metaqa).
2. External leaderboards: WebQSP 14-system, WebQSP 15-system (+GNN-RAG own pool),
   CWQ 9-system (+GNN-RAG own pool).
3. Within-benchmark buckets: WebQSP hop=1/2, qlen tertiles (3), pool truncated/full;
   CWQ hop=1/2 (hop=-1 excluded as structurally signal-free, all c≈0).
4. Clean-residue leaderboards with bootstrap rank intervals for 8 systems × 3
   benchmarks and 15/9-system external leaderboards.
5. Order-randomization diagnostics on 18 WebQSP shuffle runs:
   top-10 concentration, DID reduction, position share, per-seed score variance,
   rank stability across orders.

## Hypotheses and success criteria (frozen)
H1 (coverage conditioning): on primary truth r*, R beats B on ≥2/3 benchmark-level
   experiments AND wins (strictly) on ≥9/13 non-degenerate ranking experiments;
   R vs A: mean Δτ > 0 and beats/ties A on ≥12/13 experiments. (Secondary truth
   Hits@1* reported; if A wins there, the paper declares dual-axis reporting
   instead of claiming a single universal scalar.)
H2 (exposure conditioning): clean leaderboard reorders systems in proportion to
   exposure gap; specifically CWQ 0.19B (largest Δ) loses ≥3 ranks; bootstrap
   rank intervals are reported; power rule verified by binomial simulation
   (empirical coverage within 95%±1pt of nominal).
H3 (order randomization): order-averaging lowers top-10 concentration to near
   uniform; position share upper bound in 30–70%; shuffled LLM-DID remains >0
   with CI excluding 0; per-seed score SD quantifies order noise; K=3 reduces
   order-noise SE by sqrt(3).
H4 (combination): order-averaged clean r* ranking differs from ordered clean r*;
   we report rank stability (Kendall tau between orders and order-average) and
   retain CLEAR as a protocol rather than claiming an oracle-winning scalar.
H5 (negative controls): Rcal and small-clean shrinkage are reported as failed
   candidates in the appendix/proposal, not in the main offering.

## Statistical corrections / honesty notes
- Bootstrap CIs reported per experiment; pooled mean Δτ reported descriptively
  (experiments share questions, so pooled CIs are not treated as independent
  replication tests).
- Alternative truth table reported fully; target-axis declaration is mandatory
  in the CLEAR report card.
- Analysis is post-hoc secondary analysis on frozen audited dumps (except the
  already preregistered shuffle ablation); no new preregistered data collection
  is claimed. This limitation is stated in the proposal.
