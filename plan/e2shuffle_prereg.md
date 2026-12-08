# E2-SHUFFLE prereg: position-mediated component of the popularity channel (WebQSP)

Frozen: 2026-12-08, BEFORE any shuffled-pool data was collected or analyzed.
Parent prereg: e2_prereg.md (bands there are unchanged; this is an add-on mechanism probe).

## Motivation

Main paper S4.4 reports 57--79% of zero-training LLM picks fall in the pool's top-10 on
WebQSP (position-mediation evidence, correlational). This prereg freezes a causal probe:
re-run selection with the SAME pool CONTENT under seeded shuffled order. Whatever gap
survives shuffling cannot be carried by the retriever's ordering.

## Design

- Scope: WebQSP only (primary channel-two evidence; CWQ diffuse-pick case deferred).
- Systems: qwen2.5-7b / qwen3-4b / llama3.2-3b (identical to e2_infer.py: greedy,
  temperature 0, same prompt template, max_new_tokens=24, abstain=miss).
- Pools: EXACTLY the stored panel pools, top-k truncation (R1=100, R2=50), then a
  per-question seeded Fisher-Yates permutation of the ORDER ONLY:
  rng = random.Random(f"e2shuffle:{seed}:{id}"). Seeds: 42 / 2026 / 2027.
- Content invariance is an integrity gate, checked per question against the original
  e2 dumps: pool_size, covered, exposed, kappa, exp_hit, mem_choice must all match;
  any mismatch aborts analysis.
- Mechanistic guard: under shuffle, top-10 pick concentration must drop to ~10%
  (pool100); persistence above uniform indicates number-position bias, reported as-is.

## Metric

LLM-DID, identical formula to e2_analysis.py (all-question, abstain=miss,
random-floor calibrated; bootstrap 95% CI, seeds 42/2026/2027, n=2000, widest reported).
DID_shuf per (model, pool, shuffle seed); mean and std over the 3 shuffle seeds.

## Reading rules (frozen before data)

- Position share is defined ONLY as an upper-bound estimate:
  share = (DID_orig - mean DID_shuf) / DID_orig, reported with per-seed spread.
  It is an expectation-level quantity, NEVER an exact additive decomposition.
- Band A (order-independent dominance): mean DID_shuf CI excludes 0 AND
  mean DID_shuf >= 0.5 x DID_orig on >=2/3 models at the primary pool (R1).
  -> keep "partially position-mediated" with share < 50% quantified.
- Band B (substantial mediation): CI excludes 0 but mean DID_shuf < 0.5 x DID_orig.
  -> rewrite: position prior is the dominant component; a residual order-independent
  selection component remains (upper-bound share quantified).
- Band C (position dominance): CI includes 0 on >=2/3 models at the primary pool.
  -> rewrite S4.4: the WebQSP LLM gap is largely a position prior; the order-independent
  component is not reliably detectable; soften channel-two reading for WebQSP accordingly
  (CWQ diffuse-pick evidence and the MetaQA negative control are unaffected).
- Analysis script: work/code/e2_shuffle_analysis.py -> work/results/e2_shuffle.json.
