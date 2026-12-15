# LLM-as-judge minimal validation prereg (frozen 2026-12-15, before data)

## Scope
- Model: local Qwen2.5-7B-Instruct (same model as e2 zero-training LLM), greedy decoding,
  max_new_tokens=32, chat template system prompt "You are a precise question answering assistant."
- Task: WebQSP test (1,627 questions), stored panel candidate pool top-50 (R2 shared pool),
  identical to e2 R2 pool. Gold from webqsp/test.jsonl `a_entity`.
- Judge prompt: ask for top-5 candidate numbers ranked most-to-least likely; parse the first
  integer as the judge's selected answer M(q); invalid/out-of-range = abstain (miss).
- Orders: ordered + two seeded per-question permutations (seeds 42, 2026), total 3 runs x 1,627.
  Same permutation function as e2 shuffle (`random.Random(f"llmjudge:{seed}:{id}")`).

## Endpoints (all reported; no cherry-picking)
1. Exact decomposition residual |Hits - (Mem + c*LC)| for the judge.
2. Position bias: top-10 pick rate and first-position pick rate ordered vs shuffled.
3. Judge LLM-DID: [hit(exp)-hit(clean)] - [rand(exp)-rand(clean)] (all-question, abstain=miss),
   bootstrap 95% CI (1000 resamples x seeds 42/2026/2027), ordered vs shuffled mean.
   Position-share upper bound = (DID_ordered - mean DID_shuf)/DID_ordered if positive.
4. Judge clean-residue coverage-conditional precision r* and exposure gap; compare with existing
   Qwen2.5-7B-R2 on the same pool; add judge as an additional system to the WebQSP leaderboard
   and report ranking tau (descriptive; 9-system mixed-pool caveat disclosed).

## Reading rule
Report all outcomes (including weak/no effect). Do not impose Doubao's arbitrary Δτ>0.15 or
>60% thresholds post hoc; report estimates with CIs and let the evidence decide.
