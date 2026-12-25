# Artifact: Two Channels of Benchmark Contamination in Multi-Hop KGQA (anonymous)

Layout (all paths in the paper's appendices are relative to this root):
- code/    : audit, inference, analysis, and figure scripts (python, stdlib + torch/transformers/matplotlib)
- plan/    : preregistrations (decision bands frozen before data) + preregistration documents
- paper/   : LaTeX submission source (SIGIR), online appendix, auto-generated
             appendix tables, figures
- results/ : summary csv/json + per-question dumps (e2_dump 24 ordered + 18 shuffle
             runs, e4_dump, e4_metaqa_full, bullet3_* 14+ runs, bullet3_gpt2_* 5 runs)
- data/    : frozen decontamination/randomdrop ID lists, bucket metadata caches
- logs/    : audit logs
- results/clear_validation/ : CLEAR protocol validation JSONs (15-experiment bootstrap,
  external clean leaderboards, order randomization, power simulation); run
  code/clear_protocol.py to regenerate results/CLEAR_CARDS.md

Reproduction order:
1. env: python3 + torch/transformers (Qwen3-4B needs transformers>=4.51 in an isolated venv)
2. audit_leakage.py            -> freq maps + E0/E1 leakage tables
3. bullet3_train.py / _eval.py / _did.py   -> three-arm quasi-causal control (5 seeds);
   bullet3_gpt2_train.py / _eval.py / _did.py -> post-hoc GPT-2-124M replication (seed 42)
4. e2_infer.py / e2_analysis.py            -> LLM-DID two-channel measurement
5. e2_shuffle_infer.py / e2_shuffle_analysis.py -> order-randomization ablation
                                              (position share of channel two, WebQSP)
6. e2_abstain_check.py                     -> abstention decomposition
7. metaqa_full_eval.py                     -> MetaQA full-test pool regeneration (GPU)
8. e4_analysis.py / e4_audit.py / e4_buckets.py / e4_metaqa_ci.py -> selection experiment
9. make_paper_figs.py / make_appendix_tables.py -> figures and appendix tables

All decision bands were preregistered in plan/*.md before data collection.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.
