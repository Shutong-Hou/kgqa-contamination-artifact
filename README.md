# Artifact: Two Channels of Benchmark Contamination in Multi-Hop KGQA (anonymous)

Layout (all paths in the paper's appendices are relative to this root):
- code/    : audit, inference, analysis, and figure scripts (python, stdlib + torch/transformers/matplotlib)
- plan/    : preregistrations (decision bands frozen before data) + preregistration documents
- paper/   : LaTeX submission source (SIGIR), online appendix, auto-generated
             appendix tables, figures
- results/ : summary csv/json (+ per-question dumps for E2/E4/bullet3 in the full bundle;
             the GPT-2 three-seed replication ships per-seed DID/Hits@1 in bullet3_gpt2_did.csv
             and mean+-std summaries in bullet3_gpt2_did_summary.json / bullet3_gpt2_3seed_summary.json)
- data/    : frozen decontamination/randomdrop ID lists, frequency maps, bucket metadata caches
- logs/    : audit logs
- results/clear_validation/ : CLEAR protocol validation JSONs (15-experiment bootstrap,
  external clean leaderboards, order randomization, power simulation); run
  code/clear_protocol.py to regenerate results/CLEAR_CARDS.md

Reproduction order:
1. env: python3 + torch/transformers (Qwen3-4B needs transformers>=4.51 in an isolated venv)
2. audit_leakage.py            -> freq maps + E0/E1 leakage tables
3. bullet3_train.py / _eval.py / _did.py   -> RWKV7 three-arm quasi-causal control (5 seeds);
   bullet3_gpt2_3seeds.py      -> post-hoc GPT-2-124M replication driver over 3 seeds (42/1234/2027;
                                 uses bullet3_gpt2_train.py / _eval.py, skips finished steps);
   bullet3_gpt2_did.py         -> aggregates per-seed GPT-2 DID and Hits@1 into results/bullet3_gpt2_did.csv
   metaqa_fulltest_capacity.py -> Table 1 MetaQA full-test capacity column (offline, uses included
                                  data/freq_train_metaqa.json and full-test regeneration dump)
4. e2_infer.py / e2_analysis.py            -> LLM-DID two-channel measurement
5. e2_shuffle_infer.py / e2_shuffle_analysis.py -> order-randomization ablation
                                              (position share of channel two, WebQSP)
6. e2_abstain_check.py                     -> abstention decomposition
7. metaqa_full_eval.py                     -> MetaQA full-test pool regeneration (GPU)
8. e4_analysis.py / e4_audit.py / e4_buckets.py / e4_metaqa_ci.py -> selection experiment
9. make_paper_figs.py / make_appendix_tables.py -> figures and appendix tables

All decision bands were preregistered in plan/*.md before data collection. The GPT-2
replication is a post-hoc extension (seed 42 first, seeds 1234/2027 added to estimate
seed variance); its frozen preregistration amendment is in plan/bullet3_decontam_prereg.md.

Note: scripts marked REFDATA read the upstream pipeline's original
dumps (not redistributed for licensing reasons); set the REFDATA
environment variable to a local copy to re-run them end to end.
All result files needed to verify the paper's numbers are included.
