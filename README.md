# Artifact: Two Channels of Benchmark Contamination in Multi-Hop KGQA (anonymous)

Layout (all paths in the paper's appendices are relative to this root):
- code/    : audit, inference, analysis, and figure scripts (python, stdlib + torch/transformers/matplotlib)
- plan/    : preregistrations (decision bands frozen before data) + preregistration documents
- paper/   : LaTeX submission source (SIGIR), online appendix source and compiled
             PDF (supplementary_sigir.pdf), auto-generated appendix tables, figures
- results/ : summary csv/json (+ per-question dumps for E2/E4/bullet3 in the full bundle;
             the GPT-2-124M and Qwen2.5-0.5B three-seed replications ship per-seed DID/Hits@1 in
             bullet3_gpt2_did.csv / bullet3_qwen_did.csv and mean+-std summaries in
             bullet3_{gpt2,qwen}_did_summary.json and bullet3_{gpt2,qwen}_3seed_summary.json;
             e2_popularity.json / e2_popularity.csv: Wikipedia-pageviews popularity control)
- data/    : frozen decontamination/randomdrop ID lists, frequency maps, bucket metadata caches,
             wiki_pageviews.json (2024 en.wikipedia monthly pageviews for WebQSP entities)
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
   bullet3_qwen_3seeds.py      -> post-hoc Qwen2.5-0.5B-Instruct replication (same three-arm design, 3 seeds;
                                  uses bullet3_qwen_train.py / _eval.py; assumes the Qwen feature cache
                                  qwen_build_feat.py, panel head qwen_train_panel_head.py, and Qwen walker
                                  groups qwen_gen_walker.py built beforehand);
   bullet3_qwen_did.py         -> aggregates per-seed Qwen DID and Hits@1 into results/bullet3_qwen_did.csv
   metaqa_fulltest_capacity.py -> Table 1 MetaQA full-test capacity column (offline, uses included
                                  data/freq_train_metaqa.json and full-test regeneration dump)
4. e2_infer.py / e2_analysis.py            -> LLM-DID two-channel measurement
4b. e2_popularity_fetch.py / e2_popularity_regression.py -> Wikipedia-pageviews popularity control
   (fetcher calls wikimedia.org pageviews REST API; cached data/wiki_pageviews.json is included;
   regression needs REFDATA pointing to upstream data dir with webqsp/test.jsonl for gold ids, then OLS/logit + bootstrap)
5. e2_shuffle_infer.py / e2_shuffle_analysis.py -> order-randomization ablation
                                              (position share of channel two, WebQSP)
6. e2_abstain_check.py                     -> abstention decomposition
7. metaqa_full_eval.py                     -> MetaQA full-test pool regeneration (GPU)
8. e4_analysis.py / e4_audit.py / e4_buckets.py / e4_metaqa_ci.py / e4_matched_pool.py -> selection experiment
9. verify_gnnrag_official.py -> Sec. 7 and Appendix I GNN-RAG reader verification (offline by default on results/gnnrag_official/ official files and compact pool records; pass --pred-dir DIR with upstream {webqsp_base,webqsp_ra,cwq_base,cwq_ra}_pred.jsonl to also verify raw predictions.jsonl against pinned git blob SHA-1s); derive_gnnrag_pool_stats.py -> exact count bridges, lookup-vs-random identities, and pool-size bins (offline from shipped results/gnnrag_official/pool_eval_*.jsonl and data/freq_train_*.json); e3_reread_gnnrag.py is a retriever-stage candidate top-1 diagnostic only (not LLM reader output) and needs REFDATA
10. make_paper_figs.py / make_pipeline_fig.py -> Fig. 2/3 and Fig. 1
11. make_appendix_tables.py / make_clear_appendix_tables.py / make_appendix_moved_tables.py -> appendix tables
    (all three read only files included under results/, so they run offline from this repo)

All decision bands were preregistered in plan/*.md before data collection. The GPT-2 and
Qwen2.5-0.5B replications are post-hoc extensions (three seeds 42/1234/2027 each); the GPT-2
preregistration amendment is in plan/bullet3_decontam_prereg.md.

Note: scripts marked REFDATA read the upstream pipeline's original dumps and
checkpoints (not redistributed); they are driven by environment variables
REFDATA (rog_qa data dir), REFBUNDLE, ROGQA_CODE, REFDATA_ROOT, METAQA_RAW_TRAIN,
GOOSERAG_DATA / GOOSERAG_QWEN / GOOSERAG_GPT2 / GOOSERAG_RWKV7 / GOOSERAG_PYTHIA,
GPT2_MODEL (defaults are placeholder names, so unset variables fail loudly rather
than silently reading the wrong path).
Offline-runnable from this repo alone (tested with no REFDATA env): clear_protocol.py, metaqa_fulltest_capacity.py,
make_pipeline_fig.py, make_paper_figs.py, verify_gnnrag_official.py, derive_gnnrag_pool_stats.py,
make_appendix_tables.py, make_clear_appendix_tables.py, make_appendix_moved_tables.py,
compute_h15_and_negctrl.py (regenerates results/clear_validation/h15_and_negctrl.json offline and deterministically).
Requires REFDATA: e2_popularity_regression.py (reads upstream webqsp/test.jsonl via REFDATA plus included data/wiki_pageviews.json).
External leaderboard rule (Sec. 5, Sec. 7, Appendix I): ext-* readers are evaluated on the shared
R1 panel pool and GNN-RAG on its own released GNN pool; Hits@1 is pool-projected (out-of-pool answers
score 0), so Hits@1 <= c holds for every external row.
Note on verify_gnnrag_official.py offline mode: without --pred-dir, the script verifies official eval_result.txt and
args.txt byte-exact by git blob SHA-1, verifies det.jsonl by git blob SHA-1 when byte-exact plus 100% per-row semantic
flag/F1 self-consistency under the official scorer, and checks aggregates against eval_result.txt to <1e-9; it also
recomputes all pool metrics offline. Numeric metrics match the predictions.jsonl mode to <1e-12; per-file
det_blob_sha1_* fields and verified_from_predictions_jsonl record exactly what was verified.
Note on anonymized repository mirrors (e.g., anonymous.4open.science): such mirrors normalize text files to LF line
endings and may replace whole-word strings matching the owner handle in raw text files. Prereg SHA-256 hashes here
are defined on LF-normalized files and match on downloaded copies; all offline scripts above and the GNN-RAG
verifier were also executed directly on a downloaded mirror snapshot and reproduce the reported metrics.
Manuscript metadata: both draft_sigir.tex and supplementary_sigir.tex keep the official SIGIR 2027 CFP
documentclass line byte-identical (sigconf,natbib=true,anonymous=true) and use official acmart preamble
macros (\acmConference with SIGIR 2027 dates/venue, \setcopyright{none}, empty ISBN/DOI) to clear template
Conference'17 / ISBN / placeholder-DOI strings without altering page geometry.
The figure scripts use Linux Libertine O when LIBERTINE_FONT_DIR points to its .otf files
(or when placed in ~/.fonts_libertine) and otherwise fall back to STIXGeneral/DejaVu Serif;
they write PDF/SVG figures of exact \columnwidth / \textwidth size and run a geometry QA
(no overlapping or out-of-canvas text; pipeline labels contained in their boxes).
All result files needed to verify the paper's numbers are included: per-question dumps
for E2 and E4, DID/Hits@1 per-seed tables for the bullet-3 three-arm control
(bullet3*_did.csv, bullet3_*_summary.json), and the CLEAR validation JSONs.
