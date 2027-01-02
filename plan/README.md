# Frozen analysis plans and notation guide (English README)

All five preregistration files in this directory are preserved **byte-for-byte** from their
frozen source files (written in Chinese by the authors). None of their characters were edited
for presentation, so their hashes match the supplementary Appendix E disclosure. In the
anonymized mirror repository, text files are normalized to LF line endings; all SHA-256 hashes
below are computed over **LF-normalized UTF-8 bytes**. This README is an explanatory guide,
not a frozen preregistration file.

| Frozen file | Freeze date recorded inside file | SHA-256 (LF-normalized UTF-8) |
|---|---|---|
| `e4_prereg.md` | 2026-12-05 (data-collection band plan) | `e14bd49b3e2b8a711efce41a86e4d16710e021be06a99b4273a548b07e3a7579` |
| `bullet3_decontam_prereg.md` | 2026-12-05; amendments 2026-12-05 and 2026-12-25 | `4316ac478168fdfe921ca86047443acc8f8c191f977cc20a17a67b323afe44fe` |
| `e2_prereg.md` | 2026-12-05 | `a21e893a0c6336c3b1162ff1b402d303f2b7f7c3018fd57fe1bb7795c7eb5018` |
| `e2shuffle_prereg.md` | 2026-12-08 | `56c35aa620974098bb98bb9281451439bb2f99edb62f5b1f342d79927c3a9c84` |
| `validation_prereg.md` | 2026-12-14 (before validation analysis runs on frozen dumps) | `3b4943163854afcf7431465fe7e20c06d5082d5136b32cc4f378f4bcbed34b41` |

## Freeze timing and scope of each plan

- `e4_prereg.md`, `bullet3_decontam_prereg.md`, `e2_prereg.md` (all 2026-12-05) and
  `e2shuffle_prereg.md` (2026-12-08) fixed hypotheses and decision bands **before the
  corresponding data-collection runs**. `bullet3_decontam_prereg.md` also records dated
  execution-period amendments inside its body: Section 5 (2026-12-05 late night) adds fixed-pool
  diagnostic arms B2/C2 and states explicitly that decision bands do **not** apply to B2; Section 6
  (2026-12-25) adds the post-hoc GPT-2-124M replication and states that bands do not apply to
  post-hoc cross-architecture replications.
- `validation_prereg.md` (frozen **2026-12-14**) was frozen **before the CLEAR validation analysis
  runs** (`validate_bootstrap.py`, etc.), not before data collection. Its own final section states
  this explicitly: it is a secondary analysis on already frozen, audited prediction dumps (except
  the earlier preregistered shuffle ablation) and claims **no new data collection**. Its method codes
  `A`, `B`, `R` denote raw Hits@1, LC-Score, and coverage-conditional precision `r = Hits@1/c`
  respectively, and `Rand` in `Rcal` is the per-question random-within-pool expected hit `exp_hit`.
- The `H1` inside `validation_prereg.md` (coverage conditioning of `R = r`) is a different
  hypothesis from the main paper's Section 3/5 `H1` (LC-Score selection consistency, J1/J2).
  The main paper and appendix write the former as **H1-validation** to keep them distinct.

## Main-paper terminology vs. preregistration notation

- `validation_prereg.md` and `bootstrap_validation.json` write metrics as `A` (raw Hits@1),
  `B` (LC-Score), `R` (`r = Hits@1/c`). The main paper writes them explicitly as raw Hits@1,
  LC-Score, and `r` (with Kendall tau subscripts raw, LC, r). Arm letters `A, B, C, B2, C2` in the
  main paper refer **only** to retraining arms.
- `R1` and `R2` are candidate-pool budgets (WebQSP 100/50; CWQ LLM 200/50 and native 0.19B budgets).

## Historical notes referenced inside frozen files

- **"主控" (zhu kong)** and **"授权"** / **"主控提议并授权"**: internal project-management wording
  for the **project lead's** written authorization/approval of a scope or budget change before
  execution. For example, Section 0 of `bullet3_decontam_prereg.md` records project-lead approval
  to train 0.19B diagnostic control models only (no >=1B training or LLM fine-tuning).
  In `results/e4_judgement.json`, `J1.note` ends with `"主控可复核"`, which means
  "subject to project-lead review"; that raw JSON string is kept verbatim.
- **Internal document filenames** mentioned inside frozen plans (e.g., an internal v1.1
  execution plan and a `decision_metrics.md` decision log): these are internal project-management
  files. They are intentionally **not** redistributed here because they contain internal
  directory names and unedited project-management notes. Every experimental parameter,
  decision band, anchor revision, and hypothesis rule referenced from them is transcribed in the
  frozen preregistration files themselves or in the main paper / Appendix E.
- **Original workspace paths inside `validation_prereg.md`**: `work/constructive/code` corresponds
  to `code/` in this artifact, and `work/constructive/results` corresponds to
  `results/clear_validation/` in this artifact.
- **2026-12-05 preregistration pivot recorded in `e4_judgement.json` (`J1.note`)**: on 2026-12-05
  MetaQA was excluded from the E4 J1/J2 ranking comparison because on the published 2,000-question
  sample (s2000) its clean answer-disjoint residue was only **52/2,000**, below the preregistered
  minimum clean size of **300**. With two datasets left (WebQSP and CWQ), the preregistered J1 rule
  "improvement on >=2/3 datasets" was recorded as requiring both remaining datasets (`J1.note` in
  `e4_judgement.json`). On 2026-12-06, full-test pool regeneration produced **407** clean MetaQA
  questions (>=300), and MetaQA was reported separately as the full-test MetaQA panel (main
  Section 4/5) while the E4 J1/J2 verdict itself remains fail on WebQSP/CWQ.
- **Three-arm seeds and B2 primary estimate**: `bullet3_decontam_prereg.md` Section 1 preregistered
  3 seeds (`42, 1234, 2027`) for Arms B and C. Those three seeds completed on 2026-12-06 between
  01:24 and 02:48 local time (`DID_B = -1.15pt`, fixed-pool `B2 = 5.87pt`). Seeds `3407` and `777`
  were added later the same evening (21:20--21:46 local time) to match Arm A's five-seed budget
  (resulting in `DID_B = -0.95 +/- 2.09pt` and `B2 = 5.53 +/- 0.68pt`). Because Arm B also degraded
  relation-head training composition (feature rows 3,466 vs. 7,219--9,721 for random deletion),
  we adopted fixed-pool B2 (`5.53pt`) as the primary estimate, a conservative override of the
  preregistered `DID_adj = 27.42pt` primary-number rule, which is disclosed in main Section 4.
- **H1-H5 verification and H5 negative controls**: the public appendix now includes the H1-H5
  criterion-by-criterion check (Appendix I, `tab:h15`, including the empirical binomial coverage
  deviation of H2) and the H5 failed-candidate results (`Rcal` and small-clean shrinkage, `tab:negctrl`).
  All values can be regenerated offline without any external data by running
  `python code/compute_h15_and_negctrl.py` from the artifact root.
