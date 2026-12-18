# 最终独立审计报告（2026-12-18）

范围：全部关键实验代码与原始 dumps 的独立重算；不依赖既有 `audit_all.py` 结论。
产物：`work/constructive/results/final_independent_audit.json`（错误 0，警告 1），
`final_independent_audit.py`。

## 1. 已客观验证通过（无数据泄漏 / 无切分错误 / 无逻辑反向）

1. **Gold 与 ID 对齐**：WebQSP 1,627、CWQ 3,520、MetaQA full 14,274（及 s2000 子集
   2,000）所有 LLM/0.19B dump 的 gold 与 canonical test `a_entity` 逐题一致，缺失 0、
   mismatch 0、重复 ID 0；E4 clean 标记与独立重算 exposed 完全一致。
2. **频率表只来自 train**：按 train.jsonl 独立重建 freq，WebQSP 2,826 题/23,237 实体，
   CWQ 27,639 题/5,186 实体，MetaQA 3,807 题/9,728 实体，全部 mismatch=0；没有 val/test
   混入。（原始 canonical MetaQA 口径单独存 `freq_raw_canonical`，未混用。）
3. **切分无交叉**：WebQSP train/test/val 题目文本 exact overlap 全 0；g1 的 746 个训练
   问题与 test/val 文本重叠 0；bullet3 decontam 保留 1,261/2,826 题，其中与 test gold
   有交集的题数 = 0；5 个 randomdrop seeding 均 kept=1,261 / dropped=1,565；25 个
   bullet3 dump 各 1,627 行。
4. **bullet3 DID 独立重算**：按覆盖题条件精度公式从原始 dump 重算，5 臂均值与
   `bullet3_did_summary.json` 差 ≤3.7e-16：A 26.47、B -0.95、C 23.38、
   decontam-verifier 5.53、randomdrop-verifier 24.72。（正负方向、DID 公式正确。）
5. **E4 清理与对齐**：WebQSP 588 clean / 1,039 exposed；CWQ 1,391/2,129；
   MetaQA 407/13,867；所有系统 gold 一致；E4 clean 标记与独立重算 0 mismatch。
   GNN-RAG n=1,628、top1 与管线内部 MID-space 评估 1,628/1,628 一致。
6. **提示词无标签泄漏**：E2/shuffle/judge 提示词只包含 question 与候选实体，未包含
   gold 或答案字段；LLM 池在 3 个 LLM 间逐题指纹完全一致（WebQSP/CWQ 均 0 mismatch）。
7. **解释性统计稳健性**：用配对 question bootstrap 重算 LLM-DID CI（hit 与 exp_hit
   同一次重采样），与现有独立重采样 CI 方向/结论一致（例如 WebQSP qwen2.5：
   +19.1pt，配对 CI [14.3,23.9] vs 原 [14.2,24.1]；CWQ [5.9,11.0] vs [6.0,11.2]）。

## 2. 发现并修正的问题（1 项真实表述错误 + 1 项方法注记）

### 2.1 CWQ 候选池并非 LLM 与 0.19B 共享（已修正论文与记录）
- 事实：3 个 zero-training LLM 之间确实共享池（指纹 mismatch 0）；WebQSP 的 0.19B
  native dump 与 LLM 池也一致（R1/R2 mismatch 0）。但 **CWQ 的 0.19B native dump
  与 LLM walker 池内容不同**：按 `(pool_size, covered, exp_hit)` 指纹，R1 有
  3,214/3,520 题不匹配（native 存 top-100，LLM R1=200），R2 有 812/3,520 题不匹配。
- 影响：E4/E2 的每系统指标都是按各自池计算，未因此算错；但论文 §4.1 原句
  "identical shared candidate pools ... 3,520/3,520 exact matches" 会被误读为包含
  0.19B，decision_metrics ④-b 的 "LLM vs 0.19B 逐题零不匹配" 对 CWQ 不成立。
- 已修正：§4.1 明确写为"三个 LLM 共享池；0.19B 用 native pool，WebQSP 与 LLM 一致，
  CWQ 候选内容不同（Limitation 6 披露）"；Limitation (6) 写入 3,214/812 指纹不匹配
  数字；E4 null control 仍只对同池 LLM triples 做 NC1（不把 CWQ 0.19B 误当同池）。

### 2.2 Bootstrap 重采样协方差（记录，不改数字）
- `e2_analysis.bootstrap_did` 对 hit 与 exp_hit 在每次迭代独立抽样；这忽略了同一题
  两项的协方差。独立配对重采样检查表明 CI 宽度与显著性结论不变（见 §1.7），
  因此不改论文数字，作为方法注记记录。

## 3. 结论

未发现 test 标签泄漏到训练/提示词、未发现 train/test 切分混入、未发现 DID/τ 符号
反向或 clean/exposed 标记错位。唯一实质问题是 CWQ 候选池共享的表述过宽，已如实
披露并修正。复核：`audit_all.py` **99/99 PASS**，主稿 9 页零 Overfull。
