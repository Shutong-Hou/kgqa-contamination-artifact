# E2 预注册（判据写死，E2 执行前不得修改）

冻结：2026-12-05（the lead author指示：exposed/clean 切分为正式判据，非事后分析）。

## 1. 系统与配置（v1.1 第 6.4 节不变）

- 零训练 LLM × 3：Qwen2.5-7B-Instruct / Llama-3.2-3B-Instruct / Qwen3-4B（temperature=0，关闭 thinking）
- in-domain：RWKV7-Goose-0.19B（已有 checkpoint，复用已验证 dump；不重跑）
- 检索变体 × 2（LLM 共享同一 C(q)，逐题 hash 校验）；数据集 × 3
- 每题记录：top1、hit、covered、gold_in_train(exposed)、κ event、exp_hit(随机地板)、Mem 选择

## 2. E2-A 主指标（v1.1 原有）

每 (模型, 数据集, 池配置)：Hits@1、c、κ、Mem-score、LC-Score=(Hits−Mem)/c、r、随机地板。

## 3. E2-B 正式判据：exposed/clean 切分（外推链闭合检验）

定义：exposed = gold ∈ E_train(train gold)；clean = 其余。切分维度施加于**全部系统**
（零训练 LLM + in-domain 0.19B），统一用随机地板做差分校准：

  LLM-DID = [hit(EXP) − hit(CLN)] − [rand(EXP) − rand(CLN)]

**预注册判读带（不许事后改）**：
- LLM-DID ≥ 10pt（≥2/3 数据集，z≥2 或 bootstrap 95% CI 排除 0）→
  **"排行榜主体在暴露子集上受益"成立**。机制标注必须为
  "popularity prior / 预训练世界知识（零训练 LLM 未见 train split）"，不得写成 split 记忆；
  与 0.19B DID（23-40pt）对比构成外推链：若 LLM-DID ≪ 0.19B-DID，
  则差额归因于微调线的 split 记忆，外推链闭合。
- 3-10pt → 混合：两机制并存，主文并报。
- <3pt（≥2/3 数据集）→ **诚实分裂**："泄漏主要伤微调线（0.19B 面板与已发表微调 SOTA）"，
  0.19B DID 的解释范围收窄并在 Limitations 明确；GNN-RAG/ProgRAG 案的适用范围同步收窄。

**附带价值（预注册第二读法）**：零训练 LLM 的 exposed−clean gap 本身 =
流行度/难度混杂在 LLM 尺度上的独立实测值，与子弹 3（0.19B 去污染对照）交叉验证。

## 3b. 正文结构：两主张固化（the lead author 2026-12-05 指示）

E2-B 的结果按**两条独立主张**写入正文，各自带独立证据源——审稿人打掉一条，另一条完整：

| 主张 | 内容 | 证据源 | 生存条件 |
|---|---|---|---|
| **主张一（split 泄漏）** | 划分内答案实体泄漏**只伤微调系统**：in-domain 0.19B 面板 DID 23-40pt（5/5 seed）；GNN-RAG/ProgRAG 等微调线同属暴露面 | 0.19B 5-seed 面板 + 子弹 3 对照（bullet3） | 独立于 E2-B 的 LLM 读数，**LLM-DID 小也成立** |
| **主张二（有效性轴污染）** | exposed/clean 切分对**从未见过 train split 的零训练 LLM 也不中性**——无论机制是流行度先验还是题本身更易，该轴都在污染所有 KGQA 评测（不只微调线），因此"在暴露子集上报告的分数"系统性高估 | E2-B 全部 LLM 读数 + 随机地板校准 | **LLM-DID ≥10pt 才全额成立**；3-10pt 部分成立；<3pt 缩水为主张一的限定语 |

- LLM-DID 大 → 两条都立，正文双节展开；
- LLM-DID 小 → 主张二缩水（缩成主张一的 supporting note），主张一独立完整；
- 机制标注纪律不变：主张二对零训练 LLM 只能写 "popularity prior / world-knowledge
  channel / 题目难度"，**禁止写 split memorization**；
- 两主张在 Abstract/Intro 各占一句，互不依赖对方成立。

## 4. 产物

- `work/results/e2_results.csv`（每行：模型×数据集×配置×子集×指标）
- `work/results/e2_split_tests.json`（E2-B 判据逐项判定 + z/bootstrap CI，seed 42/2026/2027）
- `work/results/e2_dump/`（逐题，含 exposed 标记）
- 判定记录进 `work/plan/decision_metrics.md`
