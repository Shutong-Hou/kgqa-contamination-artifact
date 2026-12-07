# E4 预注册（判据写死，E4 执行前不得修改）

冻结日期：2026-12-05。依据：执行方案 v1.1 第 6.6 节。本文件是 E4 的唯一判据来源。

## 1. 候选池（8 个系统，固定）

- 零训练 LLM × 3：Qwen2.5-7B-Instruct / Llama-3.2-3B-Instruct / Qwen3-4B（temperature=0）
- in-domain × 1：RWKV7-Goose-0.19B（已有 checkpoint，本文不训练）
- 检索变体 × 2：R1 = 主池配置；R2 = 小池配置（per dataset 见 E0 报告的实际池口径）
- LLM 共享同一 C(q)（逐题 hash 校验）；0.19B 用其原生池

## 2. Ground truth：无泄漏 disjoint split（clean split）

- **换轨（2026-12-05 the lead author指示）**：E4 只在 **WebQSP（clean n=588）与 CWQ（clean n=1391）**
  上做；构造 = 从标准 test 保留 G(q) ∩ E_train = ∅ 的题（E_train = train gold 实体，RoG split）。
- **MetaQA 退出 E4**：clean 残余 52/2000（抽样口径）过小；MetaQA 改为正文统计
  （"七年基准、答案实体级干净残余 <2%"），其泄漏证据由 in-domain DID（27.0pt, z=5.35）
  与 Mem/random 双基线承担。若 E2 全量候选后全量 clean 残余 ≥300，可恢复 MetaQA 进 E4
  （需the lead author书面同意，否则保持退出）。
- 核验（必须落盘）：clean test 的 gold 与 E_train 交集 = 0（已由 audit mem dump 的
  gold_in_train 字段逐题核验：WebQSP 588、CWQ 1391）。
- 真实指标：r* = clean split 上的覆盖条件命中精度；Hits@1* 为次要指标。

## 3. 选择标准与统计量

- A = 原始 Hits@1 最高者；B = LC-Score = (Hits@1 − Mem-score)/c 最高者。
  （同一池上 Mem-score 相同，LC-Score 排序 = Hits@1 排序，此为命题 5 的 null control。）
- 统计量：Kendall τ(A, r*) 与 τ(B, r*)，per dataset + pooled；paired bootstrap 1000 次
  （seed=42/2026/2027 三种子）；top-1 selection accuracy（选出系统的 r* 是否为真最大）。
- 对照（写死）：
  - NC1 same-candidate null：同池不同 LLM 对，预测 τ_B ≈ τ_A（排序不变）。
  - NC2 different-candidate treatment：同模型不同池对，预测 τ_B > τ_A 才有差异。
  - T1 realistic pool：8 系统混合排名。

## 4. 正结果判据（满足其一，预注册）

- J1：τ_B > τ_A 在 ≥2/3 数据集成立，且 pooled 95% CI of (τ_B − τ_A) 排除 0（三种子并报）。
- J2：top-1 selection accuracy B > A 在 ≥2/3 数据集成立（严格 >，不允许平局计入）。

## 5. 降级判据（触发即执行，不讨论）

- J1、J2 均不满足 → 论文降级为「分解 + 审计 + 协议可行性」短文路线；
  E4 负结果如实写入正文/limitation；不得删改数据、不得更换判据重跑、不得事后调池。
- 方向不一致（如某数据集 τ_B < τ_A 显著）→ 如实报告并归因（样本量/池结构），在降级路线下讨论。

## 6. In-domain 泄漏条件（0.19B）

- 预测：0.19B 在 clean split 上分数显著低于标准 test（参考 case study 0.179→0.058）；
  零训练 LLM 的下降幅度作为对照。
- 该对比仅作因果链证据，不进 J1/J2 判据。

## 7. 产物

- `work/results/e4_system_scores.csv`：8 系统 × 3 数据集 × {标准, clean} × (Hits@1, c, Mem-score, LC-Score, r*)
- `work/results/e4_bootstrap.json`：三种子 bootstrap CI
- `work/results/e4_judgement.json`：J1/J2 判定 + 触发的路线
- 逐题 dump：`work/results/e4_dump/`
