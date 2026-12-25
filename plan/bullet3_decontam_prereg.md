# 子弹 3 预注册：去污染对照训练（DID 的流行度混杂关死）

冻结：2026-12-05。主控提议并授权（"强烈建议打……你定"），执行 AI 采纳。

## 0. 锚点修正记录（负面清单 #2 程序）

v1.1 锚点 #1 = "零训练：不训练任何新模型"。本实验需要**追加训练 0.19B 对照系统**。
主控 2026-12-05 明示提议，记为经主控同意的锚点修正：

- 允许且仅允许：**0.19B 诊断对照训练**（去污染臂 + 尺寸对照臂），目的是校准 DID 混杂，
  不是制造排行榜系统；不得训练任何 ≥1B 模型、不得 LoRA/微调任何 LLM。
- 对照系统的分数不进任何"系统排名"，只出现在混杂校准表与附录。

## 1. 设计（3 臂 × 3 seed，WebQSP 优先）

同一架构/超参/评测（walker rel-head + listwise verifier，b200/t15/c128，vt200，与已验证面板一致）：

| 臂 | 训练数据 | seed | 目的 |
|---|---|---|---|
| A leaked（已有） | 完整 train | 5（42/1234/2027/3407/777） | 基线：DID_leaked = 23.3-29.0pt |
| B decontam | 剔除"gold 与 test gold 有交集"的 train 题 | **3（42/2027/1234）** | exposed−clean gap = 纯流行度/难度混杂 |
| C randomdrop（尺寸对照） | 随机剔除与 B **等量**的 train 题（剔除清单逐 seed 固定落盘） | **3（42/2027/1234）** | 分离"训练量减少"效应 |

- **方差报告义务（主控 2026-12-05 追加）**：B/C 各 3 seed 非单 seed——所有臂间比较
  （DID_B、DID_C、Δ_BC = DID_A_mean − DID_B）一律报 seed 级 mean±std 与逐 seed 值；
  若 Δ_BC 落在 10-15pt 量级，方差信息是审稿必问项，不得只报点估计。
- 过滤口径：G(train_q) ∩ (∪ test gold) ≠ ∅ → 剔除；过滤统计（剔除数、剩余 n、
  被剔除题的答案实体表）落盘。
- 评测：同一 test、同一池生成管线、同一口径；逐题 dump。

## 1b. 去污染的语义边界（预先声明，防审稿必问）

臂 B 的过滤只剔除"**答案实体**与 test gold 交集"的训练样本——它切断的是
**答案实体记忆的直接通道**。以下通道**仍保留在臂 B 中**：

1. **问题实体共现通道**：train 题与 test 题共享 topic/桥接实体，模型仍见过相同实体上
   的关系共现统计；
2. **关系/路径先验通道**：test 高频关系组合仍在 train 中；
3. **流行度通道**：高频答案实体即使被剔，其低频近邻/同类型实体仍在。

因此 **臂 B 的残余 gap 是"流行度 + 间接通道"的上界，不是纯流行度**。预注册解读相应修正：
- DID_B ≤ 3pt：直接通道为主，DID_adj = DID_A − DID_B 仍成立（间接通道影响被上界吸收）；
- DID_B 大：无法区分"流行度混杂"与"间接通道残留"，主文表述限定为
  "exposed−clean 差在切断答案实体直接通道后仍剩 X pt"，**不做单一归因**；
  Limitations 保留观察性声明。
- 若审稿要求清问题实体共现：方案外实验，需主控另行批准。

## 1c. 绝对分披露三件套（每臂必报，防"对照模型训废了"）

1. 各臂 |train|（题数 + 候选组数 + verifier 正负对数）；
2. 各臂绝对 r_sys（暴露/干净子集分开）与整体 Hits@1；
3. **val 曲线健康度**：每臂保存 val_acc 逐 epoch 曲线（json 落盘），
   确认收敛/无欠拟合；臂 B 若 |train| 腰斩导致 val_acc 系统性更低，
   该差异本身就是"训练量效应"的证据，与臂 C 对照解读。

## 2. 判读带（预注册）

设 DID_B = 臂 B 的 exposed−clean 差（r 口径，同随机地板校准），
DID_C = 臂 C 同口径值，DID_A = 已有面板均值 26.5pt：

- **DID_B ≤ 3pt** → 流行度混杂排除，DID_adj = DID_A − DID_B 为主文主数字，
  **DID 升级为准因果**（全文最硬一节）。
- **DID_B ≥ 10pt** → 流行度混杂为主，主文如实写"exposed−clean 差主要反映题目难度"，
  叙事收一档：泄漏主张限定于"泄漏容量 + 随机地板 + Mem 超额"层面。
- 3-10pt 或 DID_B 与 DID_C 差异显著 → 双写：主文给 DID_adj 与混杂分解，
  Limitations 保留观察性声明。

## 3. 算力与排期

- 0.19B 训练 ≈ 每次数分钟级（历史：verifier listwise ~7 min/次，rel-head 同量级）；
  2 臂 × 3 seed × (rel-head + verifier) ≈ 12 次短训练 + 6 次闭环评测（b200 逐题候选）。
- 本地 3090（与 codec 进程共存，显存余量 ~12GB 足够）；
- 排期：12-06 ~ 12-09 完成（先于 E2 大批量推理，避免抢占）；CWQ 臂视 WebQSP 结果与
  剩余预算追加（单 seed 可接受）。

## 4. 产物

- `work/data/decontam_filter_stats.json`
- `work/results/bullet3_{decontam,randomdrop}_s{42,2027,1234}_dump.jsonl`
- `work/results/bullet3_did.csv`（3 臂 DID 对照 + 判定）
- 判定记录进 `work/plan/decision_metrics.md`

## 5. 修正记录（2026-12-05 深夜，执行期追加）

### 5a. 面板协议考古（非改动，事实澄清）
已发表 result JSON 证实：面板 5 seed 共用**同一个 rel-head**（`webqsp_rwkv7_heads.pt`，
test_top1=0.583/top5=0.878）；seed 变异来自 verifier 与池生成的逐次运行差异。
面板协议钉死：b200/t15/c128，verifier_top=200（vt200 家族），beta=2.0/gamma=0.5，
feat_norm=double，listwise epochs=1/lr=1e-5（blob 元数据核实）。

### 5b. 追加诊断臂 B2/B2'（不改判读带，仅分解归因）
**观察**：臂 B（rel-head 也去污染）的 rel-head 严重退化——test_top5 0.50-0.56 vs
面板 0.878（3 seed 一致）；臂 C randomdrop rel-head 健康（0.83-0.86）。
原因：答案重叠题承载了主要关系先验信号（对应 1b 节"间接通道"的预告）。
**风险**：B 臂池生成退化会机械压低 DID_B（选择全面变差 → exposed−clean 差收窄），
使 "≤3pt" 判读带失去解释力。
**追加**：B2 = **面板 rel-head + B 臂 verifier**（每 seed），池组成锁定面板水平，
隔离选择阶段（verifier）的直接答案通道。randomdropv = 面板 rel-head + C 臂 verifier。
判读带不适用于 B2；B2 与 B 并报，用于把 DID_B 的收窄分解为
"walker 侧退化" vs "verifier 侧去污染"。

## 6. 修正记录（2026-12-25，post hoc 追加，经主控授权）

- 主控 2026-12-25 授权：为拆掉 "n=1 微调家族" 攻击线，追加**第二个微调家族
  （GPT-2-124M）三臂复制**（WebQSP，seed 42）。GPT-2-124M <1B，符合本文件
  §0 锚点修正的"仅 <1B 诊断对照训练"边界；分数同样不进任何系统排名，
  只出现在混杂校准表（Table 2 右列）与附录 C。
- 本复制为 **post hoc**（非原预注册 3 seed 设计的一部分），判读带（§2）不对其
  生效；主文表述限定为"跨架构方向性复制"，不作 seed 方差确认。
- 结果与限定见 decision_metrics.md ㉖ 与 results/bullet3_gpt2_did_summary.json。
