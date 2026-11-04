# OPD × BC 联合实验计划 v1

## 1. 回到原始方法分解

当前工作的三个层次原本是：

1. Multi-Hypothesis Support：解决单条 future/teacher trajectory 不完整；
2. Behavior Contrast：解决语义上合理的兴趣是否真正依赖当前用户证据；
3. On-Policy Distillation / Coverage–Fidelity：解决学生自身分布上的能力迁移和有限预算集合决策。

BC 单独降低前瞻兴趣质量，并不能直接推出 BC 在 Full Model 中无效。它说明 BC 只提供 grounding signal，不能单独承担 value/coverage objective。尚未完成的关键实验是：OPD 提供价值与教师能力以后，能否抵消 BC 的质量副作用，同时保留其 Evidence Lift 增益。

## 2. 核心 2×2 实验

所有实验从同一个 clean-rho / multi-hypothesis SFT checkpoint 启动，使用相同用户、训练步数、rollout 数量、输出预算和优化器设置。

| 实验臂 | OPD | BC | 回答的问题 |
|---|---:|---:|---|
| A. MH-SFT | 否 | 否 | 共同基线 |
| B. MH-SFT + BC | 否 | 是 | BC 是否提高 grounding；现已完成 |
| C. MH-SFT + OPD | 是 | 否 | OPD 是否提高 teacher/future quality 与 coverage |
| D. MH-SFT + OPD + BC | 是 | 是 | 两类信号能否互补 |

理想分解为：

- B 相对 A：Selective Evidence Response 上升；
- C 相对 A：future/Gemini quality、coverage 或 fidelity 上升；
- D 相对 C：Evidence Lift 上升，同时 prospective quality 不出现有意义下降。

若 D 优于 C，则 BC 与 OPD 是互补模块；若 D 与 C 相同或更差，则 student-side BC 不进入 Full Model，再考虑 evidence-aware teacher correction。

## 3. 必须使用真正的 OPD

当前服务器已有 VERL `recipe/onpolicy_distill`：学生从当前策略 rollout，教师在相同 student trajectory 上计算 token log-prob，并以 teacher–student reverse-KL 形成 token-level advantage。这符合“student rollout → teacher correction → distillation”的 OPD 定义。

Coverage–Fidelity set reward 与 OPD 需要区分：

- Vanilla OPD：解决教师分布和学生实际访问状态之间的偏移；
- Coverage–Fidelity：评价一次兴趣集合是否遗漏高支持方向，以及是否包含缺乏支持的方向。

第一阶段先验证 Vanilla OPD 在当前兴趣数据和模型上的机械可行性；通过后再把 Coverage–Fidelity 作为 rollout/set weight 接入，不能把普通 set reward 直接命名为 OPD。

## 4. C/D 的公平训练方式

C 和 D 必须从同一个 SFT checkpoint 独立启动，不能让 D 从已经训练完成的 BC checkpoint 继续。每个训练 step 使用相同的 on-policy rollout 和 teacher log-prob。

- C：OPD update + matched SFT anchor update；
- D：OPD update + 相同 SFT anchor update + BC update。

BC 使用已经校正的 prospective-only、真实输出位置、matched-control 和 frozen-reference 版本。其初始权重根据梯度量级校准，使 BC 对共享参数的梯度范数约为 OPD/SFT 主目标的一个数量级以下；校准后固定权重，不在主实验中反复调参。

## 5. 分阶段 gate

### Gate 1：Vanilla OPD 机械 gate

- 从共同 SFT 起点运行 20--50 steps；
- 检查 student rollout、teacher log-prob、reverse-KL advantage、actor update 和 checkpoint 转换；
- 检查输出格式、兴趣字段和扩展 token mask；
- 以小样本 generation/Gemini 确认教师信号方向没有明显错误。

### Gate 2：OPD-only 与 OPD+BC 配对 gate

- C/D 使用完全相同的起点、rollout seed 和训练预算；
- 训练 100--200 steps；
- C 主要检查质量与 coverage 是否改善；
- D 相对 C 检查 Evidence Lift 是否提高、质量是否保持。

只有当 C 本身提供正向 teacher/quality signal，且 D 没有重现 B 的显著质量退化，才进入正式全量。

## 6. 预注册判断

### OPD-only 可用

- Gemini mean support / strong precision 至少一个出现正向趋势；
- teacher/future quality 不显著下降；
- 输出格式与数量稳定。

### BC 与 OPD 互补

- D 相对 C 的 Evidence Lift 和 target-deletion response 上升；
- matched-control 的有符号均值保持接近零；
- Gemini strong precision、strong hit 和 supported cluster count 不出现超过预设容忍范围的下降。

### 决策

- C↑、D 同时保持 C 并提升 grounding：保留原始三模块 Method；
- C↑、D<C：最终模型只保留 OPD，BC 作为机制诊断或移出主方法；
- C 不升：先解决 teacher/OPD 数据与实现，不进行 BC+OPD 全量；
- C、D 均无效：重新评估 multi-hypothesis teacher supervision，而不是继续堆叠模块。

## 7. 当前优先级

1. 审计现有 VERL OPD recipe 与当前 Qwen3-1.7B student、Qwen3-30B teacher、兴趣训练数据的兼容性；
2. 构造最小 OPD parquet；
3. 运行 Vanilla OPD 机械 gate；
4. 再实现 BC auxiliary update，进行 C/D 配对 gate；
5. teacher-side evidence smoke 保留为旁路诊断，不再作为当前主线。
