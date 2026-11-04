# Evidence-aware Teacher OPD：最小可证伪设计

## 1. 当前实验到底说明了什么

Student-side BC 并非“完全没有作用”。它稳定提升了 Selective Evidence Response，说明行为删除与匹配对照能够提供可学习的个性化证据信号；但它同时降低了开放世界兴趣质量，说明“让生成概率更依赖行为证据”本身不是一个充分的兴趣价值目标。

因此，不能把同一个 BC loss 原样移到教师上。若继续直接最大化教师的 Evidence Lift，教师同样可能偏向与历史更接近、删除后变化更大的兴趣，而不是更有未来探索价值的兴趣。

教师侧方案成立的唯一合理路径，是改变行为对比的功能：

- 学生侧旧用法：把 Evidence Lift 当成生成模型需要直接最大化的训练目标；
- 教师侧新用法：先由质量模型判断候选是否具有前瞻价值，再用行为对比识别其中主要依赖通用先验、缺少用户特定依据的候选；行为证据只能下调缺乏依据的候选，不能把低质量候选抬成高质量候选。

换言之，行为对比从“生成奖励”变成“候选校验”。一个信号不适合直接优化生成器，并不意味着它不能用于固定候选池中的校验或重排；但这种增量价值需要在进入 OPD 之前单独验证。

## 2. 教师侧离线 gate

### 2.1 固定候选，不训练学生

对每个候选兴趣 $z$，构造原始历史 $H$、目标证据删除历史 $H^{-}$ 和 matched-control 删除历史 $H^{ctl}$。三份历史以匿名、随机顺序同时交给冻结教师，教师分别评价：

1. 该候选作为前瞻兴趣的质量与探索价值；
2. 该候选受到当前用户具体行为支持的程度；
3. 该候选是否只是对历史兴趣的直接复述。

记教师在三份历史上的用户证据评分为 $g(H,z)$、$g(H^{-},z)$ 和 $g(H^{ctl},z)$，定义教师侧的选择性证据增量：

$$
e_u(z)=\big[g(H,z)-g(H^{-},z)\big]-\left|g(H,z)-g(H^{ctl},z)\right|.
$$

第一项要求真正相关的行为被删除后支持度下降；第二项惩罚模型对普通历史删减的非特异性波动。

### 2.2 Evidence 只做下调，不做加分

设 $q_u(z)$ 为教师对候选前瞻价值的基础评分。证据校正后的分数采用单向惩罚：

$$
\widetilde q_u(z)=q_u(z)-\lambda_e[\tau_e-e_u(z)]_+-\lambda_h h_u(z),
$$

其中 $h_u(z)$ 表示候选只是历史复述的程度。该形式有两个重要约束：

- 高 Evidence Lift 不能补偿低前瞻价值；
- 行为证据只用于识别和下调“普遍合理但缺少用户依据”的候选。

这与直接最大化 student-side BC 有本质区别。

### 2.3 先验证增量预测价值

在固定候选池上比较两个模型：

- Value-only：仅使用教师基础质量、multi-hypothesis support 等信息；
- Evidence-aware：在完全相同的信息上额外加入 $e_u(z)$ 和历史复述惩罚。

使用独立 Gemini judge 和未来日志产生候选级标签，检验证据信号能否在基础质量分数之外进一步预测：

- future semantic support；
- strong future support；
- user-specific grounding；
- prior-only candidate；
- historical overlap。

主要统计量不是 Evidence Lift 本身，而是加入 evidence 特征后，对上述独立质量标签的交叉验证 AUC、log loss 或固定预算 precision 是否改善。

## 3. 预注册决策规则

先运行一个小规模 smoke，验证教师输出能够稳定解析、三份历史的评分不是常数、matched control 不产生系统性偏移。随后才运行完整离线 gate。

进入 OPD 至少需要满足：

1. Evidence-aware 相对 Value-only 提高独立的 future/grounded quality，而不是只提高教师自身的 Evidence Lift；
2. 在固定输出数量下，strong precision 不下降；
3. supported interest coverage 不出现有意义的下降；
4. 历史兴趣重叠率不能像 student-side BC 一样显著上升。

若不满足，说明当前行为对比信号只适合作为诊断指标，不应继续作为论文方法模块。

## 4. 通过 gate 后的 OPD

只有教师侧 gate 通过后，才让学生从当前策略生成 rollout。教师对 rollout 中的每个候选产生校正权重 $\widetilde q_u(z)$，并据此构造集合级反馈：

- coverage：高价值且通过证据校验的兴趣不应被遗漏；
- fidelity：学生生成的每个兴趣都应获得足够的教师价值与证据支持。

学生训练只接收这一联合后的集合反馈，不再直接对删除历史施加 BC loss。这样，行为证据与兴趣价值在教师决策中先完成联合，OPD 只负责将联合判断迁移到学生自身的生成分布。

## 5. 对论文结构的影响

若教师侧 gate 成立，Method 可以收敛为三个连续环节：

1. Multi-hypothesis proposal：恢复多个可能成立的前瞻兴趣；
2. Evidence-aware teacher verification：区分具有用户特定依据的候选与通用先验联想；
3. Coverage–Fidelity OPD：在学生 rollout 上完成有限预算下的集合决策。

此时 student-side BC 不再是最终方法模块，而是一个促使我们发现“证据依赖不能脱离兴趣价值单独优化”的诊断实验。
