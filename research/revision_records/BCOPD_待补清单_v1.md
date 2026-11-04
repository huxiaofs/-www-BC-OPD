# BC-OPD 论文待补清单 v1

当前正文结构已经完整，以下内容需要由最终实验或作者信息补齐。

## 必须补齐

1. 作者、单位、投稿会议与版权信息。
2. 最终数据切分统计：训练/验证/测试用户数、行为量、兴趣空间大小、平均历史长度、未来正例数、有效行为编辑对数。
3. 最终实现参数：student/teacher、每用户 rollout 数 (G)、输出预算 (K)、训练步数、学习率、batch size、GPU 与推理配置。
4. Framework figure 的正式绘图。当前 LaTeX 中是可编译的文字版结构图。
5. 配对主实验：Future-positive SFT、Teacher SFT、Token-level OPD、Set-OPD、BC-OPD。
6. 机制实验：target response、matched-control response、Selective Evidence Lift 及 paired/user-cluster bootstrap 区间。
7. 独立 Gemini judge 与人工抽检结果。
8. 消融：去行为对比、去 matched control、去 group normalization、去 KL；additive 与 gated behavior calibration 二选一作为主版本。
9. 线上随机实验：流量、周期、新兴趣采纳、持续交互、整体指标与 guardrails。
10. 摘要、贡献和结论中的最终结果句。

## 成文前需要冻结的一个方法选择

当前正文用

\[
R_{\mathrm{BC}}=V+\lambda_{\mathrm{BC}}\widetilde B
\]

表达“通用教师价值 + 行为编辑校准”这一核心思想，同时在文中保留 gated calibration 作为对照。旧 additive BA-OPD 的结果不能直接支撑最终 claim，因此最终正文应以新配对实验为准：

- 如果 additive 版本通过主实验，就保留现有公式；
- 如果 gated 版本明显更稳，将主公式改为行为锚定性门控后的教师价值，additive 降为消融；
- 如果二者均不能改善 held-out 质量，则行为编辑只能作为诊断评测，论文主方法应退回 Set-OPD。

## 当前明确不进入核心方法的内容

- 独立的 multi-hypothesis support 模块；
- coverage--fidelity 双向集合损失；
- optimal transport；
- student-side BC 作为 Full Model；
- 完整 potential-outcome / propensity / interference 识别框架。

这些内容可以作为相关讨论、补充实验或未来工作，但不再与 BC-OPD 并列堆叠。

