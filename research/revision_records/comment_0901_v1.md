我看完这份 outline 后，结论比较明确：**适合投 WWW 2027，而且如果你们能把现在设计里的几个关键 empirical gate 做实，我会优先建议投 WWW Research Track，而不是把它当成一篇普通的工业推荐论文。**

从 venue fit 来看，它其实挺“WWW”的。上一届 WWW 的 Research Track 就有专门的 **User Modeling, Personalization and Recommendation**，明确覆盖 LLM for user modeling/recommendation、user behavior、longitudinal effects、large-scale practical studies 等；2026 年录用列表里也有大量 generative recommendation、LLM recommendation、interest evolution 相关工作。([Web Conference 2026][1]) 你的核心问题又不是单纯“把推荐指标做高”，而是 **policy-shaped behavioral feedback → prospective interest discovery → exploration policy → user response**，这比单纯的 SFT/GRPO 工程优化更符合 Web personalization 语境。

而且 outline 现在有一个我很喜欢的特点：**claim boundary 很干净**。你明确把模型目标限制为 prospective-interest prediction，把 synthetic behavior edits 定义成 structural intervention，而真正的 causal claim 只留给随机 A/B 的 policy-level ATE。 这会避免很多推荐论文最容易被 reviewer 抓住的“拿 counterfactual 这个词就开始乱讲因果”的问题。

### 我目前会这样给它打分

| 维度                        |         当前判断 |
| ------------------------- | -----------: |
| WWW topical fit           |     **9/10** |
| Problem importance        |   **8.5/10** |
| Industrial relevance      |     **9/10** |
| Novelty potential         |     **8/10** |
| **当前 novelty 的清晰度**       |   **6.5/10** |
| Experimental architecture |   **8.5/10** |
| 当前 method logical closure | **6.5–7/10** |
| 现在直接开始写 full paper 的成熟度   |     **6/10** |

也就是说，我并不担心“这个方向能不能投 WWW”，我真正担心的是：**reviewer 最后会不会把它理解成「interest generation + counterfactual data augmentation + set reward + OPD」几个已有东西的拼装。**

这件事必须在接下来一个月里解决。

---

## 最重要的一点：不要把这篇文章讲成一篇“Set Distillation paper”

你现在的 working name 是 **BCSD — Behavior-Contrastive Set Distillation**，central thesis 也把 minimally intervened histories 和 multiple semantically equivalent teacher sets 放在一起。

这个组合本身是合理的。

但当前文献环境其实比 outline 里想象得危险一点。

Google 那篇 *LLMs for User Interest Exploration in Large-scale Recommendation Systems* 已经明确做了 **novel interest exploration + interest cluster grounding + industrial deployment + online experiment**。([arXiv][2])

更近的工作 *Learning User Interests via Reasoning and Distillation for Cross-Domain News Recommendation* 已经直接是 **interest-list generation + GRPO + multiple rewards + on-policy distillation + small student + production A/B**。([arXiv][3])

而 OneRec-Think 又已经把 **multi-validity of user preferences** 写进了 recommendation-specific reward。([ACL Anthology][4])

所以如果你最后的论文 story 是：

> Previous methods use one teacher output.
> We sample multiple teacher outputs.
> Then perform permutation-invariant set-wise OPD.

我觉得 **WWW reviewer 很可能会给 borderline novelty**。

反过来，你真正非常有潜力成为 paper identity 的东西其实是：

> **A generated prospective interest should be causally/evidentially tied to specific behavioral evidence: removing its supporting behavior should selectively suppress that interest without destabilizing unrelated interests.**

也就是你 outline 里的 **evidence sensitivity / localized change**。 

这个东西比 “set-wise distillation” 更容易形成你们自己的 scientific question。

我甚至会建议把整篇 paper 的贡献优先级改成：

**Behavior sensitivity > Multi-valid supervision > Distillation efficiency**

而不是现在读起来略微像：

**Counterfactual construction + Set distillation → prospective interests**

这两种 narrative 的审稿效果会差很多。

---

# 但我发现了一个现在必须修的技术问题

你现在定义：

$$
R_{\mathrm{multi}}(S,H)
=
\operatorname{LSE}_{m}
\{-D_{\mathrm{set}}(S,T^{(m)})/\tau\}.
$$

然后希望它支持：

> “preserve more valid hypotheses than single-trajectory distillation”

以及：

> “without collapsing to a single teacher trajectory.” 

**这里目前其实没有完全成立。**

因为这个 objective 本质上表达的是：

> 对当前 student rollout \(S\)，
> **只要和任意一个 teacher mode 匹配就可以。**

这是一个 soft OR。

它解决的是：

> “不要因为 student 选择了另一个合理答案而惩罚它。”

但它**没有解决**：

> “student distribution 应该覆盖多个 teacher modes。”

极端情况下，teacher 有：

$$
T_1,T_2,T_3,T_4
$$

student 永远只生成 \(T_1\)。

那么每一次 rollout 都能得到很高的 \(R_{\mathrm{multi}}\)。

于是：

**single-trajectory supervision 的问题解决了，但 mode collapse 本身仍然可能存在。**

这会直接攻击你 RQ3。现在 RQ3 写的是：

> “Does set-wise multi-mode distillation preserve more valid hypotheses than single-trajectory distillation?” 

reviewer 完全可能问：

> Why does your objective encourage coverage of multiple modes rather than simply choosing the easiest teacher mode?

这是我认为当前 outline **最大的 method-level hole**。

### 我建议把它升级成真正的 distribution-level multi-mode distillation

比如对于一个 history：

$$
T^{1:M}\sim q_\phi(T|H)
$$

同时让 student rollout：

$$
S^{1:K}\sim p_\theta(S|H).
$$

然后优化的不再只是一个 \(S\) 对 teacher 集合的 minimum distance，而是：

$$
D(\{S^{(k)}\}_{k=1}^{K},
\{T^{(m)}\}_{m=1}^{M})
$$

要求 **student rollout population 覆盖 teacher modes**。

可以做成 teacher-to-student coverage：

$$
\frac1M\sum_m \min_k D(T_m,S_k)
$$

再加 student-to-teacher fidelity：

$$
\frac1K\sum_k \min_m D(S_k,T_m).
$$

第一项防 mode collapse，第二项防 student 为了 diversity 到处乱生成。

甚至可以上 optimal transport / Sinkhorn matching。

这样你论文真正的技术命题就变成了：

> **Single-output distillation learns one answer.
> Set-wise distillation removes permutation artifacts.
> Distribution-level multi-mode distillation preserves alternative plausible futures.**

这个层次明显比现在强。

---

# 第二个需要尽快锁死的问题：\(s_\theta(z\mid H)\) 到底是什么？

你的 behavior-contrastive loss 写得很好看：

$$
s_\theta(z\mid H)>
s_\theta(z\mid H')+m.
$$



但如果 reviewer 往下追一句：

> For an autoregressive generative model producing a free-form interest set, how is \(s_\theta(z|H)\) computed?

现在 outline 还没给出闭环。

如果 student 输出的是：

> “outdoor camping gear”

然后映射到 canonical interest cluster：

> `interest_213`

那么没被生成出来的 `interest_374` 的 score 怎么得到？

这一点需要在架构阶段就确定。

我个人反而建议：

**让模型内部 prediction object 本身就是 canonical interest ID / semantic ID。**

可以：

$$
H
\rightarrow
[z_1,z_2,\ldots,z_K]
$$

然后文本只是 cluster 的 human-readable gloss。

这样你会同时得到三个好处：

* \(s_\theta(z|H)\) 可以定义得非常清楚；
* set matching 不再高度依赖 embedding similarity；
* online recall channel 可以直接吃 ID。

否则你一边说：

> canonical interest IDs permit permutation-invariant matching

一边又大量依赖：

$$
1-\operatorname{sim}(z_i,t_j)
$$

reviewer 可能会问：

> 如果已经 canonicalized，为什么还需要 fuzzy semantic matching？

这两者需要统一。

---

# 第三个问题其实是 WWW reviewer 很可能特别敏感的：你的 offline ground truth 是 censored 的

你自己已经意识到了这个问题，而且写得很成熟：

> Future clicks are observed positives, not an exhaustive list of potential interests. 

但后面的 metric 又写：

> Future Interest Recall / Precision / NDCG.



这里要非常小心。

假设用户其实可能喜欢：

> climbing

但是 incumbent policy 从来没给他曝光 climbing 内容。

那么未来窗口里没有 climbing interaction，不能说明：

$$
climbing = negative.
$$

因此 ordinary Precision/NDCG 实际测的是：

> **agreement with observed future behavior under the incumbent policy**

而不是：

> prospective-interest validity。

我建议论文里从名字上就保持克制：

$$
\text{Observed Future Interest Recall}
$$

甚至可以明确写：

> We treat future activations as positive-only evidence.

如果你们有 exposure log，事情会漂亮很多。

可以另外构造：

> **exposure-conditioned future evaluation**

例如只在未来已经获得一定 exposure opportunity 的 interest cluster 上判断 adoption。

如果 propensity 可靠，还可以进一步讨论 IPS / exposure-adjusted evaluation。

如果没有，也没关系——你们已经有 online A/B。

事实上这个逻辑链非常漂亮：

**offline：**
structural sensitivity + observed future consistency

↓

**online randomized experiment：**
actual policy value

而不是硬说 offline label 就是真实 latent interest。

你 outline 现在 policy-level ATE 的边界已经做得很好。

---

# 第四个问题：counterfactual construction 必须成为这篇论文最可信的部分

你目前的 hierarchy：

> deterministic mapping
> → retrieval-assisted edit
> → LLM-proposed edit + rule validation

是对的。

尤其是你已经意识到：

> 不要让同一个 LLM generate intervention → label effect → evaluate effect。

这个意识非常重要。

我建议更进一步：

**正式 RQ2 test set 最好只使用 high-confidence deterministic interventions。**

training data 可以宽松一些：

* deterministic；
* retrieval constructed；
* verified LLM edits。

但 **behavior sensitivity benchmark** 最好是最干净的一层。

这样 reviewer 问：

> Are improvements merely artifacts of LLM-generated counterfactuals?

你可以很干脆地回答：

> No. The primary evaluation is constructed independently from LLM-generated edits using deterministic catalog mappings.

这会非常加分。

---

# 反过来说，这份 outline 有几处我觉得已经明显达到了 WWW paper 的水准

第一是你没有把 “future interest” 写成 “true latent preference”。

你明确区分：

> prospective interest
> true latent preference

以及：

> activation/adoption
> formation



这个 terminology discipline 非常好。

第二是你的 RQ 结构基本正确：

**RQ1** future behavior
**RQ2** structural sensitivity
**RQ3** multi-validity
**RQ4** ablation
**RQ5** online value



这是非常清楚的一条 evidence chain，不是“主表 + 消融 + case study”那种工程论文结构。

第三是你列的这些 **Pre-Drafting Empirical Gates 非常重要**：

G1 multi-future ambiguity
G2 baseline behavior insensitivity
G3 ordinary distillation collapses
G4 set objective adds value
G5 complementarity
G6 durable online value



甚至可以说：

**这六个 gate 基本就是这篇 WWW 能不能成的判定条件。**

尤其是前三个。

---

## 如果让我给这篇文章重新排序，我会把三个 contribution 改成这种逻辑

你当前是：

> problem formulation and evidence-sensitive evaluation
> behavior-contrastive set-wise distillation
> large-scale offline and policy-level online validation. 

方向没错。

但我会让它在实际写作中表现为：

> **C1 — Prospective interest discovery under partial behavioral evidence.**
> We formulate future-interest exploration as a behavior-sensitive, multi-valid prediction problem under policy-shaped feedback, rather than extrapolation of observed preferences.

然后：

> **C2 — Behavior-contrastive multi-mode distillation.**
> We introduce controlled behavioral interventions that enforce localized evidence sensitivity, together with distribution-level set distillation that preserves multiple semantically valid future-interest modes.

最后：

> **C3 — Structural and production validation.**
> We evaluate not only observed future-interest prediction, but also targeted intervention sensitivity, mode coverage, deployment efficiency, and policy-level user impact through randomized online experimentation.

这样 reviewer 一眼看到的是：

**new problem structure → new learning mechanism → matching evidence**

而不是：

**我们搞了两个 loss。**

---

# 我甚至会考虑调整标题

你目前最喜欢的：

> **Beyond Observed Preferences: Behavior-Contrastive Set Distillation for Prospective Interest Discovery**

本身不错。

但因为现在“distillation”附近已经有非常近的工作，我反而不一定让 **Set Distillation** 占标题中心。

我目前更喜欢：

**Beyond Observed Preferences: Evidence-Sensitive Prospective Interest Discovery for Web Recommendation**

或者稍微 method-oriented：

**Prospective Interest Discovery via Behavior-Contrastive Multi-Mode Distillation**

甚至：

**Beyond Behavioral Echoes: Prospective Interest Discovery from Policy-Shaped User Histories**

第三个 scientific taste 很强，但方法名弱一点。

如果最终你们真的把我上面说的 **distribution-level multi-mode objective** 做出来，第二个会很好。

---

# 还有一个非常 WWW-specific 的问题：第一页一定要把 “Web” 写出来

这是很实际的问题。

WWW 最近一届 CFP 明确要求：

> submission 第一页需要清楚说明 work 和 **Web** 以及所选 track 的 relevance；只是“用了 Web dataset / Web API / social network”而没有回答 Web-related scientific challenge 的工作可能直接 desk reject。([Web Conference 2026][1])

你现在 Introduction 第一段是：

> Existing recommender systems are strong at exploiting observed preferences.
> Interest exploration requires recall channels beyond repeatedly consumed topics.



对推荐 reviewer 没问题。

但投 WWW 时，我会稍微把问题抬高：

> **Large-scale Web platforms learn user preferences from interaction logs that are themselves generated by previous recommendation and exposure policies. This feedback loop makes observed histories an incomplete—and policy-shaped—view of user interests.**

这样第一段就同时立住：

**Web platform → exposure feedback loop → partial behavioral evidence → prospective interest discovery**

这比一上来讲“小模型怎么生成 interest”更加 WWW。

---

# 页面预算也需要现在就改

你的 outline 现在规划 **5,880 words**，3 张 figure + 5 张 table。 

这个对 WWW main paper 偏乐观。

上一届 research paper 是 **8 页 main content，references/appendix 加起来最多 12 页，而且 reviewer 不要求阅读第 8 页以后内容**。([Web Conference 2026][5])

所以我建议直接按：

**8 页正文 hard constraint**

来设计。

尤其 3 figs + 5 tables 基本塞不舒服。

我可能会最后留下：

**Fig. 1** problem + overall framework
**Fig. 2** counterfactual sensitivity + multi-mode distillation 两个 panel

**Table 1** main offline
**Table 2** sensitivity / locality
**Table 3** multi-mode + ablation
**Table 4** online + efficiency

nearest-work matrix 可以压进 Related Work prose 或 appendix。

正文目标我会控制到大约 **4,500–5,000 words**，而不是 5,880。

---

# Research Track 还是 Industry Track？

我的判断是：

### 现在优先按 **Research Track** 做。

因为这篇文章真正有机会做成：

> 一个新的 user modeling / recommendation learning problem + 一套针对这个问题的 objective + production validation。

而不是只有 deployment。

WWW 的 Industry Track 更强调：

> original results obtained in industrial environments、real-world system、deployment duration、impact。([Web Conference 2026][6])

所以如果最后发生一种情况：

G2 没发现明显 behavior insensitivity，
或者 G3 没有 mode collapse，
或者 G4 set objective 不比普通 OPD 强，

那么 method story 会明显变弱。

这时候你们反而可以考虑：

> **industrial prospective-interest exploration system**

去打 Industry Track。

但如果 **G2 + G3 + G4 全部成立**，我会毫不犹豫继续做 Research Track。

---

## 如果现在让我判断“这篇 WWW 值不值得冲”

我的答案是：

**值得，而且是值得认真冲的一篇。**

但我会在现在这个节点把论文核心进一步收紧成一句话：

> **Existing generative recommenders can produce plausible novel interests, but plausibility does not guarantee that those interests are actually supported by the user behaviors used to infer them; moreover, partial future feedback admits multiple valid prospective-interest hypotheses. BCSD therefore learns not merely to imitate a teacher answer, but to respond locally to behavioral evidence while preserving multiple plausible futures.**

如果这个命题最终被 G2/G3 两个 diagnostic 实验证实，我觉得 paper 的“魂”就出来了。

反过来，**如果只是 set-wise OPD 比普通 OPD 多涨一点 Recall，我不会觉得它已经达到一个很稳的 WWW novelty level。**

所以我现在最建议你们优先做的不是写 Introduction，而是马上验证这三个东西：

1. **G2：现有模型真的 evidence-insensitive 吗？**
2. **G3：single-teacher SFT / OPD 真的发生 measurable mode collapse 吗？**
3. **把现在的 \(R_{\text{multi}}\) 改成真正能防 distributional mode collapse 的 objective，然后测 G4。**

这三项一旦跑出来，我基本就能很准确地判断：**这是一个偏 Weak Accept / Accept 潜力的 WWW story，还是需要换主线。**

还有一个时间上的小提醒：WWW 2027 已确定 **2027 年 5 月 10–14 日在 Dublin**。目前公开渠道的十月 deadline 信息出现了不一致：OpenReview 页面当前显示 abstract/full 为 **10 月 10/17 日 UTC**，而会议官方社媒近期公告的是 **10 月 18/25 日 AoE**。([开放评论][7]) 我建议你们内部暂时直接把 **10 月 17 日** 当 hard deadline 排期，这样不会被后续 deadline 更新坑到。

如果以你现在这份 outline 为起点，我个人会给它一个判断：**“venue 很合适，research question 有潜力，paper architecture 已经不错；现在最大的任务不是加东西，而是把 behavior sensitivity 立为核心，并真正解决 multi-mode objective 目前仍可 mode-collapse 的漏洞。”**

[1]: https://www2026.thewebconf.org/calls/research-tracks.html?utm_source=chatgpt.com "Research Tracks - The Web Conference 2026"
[2]: https://arxiv.org/abs/2405.16363?utm_source=chatgpt.com "LLMs for User Interest Exploration in Large-scale Recommendation Systems"
[3]: https://arxiv.org/abs/2602.15005?utm_source=chatgpt.com "Learning User Interests via Reasoning and Distillation for Cross-Domain News Recommendation"
[4]: https://aclanthology.org/2026.acl-long.123/?utm_source=chatgpt.com "OneRec-Think: In-Text Reasoning for Generative Recommendation - ACL Anthology"
[5]: https://www2026.thewebconf.org/calls/research-tracks.html "Research Tracks - The Web Conference 2026"
[6]: https://www2026.thewebconf.org/calls/industry.html?utm_source=chatgpt.com "Industry Tracks - The Web Conference 2026"
[7]: https://openreview.net/group?id=ACM.org%2FTheWebConf%2F2027%2FConference_Long_Papers&utm_source=chatgpt.com "ACM TheWebConf 2027 Conference Long Papers | OpenReview"
