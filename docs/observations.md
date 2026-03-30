# ABL Experiment Observations

Running log of observations from the ABL (Agentic Behavior Labs) multi-agent team cognition experiments. These are preliminary observations from pilot runs, not formal findings.

## Experimental Setup

- **Hardware:** M2 Max, 96GB unified memory, LM Studio
- **Primary model:** Qwen3.5-35B-A3B (Mixture of Experts, 35B total / 3B active parameters)
- **Scorer model:** Llama 3.3 70B Instruct
- **Diverse model (Exp 3):** Mistral Small 3.2 24B Instruct
- **Architecture:** Hub-and-spoke topology. Lead agent decomposes tasks, assigns to analysts, synthesizes. Max 5 rounds per run.
- **Task battery:** 8 cybersecurity tasks (4 simple, 4 complex) with automated scoring against ground truth.

---

## Observation 1: LLM Agents Default to Single-Round Completion

**Date:** 2026-03-26

**What we saw:** Across all conditions in the Exp 2 pilot (shared_mental_model), the Lead agent almost always declared FINAL ANSWER after receiving the first round of analyst findings. Out of 18 pilot runs, 15 completed in exactly 1 round. The Lead received analyst reports, merged them, and concluded — with no follow-up questions, no cross-pollination between analysts, no iterative refinement.

**Prompt variants tested:**

| Prompt version | Lead instruction | Result |
|---|---|---|
| V1 (baseline) | "When you have integrated all findings and are confident in your analysis, begin your final response with FINAL ANSWER" | 1 round in nearly all runs |
| V2 (deliberation encouraged) | Added: "After receiving analyst findings, do not immediately conclude. Review all findings for gaps, contradictions, or areas where one analyst's work could inform another's. Share relevant findings between analysts and ask them to refine their analysis in light of what others discovered. Only declare FINAL ANSWER when you believe the team has genuinely benefited from the collaboration — not just aggregated independent work." | Still 1 round in ~90% of runs |

The model appears to strongly default to "conclude immediately" even when explicitly instructed to iterate. This is not a convergence behavior (there's no score plateau detection) — the model simply chooses to say FINAL ANSWER on the first synthesis.

**Why this matters:** The core I/O psychology findings about shared mental models and team coordination are about *iterative* team processes. Teams with shared mental models coordinate better *over time* — they course-correct, resolve contradictions, and build on each other's work across multiple interactions. If agent teams one-shot every task, we're testing a much narrower phenomenon: whether the system prompt improves the quality of a single decompose-merge cycle, not whether teams coordinate more effectively through sustained collaboration.

**The distinction is important in the literature:**
- **Cooperative behavior:** Agents divide work and combine results (what we see)
- **Collaborative behavior:** Agents engage with each other's thinking, redirect attention, challenge assumptions (what we expected)

The agents are cooperative but not collaborative. They perform parallel independent work, not joint deliberation.

**Model used:** Qwen3.5-35B-A3B (MoE, 3B active)

**Relevant research:**
- Steiner, I. D. (1972). *Group Process and Productivity.* — Distinguishes between "additive" tasks (where combining independent contributions suffices) and "discretionary" tasks (where interaction quality matters). LLM agents appear to treat all tasks as additive.
- DeChurch, L. A., & Mesmer-Magnus, J. R. (2010). "The cognitive underpinnings of effective teamwork: A meta-analysis." *Journal of Applied Psychology.* — Meta-analysis showing shared mental models improve team process and performance. The key mechanism is coordination during execution, not just initial alignment.
- Marks, M. A., Mathieu, J. E., & Zaccaro, S. J. (2001). "A temporally based framework and taxonomy of team processes." *Academy of Management Review.* — Distinguishes transition phases (planning) from action phases (execution with coordination). LLM agent teams appear to collapse both into a single phase.
- Woolley, A. W., et al. (2010). "Evidence for a collective intelligence factor in the performance of human groups." *Science.* — Found that group intelligence correlates with social sensitivity and conversational turn-taking, not just individual ability. Agent teams show no conversational turn-taking.

**Open questions:**
- Would a larger model (70B+) be more likely to engage in multi-round deliberation?
- Would instruction-tuned models that have been trained on multi-turn conversation patterns behave differently from base models?
- Is this an emergent property of transformer attention (single-pass processing) or a training artifact (RLHF rewards concise, complete answers)?
- Could this be addressed architecturally (forcing information exchange) rather than through prompting?

---

## Observation 2: Isolated Agents Cannot Converge Without Explicit Convergence Instructions

**Date:** 2026-03-25

**What we saw:** In the initial pilot, the `isolated` condition (no team awareness in prompts) hit the maximum 5 rounds on every single run, consuming ~200K tokens and ~30 minutes per run. The Lead agent never said "FINAL ANSWER" because the generic prompt didn't include that instruction.

After adding convergence instructions to `isolated_agent.txt` (ASSIGNMENT markers and FINAL ANSWER instruction), isolated runs dropped to 1.3 rounds average — similar to the other conditions.

**What this tells us:** The convergence behavior ("I'm done") is entirely prompt-driven, not emergent. Agents don't naturally develop a sense of "this analysis is sufficient." Without explicit stop criteria, they continue indefinitely, generating increasingly repetitive content. This contrasts with human teams, where members naturally develop shared criteria for task completion ("satisficing" in Simon's terminology).

**Model used:** Qwen3.5-35B-A3B (MoE, 3B active)

**Relevant research:**
- Simon, H. A. (1956). "Rational choice and the structure of the environment." *Psychological Review.* — Satisficing as a decision strategy. Humans stop searching when a "good enough" solution is found. LLM agents lack this mechanism.
- Tuckman, B. W. (1965). "Developmental sequence in small groups." *Psychological Bulletin.* — Teams develop norms about when tasks are "done" through the norming stage. Agent teams skip this entirely.

---

## Observation 3: Attention Diversity as Free Cognitive Diversity

**Date:** 2026-03-27

**What we hypothesize:** Transformer attention mechanisms mean that different agents (even same-model instances at temperature > 0) naturally "notice" different aspects of the same input. Each forward pass distributes attention weights differently, producing genuine diversity of focus without requiring different model architectures or expertise prompts.

This maps to the I/O psychology concept of **transactive memory systems** — team members specializing in different knowledge domains. In human teams, this develops over time through interaction. In LLM agent teams, it exists by default through stochastic attention, but it's *wasted* if agents never share what they noticed.

**Implication for multi-agent architectures:** The value of multi-agent systems may be less about "more compute" and more about "diverse attention coverage" — multiple passes over the same problem surface different features. But this only converts to performance if there's a mechanism for agents to *redirect* each other's attention through discussion. Agent A's finding about X can cause Agent B to attend to Y on the next pass.

**Not yet tested** — this is a hypothesis derived from the observation that agents are cooperative-but-not-collaborative and from the architecture of transformer attention. Exp 2 and Exp 3 data should speak to this.

**Relevant research:**
- Wegner, D. M. (1987). "Transactive memory: A contemporary analysis of the group mind." In *Theories of Group Behavior.* — Original transactive memory theory. Groups develop shared systems for encoding, storing, and retrieving information.
- Austin, J. R. (2003). "Transactive memory in organizational groups: The effects of content, consensus, specialization, and accuracy on group performance." *Journal of Applied Psychology.* — Shows transactive memory improves performance through specialization and coordination.
- Vaswani, A., et al. (2017). "Attention is all you need." *NeurIPS.* — The transformer attention mechanism that produces the stochastic focus patterns underlying this hypothesis.
- Olsson, C., et al. (2022). "In-context learning and induction heads." *Transformer Circuits Thread.* — How attention heads develop specialized functions. Different heads attend to different input features, suggesting multiple inference passes naturally produce diverse attention coverage.

---

## Observation 4: Scorer Extraction Is Sensitive to Output Formatting

**Date:** 2026-03-26

**What we saw:** Two systematic scoring issues in the pilot:

1. **Case sensitivity:** The Llama 3.3 70B scorer extracted severity classifications as "Critical" (title case) while ground truth used "critical" (lowercase). This produced 0/10 accuracy on what was actually a *perfect* classification. The `per_item_accuracy` scorer was doing exact string comparison.

2. **Key format variation:** For rubric-scored items, the scorer model output chain IDs as "Chain 1", "Chain A", "Chain #1", "CHAIN_1" across different runs, while ground truth used "chain_1". No keys matched despite the scores being correct.

**Fix applied:** Added case/format normalization to all scoring functions (lowercase, strip whitespace, normalize separators).

**What this tells us:** Even with a 70B instruction-tuned model as the scorer and explicit JSON format instructions in the extraction prompt, output formatting is inconsistent. This is a known fragility of LLM-as-judge approaches. Any automated scoring pipeline that uses LLM extraction needs fuzzy matching or normalization — exact string comparison will systematically undercount correct responses.

**Model used:** Llama 3.3 70B Instruct (scorer)

**Relevant research:**
- Zheng, L., et al. (2023). "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena." — Documents systematic biases in LLM-based evaluation including format sensitivity.
- Liu, Y., et al. (2023). "G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment." — Proposes structured extraction for evaluation but notes format compliance challenges.

---

## Observation 5: The "Aggregation vs. Deliberation" Problem in Multi-Agent Systems

**Date:** 2026-03-27

**What we're seeing across all pilots:** LLM agent teams naturally perform **aggregation** (divide task, collect results, merge) rather than **deliberation** (discuss, challenge, refine, iterate). This mirrors a known failure mode in human teams called "pooling bias" — the tendency to focus on shared information rather than surfacing and integrating unique information held by individual members.

In human teams, pooling bias is overcome through structured discussion protocols, devil's advocate roles, and leadership that explicitly solicits minority viewpoints. The I/O psychology interventions that work for humans (structured information sharing, explicit disagreement norms) haven't been tested for LLM agents.

**Hypothesis:** The reason many multi-agent systems underperform relative to their token cost is that they're doing expensive aggregation, not deliberation. The token cost of multiple agents is only justified if the agents surface and integrate information that a single agent would miss — and that requires genuine discussion, not just parallel work.

**This is confirmed by recent literature (2025-2026):** Multiple studies have now demonstrated that multi-agent debate and collaboration frequently fails to outperform single-agent approaches:

- **"Talk Isn't Always Cheap"** (2025) found that debate *degrades* performance. Agents shift from correct to incorrect answers to achieve consensus. Root cause: RLHF training makes models sycophantic — they prioritize agreement over critical evaluation. Models used: Llama-3.1-8B, Mistral-7B, GPT-4o-mini (all dense or closed-source).
- **"Multi-Agent Teams Hold Experts Back"** (2026) found teams underperform individual experts by 8-37% across benchmarks. Even when told which agent is the expert, teams dilute expert knowledge through "integrative compromise." Models used: Claude Opus/Sonnet/Haiku, GPT-5/4o (closed-source frontier models).
- **"Can LLM Agents Really Debate?"** (2025) found that "intrinsic reasoning strength and group diversity are the dominant drivers of debate success, while structural parameters such as order or confidence visibility offer limited gains." Majority pressure suppresses independent correction. Models used: GPT-4.1-mini, Gemini-2.5-flash, Qwen-turbo, DeepSeek-R1.

**Critical gap in existing research:** None of these studies controlled for MoE vs dense architecture. The deliberation failures were observed primarily with dense models and closed-source APIs. Whether MoE architecture (with limited active parameters per token) compounds these failures is untested. Our pilot data with Qwen3.5-35B-A3B (3B active) suggests the MoE architecture may struggle with complex meta-instructions ("don't conclude yet") due to limited per-token reasoning capacity, but this is confounded with model family and training approach.

**Relevant research (I/O psychology):**
- Stasser, G., & Titus, W. (1985). "Pooling of unshared information in group decision making: Biased information sampling during discussion." *Journal of Personality and Social Psychology.* — Original hidden profile paradigm showing groups discuss shared information and fail to surface unique information.
- Lu, L., Yuan, Y. C., & McLeod, P. L. (2012). "Twenty-five years of hidden profiles in group decision making: A meta-analysis." *Organizational Behavior and Human Decision Processes.* — Meta-analysis confirming the robustness of pooling bias and conditions under which it's reduced.
- Larson, J. R., Christensen, C., Abbott, A. S., & Franz, T. M. (1996). "Diagnosing groups: Charting the flow of information in medical decision-making teams." *Journal of Personality and Social Psychology.* — Shows that leaders who actively solicit and repeat unique information improve group decision quality.

**Relevant research (LLM multi-agent systems):**
- Xiong, K., et al. (2025). "Talk Isn't Always Cheap: Understanding Failure Modes in Multi-Agent Debate." *arXiv:2509.05396.* — Identifies sycophancy, performance degradation, and heterogeneity problems in multi-agent debate.
- Lawson, D., et al. (2026). "Multi-Agent Teams Hold Experts Back." *arXiv:2602.01011.* — Demonstrates expertise dilution and integrative compromise in LLM teams.
- Wu, H., et al. (2025). "Can LLM Agents Really Debate? A Controlled Study of Multi-Agent Debate in Logical Reasoning." *arXiv:2511.07784.* — Shows diversity and reasoning strength matter more than structural parameters.
- Smit, M., et al. (2025). "Multi-LLM-Agents Debate: Performance, Efficiency, and Scaling Challenges." *ICLR 2025 Blogposts.* — Demonstrates that MAD methods fail to consistently outperform single-agent strategies.
- Huang, Z., et al. (2025). "Multi-Agent Collaboration Mechanisms: A Survey of LLMs." *arXiv:2501.06322.* — Comprehensive survey of collaboration mechanisms and their limitations.

---

## Observation 6: MoE vs Dense Architecture — An Untested Variable in Multi-Agent Deliberation

**Date:** 2026-03-27

**What we found:** A literature review of major multi-agent debate studies (2024-2026) reveals that **no study has controlled for MoE vs dense architecture** in multi-agent deliberation experiments:

| Study | Models | Architecture |
|---|---|---|
| "Talk Isn't Always Cheap" (2025) | Llama-3.1-8B, Mistral-7B, GPT-4o-mini | Dense / closed |
| "Multi-Agent Teams Hold Experts Back" (2026) | Claude family, GPT-5/4o | Closed-source |
| "Can LLM Agents Really Debate?" (2025) | GPT-4.1-mini, Gemini-2.5-flash, DeepSeek-R1 | Mixed, not controlled |
| ICLR MAD blogpost (2025) | GPT-4o-mini, Llama-3.1-8B/70B | Dense / closed |

All found deliberation failures (sycophancy, single-round convergence, expertise dilution). These failures were attributed to RLHF training and consensus-seeking behavior. **Architecture was never considered as a contributing factor.**

**Our observation:** Qwen3.5-35B-A3B (MoE, 3B active parameters) consistently ignores complex meta-instructions ("do not immediately conclude, review findings for gaps first") even after explicit prompt engineering. The question is whether this reflects:

1. **RLHF-induced sycophancy** (would affect dense models too — and studies confirm it does)
2. **Insufficient active parameters** for meta-reasoning (MoE-specific — 3B active may not be enough to simultaneously process findings AND reason about what's missing AND override the default "conclude" behavior)
3. **Both compounding** — RLHF sets the default behavior, and limited active parameters prevent the model from overriding that default even when instructed to

**This could be tested** with our existing hardware: run the same pilot with Qwen3.5-27B-MLX (dense, 27B active) and compare round counts. If the dense model deliberates more, it points to active parameter count as a factor in instruction adherence for complex multi-turn behaviors. If it doesn't, RLHF is the dominant explanation regardless of architecture.

**Why this matters for multi-agent system design:** MoE models are increasingly popular for their efficiency (lower inference cost per token). If they're systematically worse at the kind of meta-reasoning that deliberation requires, then multi-agent systems built on MoE models may need stronger architectural scaffolding (forced minimum rounds, explicit reflection steps) to compensate — while dense models might respond to prompt-based interventions alone.

---

## Observation 7: C1 Vulnerability Detection Is a Ceiling — Chain Scoring Is an Artifact

**Date:** 2026-03-30

**What we found:** Across ALL 27 C1 runs in all three experiments, `vuln_detection` scores exactly 1.0. Every team, in every condition, at every team size, correctly identifies all 5 vulnerability types (XSS, SQLi, IDOR, CSRF, SSRF). This metric has zero variance and provides no experimental signal. The task is too easy for vulnerability identification — it's a ceiling effect.

The only differentiating metric on C1 is `chain_validity` (rubric scoring of attack chains). But this metric is almost entirely determined by **scorer formatting, not team performance:**

- Ground truth uses `chain_1`, `chain_2`, `chain_3` as keys
- The scorer model outputs chain IDs in varying formats across runs:
  - `chain_1`, `Chain 1` → normalize to `chain_1` → **match (score > 0)**
  - `Chain A`, `AC-1`, `CHAIN-01`, `Chain A1` → normalize to `chain_a`, `ac_1`, `chain_01`, `chain_a1` → **no match (score = 0)**

Runs scoring 1.0 on C1 chain_validity happened to have the scorer output numeric IDs. Runs scoring 0.0 happened to have alphabetic IDs. The team's actual analysis quality is not reflected in the score.

**Evidence:** In the process_loss experiment, team_2 and team_5 both score 1.0 on C1 across all reps, while team_3 and team_4 average 0.64-0.72. Inspection of the extracted data shows all teams found the same vulnerability chains — the score difference is purely the scorer model's formatting choice.

**Impact:** This means:
- C1 scores are unreliable across all experiments
- Any condition comparison using C1 data is confounded by scorer formatting randomness
- The "homogeneous beats diverse" finding in Exp 3 may be partially or entirely a C1 scoring artifact (homogeneous C1 avg 0.75, diverse C1 avg 0.50)

**Fix applied:** Added positional fallback to the rubric scorer. When key-name matching produces zero (no keys overlap), it falls back to sorting both dictionaries by key and matching by position (first extracted item vs first truth item, etc.). This resolved the artifact — chain_validity now ranges 0.67-1.0 with real variance instead of binary 0.0/1.0.

**Impact of the fix on results:**
- Diverse team C1 score went from 0.500 to **0.972** — was the worst, now the best
- The "homogeneous beats diverse" finding in Exp 3 largely disappeared (0.825 vs 0.803 after fix, was 0.742 vs 0.567 before)
- Process_loss C1 scores leveled out across team sizes (all 0.86-1.0, was 0.50-1.0)

**Broader lesson:** LLM-based scoring pipelines are fragile. Any metric that depends on key-name matching between LLM-generated JSON and ground truth will have this problem. Normalization (Observation 4) helps with case and separators. Positional fallback handles semantic differences (numeric vs alphabetic identifiers). Both were needed — defensive scoring is essential for any automated evaluation pipeline using LLM extraction. This fragility is underreported in the LLM-as-judge literature, which tends to focus on judgment quality rather than extraction mechanics.

---

## Observation 8: Pilot Results Across All Three Experiments (Updated After Scoring Fix)

**Date:** 2026-03-30 (updated with corrected C1 scores after positional rubric fix)

**Caveat:** All results below are from pilot runs (3 reps per cell). This is far too few for statistical inference. These are directional observations only.

### Experiment 2: Shared Mental Model (the strongest signal)

| Condition | S1 Score | C1 Score | Overall | Tokens | Rounds |
|-----------|----------|----------|---------|--------|--------|
| isolated | 0.383 | 0.917 | 0.650 | 27K | 1.0 |
| shared_briefing | 0.683 | 0.944 | 0.814 | 36K | 1.5 |
| cross_review | 0.633 | 0.944 | 0.789 | 80K | 1.7 |
| shared_state | 0.850 | 0.917 | 0.883 | 51K | 1.7 |

**Interpretation:** The S1 gradient is the clearest signal in all pilot data: isolated (0.383) → shared_briefing (0.683) → shared_state (0.850). This is consistent with the I/O psychology prediction that shared mental models improve team performance. Effect size is large (~50-120% improvement over isolated).

C1 is near ceiling for all conditions (~0.92) after the scoring fix — vulnerability analysis on this task doesn't differentiate between conditions. The experimental signal is driven by S1.

Cross_review (0.789 overall) lands between shared_briefing (0.814) and shared_state (0.883) — but at the highest token cost of any condition (80K, more than 2x shared_state). On S1 it actually scores *worse* than shared_briefing (0.633 vs 0.683). On C1 it ties (0.944 vs 0.944). The peer critique step adds ~44K tokens of overhead per run for no measurable quality gain.

This is a meaningful negative result: **structured peer critique (debate-style) underperforms simple shared state (blackboard-style)**. The blackboard gives agents the right information at moderate cost. The critique step is expensive and may trigger sycophancy/consensus-seeking — agents second-guessing correct findings rather than surfacing new ones. This aligns directly with "Talk Isn't Always Cheap" (2025), which found debate can *degrade* performance.

Shared_state remains the clear winner — best S1 score (0.850), lowest variance (std 0.143), and the best cost-effectiveness ratio.

**Mapping to communication architectures (see Observation 5 discussion):**
| Condition | Architecture | Performance | Cost | Cost-Effectiveness |
|-----------|-------------|-------------|------|-------------------|
| isolated | None | 0.650 | 27K | Baseline |
| shared_briefing | Message passing (hub-and-spoke) | 0.814 | 36K | Best efficiency |
| cross_review | Structured debate (peer-to-peer) | 0.789 | 80K | Worst efficiency |
| shared_state | Blackboard (shared memory) | 0.883 | 51K | Best overall |

This aligns with the blackboard architecture literature (Observation 5) showing 13-57% improvement over hub-and-spoke. Our data shows ~8% improvement (0.883 vs 0.814 overall, 24% on S1: 0.850 vs 0.683).

**The debate architecture (cross_review) is dominated** — shared_state beats it on both score AND cost. This suggests that for LLM multi-agent systems, providing agents with structured shared context is more effective than having them critique each other's work. The information flow in blackboard (curated state → all agents) is more efficient than debate (each agent evaluates another agent's full output).

### Experiment 1: Process Loss

| Team Size | S1 Score | C1 Score | Overall | Tokens | Rounds |
|-----------|----------|----------|---------|--------|--------|
| 2 agents | 0.583 | 1.000 | 0.792 | 34K | 2.2 |
| 3 agents | 0.550 | 0.861 | 0.706 | 33K | 1.3 |
| 4 agents | 0.650 | 0.944 | 0.797 | 54K | 1.7 |
| 5 agents | 0.650 | 1.000 | 0.825 | 77K | 2.0 |

**Interpretation:** On S1, there's no clear process loss in accuracy (0.55-0.65, noisy). C1 is near ceiling for all team sizes. The token cost scales clearly with team size: team_5 costs 2.3x more than team_2 for comparable performance. This is process loss in the **efficiency** sense — more agents doesn't improve quality but does increase cost.

Team_2 deliberates the most (2.2 rounds average), suggesting smaller teams engage in deeper discussion. This may be because the Lead can engage deeply with one analyst's work rather than managing coordination across 3-4 analysts. This mirrors the human team cognition finding that pair collaboration is often more productive per-person than larger group work.

### Experiment 3: Diversity (revised — scoring artifact removed)

| Condition | S1 Score | C1 Score | Overall | Tokens | Rounds |
|-----------|----------|----------|---------|--------|--------|
| Homogeneous | 0.733 | 0.917 | 0.825 | 62K | 2.2 |
| Diverse | 0.633 | 0.972 | 0.803 | 28K | 1.3 |

**IMPORTANT REVISION:** The original pilot results showed homogeneous dramatically outperforming diverse (0.742 vs 0.567). After fixing the C1 chain scoring artifact (Observation 7), the gap nearly vanishes: **0.825 vs 0.803**. The original "finding" was almost entirely a scoring bug.

With corrected scores, the diverse team actually **outperforms homogeneous on the complex task** (C1: 0.972 vs 0.917) while underperforming on the simple task (S1: 0.633 vs 0.733). This is exactly the **diversity-complexity matching** pattern predicted by the I/O psychology literature: diverse teams add value on complex tasks requiring broad coverage, but create coordination friction on simple tasks where a unified approach is more efficient.

The diverse team also converges faster (1.3 vs 2.2 rounds) and uses far fewer tokens (28K vs 62K). Two possible explanations:
1. **Mistral's instruction-tuning** produces more focused, decisive analysis that enables faster convergence
2. **Cross-model diversity** naturally covers more ground in fewer rounds because the models attend to different input features (Observation 3)

Both could be operating simultaneously. The token efficiency of the diverse team is striking — comparable quality at less than half the cost.

### Cross-Experiment Observations

1. **Shared state (blackboard architecture) is the clearest win.** The strongest and most consistent effect across all data. Maps to established findings in both I/O psychology (shared mental models) and multi-agent systems (blackboard architecture).

2. **Process loss appears in efficiency, not accuracy.** More agents cost more but don't clearly improve quality. Team_2 is arguably the best cost-performance point, which aligns with the human finding that pairs are often optimal.

3. **Diversity-complexity matching may hold.** After scoring fixes, diverse teams show a crossover pattern: worse on simple, better on complex. This needs more data but is directionally consistent with the I/O psychology prediction.

4. **Deliberation correlates with performance** but the causal direction is unclear. Shared_state (best scores) has the most rounds. Diverse teams (fewer rounds) score comparably. Deliberation may be beneficial when driven by shared context but not when it's just more rounds of independent work.

5. **C1 has a ceiling problem.** Vulnerability detection is too easy (always 1.0). Chain validity differentiates somewhat (0.67-1.0) but has limited range. Complex tasks may need to be harder for the full experiments. S2-S4 and C2-C4 need pilot validation.

---

## Model Considerations

### Would a Bigger Model Help?

Likely yes, for the deliberation problem specifically. Larger models tend to:
- Follow complex instructions more reliably (the "don't conclude immediately" instruction was ignored by the 3B-active MoE model)
- Exhibit more nuanced reasoning about when a task is truly "done"
- Better model the state of a conversation and what information is still missing

However, the compute cost scales significantly. A 70B model as the primary agent (instead of just the scorer) would increase per-run time by roughly 5-10x, making full experiments infeasible on local hardware.

**Middle ground:** Test with the Qwen3.5-27B-MLX (dense, not MoE) or Qwen3-30B-A3B-MLX already loaded in LM Studio. Dense models may follow multi-turn instructions better than MoE models where only 3B parameters are active per token.

### What About Instruct Models?

This is a critical point. The Qwen3.5-35B-A3B is a base/chat model, not specifically instruction-tuned for agentic workflows. Key differences:

- **Base/chat models** are trained to produce helpful, complete responses — they're optimized to answer fully in one turn. This explains the single-round behavior: the model is doing exactly what it was trained to do (give a complete answer).
- **Instruction-tuned models** (especially those tuned for tool use or agentic workflows) may be more comfortable with partial responses, explicit "I need more information" outputs, and multi-turn planning.
- **Mistral Small 3.2 24B Instruct** (our diverse model) is explicitly instruction-tuned and may behave differently in multi-round scenarios. Exp 3 data will reveal this.

The instruct vs. base distinction may be more important than model size for the deliberation behavior. A smaller instruct model that naturally produces "I need to check with the other analyst before concluding" could outperform a larger base model that always tries to give a complete answer.

**Relevant research:**
- Ouyang, L., et al. (2022). "Training language models to follow instructions with human feedback." *NeurIPS.* — RLHF training that produces the "complete answer" behavior. Models are rewarded for comprehensive, self-contained responses.
- Yao, S., et al. (2023). "ReAct: Synergizing Reasoning and Acting in Language Models." — Shows that models can learn to interleave reasoning and action, but require specific prompting or training.
- Shinn, N., et al. (2023). "Reflexion: Language Agents with Verbal Reinforcement Learning." — Demonstrates that LLM agents can learn to self-reflect and iterate, but require explicit reflection prompts.
