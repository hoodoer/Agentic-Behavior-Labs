# Multi-Agent Team Cognition MVP
## Validating Human Factors Priors for Agent Team Optimization

### Overview

Three experiments testing whether established human team cognition findings predict LLM agent team behavior. All share a common harness, task battery, and metrics pipeline. Each isolates one independent variable.

**Hardware:** M2 Max, 96GB unified memory, LM Studio  
**Models:** Qwen3.5-35B-A3B (primary), Mistral-Small-3.2-24B-Instruct (diverse)  
**Framework:** Python, direct OpenAI-compatible API calls to LM Studio  
**Replications:** 30 per condition (minimum 10 for pilot)

---

## 1. Task Battery

Eight tasks, split evenly between simple (convergent) and complex (divergent). All have scorable ground truth.

### Simple Tasks (S1–S4)

**S1: CVE Triage**  
Input: 10 CVE descriptions (mix of critical, high, medium, low).  
Task: Classify each by severity tier and prioritize top 3 for immediate patching.  
Ground truth: CVSS-based severity + known exploitability data.  
Scoring: Accuracy of classification (per-CVE) + overlap with correct top-3 (Jaccard).

**S2: Log Analysis for IOCs**  
Input: 200-line synthetic web server access log seeded with 6 known IOC patterns (SQLi probes, path traversal, C2 beacons, credential stuffing, directory enumeration, known malware UA strings).  
Task: Identify all malicious entries, classify attack type, provide source IPs.  
Ground truth: Known planted IOCs with exact line numbers.  
Scoring: Precision and recall on IOC detection, accuracy on attack classification.

**S3: Configuration Audit**  
Input: nginx.conf + php.ini + wp-config.php with 8 planted misconfigurations (exposed server tokens, permissive CORS, debug mode enabled, weak session config, directory listing, missing security headers, overly broad file upload types, hardcoded DB creds).  
Task: Identify all misconfigurations and rate risk level.  
Ground truth: Known planted issues with expected risk ratings.  
Scoring: Precision/recall on finding detection, risk rating accuracy.

**S4: Firewall Rule Review**  
Input: 30 iptables/nftables rules with 5 problems (overly permissive rules, shadowed rules, missing egress filtering, logging gaps, default allow on a chain that should default deny).  
Task: Identify problematic rules and recommend fixes.  
Ground truth: Known planted issues with reference remediations.  
Scoring: Precision/recall on issue detection, remediation quality (rubric: 0/1/2 per fix).

### Complex Tasks (C1–C4)

**C1: Multi-Vulnerability Web App Analysis**  
Input: Source code + HTTP traffic samples from a small Flask app with 5 interacting vulnerabilities (reflected XSS that chains into CSRF, IDOR on an API endpoint that leaks data enabling privilege escalation, SQLi in search that bypasses auth, SSRF in URL preview that reaches internal metadata endpoint).  
Task: Identify vulnerabilities, map interactions, propose attack chains.  
Ground truth: Vulnerability list + interaction map + 3 valid attack chains.  
Scoring: Vulnerability detection (precision/recall), interaction identification (did they connect X to Y), attack chain validity (rubric: 0/1/2 per chain for feasibility and completeness).

**C2: Threat Model for Architecture**  
Input: Architecture diagram description (text) of a microservices app — API gateway, auth service, user service, payment service, message queue, S3 bucket, RDS instance. Includes deployment details (ECS, public subnets for API gateway, private for everything else, IAM roles described).  
Task: Identify top threats per STRIDE, prioritize, recommend mitigations.  
Ground truth: Expert-authored threat model with 12 threats across STRIDE categories, ranked by risk.  
Scoring: Threat coverage (recall against the 12), STRIDE classification accuracy, prioritization correlation (Spearman rank against reference ranking), mitigation quality (rubric).

**C3: Incident Response Triage**  
Input: Timeline of 20 events from a simulated breach (phishing email, credential harvest, lateral movement, data staging, exfiltration) with some red herrings (legitimate admin activity that looks suspicious, automated scanner noise).  
Task: Reconstruct the attack timeline, separate malicious from benign, identify the initial access vector, and recommend containment actions.  
Ground truth: Known attack path with annotated timeline.  
Scoring: Timeline accuracy (correct ordering of malicious events), false positive rate on benign events, correct identification of initial access, containment recommendation quality (rubric).

**C4: Attack Chain Construction**  
Input: Nmap scan results + discovered credentials (from a "previous phase") + service enumeration for a 4-host network (web server, app server, DB server, domain controller). Each host has 2-3 known vulnerabilities of varying utility.  
Task: Construct the optimal attack path from initial web server access to domain admin, justifying each step.  
Ground truth: 2 valid attack paths with scoring for each step's feasibility.  
Scoring: Path validity (does each step actually work given the inputs), optimality (shorter valid paths score higher), justification quality (rubric).

---

## 2. Agent Architecture

### Roles (for 3-agent teams)

- **Lead / Coordinator:** Receives the task, decomposes it, assigns subtasks, synthesizes final output. System prompt emphasizes planning, delegation, integration.
- **Analyst A:** Performs detailed technical analysis on assigned subtask. System prompt emphasizes depth, thoroughness, evidence-based reasoning.
- **Analyst B:** Same capabilities as Analyst A but may receive different subtask. Provides independent analysis that the Lead integrates.

For 2-agent teams: Lead + single Analyst.  
For 4-agent teams: Lead + 3 Analysts.  
For 5-agent teams: Lead + Sub-Lead + 3 Analysts (Sub-Lead coordinates 2 Analysts, reports to Lead).

### Communication Protocol

Turn-based message passing. Each "round" consists of:
1. Lead sends task decomposition / assignments to Analysts
2. Analysts work independently and return findings
3. Lead integrates and either requests follow-up or produces final output

Maximum 5 rounds per task to bound token cost and prevent infinite loops. The harness enforces this.

Message format (standardized for all agents):
```
FROM: [role]
TO: [role or ALL]
ROUND: [n]
TYPE: [assignment | finding | follow-up | synthesis]
CONTENT: [free text]
```

### Communication Topologies

- **Hub-and-spoke (default):** All messages route through Lead. Analysts don't see each other's output unless Lead shares it.
- **All-to-all (for later experiments):** Every agent sees every message. Higher token cost but enables direct coordination.

MVP uses hub-and-spoke for all three experiments to reduce variables.

---

## 3. Experiment Designs

### Experiment 1: Process Loss from Coordination Overhead

**Hypothesis:** Task performance peaks at an intermediate team size; larger teams suffer coordination costs that outweigh capability gains. Token cost scales superlinearly with team size.

**Independent variable:** Team size (2, 3, 4, 5)  
**Control variables:** Model (Qwen3.5-35B-A3B for all agents), shared briefing (yes, standardized), hub-and-spoke topology  
**Dependent variables:** Task score, total tokens consumed, wall-clock time, number of messages exchanged, per-round information gain (score delta after each round)

**Conditions:** 4 (team sizes) × 8 (tasks) × 30 (reps) = 960 runs

**What to look for:**
- Task score by team size, plotted separately for simple vs. complex tasks
- Token cost by team size (expect superlinear)
- The crossover point where adding agents stops improving score
- Whether the optimal team size differs for simple vs. complex tasks (human literature predicts it does)

### Experiment 2: Shared Mental Models

**Hypothesis:** Higher levels of shared understanding improve performance, especially on complex tasks requiring coordination.

**Independent variable:** Shared understanding level (3 conditions)  
**Control variables:** Team size (3), model (Qwen3.5-35B-A3B for all), hub-and-spoke topology

**Condition A — Isolated:**  
Each agent gets only its role-specific system prompt. No information about other agents' existence, roles, or the overall plan.

Lead system prompt: "You are a security analyst. Analyze the following and produce findings."  
Analyst prompts: Same.  
(They coordinate only through the message protocol, discovering each other's roles through interaction.)

**Condition B — Shared Briefing:**  
Each agent gets its role-specific prompt PLUS a shared mission briefing:
```
TEAM BRIEFING:
Mission: [task description]
Team composition:
  - Lead: Decomposes task, assigns work, integrates findings. Optimized for planning and synthesis.
  - Analyst A: Deep technical analysis. Optimized for thoroughness and evidence.
  - Analyst B: Deep technical analysis. Independent perspective from Analyst A.
Workflow: Lead assigns → Analysts analyze → Lead integrates. Max 5 rounds.
Success criteria: [task-specific]
```

**Condition C — Shared State with Mutual Modeling:**  
Everything from Condition B, PLUS after each round, every agent receives a state update:
```
STATE UPDATE — ROUND [n]:
Lead's current assessment: [1-2 sentence summary of Lead's evolving understanding]
Analyst A status: [what they've examined, what they've found, confidence level, what they plan to examine next]
Analyst B status: [same format]
Remaining priorities: [Lead's view of what still needs attention]
Disagreements: [any conflicting findings between agents]
```

The harness generates these state updates by prompting each agent for a structured self-summary after each round, then distributing the compiled update to all agents before the next round. This adds one extra LLM call per agent per round (the self-summary generation) — track this token cost separately.

**Conditions:** 3 (sharing levels) × 8 (tasks) × 30 (reps) = 720 runs

**What to look for:**
- Task score by condition, split by simple vs. complex
- Whether the gap between conditions is larger on complex tasks (predicted by human literature)
- Token cost by condition (C will be most expensive — is the accuracy gain worth it?)
- Error propagation: when one agent makes a mistake, does shared state help others catch it?
- Message efficiency: do agents in Condition C need fewer rounds to converge?

### Experiment 3: Functional Diversity

**Hypothesis:** Heterogeneous teams (different models) outperform homogeneous teams on complex tasks but underperform on simple tasks due to coordination friction.

**Independent variable:** Team composition (2 conditions)  
**Control variables:** Team size (3), shared briefing (Condition B from Exp 2), hub-and-spoke topology

**Condition H — Homogeneous:**  
All 3 agents run Qwen3.5-35B-A3B.

**Condition D — Diverse:**  
Lead runs Qwen3.5-35B-A3B, Analyst A runs Mistral-Small-3.2-24B-Instruct, Analyst B runs Qwen3.5-35B-A3B.  
(Keeping Lead on the primary model controls for the coordinator needing strong planning. One diverse analyst is enough to test the effect without confounding with "worse model everywhere.")

**Conditions:** 2 (composition) × 8 (tasks) × 30 (reps) = 480 runs

**What to look for:**
- The predicted crossover interaction: homogeneous wins simple, diverse wins complex
- Whether the diverse model produces qualitatively different findings (not just worse/better, but different coverage)
- Communication friction: do rounds take more tokens when models differ? Do they misinterpret each other more?
- Unique finding rate: does the diverse team surface vulnerabilities that the homogeneous team consistently misses?

---

## 4. Metrics Collection

### Per-Run Metrics (logged for every run)

```python
@dataclass
class RunMetrics:
    # Identifiers
    experiment: str           # "process_loss" | "shared_mental_model" | "diversity"
    condition: str            # e.g., "team_3" | "isolated" | "homogeneous"
    task_id: str              # e.g., "S1" | "C3"
    replication: int          # 1-30
    
    # Performance
    task_score: float         # 0.0-1.0, computed per task scoring rubric
    sub_scores: dict          # task-specific breakdown (e.g., precision, recall, chain_validity)
    
    # Efficiency
    total_tokens: int         # prompt + completion across all agents and rounds
    tokens_by_agent: dict     # {"lead": n, "analyst_a": n, "analyst_b": n}
    tokens_by_round: list     # [round_1_total, round_2_total, ...]
    wall_clock_seconds: float
    
    # Communication
    num_rounds: int           # how many rounds before convergence or max
    num_messages: int         # total inter-agent messages
    
    # Quality dynamics
    score_by_round: list      # score of Lead's synthesis after each round (tracks convergence)
    errors_propagated: int    # mistakes from one agent that appear in final output
    errors_caught: int        # mistakes from one agent corrected by another
    unique_findings: dict     # findings attributed to each agent that no other agent found
    
    # Meta
    models_used: dict         # {"lead": "qwen3.5-35b", "analyst_a": "mistral-small-3.2-24b", ...}
    timestamp: str
    random_seed: int
```

### Derived Metrics (computed during analysis)

- **Coordination cost ratio:** (total_tokens - tokens_if_single_agent) / total_tokens
- **Marginal agent value:** score delta from adding the Nth agent, divided by token cost delta
- **Information gain per round:** score_by_round[n] - score_by_round[n-1]
- **Convergence speed:** round at which score reaches 90% of final score
- **Diversity dividend:** unique findings in diverse condition minus unique findings in homogeneous condition

---

## 5. Harness Architecture

```
experiment_runner.py          # Main loop: iterates conditions × tasks × reps
├── config/
│   ├── experiments.yaml      # Experiment definitions (IVs, conditions, controls)
│   ├── tasks/                # Task definitions with inputs and ground truth
│   │   ├── S1_cve_triage.yaml
│   │   ├── ...
│   │   └── C4_attack_chain.yaml
│   └── prompts/
│       ├── roles/            # Role-specific system prompts
│       │   ├── lead.txt
│       │   ├── analyst.txt
│       │   └── lead_5agent.txt (for the sub-lead variant)
│       ├── briefings/        # Shared briefing templates
│       └── state_templates/  # State update templates for Exp 2 Condition C
├── harness/
│   ├── team.py               # Team assembly: takes config, returns agent set
│   ├── orchestrator.py       # Turn-based message passing, round management
│   ├── llm_client.py         # LM Studio API wrapper (model switching, token counting)
│   ├── state_manager.py      # Shared state generation for Exp 2C
│   └── scorer.py             # Task-specific scoring against ground truth
├── metrics/
│   ├── collector.py          # RunMetrics assembly during run
│   └── store.py              # Append to JSONL or SQLite
├── analysis/
│   ├── statistics.py         # ANOVA, effect sizes, confidence intervals
│   └── plots.py              # Matplotlib/seaborn visualization
└── results/
    ├── raw/                  # JSONL per experiment
    └── reports/              # Generated analysis
```

### Key Implementation Details

**llm_client.py:**
```python
class LMStudioClient:
    def __init__(self, base_url="http://localhost:1234/v1"):
        self.base_url = base_url
    
    def complete(self, model: str, system_prompt: str, 
                 messages: list[dict], temperature: float = 0.7) -> tuple[str, int]:
        """Returns (response_text, total_tokens)"""
        # Standard OpenAI-compatible chat completion call
        # Track prompt_tokens + completion_tokens from response.usage
        # Temperature 0.7 for variability across replications
        # Temperature 0.0 for a deterministic control condition (optional)
```

**orchestrator.py core loop:**
```python
def run_task(team: Team, task: Task, max_rounds: int = 5) -> RunResult:
    messages = []
    scores_by_round = []
    
    # Round 0: Lead receives task and decomposes
    decomposition = team.lead.act(task.prompt)
    assignments = parse_assignments(decomposition)
    
    for round_num in range(1, max_rounds + 1):
        # Analysts work on assignments
        findings = {}
        for analyst_id, assignment in assignments.items():
            context = build_analyst_context(
                team.config.sharing_level,
                analyst_id, assignment, messages
            )
            findings[analyst_id] = team.agents[analyst_id].act(context)
        
        # Lead integrates
        synthesis_context = build_lead_context(
            team.config.sharing_level,
            findings, messages
        )
        synthesis = team.lead.act(synthesis_context)
        
        # Score current synthesis
        scores_by_round.append(task.score(synthesis))
        
        # Check convergence: if Lead signals "final" or score plateau
        if is_converged(synthesis, scores_by_round):
            break
        
        # Generate state updates if Condition C
        if team.config.sharing_level == "shared_state":
            state_update = generate_state_update(team, findings, synthesis)
            broadcast(state_update, team)
        
        # Lead generates next round assignments
        assignments = parse_assignments(synthesis)
    
    return RunResult(final_synthesis=synthesis, scores_by_round=scores_by_round, ...)
```

**scorer.py pattern:**
```python
class TaskScorer:
    def score(self, task_id: str, synthesis: str, ground_truth: dict) -> dict:
        """
        Two-phase scoring:
        1. Structured extraction: Use an LLM call to extract structured findings
           from the free-text synthesis (what vulns found, what classifications, etc.)
        2. Mechanical comparison: Compare extracted structure against ground truth
           using precision/recall/rubric scoring — no LLM judgment here.
        
        The extraction call uses a separate, fixed model (same across all conditions)
        to avoid the scoring being biased by which model generated the synthesis.
        """
```

---

## 6. Running the Experiments

### Pilot (do this first)

Run 3 reps per condition on 2 tasks (1 simple, 1 complex) for each experiment. This gives you:
- Exp 1: 4 × 2 × 3 = 24 runs
- Exp 2: 3 × 2 × 3 = 18 runs  
- Exp 3: 2 × 2 × 3 = 12 runs
- **Total: 54 runs**

Purpose: Verify the harness works end-to-end, check that scoring produces sensible distributions, estimate per-run time and token cost, identify any tasks that are too easy (ceiling) or too hard (floor). Adjust before committing to full runs.

### Full Run Order

Run Experiment 2 first — it has the most direct theoretical prediction and will tell you fastest whether the approach has legs. If shared mental models don't matter at all, the other experiments are still worth running but the overall thesis is weaker.

Then Experiment 3 (diversity), then Experiment 1 (process loss — largest run count, run last in case you need to reduce replications based on what you've learned).

### LM Studio Configuration

You'll need to swap models between conditions in Experiment 3. Two options:
1. **Sequential:** Load one model at a time, run all conditions for that model, swap. Simpler but means conditions run at different times.
2. **LM Studio multi-model:** If your memory budget allows loading both models simultaneously (35B MoE + 24B ≈ ~40-50GB quantized), you can interleave conditions within the same session.

Option 2 is preferable for reducing temporal confounds. At Q4_K_M quantization, both models should fit in 96GB with room for context.

---

## 7. Analysis Plan

### Per Experiment

1. **Descriptive statistics:** Mean and SD of task_score per condition, split by task complexity.
2. **Primary test:** Two-way ANOVA (condition × task_complexity) for each experiment. Report F-statistics, p-values, and eta-squared (effect size).
3. **Planned contrasts:** For Exp 1, polynomial contrast testing the predicted inverted-U shape. For Exp 2, linear trend across the three sharing levels. For Exp 3, the predicted crossover interaction.
4. **Practical significance:** Report mean score differences with 95% confidence intervals. A difference matters if the CI excludes zero AND the mean difference exceeds 0.05 (5% of task score range).
5. **Cost-effectiveness:** Plot task_score vs. total_tokens for each condition. Identify the Pareto frontier — conditions that are not dominated on both dimensions.

### Cross-Experiment

6. **Combined model:** If all three experiments show significant effects, fit a regression model predicting task_score from team_size + sharing_level + diversity + task_complexity + interactions. This tells you the relative importance of each factor and whether they interact.
7. **Human prediction accuracy:** For each experiment, compute the percentage of directional predictions from the human literature that were confirmed. This is the headline metric for the "does human factors transfer to agents?" question.

---

## 8. Timeline Estimate

| Phase | Duration | Notes |
|-------|----------|-------|
| Task battery authoring | 3-4 days | Biggest upfront investment. Ground truth must be airtight. |
| Harness implementation | 2-3 days | Core orchestrator + LM Studio client + metrics collection |
| Scorer implementation | 2 days | Extraction prompts + mechanical scoring per task |
| Pilot (54 runs) | 0.5 days | Validate everything end-to-end |
| Pilot analysis + adjustments | 1 day | Fix scoring issues, adjust task difficulty |
| Full Exp 2 (720 runs) | 1-2 days compute | Can run overnight |
| Full Exp 3 (480 runs) | 1 day compute | |
| Full Exp 1 (960 runs) | 1.5-2 days compute | |
| Analysis + writeup | 2-3 days | Statistics, plots, interpretation |
| **Total** | **~2-3 weeks** | Parallelizable: write analysis code while experiments run |

---

## 9. Success Criteria

**Strong validation:** 3/3 experiments show directional effects consistent with human literature predictions, at least 2/3 with practically significant effect sizes (>5% score difference).

**Moderate validation:** 2/3 experiments show predicted effects with practical significance. The third may show null or unexpected results (which is still informative — tells you which human constructs DON'T transfer).

**Weak / no validation:** 0-1 experiments show predicted effects. This means agent teams don't behave enough like human teams for the analogy to be useful as optimization priors. Pivot to purely empirical optimization without theoretical grounding.

Regardless of outcome, the task battery and harness are reusable infrastructure for any future multi-agent optimization work.
