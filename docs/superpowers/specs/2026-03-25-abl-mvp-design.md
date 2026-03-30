# ABL MVP Implementation Spec
## Agentic Behavior Labs — Multi-Agent Team Cognition Experiments

### Goal

Build a config-driven experiment harness that runs three experiments testing whether human team cognition findings predict LLM agent team behavior. All experiments share a common harness, task battery, and metrics pipeline. Each isolates one independent variable.

**Hardware:** M2 Max, 96GB unified memory, LM Studio
**Models:** Qwen3.5-35B-A3B (primary), Mistral-Small-3.2-24B-Instruct (diverse), Llama 3.3 70B-Instruct (scorer)
**Framework:** Python, direct OpenAI-compatible API calls to LM Studio via `openai` package

---

## 1. Project Structure

```
abl/
├── abl/                        # Python package
│   ├── __init__.py
│   ├── cli.py                  # Entry point: python -m abl run|score|analyze
│   ├── harness/
│   │   ├── __init__.py
│   │   ├── llm_client.py       # LM Studio OpenAI-compatible client, token tracking
│   │   ├── orchestrator.py     # Turn-based message passing, round management
│   │   ├── team.py             # Team assembly from config -> agent instances
│   │   ├── agent.py            # Single agent: role, model, system prompt, history
│   │   ├── state_manager.py    # Shared state generation (Exp 2, Condition C)
│   │   └── scorer.py           # Two-phase scoring: LLM extraction + mechanical comparison
│   ├── metrics/
│   │   ├── __init__.py
│   │   ├── collector.py        # Assembles RunMetrics during a run
│   │   └── store.py            # Writes to SQLite
│   └── analysis/
│       ├── __init__.py
│       ├── statistics.py       # ANOVA, effect sizes, CIs
│       └── plots.py            # Matplotlib/seaborn visualizations
├── config/
│   ├── experiments.yaml        # Experiment definitions (IVs, conditions, controls)
│   ├── models.yaml             # Model registry (friendly names -> LM Studio model IDs)
│   ├── tasks/                  # One YAML per task (S1-S4, C1-C4)
│   │   ├── S1_cve_triage.yaml
│   │   ├── S2_log_analysis.yaml
│   │   ├── S3_config_audit.yaml
│   │   ├── S4_firewall_review.yaml
│   │   ├── C1_web_app_analysis.yaml
│   │   ├── C2_threat_model.yaml
│   │   ├── C3_incident_response.yaml
│   │   └── C4_attack_chain.yaml
│   └── prompts/
│       ├── roles/
│       │   ├── lead.txt
│       │   ├── analyst.txt
│       │   └── isolated_agent.txt  # Generic prompt for Exp 2 Condition A
│       ├── briefings/
│       │   └── shared_briefing.txt
│       ├── state_templates/
│       │   └── state_update.txt
│       └── scoring/
│           ├── extraction.txt       # Base extraction prompt template
│           ├── S1_extraction.txt    # Per-task extraction prompts
│           ├── S2_extraction.txt
│           ├── S3_extraction.txt
│           ├── S4_extraction.txt
│           ├── C1_extraction.txt
│           ├── C2_extraction.txt
│           ├── C3_extraction.txt
│           └── C4_extraction.txt
├── results/
│   ├── abl_results.db          # SQLite database
│   └── reports/                # Generated plots and analysis
├── pyproject.toml
└── README.md
```

---

## 2. LLM Client

```python
class LMStudioClient:
    def __init__(self, base_url="http://localhost:1234/v1")

    def complete(self, model_id: str, system_prompt: str,
                 messages: list[dict], temperature: float = 0.7) -> CompletionResult
```

- Uses `openai` Python package pointed at localhost
- `CompletionResult` dataclass: `text`, `prompt_tokens`, `completion_tokens`, `total_tokens`
- Retries with exponential backoff on connection errors
- Temperature 0.7 default for replication variability, configurable per experiment

---

## 3. Agent

```python
class Agent:
    role: str              # "lead", "analyst_a", "analyst_b", etc.
    model_id: str          # resolved from models.yaml
    system_prompt: str     # assembled from role template + optional briefing + optional state
    message_history: list  # accumulates across rounds within a single run
    token_usage: TokenUsage  # tracks this agent's prompt + completion tokens

    def act(self, user_message: str) -> AgentResponse:
        # Appends user_message to history, calls LLM, appends response, tracks tokens
```

- Each agent maintains its own conversation history within a run
- History is reset between runs
- The orchestrator controls what goes into each `user_message` based on topology and sharing level

---

## 4. Team Assembly

```python
class Team:
    lead: Agent
    analysts: dict[str, Agent]  # {"analyst_a": Agent, "analyst_b": Agent, ...}
    config: TeamConfig          # sharing_level, topology, max_rounds

    @classmethod
    def from_config(cls, experiment_config, condition, models_registry, prompt_templates) -> Team
```

- 2-agent: lead + 1 analyst
- 3-agent: lead + 2 analysts
- 4-agent: lead + 3 analysts
- 5-agent: lead + 4 analysts (flat hub-and-spoke, simplified from original design's sub-lead variant to reduce orchestrator complexity — the sub-lead hierarchy adds implementation cost but Exp 1 already tests the coordination overhead hypothesis via team size alone)

---

## 5. Orchestrator

```python
def run_task(team: Team, task: Task, collector: MetricsCollector) -> RunResult:
    # Round 0: Lead receives task prompt, produces decomposition with assignments
    # Assignments parsed via ASSIGNMENT(analyst_id): markers in Lead's output
    # Fallback: if parsing fails, send full decomposition to all analysts

    for round in range(1, max_rounds + 1):
        # Fan out: each analyst receives their assignment (hub-and-spoke)
        # Fan in: Lead receives all findings, produces synthesis
        # Check for "FINAL ANSWER" marker in synthesis -> stop

        # If Condition C (shared state):
        #   prompt each agent for structured self-summary (extra LLM call)
        #   compile state update via state_update.txt template
        #   inject into all agents' next context

        # Store Lead's synthesis for this round (for retrospective per-round scoring)
        # Collect per-round metrics via collector

    return RunResult(final_output, messages, per_round_syntheses, token_usage_by_agent, rounds_used)
```

- Hub-and-spoke topology only for MVP: analysts don't see each other's output
- Convergence: Lead signals "FINAL ANSWER" or max_rounds (default 5) hit
- Assignment parse failure logged as metric
- Each round's Lead synthesis is stored in the `messages` table (type `synthesis`), enabling retrospective per-round scoring during the batch scoring phase

---

## 6. Scoring Pipeline

Batch scoring, decoupled from experiment runs.

```
CLI: python -m abl score --experiment process_loss
```

**Phase 1 — LLM Extraction:**
- Scorer model (Llama 3.3 70B at temperature 0.0) extracts structured JSON from free-text synthesis
- Per-task extraction prompts in config/prompts/scoring/
- Different model family from experiment models to avoid scoring bias

**Phase 2 — Mechanical Comparison:**
- Pure Python comparison of extracted JSON against ground truth
- No LLM judgment

**Built-in scoring types:**
- `per_item_accuracy` — exact match per key (S1 classifications, S3 risk ratings)
- `jaccard` — set overlap (S1 top-3, S2 IOC detection)
- `precision_recall` — P/R against known set (S2, S3, S4, C1)
- `spearman_rank` — rank correlation (C2 threat prioritization)
- `rubric` — 0/1/2 per item, normalized (C1 chains, C2 mitigations, C3 containment, C4 path)

**Per-round scoring (retrospective):** The scorer also scores each round's Lead synthesis (stored in the `messages` table as type `synthesis`) to compute `score_by_round`. This enables the derived metrics "information gain per round" and "convergence speed" from the original design. Scoring each round's synthesis adds ~N extra scorer calls per run (where N = rounds used), but since scoring is batch and uses the 70B model separately from experiment models, this is acceptable.

**Advanced scoring metrics:** The scorer also computes per-run analysis metrics by comparing individual agent outputs against each other and against ground truth:
- `errors_propagated`: mistakes from one analyst that appear in the final synthesis (analyst finding contradicts ground truth AND same error appears in Lead's output)
- `errors_caught`: mistakes from one analyst corrected by another or by the Lead (analyst finding contradicts ground truth BUT correct answer appears in final output)
- `unique_findings`: findings attributed to each agent that no other agent surfaced (requires extraction from per-analyst messages, not just the final synthesis)

These metrics are central to Experiment 2's analysis of whether shared state helps agents catch each other's errors.

**Scorer model runs separately from experiment models.** The batch design means the scorer (Llama 3.3 70B) is loaded after experiment runs complete, not alongside them. Full 96GB available for the scorer's context. Scorer context_length set to 16384 to accommodate complex task syntheses wrapped in extraction prompts.

**Re-scorable:** Improve extraction prompts or swap scorer model without re-running experiments.

---

## 7. SQLite Schema

```sql
-- One row per experiment run
runs (
    id              INTEGER PRIMARY KEY,
    experiment      TEXT,
    condition       TEXT,
    task_id         TEXT,
    task_complexity TEXT,
    replication     INTEGER,
    random_seed     INTEGER,
    models_used     TEXT,        -- JSON
    num_rounds      INTEGER,
    num_messages    INTEGER,
    total_tokens    INTEGER,
    tokens_by_agent TEXT,        -- JSON
    tokens_by_round TEXT,        -- JSON list
    wall_clock_seconds REAL,
    final_output    TEXT,
    timestamp       TEXT
)

-- Scoring results (populated by batch scorer)
scores (
    run_id          INTEGER REFERENCES runs(id),
    task_score      REAL,
    sub_scores      TEXT,        -- JSON: task-specific breakdown
    score_by_round  TEXT,        -- JSON list: score after each round's synthesis
    extracted       TEXT,        -- JSON: what the scorer extracted from final output
    errors_propagated INTEGER,  -- analyst errors that appear in final output
    errors_caught   INTEGER,    -- analyst errors corrected by team
    unique_findings TEXT,        -- JSON: {"analyst_a": [...], "analyst_b": [...]}
    scorer_model    TEXT,
    scored_at       TEXT
)

-- Inter-agent messages (debugging + communication analysis)
messages (
    id              INTEGER PRIMARY KEY,
    run_id          INTEGER REFERENCES runs(id),
    round           INTEGER,
    from_role       TEXT,
    to_role         TEXT,
    message_type    TEXT,        -- "assignment" | "finding" | "follow_up" | "synthesis" | "state_update"
    content         TEXT,
    tokens          INTEGER
)
```

Atomic writes: nothing saved for a run until it completes successfully.

**Data flow:** `task.yaml:complexity` -> `runs.task_complexity` (copied at insertion time).

**Resumability:** The runner checks for existing `(experiment, condition, task_id, replication)` tuples in the `runs` table before starting a run, skipping completed ones. A crashed multi-day run resumes where it left off.

**Seed generation:** `seed = hash(experiment + condition + task_id + str(replication)) % 2^32`. Deterministic and reproducible — same inputs always produce the same seed. Passed as the random seed for any stochastic elements.

---

## 8. Task Battery Format

```yaml
id: S1
name: CVE Triage
complexity: simple
description: "Classify 10 CVEs by severity and prioritize top 3 for patching"

prompt: |
  Task prompt with {{ template_variables }}

input_data:
  # Task-specific input content

ground_truth:
  # Known correct answers

scoring:
  extraction_prompt: "scoring/S1_extraction.txt"
  metrics:
    - name: classification_accuracy
      type: per_item_accuracy
      field: classifications
    - name: top_3_jaccard
      type: jaccard
      field: top_3
  task_score: "mean(classification_accuracy, top_3_jaccard)"
```

All 8 tasks (S1-S4 simple, C1-C4 complex) follow this format. Input data and ground truth embedded in the YAML.

---

## 9. Experiment Configuration

```yaml
# config/experiments.yaml
experiments:
  process_loss:
    description: "Team size effect on performance"
    tasks: [S1, S2, S3, S4, C1, C2, C3, C4]
    replications: 30
    conditions:
      team_2: { team_size: 2, model: qwen-35b, sharing: shared_briefing }
      team_3: { team_size: 3, model: qwen-35b, sharing: shared_briefing }
      team_4: { team_size: 4, model: qwen-35b, sharing: shared_briefing }
      team_5: { team_size: 5, model: qwen-35b, sharing: shared_briefing }

  shared_mental_model:
    description: "Effect of shared understanding on performance"
    tasks: [S1, S2, S3, S4, C1, C2, C3, C4]
    replications: 30
    conditions:
      isolated:       { team_size: 3, model: qwen-35b, sharing: isolated }
      shared_briefing: { team_size: 3, model: qwen-35b, sharing: shared_briefing }
      shared_state:   { team_size: 3, model: qwen-35b, sharing: shared_state }

  diversity:
    description: "Homogeneous vs heterogeneous teams"
    tasks: [S1, S2, S3, S4, C1, C2, C3, C4]
    replications: 30
    conditions:
      homogeneous:
        team_size: 3
        sharing: shared_briefing
        models: { lead: qwen-35b, analyst_a: qwen-35b, analyst_b: qwen-35b }
      diverse:
        team_size: 3
        sharing: shared_briefing
        models: { lead: qwen-35b, analyst_a: mistral-24b, analyst_b: qwen-35b }
```

---

## 10. CLI Interface

```
python -m abl run --experiment process_loss [--pilot] [--condition team_3] [--task S1]
python -m abl score --experiment process_loss
python -m abl analyze --experiment process_loss
```

- `--pilot`: 3 reps, 2 tasks (1 simple + 1 complex)
- Optional filters for condition and task to run subsets
- Progress logging to console with estimated time remaining

---

## 11. Analysis Pipeline

```
python -m abl analyze --experiment process_loss
```

Per experiment:
1. Descriptive statistics: mean/SD task_score per condition, split by complexity
2. Two-way ANOVA: condition x task_complexity, F-stats, p-values, eta-squared
3. Planned contrasts: polynomial (Exp1), linear trend (Exp2), crossover interaction (Exp3)
4. Practical significance: mean differences with 95% CIs, threshold 0.05
5. Cost-effectiveness: task_score vs total_tokens, Pareto frontier

Cross-experiment (after all three complete):
6. Combined regression: task_score ~ team_size + sharing_level + diversity + complexity + interactions
7. Human prediction accuracy: % of directional predictions confirmed

Uses `scipy.stats`, `pandas`, `matplotlib`, `seaborn`.

---

## 12. Dependencies

```
openai          # LM Studio API client
pandas          # analysis
scipy           # statistics
matplotlib      # plotting
seaborn         # plotting
pyyaml          # config loading
jinja2          # prompt template rendering
```

No LangChain, no CrewAI, no heavy frameworks.

---

## 13. Model Registry

```yaml
# config/models.yaml
models:
  qwen-35b:
    model_id: "qwen3.5-35b-a3b"
    context_length: 32768
    default_temperature: 0.7
  mistral-24b:
    model_id: "mistral-small-3.2-24b-instruct"
    context_length: 32768
    default_temperature: 0.7
  scorer:
    model_id: "llama-3.3-70b-instruct"
    context_length: 16384
    default_temperature: 0.0
```

Model IDs adjusted to match what's loaded in LM Studio on first run.

---

## 14. Sharing Level Prompt Strategy

The `sharing` field in experiment conditions controls how agent system prompts are assembled:

**`isolated`** (Exp 2, Condition A):
- Uses distinct prompt files: `config/prompts/roles/isolated_agent.txt`
- All agents get the same generic prompt: "You are a security analyst. Analyze the following and produce findings."
- No mention of other agents, team structure, or coordination workflow
- Agents discover each other's existence only through the message protocol

**`shared_briefing`** (Exp 2 Condition B, Exp 1 all conditions, Exp 3 all conditions):
- Uses role-specific prompts (`lead.txt`, `analyst.txt`) PLUS a shared briefing injected via `config/prompts/briefings/shared_briefing.txt`
- Briefing template includes: mission description, team composition with roles, workflow description, success criteria

**`shared_state`** (Exp 2, Condition C):
- Everything from `shared_briefing` PLUS state updates after each round
- State update template (`config/prompts/state_templates/state_update.txt`) compiles:
  - Lead's current assessment (1-2 sentence summary)
  - Each analyst's status: what they examined, findings, confidence level, planned next steps
  - Remaining priorities (Lead's view)
  - Disagreements between agents (any conflicting findings)
- Generated by prompting each agent for a structured self-summary after each round, then compiling via the template and distributing to all agents before the next round
- The self-summary calls are tracked separately as state overhead tokens

---

## 15. Run Order

1. **Pilot** (54 runs, ~2-3 hrs): Validate harness end-to-end, calibrate timing
2. **Exp 2** (720 runs): Most direct theoretical prediction, fastest signal
3. **Exp 3** (480 runs): Diversity effect
4. **Exp 1** (960 runs): Largest, run last

Estimated total compute: ~3-4 days continuous.
