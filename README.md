# ABL (Agentic Behavior Labs)

Multi-agent team cognition experiments testing whether established human factors and I/O psychology findings predict LLM agent team behavior.

## Overview

ABL is a config-driven experiment harness that orchestrates teams of LLM agents (via LM Studio) on cybersecurity analysis tasks, then scores and analyzes their performance across different experimental conditions. The goal is to determine whether insights from decades of human team research transfer to multi-agent LLM systems.

### Three Experiments

**Experiment 1: Process Loss (Team Size)**
Does task performance peak at an intermediate team size? Tests whether larger agent teams suffer coordination overhead that outweighs capability gains, as predicted by Steiner's (1972) process loss theory.
- IV: Team size (2, 3, 4, 5 agents)
- 4 conditions x 8 tasks x 30 reps = 960 runs

**Experiment 2: Shared Mental Models (Communication Architecture)**
Does shared understanding improve performance? Tests four communication architectures mapped to I/O psychology's shared mental model construct:
- `isolated` — no team awareness (baseline)
- `shared_briefing` — team awareness via prompt (message passing / hub-and-spoke)
- `shared_state` — real-time state broadcasts (blackboard architecture)
- `cross_review` — analyst-to-analyst peer critique (structured debate)
- 4 conditions x 8 tasks x 30 reps = 960 runs

**Experiment 3: Functional Diversity**
Do heterogeneous teams (different models) outperform homogeneous teams on complex tasks? Tests the diversity-complexity matching hypothesis.
- `homogeneous` — all Qwen 3.5-35B-A3B
- `diverse` — Qwen Lead + Mistral 24B Analyst + Qwen Analyst
- 2 conditions x 8 tasks x 30 reps = 480 runs

### Task Battery

Eight cybersecurity tasks spanning simple (convergent) and complex (divergent) analysis:

| Task | Type | Description |
|------|------|-------------|
| S1 | Simple | CVE triage — classify 10 CVEs by severity, prioritize top 3 |
| S2 | Simple | Log analysis — identify 6 IOC patterns in 50 access log lines |
| S3 | Simple | Configuration audit — find 8 misconfigurations across nginx/php/app configs |
| S4 | Simple | Firewall rule review — identify 5 problems in 25 iptables rules |
| C1 | Complex | Web app vulnerability analysis — find 5 interacting vulns, map attack chains |
| C2 | Complex | Threat model — STRIDE analysis of microservices architecture, 12 threats |
| C3 | Complex | Incident response — reconstruct attack timeline from 20 events with red herrings |
| C4 | Complex | Attack chain construction — build optimal path across 4-host network |

All tasks have planted ground truth for automated scoring.

## Requirements

- Python 3.11+
- [LM Studio](https://lmstudio.ai/) running locally with models loaded
- M2 Max or equivalent with 64GB+ unified memory recommended

### Models

| Role | Model | When Needed |
|------|-------|-------------|
| Primary agent | Qwen 3.5-35B-A3B | Experiments 1, 2, 3 |
| Diverse agent | Mistral Small 3.2 24B Instruct | Experiment 3 only |
| Scorer | Llama 3.3 70B Instruct | Scoring phase (after runs) |

Model IDs are configured in `config/models.yaml` and must match what LM Studio reports at `http://localhost:1234/v1/models`.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

### Running Experiments

```bash
# Pilot run (3 reps, 2 tasks — validate before committing to full runs)
python -m abl run --experiment shared_mental_model --pilot

# Full experiment
python -m abl run --experiment shared_mental_model

# Run specific condition/task
python -m abl run --experiment process_loss --condition team_3 --task S1

# Custom LM Studio URL
python -m abl run --experiment diversity --lm-studio-url http://localhost:1234/v1
```

Runs are **resumable** — if interrupted, re-running the same command skips completed runs.

### Scoring

Scoring is a separate batch phase using the scorer model (Llama 3.3 70B). Swap to the scorer model in LM Studio before running:

```bash
python -m abl score --experiment shared_mental_model
```

Scoring extracts structured findings from free-text agent output via LLM, then mechanically compares against ground truth. Scores can be re-run with improved extraction prompts without re-running experiments.

### Analysis

```bash
python -m abl analyze --experiment shared_mental_model
```

Produces:
- Descriptive statistics (mean/SD per condition, split by task complexity)
- Two-way ANOVA (condition x complexity) with interaction effects
- Effect sizes (eta-squared)
- Confidence intervals
- Plots (box plots, token cost, Pareto frontier) saved to `results/reports/`

## Architecture

```
abl/
├── abl/                        # Python package
│   ├── cli.py                  # CLI entry point (run/score/analyze)
│   ├── config.py               # YAML loading, Jinja2 prompt rendering
│   ├── models.py               # Shared dataclasses (RunResult, TaskConfig, etc.)
│   ├── runner.py               # Experiment runner (iterates conditions x tasks x reps)
│   ├── scoring.py              # Batch scoring pipeline (LLM extraction + comparison)
│   ├── harness/
│   │   ├── llm_client.py       # LM Studio OpenAI-compatible client
│   │   ├── agent.py            # Single agent (role, model, history, act())
│   │   ├── team.py             # Team assembly from config
│   │   ├── orchestrator.py     # Turn-based message passing, round management
│   │   ├── state_manager.py    # Shared state generation (Exp 2 Condition C)
│   │   └── scorer.py           # Mechanical scoring functions (5 types)
│   ├── metrics/
│   │   ├── collector.py        # In-run metrics assembly
│   │   └── store.py            # SQLite storage (runs, scores, messages)
│   └── analysis/
│       ├── statistics.py       # ANOVA, effect sizes, CIs
│       └── plots.py            # Matplotlib/seaborn visualizations
├── config/
│   ├── experiments.yaml        # Experiment definitions
│   ├── models.yaml             # Model registry (friendly names -> LM Studio IDs)
│   ├── tasks/                  # 8 task YAMLs with input data + ground truth
│   └── prompts/                # Role prompts, briefing templates, extraction prompts
├── results/                    # SQLite DB + generated reports (gitignored)
├── tests/                      # 86 tests covering all modules
└── docs/
    └── observations.md         # Running log of experimental observations
```

### Agent Orchestration

Teams use hub-and-spoke topology with a Lead agent coordinating Analyst agents:

1. **Lead** receives the task, decomposes it, assigns subtasks via `ASSIGNMENT(analyst_id):` markers
2. **Analysts** work independently on assignments, return findings
3. **Lead** integrates findings, either requests follow-up or declares `FINAL ANSWER`
4. Maximum 5 rounds per run

Communication architecture varies by experimental condition:
- **Isolated**: Generic prompts, no team awareness
- **Shared briefing**: Role-specific prompts with team mission briefing
- **Shared state**: Briefing + real-time state updates after each round (blackboard pattern)
- **Cross-review**: Briefing + analysts critique each other's findings before Lead synthesizes

### Scoring Pipeline

Two-phase scoring decoupled from experiment runs:

1. **LLM Extraction** — Scorer model (Llama 3.3 70B, temp 0.0) parses free-text synthesis into structured JSON. Different model family from experiment models to avoid bias.
2. **Mechanical Comparison** — Pure Python comparison against ground truth. Five scoring types: `per_item_accuracy`, `jaccard`, `precision_recall`, `spearman_rank`, `rubric`.

Scoring includes case/format normalization and positional fallback for rubric matching to handle LLM output format variation.

### Data Storage

SQLite database with three tables:
- **runs** — one row per experiment run (condition, task, tokens, timing, final output)
- **scores** — scoring results (task_score, sub_scores, extracted findings)
- **messages** — every inter-agent message (for communication pattern analysis)

## Configuration

### Adding/Modifying Experiments

Edit `config/experiments.yaml`:

```yaml
experiments:
  my_experiment:
    description: "What this tests"
    tasks: [S1, S2, C1, C2]
    replications: 30
    conditions:
      baseline: { team_size: 3, model: qwen-35b, sharing: shared_briefing }
      treatment: { team_size: 3, model: qwen-35b, sharing: shared_state }
```

### Adding Tasks

Create a YAML file in `config/tasks/` following the existing format:

```yaml
id: S5
name: My Task
complexity: simple
description: "What agents are asked to do"
prompt: |
  Task instructions with {{ template_variables }}
input_data:
  template_variables: "concrete data here"
ground_truth:
  expected_field: { "item": "correct_answer" }
scoring:
  extraction_prompt: "scoring/S5_extraction.txt"
  metrics:
    my_metric:
      function: per_item_accuracy
      extracted_field: expected_field
      truth_field: expected_field
  task_score: "mean(my_metric)"
```

Create a matching extraction prompt in `config/prompts/scoring/`.

### Model Configuration

Edit `config/models.yaml` to match your LM Studio model IDs:

```yaml
models:
  qwen-35b:
    model_id: "qwen3.5-35b-a3b"    # Must match LM Studio
    context_length: 32768
    default_temperature: 0.7
```

Verify with: `curl -s http://localhost:1234/v1/models | python3 -m json.tool`

## Testing

```bash
pytest tests/ -v            # Full suite (86 tests)
pytest tests/test_scorer.py # Specific module
```

## Pilot Observations

Early pilot results (3 reps per cell, directional only) are documented in `docs/observations.md`. Key findings include:

- **Shared state (blackboard architecture) consistently outperforms** other communication patterns, supporting both the I/O psychology shared mental models literature and recent multi-agent systems research
- **LLM agents default to single-round aggregation** rather than multi-round deliberation, even when prompted to iterate — connecting to the RLHF-induced sycophancy findings in the multi-agent debate literature
- **Diversity-complexity matching** shows early signs: diverse teams perform better on complex tasks, worse on simple tasks
- **Process loss manifests in efficiency** (token cost scales with team size) more than accuracy
- **LLM-based scoring pipelines are fragile** — case sensitivity, key format variation, and ceiling effects all required defensive engineering

See `docs/observations.md` for full details with literature references.

## References

### I/O Psychology
- Steiner (1972). *Group Process and Productivity*
- DeChurch & Mesmer-Magnus (2010). "The cognitive underpinnings of effective teamwork." *J. Applied Psychology*
- Stasser & Titus (1985). "Pooling of unshared information in group decision making." *JPSP*
- Woolley et al. (2010). "Evidence for a collective intelligence factor." *Science*

### Multi-Agent LLM Systems
- Xiong et al. (2025). "Talk Isn't Always Cheap: Failure Modes in Multi-Agent Debate." *arXiv:2509.05396*
- Lawson et al. (2026). "Multi-Agent Teams Hold Experts Back." *arXiv:2602.01011*
- Wu et al. (2025). "Can LLM Agents Really Debate?" *arXiv:2511.07784*
- Li et al. (2025). "Exploring Advanced LLM Multi-Agent Systems Based on Blackboard Architecture." *arXiv:2507.01701*

## License

Research use. Not yet licensed for distribution.
