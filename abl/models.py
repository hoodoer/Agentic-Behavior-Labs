from dataclasses import dataclass, field
from typing import Any


@dataclass
class CompletionResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, result: CompletionResult) -> None:
        self.prompt_tokens += result.prompt_tokens
        self.completion_tokens += result.completion_tokens


@dataclass
class AgentResponse:
    text: str
    tokens: CompletionResult


@dataclass
class Message:
    round: int
    from_role: str
    to_role: str
    message_type: str
    content: str
    tokens: int


@dataclass
class RunResult:
    experiment: str
    condition: str
    task_id: str
    task_complexity: str
    replication: int
    random_seed: int
    models_used: dict[str, str]
    num_rounds: int
    num_messages: int
    total_tokens: int
    tokens_by_agent: dict[str, int]
    tokens_by_round: list[int]
    wall_clock_seconds: float
    final_output: str
    messages: list[Message]
    per_round_syntheses: list[str]
    timestamp: str


@dataclass
class TaskConfig:
    id: str
    name: str
    complexity: str
    description: str
    prompt: str
    input_data: dict[str, Any]
    ground_truth: dict[str, Any]
    scoring: dict[str, Any]


@dataclass
class ModelConfig:
    name: str
    model_id: str
    context_length: int
    default_temperature: float


@dataclass
class ConditionConfig:
    name: str
    team_size: int
    sharing: str
    models: dict[str, str]


@dataclass
class ExperimentConfig:
    name: str
    description: str
    tasks: list[str]
    replications: int
    conditions: dict[str, ConditionConfig]


@dataclass
class TeamConfig:
    sharing_level: str
    max_rounds: int = 5
