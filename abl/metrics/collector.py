from collections import defaultdict

from abl.models import Message


class MetricsCollector:
    def __init__(self):
        self.messages: list[Message] = []
        self.tokens_by_round: list[int] = []
        self.tokens_by_agent: dict[str, int] = defaultdict(int)
        self.per_round_syntheses: list[str] = []

    def record_message(self, round: int, from_role: str, to_role: str,
                       message_type: str, content: str, tokens: int) -> None:
        self.messages.append(Message(
            round=round, from_role=from_role, to_role=to_role,
            message_type=message_type, content=content, tokens=tokens,
        ))

    def add_round_tokens(self, round_num: int, tokens: int) -> None:
        while len(self.tokens_by_round) < round_num:
            self.tokens_by_round.append(0)
        self.tokens_by_round[round_num - 1] += tokens

    def add_agent_tokens(self, role: str, tokens: int) -> None:
        self.tokens_by_agent[role] += tokens

    def record_synthesis(self, round_num: int, synthesis: str) -> None:
        self.per_round_syntheses.append(synthesis)

    @property
    def total_tokens(self) -> int:
        return sum(self.tokens_by_agent.values())

    @property
    def num_messages(self) -> int:
        return len(self.messages)
