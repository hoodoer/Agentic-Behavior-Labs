from abl.models import AgentResponse, CompletionResult, TokenUsage


class Agent:
    def __init__(self, role: str, model_id: str, system_prompt: str, client):
        self.role = role
        self.model_id = model_id
        self.system_prompt = system_prompt
        self.client = client
        self.message_history: list[dict] = []
        self.token_usage = TokenUsage()

    def act(self, user_message: str) -> AgentResponse:
        self.message_history.append({"role": "user", "content": user_message})
        result: CompletionResult = self.client.complete(
            model_id=self.model_id,
            system_prompt=self.system_prompt,
            messages=list(self.message_history),
        )
        self.message_history.append({"role": "assistant", "content": result.text})
        self.token_usage.add(result)
        return AgentResponse(text=result.text, tokens=result)

    def reset(self) -> None:
        self.message_history.clear()
        self.token_usage = TokenUsage()
