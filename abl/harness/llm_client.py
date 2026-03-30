import time
import logging

from openai import OpenAI

from abl.models import CompletionResult

logger = logging.getLogger(__name__)


class LMStudioClient:
    def __init__(self, base_url: str = "http://localhost:1234/v1",
                 max_retries: int = 5, retry_delay: float = 2.0):
        self.client = OpenAI(base_url=base_url, api_key="lm-studio")
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def complete(self, model_id: str, system_prompt: str,
                 messages: list[dict], temperature: float = 0.7) -> CompletionResult:
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=model_id,
                    messages=full_messages,
                    temperature=temperature,
                )
                return CompletionResult(
                    text=response.choices[0].message.content,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    total_tokens=response.usage.total_tokens,
                )
            except (ConnectionError, OSError) as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    wait = self.retry_delay * (2 ** attempt)
                    logger.warning(f"LLM call failed (attempt {attempt + 1}), retrying in {wait}s: {e}")
                    time.sleep(wait)
        raise ConnectionError(f"LLM call failed after {self.max_retries} attempts: {last_error}")
