import os
import sqlite3
import tempfile

import pytest

from abl.models import CompletionResult


class MockLLMClient:
    """Mock LLM client that returns canned responses."""

    def __init__(self, responses: list[str] | None = None):
        self.responses = responses or ["Mock response"]
        self._call_count = 0
        self.calls: list[dict] = []

    def complete(self, model_id: str, system_prompt: str,
                 messages: list[dict], temperature: float = 0.7) -> CompletionResult:
        self.calls.append({
            "model_id": model_id,
            "system_prompt": system_prompt,
            "messages": messages,
            "temperature": temperature,
        })
        text = self.responses[self._call_count % len(self.responses)]
        self._call_count += 1
        return CompletionResult(
            text=text,
            prompt_tokens=len(system_prompt.split()) * 2,
            completion_tokens=len(text.split()) * 2,
            total_tokens=len(system_prompt.split()) * 2 + len(text.split()) * 2,
        )


@pytest.fixture
def mock_llm():
    return MockLLMClient()


@pytest.fixture
def tmp_db_path():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    yield path
    os.unlink(path)


@pytest.fixture
def sample_models_config():
    return {
        "qwen-35b": {
            "model_id": "qwen3.5-35b-a3b",
            "context_length": 32768,
            "default_temperature": 0.7,
        },
        "mistral-24b": {
            "model_id": "mistral-small-3.2-24b-instruct",
            "context_length": 32768,
            "default_temperature": 0.7,
        },
        "scorer": {
            "model_id": "llama-3.3-70b-instruct",
            "context_length": 16384,
            "default_temperature": 0.0,
        },
    }
