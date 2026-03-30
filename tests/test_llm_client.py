from unittest.mock import MagicMock, patch

from abl.harness.llm_client import LMStudioClient
from abl.models import CompletionResult


def _mock_openai_response(content="Test response", prompt_tokens=10, completion_tokens=5):
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    response.usage.prompt_tokens = prompt_tokens
    response.usage.completion_tokens = completion_tokens
    response.usage.total_tokens = prompt_tokens + completion_tokens
    return response


@patch("abl.harness.llm_client.OpenAI")
def test_complete_basic(mock_openai_cls):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    mock_client.chat.completions.create.return_value = _mock_openai_response()
    client = LMStudioClient(base_url="http://localhost:1234/v1")
    result = client.complete(model_id="test-model", system_prompt="You are helpful.",
                             messages=[{"role": "user", "content": "Hello"}])
    assert isinstance(result, CompletionResult)
    assert result.text == "Test response"
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5
    assert result.total_tokens == 15


@patch("abl.harness.llm_client.OpenAI")
def test_complete_passes_temperature(mock_openai_cls):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    mock_client.chat.completions.create.return_value = _mock_openai_response()
    client = LMStudioClient()
    client.complete(model_id="test-model", system_prompt="sys",
                    messages=[{"role": "user", "content": "hi"}], temperature=0.0)
    call_kwargs = mock_client.chat.completions.create.call_args[1]
    assert call_kwargs["temperature"] == 0.0


@patch("abl.harness.llm_client.OpenAI")
def test_complete_builds_messages_with_system(mock_openai_cls):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    mock_client.chat.completions.create.return_value = _mock_openai_response()
    client = LMStudioClient()
    client.complete(model_id="model", system_prompt="Be a pirate.",
                    messages=[{"role": "user", "content": "Hello"}])
    call_kwargs = mock_client.chat.completions.create.call_args[1]
    sent_messages = call_kwargs["messages"]
    assert sent_messages[0] == {"role": "system", "content": "Be a pirate."}
    assert sent_messages[1] == {"role": "user", "content": "Hello"}


@patch("abl.harness.llm_client.OpenAI")
def test_retry_on_connection_error(mock_openai_cls):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    mock_client.chat.completions.create.side_effect = [
        ConnectionError("refused"),
        _mock_openai_response(content="retry worked"),
    ]
    client = LMStudioClient(max_retries=3, retry_delay=0.0)
    result = client.complete(model_id="model", system_prompt="sys",
                             messages=[{"role": "user", "content": "hi"}])
    assert result.text == "retry worked"
    assert mock_client.chat.completions.create.call_count == 2
