import pytest

from memori._config import Config
from memori.llm.clients import (
    Agno,
    Anthropic,
    Google,
    LangChain,
    OpenAi,
    PydanticAi,
    XAi,
)


@pytest.fixture
def config():
    return Config()


@pytest.fixture
def anthropic_client(config):
    return Anthropic(config)


@pytest.fixture
def google_client(config):
    return Google(config)


@pytest.fixture
def openai_client(config):
    return OpenAi(config)


@pytest.fixture
def pydantic_client(config):
    return PydanticAi(config)


@pytest.fixture
def langchain_client(config):
    return LangChain(config)


@pytest.fixture
def xai_client(config):
    return XAi(config)


@pytest.fixture
def agno_client(config):
    return Agno(config)


def test_anthropic_register_adds_memori_wrappers_sync(anthropic_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.messages.create = mocker.MagicMock()
    mock_client.beta.messages.create = mocker.MagicMock()
    del mock_client._memori_installed

    mocker.patch("asyncio.get_running_loop", side_effect=RuntimeError)

    result = anthropic_client.register(mock_client)

    assert result is anthropic_client
    assert hasattr(mock_client, "_memori_installed")
    assert mock_client._memori_installed is True
    assert hasattr(mock_client, "_messages_create")
    assert hasattr(mock_client.beta, "_messages_create")


def test_anthropic_register_wraps_real_client_and_injects_recall(config, mocker):
    pytest.importorskip("anthropic")

    from anthropic import Anthropic as AnthropicSdk

    config.cloud = False
    config.entity_id = "user-123"
    config.storage = mocker.MagicMock()
    config.storage.driver = mocker.MagicMock()
    config.storage.driver.entity.create.return_value = 1
    config.storage.driver.session.read.return_value = None
    config.storage.driver.session.create.return_value = None
    config.storage.driver.conversation.create.return_value = None
    config.storage.driver.conversation.read_id_by_session_id.return_value = None
    config.storage.driver.conversation.messages.read.return_value = []

    captured_kwargs = {}

    def fake_messages_create(**kwargs):
        captured_kwargs.update(kwargs)
        return mocker.MagicMock(content=[])

    client = AnthropicSdk(api_key="test-key")
    client.messages.create = fake_messages_create
    client.beta.messages.create = fake_messages_create

    recall_mock = mocker.patch(
        "memori.memory.recall.Recall.search_facts",
        return_value=[{"content": "User likes tennis", "similarity": 0.9}],
    )
    mocker.patch("memori.llm.invoke.invoke.handle_post_response")

    anthropic_client = Anthropic(config)
    anthropic_client.register(client)

    client.messages.create(
        model="claude-3-5-haiku-latest",
        max_tokens=16,
        messages=[{"role": "user", "content": "What do I like?"}],
    )

    assert hasattr(client, "_messages_create")
    assert client._messages_create is fake_messages_create
    recall_mock.assert_called_once_with("What do I like?", entity_id=1, cloud=False)
    assert "system" in captured_kwargs
    assert "User likes tennis" in captured_kwargs["system"]


@pytest.mark.asyncio
async def test_anthropic_register_adds_memori_wrappers_async(anthropic_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.messages.create = mocker.MagicMock()
    mock_client.beta.messages.create = mocker.MagicMock()
    del mock_client._memori_installed

    result = anthropic_client.register(mock_client)

    assert result is anthropic_client
    assert hasattr(mock_client, "_memori_installed")
    assert mock_client._memori_installed is True


def test_anthropic_register_skips_if_already_installed(anthropic_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client._memori_installed = True
    original_create = mock_client.messages.create

    result = anthropic_client.register(mock_client)

    assert result is anthropic_client
    assert mock_client.messages.create == original_create


def test_anthropic_register_raises_without_messages_attr(anthropic_client, mocker):
    mock_client = mocker.MagicMock(spec=[])

    with pytest.raises(RuntimeError, match="not instance of Anthropic"):
        anthropic_client.register(mock_client)


def test_google_register_adds_memori_wrappers(google_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.models.generate_content = mocker.MagicMock()
    del mock_client._memori_installed

    result = google_client.register(mock_client)

    assert result is google_client
    assert hasattr(mock_client, "_memori_installed")
    assert mock_client._memori_installed is True
    assert hasattr(mock_client.models, "actual_generate_content")


def test_google_register_wraps_real_google_genai_client_and_injects_recall(
    config, mocker
):
    pytest.importorskip("google.genai")

    from google import genai
    from google.genai.types import Content, Part

    config.cloud = False
    config.entity_id = "user-123"
    config.storage = mocker.MagicMock()
    config.storage.driver = mocker.MagicMock()
    config.storage.driver.entity.create.return_value = 1
    config.storage.driver.session.read.return_value = None
    config.storage.driver.session.create.return_value = None
    config.storage.driver.conversation.create.return_value = None
    config.storage.driver.conversation.read_id_by_session_id.return_value = None
    config.storage.driver.conversation.messages.read.return_value = []

    captured_kwargs = {}

    def fake_generate_content(**kwargs):
        captured_kwargs.update(kwargs)
        return mocker.MagicMock(candidates=[])

    client = genai.Client(api_key="test-key")
    client.models.generate_content = fake_generate_content

    recall_mock = mocker.patch(
        "memori.memory.recall.Recall.search_facts",
        return_value=[{"content": "User likes tennis", "similarity": 0.9}],
    )
    mocker.patch("memori.llm.invoke.invoke.handle_post_response")

    google_client = Google(config)
    google_client.register(client)

    client.models.generate_content(
        model="gemini-2.0-flash",
        contents=[Content(role="user", parts=[Part(text="What do I like?")])],
    )

    assert hasattr(client.models, "actual_generate_content")
    assert client.models.actual_generate_content is fake_generate_content
    recall_mock.assert_called_once_with("What do I like?", entity_id=1, cloud=False)
    assert "config" in captured_kwargs
    assert "system_instruction" in captured_kwargs["config"]
    assert "User likes tennis" in captured_kwargs["config"]["system_instruction"]


@pytest.mark.parametrize("as_dict", [False, True])
def test_google_single_content_with_history(config, google_client, mocker, as_dict):
    genai = pytest.importorskip("google.genai")
    config.cloud = True
    config.entity_id = "user-123"
    recall = mocker.patch(
        "memori.memory.recall.Recall.search_facts",
        return_value={
            "facts": [],
            "messages": [{"role": "assistant", "content": "Hello"}],
        },
    )
    ingest = mocker.patch("memori.memory._manager.Manager.execute")
    content = {"role": "user", "parts": [{"text": "Where next?"}]}
    current = content if as_dict else genai.types.Content(**content)
    with genai.Client(api_key="test-key") as client:
        generate = mocker.patch.object(
            client.models,
            "generate_content",
            return_value=genai.types.GenerateContentResponse(candidates=[]),
        )
        google_client.register(client)
        client.models.generate_content(model="gemini-2.0-flash", contents=current)

    recall.assert_called_once_with("Where next?")
    assert generate.call_args.kwargs["contents"] == [
        {"role": "model", "parts": [{"text": "Hello"}]},
        current,
    ]
    assert ingest.call_args.args[0]["messages"] == [
        {"role": "user", "type": None, "text": "Where next?"}
    ]


def test_google_register_skips_if_already_installed(google_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client._memori_installed = True
    original_generate = mock_client.models.generate_content

    result = google_client.register(mock_client)

    assert result is google_client
    assert mock_client.models.generate_content == original_generate


def test_google_register_raises_without_models_attr(google_client, mocker):
    mock_client = mocker.MagicMock(spec=[])

    with pytest.raises(RuntimeError, match="not instance of genai.Client"):
        google_client.register(mock_client)


def test_openai_register_adds_memori_wrappers_sync(openai_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.chat.completions.create = mocker.MagicMock()
    mock_client.beta.chat.completions.parse = mocker.MagicMock()
    del mock_client._memori_installed

    mocker.patch("asyncio.get_running_loop", side_effect=RuntimeError)

    result = openai_client.register(mock_client)

    assert result is openai_client
    assert hasattr(mock_client, "_memori_installed")
    assert mock_client._memori_installed is True
    assert hasattr(mock_client.chat, "_completions_create")
    assert hasattr(mock_client.beta, "_chat_completions_parse")


def test_openai_register_wraps_real_client_and_injects_recall(config, mocker):
    pytest.importorskip("openai")

    from openai import OpenAI as OpenAISdk

    config.cloud = False
    config.entity_id = "user-123"
    config.storage = mocker.MagicMock()
    config.storage.driver = mocker.MagicMock()
    config.storage.driver.entity.create.return_value = 1
    config.storage.driver.session.read.return_value = None
    config.storage.driver.session.create.return_value = None
    config.storage.driver.conversation.create.return_value = None
    config.storage.driver.conversation.read_id_by_session_id.return_value = None
    config.storage.driver.conversation.messages.read.return_value = []

    captured_kwargs = {}

    def fake_chat_completions_create(**kwargs):
        captured_kwargs.update(kwargs)
        return mocker.MagicMock(choices=[])

    def fake_chat_completions_parse(**kwargs):
        return mocker.MagicMock(choices=[], **kwargs)

    client = OpenAISdk(api_key="test-key")
    client.chat.completions.create = fake_chat_completions_create
    client.beta.chat.completions.parse = fake_chat_completions_parse

    recall_mock = mocker.patch(
        "memori.memory.recall.Recall.search_facts",
        return_value=[{"content": "User likes tennis", "similarity": 0.9}],
    )
    mocker.patch("memori.llm.invoke.invoke.handle_post_response")

    openai_client = OpenAi(config)
    openai_client.register(client)

    client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "What do I like?"}],
    )

    assert hasattr(client.chat, "_completions_create")
    assert client.chat._completions_create is fake_chat_completions_create
    recall_mock.assert_called_once_with("What do I like?", entity_id=1, cloud=False)
    assert "messages" in captured_kwargs
    assert captured_kwargs["messages"][0]["role"] == "system"
    assert "User likes tennis" in captured_kwargs["messages"][0]["content"]


def test_openai_register_with_streaming_sync(openai_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.chat.completions.create = mocker.MagicMock()
    mock_client.beta.chat.completions.parse = mocker.MagicMock()
    del mock_client._memori_installed

    mocker.patch("asyncio.get_running_loop", side_effect=RuntimeError)

    result = openai_client.register(mock_client, stream=True)

    assert result is openai_client
    assert mock_client._memori_installed is True


@pytest.mark.asyncio
async def test_openai_register_adds_memori_wrappers_async(openai_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.chat.completions.create = mocker.MagicMock()
    mock_client.beta.chat.completions.parse = mocker.MagicMock()
    del mock_client._memori_installed

    result = openai_client.register(mock_client)

    assert result is openai_client
    assert mock_client._memori_installed is True


@pytest.mark.asyncio
async def test_openai_register_with_streaming_async(openai_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.chat.completions.create = mocker.MagicMock()
    mock_client.beta.chat.completions.parse = mocker.MagicMock()
    del mock_client._memori_installed

    result = openai_client.register(mock_client, stream=True)

    assert result is openai_client
    assert mock_client._memori_installed is True


def test_openai_register_skips_if_already_installed(openai_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client._memori_installed = True
    original_create = mock_client.chat.completions.create

    result = openai_client.register(mock_client)

    assert result is openai_client
    assert mock_client.chat.completions.create == original_create


def test_openai_register_raises_without_chat_attr(openai_client, mocker):
    mock_client = mocker.MagicMock(spec=[])

    with pytest.raises(RuntimeError, match="not instance of OpenAI"):
        openai_client.register(mock_client)


def test_pydantic_ai_register_adds_memori_wrappers(pydantic_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.chat.completions.create = mocker.MagicMock()
    del mock_client._memori_installed

    result = pydantic_client.register(mock_client)

    assert result is pydantic_client
    assert hasattr(mock_client, "_memori_installed")
    assert mock_client._memori_installed is True
    assert hasattr(mock_client.chat.completions, "actual_chat_completions_create")


def test_pydantic_ai_register_skips_if_already_installed(pydantic_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client._memori_installed = True
    original_create = mock_client.chat.completions.create

    result = pydantic_client.register(mock_client)

    assert result is pydantic_client
    assert mock_client.chat.completions.create == original_create


def test_pydantic_ai_register_raises_without_chat_attr(pydantic_client, mocker):
    mock_client = mocker.MagicMock(spec=[])

    with pytest.raises(RuntimeError, match="not instantiated using PydanticAi"):
        pydantic_client.register(mock_client)


def test_langchain_register_without_any_client_raises(langchain_client):
    with pytest.raises(RuntimeError, match="called without client"):
        langchain_client.register()


def test_langchain_register_chatbedrock(langchain_client, mocker):
    mock_chatbedrock = mocker.MagicMock()
    mock_chatbedrock.client.invoke_model = mocker.MagicMock()
    mock_chatbedrock.client.invoke_model_with_response_stream = mocker.MagicMock()
    del mock_chatbedrock.client._memori_installed

    result = langchain_client.register(chatbedrock=mock_chatbedrock)

    assert result is langchain_client
    assert hasattr(mock_chatbedrock.client, "_memori_installed")
    assert mock_chatbedrock.client._memori_installed is True
    assert hasattr(mock_chatbedrock.client, "_invoke_model")


def test_langchain_register_chatgooglegenai(langchain_client, mocker):
    mock_chatgooglegenai = mocker.MagicMock()
    mock_chatgooglegenai.client.generate_content = mocker.MagicMock()
    mock_chatgooglegenai.async_client = None
    del mock_chatgooglegenai.client._memori_installed

    result = langchain_client.register(chatgooglegenai=mock_chatgooglegenai)

    assert result is langchain_client
    assert hasattr(mock_chatgooglegenai.client, "_memori_installed")
    assert mock_chatgooglegenai.client._memori_installed is True


def test_langchain_register_chatgooglegenai_with_async_client(langchain_client, mocker):
    mock_chatgooglegenai = mocker.MagicMock()
    mock_chatgooglegenai.client.generate_content = mocker.MagicMock()
    mock_chatgooglegenai.async_client.stream_generate_content = mocker.MagicMock()
    del mock_chatgooglegenai.client._memori_installed

    result = langchain_client.register(chatgooglegenai=mock_chatgooglegenai)

    assert result is langchain_client
    assert mock_chatgooglegenai.client._memori_installed is True


def test_langchain_register_chatgooglegenai_new_sdk(langchain_client, mocker):
    """Test LangChain adapter with new google.genai SDK (client.models.generate_content)."""
    mock_chatgooglegenai = mocker.MagicMock()
    # New SDK: client.models.generate_content instead of client.generate_content
    mock_chatgooglegenai.client.models.generate_content = mocker.MagicMock()
    mock_chatgooglegenai.async_client = None
    del mock_chatgooglegenai.client._memori_installed
    # Remove generate_content from client level to simulate new SDK
    del mock_chatgooglegenai.client.generate_content

    result = langchain_client.register(chatgooglegenai=mock_chatgooglegenai)

    assert result is langchain_client
    assert hasattr(mock_chatgooglegenai.client, "_memori_installed")
    assert mock_chatgooglegenai.client._memori_installed is True
    # Verify the models namespace was wrapped
    assert hasattr(mock_chatgooglegenai.client.models, "_generate_content")


def test_langchain_register_chatgooglegenai_new_sdk_with_async(
    langchain_client, mocker
):
    """Test LangChain adapter with new google.genai SDK including async client."""
    mock_chatgooglegenai = mocker.MagicMock()
    # New SDK structure
    mock_chatgooglegenai.client.models.generate_content = mocker.MagicMock()
    mock_chatgooglegenai.client.models.generate_content_stream = mocker.MagicMock()
    mock_chatgooglegenai.async_client.models.generate_content = mocker.MagicMock()
    mock_chatgooglegenai.async_client.models.generate_content_stream = (
        mocker.MagicMock()
    )
    del mock_chatgooglegenai.client._memori_installed
    # Remove generate_content from client level to simulate new SDK
    del mock_chatgooglegenai.client.generate_content

    result = langchain_client.register(chatgooglegenai=mock_chatgooglegenai)

    assert result is langchain_client
    assert mock_chatgooglegenai.client._memori_installed is True
    # Verify both sync and async models were wrapped
    assert hasattr(mock_chatgooglegenai.client.models, "_generate_content")
    assert hasattr(mock_chatgooglegenai.async_client.models, "_generate_content")


def test_langchain_register_chatopenai(langchain_client, mocker):
    mock_chatopenai = mocker.MagicMock()
    mock_chatopenai.http_client = None
    mock_chatopenai.async_http_client = None
    mock_chatopenai.client._client.beta.chat.completions.create = mocker.MagicMock()
    mock_chatopenai.client._client.beta.chat.completions.parse = mocker.MagicMock()
    mock_chatopenai.client._client.chat.completions.create = mocker.MagicMock()
    mock_chatopenai.client._client.chat.completions.parse = mocker.MagicMock()
    del mock_chatopenai.client._client._memori_installed

    mock_chatopenai.async_client._client.beta.chat.completions.create = (
        mocker.MagicMock()
    )
    mock_chatopenai.async_client._client.beta.chat.completions.parse = (
        mocker.MagicMock()
    )
    mock_chatopenai.async_client._client.chat.completions.create = mocker.MagicMock()
    mock_chatopenai.async_client._client.chat.completions.parse = mocker.MagicMock()
    del mock_chatopenai.async_client._client._memori_installed

    result = langchain_client.register(chatopenai=mock_chatopenai)

    assert result is langchain_client
    assert mock_chatopenai.client._client._memori_installed is True
    assert mock_chatopenai.async_client._client._memori_installed is True


def test_langchain_register_chatvertexai(langchain_client, mocker):
    mock_chatvertexai = mocker.MagicMock()
    mock_chatvertexai.prediction_client.generate_content = mocker.MagicMock()
    del mock_chatvertexai.prediction_client._memori_installed

    result = langchain_client.register(chatvertexai=mock_chatvertexai)

    assert result is langchain_client
    assert hasattr(mock_chatvertexai.prediction_client, "_memori_installed")
    assert mock_chatvertexai.prediction_client._memori_installed is True


def test_langchain_register_chatbedrock_raises_without_client_attr(
    langchain_client, mocker
):
    mock_chatbedrock = mocker.MagicMock(spec=[])

    with pytest.raises(RuntimeError, match="not instance of ChatBedrock"):
        langchain_client.register(chatbedrock=mock_chatbedrock)


def test_langchain_register_chatgooglegenai_raises_without_client_attr(
    langchain_client, mocker
):
    mock_chatgooglegenai = mocker.MagicMock(spec=[])

    with pytest.raises(RuntimeError, match="not instance of ChatGoogleGenerativeAI"):
        langchain_client.register(chatgooglegenai=mock_chatgooglegenai)


def test_langchain_register_chatopenai_raises_without_client_attrs(
    langchain_client, mocker
):
    mock_chatopenai = mocker.MagicMock(spec=["client"])

    with pytest.raises(RuntimeError, match="not instance of ChatOpenAI"):
        langchain_client.register(chatopenai=mock_chatopenai)


def test_langchain_register_chatvertexai_raises_without_prediction_client(
    langchain_client, mocker
):
    mock_chatvertexai = mocker.MagicMock(spec=[])

    with pytest.raises(RuntimeError, match="not instance of ChatVertexAI"):
        langchain_client.register(chatvertexai=mock_chatvertexai)


def test_xai_register_adds_memori_wrappers(xai_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.chat.create = mocker.MagicMock()
    del mock_client._memori_installed

    result = xai_client.register(mock_client)

    assert result is xai_client
    assert hasattr(mock_client, "_memori_installed")
    assert mock_client._memori_installed is True
    assert hasattr(mock_client.chat, "_create")


def test_xai_register_skips_if_already_installed(xai_client, mocker):
    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client._memori_installed = True
    original_create = mock_client.chat.create

    result = xai_client.register(mock_client)

    assert result is xai_client
    assert mock_client.chat.create == original_create


def test_xai_register_raises_without_chat_attr(xai_client, mocker):
    mock_client = mocker.MagicMock(spec=[])

    with pytest.raises(RuntimeError, match="not instance of xAI"):
        xai_client.register(mock_client)


def test_agno_register_openai_chat_sync(agno_client, mocker):
    mock_model = mocker.MagicMock()
    type(mock_model).__module__ = "agno.models.openai"

    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.chat.completions.create = mocker.MagicMock()
    mock_client.beta.chat.completions.parse = mocker.MagicMock()
    del mock_client._memori_installed

    mock_model.get_client.return_value = mock_client
    mocker.patch("asyncio.get_running_loop", side_effect=RuntimeError)

    result = agno_client.register(openai_chat=mock_model)

    assert result is agno_client
    assert hasattr(mock_client, "_memori_installed")
    assert mock_client._memori_installed is True
    assert hasattr(mock_client.chat, "_completions_create")
    assert hasattr(mock_client.beta, "_chat_completions_parse")


@pytest.mark.asyncio
async def test_agno_register_openai_chat_async(agno_client, mocker):
    mock_model = mocker.MagicMock()
    type(mock_model).__module__ = "agno.models.openai"

    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.chat.completions.create = mocker.MagicMock()
    mock_client.beta.chat.completions.parse = mocker.MagicMock()
    del mock_client._memori_installed

    mock_model.get_client.return_value = mock_client

    result = agno_client.register(openai_chat=mock_model)

    assert result is agno_client
    assert mock_client._memori_installed is True


def test_agno_register_claude_sync(agno_client, mocker):
    mock_model = mocker.MagicMock()
    type(mock_model).__module__ = "agno.models.anthropic"

    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.messages.create = mocker.MagicMock()
    mock_client.beta.messages.create = mocker.MagicMock()
    del mock_client._memori_installed

    mock_model.get_client.return_value = mock_client
    mocker.patch("asyncio.get_running_loop", side_effect=RuntimeError)

    result = agno_client.register(claude=mock_model)

    assert result is agno_client
    assert hasattr(mock_client, "_memori_installed")
    assert mock_client._memori_installed is True
    assert hasattr(mock_client, "_messages_create")
    assert hasattr(mock_client.beta, "_messages_create")


def test_agno_register_gemini_sync(agno_client, mocker):
    mock_model = mocker.MagicMock()
    type(mock_model).__module__ = "agno.models.google"

    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.models.generate_content = mocker.MagicMock()
    del mock_client._memori_installed
    del mock_client.aio

    mock_model.get_client.return_value = mock_client
    mocker.patch("asyncio.get_running_loop", side_effect=RuntimeError)

    result = agno_client.register(gemini=mock_model)

    assert result is agno_client
    assert hasattr(mock_client, "_memori_installed")
    assert mock_client._memori_installed is True
    assert hasattr(mock_client.models, "actual_generate_content")


@pytest.mark.asyncio
async def test_agno_register_gemini_async(agno_client, mocker):
    mock_model = mocker.MagicMock()
    type(mock_model).__module__ = "agno.models.google"

    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.models.generate_content = mocker.MagicMock()
    del mock_client._memori_installed
    del mock_client.aio

    mock_model.get_client.return_value = mock_client

    result = agno_client.register(gemini=mock_model)

    assert result is agno_client
    assert mock_client._memori_installed is True


def test_agno_register_skips_if_already_installed(agno_client, mocker):
    mock_model = mocker.MagicMock()
    type(mock_model).__module__ = "agno.models.openai"

    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client._memori_installed = True
    original_create = mock_client.chat.completions.create

    mock_model.get_client.return_value = mock_client

    result = agno_client.register(openai_chat=mock_model)

    assert result is agno_client
    assert mock_client.chat.completions.create == original_create


def test_agno_register_raises_without_models(agno_client):
    with pytest.raises(RuntimeError, match="Agno::register called without model"):
        agno_client.register()


def test_agno_register_raises_with_invalid_openai_model(agno_client, mocker):
    mock_model = mocker.MagicMock()
    type(mock_model).__module__ = "invalid.module"

    with pytest.raises(
        RuntimeError, match="not instance of agno.models.openai.OpenAIChat"
    ):
        agno_client.register(openai_chat=mock_model)


def test_agno_register_raises_with_invalid_gemini_model(agno_client, mocker):
    mock_model = mocker.MagicMock()
    type(mock_model).__module__ = "invalid.module"

    with pytest.raises(RuntimeError, match="not instance of agno.models.google.Gemini"):
        agno_client.register(gemini=mock_model)


def test_agno_register_xai_sync(agno_client, mocker):
    mock_model = mocker.MagicMock()
    type(mock_model).__module__ = "agno.models.xai"

    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.chat.completions.create = mocker.MagicMock()
    mock_client.beta.chat.completions.parse = mocker.MagicMock()
    del mock_client._memori_installed

    mock_model.get_client.return_value = mock_client
    mocker.patch("asyncio.get_running_loop", side_effect=RuntimeError)

    result = agno_client.register(xai=mock_model)

    assert result is agno_client
    assert hasattr(mock_client, "_memori_installed")
    assert mock_client._memori_installed is True
    assert hasattr(mock_client.chat, "_completions_create")
    assert hasattr(mock_client.beta, "_chat_completions_parse")


@pytest.mark.asyncio
async def test_agno_register_xai_async(agno_client, mocker):
    mock_model = mocker.MagicMock()
    type(mock_model).__module__ = "agno.models.xai"

    mock_client = mocker.MagicMock()
    mock_client._version = "1.0.0"
    mock_client.chat.completions.create = mocker.MagicMock()
    mock_client.beta.chat.completions.parse = mocker.MagicMock()
    del mock_client._memori_installed

    mock_model.get_client.return_value = mock_client

    result = agno_client.register(xai=mock_model)

    assert result is agno_client
    assert mock_client._memori_installed is True


def test_agno_register_raises_with_invalid_xai_model(agno_client, mocker):
    mock_model = mocker.MagicMock()
    type(mock_model).__module__ = "invalid.module"

    with pytest.raises(RuntimeError, match="not instance of agno.models.xai.xAI"):
        agno_client.register(xai=mock_model)
