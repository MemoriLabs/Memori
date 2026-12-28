from memori.llm.adapters.anthropic._adapter import Adapter


def test_get_formatted_query():
    assert Adapter().get_formatted_query({}) == []
    assert Adapter().get_formatted_query({"conversation": {"query": {}}}) == []

    assert Adapter().get_formatted_query(
        {
            "conversation": {
                "query": {
                    "messages": [
                        {"content": "abc", "role": "user"},
                        {"content": "def", "role": "assistant"},
                    ]
                }
            }
        }
    ) == [{"content": "abc", "role": "user"}, {"content": "def", "role": "assistant"}]


def test_get_formatted_response_unstreamed():
    assert Adapter().get_formatted_response({}) == []
    assert Adapter().get_formatted_query({"conversation": {"response": {}}}) == []

    assert Adapter().get_formatted_response(
        {
            "conversation": {
                "response": {
                    "content": [
                        {"text": "abc", "type": "text"},
                        {"text": "def", "type": "text"},
                    ],
                    "role": "user",
                }
            }
        }
    ) == [
        {"role": "user", "text": "abc", "type": "text"},
        {"role": "user", "text": "def", "type": "text"},
    ]


def test_get_formatted_query_with_injected_messages():
    assert Adapter().get_formatted_query(
        {
            "conversation": {
                "query": {
                    "_memori_injected_count": 2,
                    "messages": [
                        {"content": "injected 1", "role": "user"},
                        {"content": "injected 2", "role": "assistant"},
                        {"content": "new message", "role": "user"},
                        {"content": "new response", "role": "assistant"},
                    ],
                }
            }
        }
    ) == [
        {"content": "new message", "role": "user"},
        {"content": "new response", "role": "assistant"},
    ]


def test_get_formatted_response_streamed():
    assert Adapter().get_formatted_response(
        {
            "conversation": {
                "response": [
                    {
                        "type": "message_start",
                        "message": {"role": "assistant", "content": []},
                    },
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "Hello "},
                    },
                    {
                        "type": "content_block_delta",
                        "delta": {"type": "text_delta", "text": "world"},
                    },
                    {"type": "message_stop"},
                ]
            }
        }
    ) == [{"role": "assistant", "text": "Hello world", "type": "text"}]


def test_get_formatted_response_streamed_without_text():
    assert (
        Adapter().get_formatted_response(
            {"conversation": {"response": [{"type": "message_stop"}]}}
        )
        == []
    )
    assert Adapter().get_formatted_response({"conversation": {"response": []}}) == []


def test_get_formatted_response_without_content():
    assert (
        Adapter().get_formatted_response(
            {"conversation": {"response": {"role": "assistant"}}}
        )
        == []
    )
