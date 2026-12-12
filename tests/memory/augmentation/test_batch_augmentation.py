import pytest

from memori._config import Config
from memori.memory.augmentation._handler import (
    flush_augmentation,
    handle_augmentation,
)
from memori.memory.augmentation._manager import Manager
from memori.memory.augmentation.augmentations.memori.models import (
    AttributionData,
    AugmentationInputData,
    ConversationMessage,
    EntityData,
    ProcessData,
    SessionData,
)


def _make_payload(config, messages):
    return AugmentationInputData(
        attribution=AttributionData(
            entity=EntityData(id=config.entity_id),
            process=ProcessData(id=config.process_id),
        ),
        messages=messages,
        session=SessionData(id=str(config.session_id)),
    )


def test_batch_mode_accumulates_turns_until_manual_flush(mocker):
    config = Config()
    config.cloud = True
    config.augmentation_mode = "batch"
    config.entity_id = "user-1"
    config.process_id = "process-1"
    config.session_id = "session-1"
    config.cache.conversation_id = 123
    config.thread_pool_executor = mocker.Mock()

    api = mocker.Mock()
    api.post.return_value = 204
    mocker.patch(
        "memori.memory.augmentation._handler.Api",
        return_value=api,
    )

    manager = Manager(config)

    first_turn = _make_payload(
        config,
        [
            ConversationMessage(role="user", content="Hello"),
            ConversationMessage(role="assistant", content="Hi!"),
        ],
    )

    second_turn = _make_payload(
        config,
        [
            ConversationMessage(
                role="user",
                content="I prefer programming in Python.",
            ),
            ConversationMessage(
                role="assistant",
                content="I'll remember that.",
            ),
        ],
    )

    handle_augmentation(
        config=config,
        payload=first_turn,
        kwargs={},
        augmentation_manager=manager,
    )

    handle_augmentation(
        config=config,
        payload=second_turn,
        kwargs={},
        augmentation_manager=manager,
    )

    # Batch mode must not dispatch after individual turns.
    config.thread_pool_executor.submit.assert_not_called()
    api.post.assert_not_called()

    # Both turns should be submitted together.
    assert flush_augmentation(config, manager) == 1

    config.thread_pool_executor.submit.assert_called_once()

    fn, cfg_arg, payload_arg = config.thread_pool_executor.submit.call_args.args
    fn(cfg_arg, payload_arg)

    route, sent, *_ = api.post.call_args.args

    assert route == "cloud/augmentation"

    messages = sent["conversation"]["messages"]
    assert len(messages) == 4
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

    assert messages[2]["content"] == "I prefer programming in Python."

    # A second flush with no new turns should do nothing.
    assert flush_augmentation(config, manager) == 0


def test_batch_mode_does_not_buffer_unattributed_turns(mocker):
    config = Config()
    config.cloud = True
    config.augmentation_mode = "batch"
    config.entity_id = None
    config.process_id = None
    config.session_id = "session-1"
    config.cache.conversation_id = 123
    config.thread_pool_executor = mocker.Mock()

    manager = Manager(config)

    payload = _make_payload(
        config,
        [ConversationMessage(role="user", content="Hello")],
    )

    handle_augmentation(
        config=config,
        payload=payload,
        kwargs={},
        augmentation_manager=manager,
    )

    assert manager.drain_pending_augmentation() == []
    assert flush_augmentation(config, manager) == 0
    config.thread_pool_executor.submit.assert_not_called()


def test_batch_mode_keeps_different_conversations_separate(mocker):
    config = Config()
    config.cloud = True
    config.augmentation_mode = "batch"
    config.entity_id = "user-1"
    config.process_id = "process-1"
    config.session_id = "session-1"
    config.cache.conversation_id = 123
    config.thread_pool_executor = mocker.Mock()

    api = mocker.Mock()
    api.post.return_value = 204
    mocker.patch(
        "memori.memory.augmentation._handler.Api",
        return_value=api,
    )

    manager = Manager(config)

    first_payload = _make_payload(
        config,
        [ConversationMessage(role="user", content="First conversation")],
    )

    handle_augmentation(
        config=config,
        payload=first_payload,
        kwargs={},
        augmentation_manager=manager,
    )

    config.cache.conversation_id = 456

    second_payload = _make_payload(
        config,
        [ConversationMessage(role="user", content="Second conversation")],
    )

    handle_augmentation(
        config=config,
        payload=second_payload,
        kwargs={},
        augmentation_manager=manager,
    )

    assert flush_augmentation(config, manager) == 2
    assert config.thread_pool_executor.submit.call_count == 2

    submitted_messages = []

    for call in config.thread_pool_executor.submit.call_args_list:
        fn, cfg_arg, payload_arg = call.args
        fn(cfg_arg, payload_arg)
        submitted_messages.append(payload_arg["conversation"]["messages"])

    assert len(submitted_messages) == 2
    assert submitted_messages[0][0]["content"] == "First conversation"
    assert submitted_messages[1][0]["content"] == "Second conversation"


def test_batch_mode_restores_batch_when_dispatch_fails(mocker):
    config = Config()
    config.cloud = True
    config.augmentation_mode = "batch"
    config.entity_id = "user-1"
    config.process_id = "process-1"
    config.session_id = "session-1"
    config.cache.conversation_id = 123
    config.thread_pool_executor = mocker.Mock()

    api = mocker.Mock()
    api.post.return_value = 204
    mocker.patch(
        "memori.memory.augmentation._handler.Api",
        return_value=api,
    )

    manager = Manager(config)

    first_payload = _make_payload(
        config,
        [ConversationMessage(role="user", content="First conversation")],
    )

    handle_augmentation(
        config=config,
        payload=first_payload,
        kwargs={},
        augmentation_manager=manager,
    )

    config.cache.conversation_id = 456

    second_payload = _make_payload(
        config,
        [ConversationMessage(role="user", content="Second conversation")],
    )

    handle_augmentation(
        config=config,
        payload=second_payload,
        kwargs={},
        augmentation_manager=manager,
    )

    config.thread_pool_executor.submit.side_effect = [
        None,
        RuntimeError("Dispatch failed"),
    ]

    with pytest.raises(RuntimeError, match="Dispatch failed"):
        flush_augmentation(config, manager)

    # The failed batch must remain available for another flush.
    config.thread_pool_executor.submit.side_effect = None

    assert flush_augmentation(config, manager) == 1
    assert config.thread_pool_executor.submit.call_count == 3

    fn, cfg_arg, payload_arg = config.thread_pool_executor.submit.call_args.args

    fn(cfg_arg, payload_arg)

    messages = payload_arg["conversation"]["messages"]
    assert len(messages) == 1
    assert messages[0]["content"] == "Second conversation"

    assert flush_augmentation(config, manager) == 0
