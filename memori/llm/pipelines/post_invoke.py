import asyncio
from concurrent.futures import ThreadPoolExecutor

_AUGMENTATION_EXECUTOR = ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="memori-aug",
)
import logging
import time
from typing import Any

from memori._logging import truncate
from memori.llm.helpers.serialization import (
    convert_to_json,
    format_kwargs,
    format_response,
    get_response_content,
)
from memori.memory.augmentation.augmentations.memori.models import (
    AttributionData,
    AugmentationInputData,
    ConversationMessage,
    EntityData,
    ProcessData,
    SessionData,
)

logger = logging.getLogger(__name__)


def format_payload(
    invoke,
    client_provider,
    client_title,
    client_version,
    start_time,
    end_time,
    query,
    response,
):
    response_json = convert_to_json(response)

    from memori.memory._conversation_messages import parse_payload_conversation_messages

    payload: dict[str, Any] = {
        "attribution": {
            "entity": {"id": invoke.config.entity_id},
            "process": {"id": invoke.config.process_id},
        },
        "conversation": {
            "client": {
                "provider": client_provider,
                "title": client_title,
                "version": client_version,
            },
            "query": query,
            "response": response_json,
        },
        "meta": {
            "api": {"key": invoke.config.api_key},
            "fnfg": {
                "exc": None,
                "status": "succeeded",
            },
            "sdk": {"client": "python", "version": invoke.config.version},
        },
        "session": {"uuid": str(invoke.config.session_id)},
        "time": {"end": end_time, "start": start_time},
    }

    messages = list(parse_payload_conversation_messages(payload))
    payload["messages"] = messages

    if invoke.config.cloud is True:
        return {
            "attribution": {
                "entity": {"id": invoke.config.entity_id},
                "process": {"id": invoke.config.process_id},
            },
            "messages": messages,
            "session": {"id": str(invoke.config.session_id)},
        }

    return payload


def format_augmentation_input(invoke, payload: dict) -> AugmentationInputData:
    return AugmentationInputData(
        attribution=AttributionData(
            entity=EntityData(id=invoke.config.entity_id),
            process=ProcessData(id=invoke.config.process_id),
        ),
        messages=[
            ConversationMessage(role=message.get("role"), content=message.get("text"))
            for message in payload.get("messages", [])
        ],
        session=SessionData(id=str(invoke.config.session_id)),
    )

def _run_augmentation_safe(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except Exception:
        logger.exception("Background augmentation failed")


def _submit_augmentation_background(
    config,
    payload,
    kwargs,
    augmentation_manager,
    log_content,
) -> None:
    from memori.memory.augmentation._handler import handle_augmentation

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is not None and not loop.is_closed():
        loop.run_in_executor(
            _AUGMENTATION_EXECUTOR,
            lambda: _run_augmentation_safe(
                handle_augmentation,
                config=config,
                payload=payload,
                kwargs=kwargs,
                augmentation_manager=augmentation_manager,
                log_content=log_content,
            ),
        )
        return

    _AUGMENTATION_EXECUTOR.submit(
        _run_augmentation_safe,
        handle_augmentation,
        config=config,
        payload=payload,
        kwargs=kwargs,
        augmentation_manager=augmentation_manager,
        log_content=log_content,
    )
def handle_post_response(invoke, kwargs, start_time, raw_response):
    from memori.memory._manager import Manager as MemoryManager

    if "model" in kwargs:
        invoke.config.llm.version = kwargs["model"]

    payload = format_payload(
        invoke,
        invoke.config.framework.provider,
        invoke.config.llm.provider,
        invoke.config.llm.version,
        start_time,
        time.time(),
        format_kwargs(
            kwargs,
            uses_protobuf=invoke._uses_protobuf,
            framework_provider=invoke.config.framework.provider,
            injected_count=invoke._injected_message_count,
        ),
        format_response(
            get_response_content(raw_response), uses_protobuf=invoke._uses_protobuf
        ),
    )

    conv_id = invoke.config.cache.conversation_id
    msg_count = len(
        payload.get("conversation", {}).get("query", {}).get("messages", [])
    )
    resp_count = len(
        payload.get("conversation", {}).get("response", {}).get("choices", [])
    )
    logger.debug(
        f"Ingesting conversation turn: conversation_id={conv_id}, "
        f"messages_count={msg_count}, responses_count={resp_count}"
    )

    MemoryManager(invoke.config).execute(payload)
    if invoke.config.augmentation is not None:
    from memori.memory.augmentation._handler import handle_augmentation

    aug_input = format_augmentation_input(invoke, payload)
    log_fn = lambda c: logger.debug("Response content: %s", truncate(str(c)))

    if getattr(invoke.config, "async_augmentation", False):
        _submit_augmentation_background(
            config=invoke.config,
            payload=aug_input,
            kwargs=kwargs,
            augmentation_manager=invoke.config.augmentation,
            log_content=log_fn,
        )
    else:
        handle_augmentation(
            config=invoke.config,
            payload=aug_input,
            kwargs=kwargs,
            augmentation_manager=invoke.config.augmentation,
            log_content=log_fn,
        )
