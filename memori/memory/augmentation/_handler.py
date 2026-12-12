r"""
 __  __                           _
|  \/  | ___ _ __ ___   ___  _ __(_)
| |\/| |/ _ \ '_ ` _ \ / _ \| '__| |
| |  | |  __/ | | | | | (_) | |  | |
|_|  |_|\___|_| |_| |_|\___/|_|  |_|
                  perfectam memoriam
                       memorilabs.ai
"""

import logging
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

from memori._exceptions import MemoriApiError
from memori._network import Api, ApiSubdomain
from memori.memory.augmentation.augmentations.memori.models import (
    AugmentationInputData,
)
from memori.memory.augmentation.input import AugmentationInput

logger = logging.getLogger(__name__)

_UNSET = object()


def _resolve_conversation_id(config, conversation_id: Any) -> Any:
    if conversation_id is _UNSET:
        return config.cache.conversation_id
    return conversation_id


def _build_meta(config) -> dict[str, object]:
    sdk = {
        "lang": "python",
        "version": getattr(config, "version", None),
    }

    framework = getattr(getattr(config, "framework", None), "provider", None)
    framework = {"provider": framework} if framework else None

    llm = {
        "model": {
            "provider": getattr(getattr(config, "llm", None), "provider", None),
            "sdk": {
                "version": getattr(
                    getattr(config, "llm", None), "provider_sdk_version", None
                ),
            },
            "version": getattr(getattr(config, "llm", None), "version", None),
        },
    }

    provider = getattr(getattr(config, "platform", None), "provider", None)
    platform = {"provider": provider} if provider else None

    if config.cloud is True:
        storage = None
    else:
        storage = {
            "cockroachdb": getattr(
                getattr(config, "storage_config", None), "cockroachdb", None
            ),
            "dialect": getattr(
                getattr(config, "storage_config", None), "dialect", None
            ),
        }

    return {
        "attribution": {
            "entity": {"id": config.entity_id},
            "process": {"id": config.process_id},
        },
        "framework": framework,
        "llm": llm,
        "platform": platform,
        "sdk": sdk,
        "storage": storage,
    }


def _post_cloud_augmentation(config, payload: dict) -> None:
    api = Api(config, ApiSubdomain.COLLECTOR)
    attempts = max(1, int(getattr(config, "request_num_backoff", 1) or 1))
    backoff_factor = float(getattr(config, "request_backoff_factor", 1) or 1)

    last_error: Exception | None = None
    last_status: int | None = None

    for attempt in range(attempts):
        try:
            last_status = api.post("cloud/augmentation", payload, status_code=True)
            if 200 <= last_status <= 299:
                return
            last_error = None
        except Exception as e:  # noqa: BLE001
            last_error = e

        if attempt < attempts - 1:
            time.sleep(backoff_factor * (2**attempt))

    if last_error is not None:
        raise last_error

    raise MemoriApiError(
        f"cloud augmentation request failed (status={last_status}) "
        f"after {attempts} attempts"
    )


def _send_cloud_augmentation_background(config, payload: dict) -> None:
    try:
        _post_cloud_augmentation(config, payload)
    except Exception as e:  # noqa: BLE001
        logger.error(
            "cloud augmentation background task failed: %s",
            e,
            exc_info=True,
        )


def _enqueue_python_augmentation(
    config,
    payload: AugmentationInputData,
    augmentation_manager,
    conversation_id: Any = _UNSET,
) -> None:
    conversation_id = _resolve_conversation_id(config, conversation_id)

    augmentation_input = AugmentationInput(
        conversation_id=conversation_id,
        entity_id=payload.attribution.entity.id,
        process_id=payload.attribution.process.id,
        conversation_messages=payload.messages,
    )
    augmentation_manager.enqueue(augmentation_input)


def _submit_rust_augmentation_background(
    config,
    payload: AugmentationInputData,
    augmentation_manager,
    conversation_id: Any = _UNSET,
) -> None:
    conversation_id = _resolve_conversation_id(config, conversation_id)

    rust_core = getattr(config, "rust_core", None)

    if rust_core is None:
        _enqueue_python_augmentation(
            config, payload, augmentation_manager, conversation_id
        )
        return

    try:
        rust_core.submit_augmentation(
            entity_id=payload.attribution.entity.id,
            process_id=payload.attribution.process.id,
            conversation_id=conversation_id,
            conversation_messages=[m.to_dict() for m in payload.messages],
            llm_provider=getattr(getattr(config, "llm", None), "provider", None),
            llm_model=getattr(getattr(config, "llm", None), "version", None),
            llm_provider_sdk_version=getattr(
                getattr(config, "llm", None), "provider_sdk_version", None
            ),
            framework=getattr(getattr(config, "framework", None), "provider", None),
            platform_provider=getattr(
                getattr(config, "platform", None), "provider", None
            ),
            storage_dialect=getattr(
                getattr(config, "storage_config", None), "dialect", None
            ),
            storage_cockroachdb=bool(
                getattr(
                    getattr(config, "storage_config", None),
                    "cockroachdb",
                    False,
                )
            ),
            sdk_version=getattr(config, "version", None),
        )
    except Exception as e:  # noqa: BLE001
        logger.error("Rust augmentation failed: %s", e)
        raise


def handle_augmentation(
    *,
    config,
    payload: AugmentationInputData,
    kwargs: dict,
    augmentation_manager: Any,
    log_content: Callable[[str], None] | None = None,
    _from_batch: bool = False,
    _conversation_id: Any = _UNSET,
) -> None:
    conversation_id = _resolve_conversation_id(config, _conversation_id)

    entity_id = payload.attribution.entity.id
    process_id = payload.attribution.process.id

    if not entity_id and not process_id:
        return

    if not _from_batch and getattr(config, "augmentation_mode", "immediate") == "batch":
        if augmentation_manager is None:
            raise RuntimeError("Batch augmentation requires an augmentation manager")

        augmentation_manager.add_pending_augmentation(payload, conversation_id)
        logger.debug("AA buffered - waiting for batch extraction")
        return

    payload_dict = asdict(payload)

    if config.cloud is True:
        meta = _build_meta(config)
        meta["attribution"] = payload_dict["attribution"]

        aug_payload = {
            "conversation": {
                "messages": payload_dict["messages"],
                "summary": None,
            },
            "meta": meta,
            "session": {"id": payload.session.id},
        }

        executor = getattr(config, "thread_pool_executor", None)

        if executor is not None:
            executor.submit(
                _send_cloud_augmentation_background,
                config,
                aug_payload,
            )
        else:
            _send_cloud_augmentation_background(config, aug_payload)

        return

    rust_core = getattr(config, "rust_core", None)

    if rust_core is not None:
        executor = getattr(config, "thread_pool_executor", None)

        if executor is not None:
            if _from_batch:
                executor.submit(
                    _submit_rust_augmentation_background,
                    config,
                    payload,
                    augmentation_manager,
                    conversation_id,
                )
            else:
                executor.submit(
                    _submit_rust_augmentation_background,
                    config,
                    payload,
                    augmentation_manager,
                )
        else:
            if _from_batch:
                _submit_rust_augmentation_background(
                    config,
                    payload,
                    augmentation_manager,
                    conversation_id,
                )
            else:
                _submit_rust_augmentation_background(
                    config,
                    payload,
                    augmentation_manager,
                )

        return

    if _from_batch:
        _enqueue_python_augmentation(
            config,
            payload,
            augmentation_manager,
            conversation_id,
        )
    else:
        _enqueue_python_augmentation(
            config,
            payload,
            augmentation_manager,
        )


def flush_augmentation(config, augmentation_manager) -> int:
    """Combine buffered conversation turns and dispatch them for extraction."""
    pending = augmentation_manager.drain_pending_augmentation()

    if not pending:
        return 0

    batches = {}

    for payload, conversation_id in pending:
        key = (
            payload.attribution.entity.id,
            payload.attribution.process.id,
            payload.session.id,
            conversation_id,
        )

        if key not in batches:
            batches[key] = {
                "payload": payload,
                "conversation_id": conversation_id,
                "messages": [],
            }

        batches[key]["messages"].extend(payload.messages)

    prepared_batches = []

    for batch in batches.values():
        original = batch["payload"]

        combined_payload = AugmentationInputData(
            attribution=original.attribution,
            messages=batch["messages"],
            session=original.session,
        )

        prepared_batches.append((combined_payload, batch["conversation_id"]))

    for index, (combined_payload, conversation_id) in enumerate(prepared_batches):
        try:
            handle_augmentation(
                config=config,
                payload=combined_payload,
                kwargs={},
                augmentation_manager=augmentation_manager,
                log_content=None,
                _from_batch=True,
                _conversation_id=conversation_id,
            )
        except Exception:
            # Restore the failed batch and any batches not yet dispatched.
            for remaining_payload, remaining_conversation_id in prepared_batches[
                index:
            ]:
                augmentation_manager.add_pending_augmentation(
                    remaining_payload,
                    remaining_conversation_id,
                )
            raise

    return len(prepared_batches)
