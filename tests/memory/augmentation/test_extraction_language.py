r"""
 __  __                           _
|  \/  | ___ _ __ ___   ___  _ __(_)
| |\/| |/ _ \ '_ ` _ \ / _ \ '__| |
| |  | |  __/ | | | | | (_) | |  | |
|_|  |_|\___|_| |_| |_|\___/|_|  |_|
                  perfectam memoriam
                       memorilabs.ai
"""

import pytest

from memori._config import Config
from memori.memory.augmentation._handler import _build_meta, handle_augmentation
from memori.memory.augmentation._language import normalize_language
from memori.memory.augmentation.augmentations.memori.models import (
    AttributionData,
    AugmentationInputData,
    ConversationMessage,
    EntityData,
    ProcessData,
    SessionData,
)


@pytest.fixture
def payload():
    return AugmentationInputData(
        attribution=AttributionData(
            entity=EntityData(id="abc"),
            process=ProcessData(id="def"),
        ),
        messages=[ConversationMessage(role="user", content="hej, jag heter Erik")],
        session=SessionData(id="session-1"),
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("sv", "sv"),
        ("SV", "sv"),
        (" de ", "de"),
        ("Ja", "ja"),
        ("pt", "pt"),
    ],
)
def test_normalize_language_accepts_iso_639_1(raw, expected):
    assert normalize_language(raw) == expected


@pytest.mark.parametrize(
    "raw",
    [None, "", "auto", "AUTO", " auto ", "none", "null", "default"],
)
def test_normalize_language_treats_defaults_as_no_hint(raw):
    assert normalize_language(raw) is None


@pytest.mark.parametrize("raw", ["sve", "s1", "!!", "12", "e", "sv-SE", "s v"])
def test_normalize_language_rejects_invalid_codes(raw):
    with pytest.raises(ValueError):
        normalize_language(raw)


@pytest.mark.parametrize("raw", [5, 5.0, ["sv"], {"lang": "sv"}, b"sv"])
def test_normalize_language_rejects_non_strings(raw):
    with pytest.raises(TypeError):
        normalize_language(raw)


def test_config_reads_env(monkeypatch):
    monkeypatch.setenv("MEMORI_EXTRACTION_LANGUAGE", "sv")
    assert Config().extraction_language == "sv"


def test_config_defaults_to_none(monkeypatch):
    monkeypatch.delenv("MEMORI_EXTRACTION_LANGUAGE", raising=False)
    assert Config().extraction_language is None


def test_meta_omits_extraction_by_default():
    cfg = Config()
    cfg.entity_id = "abc"
    cfg.process_id = "def"
    cfg.extraction_language = None

    assert "extraction" not in _build_meta(cfg)


def test_meta_omits_extraction_for_auto():
    cfg = Config()
    cfg.entity_id = "abc"
    cfg.process_id = "def"
    cfg.extraction_language = "auto"

    assert "extraction" not in _build_meta(cfg)


def test_meta_includes_normalized_extraction_language():
    cfg = Config()
    cfg.entity_id = "abc"
    cfg.process_id = "def"
    cfg.extraction_language = " SV "

    assert _build_meta(cfg)["extraction"] == {"language": "sv"}


def test_cloud_payload_sends_extraction_language(mocker, payload):
    cfg = Config()
    cfg.cloud = True
    cfg.entity_id = "abc"
    cfg.process_id = "def"
    cfg.extraction_language = "sv"
    cfg.thread_pool_executor = mocker.Mock()
    cfg.request_num_backoff = 1

    api = mocker.Mock()
    api.post.return_value = 204
    mocker.patch("memori.memory.augmentation._handler.Api", return_value=api)

    handle_augmentation(
        config=cfg,
        payload=payload,
        kwargs={},
        augmentation_manager=mocker.Mock(),
        log_content=None,
    )

    fn, cfg_arg, payload_arg = cfg.thread_pool_executor.submit.call_args.args
    fn(cfg_arg, payload_arg)

    route, sent = api.post.call_args.args
    assert route == "cloud/augmentation"
    assert sent["meta"]["extraction"] == {"language": "sv"}


def test_cloud_payload_omits_extraction_when_unset(mocker, payload):
    cfg = Config()
    cfg.cloud = True
    cfg.entity_id = "abc"
    cfg.process_id = "def"
    cfg.extraction_language = None
    cfg.thread_pool_executor = mocker.Mock()
    cfg.request_num_backoff = 1

    api = mocker.Mock()
    api.post.return_value = 204
    mocker.patch("memori.memory.augmentation._handler.Api", return_value=api)

    handle_augmentation(
        config=cfg,
        payload=payload,
        kwargs={},
        augmentation_manager=mocker.Mock(),
        log_content=None,
    )

    fn, cfg_arg, payload_arg = cfg.thread_pool_executor.submit.call_args.args
    fn(cfg_arg, payload_arg)

    _, sent = api.post.call_args.args
    assert "extraction" not in sent["meta"]


def test_local_enqueue_forwards_language(mocker, payload):
    cfg = Config()
    cfg.cloud = False
    cfg.entity_id = "abc"
    cfg.process_id = "def"
    cfg.cache.conversation_id = 7
    cfg.extraction_language = "SV"

    aug = mocker.Mock()

    handle_augmentation(
        config=cfg,
        payload=payload,
        kwargs={},
        augmentation_manager=aug,
        log_content=None,
    )

    enqueued = aug.enqueue.call_args.args[0]
    assert enqueued.extraction_language == "sv"


def test_local_enqueue_leaves_language_unset_by_default(mocker, payload):
    cfg = Config()
    cfg.cloud = False
    cfg.entity_id = "abc"
    cfg.process_id = "def"
    cfg.cache.conversation_id = 7
    cfg.extraction_language = None

    aug = mocker.Mock()

    handle_augmentation(
        config=cfg,
        payload=payload,
        kwargs={},
        augmentation_manager=aug,
        log_content=None,
    )

    assert aug.enqueue.call_args.args[0].extraction_language is None
