from pathlib import Path

import pytest

from memori.storage.cockroachdb._files import Files


def test_storage_dir_exceptions(monkeypatch):
    monkeypatch.delenv("HOME", raising=False)
    monkeypatch.delenv("MEMORI_HOME", raising=False)

    with pytest.raises(RuntimeError) as e:
        Files().storage_dir()

    assert str(e.value) == "neither MEMORI_HOME nor HOME environment variable is set"


def test_storage_dir_home(monkeypatch):
    monkeypatch.delenv("MEMORI_HOME", raising=False)
    monkeypatch.setenv("HOME", "/abc")
    assert Files().storage_dir() == "/abc/.memori"


def test_storage_dir_memori_home(monkeypatch):
    monkeypatch.setenv("MEMORI_HOME", "/def")
    assert Files().storage_dir() == "/def/.memori"


def test_cluster_dir(monkeypatch):
    monkeypatch.setenv("MEMORI_HOME", "/def")
    assert Files().cluster_dir() == "/def/.memori/cluster"


def test_cluster_id(monkeypatch):
    monkeypatch.setenv("MEMORI_HOME", "/def")
    assert Files().cluster_id() == "/def/.memori/cluster/id"


def test_read_id_no_such_file(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORI_HOME", str(tmp_path))
    assert Files().read_id() is None


def test_write_id(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORI_HOME", str(tmp_path))

    cluster_id = Path(Files().cluster_id())

    Files().write_id("abcdef")

    assert cluster_id.is_file()


def test_write_then_read_id(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORI_HOME", str(tmp_path))

    cluster_id = Path(Files().cluster_id())

    Files().write_id("abcdef")

    assert cluster_id.is_file()
    assert Files().read_id() == "abcdef"


def test_remove_id(monkeypatch, tmp_path):
    monkeypatch.setenv("MEMORI_HOME", str(tmp_path))

    cluster_id = Path(Files().cluster_id())

    Files().write_id("abcdef")
    assert cluster_id.is_file()

    Files().remove_id()
    assert not cluster_id.is_file()
