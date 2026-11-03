import socket

import pytest

import diarization_cache
from diarization_cache import DiarizationCacheUnavailable, ensure_diarization_cache_available


def test_all_cached_does_nothing():
    calls = []
    ensure_diarization_cache_available(
        repos=["a", "b"],
        is_repo_cached=lambda repo: True,
        has_internet=lambda: (_ for _ in ()).throw(AssertionError("인터넷 체크가 호출되면 안 됨")),
        download_repo=lambda repo: calls.append(repo),
    )
    assert calls == []


def test_missing_repo_with_internet_downloads_only_missing():
    cached = {"a"}
    downloaded = []
    ensure_diarization_cache_available(
        repos=["a", "b"],
        is_repo_cached=lambda repo: repo in cached,
        has_internet=lambda: True,
        download_repo=lambda repo: downloaded.append(repo),
    )
    assert downloaded == ["b"]


def test_missing_repo_without_internet_raises():
    with pytest.raises(DiarizationCacheUnavailable):
        ensure_diarization_cache_available(
            repos=["a", "b"],
            is_repo_cached=lambda repo: False,
            has_internet=lambda: False,
            download_repo=lambda repo: None,
        )


def test_error_message_lists_missing_repos():
    with pytest.raises(DiarizationCacheUnavailable, match="pyannote/speaker-diarization-3.1"):
        ensure_diarization_cache_available(
            repos=["pyannote/speaker-diarization-3.1"],
            is_repo_cached=lambda repo: False,
            has_internet=lambda: False,
            download_repo=lambda repo: None,
        )


def test_has_internet_returns_true_when_connection_succeeds(monkeypatch):
    class FakeSocket:
        def close(self):
            pass

    monkeypatch.setattr(socket, "create_connection", lambda *a, **k: FakeSocket())

    assert diarization_cache._has_internet() is True


def test_has_internet_returns_false_on_connection_error(monkeypatch):
    def raise_os_error(*a, **k):
        raise OSError("연결 실패")

    monkeypatch.setattr(socket, "create_connection", raise_os_error)

    assert diarization_cache._has_internet() is False


def test_is_repo_cached_true_when_scan_reports_repo(monkeypatch):
    class FakeRepo:
        repo_id = "pyannote/speaker-diarization-3.1"

    class FakeCacheInfo:
        repos = [FakeRepo()]

    monkeypatch.setattr(
        "huggingface_hub.scan_cache_dir", lambda: FakeCacheInfo()
    )

    assert diarization_cache._is_repo_cached("pyannote/speaker-diarization-3.1") is True


def test_is_repo_cached_false_when_scan_does_not_report_repo(monkeypatch):
    class FakeCacheInfo:
        repos = []

    monkeypatch.setattr(
        "huggingface_hub.scan_cache_dir", lambda: FakeCacheInfo()
    )

    assert diarization_cache._is_repo_cached("pyannote/speaker-diarization-3.1") is False


def test_is_repo_cached_false_when_scan_raises(monkeypatch):
    def raise_scan_error():
        raise RuntimeError("캐시 디렉토리 손상")

    monkeypatch.setattr("huggingface_hub.scan_cache_dir", raise_scan_error)

    assert diarization_cache._is_repo_cached("pyannote/speaker-diarization-3.1") is False


def test_ensure_diarization_cache_available_uses_snapshot_download_by_default(monkeypatch):
    calls = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda repo: calls.append(repo))

    ensure_diarization_cache_available(
        repos=["a"],
        is_repo_cached=lambda repo: False,
        has_internet=lambda: True,
    )

    assert calls == ["a"]


def test_download_failure_raises_diarization_cache_unavailable_with_actionable_message():
    def failing_download(repo):
        raise RuntimeError("401 Unauthorized")

    with pytest.raises(DiarizationCacheUnavailable, match="HF_TOKEN"):
        ensure_diarization_cache_available(
            repos=["pyannote/speaker-diarization-3.1"],
            is_repo_cached=lambda repo: False,
            has_internet=lambda: True,
            download_repo=failing_download,
        )
