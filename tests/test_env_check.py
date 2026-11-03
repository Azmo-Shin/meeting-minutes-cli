import os

import requests

import env_check


def test_check_diarization_readiness_success_does_not_set_offline_flag(monkeypatch):
    """HF_HUB_OFFLINE은 여기서 켜면 안 된다 — 이 시점엔 화자분리 모델 캐시만 확인됐을 뿐
    Whisper 모델은 아직 확인 전이라, 여기서 켜면 Whisper 모델이 캐시되지 않은 첫 실행에서
    전사(ASR) 단계가 온라인 다운로드를 못 해 깨진다. 오프라인 전환은
    transcribe.transcribe_meeting이 ASR 완료 직후·화자분리 직전에 담당한다."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(env_check.diarization_cache, "ensure_diarization_cache_available",
                         lambda: None)
    result = env_check.EnvCheckResult()

    env_check._check_diarization_readiness(result)

    assert result.ok is True
    assert os.environ.get("HF_HUB_OFFLINE") is None


def test_check_diarization_readiness_failure_fails_result_without_setting_offline(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    def raise_unavailable():
        raise env_check.diarization_cache.DiarizationCacheUnavailable("캐시 없음, 인터넷도 없음")

    monkeypatch.setattr(env_check.diarization_cache, "ensure_diarization_cache_available",
                         raise_unavailable)
    result = env_check.EnvCheckResult()

    env_check._check_diarization_readiness(result)

    assert result.ok is False
    assert "캐시 없음" in result.errors[0]
    assert os.environ.get("HF_HUB_OFFLINE") is None


def test_check_environment_calls_diarization_readiness_for_meeting_mode(monkeypatch):
    called = {"value": False}

    def fake_check_diarization_readiness(result):
        called["value"] = True

    monkeypatch.setattr(env_check, "_check_diarization_readiness", fake_check_diarization_readiness)
    monkeypatch.setenv("HF_TOKEN", "dummy-token-for-test")

    env_check.check_environment("meeting", "some-model")

    assert called["value"] is True


def test_check_environment_skips_diarization_readiness_for_lecture_mode(monkeypatch):
    called = {"value": False}

    def fake_check_diarization_readiness(result):
        called["value"] = True

    monkeypatch.setattr(env_check, "_check_diarization_readiness", fake_check_diarization_readiness)

    env_check.check_environment("lecture", "some-model")

    assert called["value"] is False


def test_check_environment_fails_when_gemma_model_missing(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "qwen3-coder:30b"}]}

    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse())

    result = env_check.check_environment("lecture", "qwen3-coder:30b")

    assert result.ok is False
    assert any("gemma4:31b-mlx" in e for e in result.errors)


def test_check_environment_passes_ollama_check_when_both_models_present(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "qwen3-coder:30b"}, {"name": "gemma4:31b-mlx"}]}

    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse())

    result = env_check.check_environment("lecture", "qwen3-coder:30b")

    assert not any("gemma4:31b-mlx" in e for e in result.errors)
    assert not any("qwen3-coder:30b" in e for e in result.errors)


def test_check_environment_ollama_unreachable_does_not_crash_and_skips_model_checks(monkeypatch):
    def raise_connection_error(*a, **k):
        raise requests.exceptions.ConnectionError("연결 거부됨")

    monkeypatch.setattr(requests, "get", raise_connection_error)

    result = env_check.check_environment("lecture", "qwen3-coder:30b")

    assert result.ok is False
    assert any("연결할 수 없음" in e for e in result.errors)
    assert not any("gemma4:31b-mlx" in e for e in result.errors)
    assert not any("qwen3-coder:30b" in e for e in result.errors)


def test_check_environment_meeting_mode_without_hf_token_fails(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(env_check, "_check_diarization_readiness", lambda result: None)

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": "qwen3-coder:30b"}, {"name": "gemma4:31b-mlx"}]}

    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse())

    result = env_check.check_environment("meeting", "qwen3-coder:30b")

    assert result.ok is False
    assert any("HF_TOKEN" in e for e in result.errors)


def test_check_environment_package_import_native_failure_reported_not_raised(monkeypatch):
    import importlib

    real_import_module = importlib.import_module

    def flaky_import(name, *a, **k):
        if name == "torch":
            raise OSError("dylib load failed")
        return real_import_module(name, *a, **k)

    monkeypatch.setattr(importlib, "import_module", flaky_import)

    result = env_check.check_environment("lecture", "qwen3-coder:30b")

    assert result.ok is False
    assert any("torch" in e for e in result.errors)
