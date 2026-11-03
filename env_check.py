"""
실행 전 환경/의존성 점검.
- Python 버전, 필수 패키지, ffmpeg, Ollama 서버, (meeting 모드면) HF_TOKEN을 확인
- 문제 있으면 로그로 남기고, 치명적인 것(ffmpeg 없음/Ollama 미실행/모델 없음/토큰 없음)은 실행을 막음
"""

from __future__ import annotations

import importlib
import logging
import os
import shutil
import sys
from dataclasses import dataclass, field

import diarization_cache

logger = logging.getLogger(__name__)

CHAT_MODEL = "gemma4:31b-mlx"


@dataclass
class EnvCheckResult:
    ok: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    def fail(self, msg: str) -> None:
        self.ok = False
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def note(self, msg: str) -> None:
        self.info.append(msg)


def _check_diarization_readiness(result: EnvCheckResult) -> None:
    """화자분리 모델 캐시를 확인한다 (없으면 인터넷 연결 시 다운로드). 캐시가 없고
    인터넷도 안 되면 result.fail()로 기록한다.

    HF_HUB_OFFLINE은 여기서 설정하지 않는다 — 이 시점엔 화자분리 모델 캐시만 확인됐을
    뿐 Whisper 모델은 아직 확인 전이라, 여기서 오프라인 모드를 켜면 Whisper 모델이
    캐시되지 않은 첫 실행에서 전사(ASR) 단계가 다운로드를 못 해 깨진다. 오프라인 전환은
    ASR 완료 직후·화자분리 직전(transcribe.transcribe_meeting)에서 한다."""
    try:
        diarization_cache.ensure_diarization_cache_available()
        result.note("화자분리 모델 캐시 확인됨")
    except diarization_cache.DiarizationCacheUnavailable as e:
        result.fail(str(e))


def check_environment(mode: str, ollama_model: str,
                       ollama_host: str = "http://localhost:11434") -> EnvCheckResult:
    result = EnvCheckResult()

    # Python 버전
    result.note(f"Python {sys.version.split()[0]}")
    if sys.version_info < (3, 9):
        result.fail(f"Python 3.9 이상 필요 (현재 {sys.version.split()[0]})")

    # 필수 패키지
    required_packages = ["whisperx", "mlx_whisper", "torch", "pyannote.audio",
                          "pandas", "requests", "imageio_ffmpeg"]
    for pkg in required_packages:
        try:
            mod = importlib.import_module(pkg)
            version = getattr(mod, "__version__", "?")
            result.note(f"{pkg}: {version}")
        except ImportError:
            result.fail(f"패키지 없음: {pkg} (pip install -r requirements.txt 필요)")
        except Exception as e:
            result.fail(f"패키지 로드 실패: {pkg} ({e})")

    # ffmpeg
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        result.note(f"ffmpeg: {ffmpeg_path}")
    else:
        result.fail("ffmpeg를 PATH에서 찾을 수 없음 (imageio_ffmpeg 바이너리를 ~/.local/bin/ffmpeg로 연결 필요)")

    # MPS (화자분리 가속, 필수는 아니고 있으면 좋음)
    try:
        import torch
        if torch.backends.mps.is_available():
            result.note("MPS(맥 GPU) 사용 가능 -> 화자분리 가속됨")
        else:
            result.warn("MPS 사용 불가 -> 화자분리가 CPU로 동작 (훨씬 느림)")
    except Exception:
        pass  # 위에서 이미 실패 처리됨

    # Ollama 서버 + 모델 존재 확인
    try:
        import requests
        resp = requests.get(f"{ollama_host}/api/tags", timeout=3)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        result.note(f"Ollama 연결됨, 설치된 모델: {', '.join(models) if models else '없음'}")
        if ollama_model not in models:
            result.fail(f"Ollama 모델 '{ollama_model}'이 없음 (ollama pull {ollama_model} 필요). "
                        f"현재 설치된 모델: {', '.join(models) if models else '없음'}")
        if CHAT_MODEL not in models:
            result.fail(f"Ollama 모델 '{CHAT_MODEL}'이 없음 (ollama pull {CHAT_MODEL} 필요, 대화형 질문에 사용됨). "
                        f"현재 설치된 모델: {', '.join(models) if models else '없음'}")
    except Exception as e:
        result.fail(f"Ollama 서버({ollama_host})에 연결할 수 없음: {e}. "
                    f"'ollama serve' 또는 Ollama 앱이 켜져 있는지 확인하세요.")

    # HF_TOKEN + 화자분리 모델 캐시 (meeting 모드에서 화자분리에 필요)
    if mode == "meeting":
        if os.environ.get("HF_TOKEN"):
            result.note("HF_TOKEN 설정됨")
        else:
            result.fail("meeting 모드는 HF_TOKEN 환경변수가 필요합니다 (pyannote 화자분리 모델 접근용)")
        _check_diarization_readiness(result)

    return result


def check_or_exit(mode: str, ollama_model: str) -> None:
    result = check_environment(mode, ollama_model)

    for line in result.info:
        logger.info(f"[env] {line}")
    for line in result.warnings:
        logger.warning(f"[env] {line}")
    for line in result.errors:
        logger.error(f"[env] {line}")

    if not result.ok:
        logger.error("환경 점검 실패 — 위 항목들을 해결한 후 다시 실행하세요.")
        sys.exit(1)

    logger.info("환경 점검 통과")
