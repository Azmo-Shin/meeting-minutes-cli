"""화자분리(pyannote) 모델 가중치가 로컬 캐시에 있는지 확인하고, 없으면 인터넷 연결 시
다운로드하거나 명확한 에러로 안내한다."""

from __future__ import annotations

import socket
from typing import Callable

DIARIZATION_MODEL_REPOS = ("pyannote/speaker-diarization-3.1", "pyannote/segmentation-3.0")


class DiarizationCacheUnavailable(RuntimeError):
    """화자분리 모델이 로컬 캐시에 없고 인터넷 연결도 안 되는 상황."""


def _has_internet(host: str = "huggingface.co", port: int = 443, timeout: float = 2.0) -> bool:
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def _is_repo_cached(repo_id: str) -> bool:
    """알려진 한계: repo가 캐시에 존재하는지만 확인하고, 특정 리비전의 파일이 전부
    완전한지는 검증하지 않음 (중간에 중단된 다운로드가 남긴 부분 캐시를 완전한 것으로
    오인할 수 있음)."""
    from huggingface_hub import scan_cache_dir
    try:
        cached_repos = {repo.repo_id for repo in scan_cache_dir().repos}
    except Exception:
        # 캐시 디렉토리가 손상되었거나 스캔 자체가 실패하는 경우, 크래시 대신
        # "캐시에 없음"으로 취급해서 정상적인 미보유 경로(다운로드 시도 또는
        # 명확한 에러)로 흘러가게 한다. huggingface_hub가 던지는 예외 타입이
        # 버전마다 다를 수 있어 광범위하게 잡는다.
        return False
    return repo_id in cached_repos


def ensure_diarization_cache_available(
        repos: tuple[str, ...] = DIARIZATION_MODEL_REPOS,
        is_repo_cached: Callable[[str], bool] = _is_repo_cached,
        has_internet: Callable[[], bool] = _has_internet,
        download_repo: Callable[[str], object] | None = None) -> None:
    """모든 repo가 캐시에 있으면 아무것도 하지 않는다 (인터넷 확인조차 안 함). 없는 게 있으면:
    - 인터넷 연결 가능 -> download_repo로 받아서 캐시에 저장
    - 인터넷도 안 됨 -> DiarizationCacheUnavailable 발생

    download_repo를 지정하지 않으면 huggingface_hub.snapshot_download를 사용한다."""
    missing = [repo for repo in repos if not is_repo_cached(repo)]
    if not missing:
        return

    if not has_internet():
        raise DiarizationCacheUnavailable(
            f"화자분리 모델이 로컬에 없습니다: {', '.join(missing)}. "
            "최초 1회는 인터넷 연결이 필요합니다. 연결 후 다시 실행해주세요."
        )

    if download_repo is None:
        from huggingface_hub import snapshot_download
        download_repo = snapshot_download

    for repo in missing:
        try:
            download_repo(repo)
        except Exception as e:
            raise DiarizationCacheUnavailable(
                f"화자분리 모델 다운로드 실패: {repo} ({e}). "
                "HF_TOKEN 환경변수가 설정되어 있는지, 그리고 huggingface.co에서 "
                "해당 모델의 라이선스/이용 약관에 동의했는지 확인해주세요."
            ) from e
