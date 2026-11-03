"""프로젝트 폴더 트리 경로 정의. 이 파일(02.script/config.py) 기준 상대 경로로 계산해서
어디서 실행해도 안전함. 디렉토리 생성은 import 시점이 아니라 ensure_dirs()를 명시적으로
호출해야 일어난다 (모듈을 import만 해도 디스크에 폴더가 생기는 부작용을 피하기 위함)."""

from __future__ import annotations

from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent  # 02.script의 부모 (예: 2026_07_stt/)

RAW_DATA_DIR = PROJECT_ROOT / "01.data" / "01.raw_data"
PRE_DATA_DIR = PROJECT_ROOT / "01.data" / "02.pre_data"
RES_DATA_DIR = PROJECT_ROOT / "01.data" / "03.res_data"
MODEL_DIR = PROJECT_ROOT / "01.data" / "04.model"
RESULT_DIR = PROJECT_ROOT / "03.result"
ETC_DIR = PROJECT_ROOT / "99.etc"
LOG_DIR = ETC_DIR / "logs"

# 사용자가 직접 관리하는 용어집(브랜드명/담당자 이름 등). Whisper가 도메인 용어를
# 잘못 알아듣는 문제(예: "GSPY" -> 실제로는 "GS 편의점")를 줄이기 위해 전사 시
# 힌트로 넘겨준다. 파일이 없어도 정상 동작(힌트 없이 전사)한다.
GLOSSARY_PATH = PROJECT_ROOT / "01.data" / "glossary.txt"


def ensure_dirs() -> None:
    """폴더트리 전체를 생성한다. main()이 시작 시 한 번 명시적으로 호출한다."""
    for _d in (RAW_DATA_DIR, PRE_DATA_DIR, RES_DATA_DIR, MODEL_DIR, RESULT_DIR, LOG_DIR):
        _d.mkdir(parents=True, exist_ok=True)
