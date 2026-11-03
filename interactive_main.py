"""회의/강의 음성 -> 텍스트 -> 로컬 LLM 정리, 대화형 진입점.
단계 순서(파일선택 -> 모드 -> (meeting) 화자수확인 -> 전사/화자분리 -> (meeting) 크로스체크
-> (meeting) 자료조사여부 -> 요약 -> 저장)는 이 파일이 고정한다. chat_agent는 각 단계의
질문 표현과 답변 해석만 담당하고 무엇을 할지는 판단하지 않는다."""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import sys
import time
import warnings
from datetime import datetime

# OpenMP가 stderr에 직접 찍는 "OMP: Info #276..." 같은 비치명적 알림을 끈다.
# torch 등은 함수 안에서 나중에 지연 임포트되므로, 그보다 먼저(모듈 최상단에서)
# 설정해야 실제로 적용된다.
os.environ.setdefault("KMP_WARNINGS", "FALSE")

# urllib3의 OpenSSL 경고는 requests를 import하는 바로 그 순간 찍힌다. 아래 chat_agent/
# summarize가 최상단에서 requests를 import하므로, 그보다 먼저(여기서) 필터를 걸어야
# 실제로 걸러진다 — setup_logging() 안에서 걸면 이미 늦다(그때는 import가 끝난 뒤).
warnings.filterwarnings("ignore", message=".*weights_only.*")
warnings.filterwarnings("ignore", message=".*OpenSSL.*")

import config
import env_check
from chat_agent import ask_until_parsed, phrase_question
from summarize import summarize
from transcribe import (count_unique_speakers, format_speaker_transcript,
                         transcribe_lecture, transcribe_meeting)

SUMMARY_MODEL = "gemma4:31b-mlx"


def _phase_banner(step: int, total: int, label: str) -> None:
    """전체 흐름에서 지금 어느 단계인지 사용자에게 안내하는 배너.
    logging이 아니라 print를 쓰는 이유: setup_logging()이 콘솔 로그 레벨을
    WARNING으로 올려도(기술 로그 숨기기용) 이 배너는 항상 보여야 하기 때문."""
    print(f"\n▶ [{step}/{total}단계] {label}", file=sys.stderr, flush=True)


def setup_logging(name: str) -> str:
    """콘솔에는 대화·진행배너·경고 이상만 보이게 하고, 상세 기술 로그(INFO 이하)는
    파일에만 남긴다 — 디버깅에 필요한 정보는 로그 파일에서 그대로 확인 가능하다.
    torch/urllib3가 내는 알려진 비치명적 경고 필터는 모듈 최상단(이 함수보다 훨씬 전에
    실행됨)에서 이미 걸어뒀다 — requests/torch를 import하는 시점 자체가 이 함수보다
    먼저이므로 여기서 걸면 늦는다."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = config.LOG_DIR / f"{name}_{timestamp}.log"

    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.WARNING)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                         handlers=[console_handler, file_handler], force=True)
    return str(log_path)


def _json_default(obj):
    """json.dumps의 default= 콜백. float 변환을 시도하고 실패하면 문자열로 폴백 (numpy 스칼라 등 JSON 기본 직렬화가 안 되는 값을 안전하게 저장하기 위함)."""
    try:
        return float(obj)
    except Exception:
        return str(obj)


AUDIO_EXTENSIONS = {".m4a", ".wav", ".mp3", ".mp4", ".flac", ".aac", ".ogg", ".wma", ".webm"}


def list_audio_files() -> list[str]:
    """config.RAW_DATA_DIR 안의 숨김파일이 아닌 오디오 확장자 파일명 목록(정렬됨).
    확장자로 안 거르면 폴더 안의 아무 파일(.txt 등)이 선택 목록에 그대로 뜨고,
    실제로 고르면 ffmpeg/MLX 단계에서야 알아보기 힘든 에러로 실패한다."""
    return sorted(p.name for p in config.RAW_DATA_DIR.iterdir()
                  if p.is_file() and not p.name.startswith(".")
                  and p.suffix.lower() in AUDIO_EXTENSIONS)


def run_meeting_pipeline(audio_path: str, hf_token: str, phase_total: int = 4) -> tuple[list[dict], str]:
    """화자수 사전확인 -> 전사/화자분리 -> 감지결과 크로스체크(불일치시 최대 1회 재실행)까지
    처리하고 최종 (segments, transcript_text)를 반환한다."""
    given = ask_until_parsed("speaker_count", {})
    num_speakers = given if isinstance(given, int) else None

    _phase_banner(2, phase_total, "음성 분석 중 (전사 + 화자 구분 — 녹음 길이에 따라 몇 분 정도 걸릴 수 있어요)")
    segments = transcribe_meeting(audio_path, hf_token, num_speakers=num_speakers,
                                   glossary_path=config.GLOSSARY_PATH)
    detected = count_unique_speakers(segments)

    if isinstance(given, int) and given != detected:
        choice, retry_count = ask_until_parsed(
            "confirm_mismatch", {"given": given, "detected": detected})
        if choice == "retry_no_hint":
            print("\n🔄 힌트 없이 다시 분석하는 중이에요...", file=sys.stderr, flush=True)
            segments = transcribe_meeting(audio_path, hf_token, num_speakers=None,
                                           glossary_path=config.GLOSSARY_PATH)
        elif choice == "retry_with":
            print(f"\n🔄 {retry_count}명 기준으로 다시 분석하는 중이에요...", file=sys.stderr, flush=True)
            segments = transcribe_meeting(audio_path, hf_token, num_speakers=retry_count,
                                           glossary_path=config.GLOSSARY_PATH)
        # choice == "accept" -> segments 그대로 사용

    transcript = format_speaker_transcript(segments)
    return segments, transcript


def main() -> None:
    config.ensure_dirs()
    files = list_audio_files()
    if not files:
        print(f"{config.RAW_DATA_DIR}에 음성 파일이 없습니다. 파일을 넣고 다시 실행해주세요.")
        return

    # mode를 아직 모르므로("lecture"를 넘겨 meeting 전용 HF_TOKEN/화자분리 체크는 건너뜀)
    # select_file/mode 질문(둘 다 gemma4:31b-mlx를 호출함)보다 먼저 mode-독립적인 항목
    # (Python/패키지/ffmpeg/Ollama 연결/gemma4:31b-mlx — 대화 해석과 요약 둘 다 이 모델을 씀)을 점검한다.
    env_check.check_or_exit("lecture", SUMMARY_MODEL)

    index = ask_until_parsed("select_file", {"files": files})
    if not 1 <= index <= len(files):
        raise ValueError(f"select_file이 유효하지 않은 인덱스를 반환함: {index} (파일 {len(files)}개 중)")
    audio_name = files[index - 1]
    audio_path = str(config.RAW_DATA_DIR / audio_name)
    name = os.path.splitext(audio_name)[0]

    mode = ask_until_parsed("mode", {})

    log_path = setup_logging(name)
    logger = logging.getLogger("interactive_main")
    logger.info(f"=== 시작: {audio_name} (mode={mode}) ===")
    logger.info(f"로그 파일: {log_path}")

    env_check.check_or_exit(mode, SUMMARY_MODEL)

    t_start = time.time()
    hf_token = os.environ.get("HF_TOKEN")
    want_research = False

    if mode == "meeting":
        total_phases = 4
        _phase_banner(1, total_phases, "참석자 수 확인")
        segments, transcript = run_meeting_pipeline(audio_path, hf_token, phase_total=total_phases)
        res_data = segments
        _phase_banner(3, total_phases, "자료조사 여부 확인")
        want_research = ask_until_parsed("research", {})
    else:
        total_phases = 2
        _phase_banner(1, total_phases, "음성 분석 중 (전사)")
        transcript = transcribe_lecture(audio_path, glossary_path=config.GLOSSARY_PATH)
        res_data = {"mode": "lecture", "text": transcript}

    pre_data_path = config.PRE_DATA_DIR / f"{name}.txt"
    pre_data_path.write_text(transcript, encoding="utf-8")
    logger.info(f"원본 전사 저장: {pre_data_path}")

    res_data_path = config.RES_DATA_DIR / f"{name}.json"
    res_data_path.write_text(json.dumps(res_data, ensure_ascii=False, indent=2,
                                         default=_json_default), encoding="utf-8")
    logger.info(f"구조화 결과 저장: {res_data_path}")

    if want_research:
        _phase_banner(total_phases, total_phases, "자료조사 + 내용 정리 중...")
        from research import format_research_report, run_research_pipeline
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            summarize_future = executor.submit(summarize, transcript, mode, model=SUMMARY_MODEL)
            research_future = executor.submit(run_research_pipeline, transcript, model=SUMMARY_MODEL)
            result = summarize_future.result()
            try:
                research_section = format_research_report(research_future.result())
            except Exception as e:
                logger.warning(f"자료조사 실패, 회의록만 저장합니다 (원인: {e})")
                research_section = f"## 자료조사\n\n조사 중 오류로 실패했습니다: {e}"
        result = f"{result}\n\n---\n\n{research_section}"
    else:
        _phase_banner(total_phases, total_phases, "내용 정리 중...")
        result = summarize(transcript, mode, model=SUMMARY_MODEL)

    result_path = config.RESULT_DIR / f"{name}.md"
    result_path.write_text(result, encoding="utf-8")
    logger.info(f"최종 결과 저장: {result_path}")
    logger.info(f"=== 완료: 총 {time.time() - t_start:.1f}s ===")

    print(phrase_question("done", {"result_path": str(result_path)}))


if __name__ == "__main__":
    main()
