"""
사용법:
  python main.py --mode meeting samples/회의.mp3 --hf-token hf_xxx
  python main.py --mode lecture samples/강의.mp3

meeting  -> MLX Whisper(전사+단어타임스탬프) + pyannote 화자분리 -> 회의록 형식으로 정리
lecture  -> MLX Whisper 단독(화자분리 없이 빠르게) -> 강의노트 형식으로 정리
"""

from __future__ import annotations

import argparse
import concurrent.futures
import logging
import os
import sys

from transcribe import transcribe_meeting, transcribe_lecture, format_speaker_transcript, apply_speaker_names
from summarize import summarize


def _parse_speaker_names(raw: str) -> dict:
    """'SPEAKER_00=김철수,SPEAKER_01=이영희' -> {'SPEAKER_00': '김철수', ...}"""
    mapping = {}
    for pair in raw.split(","):
        if "=" not in pair:
            continue
        key, _, value = pair.partition("=")
        mapping[key.strip()] = value.strip()
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="회의/강의 음성 -> 정리된 텍스트")
    parser.add_argument("audio", help="음성 파일 경로 (mp3/wav 등)")
    parser.add_argument("--mode", choices=["meeting", "lecture"], required=True)
    parser.add_argument("--model", default="qwen3-coder:30b", help="정리에 쓸 Ollama 모델명")
    parser.add_argument("--whisper-size", default=None,
                         help="Whisper 모델 크기 (meeting 기본값 small, lecture 기본값 base). "
                              "MLX Whisper 사용, tiny/small/medium/large-v3 중 선택 가능")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                         help="meeting 모드 화자분리용 HuggingFace 토큰 (환경변수 HF_TOKEN으로도 지정 가능)")
    parser.add_argument("--num-speakers", type=int, default=None,
                         help="회의 참석자 수를 미리 안다면 지정 (화자분리 정확도가 크게 올라감)")
    parser.add_argument("--diarize-device", default=None, choices=["mps", "cpu"],
                         help="화자분리에 쓸 장치. 생략하면 mps 가능한 맥에선 자동으로 mps 사용 "
                              "(CPU 대비 약 17배 빠름). 문제 생기면 cpu로 강제 가능")
    parser.add_argument("--out", help="결과를 저장할 파일 경로 (생략하면 표준출력)")
    parser.add_argument("--transcript-out", help="LLM 정리 전 원본 전사(화자 라벨 포함) 저장 경로 (검증용)")
    parser.add_argument("--speaker-names", default=None,
                         help="화자 라벨을 실제 이름으로 치환. 'SPEAKER_00=김철수,SPEAKER_01=이영희' 형식")
    parser.add_argument("--no-timestamps", action="store_true",
                         help="전사 텍스트에서 [MM:SS] 시각 표시를 생략")
    parser.add_argument("--research", action="store_true",
                         help="회의 중 언급된 '자료조사 필요' 항목을 자동으로 웹 검색해서 조사 리포트를 "
                              "회의록 요약과 동시에(병렬로) 생성. 인터넷 연결 필요 (DuckDuckGo 검색)")
    args = parser.parse_args()

    if args.research:
        logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)

    print("=== 1단계: 음성 -> 텍스트 ===", file=sys.stderr)
    if args.mode == "meeting":
        if not args.hf_token:
            sys.exit("meeting 모드는 --hf-token 또는 환경변수 HF_TOKEN이 필요합니다 (pyannote 화자분리용).")
        kwargs = {"model_size": args.whisper_size} if args.whisper_size else {}
        if args.num_speakers:
            kwargs["num_speakers"] = args.num_speakers
        if args.diarize_device:
            kwargs["diarize_device"] = args.diarize_device
        segments = transcribe_meeting(args.audio, args.hf_token, **kwargs)
        if args.speaker_names:
            segments = apply_speaker_names(segments, _parse_speaker_names(args.speaker_names))
        transcript = format_speaker_transcript(segments, show_timestamps=not args.no_timestamps)
    else:
        kwargs = {"model_size": args.whisper_size} if args.whisper_size else {}
        transcript = transcribe_lecture(args.audio, **kwargs)

    if args.transcript_out:
        with open(args.transcript_out, "w", encoding="utf-8") as f:
            f.write(transcript)
        print(f"원본 전사 저장 완료: {args.transcript_out}", file=sys.stderr)

    if args.research and args.mode == "meeting":
        print("=== 2단계: LLM 정리 + 자료조사 (병렬 진행, 정리 내용만 실시간 출력) ===", file=sys.stderr)
        from research import format_research_report, run_research_pipeline
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            summarize_future = executor.submit(summarize, transcript, args.mode, args.model)
            research_future = executor.submit(run_research_pipeline, transcript, args.model)
            result = summarize_future.result()
            try:
                research_results = research_future.result()
                research_section = format_research_report(research_results)
            except Exception as e:
                print(f"자료조사 실패, 회의록만 저장합니다 (원인: {e})", file=sys.stderr)
                research_section = f"## 자료조사\n\n조사 중 오류로 실패했습니다: {e}"
        result = f"{result}\n\n---\n\n{research_section}"
    else:
        print("=== 2단계: LLM으로 정리 (실시간 출력) ===", file=sys.stderr)
        result = summarize(transcript, args.mode, model=args.model)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"저장 완료: {args.out}", file=sys.stderr)
    else:
        print(result)


if __name__ == "__main__":
    main()
