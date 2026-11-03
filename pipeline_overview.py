"""
회의 음성 -> 회의록(.md) 전체 파이프라인을 한 파일로 보여주는 참고용 스크립트.
실제 프로덕션 코드는 transcribe.py / summarize.py / main.py로 나뉘어 있고,
이 파일은 그 흐름을 처음 보는 사람이 한눈에 이해할 수 있도록 단계별로 풀어쓴 버전이다.

사용법:
  export HF_TOKEN=hf_xxx
  python pipeline_overview.py 회의녹음.m4a --num-speakers 3 --out 결과.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import requests
import torch
import whisperx
import whisperx.diarize
from faster_whisper import WhisperModel  # noqa: F401  (whisperx가 내부적으로 사용)


def _step(n: int, total: int, label: str) -> None:
    print(f"[{n}/{total}] {label}", file=sys.stderr, flush=True)


MEETING_SYSTEM_PROMPT = """너는 회의 전사(화자 분리 완료) 텍스트를 받아서 회의록으로 정리하는 어시스턴트야.
입력은 "[화자] 발화내용" 형식의 줄들로 되어 있어. 반드시 아래 구조를 지켜서 한국어로 출력해:

## 요약
(3~5줄 이내 핵심 요약)

## 참석자별 주요 발언
- 화자별로 무엇을 이야기했는지 정리

## 논의 내용
- 주제별로 묶어서 정리

## 결정 사항
- 회의에서 확정된 것들

## 향후 업무 (액션 아이템)
- [담당 화자] 해야 할 일 (가능하면 기한도 언급)

없는 내용을 지어내지 말고, 전사에 없는 정보는 생략해."""


def run_meeting_pipeline(audio_path: str, hf_token: str,
                          whisper_size: str = "small",
                          num_speakers: int | None = None,
                          ollama_model: str = "qwen3-coder:30b") -> str:

    TOTAL = 8

    # ── 1. 오디오 로딩 ────────────────────────────────────────────────
    # ffmpeg로 원본(m4a/mp3/wav 등)을 디코딩해서 16kHz 모노 numpy 배열로 변환
    _step(1, TOTAL, "오디오 로딩")
    audio = whisperx.load_audio(audio_path)

    # ── 2~3. VAD + 전사 (ASR, CPU) ───────────────────────────────────
    # faster-whisper(CTranslate2)는 CPU/CUDA만 지원, MPS 미지원이라 항상 cpu
    # 내부적으로 pyannote VAD가 먼저 "말하는 구간"만 골라낸 뒤 그 구간만 전사함
    # print_progress=True로 whisperx가 자체적으로 전사 진행률(%)을 출력함
    _step(2, TOTAL, f"전사 (ASR, faster-whisper {whisper_size}, cpu)")
    t0 = time.time()
    asr_model = whisperx.load_model(whisper_size, device="cpu", compute_type="int8")
    asr_result = asr_model.transcribe(audio, batch_size=8, language="ko", print_progress=True)
    del asr_model  # 다음 단계 위해 메모리 반환
    print(f"  -> {time.time() - t0:.1f}s", file=sys.stderr)

    # ── 4. 정렬 (Alignment, CPU 고정) ─────────────────────────────────
    # wav2vec2로 각 단어의 시작/끝 시간을 정밀하게 재계산.
    # MPS에서 특정 conv1d 레이어가 미지원이라(Output channels > 65536) 크래시하므로 CPU 고정.
    _step(3, TOTAL, "정렬 (Alignment, wav2vec2, cpu)")
    t0 = time.time()
    align_model, align_metadata = whisperx.load_align_model(
        language_code=asr_result["language"], device="cpu"
    )
    aligned_result = whisperx.align(
        asr_result["segments"], align_model, align_metadata, audio, "cpu"
    )
    del align_model
    print(f"  -> {time.time() - t0:.1f}s", file=sys.stderr)

    # ── 5. 화자분리 (Diarization, MPS 가속) ───────────────────────────
    # pyannote 임베딩 추출은 순수 PyTorch라 MPS(맥 GPU) 사용 가능.
    # 실측: 5분 클립 기준 CPU 424.8s -> MPS 24.3s (약 17배)
    # ProgressHook을 붙여서 pyannote 자체 진행률 바를 그대로 보여줌
    diarize_device = "mps" if torch.backends.mps.is_available() else "cpu"
    _step(4, TOTAL, f"화자분리 (Diarization, pyannote, {diarize_device})")
    t0 = time.time()
    from pyannote.audio.pipelines.utils.hook import ProgressHook

    diarize_pipeline = whisperx.diarize.DiarizationPipeline(
        use_auth_token=hf_token, device=diarize_device
    )
    audio_data = {"waveform": torch.from_numpy(audio[None, :]), "sample_rate": 16000}
    with ProgressHook() as hook:
        diarization = diarize_pipeline.model(
            audio_data, num_speakers=num_speakers, min_speakers=None, max_speakers=None, hook=hook,
        )
    import pandas as pd
    diarize_segments = pd.DataFrame(diarization.itertracks(yield_label=True),
                                     columns=["segment", "label", "speaker"])
    diarize_segments["start"] = diarize_segments["segment"].apply(lambda x: x.start)
    diarize_segments["end"] = diarize_segments["segment"].apply(lambda x: x.end)
    print(f"  -> {time.time() - t0:.1f}s", file=sys.stderr)

    # ── 6. 화자 배정 ──────────────────────────────────────────────────
    # 4단계(단어별 텍스트+시간)와 5단계(시간대별 화자 라벨)를 매칭
    _step(5, TOTAL, "화자 배정 (단어별 텍스트 <-> 화자 매칭)")
    final_result = whisperx.assign_word_speakers(diarize_segments, aligned_result)
    segments = final_result["segments"]

    # ── 7. 텍스트 포맷팅 ──────────────────────────────────────────────
    # 같은 화자가 연속으로 말한 부분을 묶어서 "[SPEAKER_00] 발화내용" 줄글로 변환
    _step(6, TOTAL, "텍스트 포맷팅")
    lines: list[str] = []
    current_speaker = None
    buffer: list[str] = []
    for seg in segments:
        speaker = seg.get("speaker", "UNKNOWN")
        text = seg.get("text", "").strip()
        if not text:
            continue
        if speaker != current_speaker:
            if buffer:
                lines.append(f"[{current_speaker}] {' '.join(buffer)}")
            current_speaker = speaker
            buffer = [text]
        else:
            buffer.append(text)
    if buffer:
        lines.append(f"[{current_speaker}] {' '.join(buffer)}")
    transcript = "\n".join(lines)

    # ── 8. LLM 정리 (로컬 Ollama, 스트리밍으로 실시간 출력) ─────────────
    # 화자별 텍스트 + 회의록 형식 System Prompt를 로컬 LLM에 전달
    _step(7, TOTAL, f"LLM 정리 (Ollama: {ollama_model}, 실시간 출력)")
    response = requests.post(
        "http://localhost:11434/api/chat",
        json={
            "model": ollama_model,
            "messages": [
                {"role": "system", "content": MEETING_SYSTEM_PROMPT},
                {"role": "user", "content": transcript},
            ],
            "stream": True,
        },
        timeout=600,
        stream=True,
    )
    response.raise_for_status()

    chunks: list[str] = []
    for line in response.iter_lines():
        if not line:
            continue
        data = json.loads(line)
        piece = data.get("message", {}).get("content", "")
        if piece:
            chunks.append(piece)
            print(piece, end="", file=sys.stderr, flush=True)
        if data.get("done"):
            break
    print(file=sys.stderr)

    _step(8, TOTAL, "완료")
    return "".join(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="회의 음성 -> 회의록 전체 파이프라인 (참고용 단일 파일)")
    parser.add_argument("audio")
    parser.add_argument("--num-speakers", type=int, default=None)
    parser.add_argument("--whisper-size", default="small")
    parser.add_argument("--model", default="qwen3-coder:30b")
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument("--out")
    args = parser.parse_args()

    if not args.hf_token:
        sys.exit("HF_TOKEN 환경변수 또는 --hf-token이 필요합니다 (pyannote 화자분리용).")

    result = run_meeting_pipeline(
        args.audio, args.hf_token,
        whisper_size=args.whisper_size,
        num_speakers=args.num_speakers,
        ollama_model=args.model,
    )

    # ── 9. 저장 ───────────────────────────────────────────────────────
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(result)
        print(f"저장 완료: {args.out}")
    else:
        print(result)


if __name__ == "__main__":
    main()
