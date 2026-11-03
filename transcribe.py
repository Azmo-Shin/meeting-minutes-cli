"""
음성 -> 텍스트 변환 모듈
- 회의(meeting): MLX Whisper(전사+단어 타임스탬프) + pyannote 화자분리
- 강의(lecture): MLX Whisper 단독 (화자분리 없이 빠르게)

MLX 전환 이유 (실측 검증, 5분 클립 기준):
- 속도: MLX 전사가 CPU(faster-whisper) 대비 약 2.3배 빠름 (18s vs 42.5s)
- 정확도: wav2vec2 강제정렬(alignment)이 오히려 부정확했음 — 정렬 실패 시 이후
  단어들이 연쇄적으로 압축되는 문제가 있어 전체 단어의 30.7%가 비현실적으로 짧은(<0.05s)
  타임스탬프를 가졌음. MLX 자체 단어 타임스탬프는 이 비율이 2.4%로 훨씬 안정적.
  -> 정렬 단계를 통째로 제거하고 MLX의 단어 타임스탬프를 그대로 화자분리에 사용.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Optional

# pyannote/speaker-diarization-3.1의 클러스터링 기본값(method="centroid",
# min_cluster_size=12, threshold=0.7045654963945799)으로 실제 회의 오디오를 재현
# 실험한 결과, 뚜렷한 화자 3명 외에 총 발화 수십 초 미만인 잡음성 미세 클러스터가
# 추가로 잡혔다. min_cluster_size를 20으로 올리자 그 잡음성 클러스터 상당수가 실제
# 화자로 합쳐지고, 진짜 화자들의 총 발화량은 거의 그대로 보존됐다(화자 분리 정확도
# 훼손 없음 확인). method/threshold는 기본값 그대로 두고 min_cluster_size만 올린다.
DIARIZATION_MIN_CLUSTER_SIZE = 20
DIARIZATION_CLUSTERING_METHOD = "centroid"
DIARIZATION_CLUSTERING_THRESHOLD = 0.7045654963945799


def _load_glossary_prompt(path: Path) -> Optional[str]:
    """사용자가 관리하는 용어집 파일(브랜드명/담당자 이름 등, 한 줄에 하나, '#'로 시작하면
    주석)을 읽어서 Whisper의 initial_prompt 힌트 문자열로 만든다. 실사용에서 Whisper가
    도메인 용어를 엉뚱하게 잘못 알아듣는 문제(예: "GSPY" -> 실제로는 "GS 편의점")가
    관측됐다 — 자주 나오는 용어를 미리 알려주면 인식 정확도가 올라간다.
    파일이 없거나 유효한 용어가 하나도 없으면 None (힌트 없이 평소대로 전사)."""
    if not path.is_file():
        return None
    terms = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    terms = [t for t in terms if t and not t.startswith("#")]
    if not terms:
        return None
    return "다음은 이 녹음에 자주 나오는 용어입니다: " + ", ".join(terms)


def _step(n: int, total: int, label: str) -> None:
    """단계 배너 출력. 예: [3/7] 화자분리 (Diarization, mps)"""
    print(f"[{n}/{total}] {label}", file=sys.stderr, flush=True)


def _best_diarize_device() -> str:
    """화자분리(pyannote)는 MPS(맥 GPU)에서 안정적으로 훨씬 빠름
    (실측: 5분 클립 기준 CPU 424.8s -> MPS 24.3s, 약 17배)."""
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _mlx_repo_for_size(model_size: str) -> str:
    """Whisper 모델 크기 이름 -> mlx-community 저장소 경로.
    이미 'mlx-community/' 등 저장소 경로 형태로 주면 그대로 사용."""
    if "/" in model_size:
        return model_size
    return f"mlx-community/whisper-{model_size}-mlx"


def _find_repetition_cutoff(tokens: list[str], min_repeats: int, min_repeated_chars: int) -> Optional[int]:
    """tokens 안에서 1~8단어 길이 단위가 min_repeats회 이상 연속 반복되고
    (단위 글자수 * 반복횟수) >= min_repeated_chars인 첫 지점을 찾아, 그 반복의
    첫 등장 1회분까지만 남기고 자를 인덱스를 반환한다. 없으면 None."""
    n = len(tokens)
    for unit_len in range(1, 9):
        i = 0
        while i + unit_len * min_repeats <= n:
            unit = tokens[i:i + unit_len]
            repeats = 1
            j = i + unit_len
            while j + unit_len <= n and tokens[j:j + unit_len] == unit:
                repeats += 1
                j += unit_len
            unit_chars = sum(len(t) for t in unit)
            if repeats >= min_repeats and unit_chars * repeats >= min_repeated_chars:
                return i + unit_len
            i += 1
    return None


def _strip_repetition_hallucination(segments: list[dict], min_repeats: int = 10,
                                     min_repeated_chars: int = 100) -> list[dict]:
    """세그먼트 단어열에서 반복 할루시네이션(무음/잡음 구간에서 같은 구절을 수십~수백 번
    반복 생성하는 Whisper의 알려진 실패 패턴)을 감지해 첫 등장 1회만 남기고 잘라낸다.
    짧은 정상 반복(예: '예. 예. 예.')은 글자수 기준 미달로 보존된다.

    알려진 한계: 반복 지점 이후는 전부 버려짐 — 할루시네이션 이후 같은 세그먼트 안에서
    정상 발화가 재개되는 경우는 가정하지 않음 (실제로는 할루시네이션이 보통 세그먼트
    끝까지 이어짐)."""
    result = []
    for seg in segments:
        words = seg.get("words", [])
        if not words:
            result.append(seg)
            continue
        tokens = [w["word"] for w in words]
        cutoff = _find_repetition_cutoff(tokens, min_repeats, min_repeated_chars)
        if cutoff is None:
            result.append(seg)
            continue
        # 마커를 seg["text"]에만 붙이면 _assign_speakers_to_segments가 words에서
        # text를 재조합하면서 사라진다. words 리스트 자체에 0초 길이 합성 단어를
        # 추가해야 다운스트림까지 마커가 살아남는다. start==end이므로
        # _assign_speakers_to_segments의 화자별 겹침 합산에는 0.0만 기여해
        # 화자 배정에 영향을 주지 않는다.
        kept_words = list(words[:cutoff])
        marker_word = {"word": " (반복 구간 자동 축약됨)",
                       "start": kept_words[-1]["end"], "end": kept_words[-1]["end"]}
        kept_words.append(marker_word)
        new_text = "".join(w["word"] for w in kept_words)
        result.append({**seg, "words": kept_words, "text": new_text})
    return result


def count_unique_speakers(segments: list[dict]) -> int:
    """세그먼트 리스트에서 고유 화자 라벨 수를 센다. 'UNKNOWN'(화자를 특정 못 한 구간)은
    실제 참석자가 아니므로 카운트에서 제외한다 — 포함시키면 실제 감지된 화자 수보다
    하나 더 많게 집계되어, 사용자가 말한 참석자 수와의 크로스체크가 부정확해진다."""
    return len({seg["speaker"] for seg in segments if seg["speaker"] != "UNKNOWN"})


def _assign_speakers_to_segments(mlx_segments: list[dict], diarize_df) -> list[dict]:
    """MLX 세그먼트(문장/구 단위) 하나마다, 그 안의 모든 단어가 화자분리 구간과 겹치는
    시간을 화자별로 합산해서 가장 많이 겹치는 화자 하나를 세그먼트 전체에 배정한다.
    (단어 단위로 배정하면 짧은 단어 하나하나가 다른 화자로 튀어서 텍스트가 심하게
    조각나므로, 문장 단위로 다수결을 내는 게 훨씬 읽기 좋고 노이즈에도 강하다.)
    반환값은 format_speaker_transcript가 바로 쓸 수 있는 {'speaker', 'text', 'start', 'end'} 리스트."""
    intervals = list(zip(diarize_df["start"], diarize_df["end"], diarize_df["speaker"]))
    assigned = []
    for seg in mlx_segments:
        words = seg.get("words", [])
        if not words:
            continue
        overlap_by_speaker: dict[str, float] = {}
        for w in words:
            w_start, w_end = w["start"], w["end"]
            for d_start, d_end, speaker in intervals:
                overlap = min(w_end, d_end) - max(w_start, d_start)
                if overlap > 0:
                    overlap_by_speaker[speaker] = overlap_by_speaker.get(speaker, 0.0) + overlap
        best_speaker = max(overlap_by_speaker, key=overlap_by_speaker.get) if overlap_by_speaker else "UNKNOWN"
        text = "".join(w["word"] for w in words).strip()
        assigned.append({"speaker": best_speaker, "text": text,
                          "start": seg.get("start", words[0]["start"]),
                          "end": seg.get("end", words[-1]["end"])})
    return assigned


def apply_speaker_names(segments: list[dict], name_map: dict[str, str]) -> list[dict]:
    """SPEAKER_00 같은 화자 라벨을 실제 이름으로 치환. name_map에 없는 라벨은 그대로 둠.
    예: {'SPEAKER_00': '김철수', 'SPEAKER_01': '이영희'}"""
    if not name_map:
        return segments
    return [
        {**seg, "speaker": name_map.get(seg.get("speaker", ""), seg.get("speaker", ""))}
        for seg in segments
    ]


def _diarize_with_progress(diarize_wrapper, audio, num_speakers, min_speakers, max_speakers):
    """whisperx.diarize.DiarizationPipeline은 진행률 hook을 안 받아서,
    내부 pyannote Pipeline(diarize_wrapper.model)을 직접 호출해 ProgressHook을 붙인다."""
    import pandas as pd
    import torch
    from pyannote.audio.pipelines.utils.hook import ProgressHook

    audio_data = {"waveform": torch.from_numpy(audio[None, :]), "sample_rate": 16000}
    with ProgressHook() as hook:
        diarization = diarize_wrapper.model(
            audio_data, num_speakers=num_speakers, min_speakers=min_speakers,
            max_speakers=max_speakers, hook=hook,
        )

    diarize_df = pd.DataFrame(diarization.itertracks(yield_label=True),
                               columns=["segment", "label", "speaker"])
    diarize_df["start"] = diarize_df["segment"].apply(lambda x: x.start)
    diarize_df["end"] = diarize_df["segment"].apply(lambda x: x.end)
    return diarize_df


def transcribe_meeting(audio_path: str, hf_token: str,
                        diarize_device: Optional[str] = None,
                        model_size: str = "small",
                        language: Optional[str] = "ko",
                        num_speakers: Optional[int] = None,
                        min_speakers: Optional[int] = None,
                        max_speakers: Optional[int] = None,
                        glossary_path: Optional[Path] = None) -> list[dict]:
    """회의용: 화자분리 포함. [{'speaker': 'SPEAKER_00', 'text': ...}, ...] 반환 (문장 단위)

    화자 수를 미리 안다면 num_speakers(정확한 수) 또는 min/max_speakers(범위)를 지정하면
    화자분리 클러스터링 정확도가 크게 올라간다.

    diarize_device: 화자분리용. 생략 시 mps 가능하면 자동으로 mps 사용 (훨씬 빠름)
    glossary_path: 브랜드명/담당자 이름 등 용어집 파일 경로. 주어지면 Whisper의
    initial_prompt로 넘겨서 도메인 용어 인식 정확도를 올린다 (없으면 힌트 없이 평소대로).
    """
    import mlx_whisper
    import whisperx  # load_audio + diarize pipeline만 사용 (ASR/align은 안 씀)
    import whisperx.diarize

    TOTAL = 4
    if diarize_device is None:
        diarize_device = _best_diarize_device()
    mlx_repo = _mlx_repo_for_size(model_size)
    initial_prompt = _load_glossary_prompt(glossary_path) if glossary_path else None

    _step(1, TOTAL, f"전사 (ASR, MLX Whisper {mlx_repo})")
    t0 = time.time()
    result = mlx_whisper.transcribe(audio_path, path_or_hf_repo=mlx_repo,
                                     language=language, word_timestamps=True,
                                     hallucination_silence_threshold=2.0,
                                     initial_prompt=initial_prompt)
    mlx_segments = _strip_repetition_hallucination(result["segments"])
    n_words = sum(len(seg.get("words", [])) for seg in mlx_segments)
    print(f"  -> {time.time() - t0:.1f}s, 세그먼트 {len(mlx_segments)}개, 단어 {n_words}개",
          file=sys.stderr, flush=True)

    # ASR(위) 직후, 화자분리(아래) 직전에 오프라인 모드를 켠다. env_check가 화자분리
    # 모델 캐시는 이미 확인해뒀지만 Whisper 모델은 확인하지 않으므로, 여기보다 먼저
    # 켜면 Whisper 모델이 아직 캐시되지 않은 첫 실행에서 ASR 자체가 다운로드를 못 해
    # 깨진다. 화자분리 모델은 이미 캐시가 보장된 뒤이므로 이 시점부터는 예기치 못한
    # 네트워크 호출을 막아도 안전하다.
    os.environ["HF_HUB_OFFLINE"] = "1"

    _step(2, TOTAL, f"화자분리 (Diarization, pyannote, {diarize_device})")
    t0 = time.time()
    audio = whisperx.load_audio(audio_path)
    diarize_model = whisperx.diarize.DiarizationPipeline(use_auth_token=hf_token, device=diarize_device)
    diarize_model.model.instantiate({
        "segmentation": {"min_duration_off": 0.0},
        "clustering": {
            "method": DIARIZATION_CLUSTERING_METHOD,
            "min_cluster_size": DIARIZATION_MIN_CLUSTER_SIZE,
            "threshold": DIARIZATION_CLUSTERING_THRESHOLD,
        },
    })
    diarize_segments = _diarize_with_progress(diarize_model, audio, num_speakers, min_speakers, max_speakers)
    print(f"  -> {time.time() - t0:.1f}s", file=sys.stderr)

    _step(3, TOTAL, "화자 배정 (세그먼트별 텍스트 <-> 화자 매칭)")
    assigned = _assign_speakers_to_segments(mlx_segments, diarize_segments)

    _step(4, TOTAL, "완료")
    return assigned


def transcribe_lecture(audio_path: str, model_size: str = "base",
                        language: Optional[str] = "ko",
                        glossary_path: Optional[Path] = None) -> str:
    """강의용: 화자분리 없이 순수 텍스트만 빠르게 반환 (MLX Whisper)

    glossary_path: 브랜드명/담당자 이름 등 용어집 파일 경로. 주어지면 Whisper의
    initial_prompt로 넘겨서 도메인 용어 인식 정확도를 올린다 (없으면 힌트 없이 평소대로).
    """
    import mlx_whisper

    mlx_repo = _mlx_repo_for_size(model_size)
    initial_prompt = _load_glossary_prompt(glossary_path) if glossary_path else None
    _step(1, 2, f"전사 (ASR, MLX Whisper {mlx_repo})")
    t0 = time.time()
    result = mlx_whisper.transcribe(audio_path, path_or_hf_repo=mlx_repo, language=language,
                                     initial_prompt=initial_prompt)
    print(f"  -> {time.time() - t0:.1f}s", file=sys.stderr)

    _step(2, 2, "완료")
    return result["text"].strip()


def format_timestamp(seconds: float) -> str:
    """1시간 미만이면 MM:SS, 넘어가면 HH:MM:SS"""
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def format_speaker_transcript(segments: list[dict], show_timestamps: bool = True) -> str:
    """회의 세그먼트를 '[MM:SS] [화자] 텍스트' 줄 단위로, 같은 화자 연속 발화는 묶어서 포맷.
    (클로바노트 등의 '대화 내역' 화면과 동일한 형태 — 발화 시작 시각 + 화자 + 텍스트)"""
    lines: list[str] = []
    current_speaker = None
    run_start = None
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        text = " ".join(buffer)
        if show_timestamps and run_start is not None:
            lines.append(f"[{format_timestamp(run_start)}] [{current_speaker}] {text}")
        else:
            lines.append(f"[{current_speaker}] {text}")

    for seg in segments:
        speaker = seg.get("speaker", "UNKNOWN")
        text = seg.get("text", "").strip()
        if not text:
            continue
        if speaker != current_speaker:
            flush()
            current_speaker = speaker
            run_start = seg.get("start")
            buffer = [text]
        else:
            buffer.append(text)

    flush()
    return "\n".join(lines)
