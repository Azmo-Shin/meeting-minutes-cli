import os
import sys
import types

import numpy as np

import transcribe
from transcribe import (
    _assign_speakers_to_segments,
    _load_glossary_prompt,
    _strip_repetition_hallucination,
    apply_speaker_names,
    format_speaker_transcript,
    format_timestamp,
)


def _words(tokens):
    return [{"word": t, "start": i * 0.3, "end": i * 0.3 + 0.3} for i, t in enumerate(tokens)]


def test_load_glossary_prompt_reads_terms_from_file(tmp_path):
    """실사용에서 Whisper가 도메인 용어(브랜드명 등)를 잘못 알아듣는 문제(예:
    "GSPY" -> 실제로는 "GS 편의점")가 관측됐다. 사용자가 관리하는 용어집을 Whisper의
    initial_prompt 힌트로 넘겨서 인식 정확도를 올린다."""
    glossary = tmp_path / "glossary.txt"
    glossary.write_text("회사\n브랜드A\n", encoding="utf-8")

    result = _load_glossary_prompt(glossary)

    assert result is not None
    assert "회사" in result
    assert "브랜드A" in result


def test_load_glossary_prompt_skips_blank_and_comment_lines(tmp_path):
    glossary = tmp_path / "glossary.txt"
    glossary.write_text("# 브랜드명\n회사\n\n# 담당자\n신홍조 대리\n", encoding="utf-8")

    result = _load_glossary_prompt(glossary)

    assert "회사" in result
    assert "신홍조 대리" in result
    assert "#" not in result
    assert "브랜드명" not in result


def test_load_glossary_prompt_missing_file_returns_none(tmp_path):
    result = _load_glossary_prompt(tmp_path / "없는파일.txt")

    assert result is None


def test_load_glossary_prompt_empty_or_comments_only_returns_none(tmp_path):
    glossary = tmp_path / "glossary.txt"
    glossary.write_text("# 아직 아무것도 없음\n\n", encoding="utf-8")

    result = _load_glossary_prompt(glossary)

    assert result is None


def test_strip_repetition_hallucination_truncates_long_loop():
    tokens = [" 안녕하세요", " 여러분"] * 150
    seg = {"start": 0.0, "end": 45.0, "words": _words(tokens), "text": "".join(tokens)}

    result = _strip_repetition_hallucination([seg])

    assert len(result) == 1
    assert "반복 구간 자동 축약됨" in result[0]["text"]
    assert result[0]["text"].count("안녕하세요") == 1


def test_strip_repetition_hallucination_preserves_short_normal_repetition():
    tokens = [" 예."] * 7
    seg = {"start": 0.0, "end": 3.0, "words": _words(tokens), "text": "".join(tokens)}

    result = _strip_repetition_hallucination([seg])

    assert result[0]["text"] == "".join(tokens)


def test_strip_repetition_hallucination_leaves_normal_segment_untouched():
    tokens = [" 오늘", " 회의를", " 시작하겠습니다"]
    seg = {"start": 0.0, "end": 2.0, "words": _words(tokens), "text": "".join(tokens)}

    result = _strip_repetition_hallucination([seg])

    assert result == [seg]


def test_strip_repetition_hallucination_skips_segments_without_words():
    seg = {"start": 0.0, "end": 1.0, "words": [], "text": ""}

    result = _strip_repetition_hallucination([seg])

    assert result == [seg]


def test_strip_repetition_hallucination_high_count_but_short_chars_preserved():
    """반복횟수(15회)는 충족하지만 반복 단위가 1글자라 총 글자수(15자)가 100자 미달 ->
    AND 조건이라 축약하면 안 됨 (예: '아아아아...' 같은 짧은 더듬거림)."""
    tokens = [" 아"] * 15
    seg = {"start": 0.0, "end": 5.0, "words": _words(tokens), "text": "".join(tokens)}

    result = _strip_repetition_hallucination([seg])

    assert result == [seg]


def test_strip_repetition_hallucination_marker_survives_speaker_assignment():
    """회귀 테스트: _assign_speakers_to_segments는 seg['text']를 쓰지 않고
    seg['words']에서 텍스트를 재조합하므로, 마커가 words 리스트 자체에 없으면
    최종 화자 배정 결과(사용자가 실제로 보는 회의록)에서 조용히 사라진다.
    마커가 words의 합성 단어로 들어가서 이 경로까지 살아남는지 검증한다."""
    tokens = [" 안녕하세요", " 여러분"] * 150
    seg = {"start": 0.0, "end": 45.0, "words": _words(tokens), "text": "".join(tokens)}

    filtered = _strip_repetition_hallucination([seg])

    # 화자분리 구간이 전체를 덮도록 구성 (0~45초, 화자 하나)
    diarize_df = {"start": [0.0], "end": [45.0], "speaker": ["SPEAKER_00"]}
    assigned = _assign_speakers_to_segments(filtered, diarize_df)

    assert len(assigned) == 1
    assert "반복 구간 자동 축약됨" in assigned[0]["text"]
    assert assigned[0]["speaker"] == "SPEAKER_00"


def test_assign_speakers_multi_speaker_majority_vote():
    """서로 다른 시간대의 두 세그먼트가 각각 다른 화자분리 구간과 겹칠 때
    각자 올바른 화자로 배정되는지 검증 (단일 화자 마커 테스트와 달리 실제
    다중 화자 매칭 경로를 태운다)."""
    seg1 = {"start": 0.0, "end": 0.6, "words": _words([" 안녕", "하세요"])}
    words2 = [{**w, "start": w["start"] + 10.0, "end": w["end"] + 10.0}
              for w in _words([" 반갑", "습니다"])]
    seg2 = {"start": 10.0, "end": 10.6, "words": words2}

    diarize_df = {"start": [0.0, 10.0], "end": [0.6, 10.6],
                  "speaker": ["SPEAKER_00", "SPEAKER_01"]}
    assigned = _assign_speakers_to_segments([seg1, seg2], diarize_df)

    assert len(assigned) == 2
    assert assigned[0]["speaker"] == "SPEAKER_00"
    assert assigned[0]["text"] == "안녕하세요"
    assert assigned[1]["speaker"] == "SPEAKER_01"
    assert assigned[1]["text"] == "반갑습니다"


def test_assign_speakers_empty_diarize_df_gives_unknown():
    seg1 = {"start": 0.0, "end": 0.6, "words": _words([" 안녕", "하세요"])}
    seg2 = {"start": 1.0, "end": 1.6, "words": _words([" 반갑", "습니다"])}
    diarize_df = {"start": [], "end": [], "speaker": []}

    assigned = _assign_speakers_to_segments([seg1, seg2], diarize_df)

    assert len(assigned) == 2
    assert assigned[0]["speaker"] == "UNKNOWN"
    assert assigned[1]["speaker"] == "UNKNOWN"


def test_assign_speakers_skips_segment_without_words():
    seg_empty = {"start": 0.0, "end": 1.0, "words": []}
    words_normal = [{**w, "start": w["start"] + 1.0, "end": w["end"] + 1.0}
                     for w in _words([" 안녕", "하세요"])]
    seg_normal = {"start": 1.0, "end": 1.6, "words": words_normal}
    diarize_df = {"start": [1.0], "end": [1.6], "speaker": ["SPEAKER_00"]}

    assigned = _assign_speakers_to_segments([seg_empty, seg_normal], diarize_df)

    assert len(assigned) == 1
    assert assigned[0]["speaker"] == "SPEAKER_00"
    assert assigned[0]["text"] == "안녕하세요"


def test_format_timestamp_under_a_minute():
    assert format_timestamp(5) == "00:05"


def test_format_timestamp_between_one_minute_and_one_hour():
    assert format_timestamp(125) == "02:05"


def test_format_timestamp_exactly_one_hour():
    assert format_timestamp(3600) == "1:00:00"


def test_format_timestamp_just_under_one_hour():
    assert format_timestamp(3599) == "59:59"


def test_format_timestamp_just_over_one_hour():
    assert format_timestamp(3725) == "1:02:05"


def test_apply_speaker_names_empty_map_returns_unchanged():
    segments = [{"speaker": "SPEAKER_00", "text": "안녕하세요"}]

    result = apply_speaker_names(segments, {})

    assert result == segments


def test_apply_speaker_names_replaces_mapped_label():
    segments = [{"speaker": "SPEAKER_00", "text": "안녕하세요"}]

    result = apply_speaker_names(segments, {"SPEAKER_00": "김철수"})

    assert result[0]["speaker"] == "김철수"


def test_apply_speaker_names_leaves_unmapped_label_unchanged():
    segments = [{"speaker": "SPEAKER_01", "text": "반갑습니다"}]

    result = apply_speaker_names(segments, {"SPEAKER_00": "김철수"})

    assert result[0]["speaker"] == "SPEAKER_01"


def test_apply_speaker_names_mixed_mapped_and_unmapped():
    segments = [
        {"speaker": "SPEAKER_00", "text": "안녕하세요"},
        {"speaker": "SPEAKER_01", "text": "반갑습니다"},
    ]

    result = apply_speaker_names(segments, {"SPEAKER_00": "김철수"})

    assert result[0]["speaker"] == "김철수"
    assert result[1]["speaker"] == "SPEAKER_01"


def test_format_speaker_transcript_merges_consecutive_same_speaker():
    segments = [
        {"speaker": "SPEAKER_00", "text": "안녕하세요", "start": 0.0},
        {"speaker": "SPEAKER_00", "text": "반갑습니다", "start": 5.0},
    ]

    result = format_speaker_transcript(segments)

    assert result == "[00:00] [SPEAKER_00] 안녕하세요 반갑습니다"


def test_format_speaker_transcript_speaker_change_new_line():
    segments = [
        {"speaker": "SPEAKER_00", "text": "안녕하세요", "start": 0.0},
        {"speaker": "SPEAKER_01", "text": "반갑습니다", "start": 5.0},
    ]

    result = format_speaker_transcript(segments)

    assert result == "[00:00] [SPEAKER_00] 안녕하세요\n[00:05] [SPEAKER_01] 반갑습니다"


def test_format_speaker_transcript_without_timestamps():
    segments = [{"speaker": "SPEAKER_00", "text": "안녕하세요", "start": 0.0}]

    result = format_speaker_transcript(segments, show_timestamps=False)

    assert result == "[SPEAKER_00] 안녕하세요"


def test_format_speaker_transcript_skips_empty_text_segment():
    segments = [
        {"speaker": "SPEAKER_00", "text": "안녕하세요", "start": 0.0},
        {"speaker": "SPEAKER_00", "text": "   ", "start": 2.0},
        {"speaker": "SPEAKER_00", "text": "반갑습니다", "start": 5.0},
    ]

    result = format_speaker_transcript(segments)

    assert result == "[00:00] [SPEAKER_00] 안녕하세요 반갑습니다"


class _FakePyannotePipeline:
    """진짜 pyannote Pipeline 객체처럼 instantiate()(하이퍼파라미터 설정)와
    __call__(실제 화자분리 실행) 둘 다 갖는 가짜. diarize_wrapper.model이 이 인스턴스다."""

    def __init__(self, on_call=None):
        self.instantiate_calls = []
        self._on_call = on_call or (lambda: _FakeDiarization([]))

    def instantiate(self, params):
        self.instantiate_calls.append(params)

    def __call__(self, audio_data, num_speakers=None, min_speakers=None,
                 max_speakers=None, hook=None):
        return self._on_call()


class _FakeDiarization:
    def __init__(self, tracks=()):
        self._tracks = tracks

    def itertracks(self, yield_label=True):
        return iter(self._tracks)


def _install_fake_diarization_modules(monkeypatch, transcribe_result=None, on_diarize_call=None):
    """mlx_whisper/whisperx/whisperx.diarize를 가짜 모듈로 바꿔서 transcribe_meeting을
    무거운 실제 의존성 없이 끝까지 실행할 수 있게 한다. 만든 _FakePyannotePipeline
    인스턴스를 반환하므로, 호출측에서 instantiate_calls 등을 검사할 수 있다."""
    fake_mlx_whisper = types.ModuleType("mlx_whisper")
    fake_mlx_whisper.transcribe = lambda *a, **k: transcribe_result or {"segments": []}

    fake_whisperx = types.ModuleType("whisperx")
    fake_whisperx.load_audio = lambda path: np.zeros(16000, dtype=np.float32)

    fake_diarize_module = types.ModuleType("whisperx.diarize")
    fake_pipeline = _FakePyannotePipeline(on_call=on_diarize_call)

    class FakeDiarizationPipeline:
        def __init__(self, use_auth_token, device):
            self.model = fake_pipeline

    fake_diarize_module.DiarizationPipeline = FakeDiarizationPipeline
    fake_whisperx.diarize = fake_diarize_module

    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_mlx_whisper)
    monkeypatch.setitem(sys.modules, "whisperx", fake_whisperx)
    monkeypatch.setitem(sys.modules, "whisperx.diarize", fake_diarize_module)

    return fake_pipeline


def test_transcribe_meeting_sets_offline_flag_after_asr_before_diarization(monkeypatch):
    """HF_HUB_OFFLINE을 화자분리(2단계) 직전에 켜야 한다. 그보다 먼저(ASR/1단계 전) 켜면
    Whisper 모델이 아직 로컬에 캐시되지 않은 첫 실행에서 ASR 자체가 다운로드를 못 해
    깨진다 (실사용에서 관측 가능한 시나리오: 화자분리 모델 캐시 확인이 성공하자마자
    오프라인 모드를 걸었더니, 정작 그보다 먼저 실행되는 ASR 단계가 온라인 접근이
    필요한 첫 실행에서 실패함)."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    offline_flag_at = {}

    def fake_transcribe(*a, **k):
        offline_flag_at["asr"] = os.environ.get("HF_HUB_OFFLINE")
        return {"segments": []}

    def on_diarize_call():
        offline_flag_at["diarize"] = os.environ.get("HF_HUB_OFFLINE")
        return _FakeDiarization()

    _install_fake_diarization_modules(monkeypatch, on_diarize_call=on_diarize_call)
    sys.modules["mlx_whisper"].transcribe = fake_transcribe

    transcribe.transcribe_meeting("fake.wav", "fake_hf_token", diarize_device="cpu")

    assert offline_flag_at["asr"] is None
    assert offline_flag_at["diarize"] == "1"
    os.environ.pop("HF_HUB_OFFLINE", None)


def test_transcribe_meeting_tightens_diarization_clustering_to_reduce_phantom_speakers(monkeypatch):
    """실제 회의 오디오로 재현 실험한 결과, pyannote 기본값(min_cluster_size=12)에서는
    또렷한 화자 3명 외에 잡음성 미세 클러스터가 여러 개(수십 초 미만) 더 잡혔는데,
    min_cluster_size=20으로 올리자 그 잡음성 클러스터 상당수가 실제 3명 화자로
    합쳐지고, 진짜 3명 화자의 총 발화량은 거의 그대로 보존됐다(정확도 훼손 없음).
    화자분리 파이프라인 생성 직후 이 값으로 instantiate해야 한다."""
    fake_pipeline = _install_fake_diarization_modules(monkeypatch)

    transcribe.transcribe_meeting("fake.wav", "fake_hf_token", diarize_device="cpu")

    assert len(fake_pipeline.instantiate_calls) == 1
    params = fake_pipeline.instantiate_calls[0]
    assert params["clustering"]["min_cluster_size"] == transcribe.DIARIZATION_MIN_CLUSTER_SIZE
    os.environ.pop("HF_HUB_OFFLINE", None)


def test_transcribe_meeting_passes_glossary_as_initial_prompt(monkeypatch, tmp_path):
    """실사용에서 Whisper가 도메인 용어를 잘못 알아듣는 문제(예: "GSPY" -> 실제로는
    "GS 편의점")가 관측됐다. glossary_path가 주어지면 그 내용을 mlx_whisper.transcribe의
    initial_prompt로 넘겨서 인식 정확도를 올려야 한다."""
    glossary = tmp_path / "glossary.txt"
    glossary.write_text("GS편의점\n", encoding="utf-8")

    _install_fake_diarization_modules(monkeypatch)
    captured = {}

    def fake_transcribe(*a, **k):
        captured.update(k)
        return {"segments": []}

    sys.modules["mlx_whisper"].transcribe = fake_transcribe

    transcribe.transcribe_meeting("fake.wav", "fake_hf_token", diarize_device="cpu",
                                   glossary_path=glossary)

    assert captured.get("initial_prompt") is not None
    assert "GS편의점" in captured["initial_prompt"]
    os.environ.pop("HF_HUB_OFFLINE", None)


def test_transcribe_meeting_no_glossary_path_means_no_initial_prompt(monkeypatch):
    """glossary_path를 안 주면(기존 호출부와 하위 호환) initial_prompt 없이 평소대로 동작."""
    _install_fake_diarization_modules(monkeypatch)
    captured = {}

    def fake_transcribe(*a, **k):
        captured.update(k)
        return {"segments": []}

    sys.modules["mlx_whisper"].transcribe = fake_transcribe

    transcribe.transcribe_meeting("fake.wav", "fake_hf_token", diarize_device="cpu")

    assert captured.get("initial_prompt") is None
    os.environ.pop("HF_HUB_OFFLINE", None)


def test_transcribe_lecture_passes_glossary_as_initial_prompt(monkeypatch, tmp_path):
    glossary = tmp_path / "glossary.txt"
    glossary.write_text("브랜드A\n", encoding="utf-8")

    fake_mlx_whisper = types.ModuleType("mlx_whisper")
    captured = {}

    def fake_transcribe(*a, **k):
        captured.update(k)
        return {"text": "결과"}

    fake_mlx_whisper.transcribe = fake_transcribe
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake_mlx_whisper)

    transcribe.transcribe_lecture("fake.wav", glossary_path=glossary)

    assert captured.get("initial_prompt") is not None
    assert "브랜드A" in captured["initial_prompt"]
