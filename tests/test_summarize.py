import json

import summarize as summarize_module
from summarize import (
    _has_any_timestamp,
    _parse_agenda_response,
    _slice_transcript_by_time,
    _tiled_slice_bounds,
)


def test_meeting_system_prompt_forbids_hanja():
    """실사용에서 요약 AI(qwen3-coder, 중국계 모델)가 '중심议题로 다뤄졌다'처럼
    한국어 문장에 한자를 섞어 쓰는 게 관측됐다. 순수 한국어만 쓰라고 명시해야 한다."""
    assert "한자" in summarize_module.MEETING_SYSTEM_PROMPT
    assert "섞" in summarize_module.MEETING_SYSTEM_PROMPT or "쓰지 마" in summarize_module.MEETING_SYSTEM_PROMPT


def test_lecture_system_prompt_forbids_hanja():
    assert "한자" in summarize_module.LECTURE_SYSTEM_PROMPT


def test_meeting_system_prompt_instructs_skip_ambiguous_segments():
    """실사용에서 요약 AI가 인식 오류로 문법이 안 맞는 애매한 구간("...추위 옛날...")을
    억지로 그럴듯하게 해석해서("상대적인 추위에 대해 질문함") 원문에 없는 내용을
    지어낸 사례가 관측됐다. 애매한 구간은 억지로 해석하지 말고 생략하라고 명시해야 한다."""
    assert "애매" in summarize_module.MEETING_SYSTEM_PROMPT or "인식 오류" in summarize_module.MEETING_SYSTEM_PROMPT


def test_lecture_system_prompt_instructs_skip_ambiguous_segments():
    assert "애매" in summarize_module.LECTURE_SYSTEM_PROMPT or "인식 오류" in summarize_module.LECTURE_SYSTEM_PROMPT


def test_parse_agenda_response_valid_multiple():
    content = ('[{"title": "A", "start_sec": 0, "end_sec": 100}, '
               '{"title": "B", "start_sec": 100, "end_sec": 200}]')

    result = _parse_agenda_response(content)

    assert result == [
        {"title": "A", "start_sec": 0, "end_sec": 100},
        {"title": "B", "start_sec": 100, "end_sec": 200},
    ]


def test_parse_agenda_response_single_agenda():
    content = '[{"title": "전체", "start_sec": 0, "end_sec": 1800}]'

    result = _parse_agenda_response(content)

    assert result == [{"title": "전체", "start_sec": 0, "end_sec": 1800}]


def test_parse_agenda_response_malformed_json_falls_back():
    result = _parse_agenda_response("이건 JSON이 아님, 그냥 설명이야")

    assert result == [{"title": None, "start_sec": 0, "end_sec": 10 ** 9}]


def test_parse_agenda_response_empty_array_falls_back():
    result = _parse_agenda_response("[]")

    assert result == [{"title": None, "start_sec": 0, "end_sec": 10 ** 9}]


def test_parse_agenda_response_inverted_timestamps_falls_back():
    content = '[{"title": "A", "start_sec": 100, "end_sec": 50}]'

    result = _parse_agenda_response(content)

    assert result == [{"title": None, "start_sec": 0, "end_sec": 10 ** 9}]


def test_parse_agenda_response_non_integer_seconds_falls_back():
    content = '[{"title": "A", "start_sec": "00:00", "end_sec": "01:00"}]'

    result = _parse_agenda_response(content)

    assert result == [{"title": None, "start_sec": 0, "end_sec": 10 ** 9}]


def test_parse_agenda_response_bool_start_sec_falls_back():
    content = '[{"title": "A", "start_sec": true, "end_sec": 100}]'

    result = _parse_agenda_response(content)

    assert result == [{"title": None, "start_sec": 0, "end_sec": 10 ** 9}]


def test_parse_agenda_response_bool_end_sec_falls_back():
    content = '[{"title": "A", "start_sec": 0, "end_sec": false}]'

    result = _parse_agenda_response(content)

    assert result == [{"title": None, "start_sec": 0, "end_sec": 10 ** 9}]


def test_segment_agendas_timeout_falls_back_to_single_agenda(monkeypatch):
    """summarize()의 다른 모든 LLM 호출 경로(_summarize_one, research.py 전체)는
    네트워크/타임아웃 실패를 잡아서 폴백하는데, segment_agendas만 예외가 그대로
    새어나가 이미 끝난(비싼) 전사/화자분리 이후에 전체 실행이 중단될 수 있었다
    (독립 검토에서 발견). 안건 판단 자체가 실패해도 안건 1개(전체 구간)로 폴백해서
    나머지 요약 파이프라인은 계속 진행되어야 한다."""
    def raise_timeout(*a, **k):
        raise summarize_module.requests.exceptions.Timeout("타임아웃")

    monkeypatch.setattr(summarize_module.requests, "post", raise_timeout)

    result = summarize_module.segment_agendas("전사 텍스트")

    assert result == [{"title": None, "start_sec": 0, "end_sec": 10 ** 9}]


def test_segment_agendas_connection_error_falls_back_to_single_agenda(monkeypatch):
    def raise_connection_error(*a, **k):
        raise summarize_module.requests.exceptions.ConnectionError("연결 실패")

    monkeypatch.setattr(summarize_module.requests, "post", raise_connection_error)

    result = summarize_module.segment_agendas("전사 텍스트")

    assert result == [{"title": None, "start_sec": 0, "end_sec": 10 ** 9}]


def test_slice_transcript_by_time_filters_range():
    transcript = ("[00:05] [SPEAKER_00] 첫줄\n"
                  "[00:30] [SPEAKER_01] 둘째줄\n"
                  "[01:10] [SPEAKER_00] 셋째줄")

    result = _slice_transcript_by_time(transcript, 0, 60)

    assert result == "[00:05] [SPEAKER_00] 첫줄\n[00:30] [SPEAKER_01] 둘째줄"


def test_slice_transcript_by_time_handles_hour_format():
    transcript = "[59:50] [SPEAKER_00] 전반부\n[1:00:10] [SPEAKER_01] 후반부"

    result = _slice_transcript_by_time(transcript, 3600, 10 ** 9)

    assert result == "[1:00:10] [SPEAKER_01] 후반부"


def test_slice_transcript_by_time_excludes_lines_without_timestamp():
    transcript = ("[00:05] [SPEAKER_00] 첫줄\n"
                  "타임스탬프 없는 줄\n"
                  "[00:30] [SPEAKER_01] 둘째줄")

    result = _slice_transcript_by_time(transcript, 0, 60)

    assert result == "[00:05] [SPEAKER_00] 첫줄\n[00:30] [SPEAKER_01] 둘째줄"
    assert "타임스탬프 없는 줄" not in result


def test_has_any_timestamp_true():
    assert _has_any_timestamp("[00:05] [SPEAKER_00] 안녕") is True


def test_has_any_timestamp_false():
    assert _has_any_timestamp("[SPEAKER_00] 안녕 (타임스탬프 없음)") is False


def test_summarize_one_streams_and_accumulates_content(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            yield json.dumps({"message": {"content": "안"}}).encode("utf-8")
            yield json.dumps({"message": {"content": "녕"}}).encode("utf-8")
            yield b'{"done": true}'

    monkeypatch.setattr(summarize_module.requests, "post", lambda *a, **k: FakeResponse())

    result = summarize_module._summarize_one("전사", "meeting", "model", "host", 60,
                                              show_progress=False)

    assert result == "안녕"


def test_summarize_one_skips_empty_and_malformed_lines(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            yield b""
            yield b"not valid json"
            yield json.dumps({"message": {"content": "정상"}}).encode("utf-8")
            yield b'{"done": true}'

    monkeypatch.setattr(summarize_module.requests, "post", lambda *a, **k: FakeResponse())

    result = summarize_module._summarize_one("전사", "meeting", "model", "host", 60,
                                              show_progress=False)

    assert result == "정상"


def test_contains_hanja_detects_chinese_character():
    """실사용에서 요약 AI가 '중심议题로 다뤄졌다'처럼 한자를 섞어 쓰는 게 관측됐다.
    프롬프트로 막아뒀지만, 그래도 새는 경우를 감지할 안전장치가 필요하다."""
    assert summarize_module._contains_hanja("중심议题로 다뤄졌다") is True


def test_contains_hanja_pure_korean_returns_false():
    assert summarize_module._contains_hanja("정상적인 한국어 문장입니다") is False


def test_summarize_one_logs_warning_when_hanja_leaks_into_output(monkeypatch, caplog):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            yield json.dumps({"message": {"content": "중심议题로 다뤄짐"}}).encode("utf-8")
            yield b'{"done": true}'

    monkeypatch.setattr(summarize_module.requests, "post", lambda *a, **k: FakeResponse())

    with caplog.at_level("WARNING"):
        result = summarize_module._summarize_one("전사", "meeting", "model", "host", 60,
                                                  show_progress=False)

    assert result == "중심议题로 다뤄짐"
    assert any("한자" in record.message for record in caplog.records)


def test_summarize_one_no_warning_for_pure_korean_output(monkeypatch, caplog):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            yield json.dumps({"message": {"content": "정상 요약"}}).encode("utf-8")
            yield b'{"done": true}'

    monkeypatch.setattr(summarize_module.requests, "post", lambda *a, **k: FakeResponse())

    with caplog.at_level("WARNING"):
        summarize_module._summarize_one("전사", "meeting", "model", "host", 60,
                                        show_progress=False)

    assert not any("한자" in record.message for record in caplog.records)


def test_summarize_one_stops_iterating_at_done_marker(monkeypatch):
    """done 마커를 만나면 그 즉시 순회를 멈춰야 한다 — 계속 순회하면 서버가 스트림을
    끝내지 않는 이상 무한정 기다리게 될 수 있다."""
    def line_generator():
        yield json.dumps({"message": {"content": "정상"}}).encode("utf-8")
        yield b'{"done": true}'
        raise AssertionError("done 마커 이후에는 더 이상 순회하면 안 됨")

    class FakeResponse:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            return line_generator()

    monkeypatch.setattr(summarize_module.requests, "post", lambda *a, **k: FakeResponse())

    result = summarize_module._summarize_one("전사", "meeting", "model", "host", 60,
                                              show_progress=False)

    assert result == "정상"


def test_summarize_meeting_single_agenda_skips_split(monkeypatch):
    monkeypatch.setattr(summarize_module, "segment_agendas",
                         lambda *a, **k: [{"title": None, "start_sec": 0, "end_sec": 10 ** 9}])
    calls = []

    def fake_summarize_one(transcript_text, mode, model, host, timeout, show_progress):
        calls.append(transcript_text)
        return "요약결과"

    monkeypatch.setattr(summarize_module, "_summarize_one", fake_summarize_one)

    transcript = "[00:05] [SPEAKER_00] 안녕하세요"
    result = summarize_module.summarize(transcript, "meeting", show_progress=False)

    assert result == "요약결과"
    assert calls == [transcript]


def test_summarize_meeting_multi_agenda_builds_sections(monkeypatch):
    monkeypatch.setattr(summarize_module, "segment_agendas", lambda *a, **k: [
        {"title": "안건A", "start_sec": 0, "end_sec": 60},
        {"title": "안건B", "start_sec": 60, "end_sec": 120},
    ])
    monkeypatch.setattr(summarize_module, "_summarize_one",
                         lambda transcript_text, *a, **k: f"[요약:{transcript_text.strip()}]")

    transcript = ("[00:05] [SPEAKER_00] 첫부분 첫줄\n[00:10] [SPEAKER_01] 첫부분 둘째줄\n"
                  "[01:05] [SPEAKER_01] 둘째부분 첫줄\n[01:10] [SPEAKER_00] 둘째부분 둘째줄")
    result = summarize_module.summarize(transcript, "meeting", show_progress=False)

    assert "## 안건 1: 안건A (00:00~01:00)" in result
    assert "## 안건 2: 안건B (01:00~02:00)" in result
    assert "[요약:[00:05] [SPEAKER_00] 첫부분 첫줄\n[00:10] [SPEAKER_01] 첫부분 둘째줄]" in result
    assert "[요약:[01:05] [SPEAKER_01] 둘째부분 첫줄\n[01:10] [SPEAKER_00] 둘째부분 둘째줄]" in result


def test_summarize_meeting_missing_title_does_not_duplicate_agenda_label(monkeypatch):
    """LLM이 안건 제목을 안 주면(title: None) '## 안건 1: 안건 1'처럼 폴백 라벨이
    두 번 겹쳐 찍히면 안 된다 — 번호만 한 번 보여야 한다. (안건이 1개뿐이면 분리
    없이 통짜로 요약하는 경로를 타므로, 이 버그가 실제로 나타나는 다중 안건 경로를
    타도록 안건을 2개 준다.)"""
    monkeypatch.setattr(summarize_module, "segment_agendas", lambda *a, **k: [
        {"title": None, "start_sec": 0, "end_sec": 60},
        {"title": "둘째안건", "start_sec": 60, "end_sec": 120},
    ])
    monkeypatch.setattr(summarize_module, "_summarize_one",
                         lambda transcript_text, *a, **k: "요약")

    transcript = ("[00:05] [SPEAKER_00] 발화\n[00:10] [SPEAKER_01] 발화2\n"
                  "[01:05] [SPEAKER_00] 발화3\n[01:10] [SPEAKER_01] 발화4")
    result = summarize_module.summarize(transcript, "meeting", show_progress=False)

    assert "안건 1: 안건 1" not in result
    assert "## 안건 1 (00:00~01:00)" in result


def test_summarize_meeting_no_timestamps_skips_segmentation(monkeypatch):
    called = {"segment_agendas": False}

    def fake_segment_agendas(*a, **k):
        called["segment_agendas"] = True
        return []

    monkeypatch.setattr(summarize_module, "segment_agendas", fake_segment_agendas)
    monkeypatch.setattr(summarize_module, "_summarize_one",
                         lambda transcript_text, *a, **k: "요약결과")

    transcript = "[SPEAKER_00] 타임스탬프 없는 전사"
    result = summarize_module.summarize(transcript, "meeting", show_progress=False)

    assert result == "요약결과"
    assert called["segment_agendas"] is False


def test_summarize_lecture_mode_unaffected(monkeypatch):
    def fail_if_called(*a, **k):
        raise AssertionError("lecture 모드에서는 segment_agendas가 호출되면 안 됨")

    monkeypatch.setattr(summarize_module, "segment_agendas", fail_if_called)
    monkeypatch.setattr(summarize_module, "_summarize_one",
                         lambda transcript_text, *a, **k: "강의노트")

    result = summarize_module.summarize("[00:05] 강의 내용", "lecture", show_progress=False)

    assert result == "강의노트"


def test_summarize_meeting_skips_empty_agenda_slice(monkeypatch):
    """안건 경계가 실제 발화 구간과 어긋나 한 안건의 슬라이스가 0줄이 되면,
    그 안건만 건너뛰고 나머지 안건은 정상적으로 요약되어야 한다."""
    monkeypatch.setattr(summarize_module, "segment_agendas", lambda *a, **k: [
        {"title": "빈안건", "start_sec": 1000, "end_sec": 2000},
        {"title": "실제안건", "start_sec": 0, "end_sec": 60},
    ])
    monkeypatch.setattr(summarize_module, "_summarize_one",
                         lambda transcript_text, *a, **k: f"[요약:{transcript_text.strip()}]")

    transcript = "[00:05] [SPEAKER_00] 첫 발화\n[00:10] [SPEAKER_01] 둘째 발화"
    result = summarize_module.summarize(transcript, "meeting", show_progress=False)

    assert "빈안건" not in result
    assert "## 안건 1: 실제안건 (00:00~01:00)" in result
    assert "[요약:[00:05] [SPEAKER_00] 첫 발화\n[00:10] [SPEAKER_01] 둘째 발화]" in result


def test_summarize_meeting_skips_near_empty_agenda_slice(monkeypatch):
    """LLM이 안건 경계(end_sec)를 실제 녹음 길이보다 길게 잘못 계산하면, 슬라이스가
    완전히 비어있진 않지만(0줄은 아님) 발화가 한 줄뿐인 경우가 생길 수 있다. 그 빈약한
    데이터로 LLM이 그럴듯한 내용을 지어내는 것을 막기 위해, 최소 줄 수 미달 슬라이스도
    빈 슬라이스와 동일하게 건너뛰어야 한다."""
    monkeypatch.setattr(summarize_module, "segment_agendas", lambda *a, **k: [
        {"title": "실제안건", "start_sec": 0, "end_sec": 60},
        {"title": "거의빈안건", "start_sec": 3540, "end_sec": 5940},
    ])
    monkeypatch.setattr(summarize_module, "_summarize_one",
                         lambda transcript_text, *a, **k: f"[요약:{transcript_text.strip()}]")

    transcript = ("[00:05] [SPEAKER_00] 첫 발화\n[00:10] [SPEAKER_01] 둘째 발화\n"
                  "[59:05] [SPEAKER_00] 녹음 끝자락의 한 마디")
    result = summarize_module.summarize(transcript, "meeting", show_progress=False)

    assert "거의빈안건" not in result
    assert "## 안건 1: 실제안건 (00:00~01:00)" in result


def test_summarize_meeting_near_empty_slice_content_merged_not_dropped(monkeypatch):
    """min_lines 미달이라 자기 안건으로는 못 서더라도, 그 실제 발화 내용 자체가
    통째로 사라지면 안 된다 (독립 검토에서 발견: _tiled_slice_bounds로 빈틈은 없앴지만
    이 최소-줄수 필터가 여전히 내용을 버리고 있었음). 시간상 직전에 성공한 안건에
    합쳐져서 최소한 문서 어딘가에는 남아야 한다."""
    monkeypatch.setattr(summarize_module, "segment_agendas", lambda *a, **k: [
        {"title": "실제안건", "start_sec": 0, "end_sec": 60},
        {"title": "거의빈안건", "start_sec": 3540, "end_sec": 5940},
    ])
    captured = []

    def fake_summarize_one(transcript_text, *a, **k):
        captured.append(transcript_text)
        return "요약"

    monkeypatch.setattr(summarize_module, "_summarize_one", fake_summarize_one)

    transcript = ("[00:05] [SPEAKER_00] 첫 발화\n[00:10] [SPEAKER_01] 둘째 발화\n"
                  "[59:05] [SPEAKER_00] 녹음 끝자락의 한 마디")
    summarize_module.summarize(transcript, "meeting", show_progress=False)

    assert len(captured) == 1
    assert "녹음 끝자락의 한 마디" in captured[0]


def test_tiled_slice_bounds_fills_gap_between_agendas():
    """LLM이 준 안건 사이에 빈틈(예: A는 0~100초, B는 200~300초)이 있으면, 100~200초
    구간의 발화는 원래 경계로는 어느 안건 슬라이스에도 안 들어가 최종 문서에서
    통째로 사라진다. 슬라이싱용 경계는 그 빈틈이 없도록(다음 안건 시작 전까지)
    넓혀야 한다."""
    agendas = [
        {"title": "A", "start_sec": 0, "end_sec": 100},
        {"title": "B", "start_sec": 200, "end_sec": 300},
    ]

    result = _tiled_slice_bounds(agendas)

    assert result == [(0, 200), (200, 10 ** 9)]


def test_tiled_slice_bounds_single_agenda_extends_to_infinity():
    """안건이 하나뿐이면 첫 안건이자 마지막 안건이므로, 시작은 0부터
    끝은 사실상 무한대까지로 넓혀서 꼬리 구간 발화도 놓치지 않는다."""
    agendas = [{"title": "전체", "start_sec": 0, "end_sec": 1800}]

    result = _tiled_slice_bounds(agendas)

    assert result == [(0, 10 ** 9)]


def test_tiled_slice_bounds_handles_out_of_order_input():
    """segment_agendas가 시간순이 아니게(빈 안건이 먼저 오는 등) 줄 수도 있으므로,
    시간순으로 계산하되 반환은 입력과 같은 순서를 유지해야 한다
    (호출부가 agendas 리스트와 zip해서 쓰기 때문)."""
    agendas = [
        {"title": "B", "start_sec": 200, "end_sec": 300},
        {"title": "A", "start_sec": 0, "end_sec": 100},
    ]

    result = _tiled_slice_bounds(agendas)

    assert result == [(200, 10 ** 9), (0, 200)]


def test_summarize_meeting_gap_between_agendas_not_dropped(monkeypatch):
    """통합 테스트: 안건 사이 빈틈에 있는 실제 발화가 두 안건 중 하나의 요약 입력에는
    반드시 포함되어야 한다 (어느 쪽에도 안 들어가고 사라지면 안 됨)."""
    monkeypatch.setattr(summarize_module, "segment_agendas", lambda *a, **k: [
        {"title": "A", "start_sec": 0, "end_sec": 100},
        {"title": "B", "start_sec": 200, "end_sec": 300},
    ])
    monkeypatch.setattr(summarize_module, "_summarize_one",
                         lambda transcript_text, *a, **k: f"[요약:{transcript_text.strip()}]")

    transcript = ("[00:05] [SPEAKER_00] A구간 발화\n"
                  "[02:30] [SPEAKER_00] 빈틈 구간 발화\n"
                  "[03:30] [SPEAKER_00] B구간 발화")
    result = summarize_module.summarize(transcript, "meeting", show_progress=False)

    assert "빈틈 구간 발화" in result


def test_summarize_meeting_all_slices_empty_falls_back_to_single_summary(monkeypatch):
    """모든 안건의 슬라이스가 0줄이 되는 극단적인 경우, 안건 분리를 포기하고
    전체 전사문을 통짜로 한 번만 요약한다."""
    monkeypatch.setattr(summarize_module, "segment_agendas", lambda *a, **k: [
        {"title": "빈안건1", "start_sec": 1000, "end_sec": 2000},
        {"title": "빈안건2", "start_sec": 3000, "end_sec": 4000},
    ])
    calls = []

    def fake_summarize_one(transcript_text, mode, model, host, timeout, show_progress):
        calls.append(transcript_text)
        return "전체요약"

    monkeypatch.setattr(summarize_module, "_summarize_one", fake_summarize_one)

    transcript = "[00:05] [SPEAKER_00] 유일한 발화"
    result = summarize_module.summarize(transcript, "meeting", show_progress=False)

    assert result == "전체요약"
    assert calls == [transcript]
