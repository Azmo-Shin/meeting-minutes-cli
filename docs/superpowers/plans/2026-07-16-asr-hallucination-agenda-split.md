# ASR 할루시네이션 필터 + 안건별 요약 분리 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** MLX Whisper의 반복 할루시네이션(무음/잡음 구간에서 같은 구절을 수백 번 반복 생성)을 걸러내고, 한 녹음에 여러 안건이 섞인 회의는 안건별로 나눠서 요약하도록 `meeting-minutes` 파이프라인을 확장한다.

**Architecture:** `transcribe.py`의 ASR 직후 단계에 반복-감지 후처리 필터를 추가하고, `summarize.py`의 `summarize()`를 "안건 경계 판단(LLM) → 안건별 슬라이스 → 안건별 요약 → 조립"으로 확장한다. 안건이 1개뿐이거나 판단이 실패하면 기존과 동일한 단일요약 경로로 폴백해 회귀를 막는다.

**Tech Stack:** Python 3.9, mlx-whisper, requests(Ollama HTTP API), pytest(신규 dev 의존성)

**Spec:** `docs/superpowers/specs/2026-07-16-asr-hallucination-agenda-split-design.md`

## Global Constraints

- 완전 로컬/오프라인 동작 유지 — 외부 API 호출 추가 금지 (기존 Ollama/DuckDuckGo 이외)
- 단일 안건 회의(대다수 케이스)는 기존 출력과 **바이트 단위로 동일**해야 함 (회귀 없음)
- `lecture` 모드는 이번 변경 범위 밖 — 어떤 함수도 lecture 경로의 동작을 바꾸면 안 됨
- `summarize()`의 공개 시그니처(`transcript_text, mode, model, host, timeout, show_progress`)는 변경 금지 — `main.py`는 이 계획에서 수정하지 않음
- 반복 할루시네이션 판정: **반복횟수 ≥ 10회 AND (반복 단위 글자수 × 반복횟수) ≥ 100자** 두 조건 모두 충족 시에만 축약
- 안건 경계는 **초 단위 정수**(`start_sec`/`end_sec`)로만 주고받음 — MM:SS 문자열 파싱/생성은 표시 시점(`format_timestamp`)에서만 수행

---

## File Structure

- Modify: `transcribe.py` — 반복 할루시네이션 필터 추가, `_format_timestamp` → `format_timestamp` 공개 전환
- Modify: `summarize.py` — 안건 분리(`segment_agendas`, `_parse_agenda_response`, `_slice_transcript_by_time`, `_has_any_timestamp`) 추가, 기존 요약 로직을 `_summarize_one`으로 추출, `summarize()`를 오케스트레이터로 확장
- Create: `requirements-dev.txt` — pytest
- Create: `conftest.py` (repo root, 빈 파일) — pytest가 루트를 rootdir로 인식해 `transcribe`/`summarize` 임포트가 되게 함
- Create: `tests/test_transcribe.py`
- Create: `tests/test_summarize.py`

---

### Task 1: 반복 할루시네이션 후처리 필터 (`transcribe.py`)

**Files:**
- Create: `requirements-dev.txt`
- Create: `conftest.py`
- Create: `tests/test_transcribe.py`
- Modify: `transcribe.py`

**Interfaces:**
- Produces: `_strip_repetition_hallucination(segments: list[dict], min_repeats: int = 10, min_repeated_chars: int = 100) -> list[dict]` — 다른 모든 태스크가 이 시그니처를 그대로 참조

- [ ] **Step 1: pytest dev 의존성 추가 및 설치**

`requirements-dev.txt` 생성:

```
pytest
```

설치:

```bash
cd <REPO> && .venv/bin/pip install -r requirements-dev.txt
```

Expected: `Successfully installed pytest-...`

- [ ] **Step 2: pytest 루트 임포트를 위한 conftest.py 생성**

`conftest.py` (repo root, 내용 없이 빈 파일):

```python
```

(빈 파일이면 pytest가 이 디렉토리를 rootdir로 인식해서 `transcribe.py`/`summarize.py`를 `tests/`에서 바로 임포트할 수 있게 됨)

- [ ] **Step 3: 실패하는 테스트 작성**

`tests/test_transcribe.py` 생성:

```python
from transcribe import _strip_repetition_hallucination


def _words(tokens):
    return [{"word": t, "start": i * 0.3, "end": i * 0.3 + 0.3} for i, t in enumerate(tokens)]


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
```

- [ ] **Step 4: 테스트 실패 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_transcribe.py -v
```

Expected: `ImportError: cannot import name '_strip_repetition_hallucination'` (5개 테스트 모두 ERROR)

- [ ] **Step 5: `_strip_repetition_hallucination` 구현**

`transcribe.py`의 `_diarize_with_progress` 함수 앞(43번째 줄, `_assign_speakers_to_segments` 정의 바로 위)에 추가:

```python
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
    짧은 정상 반복(예: '예. 예. 예.')은 글자수 기준 미달로 보존된다."""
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
        kept_words = words[:cutoff]
        new_text = "".join(w["word"] for w in kept_words) + " (반복 구간 자동 축약됨)"
        result.append({**seg, "words": kept_words, "text": new_text})
    return result
```

- [ ] **Step 6: 테스트 통과 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_transcribe.py -v
```

Expected: `5 passed`

- [ ] **Step 7: `transcribe_meeting()`에 배선**

`transcribe.py`의 기존 코드(127~132번째 줄 부근):

```python
    result = mlx_whisper.transcribe(audio_path, path_or_hf_repo=mlx_repo,
                                     language=language, word_timestamps=True)
    mlx_segments = result["segments"]
    n_words = sum(len(seg.get("words", [])) for seg in mlx_segments)
    print(f"  -> {time.time() - t0:.1f}s, 세그먼트 {len(mlx_segments)}개, 단어 {n_words}개",
          file=sys.stderr, flush=True)
```

다음으로 교체:

```python
    result = mlx_whisper.transcribe(audio_path, path_or_hf_repo=mlx_repo,
                                     language=language, word_timestamps=True,
                                     hallucination_silence_threshold=2.0)
    mlx_segments = _strip_repetition_hallucination(result["segments"])
    n_words = sum(len(seg.get("words", [])) for seg in mlx_segments)
    print(f"  -> {time.time() - t0:.1f}s, 세그먼트 {len(mlx_segments)}개, 단어 {n_words}개",
          file=sys.stderr, flush=True)
```

- [ ] **Step 8: 전체 테스트 재확인 후 커밋**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_transcribe.py -v
git add requirements-dev.txt conftest.py tests/test_transcribe.py transcribe.py
git commit -m "feat: add ASR repetition-hallucination filter"
```

Expected: `5 passed`, 커밋 성공

---

### Task 2: 안건 분리 파싱/검증 로직 (`summarize.py`)

**Files:**
- Create: `tests/test_summarize.py`
- Modify: `summarize.py`

**Interfaces:**
- Consumes: 없음 (순수 함수, Task 1과 독립)
- Produces:
  - `_parse_agenda_response(content: str) -> list[dict]` — 각 항목 `{"title": str|None, "start_sec": int, "end_sec": int}`. 실패 시 `[{"title": None, "start_sec": 0, "end_sec": 10**9}]`
  - `_has_any_timestamp(transcript_text: str) -> bool`
  - `_slice_transcript_by_time(transcript_text: str, start_sec: int, end_sec: int) -> str`
  - Task 3이 이 세 함수를 그대로 가져다 씀

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_summarize.py` 생성:

```python
from summarize import _has_any_timestamp, _parse_agenda_response, _slice_transcript_by_time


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


def test_has_any_timestamp_true():
    assert _has_any_timestamp("[00:05] [SPEAKER_00] 안녕") is True


def test_has_any_timestamp_false():
    assert _has_any_timestamp("[SPEAKER_00] 안녕 (타임스탬프 없음)") is False
```

- [ ] **Step 2: 테스트 실패 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_summarize.py -v
```

Expected: `ImportError: cannot import name '_has_any_timestamp'` (10개 테스트 모두 ERROR)

- [ ] **Step 3: 세 함수 구현**

`summarize.py` 상단 import에 `re` 추가 (7번째 줄 `import json` 다음):

```python
import json
import re
import sys
```

`SYSTEM_PROMPTS = {...}` 블록(50~53번째 줄) 뒤에 추가:

```python
SEGMENT_AGENDA_PROMPT = """너는 회의 전사("[MM:SS] [화자] 텍스트" 형식, 화자 분리 완료)를 읽고
명확히 구분되는 안건(주제)이 몇 개인지 판단하는 어시스턴트야.

각 안건마다 제목과 시작~종료 시각을 초 단위 정수로 계산해서, 반드시 JSON 배열로만 출력해
(다른 설명 붙이지 마). 형식: [{"title": "AI 활용 교육", "start_sec": 0, "end_sec": 1164}]

안건이 하나뿐이면 항목 1개짜리 배열로 출력해. 애매하면 안건을 억지로 나누지 말고 하나로 묶어."""

_TIMESTAMP_RE = re.compile(r"^\[(\d+):(\d{2})(?::(\d{2}))?\]")


def _timestamp_to_seconds(h_or_m: str, m_or_s: str, s: str | None) -> int:
    if s is None:
        return int(h_or_m) * 60 + int(m_or_s)
    return int(h_or_m) * 3600 + int(m_or_s) * 60 + int(s)


def _has_any_timestamp(transcript_text: str) -> bool:
    return any(_TIMESTAMP_RE.match(line) for line in transcript_text.split("\n"))


def _slice_transcript_by_time(transcript_text: str, start_sec: int, end_sec: int) -> str:
    """'[MM:SS]'/'[H:MM:SS]'로 시작하는 줄만 골라 [start_sec, end_sec) 구간에 속하는
    줄들을 남긴다. 타임스탬프 없는 줄은 그대로 통과시킨다."""
    kept = []
    for line in transcript_text.split("\n"):
        m = _TIMESTAMP_RE.match(line)
        if not m:
            kept.append(line)
            continue
        sec = _timestamp_to_seconds(*m.groups())
        if start_sec <= sec < end_sec:
            kept.append(line)
    return "\n".join(kept)


def _parse_agenda_response(content: str) -> list[dict]:
    """LLM 응답에서 안건 JSON 배열을 파싱/검증한다. 실패하거나 형식이 이상하면
    안건 1개(전체 구간, end_sec는 사실상 무한대인 정수 센티널)로 폴백한다."""
    fallback = [{"title": None, "start_sec": 0, "end_sec": 10 ** 9}]

    start, end = content.find("["), content.rfind("]")
    if start == -1 or end == -1:
        return fallback
    try:
        agendas = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        return fallback
    if not isinstance(agendas, list) or not agendas:
        return fallback

    validated = []
    for a in agendas:
        if not isinstance(a, dict):
            return fallback
        start_sec, end_sec = a.get("start_sec"), a.get("end_sec")
        if isinstance(start_sec, bool) or isinstance(end_sec, bool):
            return fallback
        if not isinstance(start_sec, (int, float)) or not isinstance(end_sec, (int, float)):
            return fallback
        start_sec, end_sec = int(start_sec), int(end_sec)
        if start_sec < 0 or end_sec <= start_sec:
            return fallback
        validated.append({"title": a.get("title"), "start_sec": start_sec, "end_sec": end_sec})
    return validated
```

(`isinstance(x, bool)` 체크를 넣은 이유: Python에서 `bool`은 `int`의 서브클래스라서, LLM이 실수로 `true`/`false`를 반환해도 `isinstance(x, (int, float))` 체크를 통과해버리는 걸 막기 위함)

- [ ] **Step 4: 테스트 통과 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_summarize.py -v
```

Expected: `10 passed`

- [ ] **Step 5: 커밋**

```bash
cd <REPO> && git add summarize.py tests/test_summarize.py
git commit -m "feat: add agenda-boundary parsing/validation and time-based transcript slicing"
```

---

### Task 3: `segment_agendas` + `_summarize_one` 리팩터 + `summarize()` 오케스트레이션

**Files:**
- Modify: `transcribe.py` (`_format_timestamp` → `format_timestamp` 공개 전환)
- Modify: `summarize.py`
- Modify: `tests/test_summarize.py`

**Interfaces:**
- Consumes: Task 1의 없음, Task 2의 `_parse_agenda_response`/`_has_any_timestamp`/`_slice_transcript_by_time`, `transcribe.format_timestamp(seconds: float) -> str`
- Produces:
  - `segment_agendas(transcript_text: str, model: str = "qwen3-coder:30b", host: str = "http://localhost:11434") -> list[dict]`
  - `_summarize_one(transcript_text: str, mode: str, model: str, host: str, timeout: int, show_progress: bool) -> str` (기존 `summarize()` 로직 그대로 이름만 변경)
  - `summarize(...)` 공개 시그니처는 기존과 동일 (`main.py`에서 그대로 사용, 수정 불필요)

- [ ] **Step 1: `transcribe.py`의 `_format_timestamp`를 `format_timestamp`로 공개 전환**

`transcribe.py` 163번째 줄:

```python
def _format_timestamp(seconds: float) -> str:
```

를 다음으로 교체:

```python
def format_timestamp(seconds: float) -> str:
```

같은 파일 184번째 줄의 호출부:

```python
            lines.append(f"[{_format_timestamp(run_start)}] [{current_speaker}] {text}")
```

를 다음으로 교체:

```python
            lines.append(f"[{format_timestamp(run_start)}] [{current_speaker}] {text}")
```

- [ ] **Step 2: 오케스트레이션 테스트 작성 (network 없이 monkeypatch로 분기 검증)**

`tests/test_summarize.py` 맨 위 import를 다음으로 교체:

```python
import summarize as summarize_module
from summarize import _has_any_timestamp, _parse_agenda_response, _slice_transcript_by_time
```

파일 맨 아래에 추가:

```python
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

    transcript = "[00:05] [SPEAKER_00] 첫부분\n[01:05] [SPEAKER_01] 둘째부분"
    result = summarize_module.summarize(transcript, "meeting", show_progress=False)

    assert "## 안건 1: 안건A (00:00~01:00)" in result
    assert "## 안건 2: 안건B (01:00~02:00)" in result
    assert "[요약:[00:05] [SPEAKER_00] 첫부분]" in result
    assert "[요약:[01:05] [SPEAKER_01] 둘째부분]" in result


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

    transcript = "[00:05] [SPEAKER_00] 유일한 발화"
    result = summarize_module.summarize(transcript, "meeting", show_progress=False)

    assert "빈안건" not in result
    assert "## 안건 1: 실제안건 (00:00~01:00)" in result
    assert "[요약:[00:05] [SPEAKER_00] 유일한 발화]" in result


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
```

- [ ] **Step 3: 테스트 실패 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_summarize.py -v
```

Expected: 기존 10개는 여전히 pass, 새 6개는 `AttributeError: module 'summarize' has no attribute 'segment_agendas'`로 실패

- [ ] **Step 4: `segment_agendas`, `_summarize_one` 구현 및 `summarize()` 오케스트레이션으로 교체**

`summarize.py`의 기존 `summarize()` 함수 전체(56~95번째 줄)를 다음으로 교체:

```python
def _summarize_one(transcript_text: str, mode: str, model: str, host: str,
                    timeout: int, show_progress: bool) -> str:
    """Ollama에 스트리밍으로 요청해서, show_progress=True면 생성되는 텍스트를
    실시간으로 stderr에 출력한다 (진행 상황 확인용). 반환값은 완성된 전체 텍스트."""
    response = requests.post(
        f"{host}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPTS[mode]},
                {"role": "user", "content": transcript_text},
            ],
            "stream": True,
        },
        timeout=timeout,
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
            if show_progress:
                print(piece, end="", file=sys.stderr, flush=True)
        if data.get("done"):
            break

    if show_progress:
        print(file=sys.stderr)  # 마지막 줄바꿈

    return "".join(chunks)


def segment_agendas(transcript_text: str, model: str = "qwen3-coder:30b",
                     host: str = "http://localhost:11434") -> list[dict]:
    """전사문에서 안건 경계를 LLM으로 판단. [{'title', 'start_sec', 'end_sec'}, ...] 반환.
    파싱/검증 실패 시 _parse_agenda_response가 안건 1개(전체 구간)로 폴백시킨다."""
    response = requests.post(f"{host}/api/chat", json={
        "model": model,
        "messages": [
            {"role": "system", "content": SEGMENT_AGENDA_PROMPT},
            {"role": "user", "content": transcript_text},
        ],
        "stream": False,
    }, timeout=180)
    response.raise_for_status()
    content = response.json()["message"]["content"]
    return _parse_agenda_response(content)


def summarize(transcript_text: str, mode: str, model: str = "qwen3-coder:30b",
              host: str = "http://localhost:11434", timeout: int = 600,
              show_progress: bool = True) -> str:
    """모드별로 정리. meeting 모드에서 안건이 2개 이상 감지되면 안건별로 나눠 요약한 뒤
    조립하고, 그 외(단일 안건/lecture/타임스탬프 없음)에는 기존과 동일하게 통짜로 정리한다."""
    if mode not in SYSTEM_PROMPTS:
        raise ValueError(f"알 수 없는 mode: {mode} (meeting/lecture 중 하나)")

    if mode != "meeting" or not _has_any_timestamp(transcript_text):
        return _summarize_one(transcript_text, mode, model, host, timeout, show_progress)

    agendas = segment_agendas(transcript_text, model, host)
    if len(agendas) <= 1:
        return _summarize_one(transcript_text, mode, model, host, timeout, show_progress)

    from transcribe import format_timestamp

    # 슬라이스가 빈 안건을 먼저 걸러낸 뒤 번호를 매긴다 (그래야 '안건 2'만 있고
    # '안건 1'은 없는 번호 누락 없이, 실제로 보여줄 것들만 1부터 순서대로 붙는다)
    non_empty = []
    for agenda in agendas:
        chunk = _slice_transcript_by_time(transcript_text, agenda["start_sec"], agenda["end_sec"])
        if chunk.strip():
            non_empty.append((agenda, chunk))

    if not non_empty:
        return _summarize_one(transcript_text, mode, model, host, timeout, show_progress)

    sections = []
    for i, (agenda, chunk) in enumerate(non_empty, start=1):
        title = agenda["title"] or f"안건 {i}"
        time_range = f"{format_timestamp(agenda['start_sec'])}~{format_timestamp(agenda['end_sec'])}"
        body = _summarize_one(chunk, mode, model, host, timeout, show_progress)
        sections.append(f"## 안건 {i}: {title} ({time_range})\n\n{body}")

    return "\n\n---\n\n".join(sections)
```

(`from transcribe import format_timestamp`를 함수 내부에서 import하는 이유: `summarize.py`는 지금까지 `transcribe.py`에 의존하지 않던 독립 모듈이었고, 이 의존은 안건 헤더 표시라는 좁은 용도로만 필요하기 때문에 모듈 최상단이 아니라 사용 지점에서 지역 import로 넣어 두 모듈 간 결합을 최소화한다.)

- [ ] **Step 5: 테스트 통과 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/ -v
```

Expected: `21 passed` (Task 1의 5개 + Task 2의 10개 + Task 3의 6개)

- [ ] **Step 6: 커밋**

```bash
cd <REPO> && git add summarize.py transcribe.py tests/test_summarize.py
git commit -m "feat: split meeting summaries by agenda when multiple topics are detected"
```

---

### Task 4: 수동 통합 검증 (실제 오디오 기준)

자동화 테스트가 아니라, 로컬 Ollama + 실제 녹음 파일로 전체 파이프라인을 검증하는 수동 단계다 (스펙의 "테스트 계획" 절 그대로).

**Files:** 없음 (검증만 수행)

- [ ] **Step 1: 반복필터 확인 — 260709 파일 재실행**

```bash
cd <REPO> && .venv/bin/python3 main.py \
  "<DATA>/음성 260709_162921.m4a" \
  --mode meeting --whisper-size small \
  --out /tmp/260709_after_fix.md --transcript-out /tmp/260709_after_fix.txt
```

확인할 것:
- `/tmp/260709_after_fix.txt`에서 34:13 부근에 "안녕하세요 여러분"이 더 이상 수십~수백 회 반복되지 않고 "(반복 구간 자동 축약됨)"으로 잘려 있는지
- 같은 파일에서 "예. 예. 예. 예. 예. 예. 예." 같은 정상 반복 발화가 여전히 온전히 남아 있는지 (grep으로 확인: `grep -c "예\. 예\." /tmp/260709_after_fix.txt`)

- [ ] **Step 2: 안건분리 확인 — 같은 260709 결과에서 확인**

`/tmp/260709_after_fix.md`를 열어 다음을 확인:
- "## 안건 1: ... / ## 안건 2: ..." 형태로 섹션이 분리되어 나오는지
- 안건 1은 "AI 활용 교육/AI랩" 관련, 안건 2는 "상권분석 모델" 관련 내용으로 자연스럽게 갈리는지

- [ ] **Step 3: 회귀 확인 — 회의_260716(단일 안건) 재실행**

```bash
cd <REPO> && .venv/bin/python3 main.py \
  "<DATA>/회의_260716.m4a" \
  --mode meeting --whisper-size small \
  --out /tmp/회의_260716_after_fix.md
```

확인할 것:
- `## 안건` 헤더 없이, 이전과 동일한 단일 요약 형태(## 요약 / ## 참석자별 주요 발언 / ## 논의 내용 / ## 결정 사항 / ## 향후 업무)로 나오는지
- 이전 실행 결과(`/tmp/회의_260716_hour_retest.md`)와 내용상 동등한 수준인지 (완전히 동일한 텍스트일 필요는 없음 — LLM 생성이라 매번 표현이 조금씩 다를 수 있음. 구조와 핵심 내용이 같은지만 확인)
