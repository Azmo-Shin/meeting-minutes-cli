# 대화형 회의록 변환 에이전트 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `meeting-minutes`에 Ollama(`gemma4:26b`)와 자연어로 대화하며 파일선택→모드→화자수확인→자료조사 여부를 진행하는 대화형 진입점을 추가하고, 이를 `2026_07_test`와 같은 폴더트리 구조의 신규 배포본 `2026_07_stt`로 내보낸다.

**Architecture:** 대화의 "무엇을 물을지/어떤 순서로 진행할지"는 파이썬 코드(`interactive_main.py`)가 고정하고, `chat_agent.py`가 각 단계의 질문 문구 생성과 사용자 자유 답변의 해석만 Ollama(`gemma4:26b`)에 위임한다. 화자수는 디아라이제이션 실행 **전에** 먼저 물어서 힌트로 사용하고, 실행 후 실제 감지 결과와 대조해 불일치 시 최대 1회 재확인한다. 화자분리(pyannote) 모델 캐시 존재를 매 실행마다 확인해 없으면 인터넷 연결 시 받아오고, 그 뒤로는 `HF_HUB_OFFLINE=1`로 완전 오프라인을 구조적으로 보장한다(`--research` 제외).

**Tech Stack:** Python 3.9, requests(Ollama HTTP API), huggingface_hub(캐시 확인/다운로드), pytest(기존 인프라 재사용)

**Spec:** `docs/superpowers/specs/2026-07-22-interactive-conversational-agent-design.md`

## Global Constraints

- `--research`를 켜지 않는 한 완전 오프라인 동작 유지 (화자분리의 HF 네트워크 확인 요청까지 차단)
- 대화 흐름의 단계 순서는 파이썬 코드가 고정 — LLM은 질문 표현과 답변 해석만 수행, 자율적으로 도구를 선택/호출하지 않음
- `meeting-minutes`가 소스 오브 트루스(git 저장소, TDD 테스트) — `2026_07_stt`는 배포 복사본이며 새 로직을 직접 작성하지 않음
- 화자수 불일치 후 재실행은 최대 1회
- Gemma의 답변 해석 실패 시 재질문은 최대 3회, 초과 시 규칙 기반 입력으로 폴백
- `2026_07_test` 폴더 자체는 수정하지 않음 (읽기만, 복사 원본으로만 사용)
- Python 3.9 이상 (기존 `env_check.py` 기준과 동일), 기존 `meeting-minutes/.venv`를 그대로 재사용 (신규 venv 생성 안 함 — `2026_07_test/02.script`의 필수 패키지가 `meeting-minutes/requirements.txt`의 부분집합임을 확인함)

---

## File Structure

- Create: `meeting-minutes/diarization_cache.py` — 화자분리 모델 캐시 확인/다운로드
- Modify: `meeting-minutes/transcribe.py` — `count_unique_speakers()` 추가
- Create: `meeting-minutes/chat_agent.py` — Ollama(gemma4:26b) 대화 헬퍼
- Create: `meeting-minutes/config.py` — `2026_07_test/02.script/config.py` 기반, 디렉토리 생성만 `ensure_dirs()`로 분리 (import 시점 부작용 방지)
- Create: `meeting-minutes/env_check.py` — `2026_07_test/02.script/env_check.py` 기반 + 캐시확인 연동
- Create: `meeting-minutes/interactive_main.py` — 대화형 진입점
- Create: `meeting-minutes/tests/test_transcribe_speaker_count.py`
- Create: `meeting-minutes/tests/test_diarization_cache.py`
- Create: `meeting-minutes/tests/test_chat_agent.py`
- Create: `meeting-minutes/tests/test_config.py`
- Create: `meeting-minutes/tests/test_env_check.py`
- Create: `meeting-minutes/tests/test_interactive_main.py`
- Create: `2026_07_stt/` 폴더트리 전체 (Task 8에서 생성 및 복사)

---

### Task 1: `count_unique_speakers()` (`transcribe.py`)

**Files:**
- Create: `tests/test_transcribe_speaker_count.py`
- Modify: `transcribe.py`

**Interfaces:**
- Produces: `count_unique_speakers(segments: list[dict]) -> int` — Task 7이 크로스체크에 사용

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_transcribe_speaker_count.py` 생성:

```python
from transcribe import count_unique_speakers


def test_count_unique_speakers_counts_distinct_labels():
    segments = [
        {"speaker": "SPEAKER_00", "text": "a"},
        {"speaker": "SPEAKER_01", "text": "b"},
        {"speaker": "SPEAKER_00", "text": "c"},
    ]
    assert count_unique_speakers(segments) == 2


def test_count_unique_speakers_empty_list_is_zero():
    assert count_unique_speakers([]) == 0


def test_count_unique_speakers_single_speaker():
    segments = [{"speaker": "SPEAKER_00", "text": "a"},
                {"speaker": "SPEAKER_00", "text": "b"}]
    assert count_unique_speakers(segments) == 1
```

- [ ] **Step 2: 테스트 실패 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_transcribe_speaker_count.py -v
```

Expected: `ImportError: cannot import name 'count_unique_speakers'`

- [ ] **Step 3: 구현**

`transcribe.py`의 `_assign_speakers_to_segments` 정의(86번째 줄) 바로 앞에 추가:

```python
def count_unique_speakers(segments: list[dict]) -> int:
    """세그먼트 리스트에서 고유 화자 라벨 수를 센다."""
    return len({seg["speaker"] for seg in segments})


def _assign_speakers_to_segments(mlx_segments: list[dict], diarize_df) -> list[dict]:
```

(기존 `def _assign_speakers_to_segments(...):` 줄을 그대로 유지하면서 그 위에 새 함수만 추가)

- [ ] **Step 4: 테스트 통과 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_transcribe_speaker_count.py -v
```

Expected: `3 passed`

- [ ] **Step 5: 커밋**

```bash
cd <REPO> && git add transcribe.py tests/test_transcribe_speaker_count.py
git commit -m "feat: add count_unique_speakers for diarization cross-check"
```

---

### Task 2: `diarization_cache.py` — 화자분리 모델 캐시 확인/다운로드

**Files:**
- Create: `diarization_cache.py`
- Create: `tests/test_diarization_cache.py`

**Interfaces:**
- Produces: `DiarizationCacheUnavailable(RuntimeError)`, `ensure_diarization_cache_available(repos=DIARIZATION_MODEL_REPOS, is_repo_cached=..., has_internet=..., download_repo=...) -> None` — Task 6(`env_check.py`)이 이 함수를 그대로 호출

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_diarization_cache.py` 생성:

```python
import pytest

from diarization_cache import DiarizationCacheUnavailable, ensure_diarization_cache_available


def test_all_cached_does_nothing():
    calls = []
    ensure_diarization_cache_available(
        repos=["a", "b"],
        is_repo_cached=lambda repo: True,
        has_internet=lambda: (_ for _ in ()).throw(AssertionError("인터넷 체크가 호출되면 안 됨")),
        download_repo=lambda repo: calls.append(repo),
    )
    assert calls == []


def test_missing_repo_with_internet_downloads_only_missing():
    cached = {"a"}
    downloaded = []
    ensure_diarization_cache_available(
        repos=["a", "b"],
        is_repo_cached=lambda repo: repo in cached,
        has_internet=lambda: True,
        download_repo=lambda repo: downloaded.append(repo),
    )
    assert downloaded == ["b"]


def test_missing_repo_without_internet_raises():
    with pytest.raises(DiarizationCacheUnavailable):
        ensure_diarization_cache_available(
            repos=["a", "b"],
            is_repo_cached=lambda repo: False,
            has_internet=lambda: False,
            download_repo=lambda repo: None,
        )


def test_error_message_lists_missing_repos():
    with pytest.raises(DiarizationCacheUnavailable, match="pyannote/speaker-diarization-3.1"):
        ensure_diarization_cache_available(
            repos=["pyannote/speaker-diarization-3.1"],
            is_repo_cached=lambda repo: False,
            has_internet=lambda: False,
            download_repo=lambda repo: None,
        )
```

- [ ] **Step 2: 테스트 실패 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_diarization_cache.py -v
```

Expected: `ImportError: No module named 'diarization_cache'` (4개 모두 ERROR)

- [ ] **Step 3: 구현**

`diarization_cache.py` 생성:

```python
"""화자분리(pyannote) 모델 가중치가 로컬 캐시에 있는지 확인하고, 없으면 인터넷 연결 시
다운로드하거나 명확한 에러로 안내한다."""

from __future__ import annotations

import socket
from typing import Callable

DIARIZATION_MODEL_REPOS = ["pyannote/speaker-diarization-3.1", "pyannote/segmentation-3.0"]


class DiarizationCacheUnavailable(RuntimeError):
    """화자분리 모델이 로컬 캐시에 없고 인터넷 연결도 안 되는 상황."""


def _has_internet(host: str = "1.1.1.1", port: int = 443, timeout: float = 2.0) -> bool:
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except OSError:
        return False


def _is_repo_cached(repo_id: str) -> bool:
    from huggingface_hub import scan_cache_dir
    cached_repos = {repo.repo_id for repo in scan_cache_dir().repos}
    return repo_id in cached_repos


def ensure_diarization_cache_available(
        repos: list[str] = DIARIZATION_MODEL_REPOS,
        is_repo_cached: Callable[[str], bool] = _is_repo_cached,
        has_internet: Callable[[], bool] = _has_internet,
        download_repo: Callable[[str], None] | None = None) -> None:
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
        download_repo(repo)
```

- [ ] **Step 4: 테스트 통과 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_diarization_cache.py -v
```

Expected: `4 passed`

- [ ] **Step 5: 커밋**

```bash
cd <REPO> && git add diarization_cache.py tests/test_diarization_cache.py
git commit -m "feat: add diarization model cache check with online fallback"
```

---

### Task 3: `chat_agent.py` — `parse_reply()` (답변 해석)

**Files:**
- Create: `chat_agent.py`
- Create: `tests/test_chat_agent.py`

**Interfaces:**
- Produces: `_call_gemma_json(system_prompt, user_text, model, host, timeout) -> dict | None`, `parse_reply(step: str, user_reply: str, context: dict | None, model, host) -> Any` — Task 4/5/7이 그대로 사용
- 지원 `step`: `"select_file"`(→`int|None`), `"mode"`(→`"meeting"|"lecture"|None`), `"speaker_count"`(→`int|"unknown"|None`), `"confirm_mismatch"`(→`("accept"|"retry_no_hint", None)|("retry_with", int)|None`), `"yes_no"`(→`bool|None`)

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_chat_agent.py` 생성:

```python
import pytest

import chat_agent
from chat_agent import parse_reply


def test_parse_reply_select_file_valid(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: {"index": 2})
    assert parse_reply("select_file", "두번째거요", {"files": ["a", "b"]}) == 2


def test_parse_reply_select_file_unparseable(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: {"index": None})
    assert parse_reply("select_file", "음...", {"files": ["a", "b"]}) is None


def test_parse_reply_select_file_llm_call_fails(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: None)
    assert parse_reply("select_file", "아무거나", {"files": ["a", "b"]}) is None


def test_parse_reply_mode_meeting(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: {"mode": "meeting"})
    assert parse_reply("mode", "회의였어요", {}) == "meeting"


def test_parse_reply_mode_invalid_value_rejected(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: {"mode": "workshop"})
    assert parse_reply("mode", "워크숍인데", {}) is None


def test_parse_reply_speaker_count_known(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json",
                         lambda *a, **k: {"known": True, "count": 3})
    assert parse_reply("speaker_count", "3명이요", {}) == 3


def test_parse_reply_speaker_count_unknown(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json",
                         lambda *a, **k: {"known": False, "count": None})
    assert parse_reply("speaker_count", "잘 모르겠어요", {}) == "unknown"


def test_parse_reply_speaker_count_known_but_missing_count_rejected(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json",
                         lambda *a, **k: {"known": True, "count": None})
    assert parse_reply("speaker_count", "알아요", {}) is None


def test_parse_reply_confirm_mismatch_accept(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json",
                         lambda *a, **k: {"choice": "accept", "count": None})
    assert parse_reply("confirm_mismatch", "그냥 이대로 할게요", {}) == ("accept", None)


def test_parse_reply_confirm_mismatch_retry_with_count(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json",
                         lambda *a, **k: {"choice": "retry_with", "count": 4})
    assert parse_reply("confirm_mismatch", "4명으로 다시 해줘", {}) == ("retry_with", 4)


def test_parse_reply_confirm_mismatch_retry_with_missing_count_rejected(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json",
                         lambda *a, **k: {"choice": "retry_with", "count": None})
    assert parse_reply("confirm_mismatch", "다른 숫자로", {}) is None


def test_parse_reply_yes_no_true(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: {"answer": True})
    assert parse_reply("yes_no", "네 해주세요", {}) is True


def test_parse_reply_yes_no_false(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: {"answer": False})
    assert parse_reply("yes_no", "아니요 괜찮아요", {}) is False


def test_parse_reply_unknown_step_raises():
    with pytest.raises(ValueError):
        parse_reply("no_such_step", "아무 답변", {})
```

- [ ] **Step 2: 테스트 실패 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_chat_agent.py -v
```

Expected: `ImportError: No module named 'chat_agent'` (14개 모두 ERROR)

- [ ] **Step 3: 구현**

`chat_agent.py` 생성:

```python
"""Ollama(gemma4:26b)를 감싸는 대화 헬퍼. 대화 흐름의 순서/판단은 절대 하지 않고,
정해진 단계의 질문을 자연스럽게 표현하고(phrase_question) 사용자의 자유 답변을
구조화된 값으로 해석하는(parse_reply) 역할만 한다."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

import requests

DEFAULT_MODEL = "gemma4:26b"
DEFAULT_HOST = "http://localhost:11434"


def _call_gemma_json(system_prompt: str, user_text: str, model: str = DEFAULT_MODEL,
                      host: str = DEFAULT_HOST, timeout: int = 60) -> Optional[dict]:
    """system_prompt + user_text로 Ollama에 논스트리밍 요청, 응답에서 JSON 객체를
    파싱해서 반환. 실패하면 None."""
    response = requests.post(f"{host}/api/chat", json={
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "stream": False,
    }, timeout=timeout)
    response.raise_for_status()
    content = response.json()["message"]["content"]
    start, end = content.find("{"), content.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        parsed = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


_SELECT_FILE_PROMPT = """너는 사용자가 고른 파일이 목록 중 몇 번인지 해석하는 어시스턴트야.
사용자 답변에서 목록의 몇 번째 항목을 가리키는지 판단해서 반드시 JSON으로만 출력해:
{"index": <1부터 시작하는 정수>} 형식. 어떤 항목인지 판단할 수 없으면 {"index": null}."""

_MODE_PROMPT = """너는 사용자 답변이 '회의(meeting)'인지 '강의(lecture)'인지 판단하는 어시스턴트야.
반드시 JSON으로만 출력해: {"mode": "meeting"} 또는 {"mode": "lecture"}.
판단할 수 없으면 {"mode": null}."""

_SPEAKER_COUNT_PROMPT = """너는 사용자가 참석자 수를 아는지, 안다면 몇 명인지 판단하는 어시스턴트야.
반드시 JSON으로만 출력해: 숫자를 말했으면 {"known": true, "count": <정수>},
모른다고 했으면 {"known": false, "count": null}.
판단할 수 없으면 {"known": null, "count": null}."""

_CONFIRM_MISMATCH_PROMPT = """너는 사용자의 답변이 다음 세 가지 중 무엇을 선택했는지 판단하는 어시스턴트야:
"accept"(그대로 진행), "retry_no_hint"(힌트 없이 재실행), "retry_with"(다른 숫자로 재실행).
반드시 JSON으로만 출력해: {"choice": "accept"|"retry_no_hint"|"retry_with"|null,
"count": <retry_with일 때만 정수, 아니면 null>}."""

_YES_NO_PROMPT = """너는 사용자 답변이 긍정인지 부정인지 판단하는 어시스턴트야.
반드시 JSON으로만 출력해: {"answer": true} 또는 {"answer": false}.
판단할 수 없으면 {"answer": null}."""

_STEP_PROMPTS = {
    "select_file": _SELECT_FILE_PROMPT,
    "mode": _MODE_PROMPT,
    "speaker_count": _SPEAKER_COUNT_PROMPT,
    "confirm_mismatch": _CONFIRM_MISMATCH_PROMPT,
    "yes_no": _YES_NO_PROMPT,
}


def parse_reply(step: str, user_reply: str, context: Optional[dict] = None,
                 model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST) -> Any:
    """사용자의 자유 답변을 step에 맞는 구조화된 값으로 해석. 해석 실패/모호하면 None."""
    prompt = _STEP_PROMPTS.get(step)
    if prompt is None:
        raise ValueError(f"알 수 없는 step: {step}")

    parsed = _call_gemma_json(prompt, user_reply, model, host)
    if parsed is None:
        return None

    if step == "select_file":
        index = parsed.get("index")
        if not isinstance(index, int) or isinstance(index, bool) or index < 1:
            return None
        return index

    if step == "mode":
        mode = parsed.get("mode")
        return mode if mode in ("meeting", "lecture") else None

    if step == "speaker_count":
        known = parsed.get("known")
        if known is False:
            return "unknown"
        if known is True:
            count = parsed.get("count")
            if isinstance(count, int) and not isinstance(count, bool) and count > 0:
                return count
        return None

    if step == "confirm_mismatch":
        choice = parsed.get("choice")
        if choice in ("accept", "retry_no_hint"):
            return (choice, None)
        if choice == "retry_with":
            count = parsed.get("count")
            if isinstance(count, int) and not isinstance(count, bool) and count > 0:
                return ("retry_with", count)
        return None

    if step == "yes_no":
        answer = parsed.get("answer")
        return answer if isinstance(answer, bool) else None

    return None
```

- [ ] **Step 4: 테스트 통과 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_chat_agent.py -v
```

Expected: `14 passed`

- [ ] **Step 5: 커밋**

```bash
cd <REPO> && git add chat_agent.py tests/test_chat_agent.py
git commit -m "feat: add chat_agent.parse_reply for interpreting free-text replies"
```

---

### Task 4: `chat_agent.py` — `phrase_question()` (질문 생성)

**Files:**
- Modify: `chat_agent.py`
- Modify: `tests/test_chat_agent.py`

**Interfaces:**
- Consumes: 없음 (Task 3과 독립적인 함수)
- Produces: `phrase_question(step: str, context: dict | None, model, host) -> str` — Task 5/7이 사용
- 지원 `step`: `"select_file"`, `"mode"`, `"speaker_count"`, `"confirm_mismatch"`, `"research"`, `"done"`

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_chat_agent.py` 맨 위 import에 `chat_agent` 모듈은 이미 있으니, 파일 맨 아래에 추가:

```python
def test_phrase_question_returns_llm_content(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "  안녕하세요, 파일을 골라주세요.  "}}

    monkeypatch.setattr(chat_agent.requests, "post", lambda *a, **k: FakeResponse())
    result = chat_agent.phrase_question("select_file", {"files": ["a.m4a"]})
    assert result == "안녕하세요, 파일을 골라주세요."


def test_phrase_question_unknown_step_raises():
    with pytest.raises(ValueError):
        chat_agent.phrase_question("no_such_step", {})
```

- [ ] **Step 2: 테스트 실패 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_chat_agent.py -v -k phrase_question
```

Expected: `AttributeError: module 'chat_agent' has no attribute 'phrase_question'`

- [ ] **Step 3: 구현**

`chat_agent.py`의 `_STEP_PROMPTS = {...}` 블록 뒤, `def parse_reply(...)` 앞에 추가:

```python
_QUESTION_INSTRUCTIONS = {
    "select_file": "사용자가 처리할 음성 파일을 목록에서 고르도록 자연스럽게 물어봐. "
                   "context['files']에 있는 파일명들을 번호를 붙여서 보여줘.",
    "mode": "이 녹음이 회의(meeting)인지 강의(lecture)인지 자연스럽게 물어봐.",
    "speaker_count": "회의 참석자가 몇 명인지 아는지 자연스럽게 물어봐. 모르면 넘어가도 된다고 안내해.",
    "confirm_mismatch": "context['given']명이라고 들었는데 실제로는 context['detected']명이 감지됐다고 "
                         "알려주고, 그대로 진행할지/힌트 없이 다시 분석할지/다른 숫자로 다시 시도할지 물어봐.",
    "research": "회의에서 언급된 내용을 자동으로 웹검색해서 조사 리포트도 만들지 물어봐 (y/n).",
    "done": "context['result_path']에 결과가 저장됐다고 자연스럽게 안내해.",
}


def phrase_question(step: str, context: Optional[dict] = None,
                     model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST) -> str:
    """정해진 단계에 대한 질문/안내를 자연스러운 한국어 문장으로 생성."""
    instruction = _QUESTION_INSTRUCTIONS.get(step)
    if instruction is None:
        raise ValueError(f"알 수 없는 step: {step}")

    system_prompt = ("너는 로컬 음성 회의록 도구의 안내 멘트를 작성하는 어시스턴트야. "
                      f"{instruction} 짧고 친근한 한국어 문장으로만 답해, 다른 설명은 붙이지 마.")
    response = requests.post(f"{host}/api/chat", json={
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(context or {}, ensure_ascii=False)},
        ],
        "stream": False,
    }, timeout=60)
    response.raise_for_status()
    return response.json()["message"]["content"].strip()
```

`tests/test_chat_agent.py` 맨 위에 `import pytest`가 없다면 추가.

- [ ] **Step 4: 테스트 통과 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_chat_agent.py -v
```

Expected: `16 passed`

- [ ] **Step 5: 커밋**

```bash
cd <REPO> && git add chat_agent.py tests/test_chat_agent.py
git commit -m "feat: add chat_agent.phrase_question for natural-language prompts"
```

---

### Task 5: `chat_agent.py` — `ask_until_parsed()` + 규칙기반 폴백

**Files:**
- Modify: `chat_agent.py`
- Modify: `tests/test_chat_agent.py`

**Interfaces:**
- Consumes: Task 3의 `parse_reply`, Task 4의 `phrase_question`
- Produces: `ask_until_parsed(step: str, context: dict | None, read_input=input, max_retries=3, model, host) -> Any` — Task 7이 이 함수만 호출 (참고: `step="research"`는 내부적으로 `parse_reply`에 `"yes_no"`로 매핑됨)

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_chat_agent.py` 맨 아래에 추가:

```python
def test_ask_until_parsed_succeeds_on_first_try(monkeypatch):
    monkeypatch.setattr(chat_agent, "phrase_question", lambda *a, **k: "질문")
    monkeypatch.setattr(chat_agent, "parse_reply", lambda *a, **k: "meeting")
    reader = iter(["회의였어요"])

    result = chat_agent.ask_until_parsed("mode", {}, read_input=lambda prompt: next(reader))

    assert result == "meeting"


def test_ask_until_parsed_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(chat_agent, "phrase_question", lambda *a, **k: "질문")
    parsed_values = [None, None, "meeting"]
    monkeypatch.setattr(chat_agent, "parse_reply", lambda *a, **k: parsed_values.pop(0))
    replies = iter(["음...", "글쎄", "회의였어요"])

    result = chat_agent.ask_until_parsed("mode", {}, read_input=lambda prompt: next(replies))

    assert result == "meeting"


def test_ask_until_parsed_falls_back_after_max_retries(monkeypatch):
    monkeypatch.setattr(chat_agent, "phrase_question", lambda *a, **k: "질문")
    monkeypatch.setattr(chat_agent, "parse_reply", lambda *a, **k: None)
    replies = iter(["모르겠음", "모르겠음", "모르겠음", "lecture"])

    result = chat_agent.ask_until_parsed("mode", {}, read_input=lambda prompt: next(replies),
                                          max_retries=3)

    assert result == "lecture"


def test_ask_until_parsed_research_step_maps_to_yes_no_parsing(monkeypatch):
    monkeypatch.setattr(chat_agent, "phrase_question", lambda *a, **k: "질문")
    seen_steps = []

    def fake_parse_reply(step, reply, context, model, host):
        seen_steps.append(step)
        return True

    monkeypatch.setattr(chat_agent, "parse_reply", fake_parse_reply)
    reader = iter(["네"])

    result = chat_agent.ask_until_parsed("research", {}, read_input=lambda prompt: next(reader))

    assert result is True
    assert seen_steps == ["yes_no"]


def test_fallback_raw_input_select_file_rejects_out_of_range():
    replies = iter(["9", "1"])
    result = chat_agent._fallback_raw_input("select_file", {"files": ["a", "b"]},
                                             read_input=lambda prompt: next(replies))
    assert result == 1


def test_fallback_raw_input_speaker_count_accepts_unknown_token():
    result = chat_agent._fallback_raw_input("speaker_count", {}, read_input=lambda prompt: "모름")
    assert result == "unknown"


def test_fallback_raw_input_confirm_mismatch_retry_with_asks_count():
    replies = iter(["3", "5"])
    result = chat_agent._fallback_raw_input("confirm_mismatch", {},
                                             read_input=lambda prompt: next(replies))
    assert result == ("retry_with", 5)


def test_fallback_raw_input_yes_no_accepts_y():
    result = chat_agent._fallback_raw_input("yes_no", {}, read_input=lambda prompt: "y")
    assert result is True
```

- [ ] **Step 2: 테스트 실패 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_chat_agent.py -v -k "ask_until_parsed or fallback_raw_input"
```

Expected: `AttributeError: module 'chat_agent' has no attribute 'ask_until_parsed'` (8개 모두 ERROR)

- [ ] **Step 3: 구현**

`chat_agent.py` 파일 맨 아래에 추가:

```python
def _fallback_raw_input(step: str, context: Optional[dict],
                         read_input: Callable[[str], str]) -> Any:
    """LLM 해석이 max_retries번 실패했을 때, 규칙 기반으로 값을 받을 때까지 반복 질문."""
    if step == "select_file":
        n = len(context["files"])
        while True:
            raw = read_input(f"숫자로 입력해주세요 (1~{n}): ").strip()
            if raw.isdigit() and 1 <= int(raw) <= n:
                return int(raw)

    if step == "mode":
        while True:
            raw = read_input("'meeting' 또는 'lecture'로 입력해주세요: ").strip().lower()
            if raw in ("meeting", "lecture"):
                return raw

    if step == "speaker_count":
        while True:
            raw = read_input("참석자 수를 숫자로 입력하거나, 모르면 '모름'을 입력해주세요: ").strip()
            if raw in ("모름", "unknown"):
                return "unknown"
            if raw.isdigit() and int(raw) > 0:
                return int(raw)

    if step == "confirm_mismatch":
        while True:
            raw = read_input(
                "1) 그대로 진행  2) 힌트 없이 재실행  3) 다른 숫자로 재실행 - 번호를 입력해주세요: "
            ).strip()
            if raw == "1":
                return ("accept", None)
            if raw == "2":
                return ("retry_no_hint", None)
            if raw == "3":
                count_raw = read_input("몇 명으로 다시 시도할까요? (숫자): ").strip()
                if count_raw.isdigit() and int(count_raw) > 0:
                    return ("retry_with", int(count_raw))

    if step == "yes_no":
        while True:
            raw = read_input("y 또는 n으로 입력해주세요: ").strip().lower()
            if raw in ("y", "yes"):
                return True
            if raw in ("n", "no"):
                return False

    raise ValueError(f"알 수 없는 step: {step}")


def ask_until_parsed(step: str, context: Optional[dict] = None,
                      read_input: Callable[[str], str] = input,
                      max_retries: int = 3, model: str = DEFAULT_MODEL,
                      host: str = DEFAULT_HOST) -> Any:
    """phrase_question으로 묻고 parse_reply로 해석하는 것을 최대 max_retries번 반복.
    전부 실패하면 규칙 기반 폴백(_fallback_raw_input)으로 넘어가 반드시 값을 받아낸다.
    step='research'는 phrase_question에는 그대로 전달되지만 parse_reply/폴백은
    'yes_no' 규칙을 재사용한다."""
    parse_step = "yes_no" if step == "research" else step
    for _ in range(max_retries):
        question = phrase_question(step, context, model, host)
        reply = read_input(f"{question}\n> ")
        parsed = parse_reply(parse_step, reply, context, model, host)
        if parsed is not None:
            return parsed
    return _fallback_raw_input(parse_step, context, read_input)
```

- [ ] **Step 4: 테스트 통과 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_chat_agent.py -v
```

Expected: `24 passed`

- [ ] **Step 5: 커밋**

```bash
cd <REPO> && git add chat_agent.py tests/test_chat_agent.py
git commit -m "feat: add ask_until_parsed with retry limit and rule-based fallback"
```

---

### Task 6: `config.py`/`env_check.py` 도입 + 캐시확인 연동

**Files:**
- Create: `config.py` (2026_07_test의 config.py를 바탕으로 작성, 디렉토리 생성 방식만 수정)
- Create: `tests/test_config.py`
- Create: `env_check.py` (2026_07_test에서 복사 후 수정)
- Create: `tests/test_env_check.py`

**Interfaces:**
- Consumes: Task 2의 `diarization_cache.ensure_diarization_cache_available`, `diarization_cache.DiarizationCacheUnavailable`
- Produces: `config.RAW_DATA_DIR`, `config.PRE_DATA_DIR`, `config.RES_DATA_DIR`, `config.MODEL_DIR`, `config.RESULT_DIR`, `config.LOG_DIR`, `config.ensure_dirs() -> None`, `config.resolve_audio_path`, `env_check.check_or_exit(mode, ollama_model)`, `env_check._check_diarization_readiness(result: EnvCheckResult) -> None` — Task 7이 `config`/`env_check.check_or_exit`를 사용

**주의(설계 변경 이유):** 원본 `2026_07_test/02.script/config.py`는 `SCRIPT_DIR.parent`(= `02.script`의 부모)를 프로젝트 루트로 계산하고, **import 시점에** 자동으로 폴더를 생성한다. 이 파일을 `meeting-minutes` 저장소 루트에 그대로 복사하면 `02.script` 한 단계가 없어서 프로젝트 루트가 `workspace/`(= `meeting-minutes`의 부모)로 잘못 계산되고, 테스트에서 그냥 `import config`만 해도 워크스페이스 루트에 잘못된 위치로 폴더가 생기는 부작용이 생긴다. 이를 막기 위해 디렉토리 생성을 `ensure_dirs()`라는 명시적 함수로 분리한다 — `2026_07_stt/02.script/config.py`로 배포됐을 때(정확한 깊이)는 기존과 완전히 동일하게 동작하고, `meeting-minutes`에서 개발/테스트할 때는 `ensure_dirs()`를 호출하지 않는 한 디스크에 아무 영향이 없다.

- [ ] **Step 1: `config.py` 작성**

`config.py` 생성:

```python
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


def ensure_dirs() -> None:
    """폴더트리 전체를 생성한다. main()이 시작 시 한 번 명시적으로 호출한다."""
    for _d in (RAW_DATA_DIR, PRE_DATA_DIR, RES_DATA_DIR, MODEL_DIR, RESULT_DIR, LOG_DIR):
        _d.mkdir(parents=True, exist_ok=True)


def resolve_audio_path(audio: str) -> Path:
    """파일명만 주면 01.raw_data에서 찾고, 경로면 그대로 사용."""
    p = Path(audio)
    if p.exists():
        return p
    candidate = RAW_DATA_DIR / audio
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"오디오 파일을 찾을 수 없습니다: {audio} "
        f"(직접 경로도 아니고, {RAW_DATA_DIR} 안에도 없음)"
    )
```

- [ ] **Step 2: `ensure_dirs()` 테스트 작성 및 확인**

`tests/test_config.py` 생성:

```python
import config


def test_ensure_dirs_creates_expected_subdirectories(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RAW_DATA_DIR", tmp_path / "01.data" / "01.raw_data")
    monkeypatch.setattr(config, "PRE_DATA_DIR", tmp_path / "01.data" / "02.pre_data")
    monkeypatch.setattr(config, "RES_DATA_DIR", tmp_path / "01.data" / "03.res_data")
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path / "01.data" / "04.model")
    monkeypatch.setattr(config, "RESULT_DIR", tmp_path / "03.result")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "99.etc" / "logs")

    config.ensure_dirs()

    assert config.RAW_DATA_DIR.is_dir()
    assert config.RESULT_DIR.is_dir()
    assert config.LOG_DIR.is_dir()
```

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_config.py -v
```

Expected: `1 passed` (구현이 이미 Step 1에 포함되어 있으므로 바로 통과 — 이 함수는 순수 파일시스템 동작이라 RED 단계 없이 작성 직후 검증)

- [ ] **Step 3: `env_check.py` 베이스라인 그대로 복사**

```bash
cp ~/Desktop/workspace/2026_07_test/02.script/env_check.py <REPO>/env_check.py
```

- [ ] **Step 4: 실패하는 테스트 작성**

`tests/test_env_check.py` 생성:

```python
import os

import env_check


def test_check_diarization_readiness_success_sets_offline_flag(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setattr(env_check.diarization_cache, "ensure_diarization_cache_available",
                         lambda: None)
    result = env_check.EnvCheckResult()

    env_check._check_diarization_readiness(result)

    assert result.ok is True
    assert os.environ.get("HF_HUB_OFFLINE") == "1"


def test_check_diarization_readiness_failure_fails_result_without_setting_offline(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)

    def raise_unavailable():
        raise env_check.diarization_cache.DiarizationCacheUnavailable("캐시 없음, 인터넷도 없음")

    monkeypatch.setattr(env_check.diarization_cache, "ensure_diarization_cache_available",
                         raise_unavailable)
    result = env_check.EnvCheckResult()

    env_check._check_diarization_readiness(result)

    assert result.ok is False
    assert "캐시 없음" in result.errors[0]
    assert os.environ.get("HF_HUB_OFFLINE") is None
```

- [ ] **Step 5: 테스트 실패 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_env_check.py -v
```

Expected: `AttributeError: module 'env_check' has no attribute 'diarization_cache'` (아직 import도 안 했으므로 2개 모두 ERROR)

- [ ] **Step 6: `env_check.py` 수정**

`env_check.py` 상단 import 블록(`import sys` 다음 줄)에 추가:

```python
import sys
from dataclasses import dataclass, field

import diarization_cache
```

기존 `# HF_TOKEN (meeting 모드에서 화자분리에 필요)` 블록(94번째 줄 부근)을 다음으로 교체:

```python
    # HF_TOKEN + 화자분리 모델 캐시 (meeting 모드에서 화자분리에 필요)
    if mode == "meeting":
        if os.environ.get("HF_TOKEN"):
            result.note("HF_TOKEN 설정됨")
        else:
            result.fail("meeting 모드는 HF_TOKEN 환경변수가 필요합니다 (pyannote 화자분리 모델 접근용)")
        _check_diarization_readiness(result)
```

같은 파일에서 `check_environment` 함수 정의 바로 위에 새 함수 추가:

```python
def _check_diarization_readiness(result: EnvCheckResult) -> None:
    """화자분리 모델 캐시를 확인한다. 성공하면 이후 실행이 완전 오프라인으로 동작하도록
    HF_HUB_OFFLINE을 설정한다 (다운로드가 필요한 경우 그 다운로드 자체는 온라인으로 수행된
    뒤에 설정됨). 캐시가 없고 인터넷도 안 되면 result.fail()로 기록한다."""
    try:
        diarization_cache.ensure_diarization_cache_available()
        result.note("화자분리 모델 캐시 확인됨")
        os.environ["HF_HUB_OFFLINE"] = "1"
    except diarization_cache.DiarizationCacheUnavailable as e:
        result.fail(str(e))
```

- [ ] **Step 7: 테스트 통과 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_env_check.py -v
```

Expected: `2 passed`

- [ ] **Step 8: 전체 테스트 재확인 후 커밋**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/ -v
git add config.py env_check.py tests/test_config.py tests/test_env_check.py
git commit -m "feat: bring in folder-tree config/env_check with diarization cache wiring"
```

Expected: 이전 태스크들의 테스트 전부 포함 pass (Task 1~5 테스트 + `test_config.py` 1개 + `test_env_check.py` 2개)

---

### Task 7: `interactive_main.py` — 대화형 진입점

**Files:**
- Create: `interactive_main.py`
- Create: `tests/test_interactive_main.py`

**Interfaces:**
- Consumes: Task 1의 `transcribe.count_unique_speakers`, Task 5의 `chat_agent.ask_until_parsed`/`phrase_question`, Task 6의 `config`/`env_check.check_or_exit`, 기존 `transcribe.transcribe_meeting`/`transcribe_lecture`/`format_speaker_transcript`, `summarize.summarize`, `research.run_research_pipeline`/`format_research_report`
- Produces: `list_audio_files() -> list[str]`, `run_meeting_pipeline(audio_path: str, hf_token: str) -> tuple[list[dict], str]`, `main() -> None` — Task 8이 이 파일을 `2026_07_stt/02.script/main.py`로 복사

- [ ] **Step 1: 실패하는 테스트 작성**

`tests/test_interactive_main.py` 생성:

```python
import interactive_main as im


def test_list_audio_files_filters_hidden_files(tmp_path, monkeypatch):
    (tmp_path / "a.m4a").touch()
    (tmp_path / "b.wav").touch()
    (tmp_path / ".DS_Store").touch()
    monkeypatch.setattr(im.config, "RAW_DATA_DIR", tmp_path)

    result = im.list_audio_files()

    assert result == ["a.m4a", "b.wav"]


def test_run_meeting_pipeline_matching_count_no_retry(monkeypatch):
    monkeypatch.setattr(im, "ask_until_parsed", lambda step, ctx: 3)
    calls = []

    def fake_transcribe_meeting(audio_path, hf_token, num_speakers=None):
        calls.append(num_speakers)
        return [{"speaker": f"SPEAKER_{i:02d}", "text": "t", "start": 0, "end": 1}
                for i in range(3)]

    monkeypatch.setattr(im, "transcribe_meeting", fake_transcribe_meeting)

    segments, transcript = im.run_meeting_pipeline("audio.wav", "token")

    assert calls == [3]
    assert len(segments) == 3


def test_run_meeting_pipeline_unknown_count_skips_cross_check(monkeypatch):
    monkeypatch.setattr(im, "ask_until_parsed", lambda step, ctx: "unknown")
    calls = []

    def fake_transcribe_meeting(audio_path, hf_token, num_speakers=None):
        calls.append(num_speakers)
        return [{"speaker": "SPEAKER_00", "text": "t", "start": 0, "end": 1}]

    monkeypatch.setattr(im, "transcribe_meeting", fake_transcribe_meeting)

    im.run_meeting_pipeline("audio.wav", "token")

    assert calls == [None]


def test_run_meeting_pipeline_mismatch_accept_no_retry(monkeypatch):
    steps = {"speaker_count": 3, "confirm_mismatch": ("accept", None)}
    monkeypatch.setattr(im, "ask_until_parsed", lambda step, ctx: steps[step])
    calls = []

    def fake_transcribe_meeting(audio_path, hf_token, num_speakers=None):
        calls.append(num_speakers)
        return [{"speaker": "SPEAKER_00", "text": "t", "start": 0, "end": 1},
                {"speaker": "SPEAKER_01", "text": "t", "start": 0, "end": 1}]

    monkeypatch.setattr(im, "transcribe_meeting", fake_transcribe_meeting)

    segments, transcript = im.run_meeting_pipeline("audio.wav", "token")

    assert calls == [3]
    assert len(segments) == 2


def test_run_meeting_pipeline_mismatch_retry_no_hint(monkeypatch):
    steps = {"speaker_count": 3, "confirm_mismatch": ("retry_no_hint", None)}
    monkeypatch.setattr(im, "ask_until_parsed", lambda step, ctx: steps[step])
    calls = []

    def fake_transcribe_meeting(audio_path, hf_token, num_speakers=None):
        calls.append(num_speakers)
        return [{"speaker": "SPEAKER_00", "text": "t", "start": 0, "end": 1},
                {"speaker": "SPEAKER_01", "text": "t", "start": 0, "end": 1}]

    monkeypatch.setattr(im, "transcribe_meeting", fake_transcribe_meeting)

    im.run_meeting_pipeline("audio.wav", "token")

    assert calls == [3, None]


def test_run_meeting_pipeline_mismatch_retry_with_new_count(monkeypatch):
    steps = {"speaker_count": 3, "confirm_mismatch": ("retry_with", 2)}
    monkeypatch.setattr(im, "ask_until_parsed", lambda step, ctx: steps[step])
    calls = []

    def fake_transcribe_meeting(audio_path, hf_token, num_speakers=None):
        calls.append(num_speakers)
        return [{"speaker": "SPEAKER_00", "text": "t", "start": 0, "end": 1},
                {"speaker": "SPEAKER_01", "text": "t", "start": 0, "end": 1}]

    monkeypatch.setattr(im, "transcribe_meeting", fake_transcribe_meeting)

    im.run_meeting_pipeline("audio.wav", "token")

    assert calls == [3, 2]
```

- [ ] **Step 2: 테스트 실패 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_interactive_main.py -v
```

Expected: `ImportError: No module named 'interactive_main'` (6개 모두 ERROR)

- [ ] **Step 3: 구현**

`interactive_main.py` 생성:

```python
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
from datetime import datetime

import config
import env_check
from chat_agent import ask_until_parsed, phrase_question
from summarize import summarize
from transcribe import (count_unique_speakers, format_speaker_transcript,
                         transcribe_lecture, transcribe_meeting)


def setup_logging(name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = config.LOG_DIR / f"{name}_{timestamp}.log"
    handlers = [logging.StreamHandler(sys.stderr),
                logging.FileHandler(log_path, encoding="utf-8")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                         handlers=handlers, force=True)
    return str(log_path)


def _json_default(obj):
    try:
        return float(obj)
    except (TypeError, ValueError):
        return str(obj)


def list_audio_files() -> list:
    """config.RAW_DATA_DIR 안의 숨김파일이 아닌 파일명 목록(정렬됨)."""
    return sorted(p.name for p in config.RAW_DATA_DIR.iterdir()
                  if p.is_file() and not p.name.startswith("."))


def run_meeting_pipeline(audio_path: str, hf_token: str) -> tuple:
    """화자수 사전확인 -> 전사/화자분리 -> 감지결과 크로스체크(불일치시 최대 1회 재실행)까지
    처리하고 최종 (segments, transcript_text)를 반환한다."""
    given = ask_until_parsed("speaker_count", {})
    num_speakers = given if isinstance(given, int) else None

    segments = transcribe_meeting(audio_path, hf_token, num_speakers=num_speakers)
    detected = count_unique_speakers(segments)

    if isinstance(given, int) and given != detected:
        choice, retry_count = ask_until_parsed(
            "confirm_mismatch", {"given": given, "detected": detected})
        if choice == "retry_no_hint":
            segments = transcribe_meeting(audio_path, hf_token, num_speakers=None)
        elif choice == "retry_with":
            segments = transcribe_meeting(audio_path, hf_token, num_speakers=retry_count)
        # choice == "accept" -> segments 그대로 사용

    transcript = format_speaker_transcript(segments)
    return segments, transcript


def main() -> None:
    config.ensure_dirs()
    files = list_audio_files()
    if not files:
        print(f"{config.RAW_DATA_DIR}에 음성 파일이 없습니다. 파일을 넣고 다시 실행해주세요.")
        return

    index = ask_until_parsed("select_file", {"files": files})
    audio_name = files[index - 1]
    audio_path = str(config.RAW_DATA_DIR / audio_name)
    name = os.path.splitext(audio_name)[0]

    mode = ask_until_parsed("mode", {})

    log_path = setup_logging(name)
    logger = logging.getLogger("interactive_main")
    logger.info(f"=== 시작: {audio_name} (mode={mode}) ===")
    logger.info(f"로그 파일: {log_path}")

    env_check.check_or_exit(mode, "qwen3-coder:30b")

    t_start = time.time()
    hf_token = os.environ.get("HF_TOKEN")
    want_research = False

    if mode == "meeting":
        segments, transcript = run_meeting_pipeline(audio_path, hf_token)
        res_data = segments
        want_research = ask_until_parsed("research", {})
    else:
        transcript = transcribe_lecture(audio_path)
        res_data = {"mode": "lecture", "text": transcript}

    pre_data_path = config.PRE_DATA_DIR / f"{name}.txt"
    pre_data_path.write_text(transcript, encoding="utf-8")
    logger.info(f"원본 전사 저장: {pre_data_path}")

    res_data_path = config.RES_DATA_DIR / f"{name}.json"
    res_data_path.write_text(json.dumps(res_data, ensure_ascii=False, indent=2,
                                         default=_json_default), encoding="utf-8")
    logger.info(f"구조화 결과 저장: {res_data_path}")

    if want_research:
        from research import format_research_report, run_research_pipeline
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            summarize_future = executor.submit(summarize, transcript, mode)
            research_future = executor.submit(run_research_pipeline, transcript)
            result = summarize_future.result()
            try:
                research_section = format_research_report(research_future.result())
            except Exception as e:
                logger.warning(f"자료조사 실패, 회의록만 저장합니다 (원인: {e})")
                research_section = f"## 자료조사\n\n조사 중 오류로 실패했습니다: {e}"
        result = f"{result}\n\n---\n\n{research_section}"
    else:
        result = summarize(transcript, mode)

    result_path = config.RESULT_DIR / f"{name}.md"
    result_path.write_text(result, encoding="utf-8")
    logger.info(f"최종 결과 저장: {result_path}")
    logger.info(f"=== 완료: 총 {time.time() - t_start:.1f}s ===")

    print(phrase_question("done", {"result_path": str(result_path)}))


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 테스트 통과 확인**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/test_interactive_main.py -v
```

Expected: `6 passed`

- [ ] **Step 5: 전체 테스트 + import 스모크 확인 후 커밋**

```bash
cd <REPO> && .venv/bin/python3 -m pytest tests/ -v
.venv/bin/python3 -c "import interactive_main; print('import OK')"
git add interactive_main.py tests/test_interactive_main.py
git commit -m "feat: add interactive_main conversational entry point"
```

Expected: 모든 테스트 pass, `import OK` 출력

---

### Task 8: `2026_07_stt` 폴더트리 생성 및 배포

**Files:** 없음 (폴더 생성 + 파일 복사만)

- [ ] **Step 1: 폴더트리 생성**

```bash
mkdir -p <WORKSPACE>/01.data/01.raw_data
mkdir -p <WORKSPACE>/01.data/02.pre_data
mkdir -p <WORKSPACE>/01.data/03.res_data
mkdir -p <WORKSPACE>/01.data/04.model
mkdir -p <WORKSPACE>/02.script
mkdir -p <WORKSPACE>/03.result
mkdir -p <WORKSPACE>/99.etc/logs
```

- [ ] **Step 2: meeting-minutes에서 최신 스크립트 복사**

```bash
cd <REPO>
cp config.py env_check.py diarization_cache.py chat_agent.py \
   transcribe.py summarize.py research.py requirements.txt \
   <WORKSPACE>/02.script/
cp interactive_main.py <WORKSPACE>/02.script/main.py
```

- [ ] **Step 3: import 스모크 테스트**

```bash
cd <WORKSPACE>/02.script
<REPO>/.venv/bin/python3 -c "
import config, env_check, diarization_cache, chat_agent, transcribe, summarize, research, main
print('전체 import OK')
print('RAW_DATA_DIR:', config.RAW_DATA_DIR)
config.ensure_dirs()
assert config.RESULT_DIR.is_dir() and config.LOG_DIR.is_dir()
print('ensure_dirs() OK — 2026_07_stt 기준 경로에 정확히 생성됨')
"
```

Expected: `전체 import OK`, `RAW_DATA_DIR: <WORKSPACE>/01.data/01.raw_data` (2026_07_stt 기준 경로로 정확히 계산됨), `ensure_dirs() OK`

- [ ] **Step 4: 커밋 (meeting-minutes 쪽엔 변경 없음이므로 스킵)**

이 태스크는 `meeting-minutes` git 저장소 밖(`2026_07_stt`, 비-git 폴더)에 대한 파일 복사만 수행하므로 커밋 대상이 없다. 대신 다음 태스크(수동 통합검증)에서 실제로 동작하는지 확인한다.

---

### Task 9: 수동 통합 검증 (실제 오디오 + 실제 대화 기준)

자동화 테스트가 아니라, 실제로 터미널에서 대화하며 전체 흐름을 확인하는 수동 단계다.

**Files:** 없음 (검증만 수행)

- [ ] **Step 1: 참석자 수를 정확히 아는 경우 (크로스체크 일치)**

```bash
cd <WORKSPACE>/02.script
<REPO>/.venv/bin/python3 main.py
```

`01.raw_data`에 미리 넣어둔 음성파일(예: `회의_260716.m4a`)로 진행. 확인할 것:
- 파일 목록이 자연스러운 문장으로 제시되고, 자유롭게 답해도(예: "두번째 파일이요") 올바른 파일이 선택되는지
- "회의였어요" 같은 자유 답변으로 meeting 모드가 인식되는지
- 실제 참석자 수(예: 3명)를 말했을 때, 화자분리 후 감지된 수와 일치하면 별다른 재확인 없이 바로 진행되는지
- `03.result/`, `01.data/02.pre_data/`, `01.data/03.res_data/`에 파일이 생성되는지

- [ ] **Step 2: 참석자 수 불일치 — 3가지 선택 각각 확인**

같은 파일로 3번 재실행하며, 참석자 수를 실제와 다르게(예: 실제 3명인데 5명이라고) 답한 뒤:
1. 1회차: "그대로 진행" 선택 → 재실행 없이 그 결과로 진행되는지
2. 2회차: "힌트 없이 재실행" 선택 → 화자분리가 한 번 더 도는지 (로그에 두 번째 실행 확인)
3. 3회차: "다른 숫자로 재실행" 선택 → 새로 준 숫자로 화자분리가 재실행되는지

- [ ] **Step 3: 참석자 수를 모르는 경우**

"몰라요" 같은 답변 → 힌트 없이 1회만 실행되고 크로스체크 질문 없이 바로 다음 단계로 넘어가는지 확인

- [ ] **Step 4: lecture 모드 확인**

강의 파일로 실행 → 화자수/자료조사 질문 자체가 안 나오고 곧장 전사→요약으로 넘어가는지 확인

- [ ] **Step 5: 오프라인 보장 확인**

정상 실행(캐시 있는 상태)에서 Wi-Fi를 끄고 실행해도 화자분리까지는 정상 동작하는지 확인 (`--research`는 켜지 않은 상태). 인터넷을 끄기 어려운 환경이면, 대안으로 `~/.cache/huggingface/hub`의 `models--pyannote--speaker-diarization-3.1` 폴더를 임시로 다른 이름으로 옮겨서 "캐시 없음" 상태를 인위적으로 만든 뒤:
- 인터넷 켜진 채로 실행 → 자동 재다운로드 후 정상 진행되는지
- 인터넷 끈 채로 실행 → 대화 시작 전에 명확한 에러로 안내하고 종료하는지
확인 후 폴더명을 원래대로 복구

- [ ] **Step 6: 자료조사 옵션 확인**

meeting 모드에서 "네, 조사도 해줘" 답변 → 최종 결과 파일에 `## 자료조사` 섹션이 병렬로 붙는지 확인
