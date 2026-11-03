"""Ollama(gemma4:31b-mlx)를 감싸는 대화 헬퍼. 대화 흐름의 순서/판단은 절대 하지 않고,
정해진 단계의 질문을 고정 문구로 안내하고(phrase_question) 사용자의 자유 답변만
Ollama로 구조화된 값으로 해석하는(parse_reply) 역할을 한다."""

from __future__ import annotations

import json
from typing import Any, Callable, Optional

import requests

DEFAULT_MODEL = "gemma4:31b-mlx"
DEFAULT_HOST = "http://localhost:11434"


def _is_positive_int(value: Any) -> bool:
    """정수이고 True/False가 아니며 0보다 큰지 검증."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _ollama_chat(system_prompt: str, user_content: str, model: str = DEFAULT_MODEL,
                  host: str = DEFAULT_HOST, timeout: int = 60) -> requests.Response:
    """Ollama /api/chat에 system+user 논스트리밍 요청을 보내고 raise_for_status까지 처리한 뒤
    응답 객체를 그대로 반환한다. _call_gemma_json이 사용하는 저수준 POST 헬퍼."""
    response = requests.post(f"{host}/api/chat", json={
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
    }, timeout=timeout)
    response.raise_for_status()
    return response


def _call_gemma_json(system_prompt: str, user_text: str, model: str = DEFAULT_MODEL,
                      host: str = DEFAULT_HOST, timeout: int = 60) -> Optional[dict]:
    """system_prompt + user_text로 Ollama에 논스트리밍 요청, 응답에서 JSON 객체를
    파싱해서 반환. Ollama 응답은 받았지만 그 안에서 JSON을 못 찾거나 파싱에 실패하면 None.
    네트워크/HTTP 오류(Ollama 자체 장애 등)는 예외로 그대로 전파됨 — summarize.py의 기존
    LLM 호출 관례와 동일."""
    response = _ollama_chat(system_prompt, user_text, model, host, timeout)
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

# phrase_question이 yes_no 질문을 "(y/n)"으로 안내하는데, 정작 gemma4:31b-mlx가 단독
# 'y'/'n' 한 글자는 애매하다며 null로 응답하는 경우가 실사용에서 관측됐다(같은 질문이
# 반복됨). 우리가 직접 유도하는 형식이므로 LLM 호출 없이 결정적으로 처리한다.
_YES_NO_LITERALS = {"y": True, "yes": True, "n": False, "no": False}

_STEP_PROMPTS = {
    "select_file": _SELECT_FILE_PROMPT,
    "mode": _MODE_PROMPT,
    "speaker_count": _SPEAKER_COUNT_PROMPT,
    "confirm_mismatch": _CONFIRM_MISMATCH_PROMPT,
    "yes_no": _YES_NO_PROMPT,
}


def _phrase_select_file(context: dict) -> str:
    files = context.get("files", [])
    listing = "\n".join(f"{i}. {name}" for i, name in enumerate(files, start=1))
    return f"처리할 음성 파일을 골라주세요!\n\n{listing}"


def _phrase_mode(context: dict) -> str:
    return "이 녹음이 회의인가요, 아니면 강의인가요?"


def _phrase_speaker_count(context: dict) -> str:
    return "혹시 몇 분이 참석하셨는지 아세요? 모르시면 그냥 넘어가셔도 괜찮아요."


def _phrase_confirm_mismatch(context: dict) -> str:
    return (f"{context['given']}명이라고 하셨는데 실제로는 {context['detected']}명이 감지됐어요. "
            "1) 그대로 진행할까요? 2) 힌트 없이 다시 분석할까요? 3) 다른 숫자로 다시 시도할까요?")


def _phrase_research(context: dict) -> str:
    return "회의에서 언급된 내용을 자동으로 웹검색해서 조사 리포트도 만들어드릴까요? (y/n)"


def _phrase_done(context: dict) -> str:
    return f"완료됐어요! 결과는 {context['result_path']} 에서 확인하실 수 있어요."


_QUESTION_TEMPLATES: dict[str, Callable[[dict], str]] = {
    "select_file": _phrase_select_file,
    "mode": _phrase_mode,
    "speaker_count": _phrase_speaker_count,
    "confirm_mismatch": _phrase_confirm_mismatch,
    "research": _phrase_research,
    "done": _phrase_done,
}


def phrase_question(step: str, context: Optional[dict] = None) -> str:
    """정해진 단계에 대한 질문/안내를 자연스러운 한국어 문장으로 만든다.
    예전에는 매번 Ollama를 호출해서 문구를 새로 지었지만, 정해진 몇 가지 질문을
    매번 LLM으로 재생성하는 건 응답 속도만 늦출 뿐 실질적 이득이 없어서(자유도가
    필요한 건 사용자의 '답변'을 해석하는 쪽이지 질문을 던지는 쪽이 아님) 고정 문구로
    바꿨다."""
    template = _QUESTION_TEMPLATES.get(step)
    if template is None:
        raise ValueError(f"알 수 없는 step: {step}")
    return template(context or {})


def parse_reply(step: str, user_reply: str, context: Optional[dict] = None,
                 model: str = DEFAULT_MODEL, host: str = DEFAULT_HOST) -> Any:
    """사용자의 자유 답변을 step에 맞는 구조화된 값으로 해석. 해석 실패/모호하면 None."""
    prompt = _STEP_PROMPTS.get(step)
    if prompt is None:
        raise ValueError(f"알 수 없는 step: {step}")

    if step == "yes_no":
        literal = _YES_NO_LITERALS.get(user_reply.strip().lower())
        if literal is not None:
            return literal

    parsed = _call_gemma_json(prompt, user_reply, model, host)
    if parsed is None:
        return None

    if step == "select_file":
        index = parsed.get("index")
        if not _is_positive_int(index):
            return None
        if context is None or "files" not in context:
            return None
        if index > len(context["files"]):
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
            if _is_positive_int(count):
                return count
        return None

    if step == "confirm_mismatch":
        choice = parsed.get("choice")
        if choice in ("accept", "retry_no_hint"):
            return (choice, None)
        if choice == "retry_with":
            count = parsed.get("count")
            if _is_positive_int(count):
                return ("retry_with", count)
        return None

    if step == "yes_no":
        answer = parsed.get("answer")
        return answer if isinstance(answer, bool) else None

    return None


def _fallback_raw_input(step: str, context: Optional[dict],
                         read_input: Callable[[str], str]) -> Any:
    """LLM 해석이 max_retries번 실패했을 때, 규칙 기반으로 값을 받을 때까지 반복 질문."""
    if step == "select_file":
        if context is None or "files" not in context:
            raise ValueError("select_file 단계에는 context['files']가 필요합니다")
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
                while True:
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
        question = phrase_question(step, context)
        reply = read_input(f"{question}\n> ")
        parsed = parse_reply(parse_step, reply, context, model, host)
        if parsed is not None:
            return parsed
    return _fallback_raw_input(parse_step, context, read_input)
