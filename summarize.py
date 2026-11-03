"""
Ollama 로컬 LLM을 호출해서 전사 텍스트를 모드별 형식으로 정리하는 모듈
"""

from __future__ import annotations

import json
import logging
import re
import sys

import requests

logger = logging.getLogger(__name__)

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

화자 라벨(SPEAKER_00 등)은 그대로 쓰되, 발화 내용으로 역할을 유추할 수 있으면 괄호로 덧붙여도 좋아.
없는 내용을 지어내지 말고, 전사에 없는 정보는 생략해.
반드시 순수 한국어로만 작성해 — 한자(중국어 간체/번체)는 어떤 경우에도 섞어 쓰지 마.
전사 중 인식 오류로 보이거나 문법이 안 맞는 애매한 구간은 억지로 그럴듯하게 해석하지 말고,
뜻이 명확하지 않으면 요약에서 그냥 생략해."""

LECTURE_SYSTEM_PROMPT = """너는 강의 전사 텍스트를 받아서 강의노트로 정리하는 어시스턴트야.
화자 구분은 없고 단일 화자(강사)의 텍스트만 주어져. 반드시 아래 구조를 지켜서 한국어로 출력해:

## 강의 요약
(3~5줄 이내 핵심 요약)

## 주제별 핵심 내용
- 다룬 주제를 순서대로 나누어 정리

## 중요 개념 / 용어
- 강의에서 강조된 개념이나 정의

## 과제 / 다음 강의 예고
- 언급이 있었다면 정리, 없으면 "언급 없음"

없는 내용을 지어내지 말고, 전사에 없는 정보는 생략해.
반드시 순수 한국어로만 작성해 — 한자(중국어 간체/번체)는 어떤 경우에도 섞어 쓰지 마.
전사 중 인식 오류로 보이거나 문법이 안 맞는 애매한 구간은 억지로 그럴듯하게 해석하지 말고,
뜻이 명확하지 않으면 요약에서 그냥 생략해."""

SYSTEM_PROMPTS = {
    "meeting": MEETING_SYSTEM_PROMPT,
    "lecture": LECTURE_SYSTEM_PROMPT,
}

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
    """'[MM:SS]'/'[H:MM:SS]'로 시작하는 줄 중 [start_sec, end_sec) 구간에 속하는 줄만 남긴다.
    타임스탬프 없는 줄은 어느 안건에도 속한다고 확정할 수 없으므로 모든 슬라이스에서 제외한다
    (모든 안건 섹션에 중복으로 끼어드는 것을 막기 위함)."""
    kept = []
    for line in transcript_text.split("\n"):
        m = _TIMESTAMP_RE.match(line)
        if not m:
            continue
        sec = _timestamp_to_seconds(*m.groups())
        if start_sec <= sec < end_sec:
            kept.append(line)
    return "\n".join(kept)


_SINGLE_AGENDA_FALLBACK = [{"title": None, "start_sec": 0, "end_sec": 10 ** 9}]


def _parse_agenda_response(content: str) -> list[dict]:
    """LLM 응답에서 안건 JSON 배열을 파싱/검증한다. 실패하거나 형식이 이상하면
    안건 1개(전체 구간, end_sec는 사실상 무한대인 정수 센티널)로 폴백한다."""
    start, end = content.find("["), content.rfind("]")
    if start == -1 or end == -1:
        return _SINGLE_AGENDA_FALLBACK
    try:
        agendas = json.loads(content[start:end + 1])
    except json.JSONDecodeError:
        return _SINGLE_AGENDA_FALLBACK
    if not isinstance(agendas, list) or not agendas:
        return _SINGLE_AGENDA_FALLBACK

    validated = []
    for a in agendas:
        if not isinstance(a, dict):
            return _SINGLE_AGENDA_FALLBACK
        start_sec, end_sec = a.get("start_sec"), a.get("end_sec")
        if isinstance(start_sec, bool) or isinstance(end_sec, bool):
            return _SINGLE_AGENDA_FALLBACK
        if not isinstance(start_sec, (int, float)) or not isinstance(end_sec, (int, float)):
            return _SINGLE_AGENDA_FALLBACK
        start_sec, end_sec = int(start_sec), int(end_sec)
        if start_sec < 0 or end_sec <= start_sec:
            return _SINGLE_AGENDA_FALLBACK
        validated.append({"title": a.get("title"), "start_sec": start_sec, "end_sec": end_sec})
    return validated


def _tiled_slice_bounds(agendas: list[dict]) -> list[tuple[int, int]]:
    """agendas와 같은 순서로, 슬라이싱에 쓸 '빈틈 없는' (start, end) 경계를 계산한다.
    LLM이 준 안건 사이에 놓친 구간이 있으면 그 구간의 발화는 어느 안건 요약에도 들어가지
    못한 채 최종 문서에서 통째로 누락되므로, 시간순으로 정렬했을 때 각 안건이 '다음 안건
    시작 전까지'를 전부 흡수하도록 경계를 넓힌다 (첫 안건은 0부터, 마지막 안건은 사실상
    무한대까지). 화면에 보여줄 시간 범위 라벨(agenda 원본 start_sec/end_sec)은 건드리지
    않고 슬라이싱 목적으로만 쓴다."""
    order = sorted(range(len(agendas)), key=lambda i: agendas[i]["start_sec"])
    tiled: list[tuple[int, int] | None] = [None] * len(agendas)
    for rank, idx in enumerate(order):
        start = 0 if rank == 0 else agendas[idx]["start_sec"]
        end = agendas[order[rank + 1]]["start_sec"] if rank + 1 < len(order) else 10 ** 9
        tiled[idx] = (start, end)
    return tiled


_HANJA_RE = re.compile(r"[一-鿿]")


def _contains_hanja(text: str) -> bool:
    """한자(중국어 간체/번체, 한국어 상용 한자 포함) 포함 여부. 요약 AI(qwen3-coder,
    중국계 모델)가 순수 한국어 대신 한자를 섞어 쓰는 게 실사용에서 관측됐다 — 프롬프트로
    막아뒀지만, 그래도 새는 경우를 잡아내기 위한 안전장치."""
    return bool(_HANJA_RE.search(text))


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
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        piece = data.get("message", {}).get("content", "")
        if piece:
            chunks.append(piece)
            if show_progress:
                print(piece, end="", file=sys.stderr, flush=True)
        if data.get("done"):
            break

    if show_progress:
        print(file=sys.stderr)  # 마지막 줄바꿈

    result = "".join(chunks)
    if _contains_hanja(result):
        logger.warning("요약 결과에 한자가 섞여 나옴 (프롬프트 지침에도 불구하고 새어나감)")
    return result


MIN_AGENDA_LINES = 2


def _is_meaningful_slice(chunk: str, min_lines: int = MIN_AGENDA_LINES) -> bool:
    """슬라이스가 요약할 만큼 충분한 발화를 담고 있는지 판단. LLM이 안건 경계(end_sec)를
    실제 녹음 길이보다 길게 잘못 계산하면, 슬라이스가 완전히 비어있진 않지만(0줄은 아님)
    발화가 한 줄뿐인 경우가 생길 수 있다 — 그 빈약한 데이터로 LLM이 그럴듯한 내용을
    지어내는 것을 막기 위해 최소 줄 수 미달 슬라이스도 빈 슬라이스와 동일하게 취급한다."""
    lines = [line for line in chunk.split("\n") if line.strip()]
    return len(lines) >= min_lines


def _merge_sparse_chunks(agendas: list[dict], chunks: list[str],
                          min_lines: int = MIN_AGENDA_LINES) -> list[str]:
    """min_lines 미달인 청크(완전히 빈 건 제외)를 그냥 버리지 않고, 시간상 다음 안건의
    청크에 이월해서 합친다 — 기준을 채울 때까지 계속 이월하고, 끝까지 못 채우면
    가장 최근에 성공한 안건에 합친다. _is_meaningful_slice가 '빈약한 데이터로 LLM이
    지어내는 것'은 막아야 하지만, 그 빈약한 구간의 진짜 발화 내용까지 문서에서
    통째로 사라지면 안 되기 때문이다(_tiled_slice_bounds로 안건 사이 빈틈은 없앴는데,
    이 최소-줄수 필터가 여전히 내용을 버리고 있었음 — 안건이 하나도 안 채워지는
    극단적인 경우는 summarize()의 전체 통짜 요약 폴백이 대신 처리한다)."""
    order = sorted(range(len(agendas)), key=lambda i: agendas[i]["start_sec"])
    result = [""] * len(chunks)
    carry = ""
    last_emitted_idx = None
    for idx in order:
        combined = f"{carry}\n{chunks[idx]}".strip("\n") if carry else chunks[idx]
        lines = [line for line in combined.split("\n") if line.strip()]
        if not lines:
            continue
        if len(lines) >= min_lines:
            result[idx] = combined
            last_emitted_idx = idx
            carry = ""
        else:
            carry = combined
    if carry and last_emitted_idx is not None:
        result[last_emitted_idx] = f"{result[last_emitted_idx]}\n{carry}".strip("\n")
    return result


def segment_agendas(transcript_text: str, model: str = "gemma4:31b-mlx",
                     host: str = "http://localhost:11434") -> list[dict]:
    """전사문에서 안건 경계를 LLM으로 판단. [{'title', 'start_sec', 'end_sec'}, ...] 반환.
    파싱/검증 실패 시 _parse_agenda_response가 안건 1개(전체 구간)로 폴백시킨다.

    요약 파이프라인의 다른 모든 LLM 호출(_summarize_one, research.py 전체)은 네트워크/
    타임아웃 실패를 잡아서 폴백하는데, 이 함수만 예외가 그대로 새어나가면 이미 끝난
    (비싼) 전사/화자분리 이후에 summarize() 전체가 중단될 수 있다 — 그래서 요청 자체가
    실패해도 안건 판단 결과가 이상한 경우와 동일하게 안건 1개로 폴백한다."""
    try:
        response = requests.post(f"{host}/api/chat", json={
            "model": model,
            "messages": [
                {"role": "system", "content": SEGMENT_AGENDA_PROMPT},
                {"role": "user", "content": transcript_text},
            ],
            "stream": False,
        }, timeout=180)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        logger.warning(f"안건 구간 판단 요청 실패, 안건 1개(전체 구간)로 폴백: {e}")
        return _SINGLE_AGENDA_FALLBACK
    content = response.json()["message"]["content"]
    return _parse_agenda_response(content)


def summarize(transcript_text: str, mode: str, model: str = "gemma4:31b-mlx",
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

    raw_chunks = [_slice_transcript_by_time(transcript_text, slice_start, slice_end)
                  for slice_start, slice_end in _tiled_slice_bounds(agendas)]
    merged_chunks = _merge_sparse_chunks(agendas, raw_chunks)

    # 슬라이스가 빈 안건을 먼저 걸러낸 뒤 번호를 매긴다 (그래야 '안건 2'만 있고
    # '안건 1'은 없는 번호 누락 없이, 실제로 보여줄 것들만 1부터 순서대로 붙는다)
    non_empty = []
    for agenda, chunk in zip(agendas, merged_chunks):
        if _is_meaningful_slice(chunk):
            non_empty.append((agenda, chunk))

    if not non_empty:
        return _summarize_one(transcript_text, mode, model, host, timeout, show_progress)

    sections = []
    for i, (agenda, chunk) in enumerate(non_empty, start=1):
        title = agenda["title"]
        heading = f"## 안건 {i}: {title}" if title else f"## 안건 {i}"
        time_range = f"{format_timestamp(agenda['start_sec'])}~{format_timestamp(agenda['end_sec'])}"
        body = _summarize_one(chunk, mode, model, host, timeout, show_progress)
        sections.append(f"{heading} ({time_range})\n\n{body}")

    return "\n\n---\n\n".join(sections)
