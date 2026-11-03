"""
회의 전사에서 "외부 자료조사가 필요한 항목"을 뽑아내고, 실제 웹 검색으로 조사해서
요약하는 모듈. 회의록 요약(summarize.py)과 병렬로 실행되도록 설계됨
(interactive_main.py에서 ThreadPoolExecutor로 두 작업을 동시에 돌림).

검색은 API 키가 필요 없는 DuckDuckGo HTML 검색을 사용.
(참고: ddgs 패키지의 기본 백엔드는 이 환경의 LibreSSL과 TLS 1.3 강제 설정이 충돌해서
requests로 직접 HTML 검색 결과를 파싱하는 방식으로 대체함)
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import time

import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

EXTRACT_TOPICS_PROMPT = """너는 회의 전사를 읽고 "외부 자료조사가 필요한 항목"만 뽑아내는 어시스턴트야.
회의 중 언급됐지만 명확한 정보가 없어서 검색이나 조사가 필요한 것들만 골라.
내부 논의/의사결정/일정처럼 조사가 필요 없는 건 제외하고, 사실 확인·수치·규정·
타 사례처럼 외부에서 찾아봐야 아는 것들만 포함해.

반드시 JSON 배열로만 출력해 (다른 설명 붙이지 마). 예: ["서울시 미세먼지 저감 조례 기준", "타 지자체 살수차 운영 사례"]
조사할 게 없으면 빈 배열 []만 출력해."""

SUMMARIZE_TOPIC_PROMPT = """너는 검색 결과를 바탕으로 특정 주제를 조사한 리포트를 작성하는 어시스턴트야.
주어진 검색 결과(제목/요약/출처)만 근거로 삼아 핵심 내용을 정리해.
검색 결과에 없는 내용은 지어내지 마. 검색 결과가 부실하면 그렇다고 솔직히 말해.
주제 제목은 별도로 이미 표시되니, 제목이나 헤딩(#, ##, ### 등)을 절대 붙이지 말고
본문 내용만 바로 작성해."""


def _ollama_chat(system_prompt: str, user_content: str, model: str, host: str, timeout: int = 180) -> str:
    """Ollama에 논스트리밍 요청을 보내고 응답 텍스트만 반환."""
    response = requests.post(f"{host}/api/chat", json={
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
    }, timeout=timeout)
    response.raise_for_status()
    return response.json()["message"]["content"]


def extract_research_topics(transcript_text: str, model: str = "gemma4:31b-mlx",
                             host: str = "http://localhost:11434") -> list[str]:
    """전사 텍스트에서 조사가 필요한 항목들을 LLM으로 추출"""
    content = _ollama_chat(EXTRACT_TOPICS_PROMPT, transcript_text, model, host)

    start, end = content.find("["), content.rfind("]")
    if start == -1 or end == -1:
        logger.warning("조사 항목 추출 결과에서 JSON 배열을 찾지 못함")
        return []
    try:
        topics = json.loads(content[start:end + 1])
        return [t.strip() for t in topics if isinstance(t, str) and t.strip()]
    except json.JSONDecodeError:
        logger.warning("조사 항목 JSON 파싱 실패")
        return []


def web_search(query: str, max_results: int = 5) -> list[dict]:
    """DuckDuckGo HTML 검색 결과를 파싱해서 반환 (API 키 불필요).
    인터넷이 없거나 검색이 실패하면 예외를 올리지 않고 빈 리스트를 반환
    (호출부인 research_topic()이 이걸 '검색 결과 없음'으로 자연스럽게 처리함)."""
    try:
        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        resp.raise_for_status()
    except requests.exceptions.RequestException as e:
        logger.warning(f"웹 검색 실패 (인터넷 연결 확인 필요) {query!r}: {e}")
        return []
    soup = BeautifulSoup(resp.text, "html.parser")
    results = []
    for r in soup.select(".result__body")[:max_results]:
        title = r.select_one(".result__title")
        snippet = r.select_one(".result__snippet")
        link = r.select_one(".result__url")
        if title:
            results.append({
                "title": title.get_text(strip=True),
                "snippet": snippet.get_text(strip=True) if snippet else "",
                "url": link.get_text(strip=True) if link else "",
            })
    if not results and len(resp.text) > 500:
        logger.warning(f"검색 결과 파싱 실패 또는 결과 없음 (응답 길이 {len(resp.text)}자): {query!r}")
    return results


def research_topic(topic: str, model: str = "gemma4:31b-mlx",
                    host: str = "http://localhost:11434") -> dict:
    """주제 하나를 검색하고 LLM으로 조사 결과 요약"""
    t0 = time.time()
    results = web_search(topic)
    if not results:
        return {"topic": topic, "findings": "검색 결과를 찾지 못했습니다.", "sources": []}

    search_context = "\n\n".join(
        f"[{i + 1}] {r['title']}\n{r['snippet']}\n출처: {r['url']}"
        for i, r in enumerate(results)
    )
    findings = _ollama_chat(
        SUMMARIZE_TOPIC_PROMPT,
        f"조사 주제: {topic}\n\n검색 결과:\n{search_context}",
        model, host,
    )
    logger.info(f"  조사 완료: {topic!r} ({time.time() - t0:.1f}s)")
    return {"topic": topic, "findings": findings, "sources": [r["url"] for r in results if r["url"]]}


def research_all_parallel(topics: list[str], model: str = "gemma4:31b-mlx",
                           host: str = "http://localhost:11434", max_workers: int = 1) -> list[dict]:
    """여러 조사 항목을 동시에 처리 (웹 검색 I/O + LLM 호출을 스레드로 병렬화).
    한 항목의 조사가 실패해도 나머지 항목들의 결과는 그대로 반환한다 (부분 실패 격리).

    max_workers 기본값을 1(사실상 순차 처리)로 낮춘 이유: 이 함수는 interactive_main.py에서 회의록
    요약(summarize)과 동시에(병렬 스레드로) 호출되는데, 예전 기본값(3)이면 요약 1개 +
    자료조사 3개 = 로컬 Ollama에 최대 4개 요청이 동시에 꽂혔다. 실사용에서 이게 Ollama를
    과부하시켜서 뒤로 밀린 요청들이 180초 타임아웃 내내 응답을 못 받고 통째로 실패하는
    문제가 실제로 관측됐다. max_workers=1이면 요약(1) + 자료조사(1) = 최대 동시 2개라
    로컬 서버가 감당 가능한 수준이 된다. 전체 소요시간은 늘 수 있지만(항목들이 순차
    처리되므로), 실패해서 통째로 날아가는 항목이 없어지는 게 더 중요하다."""
    if not topics:
        return []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(research_topic, t, model, host) for t in topics]
        results = []
        for topic, future in zip(topics, futures):
            try:
                results.append(future.result())
            except Exception as e:
                logger.warning(f"조사 실패, 건너뜀 {topic!r}: {e}")
                results.append({"topic": topic, "findings": "조사 중 오류가 발생했습니다.", "sources": []})
        return results


def run_research_pipeline(transcript_text: str, model: str = "gemma4:31b-mlx",
                           host: str = "http://localhost:11434") -> list[dict]:
    """추출 -> 병렬 조사까지 한번에. interactive_main.py에서 스레드로 감싸서 회의록 요약과 동시에 실행."""
    topics = extract_research_topics(transcript_text, model, host)
    logger.info(f"조사 항목 {len(topics)}개 추출: {topics}")
    return research_all_parallel(topics, model, host)


def format_research_report(research_results: list[dict]) -> str:
    """research_all_parallel()/run_research_pipeline()의 결과 리스트를 마크다운 리포트로 조립한다."""
    if not research_results:
        return "## 자료조사\n\n조사가 필요한 항목이 없었습니다."
    parts = ["## 자료조사"]
    for r in research_results:
        sources = "\n".join(f"- {s}" for s in r["sources"]) or "- (출처 없음)"
        parts.append(f"### {r['topic']}\n\n{r['findings']}\n\n**출처**\n{sources}")
    return "\n\n".join(parts)
