import research


def test_summarize_topic_prompt_instructs_no_duplicate_heading():
    """format_research_report()가 이미 '### {topic}' 헤딩을 붙이므로,
    LLM이 응답에 또 자기 제목/헤딩을 붙이면 최종 결과물에 제목이 중복 표시된다
    (실사용에서 실제로 관측된 문제). 프롬프트가 이걸 명시적으로 금지하는지 확인."""
    assert "헤딩" in research.SUMMARIZE_TOPIC_PROMPT or "제목" in research.SUMMARIZE_TOPIC_PROMPT
    assert "붙이지" in research.SUMMARIZE_TOPIC_PROMPT or "말고" in research.SUMMARIZE_TOPIC_PROMPT


def test_format_research_report_empty_list():
    result = research.format_research_report([])
    assert result == "## 자료조사\n\n조사가 필요한 항목이 없었습니다."


def test_format_research_report_single_topic_with_sources():
    results = [{"topic": "서울시 미세먼지 조례", "findings": "조례 내용 요약",
                "sources": ["https://a.com", "https://b.com"]}]

    result = research.format_research_report(results)

    assert "## 자료조사" in result
    assert "### 서울시 미세먼지 조례" in result
    assert "조례 내용 요약" in result
    assert "- https://a.com" in result
    assert "- https://b.com" in result


def test_format_research_report_topic_without_sources():
    results = [{"topic": "주제", "findings": "내용", "sources": []}]

    result = research.format_research_report(results)

    assert "- (출처 없음)" in result


def test_extract_research_topics_valid_json_array(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": '["항목A", "항목B"]'}}

    monkeypatch.setattr(research.requests, "post", lambda *a, **k: FakeResponse())

    result = research.extract_research_topics("전사 텍스트")

    assert result == ["항목A", "항목B"]


def test_extract_research_topics_empty_array(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "[]"}}

    monkeypatch.setattr(research.requests, "post", lambda *a, **k: FakeResponse())

    result = research.extract_research_topics("전사 텍스트")

    assert result == []


def test_extract_research_topics_no_brackets_returns_empty(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "조사할 게 없습니다"}}

    monkeypatch.setattr(research.requests, "post", lambda *a, **k: FakeResponse())

    result = research.extract_research_topics("전사 텍스트")

    assert result == []


def test_extract_research_topics_malformed_json_returns_empty(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "[이건, json이, 아님]"}}

    monkeypatch.setattr(research.requests, "post", lambda *a, **k: FakeResponse())

    result = research.extract_research_topics("전사 텍스트")

    assert result == []


def test_extract_research_topics_filters_non_string_and_blank_items(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": '["정상 항목", "", "  ", 123, null]'}}

    monkeypatch.setattr(research.requests, "post", lambda *a, **k: FakeResponse())

    result = research.extract_research_topics("전사 텍스트")

    assert result == ["정상 항목"]


def test_web_search_parses_html_results(monkeypatch):
    class FakeResponse:
        text = """
        <div class="result__body">
            <a class="result__title">첫번째 제목</a>
            <a class="result__snippet">첫번째 요약</a>
            <a class="result__url">first.com</a>
        </div>
        <div class="result__body">
            <a class="result__title">두번째 제목</a>
            <a class="result__snippet">두번째 요약</a>
            <a class="result__url">second.com</a>
        </div>
        """

        def raise_for_status(self):
            pass

    monkeypatch.setattr(research.requests, "post", lambda *a, **k: FakeResponse())

    result = research.web_search("검색어")

    assert len(result) == 2
    assert result[0] == {"title": "첫번째 제목", "snippet": "첫번째 요약", "url": "first.com"}
    assert result[1] == {"title": "두번째 제목", "snippet": "두번째 요약", "url": "second.com"}


def test_web_search_respects_max_results(monkeypatch):
    class FakeResponse:
        text = "".join(
            f'<div class="result__body"><a class="result__title">제목{i}</a></div>'
            for i in range(10)
        )

        def raise_for_status(self):
            pass

    monkeypatch.setattr(research.requests, "post", lambda *a, **k: FakeResponse())

    result = research.web_search("검색어", max_results=3)

    assert len(result) == 3


def test_web_search_network_failure_returns_empty_list_not_exception(monkeypatch):
    def raise_connection_error(*a, **k):
        raise research.requests.exceptions.ConnectionError("네트워크 없음")

    monkeypatch.setattr(research.requests, "post", raise_connection_error)

    result = research.web_search("검색어")

    assert result == []


def test_research_topic_no_search_results_skips_llm_call(monkeypatch):
    monkeypatch.setattr(research, "web_search", lambda topic, **k: [])

    def fail_if_called(*a, **k):
        raise AssertionError("검색 결과가 없으면 LLM을 호출하면 안 됨")

    monkeypatch.setattr(research.requests, "post", fail_if_called)

    result = research.research_topic("주제")

    assert result == {"topic": "주제", "findings": "검색 결과를 찾지 못했습니다.", "sources": []}


def test_research_topic_with_results_calls_llm_and_collects_sources(monkeypatch):
    monkeypatch.setattr(research, "web_search", lambda topic, **k: [
        {"title": "제목1", "snippet": "요약1", "url": "https://a.com"},
        {"title": "제목2", "snippet": "요약2", "url": ""},
    ])

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "조사 결과 요약"}}

    monkeypatch.setattr(research.requests, "post", lambda *a, **k: FakeResponse())

    result = research.research_topic("주제")

    assert result["topic"] == "주제"
    assert result["findings"] == "조사 결과 요약"
    assert result["sources"] == ["https://a.com"]


def test_research_all_parallel_empty_topics_returns_empty_without_executor(monkeypatch):
    def fail_if_called(*a, **k):
        raise AssertionError("주제가 없으면 research_topic이 호출되면 안 됨")

    monkeypatch.setattr(research, "research_topic", fail_if_called)

    result = research.research_all_parallel([])

    assert result == []


def test_research_all_parallel_default_max_workers_is_low_for_ollama_stability():
    """실사용에서 max_workers=3(자료조사) + 요약 1개가 로컬 Ollama에 동시에 요청되면서
    Ollama가 과부하로 응답을 못 줘 뒤로 밀린 요청들이 180초 타임아웃으로 전부 실패하는
    문제가 실제로 관측됐다. 기본값을 낮춰서(요약 1개 + 자료조사 1개 = 최대 동시 2개)
    로컬 서버가 감당 가능한 수준으로 맞춘다."""
    import inspect
    sig = inspect.signature(research.research_all_parallel)
    assert sig.parameters["max_workers"].default == 1


def test_research_all_parallel_preserves_topic_order(monkeypatch):
    monkeypatch.setattr(research, "research_topic",
                         lambda topic, model, host: {"topic": topic, "findings": "", "sources": []})

    result = research.research_all_parallel(["첫번째", "두번째", "세번째"])

    assert [r["topic"] for r in result] == ["첫번째", "두번째", "세번째"]


def test_run_research_pipeline_chains_extract_and_research(monkeypatch):
    monkeypatch.setattr(research, "extract_research_topics", lambda text, model, host: ["주제A", "주제B"])
    monkeypatch.setattr(research, "research_all_parallel",
                         lambda topics, model, host: [{"topic": t, "findings": "결과", "sources": []}
                                                       for t in topics])

    result = research.run_research_pipeline("전사 텍스트")

    assert [r["topic"] for r in result] == ["주제A", "주제B"]


def test_run_research_pipeline_no_topics_skips_research(monkeypatch):
    monkeypatch.setattr(research, "extract_research_topics", lambda text, model, host: [])

    def fail_if_called(*a, **k):
        raise AssertionError("조사할 주제가 없으면 research_all_parallel 내부 병렬처리가 실질적으로 돌면 안 됨")

    monkeypatch.setattr(research, "research_topic", fail_if_called)

    result = research.run_research_pipeline("전사 텍스트")

    assert result == []


def test_research_all_parallel_isolates_single_topic_failure(monkeypatch):
    def flaky_research_topic(topic, model, host):
        if topic == "실패항목":
            raise RuntimeError("Ollama 타임아웃")
        return {"topic": topic, "findings": "정상 결과", "sources": []}

    monkeypatch.setattr(research, "research_topic", flaky_research_topic)

    result = research.research_all_parallel(["정상항목1", "실패항목", "정상항목2"])

    assert [r["topic"] for r in result] == ["정상항목1", "실패항목", "정상항목2"]
    assert result[0]["findings"] == "정상 결과"
    assert result[2]["findings"] == "정상 결과"
    assert "오류" in result[1]["findings"]


def test_web_search_handles_result_missing_snippet_and_url(monkeypatch):
    class FakeResponse:
        text = """
        <div class="result__body">
            <a class="result__title">제목만 있음</a>
        </div>
        """

        def raise_for_status(self):
            pass

    monkeypatch.setattr(research.requests, "post", lambda *a, **k: FakeResponse())

    result = research.web_search("검색어")

    assert result == [{"title": "제목만 있음", "snippet": "", "url": ""}]


def test_extract_research_topics_ollama_failure_propagates(monkeypatch):
    def raise_connection_error(*a, **k):
        raise research.requests.exceptions.ConnectionError("연결 실패")

    monkeypatch.setattr(research.requests, "post", raise_connection_error)

    import pytest
    with pytest.raises(research.requests.exceptions.ConnectionError):
        research.extract_research_topics("전사 텍스트")
