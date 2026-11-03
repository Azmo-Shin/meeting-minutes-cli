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


def test_parse_reply_select_file_rejects_index_beyond_file_count(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: {"index": 5})
    assert parse_reply("select_file", "다섯번째요", {"files": ["a", "b"]}) is None


def test_parse_reply_select_file_accepts_index_at_file_count_boundary(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: {"index": 2})
    assert parse_reply("select_file", "두번째요", {"files": ["a", "b"]}) == 2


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


def _fail_if_gemma_json_called(*a, **k):
    raise AssertionError("y/n 같은 명확한 답은 LLM을 호출하지 않고 바로 판단해야 함")


def test_parse_reply_yes_no_literal_y_skips_llm(monkeypatch):
    """실사용에서 관측된 버그: phrase_question이 '(y/n)'으로 답하라고 안내해놓고,
    정작 gemma4:31b-mlx가 단독 'y'/'n' 한 글자는 애매하다며 null로 응답해서 같은 질문이
    반복됐다. 우리가 직접 유도하는 형식이므로 LLM 없이 결정적으로 처리해야 한다."""
    monkeypatch.setattr(chat_agent, "_call_gemma_json", _fail_if_gemma_json_called)
    assert parse_reply("yes_no", "y", {}) is True


def test_parse_reply_yes_no_literal_n_skips_llm(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", _fail_if_gemma_json_called)
    assert parse_reply("yes_no", "n", {}) is False


def test_parse_reply_yes_no_literal_case_and_whitespace_insensitive(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", _fail_if_gemma_json_called)
    assert parse_reply("yes_no", "  Y  ", {}) is True
    assert parse_reply("yes_no", "YES", {}) is True
    assert parse_reply("yes_no", " No ", {}) is False


def test_parse_reply_yes_no_non_literal_still_uses_llm(monkeypatch):
    """'y'/'n'류 리터럴이 아닌 자유 답변은 그대로 LLM 해석 경로를 타야 한다."""
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: {"answer": True})
    assert parse_reply("yes_no", "당연하지", {}) is True


def test_parse_reply_unknown_step_raises():
    with pytest.raises(ValueError):
        parse_reply("no_such_step", "아무 답변", {})


def _fail_if_llm_called(*a, **k):
    raise AssertionError("phrase_question은 LLM을 호출하면 안 됨 (고정 문구를 써야 함 — "
                          "매번 LLM으로 질문을 새로 짓는 건 응답 속도만 늦추고 실질적 이득이 없음)")


def test_phrase_question_select_file_lists_files_without_llm_call(monkeypatch):
    monkeypatch.setattr(chat_agent.requests, "post", _fail_if_llm_called)
    result = chat_agent.phrase_question("select_file", {"files": ["a.m4a", "b.m4a"]})
    assert "1. a.m4a" in result
    assert "2. b.m4a" in result


def test_phrase_question_mode_static_text_without_llm_call(monkeypatch):
    monkeypatch.setattr(chat_agent.requests, "post", _fail_if_llm_called)
    result = chat_agent.phrase_question("mode", {})
    assert "회의" in result and "강의" in result


def test_phrase_question_speaker_count_static_text_without_llm_call(monkeypatch):
    monkeypatch.setattr(chat_agent.requests, "post", _fail_if_llm_called)
    result = chat_agent.phrase_question("speaker_count", {})
    assert "참석" in result


def test_phrase_question_confirm_mismatch_includes_given_and_detected_without_llm_call(monkeypatch):
    monkeypatch.setattr(chat_agent.requests, "post", _fail_if_llm_called)
    result = chat_agent.phrase_question("confirm_mismatch", {"given": 4, "detected": 3})
    assert "4" in result
    assert "3" in result


def test_phrase_question_research_static_text_without_llm_call(monkeypatch):
    monkeypatch.setattr(chat_agent.requests, "post", _fail_if_llm_called)
    result = chat_agent.phrase_question("research", {})
    assert "조사" in result or "검색" in result


def test_phrase_question_done_includes_result_path_without_llm_call(monkeypatch):
    monkeypatch.setattr(chat_agent.requests, "post", _fail_if_llm_called)
    result = chat_agent.phrase_question("done", {"result_path": "/tmp/result.md"})
    assert "/tmp/result.md" in result


def test_phrase_question_unknown_step_raises():
    with pytest.raises(ValueError):
        chat_agent.phrase_question("no_such_step", {})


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
    seen_phrase_steps = []

    def fake_phrase_question(step, *a, **k):
        seen_phrase_steps.append(step)
        return "질문"

    monkeypatch.setattr(chat_agent, "phrase_question", fake_phrase_question)
    seen_parse_steps = []

    def fake_parse_reply(step, reply, context, model, host):
        seen_parse_steps.append(step)
        return True

    monkeypatch.setattr(chat_agent, "parse_reply", fake_parse_reply)
    reader = iter(["네"])

    result = chat_agent.ask_until_parsed("research", {}, read_input=lambda prompt: next(reader))

    assert result is True
    assert seen_phrase_steps == ["research"]
    assert seen_parse_steps == ["yes_no"]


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


def test_fallback_raw_input_confirm_mismatch_accept():
    result = chat_agent._fallback_raw_input("confirm_mismatch", {}, read_input=lambda prompt: "1")
    assert result == ("accept", None)


def test_fallback_raw_input_confirm_mismatch_retry_no_hint():
    result = chat_agent._fallback_raw_input("confirm_mismatch", {}, read_input=lambda prompt: "2")
    assert result == ("retry_no_hint", None)


def test_fallback_raw_input_confirm_mismatch_retry_with_reasks_count_on_invalid_input():
    replies = iter(["3", "abc", "0", "5"])
    result = chat_agent._fallback_raw_input("confirm_mismatch", {},
                                             read_input=lambda prompt: next(replies))
    assert result == ("retry_with", 5)


def test_fallback_raw_input_speaker_count_rejects_invalid_then_accepts_number():
    replies = iter(["asdf", "3"])
    result = chat_agent._fallback_raw_input("speaker_count", {},
                                             read_input=lambda prompt: next(replies))
    assert result == 3


def test_fallback_raw_input_yes_no_rejects_invalid_then_accepts_n():
    replies = iter(["maybe", "n"])
    result = chat_agent._fallback_raw_input("yes_no", {},
                                             read_input=lambda prompt: next(replies))
    assert result is False


# --- Fix 1: direct tests for _call_gemma_json brace-slicing / JSON parsing ---

def test_call_gemma_json_valid_object(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": '{"index": 2}'}}

    monkeypatch.setattr(chat_agent.requests, "post", lambda *a, **k: FakeResponse())

    assert chat_agent._call_gemma_json("system", "user") == {"index": 2}


def test_call_gemma_json_object_with_brace_inside_string_value(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": '{"index": "the one with a } bracket"}'}}

    monkeypatch.setattr(chat_agent.requests, "post", lambda *a, **k: FakeResponse())

    assert chat_agent._call_gemma_json("system", "user") == {"index": "the one with a } bracket"}


def test_call_gemma_json_no_braces_returns_none(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "그냥 설명입니다, JSON 없음"}}

    monkeypatch.setattr(chat_agent.requests, "post", lambda *a, **k: FakeResponse())

    assert chat_agent._call_gemma_json("system", "user") is None


def test_call_gemma_json_malformed_json_returns_none(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "{이건 json이 아님}"}}

    monkeypatch.setattr(chat_agent.requests, "post", lambda *a, **k: FakeResponse())

    assert chat_agent._call_gemma_json("system", "user") is None


def test_call_gemma_json_non_dict_result_returns_none(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "[1, 2, 3]"}}

    monkeypatch.setattr(chat_agent.requests, "post", lambda *a, **k: FakeResponse())

    assert chat_agent._call_gemma_json("system", "user") is None


# --- Fix 2: bool-vs-int trap closed at all three sites ---

def test_parse_reply_select_file_rejects_bool_disguised_as_index(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: {"index": True})
    assert parse_reply("select_file", "네", {"files": ["a", "b"]}) is None


def test_parse_reply_speaker_count_rejects_bool_disguised_as_count(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json",
                         lambda *a, **k: {"known": True, "count": True})
    assert parse_reply("speaker_count", "네", {}) is None


def test_parse_reply_confirm_mismatch_rejects_bool_disguised_as_count(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json",
                         lambda *a, **k: {"choice": "retry_with", "count": True})
    assert parse_reply("confirm_mismatch", "네", {}) is None


# --- Fix 3: select_file rejects when files key is absent from context ---

def test_parse_reply_select_file_rejects_when_files_missing_from_context(monkeypatch):
    monkeypatch.setattr(chat_agent, "_call_gemma_json", lambda *a, **k: {"index": 1})
    assert parse_reply("select_file", "첫번째요", {}) is None
    assert parse_reply("select_file", "첫번째요", None) is None
