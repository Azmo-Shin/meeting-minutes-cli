import subprocess
import sys
from pathlib import Path

import pytest

import interactive_main as im
import research

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_importing_interactive_main_does_not_leak_openssl_warning_to_stderr():
    """urllib3의 NotOpenSSLWarning은 requests를 import하는 바로 그 순간(우리 모듈 중
    chat_agent/summarize가 최상단에서 requests를 import함) 곧장 stderr에 찍힌다.
    setup_logging() 안에서 warnings.filterwarnings로 걸러봤자 그건 저 import들이 이미
    끝난 뒤라서 소용없다 — 필터는 그 import들보다 먼저(모듈 최상단) 걸려야 한다.
    이 경고는 warnings 모듈의 '위치당 1회' 캐시 특성상 같은 프로세스 안에서는 재현이
    불안정하므로, 실제 사용자가 겪는 것과 동일하게 새 프로세스에서 확인한다."""
    result = subprocess.run(
        [sys.executable, "-c", "import interactive_main"],
        capture_output=True, text=True, cwd=str(_REPO_ROOT),
    )
    assert result.returncode == 0, result.stderr
    assert "OpenSSL" not in result.stderr


def test_main_runs_mode_independent_env_check_before_select_file_and_mode_questions(
        tmp_path, monkeypatch):
    """env_check.check_or_exit("lecture", ...)가 select_file/mode 질문(둘 다
    gemma4:31b-mlx를 호출함)보다 먼저 호출되어야 한다 (Fix 1). 그리고 mode가 실제로
    정해진 뒤에는 기존과 동일하게 env_check.check_or_exit(mode, ...)가 다시
    호출되어야 한다."""
    call_order = []

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "audio.wav").touch()
    pre_dir = tmp_path / "pre"
    pre_dir.mkdir()
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    monkeypatch.setattr(im.config, "RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr(im.config, "PRE_DATA_DIR", pre_dir)
    monkeypatch.setattr(im.config, "RES_DATA_DIR", res_dir)
    monkeypatch.setattr(im.config, "RESULT_DIR", result_dir)
    monkeypatch.setattr(im.config, "LOG_DIR", log_dir)
    monkeypatch.setattr(im.config, "ensure_dirs", lambda: None)

    def fake_check_or_exit(mode, ollama_model):
        call_order.append(("check_or_exit", mode, ollama_model))

    monkeypatch.setattr(im.env_check, "check_or_exit", fake_check_or_exit)

    def fake_ask_until_parsed(step, context=None):
        call_order.append(("ask", step))
        if step == "select_file":
            return 1
        if step == "mode":
            return "lecture"
        raise AssertionError(f"unexpected step in this test: {step}")

    monkeypatch.setattr(im, "ask_until_parsed", fake_ask_until_parsed)
    monkeypatch.setattr(im, "setup_logging", lambda name: str(log_dir / "test.log"))
    monkeypatch.setattr(im, "transcribe_lecture", lambda audio_path, glossary_path=None: "transcript text")
    monkeypatch.setattr(im, "summarize", lambda transcript, mode, **kwargs: "summary result")
    monkeypatch.setattr(im, "phrase_question", lambda step, context=None: "done message")

    im.main()

    check_indices = [i for i, c in enumerate(call_order) if c[0] == "check_or_exit"]
    ask_indices = [i for i, c in enumerate(call_order) if c[0] == "ask"]

    assert len(check_indices) == 2
    assert call_order[check_indices[0]] == ("check_or_exit", "lecture", "gemma4:31b-mlx")
    assert check_indices[0] < min(ask_indices), \
        "mode-independent env_check must run before select_file/mode questions"
    assert call_order[check_indices[1]] == ("check_or_exit", "lecture", "gemma4:31b-mlx")
    assert check_indices[1] > max(ask_indices), \
        "the real-mode env_check must run after mode is known"


def test_main_passes_summary_model_to_summarize(tmp_path, monkeypatch):
    """SUMMARY_MODEL은 env_check.check_or_exit(..., SUMMARY_MODEL)로 미리 검증해두는
    모델인데, 정작 summarize() 호출에는 안 넘기고 있어서 summarize.py 자체의 하드코딩된
    기본값에 의존하고 있었다 (독립 검토에서 발견) — SUMMARY_MODEL만 바꾸면 사전 검증은
    새 모델로 하고 실제 요약은 검증 안 된 모델로 계속 돌아가는 어긋남이 생길 수 있었다.
    SUMMARY_MODEL이 실제로 summarize()에 전달되는지 확인한다."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "audio.wav").touch()
    pre_dir = tmp_path / "pre"
    pre_dir.mkdir()
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    monkeypatch.setattr(im.config, "RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr(im.config, "PRE_DATA_DIR", pre_dir)
    monkeypatch.setattr(im.config, "RES_DATA_DIR", res_dir)
    monkeypatch.setattr(im.config, "RESULT_DIR", result_dir)
    monkeypatch.setattr(im.config, "LOG_DIR", log_dir)
    monkeypatch.setattr(im.config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(im.env_check, "check_or_exit", lambda mode, model: None)

    def fake_ask_until_parsed(step, context=None):
        if step == "select_file":
            return 1
        if step == "mode":
            return "lecture"
        raise AssertionError(f"unexpected step in this test: {step}")

    monkeypatch.setattr(im, "ask_until_parsed", fake_ask_until_parsed)
    monkeypatch.setattr(im, "setup_logging", lambda name: str(log_dir / "test.log"))
    monkeypatch.setattr(im, "transcribe_lecture", lambda audio_path, glossary_path=None: "transcript text")
    monkeypatch.setattr(im, "phrase_question", lambda step, context=None: "done message")

    captured = {}

    def fake_summarize(transcript, mode, **kwargs):
        captured["model"] = kwargs.get("model")
        return "summary result"

    monkeypatch.setattr(im, "summarize", fake_summarize)

    im.main()

    assert captured["model"] == im.SUMMARY_MODEL


def test_main_lecture_mode_passes_glossary_path_to_transcribe_lecture(tmp_path, monkeypatch):
    """transcribe_lecture()가 glossary_path 힌트를 받을 수 있도록 확장됐는데(Fix 3),
    interactive_main.py의 실제 호출부에서 config.GLOSSARY_PATH를 넘겨주지 않으면
    기능이 만들어지고도 실사용에서는 켜지지 않는다."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "audio.wav").touch()
    pre_dir = tmp_path / "pre"
    pre_dir.mkdir()
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    monkeypatch.setattr(im.config, "RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr(im.config, "PRE_DATA_DIR", pre_dir)
    monkeypatch.setattr(im.config, "RES_DATA_DIR", res_dir)
    monkeypatch.setattr(im.config, "RESULT_DIR", result_dir)
    monkeypatch.setattr(im.config, "LOG_DIR", log_dir)
    monkeypatch.setattr(im.config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(im.env_check, "check_or_exit", lambda mode, model: None)

    def fake_ask_until_parsed(step, context=None):
        if step == "select_file":
            return 1
        if step == "mode":
            return "lecture"
        raise AssertionError(f"unexpected step in this test: {step}")

    monkeypatch.setattr(im, "ask_until_parsed", fake_ask_until_parsed)
    monkeypatch.setattr(im, "setup_logging", lambda name: str(log_dir / "test.log"))
    monkeypatch.setattr(im, "summarize", lambda transcript, mode, **kwargs: "summary result")
    monkeypatch.setattr(im, "phrase_question", lambda step, context=None: "done message")

    captured = {}

    def fake_transcribe_lecture(audio_path, glossary_path=None):
        captured["glossary_path"] = glossary_path
        return "transcript text"

    monkeypatch.setattr(im, "transcribe_lecture", fake_transcribe_lecture)

    im.main()

    assert captured["glossary_path"] == im.config.GLOSSARY_PATH


def test_list_audio_files_filters_hidden_files(tmp_path, monkeypatch):
    (tmp_path / "a.m4a").touch()
    (tmp_path / "b.wav").touch()
    (tmp_path / ".DS_Store").touch()
    monkeypatch.setattr(im.config, "RAW_DATA_DIR", tmp_path)

    result = im.list_audio_files()

    assert result == ["a.m4a", "b.wav"]


def test_list_audio_files_filters_non_audio_extensions(tmp_path, monkeypatch):
    """확장자로 걸러두지 않으면 raw_data 폴더에 있는 아무 파일(.txt 등)이 선택
    목록에 그대로 뜨고, 실제로 골랐을 때 ffmpeg/MLX 단계에서야 알아보기 힘든
    에러로 실패한다 — 애초에 목록에 안 보이게 막는다."""
    (tmp_path / "a.m4a").touch()
    (tmp_path / "notes.txt").touch()
    (tmp_path / "readme.md").touch()
    monkeypatch.setattr(im.config, "RAW_DATA_DIR", tmp_path)

    result = im.list_audio_files()

    assert result == ["a.m4a"]


def test_run_meeting_pipeline_matching_count_no_retry(monkeypatch):
    monkeypatch.setattr(im, "ask_until_parsed", lambda step, ctx: 3)
    calls = []

    def fake_transcribe_meeting(audio_path, hf_token, num_speakers=None, glossary_path=None):
        calls.append(num_speakers)
        return [{"speaker": f"SPEAKER_{i:02d}", "text": "t", "start": 0, "end": 1}
                for i in range(3)]

    monkeypatch.setattr(im, "transcribe_meeting", fake_transcribe_meeting)

    segments, transcript = im.run_meeting_pipeline("audio.wav", "token")

    assert calls == [3]
    assert len(segments) == 3


def test_run_meeting_pipeline_passes_glossary_path_to_transcribe_meeting(monkeypatch):
    """transcribe_meeting()이 glossary_path 힌트를 받을 수 있도록 확장됐는데(Fix 3),
    run_meeting_pipeline()이 config.GLOSSARY_PATH를 넘겨주지 않으면 기능이 만들어지고도
    실사용에서는 켜지지 않는다."""
    monkeypatch.setattr(im, "ask_until_parsed", lambda step, ctx: 3)
    calls = []

    def fake_transcribe_meeting(audio_path, hf_token, num_speakers=None, glossary_path=None):
        calls.append(glossary_path)
        return [{"speaker": f"SPEAKER_{i:02d}", "text": "t", "start": 0, "end": 1}
                for i in range(3)]

    monkeypatch.setattr(im, "transcribe_meeting", fake_transcribe_meeting)

    im.run_meeting_pipeline("audio.wav", "token")

    assert calls == [im.config.GLOSSARY_PATH]


def test_run_meeting_pipeline_unknown_count_skips_cross_check(monkeypatch):
    monkeypatch.setattr(im, "ask_until_parsed", lambda step, ctx: "unknown")
    calls = []

    def fake_transcribe_meeting(audio_path, hf_token, num_speakers=None, glossary_path=None):
        calls.append(num_speakers)
        return [{"speaker": "SPEAKER_00", "text": "t", "start": 0, "end": 1}]

    monkeypatch.setattr(im, "transcribe_meeting", fake_transcribe_meeting)

    im.run_meeting_pipeline("audio.wav", "token")

    assert calls == [None]


def test_run_meeting_pipeline_mismatch_accept_no_retry(monkeypatch):
    steps = {"speaker_count": 3, "confirm_mismatch": ("accept", None)}
    monkeypatch.setattr(im, "ask_until_parsed", lambda step, ctx: steps[step])
    calls = []

    def fake_transcribe_meeting(audio_path, hf_token, num_speakers=None, glossary_path=None):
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

    def fake_transcribe_meeting(audio_path, hf_token, num_speakers=None, glossary_path=None):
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

    def fake_transcribe_meeting(audio_path, hf_token, num_speakers=None, glossary_path=None):
        calls.append(num_speakers)
        return [{"speaker": "SPEAKER_00", "text": "t", "start": 0, "end": 1},
                {"speaker": "SPEAKER_01", "text": "t", "start": 0, "end": 1}]

    monkeypatch.setattr(im, "transcribe_meeting", fake_transcribe_meeting)

    im.run_meeting_pipeline("audio.wav", "token")

    assert calls == [3, 2]


def _setup_main_dirs(tmp_path, monkeypatch):
    """main() 실행에 필요한 config 경로들을 tmp_path 하위로 갈아끼우고 raw_dir을 반환한다."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "audio.wav").touch()
    pre_dir = tmp_path / "pre"
    pre_dir.mkdir()
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    result_dir = tmp_path / "result"
    result_dir.mkdir()
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    monkeypatch.setattr(im.config, "RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr(im.config, "PRE_DATA_DIR", pre_dir)
    monkeypatch.setattr(im.config, "RES_DATA_DIR", res_dir)
    monkeypatch.setattr(im.config, "RESULT_DIR", result_dir)
    monkeypatch.setattr(im.config, "LOG_DIR", log_dir)
    monkeypatch.setattr(im.config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(im, "setup_logging", lambda name: str(log_dir / "test.log"))
    return raw_dir, result_dir


def test_main_meeting_research_failure_falls_back_but_still_completes(tmp_path, monkeypatch):
    """meeting 모드 + 자료조사 활성화 경로에서 run_research_pipeline이 실패해도
    실행은 정상적으로 끝나야 하고, 저장된 결과 파일에 실패 폴백 문구가 담겨야 한다 (Fix 1)."""
    _raw_dir, result_dir = _setup_main_dirs(tmp_path, monkeypatch)

    monkeypatch.setattr(im.env_check, "check_or_exit",
                        lambda mode, ollama_model: None)

    answers = {
        "select_file": 1,
        "mode": "meeting",
        "speaker_count": "unknown",
        "research": True,
    }

    def fake_ask_until_parsed(step, context=None):
        return answers[step]

    monkeypatch.setattr(im, "ask_until_parsed", fake_ask_until_parsed)
    monkeypatch.setattr(im, "transcribe_meeting",
                        lambda audio_path, hf_token, num_speakers=None, glossary_path=None:
                        [{"speaker": "SPEAKER_00", "text": "t", "start": 0, "end": 1}])
    monkeypatch.setattr(im, "count_unique_speakers", lambda segments: 1)
    monkeypatch.setattr(im, "format_speaker_transcript",
                        lambda segments: "transcript text")
    monkeypatch.setattr(im, "summarize", lambda transcript, mode, **kwargs: "summary result")
    monkeypatch.setattr(im, "phrase_question",
                        lambda step, context=None: "done message")

    def boom(transcript_text, *args, **kwargs):
        raise RuntimeError("research pipeline exploded")

    # research는 main() 안에서 로컬 import 되므로(`from research import ...`)
    # 호출 시점에 research.run_research_pipeline을 새로 resolve한다.
    # 따라서 research 모듈의 함수 자체를 교체해야 monkeypatch가 먹힌다.
    monkeypatch.setattr(research, "run_research_pipeline", boom)

    im.main()

    result_file = result_dir / "audio.md"
    assert result_file.exists()
    saved = result_file.read_text(encoding="utf-8")
    assert "조사 중 오류로 실패했습니다" in saved
    assert "summary result" in saved


def test_main_raises_when_select_file_index_out_of_bounds(tmp_path, monkeypatch):
    """ask_until_parsed가 계약을 위반해 0을 반환하면, 음수 인덱싱으로 마지막 파일을
    조용히 선택하는 대신 ValueError로 크게 실패해야 한다 (Fix 3)."""
    _setup_main_dirs(tmp_path, monkeypatch)

    monkeypatch.setattr(im.env_check, "check_or_exit",
                        lambda mode, ollama_model: None)
    monkeypatch.setattr(im, "ask_until_parsed",
                        lambda step, context=None: 0 if step == "select_file" else None)

    with pytest.raises(ValueError, match="유효하지 않은 인덱스"):
        im.main()


def test_json_default_falls_back_to_str_for_unconvertible_object():
    class Unconvertible:
        def __float__(self):
            raise OverflowError("변환 불가")

        def __str__(self):
            return "unconvertible-repr"

    assert im._json_default(Unconvertible()) == "unconvertible-repr"


def test_json_default_converts_numeric_like_object():
    class NumericLike:
        def __float__(self):
            return 3.5

    assert im._json_default(NumericLike()) == 3.5


def test_phase_banner_prints_step_total_and_label(capsys):
    im._phase_banner(2, 4, "음성 분석 중")

    captured = capsys.readouterr()
    assert "[2/4단계]" in captured.err
    assert "음성 분석 중" in captured.err


def test_setup_logging_console_handler_is_warning_file_handler_is_info(tmp_path, monkeypatch):
    monkeypatch.setattr(im.config, "LOG_DIR", tmp_path)

    im.setup_logging("테스트")

    root = im.logging.getLogger()
    handler_types = {type(h): h for h in root.handlers}
    stream_handler = next(h for h in root.handlers if isinstance(h, im.logging.StreamHandler)
                           and not isinstance(h, im.logging.FileHandler))
    file_handler = next(h for h in root.handlers if isinstance(h, im.logging.FileHandler))

    assert stream_handler.level == im.logging.WARNING
    assert file_handler.level == im.logging.INFO


def test_main_meeting_mode_prints_four_phase_banners_in_order(tmp_path, monkeypatch, capsys):
    """대화형으로 안내되는 4단계(참석자수확인/음성분석/자료조사확인/정리저장) 배너가
    순서대로 전부 찍히는지 확인한다."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "audio.wav").touch()
    for sub in ("pre", "res", "result", "logs"):
        (tmp_path / sub).mkdir()

    monkeypatch.setattr(im.config, "RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr(im.config, "PRE_DATA_DIR", tmp_path / "pre")
    monkeypatch.setattr(im.config, "RES_DATA_DIR", tmp_path / "res")
    monkeypatch.setattr(im.config, "RESULT_DIR", tmp_path / "result")
    monkeypatch.setattr(im.config, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(im.config, "ensure_dirs", lambda: None)
    monkeypatch.setattr(im.env_check, "check_or_exit", lambda mode, model: None)

    def fake_ask_until_parsed(step, context=None):
        return {"select_file": 1, "mode": "meeting", "speaker_count": "unknown",
                "research": False}[step]

    monkeypatch.setattr(im, "ask_until_parsed", fake_ask_until_parsed)
    monkeypatch.setattr(im, "transcribe_meeting",
                         lambda audio_path, hf_token, num_speakers=None, glossary_path=None:
                         [{"speaker": "SPEAKER_00", "text": "t", "start": 0, "end": 1}])
    monkeypatch.setattr(im, "summarize", lambda transcript, mode, **kwargs: "요약결과")
    monkeypatch.setattr(im, "phrase_question", lambda step, context=None: "완료")

    im.main()

    captured = capsys.readouterr()
    assert "[1/4단계] 참석자 수 확인" in captured.err
    assert "[2/4단계] 음성 분석" in captured.err
    assert "[3/4단계] 자료조사 여부 확인" in captured.err
    assert "[4/4단계] 내용 정리 중" in captured.err

    order = [captured.err.index(f"[{i}/4단계]") for i in range(1, 5)]
    assert order == sorted(order), "배너가 순서대로 찍혀야 함"


def test_run_meeting_pipeline_retry_no_hint_prints_retry_notice(monkeypatch, capsys):
    steps = {"speaker_count": 3, "confirm_mismatch": ("retry_no_hint", None)}
    monkeypatch.setattr(im, "ask_until_parsed", lambda step, ctx=None: steps[step])
    monkeypatch.setattr(im, "transcribe_meeting",
                         lambda audio_path, hf_token, num_speakers=None, glossary_path=None:
                         [{"speaker": "SPEAKER_00", "text": "t", "start": 0, "end": 1},
                          {"speaker": "SPEAKER_01", "text": "t", "start": 0, "end": 1}])

    im.run_meeting_pipeline("audio.wav", "token")

    captured = capsys.readouterr()
    assert "다시 분석하는 중" in captured.err
