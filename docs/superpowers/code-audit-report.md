# 코드 감사 리포트 (meeting-minutes)

> 다중 에이전트 감사(5축 병렬 → 적대적 검증)로 생성. 24건 발견 → **16건 CONFIRMED** / 8건 오탐 기각.
> 대상: 맥 `2026_07_stt/meeting-minutes` (최신 커밋 `6042b75` 기준) + `02.script` 사본.
> 목적: 정확성·성능·정리·테스트·견고성 균형 감사. **수정은 이 백로그 보고 맥에서 TDD로 진행.**

## 잘 되어 있는 것 (유지)
- 중국어 혼입 방어: 프롬프트 한자 금지 + `_contains_hanja` 검출.
- 어려운 로직 TDD 탄탄(환각 필터·안건 슬라이싱·다수결 배정).
- 오탐 8건은 적대 검증이 제거(예: DuckDuckGo URL 잘림 → 실제 엔드포인트 확인 결과 사실 아님 / 안건분리 중복호출 → 의도된 설계).

---

## 🔴 HIGH (3)

### H1. 화자수 재시도 시 ASR 전체 재실행 — `interactive_main.py:100`
- 화자수 불일치→재시도(`retry_no_hint`/`retry_with`) 시 `transcribe_meeting()`을 다시 호출 → **가장 무거운 MLX 전사(ASR)까지 통째로 재실행**. num_speakers만 바뀌는데 전사 결과는 동일. 전사시간 사실상 2배.
- **수정**: `transcribe_meeting`을 ①ASR 단계(→`mlx_segments` 반환) ②화자분리+배정 단계로 분리. ASR은 한 번만, 재시도 땐 화자분리+`_assign_speakers_to_segments`만 새 num_speakers로.

### H2. 요약 Ollama 호출 무방비 → 전체 크래시 — `summarize.py:176`
- `_summarize_one`의 `requests.post`/`raise_for_status`/스트림 루프에 try/except 없음. 요약 중 Ollama 타임아웃·연결끊김 시 예외가 `summarize()`→`interactive_main.py:172`(research와 달리 미가드)까지 전파 → **전사·화자분리 다 끝난 뒤 크래시, .md 미생성.**
- ⚠️ `segment_agendas` docstring·`test_summarize.py`는 "네트워크 실패 시 폴백된다"고 **거짓 주장**(실제로 안 감쌈, 미검증).
- **수정**: `_summarize_one` 호출부(또는 interactive_main의 summarize 결과 수신)를 `try/except requests.exceptions.RequestException`로 감싸고, 실패 시 저장된 원본 전사를 에러배너와 함께 결과로 저장. 거짓 docstring·테스트 문구 정정.

### H3. preflight 게이트 `check_or_exit` 테스트 0 — `env_check.py:123`
- 실제 실행 차단 게이트인데 모든 테스트가 이 함수를 monkeypatch로 대체 → `if not result.ok`/`sys.exit(1)` 로직이 깨져도 CI 초록.
- **수정(TDD)**: `check_environment`를 monkeypatch해 ①ok=False → `pytest.raises(SystemExit)` ②ok=True → 정상 반환, 두 테스트 추가.

---

## 🟡 MEDIUM (8)

### M1. `segment_agendas` 응답 파싱이 try/except 밖 — `summarize.py:266`  *(정확성+견고성 양쪽에서 확인)*
- `response.json()["message"]["content"]`가 가드 밖. HTTP-200이지만 에러객체/비JSON이면 `KeyError`/`JSONDecodeError` → 문서화된 "안건 1개 폴백" 위반, 파이프라인 크래시.
- **수정**: 파싱을 try 안으로 넣고 `except (KeyError, ValueError, json.JSONDecodeError)`도 폴백. (`_summarize_one`은 이미 `.get()` 방어적 — 이 함수만 예외)

### M2. 오디오 2번 디코딩 — `transcribe.py:238`
- `mlx_whisper.transcribe(audio_path)`가 ffmpeg 디코드, 이어 `whisperx.load_audio(audio_path)`가 또 디코드. 2시간 녹음이면 전체 디코드 2회.
- **수정**: `audio = whisperx.load_audio(audio_path)` 한 번 → MLX(`np.ndarray` 입력 허용)와 화자분리 둘 다에 전달.

### M3. 화자배정 O(단어×구간) 이중루프 — `transcribe.py:147`
- 단어마다 전체 화자구간 스캔. 둘 다 시간정렬돼 있음.
- **수정**: bisect/two-pointer로 겹칠 수 있는 구간만 검사(O(W+D)).

### M4. 레거시 3파일 방치 — `main.py`/`api_server.py`/`pipeline_overview.py`
- README는 legacy라지만 루트에 그대로. **아직 `qwen3-coder:30b` 기본값**(유지경로는 `gemma4:31b-mlx`), env_check 안 탐, pipeline_overview는 삭제된 아키텍처(faster-whisper+wav2vec2) 설명.
- **수정**: 삭제 또는 `examples/legacy/`로 격리 + "미유지" 헤더. `api_server` 필요하면 현행 경로로 재배선 + 스모크 테스트.

### M5. `MEETING_SYSTEM_PROMPT` 중복·갈라짐 — `pipeline_overview.py:30`
- 정본(`summarize.py:16`)과 사본 존재, 사본은 **한자금지 등 규칙 빠진 채 이미 갈라짐**. 실행경로(148줄)에서 실제 사용됨.
- **수정**: 정의 1개로. 레거시 삭제(M4)로 자연 해소, 유지 시 `from summarize import MEETING_SYSTEM_PROMPT`.

### M6. 자료조사 **성공** 경로 미검증 — `interactive_main.py:166`
- 실패 폴백만 테스트. 성공 시 리포트를 `---`로 이어붙여 저장하는 헤드라인 기능이 무검증.
- **수정(TDD)**: research=True + `run_research_pipeline`/`summarize` monkeypatch → 저장 .md에 요약+`## 자료조사`가 `\n\n---\n\n`로 결합됐는지 assert.

### M7. env_check ffmpeg없음/ImportError 분기 미검증 — `env_check.py:83`
- `shutil.which` monkeypatch 안 함 → ffmpeg 게이트가 호스트에 ffmpeg 있으면 그냥 통과. `except ImportError` 분기도 미검증.
- **수정(TDD)**: `shutil.which`를 None/가짜경로로, `importlib.import_module`을 ImportError로 monkeypatch하는 테스트 추가.

### M8. "음성파일 없음" 가드 미검증 — `interactive_main.py:115`
- `if not files: return`(env_check보다 먼저 떠야 함) 무검증.
- **수정(TDD)**: RAW_DATA_DIR 비우고 main() → env_check/ask 호출 없이 안내메시지 후 return 검증.

---

## 🟢 LOW (4)

### L1. 안건 섹션이 시간순이 아닌 LLM 순서로 렌더 — `summarize.py:294`
- 슬라이싱은 start_sec 정렬하지만 최종 조립은 원순서 `zip`+`enumerate` → 안건이 역순이면 번호/시각이 거꾸로.
- **수정**: 조립 전 `sorted(zip(agendas, merged_chunks), key=lambda ac: ac[0]['start_sec'])`.

### L2. `chat_agent` 에러전파 계약 미검증 — `chat_agent.py:43`
- docstring은 "예외 전파"라는데 테스트는 성공/파싱만. (research.py엔 동일 계약의 테스트 있음)
- **수정(TDD)**: `requests.post`가 ConnectionError 던지게 monkeypatch → `pytest.raises` 확인.

### L3. env_check가 beautifulsoup4 누락 — `env_check.py:66`
- research.py 상단이 `bs4` import. research는 `interactive_main.py:168`에서 지연 import(try/except 밖) → 자료조사 켜면 전사 다 끝나고 ImportError 크래시.
- **수정**: `required_packages`에 `bs4` 추가.

### L4. Ollama 에러스트림 시 빈 요약 조용히 반환 — `summarize.py:197`
- 200이지만 스트림에 `{"error":...}`만 오면 chunks 비어 `""` 반환, 예외·경고 없음 → 빈 .md + "완료됐어요!" 거짓 성공.
- **수정**: 스트림 라인에 `error` 필드면 raise/log, 최종 결과가 빈 문자열(또는 done 미수신)이면 경고/예외.

---

## 근본 원인 2 클러스터
1. **"비싼 전사·화자분리 다 끝난 뒤 요약 단계에서 죽거나 조용히 실패"** — H2·M1·L4. Ollama 호출 에러처리가 들쭉날쭉(감싼 곳/안 감싼 곳, docstring은 감싼다고 거짓). → **요약 경로 에러처리 일원화**가 최우선.
2. **preflight(env_check)가 "빨리·친절히 실패" 목적인데 정작 구멍** — H3·M7·L3.

## 권장 수정 순서 (TDD, 맥에서)
1. **H2 + M1 + L4** (요약 경로 에러처리 일원화 — 한 덩어리로)
2. **H3 + M7 + L3** (preflight 보강)
3. **H1** (ASR 재실행 제거 — 리팩터)
4. **M2, M3** (성능)
5. **M4, M5** (레거시 정리·중복 제거)
6. **M6, M8, L1, L2** (테스트·마이너)

## 참고: 미해결 별개 이슈
- 요약 모델 `gemma4:31b-mlx` 확정됐으나 **`"think": false` 미적용**(`_summarize_one`/`segment_agendas` payload) — thinking 노이즈/속도. (NEXT_STEPS 잔여 항목)
- `02.script` 사본은 `interactive_main.py`·tests 없는 **구버전 부분사본** → 정리 대상(M4 맥락).
