# 대화형 회의록 변환 에이전트 설계

## 배경

지금까지 `meeting-minutes`는 CLI 플래그(`--mode meeting/lecture`, `--num-speakers` 등)로 조작하는 도구였고, `2026_07_test`는 이를 폴더트리 기반(`01.data/01.raw_data`에 넣고 실행 → `03.result`에 결과 저장)으로 감싼 실험용 사본이었다. `2026_07_test/02.script`의 `transcribe.py`/`summarize.py`는 오늘 `meeting-minutes`에 추가한 반복 할루시네이션 필터·안건분리 기능이 반영되지 않은 이전 버전이다.

이번 설계는 두 가지를 합친다: (1) `2026_07_test`의 폴더트리 방식(`config.py`, `env_check.py`)을 그대로 가져오면서 스크립트는 `meeting-minutes`의 최신 버전으로 교체, (2) CLI 플래그 대신 로컬 LLM(Ollama의 `gemma4:26b`)과 자연어로 대화하며 진행하는 방식으로 진입점을 새로 만든다.

## 목표

- 사용자가 `01.raw_data`에 음성파일을 넣고 실행만 하면, 어떤 파일/모드/화자수/자료조사 여부를 자연어 대화로 물어보고 진행
- 화자수는 신뢰도를 위해 **디아라이제이션 실행 전에** 먼저 물어보고, 실행 후 **실제 감지된 화자 수와 대조 검증(크로스체크)**
- `--research`를 켜지 않는 한 **완전 오프라인** 동작을 구조적으로 보장 (화자분리의 Hugging Face 네트워크 확인 요청까지 차단)
- 대화의 "흐름 순서"는 파이썬 코드가 고정 — LLM은 질문을 자연스럽게 표현하고 사용자의 자유 답변을 해석하는 역할만 수행 (자율적으로 도구를 선택/호출하지 않음). 이렇게 해야 정해진 분석 절차에서 벗어나지 않음이 구조적으로 보장됨
- 기존 `meeting-minutes`(git 저장소, TDD로 테스트됨)를 소스로 유지하고, `2026_07_stt`는 그 배포본(복사본) — 로직은 `meeting-minutes`에서 개발/테스트하고 복사해서 내보냄

## 아키텍처

```
meeting-minutes/                      (기존 git 저장소 — 소스 오브 트루스)
├── transcribe.py, summarize.py, research.py   (기존, 오늘 TDD로 수정 완료)
├── chat_agent.py                      [신규] Ollama(gemma4:26b) 대화 헬퍼
├── interactive_main.py                [신규] 대화형 진입점 (신규 개발/테스트는 여기서)
└── tests/test_chat_agent.py           [신규]

2026_07_stt/                          (2026_07_test 폴더트리 복제, 배포본)
├── 01.data/{01.raw_data,02.pre_data,03.res_data,04.model}/
├── 02.script/
│   ├── config.py, env_check.py       (2026_07_test에서 복사, env_check만 오프라인 설정 추가)
│   ├── transcribe.py, summarize.py, research.py, chat_agent.py, interactive_main.py
│   │                                  (meeting-minutes에서 복사한 최신본)
│   └── requirements.txt
├── 03.result/
└── 99.etc/logs/
```

`2026_07_stt`는 코드를 새로 작성하는 곳이 아니라 **배포 타깃**이다. 새 로직(`chat_agent.py`, `interactive_main.py`)은 `meeting-minutes`에서 TDD로 만들고 테스트한 뒤, 기존 스크립트들과 함께 `2026_07_stt/02.script/`로 복사한다. 이렇게 하면 `meeting-minutes`의 pytest 인프라(conftest.py, tests/)를 그대로 재사용할 수 있고, 향후 `meeting-minutes`가 개선되면 같은 복사 과정으로 `2026_07_stt`도 갱신할 수 있다.

## 컴포넌트

### `chat_agent.py` (신규, meeting-minutes)

Ollama `/api/chat`(`gemma4:26b`, `stream=False`)을 감싸는 얇은 헬퍼. 판단/의사결정을 하지 않고 딱 두 함수만 제공:

- `phrase_question(step: str, context: dict) -> str` — 정해진 단계에 대한 질문을 자연스러운 한국어 문장으로 생성. 예: `step="select_file"`, `context={"files": [...]}` → "안녕하세요! 처리할 음성 파일을 골라주세요: 1. 회의_260716.m4a ..."
- `parse_reply(step: str, user_reply: str, context: dict) -> Any | None` — 사용자의 자유 답변을 그 단계에 맞는 구조화된 값으로 해석. 해석 실패/모호하면 `None` 반환 (재질문 신호)
  - `select_file` → 파일 인덱스(int) 또는 None
  - `mode` → `"meeting"` | `"lecture"` | None
  - `speaker_count` → `int`(아는 경우) | `"unknown"`(모르는 경우) | None(해석 불가)
  - `confirm_mismatch` → `"accept"` | `"retry_no_hint"` | `"retry_with"`(+숫자) | None
  - `yes_no` → `bool` | None

### `interactive_main.py` (신규, meeting-minutes → 2026_07_stt/02.script/main.py로 복사)

기존 `2026_07_test/02.script/main.py`의 argparse 흐름을 대체하는 대화형 진입점. **단계 순서는 코드가 고정**:

1. `env_check.check_or_exit()` — 기존 그대로. 이 시점에 오프라인 관련 환경변수도 이미 설정되어 있어야 함
2. 파일 선택 — `config.RAW_DATA_DIR` 목록 → `phrase_question("select_file")` → `input()` → `parse_reply` → 실패시 최대 3회 재질문 후 순수 번호입력 폴백
3. 모드 확인 — `phrase_question("mode")` → 해석 (동일 재질문 규칙)
4. **(meeting만) 화자수 선확인** — `phrase_question("speaker_count")`로 "몇 분 참석하셨는지 아세요?" 질문 → 아는 경우 그 수를 `num_speakers` 힌트로, 모르는 경우 힌트 없이 `transcribe_meeting()` 1회 실행
5. **(meeting만) 크로스체크** — 반환된 세그먼트에서 고유 화자 라벨 수 집계 → 사용자가 준 수와 비교
   - 일치 또는 처음부터 몰랐던 경우 → 그대로 진행
   - 불일치 → `phrase_question("confirm_mismatch", {given, detected})`로 안내 → `accept`(그대로 진행) / `retry_no_hint`(힌트 없이 재실행) / `retry_with`(다른 수로 재실행) 중 사용자 선택. **재실행은 최대 1회**로 제한(무한루프/자원낭비 방지) — 재실행 후에는 결과가 무엇이든 그대로 확정
6. **(meeting만) 자료조사 여부** — `phrase_question("research")` → y/n (이 단계에서 켤 때만 인터넷 사용)
7. 실행 — 기존 `summarize()`(+선택시 `research.run_research_pipeline()`) 그대로 호출. lecture는 화자수/자료조사 단계 자체를 건너뛰고 곧장 `transcribe_lecture()` → `summarize()`
8. 저장 — `02.pre_data`/`03.res_data`/`03.result`/로그. 기존 `2026_07_test/02.script/main.py`의 저장 로직 그대로 재사용. 완료 안내 문구도 `phrase_question("done", {result_path})`로 자연스럽게 생성

### `env_check.py` 수정 (2026_07_test에서 복사 후 추가)

시작 시 `os.environ.setdefault("HF_HUB_OFFLINE", "1")`을 추가. `--research`가 켜지는 시점(런타임)에는 이미 화자분리가 끝난 뒤라 영향 없음 — DuckDuckGo 검색은 HF_HUB_OFFLINE과 무관한 별도 네트워크 경로.

**신규: 화자분리 모델 캐시 존재 확인 (`check_diarization_cache()`)** — "캐시에 있다"는 전제를 매번 실제로 검증한다 (사용자가 캐시를 지웠거나 다른 머신으로 옮긴 경우 대비):

1. `huggingface_hub.scan_cache_dir()`(또는 `try_to_load_from_cache`)로 `pyannote/speaker-diarization-3.1`, `pyannote/segmentation-3.0` 두 저장소가 로컬 캐시에 실제로 존재하는지 확인
2. **있으면** → `HF_HUB_OFFLINE=1` 유지, 그대로 진행 (완전 오프라인)
3. **없는데 인터넷 연결 가능** → 이번 실행에서만 일시적으로 `HF_HUB_OFFLINE` 해제하고 정상 다운로드(이 시점엔 `HF_TOKEN` 필요) → 캐시에 저장 완료 후 다시 `HF_HUB_OFFLINE=1`로 복귀해 이후 단계는 오프라인 진행
4. **없는데 인터넷도 안 됨** → 대화 시작 전에 명확한 에러로 중단: "화자분리 모델이 아직 로컬에 없어서 최초 1회는 인터넷 연결이 필요합니다. 연결 후 다시 실행해주세요." (기존 `env_check`의 "치명적 문제는 대화 전에 차단" 철학과 동일)

이 확인은 매 실행마다 하지만, 캐시가 이미 있는 정상 케이스에서는 파일 존재 확인만이라 매우 가벼움(네트워크 요청 없음).

## 데이터 흐름

```
사용자 실행
  → env_check (+ HF_HUB_OFFLINE=1 설정)
      └─ 화자분리 모델 캐시 확인 → 없으면: 인터넷 가능시 다운로드 후 오프라인 복귀 / 불가능하면 에러 중단
  → [대화] 파일 선택 (Gemma phrase+parse)
  → [대화] 모드 선택
  → (meeting) [대화] 화자수 사전 확인
  → (meeting) transcribe_meeting(num_speakers=힌트 or None)  [오프라인]
  → (meeting) 감지된 화자수 vs 사용자 응답 크로스체크 → 불일치시 [대화] 재확인 → (선택시) 1회 재실행
  → (lecture) transcribe_lecture()  [오프라인]
  → (meeting) [대화] 자료조사 여부
  → summarize() [오프라인] (+선택시 research.run_research_pipeline() [온라인, 이때만])
  → 01.data/02.pre_data, 01.data/03.res_data, 03.result 저장 + 로그
  → [대화] 완료 안내
```

## 에러 처리

| 상황 | 처리 |
|---|---|
| Ollama 미실행/모델 없음 등 치명적 환경 문제 | `env_check`에서 대화 시작 전에 차단 (기존과 동일) |
| 화자분리 모델 캐시가 없음 + 인터넷 연결 가능 | 이번 실행만 일시적으로 온라인 허용해 다운로드 후 캐시 저장, 이후 다시 오프라인 진행 |
| 화자분리 모델 캐시가 없음 + 인터넷도 안 됨 | 대화 시작 전 에러로 중단, "최초 1회는 인터넷 연결 필요" 안내 |
| Gemma가 사용자 답변을 해석 못함 (`parse_reply` → None) | 같은 단계 재질문, 최대 3회. 초과시 규칙기반 입력(예: "숫자만 입력하세요")으로 폴백 |
| 화자수 불일치 후 재실행 선택 | 최대 1회만 허용, 이후 결과는 그대로 확정 (무한 재시도 방지) |
| 전사/화자분리/요약 자체의 실패 | 기존 파이프라인과 동일하게 예외 전파 후 종료 (요약은 핵심 산출물이라 부분성공 허용 안 함 — 기존 `2026-07-16` 설계 원칙과 동일) |
| `--research` 활성화했는데 네트워크 없음 | 기존 `main.py`와 동일하게 회의록은 정상 저장, 자료조사 섹션만 오류 메시지로 대체 |

## 오프라인 보장 범위

- 완전 오프라인: 전사(MLX Whisper), 화자분리(pyannote, `HF_HUB_OFFLINE=1`로 네트워크 확인 차단), 대화(Gemma)+요약(Ollama 전체)
- 온라인 필요: `research` 옵션을 사용자가 명시적으로 켰을 때만 (DuckDuckGo 검색)
- 전제조건: pyannote 가중치(`speaker-diarization-3.1`, `segmentation-3.0`)와 MLX Whisper 모델이 로컬 캐시에 있어야 함. 매 실행 시 `env_check`가 실제로 존재를 확인하며, 없으면 인터넷 연결 시 자동 다운로드 후 오프라인으로 복귀하고, 연결도 안 되면 명확한 에러로 안내 (오늘 검증 과정에서 이미 다운로드 완료된 상태라 정상 케이스에서는 그냥 통과)

## 테스트 계획

- `chat_agent.py`의 `parse_reply()`: 각 `step`별로 정상/모호/범위밖 자유입력에 대해 기대 구조값 또는 `None`을 반환하는지 TDD로 검증. LLM 호출은 `monkeypatch`로 대체 (오늘 `summarize.py`에서 쓴 패턴과 동일)
- 화자수 크로스체크 로직(감지된 화자수 집계 + 불일치 판정): 순수 함수로 분리해서 유닛테스트
- `phrase_question()`: 실제 LLM 출력이 핵심이라 유닛테스트 가치가 낮음 — 호출 성공 여부만 스모크 테스트
- 전체 흐름: 실제 오디오로 수동 통합검증 (오늘 Task 4와 동일한 방식) — 파일선택→모드→화자수(정확한 경우/틀린 경우 둘 다)→자료조사 안 켠 상태에서 완전 오프라인 확인(네트워크 끈 채로 실행해보는 것도 포함)

## 범위 밖 (Out of Scope)

- 진짜 자율 tool-calling 에이전트(LLM이 스스로 도구를 선택/호출) — 정해진 절차에서 벗어날 위험 때문에 이번 설계에서 채택 안 함
- RAG/지식베이스 검색 — 이번 요청의 "RAG"는 고정 워크플로 준수를 의미했던 것으로 확인되어, 별도 벡터검색/지식베이스는 범위 밖
- 여러 파일 일괄(batch) 처리 — 한 번에 한 파일만 대화로 선택
- `2026_07_test` 폴더 자체의 수정 — 그대로 유지, `2026_07_stt`는 별도 신규 폴더
