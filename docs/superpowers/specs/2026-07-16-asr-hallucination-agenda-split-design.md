# ASR 할루시네이션 방지 + 안건별 요약 분리 설계

## 배경

`/superpowers:brainstorming`으로 기존 회의록 파이프라인의 산출물을 실제 녹음본(260709, 회의_260716) 기준으로 재검토했다.

애초 가장 심각하다고 판단했던 "화자분리 실패"(한 화자가 전체 발화를 독식하는 문제)는 재현 시도 5회에서 모두 재현되지 않았다. 과거에 검토했던 산출물이 이후 버그 수정 전의 오래된 파일이었던 것으로 확인되어, 이 항목은 **조치 불필요**로 결론지었다.

대신 260709 원본 전사문(`/tmp/260709_retest.txt`)을 직접 재검토하는 과정에서 실제로 존재하는 문제 두 가지를 확인했다:

1. **ASR 할루시네이션 반복루프**: 34:13~34:42(전체 34:42 중 마지막 29초) 구간에서 MLX Whisper가 "안녕하세요 여러분"을 150회 이상 반복 생성. 무음/잡음 구간에서 디코더가 루프에 갇히는 Whisper의 알려진 실패 패턴.
2. **안건 구조 미반영**: 00:00~29:59 구간은 사실 안건이 2개(AI 활용 교육 PT 리뷰 / 상권분석 AI모델 데모)인데, 요약본은 이를 구분 없이 하나의 흐름으로만 서술함. 내용 자체가 누락되진 않았지만, 안건별로 나눠 보여주는 게 실사용에 훨씬 유용함.

## 목표

- ASR 할루시네이션(반복루프)이 요약 품질을 오염시키지 않도록 방지
- 한 녹음에 여러 안건이 섞여 있을 때, 요약을 안건별로 구조화해서 출력
- 완전 로컬/오프라인 유지, 처리시간 증가는 허용
- 단일 안건 회의(현재 대다수 케이스)는 기존 출력과 동일하게 유지 (회귀 없음)
- lecture 모드는 이번 변경 범위 밖

## 아키텍처

```
transcribe_meeting()  [transcribe.py, 수정]
  └─ mlx_whisper.transcribe(..., hallucination_silence_threshold=2.0)
       (condition_on_previous_text는 기본값 True 유지 — 아래 "검토한 대안" 참고)
  └─ _strip_repetition_hallucination(segments)   [신규] 반복루프 후처리 필터
  └─ (기존과 동일) 화자 배정

format_speaker_transcript()  [기존, 변경 없음]

summarize()  [summarize.py, 확장]
  └─ mode == "meeting"일 때:
       segment_agendas(transcript_text, model, host)  [신규]
         → LLM에게 안건 경계를 초 단위로 JSON 반환하도록 요청
       안건 1개 → 기존과 동일한 단일 요약 (헤더 없음)
       안건 2개 이상 → 안건별로 전사문 슬라이스 → 각각 요약 → 헤더 붙여 조립
  └─ mode == "lecture"는 변경 없음
```

## 컴포넌트 상세

### 1. `transcribe.py` — 할루시네이션 필터

- `mlx_whisper.transcribe()` 호출에 `hallucination_silence_threshold=2.0` 추가. 무음 구간 인접 세그먼트가 할루시네이션으로 의심될 때 무음 경계에서 잘라내는 Whisper 내장 휴리스틱.
- `condition_on_previous_text`는 **기본값(True) 유지**. 끄면 반복루프는 막히지만 정상 구간의 문맥 기반 디코딩 정확도가 전역적으로 떨어질 위험이 있고, 이미 아래 후처리 필터로 충분히 방어되므로 굳이 정확도를 희생하지 않는다.
- 신규 함수 `_strip_repetition_hallucination(mlx_segments: list[dict]) -> list[dict]`:
  - 각 세그먼트의 단어열에서 1~8단어 길이의 반복 단위를 탐색
  - **반복횟수 ≥ 10회 AND (반복 단위 글자수 × 반복횟수) ≥ 100자**를 모두 만족할 때만 할루시네이션으로 판단 (반복 구간 전체의 글자수 합산 기준, 첫 등장분 포함)
    - 이 이중 기준은 실제 전사문에서 발견한 정상 발화("예. 예. 예. 예. 예. 예. 예." — 7회 × 약 3자 = 약 20자)를 오탐하지 않기 위함. 실제 할루시네이션 사례(150회+ × "안녕하세요 여러분 " 약 10자 = 수천 자)와는 자릿수 차이로 격차가 크다.
  - 판단되면 반복 시작 지점 이후를 잘라내고 "(반복 구간 자동 축약됨)" 표시를 남김
  - `_assign_speakers_to_segments()` 호출 전, ASR 직후 단계에 적용

### 2. `summarize.py` — 안건 분리 + 안건별 요약

- 신규 상수 `SEGMENT_AGENDA_PROMPT`: "전사문에서 명확히 구분되는 안건이 몇 개인지 판단하고, 각 안건의 제목과 시작~종료 시각(초 단위 정수)을 JSON 배열로만 출력. 안건이 하나면 항목 1개짜리 배열." (MM:SS 문자열이 아닌 **초 단위 정수**로 요청 — `_format_timestamp()`가 1시간 기준으로 MM:SS/H:MM:SS를 혼용하는 것과 무관하게 항상 명확히 파싱 가능하게 하기 위함)
- 신규 함수 `segment_agendas(transcript_text: str, model: str, host: str) -> list[dict]`:
  - `research.py`의 `extract_research_topics()`와 동일한 패턴으로 LLM 호출 + `[`~`]` 위치 탐색 후 `json.loads` 파싱
  - 반환값 각 항목: `{"title": str, "start_sec": int, "end_sec": int}`
  - 파싱 실패 / 빈 배열 / 시작-종료 역전 / 범위 밖 타임스탬프 → `[{"title": None, "start_sec": 0, "end_sec": 10**9}]` (`end_sec`은 사실상 무한대를 뜻하는 정수 센티널 — 타입을 `int`로 일관되게 유지해 `_slice_transcript_by_time()`이 그대로 처리 가능. 결과적으로 안건 1개, 전체 구간 폴백)
- 신규 함수 `_slice_transcript_by_time(transcript_text: str, start_sec: int, end_sec: int) -> str`:
  - `format_speaker_transcript()`가 만든 `[MM:SS]`/`[H:MM:SS]` 줄 앞머리를 파싱해서 초 단위로 환산 후 범위 필터링
  - 슬라이스 결과가 0줄이면 해당 안건 skip
- 기존 LLM 호출/스트리밍 로직을 `_summarize_one(transcript_text, mode, model, host, timeout, show_progress)` 헬퍼로 추출 — 단일요약 경로와 안건별 반복 호출 경로가 동일 헬퍼를 재사용해 로직 중복 방지
- `summarize()` 공개 시그니처는 변경 없음. 내부적으로:
  - `mode == "lecture"` → 기존과 동일하게 `_summarize_one()` 1회 호출
  - `mode == "meeting"` → `segment_agendas()` 호출 → 안건 1개면 `_summarize_one()` 1회(헤더 없음), 2개 이상이면 안건별로 `_summarize_one()` 반복 호출 후 `## 안건 N: 제목 (MM:SS~MM:SS)` 헤더로 조립 (헤더의 MM:SS 표시는 `start_sec`/`end_sec`을 기존 `transcribe.py`의 `_format_timestamp()`로 변환 — 별도 포맷 함수 새로 만들지 않고 재사용)
  - 안건별 슬라이스가 전부 0줄이 되는 극단적 경우 → 안건 1개(전체 구간) 폴백과 동일하게 처리

### 검토했지만 채택 안 한 대안

- **`condition_on_previous_text=False` 전역 적용**: 반복루프를 더 확실히 막지만, 정상 구간 ASR 정확도 저하 위험이 있고 이미 이중 안전장치(silence threshold + 후처리 필터)로 충분해 채택하지 않음.
- **안건분리를 `agenda.py` 별도 모듈로 분리**: `research.py`와 같은 패턴이라 처음엔 이 방향을 제안했으나, 사용자가 `summarize.py` 통합을 선택함. 안건 분리는 "회의 하나를 요약한다"는 `summarize()`의 책임과 밀접하게 얽혀 있어 통합도 합리적인 선택.

## 데이터 흐름 요약

```
audio → transcribe_meeting() → [hallucination 필터 적용된] segments
      → format_speaker_transcript() → transcript_text (타임스탬프 포함)
      → summarize(transcript_text, mode="meeting")
           → segment_agendas() → [{title, start_sec, end_sec}, ...]
           → (안건별) _slice_transcript_by_time() → _summarize_one() → 조립
      → main.py가 --research 옵션 시 병렬로 run_research_pipeline() 실행 (전체 transcript_text 대상, 변경 없음)
      → 최종 마크다운 저장
```

## 에러 처리

| 상황 | 처리 |
|---|---|
| `segment_agendas()` JSON 파싱 실패/빈 배열/타임스탬프 역전·범위밖 | 안건 1개(전체 구간)로 폴백, 기존 단일요약과 동일 출력 |
| 특정 안건 슬라이스가 0줄 | 해당 안건 skip |
| 모든 안건 슬라이스가 0줄 | 안건 1개(전체 구간) 폴백 |
| 반복 판정: 반복횟수·글자수 중 하나만 충족 | 축약하지 않음 (정상 발화로 간주) |
| Ollama 자체 장애/타임아웃 (segment_agendas 포함 모든 LLM 호출) | 기존과 동일하게 예외 전파, 프로그램 종료. 요약은 핵심 산출물이라 research처럼 부분성공을 허용하지 않음 (기존 `main.py`의 `summarize_future.result()`에 try/except 없는 것과 동일 원칙) |

## 테스트 계획

1. **반복필터**: 260709 파일 재실행 → 34:13 구간 할루시네이션 텍스트가 사라지는지, 24번 줄의 정상 반복("예" 7회)은 그대로 보존되는지 확인
2. **안건분리**: 260709 파일(안건 2개로 육안 확인됨) 재실행 → "안건 1 / 안건 2" 섹션으로 분리되어 출력되는지 확인
3. **회귀 확인**: 회의_260716(단일 안건, 정상 동작 이미 확인됨) 재실행 → 헤더 없이 기존과 동일한 단일요약 형태로 나오는지 확인 (안건분리 기능이 단일안건 케이스를 깨지 않는지)

## 범위 밖 (Out of Scope)

- lecture 모드 (안건분리 대상 아님, 단일 주제 전제)
- 화자 역할/직함 자동 추정 정확도 개선 (별도 이슈)
- ASR 오타 자동 교정 (별도 이슈)
- 자료조사(research) 검색 쿼리의 도메인 특화 (별도 이슈)
- `research.py`의 동작은 이번 변경과 무관 — 안건분리와 상관없이 전체 transcript_text를 그대로 대상으로 계속 동작
