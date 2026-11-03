# NEXT STEPS — 2026-07-28 핸드오프 (윈도우 세션 → 맥 작업용)

> 이 파일은 윈도우 Claude Code 세션에서 **내일 맥 작업을 위해 남긴 핸드오프 노트**다.
> 맥 Claude Code는 이 파일을 읽고 아래 순서대로 진행하면 된다.

## 이번 세션에서 정한 것 (배경)
- 요약 모델 `qwen3-coder:30b`(코드튜닝 모델)가 **한국어 회의록 요약에 부적합**으로 확인됨
  — 어색한 한국어 · 느림 · 환각(지어냄) · 경직된 형식, 사용자가 "전부 다 별로"라고 함.
- 별도 하드웨어(RTX 4070 Ti) 실측 A/B 결과:
  - `qwen3.5:9b` → 빠르지만 **한국어 응답에 중국어 혼입**("...`聊聊`하고 싶으시다면...") 확인 → 회의록엔 감점
  - `gemma4:12b` → 한국어가 훨씬 자연스러움 → **주력 후보**
  - `gemma4:26b`(MoE, 활성 3.8B) → 12b보다 품질 높고(MMLU-Pro 82.6) 오프로드돼도 빠름 → 후보
- (참고) `chat_agent`(대화 답변 해석)는 README상 `gemma4:26b` 사용 — **요약과 별개**, 그대로 둠.

## 목표
요약 LLM 교체(gemma4 계열) + thinking 끄기 + 실제 샘플 A/B로 확정.

## 순서 (이대로)

### 0. 먼저 동기화 (중요)
- `git pull` → 이 노트 받기 (새 파일이라 로컬 미커밋 작업과 충돌 없이 fast-forward 됨)
- `git status` → 맥 로컬의 **커밋 안 된 작업/하다 만 것** 파악
- 맥 작업분 커밋 → `git push` (여기서부터 GitHub와 완전 동기화)

### 1. 모델 준비
- `ollama list`로 현황 확인
- `ollama rm qwen3-coder:30b` (요약용 옛 모델 제거, ~19GB 확보)
- `ollama pull gemma4:12b` (새 요약 모델) · 필요시 `gemma4:26b`, `qwen3.5:9b`(A/B용)

### 2. 코드 변경 (TDD)
- `interactive_main.py`: `SUMMARY_MODEL = "gemma4:12b"`
- `summarize.py`: Ollama 호출 payload에 **`"think": False`** 추가
  → `_summarize_one`, `segment_agendas` **둘 다**

### 3. 실제 샘플 A/B
- 회의 샘플 하나로 **gemma4:12b vs gemma4:26b vs qwen3.5:9b** 비교
- 한국어 자연스러움 · 속도 · 형식/내용 정확도 → 최적 모델 확정

### 4. 남은 문제 진단
- **형식 경직** → `summarize.py`의 `MEETING_SYSTEM_PROMPT` 완화 (없는 섹션 생략 등)
- **내용 누락** → 안건분리 로직(`segment_agendas` / 슬라이싱 / `_merge_sparse_chunks`) 점검

## 주의
- 전사(MLX Whisper)는 **맥 전용** — 이번 변경 대상은 **요약부(Ollama)만**.
- 완전 윈도우 이식은 별도 작업 (전사부를 CUDA용 whisperx/faster-whisper로 교체 필요).
