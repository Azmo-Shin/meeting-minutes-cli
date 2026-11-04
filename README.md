<p align="center"><img src="assets/header.svg" alt="meeting-minutes-cli" width="100%"></p>

> 개인 도구로 쓰던 코드를 사내 용어·회의 자료 없이 다시 정리해 2026-11에 새로 올린 공개본입니다. 그래서 커밋 기록이 짧습니다. 단위 테스트 187개(`tests/`, 파일 9개)가 오디오 파일 없이 통과합니다(`python -m pytest tests`).

# meeting-minutes

회의/강의 음성 파일을 대화형으로 물어보면서 텍스트로 변환하고, 로컬 LLM(Ollama)으로
정리된 회의록/강의노트를 만드는 CLI 도구. 완전히 오프라인으로 동작하며(자료조사 기능만
예외), 별도 명령줄 옵션 없이 실행만 하면 대화로 필요한 정보를 물어본다.

- **meeting 모드**: MLX Whisper(전사+단어타임스탬프) + 화자분리(pyannote) → 화자별 회의록
  (요약/참석자별 발언/논의내용/결정사항/액션아이템), 여러 안건이면 안건별로 나눠서 정리
- **lecture 모드**: MLX Whisper 단독(화자분리 없이 빠르게) → 강의노트
  (요약/주제별 정리/개념/과제)

## 사전 준비

1. **Ollama + 모델**: Ollama가 `localhost:11434`에서 실행 중이어야 하고, 아래 두 모델이 필요
   ```bash
   ollama pull gemma4:26b        # 대화(질문 답변 해석)용
   ollama pull qwen3-coder:30b   # 회의록/강의노트 작성, 자료조사 요약용
   ```
2. **HuggingFace 토큰** (meeting 모드만 필요, 화자분리 모델용):
   - [huggingface.co](https://huggingface.co) 가입
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1), [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0) 페이지에서 약관 동의
   - Settings → Access Tokens에서 토큰 발급 후 `HF_TOKEN` 환경변수로 설정 (예: `~/.zshrc`에 `export HF_TOKEN=hf_xxx`)

시작할 때 위 조건이 하나라도 안 갖춰져 있으면, 실행하자마자 무엇이 문제인지 정확히
알려주고 멈춘다 (애매하게 실패하지 않도록 사전 점검을 항상 먼저 함).

## 설치

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**ffmpeg 연결** (오디오 로딩에 필요, `imageio-ffmpeg`로 arm64 macOS 바이너리를 받아서 PATH에 연결):
```bash
mkdir -p ~/.local/bin
ln -sf "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" ~/.local/bin/ffmpeg
export PATH="$HOME/.local/bin:$PATH"   # ~/.zshrc에 추가해두면 매번 안 해도 됨
```

## 사용법

처리할 음성 파일을 `01.data/01.raw_data/` 폴더에 넣고 실행:

```bash
python interactive_main.py
```

그러면 대화로 필요한 걸 물어본다 (자유롭게 답해도 AI가 알아들음):

```
처리할 음성 파일을 골라주세요!
1. 회의녹음.m4a
2. 강의녹음.m4a
> 1

이 녹음이 회의인가요, 아니면 강의인가요?
> 회의요

▶ [1/4단계] 참석자 수 확인
혹시 몇 분이 참석하셨는지 아세요? 모르시면 그냥 넘어가셔도 괜찮아요.
> 4명이요

▶ [2/4단계] 음성 분석 중 (전사 + 화자 구분 — 녹음 길이에 따라 몇 분 정도 걸릴 수 있어요)
...

▶ [3/4단계] 자료조사 여부 확인
회의에서 언급된 내용을 자동으로 웹검색해서 조사 리포트도 만들어드릴까요? (y/n)
> y

▶ [4/4단계] 자료조사 + 내용 정리 중...
...

완료됐어요! 결과는 03.result/회의녹음.md 에서 확인하실 수 있어요.
```

지금 몇 단계까지 왔는지는 항상 `▶ [n/전체]단계` 배너로 보여준다. 터미널 화면에는
대화·진행 배너·경고 이상만 보이고, 상세한 기술 로그(패키지 버전, 처리 시간 등)는
화면을 지저분하게 만들지 않도록 `99.etc/logs/`의 로그 파일에만 남는다.

화자 수를 알려줬는데 실제로 감지된 화자 수가 다르면, "n명이라 하셨는데 실제론 m명
감지됐어요, 그대로 진행/힌트 없이 재분석/다른 숫자로 재분석" 중 골라서 재시도할 수 있다.

## 폴더 구조 (입력 → 출력)

| 내용 | 위치 |
|---|---|
| **처리할 음성 파일 (입력)** | `01.data/01.raw_data/` |
| 원본 전사 텍스트 | `01.data/02.pre_data/` |
| 화자·시간 정보 포함 구조화 데이터(JSON) | `01.data/03.res_data/` |
| **최종 회의록/강의노트 (결과물)** | `03.result/` |
| 상세 기술 로그 (문제 생기면 확인) | `99.etc/logs/` |

## 사용하는 AI 모델의 역할

| 모델 | 역할 |
|---|---|
| MLX Whisper | 음성 → 텍스트 전사 (단어 단위 타임스탬프 포함) |
| pyannote (via whisperx) | 화자분리 — "이 구간은 누구 목소리인지" 구분 (meeting 모드만) |
| gemma4:26b | 대화 중 사용자의 자유 답변 해석 (질문 문구 자체는 고정 문구라 AI를 안 씀 — 속도상 이유) |
| qwen3-coder:30b | 회의록/강의노트 작성, 안건 구분, 자료조사 결과 요약 |

전부 로컬(Ollama)에서 돌아가며, 자료조사 기능을 켰을 때만 실제 인터넷(DuckDuckGo 웹검색)에
접속한다. 그 외에는 완전히 오프라인으로 동작 (모델이 한 번 로컬에 받아진 뒤부터).

## 성능 (Apple Silicon 가속)

전사(ASR)는 **MLX Whisper**(Apple Silicon 네이티브), 화자분리는 **pyannote+MPS**를 사용.
둘 다 실측 검증을 거쳐 CPU 기반(faster-whisper+wav2vec2 정렬) 대비 크게 빨라짐 (5분 클립 기준):

| 단계 | 이전 (CPU/wav2vec2) | 현재 (MLX/MPS) |
|---|---|---|
| 전사 | 42.5s | **13~18s** (약 2.3배) |
| 정렬 | 30.1s | **제거됨** (아래 참고) |
| 화자분리 | 22.2s (CPU 기준 424.8s) | **20~24s** (MPS, 약 17배) |

**정렬(wav2vec2) 단계를 통째로 제거한 이유**: 별도 실측 검증 결과, wav2vec2 강제정렬이
일부 세그먼트에서 실패하면 이후 단어들의 타임스탬프가 연쇄적으로 비현실적일 만큼 압축되는
문제가 있었음 (전체 단어의 30.7%가 0.05초 미만의 비현실적 타임스탬프를 가짐). MLX Whisper가
자체 제공하는 단어 타임스탬프는 이 비율이 2.4%로 훨씬 안정적이라, 정렬 단계 없이 MLX 타임스탬프를
그대로 화자분리에 사용함 — 속도와 정확도를 동시에 개선.

**화자 배정은 세그먼트(문장) 단위로 다수결**: 단어 단위로 화자를 배정하면 짧은 단어 하나하나가
다른 화자로 튀어 텍스트가 심하게 조각나므로, MLX의 자연스러운 문장 단위 세그먼트 안에서 화자별
겹침 시간을 합산해 다수결로 배정함.

**화자분리 클러스터링 튜닝**: pyannote 기본 설정(`min_cluster_size=12`)은 실제 회의
오디오에서 총 발화 수십 초 미만인 잡음성 미세 클러스터를 추가로 만들어내는 경향이 있어,
`min_cluster_size=20`으로 올려 잡음성 클러스터를 실제 화자로 흡수시킴 (진짜 화자들의
총 발화량은 실측상 거의 그대로 보존됨을 확인).

## 자료조사 (선택 기능)

회의 전사를 LLM이 읽고 "외부 검색이 필요한 항목"(사실 확인·규정·타 사례 등)을 뽑아낸 뒤,
API 키 없는 DuckDuckGo 검색으로 실제 웹 검색을 해서 출처 포함 조사 리포트를 만든다.
회의록 요약과 동시에(스레드 병렬) 실행되고, 최종 결과 파일 맨 아래에 `## 자료조사`
섹션으로 덧붙여진다. Ollama 서버 부하를 피하기 위해 조사 항목들은 순차 처리된다
(항목이 여러 개면 그만큼 시간이 더 걸림).

인터넷 연결이 필요해서(로컬 전용 원칙에서 벗어남) 대화 중 켤지 물어보고, 끄면 완전
오프라인으로 진행된다.

## 알려진 제약사항

- **동시에 말이 겹치는 구간(overlapping speech)**: Whisper는 여러 화자를 동시에 분리해서 인식하지 못함. 겹치는 구간은 한쪽 화자로 뭉뚱그려지거나, 화자분리가 불확실하면 `UNKNOWN`으로 표시됨.
- **화자분리 정확도**: 아주 짧게(파편적으로) 말하는 참석자는 목소리 기반 클러스터링에서 다른 화자에 섞이거나 `UNKNOWN`으로 빠질 수 있음 — 참석자 수를 대화 중 알려주면 정확도가 올라감.
- 작은 Whisper 모델(기본 `small`)은 가끔 같은 구절을 반복 생성하는 환각(hallucination) 현상이 있을 수 있음 — 자동으로 감지해서 첫 등장 1회만 남기고 잘라내지만, 완전히 없어지진 않음.

## 코드 구조

```
meeting-minutes/
├── interactive_main.py  # 대화형 진입점 (전체 흐름/순서를 고정하는 오케스트레이터)
├── chat_agent.py         # 대화 질문 문구 + 사용자 자유 답변 해석 (Ollama gemma4:26b)
├── env_check.py          # 실행 전 환경/의존성 사전 점검
├── diarization_cache.py  # 화자분리 모델 캐시 확인/다운로드
├── config.py              # 폴더 트리 경로 정의
├── transcribe.py          # STT(MLX Whisper) + 화자분리(pyannote)
├── summarize.py           # 모드별 Ollama 시스템 프롬프트로 회의록/강의노트 작성
├── research.py            # 자료조사 (항목 추출 -> 웹검색 -> 병렬 요약)
├── requirements.txt
└── tests/                 # 각 모듈별 단위 테스트
```

### 레거시 (더 이상 기본 인터페이스 아님)

- `main.py` — 명령줄 플래그(`--mode`, `--num-speakers` 등)로 쓰던 예전 CLI. 현재 기본
  실행 경로는 위의 `interactive_main.py`(대화형)이며, 이쪽이 관리·테스트되고 있음.
- `api_server.py` — 예전 `main.py`를 서브프로세스로 호출하던 Open WebUI 연동용 서버.
  `interactive_main.py` 기준으로 업데이트되지 않았음.
- `pipeline_overview.py` — 예전 파이프라인 실험용 스크립트.
