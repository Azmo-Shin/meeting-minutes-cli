"""
Open WebUI에서 채팅창에 음성파일을 올리면 전사+화자분리+LLM 회의록 요약까지 끝난
완성된 회의록이 바로 나오게 하는 OpenAI 호환 STT API 서버.

Open WebUI는 STT 엔진을 "OpenAI 호환"으로 설정하면 내부적으로
POST {API_BASE_URL}/audio/transcriptions 를 호출한다 (multipart/form-data, 'file' 필드).

이 서버는 자체 로직을 갖지 않고, 업로드된 파일을 임시 저장한 뒤 **main.py를 그대로
서브프로세스로 실행**해서 결과를 돌려주는 얇은 어댑터다. main.py가 유일한 정식 파이프라인
구현체이고, 여기서는 그걸 호출만 한다 — 그래야 기능을 추가/수정할 때 main.py 한 곳만
고치면 CLI와 Open WebUI 양쪽에 자동으로 반영되고, 두 구현이 따로 놀 일이 없다.

실행:
  export HF_TOKEN=hf_xxx
  uvicorn api_server:app --host 0.0.0.0 --port 8090

환경변수:
  HF_TOKEN            (필수) pyannote 화자분리용
  WHISPER_SIZE         (기본 small) MLX Whisper 모델 크기
  SUMMARY_MODEL         (기본 qwen3-coder:30b) 회의록 정리에 쓸 Ollama 모델
  DEFAULT_NUM_SPEAKERS  (기본 자동 추정) 회의 참석자 수 고정하고 싶으면 지정
  ENABLE_RESEARCH       (기본 false) "true"로 두면 main.py에 --research를 붙여서 실행

Open WebUI 설정 (Admin Panel -> Settings -> Audio -> STT Settings):
  STT Engine: OpenAI
  API Base URL: http://host.docker.internal:8090/v1
  API Key: 아무 문자열 (검증 안 함)
  Model: 아무 값 (무시됨)

주의: 전사+화자분리+요약까지 다 하므로 짧은 회의도 1~2분, 긴 회의는 그 이상 걸릴 수 있음.
Open WebUI 쪽 STT 요청이 타임아웃 나면 컨테이너의 AIOHTTP_CLIENT_TIMEOUT 환경변수를
넉넉히(예: 600) 늘리고 재시작해야 할 수 있음.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse

app = FastAPI(title="Meeting STT + Summary (main.py를 그대로 호출)")

SCRIPT_DIR = Path(__file__).resolve().parent
MAIN_PY = SCRIPT_DIR / "main.py"

DEFAULT_NUM_SPEAKERS = os.environ.get("DEFAULT_NUM_SPEAKERS")  # 문자열 그대로 CLI 인자로 넘김
WHISPER_SIZE = os.environ.get("WHISPER_SIZE", "small")
SUMMARY_MODEL = os.environ.get("SUMMARY_MODEL", "qwen3-coder:30b")
ENABLE_RESEARCH = os.environ.get("ENABLE_RESEARCH", "false").lower() == "true"
SUBPROCESS_TIMEOUT = int(os.environ.get("SUBPROCESS_TIMEOUT", "1800"))  # 30분


@app.post("/v1/audio/transcriptions")
async def transcribe(file: UploadFile = File(...), model: str = Form(default=""),
                      language: str = Form(default="ko")) -> JSONResponse:
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        return JSONResponse(status_code=500, content={"error": "서버에 HF_TOKEN 환경변수가 설정되어 있지 않습니다."})

    t_request_start = time.time()
    suffix = Path(file.filename or "audio").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_in:
        tmp_in.write(await file.read())
        tmp_in_path = tmp_in.name
    tmp_out_path = tmp_in_path + ".md"
    upload_size_mb = os.path.getsize(tmp_in_path) / 1024 / 1024
    print(f"[api_server] 요청 접수: {file.filename} ({upload_size_mb:.1f}MB), research={ENABLE_RESEARCH}",
          file=sys.stderr, flush=True)

    cmd = [
        sys.executable, str(MAIN_PY), tmp_in_path,
        "--mode", "meeting",
        "--hf-token", hf_token,
        "--whisper-size", WHISPER_SIZE,
        "--model", SUMMARY_MODEL,
        "--out", tmp_out_path,
    ]
    if DEFAULT_NUM_SPEAKERS:
        cmd += ["--num-speakers", DEFAULT_NUM_SPEAKERS]
    if ENABLE_RESEARCH:
        cmd += ["--research"]

    try:
        # stdout/stderr를 캡처하지 않고 부모(uvicorn) 프로세스에 그대로 흘려보냄
        # -> api_server.log에서 main.py의 단계별 진행상황을 실시간으로 볼 수 있음
        proc = subprocess.run(cmd, cwd=str(SCRIPT_DIR), timeout=SUBPROCESS_TIMEOUT)
        if proc.returncode != 0:
            return JSONResponse(status_code=500, content={
                "error": f"main.py 실행 실패 (exit {proc.returncode}). 서버 로그(api_server.log) 확인 필요."
            })
        result_text = Path(tmp_out_path).read_text(encoding="utf-8")
        print(f"[api_server] 요청 완료: {file.filename}, 총 {time.time() - t_request_start:.1f}s",
              file=sys.stderr, flush=True)
    except subprocess.TimeoutExpired:
        return JSONResponse(status_code=504, content={"error": f"{SUBPROCESS_TIMEOUT}초 안에 처리가 끝나지 않았습니다."})
    finally:
        os.unlink(tmp_in_path)
        if os.path.exists(tmp_out_path):
            os.unlink(tmp_out_path)

    # OpenAI Whisper API 응답 형식과 동일하게 맞춤 (실제 내용은 main.py가 만든 완성된 회의록)
    return JSONResponse(content={"text": result_text})


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "main_py": str(MAIN_PY),
        "main_py_exists": MAIN_PY.exists(),
        "whisper_size": WHISPER_SIZE,
        "summary_model": SUMMARY_MODEL,
        "default_num_speakers": DEFAULT_NUM_SPEAKERS,
        "research_enabled": ENABLE_RESEARCH,
    }
