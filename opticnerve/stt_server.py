"""Optional local speech-to-text server (faster-whisper behind an OpenAI-compatible API).

Exposes POST /v1/audio/transcriptions, which the bridge's ``local-http`` STT backend
calls with a multipart WAV and reads ``{"text": ...}`` back. Run it on any machine
on your network using its CPU or a supported NVIDIA GPU:

    opticnerve stt-server                       # saved or recommended settings, loopback only
    opticnerve stt-server --host 0.0.0.0        # reachable from your LAN
    opticnerve stt-server --device cpu --compute-type int8 --model small

Install the optional extra first: uv sync --inexact --extra stt-server
"""

from __future__ import annotations

import asyncio
import socket
import tempfile
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Optional, Union

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from starlette.concurrency import run_in_threadpool

from .local_whisper import WhisperProfile, load_model, transcribe_model
from .upload_limit import BodySizeLimit

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
# Room for the multipart boundaries and the small form fields around the audio file.
MULTIPART_ALLOWANCE_BYTES = 64 * 1024


@dataclass(frozen=True)
class ServerSettings:
    model: str
    device: str
    compute_type: str
    vad: bool
    beam_size: int
    host: str
    port: int


_settings: Optional[ServerSettings] = None
_model: Any = None


def _local_ip() -> str:
    """Best-effort LAN IP for the startup banner (no traffic is actually sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "<THIS_MACHINE_LAN_IP>"


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    global _model
    assert _settings is not None
    _model = load_model(WhisperProfile(_settings.model, _settings.device, _settings.compute_type), local_files_only=False)
    address = _local_ip() if _settings.host in {"0.0.0.0", "::"} else _settings.host
    banner = (
        "\n"
        "==============================================================\n"
        " opticnerve STT server (faster-whisper)\n"
        "--------------------------------------------------------------\n"
        f" model        : {_settings.model}\n"
        f" device       : {_settings.device}\n"
        f" compute_type : {_settings.compute_type}\n"
        f" vad_filter   : {_settings.vad}\n"
        f" beam_size    : {_settings.beam_size}\n"
        f" listening on : http://{_settings.host}:{_settings.port}\n"
        "--------------------------------------------------------------\n"
        " Point the bridge at this server (OPTICNERVE_STT_URL in .env):\n"
        f"   http://{address}:{_settings.port}/v1/audio/transcriptions\n"
        "==============================================================\n"
    )
    print(banner, flush=True)
    yield
    _model = None


app = FastAPI(title="opticnerve STT server", lifespan=lifespan)
# Oversized uploads are refused before the multipart parser reads them.
app.add_middleware(BodySizeLimit, max_bytes=MAX_UPLOAD_BYTES + MULTIPART_ALLOWANCE_BYTES)
# One transcription at a time: the model is one GPU/CPU workload, and a request waiting
# here keeps only its spooled upload, not a copy in memory.
_transcription_lock = asyncio.Lock()


def _status() -> dict[str, Any]:
    assert _settings is not None
    return {
        "status": "ok",
        "model": _settings.model,
        "device": _settings.device,
        "compute_type": _settings.compute_type,
    }


@app.get("/")
def root() -> dict[str, Any]:
    return _status()


@app.get("/health")
def health() -> dict[str, Any]:
    return _status()


def _transcribe_path(path: Path, language: Optional[str], temperature: Optional[float]) -> str:
    assert _model is not None and _settings is not None
    return transcribe_model(_model, path, language, vad=_settings.vad, beam_size=_settings.beam_size, temperature=temperature)


@app.post("/v1/audio/transcriptions", response_model=None)
async def transcribe(
    file: UploadFile = File(...),
    # "model" is accepted for OpenAI compatibility but ignored: we use the loaded model.
    model: Optional[str] = Form(None),
    language: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: Optional[float] = Form(None),
) -> Union[dict[str, str], PlainTextResponse]:
    async with _transcription_lock:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Upload larger than {MAX_UPLOAD_BYTES} bytes")
        suffix = Path(file.filename or "audio.wav").suffix or ".wav"
        handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        tmp_path = Path(handle.name)
        try:
            with handle:
                handle.write(data)
            # Run the blocking model off the event loop so /health stays responsive.
            text = await run_in_threadpool(_transcribe_path, tmp_path, language, temperature)
        finally:
            tmp_path.unlink(missing_ok=True)
    if response_format == "text":
        return PlainTextResponse(text)
    return {"text": text}


def serve(settings: ServerSettings) -> None:
    global _settings
    _settings = settings
    uvicorn.run(app, host=settings.host, port=settings.port)
