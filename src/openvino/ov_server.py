#!/usr/bin/env python3
"""
FastAPI server wrapping Qwen3-TTS OpenVINO inference.
Exposes an OpenAI-compatible /v1/audio/speech endpoint.

Usage:
    uv run src/openvino/ov_server.py \
        --ov-dir /home/op/models/Qwen3-TTS-1.7B-ov \
        --port 8768 \
        --inference-num-threads 8 \
        --no-enable-hyper-threading \
        --device CPU
"""

from __future__ import annotations

import argparse
import asyncio
import io
import sys
import time
import wave
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ov_infer import (
    OVQwen3TTS, OVQwen3TTSHelpers,
    CustomVoiceRequest, VoiceDesignRequest,
    SamplingParams, Speaker, Language,
    ModelType, ModelLoadConfig, SPEECH_DECODER_SR,
)

app = FastAPI(title="Qwen3-TTS Server", version="0.1.0")

SPEAKER_NAMES = {s.value for s in Speaker}
engine: OVQwen3TTS | None = None
_startup_time: float = 0.0


class SpeechRequest(BaseModel):
    model: str = "qwen3-tts-1.7b"
    input: str
    voice: str = "serena"
    response_format: str = "wav"
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    lang_code: str | None = None


@app.on_event("startup")
async def startup():
    global engine, _startup_time
    t0 = time.perf_counter()
    engine = OVQwen3TTS()
    engine.load_model(ModelLoadConfig(
        ov_dir=app.state.ov_dir,
        device=app.state.device,
        inference_num_threads=app.state.inference_num_threads,
        enable_hyper_threading=app.state.enable_hyper_threading,
        model_type=ModelType.CUSTOM_VOICE,
    ))
    _startup_time = time.perf_counter() - t0
    print(
        f"[server] Ready on port {app.state.port}  device={app.state.device}  "
        f"inference_num_threads={app.state.inference_num_threads}  "
        f"enable_hyper_threading={app.state.enable_hyper_threading}  "
        f"startup_time={_startup_time:.1f}s"
    )


@app.on_event("shutdown")
async def shutdown():
    global engine
    if engine and engine.loaded:
        await engine.unload_model()


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{
            "id": "qwen3-tts-1.7b",
            "object": "model",
            "owned_by": "qwen",
        }],
    }


@app.get("/health")
def health():
    return {"status": "ok", "loaded": engine.loaded if engine else False}


def _resolve_language(lang_code: str | None) -> Language | None:
    if not lang_code:
        return None
    code_lower = lang_code.lower().split("-")[0]
    lang_map = {
        "en": Language.ENGLISH,
        "zh": Language.CHINESE,
        "de": Language.GERMAN,
        "it": Language.ITALIAN,
        "pt": Language.PORTUGUESE,
        "es": Language.SPANISH,
        "ja": Language.JAPANESE,
        "ko": Language.KOREAN,
        "fr": Language.FRENCH,
        "ru": Language.RUSSIAN,
    }
    return lang_map.get(code_lower)


@app.post("/v1/audio/speech")
async def speech(request: SpeechRequest):
    if not engine or not engine.loaded:
        raise HTTPException(503, "Model not loaded")

    t_start = time.perf_counter()
    voice = request.voice.strip().lower()
    lang = _resolve_language(request.lang_code)

    sampling = SamplingParams()  # defaults

    try:
        if voice in SPEAKER_NAMES:
            req = CustomVoiceRequest(
                text=request.input,
                speaker=Speaker(voice),
                language=lang,
                sampling=sampling,
            )
        else:
            req = VoiceDesignRequest(
                text=request.input,
                voice_description=request.voice.strip(),
                language=lang,
                sampling=sampling,
            )
    except ValueError as e:
        raise HTTPException(400, f"Invalid request: {e}")

    loop = asyncio.get_event_loop()
    wav, sr = await loop.run_in_executor(None, engine.generate, req)

    if request.speed != 1.0 and len(wav) > 0:
        import librosa
        wav = librosa.effects.time_stretch(wav, rate=request.speed)

    fmt = request.response_format.lower()
    if fmt == "mp3":
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="MP3")
        buf.seek(0)
        media = "audio/mpeg"
        data = buf.read()
    elif fmt == "opus":
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="OGG", subtype="OPUS")
        buf.seek(0)
        media = "audio/ogg"
        data = buf.read()
    else:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            audio_int16 = np.clip(wav * 32767, -32768, 32767).astype(np.int16)
            wf.writeframes(audio_int16.tobytes())
        buf.seek(0)
        media = "audio/wav"
        data = buf.read()

    duration = len(wav) / sr if sr > 0 else 0
    elapsed = time.perf_counter() - t_start
    print(f"[server] {len(request.input)} chars -> {duration:.1f}s audio  rt={elapsed/duration:.1f}x  total={elapsed:.1f}s")

    return Response(content=data, media_type=media)


def main():
    parser = argparse.ArgumentParser(description="Qwen3-TTS FastAPI Server")
    parser.add_argument("--ov-dir", required=True, help="Path to converted OV model directory")
    parser.add_argument("--port", type=int, default=8768, help="Server port (default: 8768)")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--device", default="CPU", help="OpenVINO device (default: CPU)")
    parser.add_argument(
        "--inference-num-threads",
        type=int,
        default=8,
        help="Maximum logical CPU threads for CPU inference (default: 8)",
    )
    parser.add_argument(
        "--enable-hyper-threading",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow CPU inference to use hyperthreads (default: disabled)",
    )
    args = parser.parse_args()

    ov_dir = Path(args.ov_dir).expanduser().resolve()
    if not ov_dir.exists():
        print(f"Error: Model directory not found: {ov_dir}", file=sys.stderr)
        sys.exit(1)

    app.state.ov_dir = str(ov_dir)
    app.state.port = args.port
    app.state.device = args.device
    app.state.inference_num_threads = args.inference_num_threads
    app.state.enable_hyper_threading = args.enable_hyper_threading

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
