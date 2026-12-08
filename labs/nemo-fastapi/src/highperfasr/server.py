"""High-performance ASR inference server for NeMo models.

Supports three serving modes via config:
  mode: batch   — REST API only (offline transcription)
  mode: stream  — WebSocket only (real-time streaming)
  mode: both    — REST + WebSocket on one GPU
"""

import asyncio
import functools
import json
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from highperfasr.backends import resolve_backend
from highperfasr.batch_engine import BatchEngine, QueueFullError
from highperfasr.compat import apply_compat
from highperfasr.config import load_config
from highperfasr.gpu_worker import GPUWorker, WorkType
from highperfasr.stream_engine import ChunkTooLargeError, StreamEngine, StreamExpiredError, TooManyStreamsError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s %(message)s",
)
log = logging.getLogger("highperfasr")

_VALID_MODES = {"batch", "stream", "both"}
_VALID_ATTENTION_MODES = ("full", "local", "auto")
_VALID_LATENCY_MODES = ("80ms", "160ms", "480ms", "1040ms")

gpu_worker: Optional[GPUWorker] = None
batch_engine: Optional[BatchEngine] = None
stream_engine: Optional[StreamEngine] = None
config: dict = {}
serving_mode: str = "both"
start_time: float = 0


def _batch_enabled() -> bool:
    return serving_mode in ("batch", "both")


def _stream_enabled() -> bool:
    return serving_mode in ("stream", "both")


def _cors_origins_from_env() -> list[str]:
    raw = os.getenv("HPFASR_CORS_ORIGINS", "").strip()
    if not raw:
        return []

    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    if "*" in origins:
        return ["*"]
    return origins


def _validate_startup_config() -> None:
    if serving_mode not in _VALID_MODES:
        raise RuntimeError("Invalid mode '%s' — must be one of: batch, stream, both" % serving_mode)

    has_embedding_cfg = bool(config.get("embedding_model", {}).get("name"))
    if _batch_enabled():
        batch_cfg = config.get("batch_model")
        if not batch_cfg and not has_embedding_cfg:
            raise RuntimeError(f"mode={serving_mode} requires batch_model or embedding_model config")

        if batch_cfg:
            attention_mode = batch_cfg.get("attention_mode", "full")
            if attention_mode not in _VALID_ATTENTION_MODES:
                raise RuntimeError(
                    "Invalid batch_model.attention_mode '%s' — must be one of: %s"
                    % (attention_mode, ", ".join(_VALID_ATTENTION_MODES))
                )

    if _stream_enabled():
        stream_cfg = config.get("stream_model")
        if not stream_cfg:
            raise RuntimeError(f"mode={serving_mode} requires stream_model config")

        latency_mode = stream_cfg.get("latency_mode", "480ms")
        if latency_mode not in _VALID_LATENCY_MODES:
            raise RuntimeError(
                "Invalid stream_model.latency_mode '%s' — must be one of: %s"
                % (latency_mode, ", ".join(_VALID_LATENCY_MODES))
            )


@asynccontextmanager
async def lifespan(app: FastAPI):
    global gpu_worker, batch_engine, stream_engine, serving_mode, start_time
    start_time = time.monotonic()

    _validate_startup_config()

    log.info(f"Serving mode: {serving_mode}")

    batch_cfg = config.get("batch_model", {}) if _batch_enabled() else {}
    stream_cfg = config.get("stream_model", {}) if _stream_enabled() else {}
    if stream_cfg:
        stream_section = config.get("stream", {})
        stream_cfg["max_concurrent_streams"] = stream_section.get("max_concurrent_streams", 256)

    embedding_cfg = config.get("embedding_model", {})

    backend_type = config.get("backend", "nemo")
    if embedding_cfg.get("name") and backend_type == "nemo":
        from highperfasr.backends import EG2Backend
        embedding_backend = EG2Backend()
    else:
        embedding_backend = None

    backend = resolve_backend(backend_type)
    gpu_worker = GPUWorker(backend=backend, embedding_backend=embedding_backend)
    gpu_worker.start(batch_cfg=batch_cfg, stream_cfg=stream_cfg, embedding_cfg=embedding_cfg)
    log.info("Waiting for GPU models to load...")
    gpu_worker.wait_ready(timeout=600)

    if _batch_enabled() and not gpu_worker.has_batch:
        if gpu_worker.has_embeddings:
            log.info("No batch model loaded — running in embedding-only mode")
        else:
            log.warning(f"mode={serving_mode} but batch model did not load — disabling batch endpoints")
            serving_mode = "stream" if serving_mode == "both" else serving_mode
    if _stream_enabled() and not gpu_worker.has_stream:
        log.warning(f"mode={serving_mode} but stream model did not load — disabling stream endpoints")
        serving_mode = "batch" if serving_mode == "both" else serving_mode

    if _batch_enabled() and gpu_worker.has_batch:
        batcher_cfg = config.get("batcher", {})
        batch_engine = BatchEngine(
            gpu_worker=gpu_worker,
            max_batch_size=batcher_cfg.get("max_batch_size", 32),
            max_wait_seconds=batcher_cfg.get("max_wait_seconds", 0.002),
            max_queue_depth=batcher_cfg.get("max_queue_depth", 4096),
            vram_safety_factor=batcher_cfg.get("vram_safety_factor", 0.8),
            vram_bytes_per_t2=batcher_cfg.get("vram_bytes_per_t2", 136.6),
            starvation_timeout_sec=batcher_cfg.get("starvation_timeout_sec", 5.0),
            max_inflight=batcher_cfg.get("max_inflight", 2),
        )
        await batch_engine.start()

    if _stream_enabled():
        stream_settings = config.get("stream", {})
        stream_engine = StreamEngine(
            gpu_worker=gpu_worker,
            max_concurrent_streams=stream_settings.get("max_concurrent_streams", 128),
            chunk_duration_ms=stream_settings.get("chunk_duration_ms", 160),
            sample_rate=stream_settings.get("sample_rate", 16000),
            max_stream_duration=stream_settings.get("max_stream_duration", 0),
            idle_timeout=stream_settings.get("idle_timeout", 300),
            max_chunk_bytes=stream_settings.get("max_chunk_bytes", 512 * 1024),
        )
        await stream_engine.start()

    log.info(f"ASR server ready (mode={serving_mode})")
    yield

    log.info("Shutting down...")
    if batch_engine is not None:
        await batch_engine.stop()
    if stream_engine is not None:
        await stream_engine.stop()
    gpu_worker.stop()


app = FastAPI(
    title="highperfasr",
    description="Production ASR serving for NeMo models",
    lifespan=lifespan,
)

_cors_origins = _cors_origins_from_env()
if _cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_cors_origins,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )


# --- Health & Metrics ---


@app.get("/health")
async def health():
    ready = gpu_worker.is_ready if gpu_worker else False
    return {
        "status": "ok" if ready else "loading",
        "ready": ready,
        "mode": serving_mode,
        "batch_model": (config.get("batch_model") or {}).get("name") if _batch_enabled() else None,
        "stream_model": (config.get("stream_model") or {}).get("name") if _stream_enabled() else None,
        "embedding_model": (config.get("embedding_model") or {}).get("name") if (gpu_worker and gpu_worker.has_embeddings) else None,
        "uptime_seconds": round(time.monotonic() - start_time, 1),
    }


@app.get("/metrics")
async def metrics():
    result = {
        "uptime_seconds": round(time.monotonic() - start_time, 1),
        "mode": serving_mode,
    }
    if batch_engine is not None:
        result["batch"] = batch_engine.metrics
    if stream_engine is not None:
        result["stream"] = stream_engine.metrics
    return result


@app.get("/metrics/prometheus")
async def metrics_prometheus():
    lines = []
    lines.append("# HELP highperfasr_up Server is running")
    lines.append("# TYPE highperfasr_up gauge")
    lines.append("highperfasr_up 1")
    lines.append("# HELP highperfasr_uptime_seconds Seconds since server start")
    lines.append("# TYPE highperfasr_uptime_seconds gauge")
    lines.append(f"highperfasr_uptime_seconds {round(time.monotonic() - start_time, 1)}")
    lines.append("# HELP highperfasr_vram_used_bytes GPU VRAM currently reserved by the server process")
    lines.append("# TYPE highperfasr_vram_used_bytes gauge")
    lines.append(f"highperfasr_vram_used_bytes {gpu_worker.vram_used_bytes if gpu_worker is not None else 0}")
    lines.append("# HELP highperfasr_rejected_total Requests rejected by reason")
    lines.append("# TYPE highperfasr_rejected_total counter")
    if batch_engine is not None:
        m = batch_engine.metrics
        for key in ("total_requests", "total_batches", "total_files", "rejected_requests", "vram_limited_batches"):
            prom_type = "counter"
            lines.append(f"# HELP highperfasr_batch_{key} Batch engine {key.replace('_', ' ')}")
            lines.append(f"# TYPE highperfasr_batch_{key} {prom_type}")
            lines.append(f"highperfasr_batch_{key} {m.get(key, 0)}")
        lines.append("# HELP highperfasr_batch_pending_requests Current pending batch requests")
        lines.append("# TYPE highperfasr_batch_pending_requests gauge")
        lines.append(f"highperfasr_batch_pending_requests {m.get('pending_requests', 0)}")
        lines.append("# HELP highperfasr_batch_latency_seconds Total batch request latency seconds")
        lines.append("# TYPE highperfasr_batch_latency_seconds counter")
        lines.append(f"highperfasr_batch_latency_seconds {m.get('total_request_latency_seconds', 0.0):.6f}")
        lines.append(f'highperfasr_rejected_total{{reason="batch_queue_full"}} {m.get("rejected_requests", 0)}')
    else:
        lines.append('highperfasr_rejected_total{reason="batch_queue_full"} 0')
    if stream_engine is not None:
        m = stream_engine.metrics
        for key in ("total_streams_opened", "total_streams_closed", "total_chunks_processed", "total_streams_reaped"):
            lines.append(f"# HELP highperfasr_stream_{key} Stream engine {key.replace('_', ' ')}")
            lines.append(f"# TYPE highperfasr_stream_{key} counter")
            lines.append(f"highperfasr_stream_{key} {m.get(key, 0)}")
        lines.append("# HELP highperfasr_active_streams Current active WebSocket streams")
        lines.append("# TYPE highperfasr_active_streams gauge")
        lines.append(f"highperfasr_active_streams {m.get('active_streams', 0)}")
        lines.append("# HELP highperfasr_total_streams Total opened WebSocket streams")
        lines.append("# TYPE highperfasr_total_streams counter")
        lines.append(f"highperfasr_total_streams {m.get('total_streams_opened', 0)}")
        lines.append("# HELP highperfasr_stream_duration_seconds Total processed stream audio duration seconds")
        lines.append("# TYPE highperfasr_stream_duration_seconds counter")
        lines.append(f"highperfasr_stream_duration_seconds {m.get('total_stream_duration_seconds', 0.0):.6f}")
        lines.append(f'highperfasr_rejected_total{{reason="stream_limit"}} {m.get("rejected_streams", 0)}')
    else:
        lines.append("# HELP highperfasr_active_streams Current active WebSocket streams")
        lines.append("# TYPE highperfasr_active_streams gauge")
        lines.append("highperfasr_active_streams 0")
        lines.append("# HELP highperfasr_total_streams Total opened WebSocket streams")
        lines.append("# TYPE highperfasr_total_streams counter")
        lines.append("highperfasr_total_streams 0")
        lines.append("# HELP highperfasr_stream_duration_seconds Total processed stream audio duration seconds")
        lines.append("# TYPE highperfasr_stream_duration_seconds counter")
        lines.append("highperfasr_stream_duration_seconds 0")
        lines.append('highperfasr_rejected_total{reason="stream_limit"} 0')
    if batch_engine is None:
        lines.append("# HELP highperfasr_batch_latency_seconds Total batch request latency seconds")
        lines.append("# TYPE highperfasr_batch_latency_seconds counter")
        lines.append("highperfasr_batch_latency_seconds 0")
    lines.append("")
    return PlainTextResponse(
        "\n".join(lines),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.get("/admin/config")
async def get_tuning():
    result = {"mode": serving_mode}
    if batch_engine is not None:
        result["max_batch_size"] = batch_engine._max_batch_size
        result["max_wait_seconds"] = batch_engine._max_wait_seconds
        result["max_queue_depth"] = batch_engine._max_queue_depth
    if gpu_worker is not None:
        result["gpu_poll_timeout"] = gpu_worker._batch_poll_timeout
    return result


@app.post("/admin/config")
async def set_tuning(
    max_batch_size: Optional[int] = Query(None, ge=1, le=256),
    max_wait_seconds: Optional[float] = Query(None, ge=0.001, le=5.0),
    max_queue_depth: Optional[int] = Query(None, ge=16, le=8192),
    gpu_poll_timeout: Optional[float] = Query(None, ge=0.001, le=1.0),
):
    changes = {}
    if batch_engine is not None:
        if max_batch_size is not None:
            batch_engine._max_batch_size = max_batch_size
            changes["max_batch_size"] = max_batch_size
        if max_wait_seconds is not None:
            batch_engine._max_wait_seconds = max_wait_seconds
            changes["max_wait_seconds"] = max_wait_seconds
        if max_queue_depth is not None:
            batch_engine._max_queue_depth = max_queue_depth
            changes["max_queue_depth"] = max_queue_depth
    if gpu_worker is not None and gpu_poll_timeout is not None:
        gpu_worker._batch_poll_timeout = gpu_poll_timeout
        changes["gpu_poll_timeout"] = gpu_poll_timeout
    log.info(f"Config updated: {changes}")
    return {"updated": changes}


# --- Batch Transcription ---


def _max_upload_bytes() -> int:
    return config.get("batcher", {}).get("max_upload_bytes", 100 * 1024 * 1024)


def _max_decoded_bytes() -> int:
    # Shared by all retained files in a batch request, including passthroughs.
    return config.get("batcher", {}).get("max_decoded_bytes", _max_upload_bytes())


_NEEDS_TRANSCODE = frozenset({
    ".opus", ".ogg", ".webm", ".mp3", ".m4a", ".aac", ".mp4", ".mkv",
})


class TranscodeError(Exception):
    pass


_SAFE_DEMUXERS = frozenset({
    "wav", "flac", "ogg", "mp3", "aac", "m4a", "mp4", "matroska", "webm",
    "mov", "avi", "asf", "mpc", "ape", "wv", "tta", "tak",
})


def _transcode_to_wav(src_path: str, max_decoded_bytes: Optional[int] = None) -> str:
    import struct
    import av
    import av.logging

    _AVError = getattr(av, "FFmpegError", None) or av.AVError

    wav_path = src_path + ".wav"
    validated = False
    try:
        if max_decoded_bytes is None:
            max_decoded_bytes = _max_decoded_bytes()
        max_samples = (max_decoded_bytes - 44) // 2
        limit_message = f"Decoded audio exceeds {max_decoded_bytes} byte limit"
        max_duration = config.get("batch_model", {}).get("max_file_duration_sec", 0)
        if max_duration > 0 and int(max_duration * 16000) <= max_samples:
            max_samples = int(max_duration * 16000)
            limit_message = f"Audio exceeds max_file_duration_sec ({max_duration}s)"
        if max_samples <= 0:
            raise ValueError(limit_message)

        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        total_samples = 0
        pcm_chunks: list[bytes] = []

        demuxer_list = ",".join(sorted(_SAFE_DEMUXERS))
        try:
            container = av.open(
                src_path,
                options={
                    "protocol_whitelist": "file",
                    "format_whitelist": demuxer_list,
                },
            )
        except _AVError as exc:
            raise TranscodeError(f"Cannot open audio: {exc}") from exc

        def _accumulate(resampled_frames):
            nonlocal total_samples
            for resampled in resampled_frames:
                raw = resampled.to_ndarray().tobytes()
                sample_count = len(raw) // 2
                total_samples += sample_count
                if total_samples > max_samples:
                    raise ValueError(limit_message)
                pcm_chunks.append(raw)

        try:
            audio_streams = container.streams.audio
            if not audio_streams:
                raise TranscodeError("No audio stream found")
            expected_duration = None
            stream = audio_streams[0]
            if stream.duration and stream.time_base:
                expected_duration = float(stream.duration * stream.time_base)
            prev_level = av.logging.get_level()
            av.logging.set_level(av.logging.ERROR)
            try:
                with av.logging.Capture(local=True) as log_capture:
                    for frame in container.decode(stream):
                        _accumulate(resampler.resample(frame))
                    _accumulate(resampler.resample(None))
            finally:
                av.logging.set_level(prev_level)
        except _AVError as exc:
            raise TranscodeError(f"Cannot decode audio: {exc}") from exc
        finally:
            container.close()

        diagnostics = [
            msg for level, _ctx, msg in log_capture
            if level <= av.logging.ERROR
        ]
        if diagnostics:
            msg = diagnostics[-1].strip()
            if len(msg) > 500:
                msg = msg[-500:]
            raise TranscodeError(f"Cannot transcode to WAV: {msg}")

        if expected_duration is not None and total_samples > 0:
            actual_duration = total_samples / 16000
            lost = expected_duration - actual_duration
            if lost > 1.0 and actual_duration < expected_duration * 0.9:
                raise TranscodeError(
                    f"Decoded {actual_duration:.1f}s but expected "
                    f"{expected_duration:.1f}s — possible corruption"
                )

        data_size = total_samples * 2
        header = struct.pack(
            "<4sI4s4sIHHIIHH4sI",
            b"RIFF", 36 + data_size, b"WAVE",
            b"fmt ", 16, 1, 1, 16000, 32000, 2, 16,
            b"data", data_size,
        )
        with open(wav_path, "wb") as f:
            f.write(header)
            for chunk in pcm_chunks:
                f.write(chunk)

        if os.path.getsize(wav_path) > max_decoded_bytes:
            raise ValueError(f"Decoded audio exceeds {max_decoded_bytes} byte limit")
        validated = True
    finally:
        if not validated:
            try:
                os.unlink(wav_path)
            except OSError:
                pass
        try:
            os.unlink(src_path)
        except OSError:
            pass
    return wav_path


def _save_upload_sync(src_file, suffix: str, max_bytes: int, max_decoded_bytes: Optional[int] = None) -> str:
    if max_decoded_bytes is None:
        max_decoded_bytes = _max_decoded_bytes()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name
        total = 0
        while True:
            chunk = src_file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                tmp.close()
                os.unlink(tmp_path)
                raise ValueError(f"File exceeds {max_bytes} byte limit")
            tmp.write(chunk)
    if suffix.lower() in _NEEDS_TRANSCODE:
        tmp_path = _transcode_to_wav(tmp_path, max_decoded_bytes)
    elif total > max_decoded_bytes:
        os.unlink(tmp_path)
        raise ValueError(f"Saved audio exceeds {max_decoded_bytes} byte limit")
    return tmp_path


def _require_batch():
    if batch_engine is None:
        raise HTTPException(
            status_code=404,
            detail=f"Batch transcription not available — server running in mode={serving_mode}",
        )


def _require_stream():
    if stream_engine is None:
        raise HTTPException(
            status_code=404,
            detail=f"Streaming not available — server running in mode={serving_mode}",
        )


@app.post("/v1/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    timestamps: bool = Query(False, description="Include word-level timestamps"),
):
    _require_batch()
    max_bytes = _max_upload_bytes()
    suffix = Path(file.filename).suffix if file.filename else ".wav"

    loop = asyncio.get_running_loop()
    try:
        tmp_path = await loop.run_in_executor(None, functools.partial(_save_upload_sync, file.file, suffix, max_bytes))
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc))
    except TranscodeError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    try:
        result = await batch_engine.submit(tmp_path, timestamps=timestamps, owns_file=True)
        return JSONResponse(content=result)
    except QueueFullError:
        raise HTTPException(status_code=503, detail="Server overloaded — try again later")
    except RuntimeError as exc:
        if "max_file_duration_sec" in str(exc):
            raise HTTPException(status_code=413, detail=str(exc))
        raise


_MAX_BATCH_FILES = 64


@app.post("/v1/transcriptions:batch")
async def transcribe_batch(
    files: list[UploadFile] = File(...),
    timestamps: bool = Query(False),
):
    _require_batch()
    if len(files) > _MAX_BATCH_FILES:
        raise HTTPException(status_code=400, detail=f"Too many files (max {_MAX_BATCH_FILES})")

    max_bytes = _max_upload_bytes()
    loop = asyncio.get_running_loop()
    remaining_bytes = _max_decoded_bytes()
    tmp_paths = []
    processing_errors = {}
    submitted_paths = set()
    try:
        for i, f in enumerate(files):
            suffix = Path(f.filename).suffix if f.filename else ".wav"
            try:
                path = await loop.run_in_executor(
                    None, functools.partial(_save_upload_sync, f.file, suffix, max_bytes, remaining_bytes)
                )
                tmp_paths.append(path)
                remaining_bytes -= os.path.getsize(path)
            except (ValueError, TranscodeError) as exc:
                tmp_paths.append(None)
                processing_errors[i] = exc

        tasks = []
        for i, p in enumerate(tmp_paths):
            if p is None:
                fut = loop.create_future()
                fut.set_exception(processing_errors[i])
                tasks.append(fut)
            else:
                tasks.append(batch_engine.submit(p, timestamps=timestamps, owns_file=True))
                submitted_paths.add(p)

        results = await asyncio.gather(*tasks, return_exceptions=True)

        output = []
        for i, r in enumerate(results):
            if isinstance(r, Exception):
                output.append({"error": str(r), "file": files[i].filename})
            else:
                output.append(r)

        return JSONResponse(content={"results": output})
    finally:
        for p in tmp_paths:
            if p is not None and p not in submitted_paths:
                try:
                    os.unlink(p)
                except OSError:
                    pass


# --- Embeddings ---


def _require_embeddings():
    if gpu_worker is None or not gpu_worker.has_embeddings:
        raise HTTPException(
            status_code=404,
            detail="Embeddings not available — configure embedding_model in server config",
        )


@app.post("/v1/embeddings")
async def embed(
    request: Request,
    file: UploadFile | None = File(None),
    normalize: bool = Form(True),
    dimensions: int = Form(0),
):
    _require_embeddings()

    content_type = request.headers.get("content-type", "")

    _VALID_TEXT_MODALITIES = {"text", "code"}
    _VALID_DIMENSIONS = {0, 128, 256, 512, 768}
    _MAX_TEXT_BATCH = 64

    if "application/json" in content_type:
        try:
            body = await request.json()
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON body")
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="JSON body must be an object")

        text_input = body.get("input")
        if not text_input:
            raise HTTPException(status_code=400, detail="JSON body must include 'input' field")
        modality = body.get("modality", "text")
        if not isinstance(modality, str) or modality not in _VALID_TEXT_MODALITIES:
            raise HTTPException(status_code=400, detail=f"JSON input supports modalities: {sorted(_VALID_TEXT_MODALITIES)}")
        req_normalize = bool(body.get("normalize", True))
        req_dimensions = body.get("dimensions", 0)
        if not isinstance(req_dimensions, int) or req_dimensions not in _VALID_DIMENSIONS:
            raise HTTPException(status_code=400, detail=f"dimensions must be one of: {sorted(_VALID_DIMENSIONS)}")

        if isinstance(text_input, str):
            texts = [text_input]
        elif isinstance(text_input, list) and all(isinstance(t, str) for t in text_input):
            texts = text_input
        else:
            raise HTTPException(status_code=400, detail="input must be a string or list of strings")
        if len(texts) > _MAX_TEXT_BATCH or len(texts) == 0:
            raise HTTPException(status_code=400, detail=f"input must contain 1 to {_MAX_TEXT_BATCH} strings")

        loop = asyncio.get_running_loop()
        payload = {
            "modality": modality,
            "texts": texts,
            "normalize": req_normalize,
            "dimensions": req_dimensions,
        }
        try:
            result = await gpu_worker.submit(WorkType.EMBED, payload, loop)
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=f"Embedding inference failed: {exc}")
        embeddings = result["embeddings"]
        return JSONResponse(content={
            "embedding": embeddings[0] if len(embeddings) == 1 else embeddings,
            "model": config.get("embedding_model", {}).get("name", "unknown"),
            "modality": result["modality"],
            "dimensions": result["dimensions"],
        })

    if file is not None:
        if dimensions not in _VALID_DIMENSIONS:
            raise HTTPException(status_code=400, detail=f"dimensions must be one of: {sorted(_VALID_DIMENSIONS)}")

        max_bytes = _max_upload_bytes()
        suffix = Path(file.filename).suffix if file.filename else ".wav"

        from highperfasr.backends import EG2Backend
        detected_modality = EG2Backend.detect_modality(file.filename or "audio.wav")

        loop = asyncio.get_running_loop()
        try:
            tmp_path = await loop.run_in_executor(
                None, functools.partial(_save_upload_sync, file.file, suffix, max_bytes)
            )
        except ValueError as exc:
            raise HTTPException(status_code=413, detail=str(exc))

        if detected_modality == "video":
            payload = {
                "modality": "video",
                "video_paths": [tmp_path],
                "owns_files": True,
                "normalize": normalize,
                "dimensions": dimensions,
            }
        elif detected_modality == "image":
            payload = {
                "modality": "image",
                "image_paths": [tmp_path],
                "owns_files": True,
                "normalize": normalize,
                "dimensions": dimensions,
            }
        else:
            payload = {
                "modality": "audio",
                "audio_paths": [tmp_path],
                "owns_files": True,
                "normalize": normalize,
                "dimensions": dimensions,
            }

        try:
            result = await gpu_worker.submit(WorkType.EMBED, payload, loop)
        except RuntimeError as exc:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise HTTPException(status_code=500, detail=f"Embedding inference failed: {exc}")
        embeddings = result["embeddings"]
        return JSONResponse(content={
            "embedding": embeddings[0],
            "model": config.get("embedding_model", {}).get("name", "unknown"),
            "modality": result["modality"],
            "dimensions": result["dimensions"],
        })

    raise HTTPException(status_code=400, detail="Provide JSON body with 'input' or multipart form with 'file'")


# --- Streaming Transcription ---


@app.websocket("/v1/stream")
async def stream_ws(websocket: WebSocket):
    if stream_engine is None:
        await websocket.accept()
        await websocket.send_json({"error": f"Streaming not available — server running in mode={serving_mode}"})
        await websocket.close(code=1008)
        return

    await websocket.accept()

    try:
        session = await stream_engine.open_stream()
        stream_id = session["stream_id"]
        await websocket.send_json(session)
    except TooManyStreamsError:
        await websocket.send_json({"error": "Too many active streams"})
        await websocket.close(code=1013)
        return
    except Exception as exc:
        await websocket.send_json({"error": str(exc)})
        await websocket.close(code=1011)
        return

    try:
        while True:
            message = await websocket.receive()

            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message:
                try:
                    result = await stream_engine.process_chunk(stream_id, message["bytes"])
                except ValueError:
                    await websocket.send_json({"error": "Stream closed by server (idle timeout)"})
                    break
                await websocket.send_json(result)

            elif "text" in message:
                data = json.loads(message["text"])
                if data.get("action") == "close":
                    break

    except WebSocketDisconnect:
        pass
    except (StreamExpiredError, ChunkTooLargeError) as exc:
        await websocket.send_json({"error": str(exc)})
    except Exception as exc:
        log.error(f"Stream {stream_id} error: {exc}")
        try:
            await websocket.send_json({"error": str(exc)})
        except Exception:
            pass
    finally:
        final = await stream_engine.close_stream(stream_id)
        try:
            await websocket.send_json(final)
            await websocket.close()
        except Exception:
            pass


def run_server(
    config_path: str | None = None,
    mode: str | None = None,
    host: str | None = None,
    port: int | None = None,
    model: str | None = None,
):
    apply_compat()

    global config, serving_mode
    config = load_config(config_path)

    resolved_mode = mode or config.get("mode", "both")
    if resolved_mode not in _VALID_MODES:
        raise SystemExit(f"Invalid mode '{resolved_mode}' — must be one of: {', '.join(sorted(_VALID_MODES))}")
    serving_mode = resolved_mode

    if model:
        if _stream_enabled():
            config.setdefault("stream_model", {})["name"] = model
        if _batch_enabled():
            config.setdefault("batch_model", {})["name"] = model

    server_cfg = config.get("server", {})
    resolved_host = host or server_cfg.get("host", "0.0.0.0")
    resolved_port = port or server_cfg.get("port", 8000)

    loop_type = "auto"
    try:
        import uvloop  # noqa: F401

        loop_type = "uvloop"
        log.info("uvloop available — using for event loop")
    except ImportError:
        log.info("uvloop not installed — using default asyncio (pip install uvloop for better concurrency)")

    log.info(f"Starting highperfasr on {resolved_host}:{resolved_port} (mode={serving_mode}, loop={loop_type})")
    uvicorn.run(
        app,
        host=resolved_host,
        port=resolved_port,
        workers=server_cfg.get("workers", 1),
        ws="auto",
        ws_ping_interval=None,
        ws_ping_timeout=None,
        log_level="info",
        loop=loop_type,
    )
