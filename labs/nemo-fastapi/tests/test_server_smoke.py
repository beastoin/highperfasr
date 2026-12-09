"""Live HTTP smoke check with real serving lifecycle and a CPU fake model.

This verifies worker/batcher wiring without NeMo or a GPU. It does not validate
NeMo inference, WER, or CUDA behavior; those require the deployment image.
"""

import socket
import threading
import time
import wave
from pathlib import Path

import httpx
import torch
import uvicorn

from highperfasr import server
from highperfasr.backends import NeMoBackend


class SmokeBackend(NeMoBackend):
    def __init__(self):
        super().__init__()
        self.worker_thread = None
        self.audio_paths = []

    def load_batch_model(self, config, device, pool_index=0):
        assert device == "cpu"
        self.worker_thread = threading.current_thread()
        return object()

    def transcribe_batch(self, model, payload):
        assert threading.current_thread() is self.worker_thread
        results = []
        for path in payload["audio_paths"]:
            with wave.open(path, "rb") as wav:
                assert wav.getframerate() == 16000
                assert wav.getnchannels() == 1
                assert wav.getnframes() == 320
            self.audio_paths.append(path)
            results.append("smoke transcription")
        return results


def test_batch_server_startup_health_and_raw_requests(monkeypatch):
    backend = SmokeBackend()
    monkeypatch.setattr(server, "resolve_backend", lambda name: backend)
    monkeypatch.setattr(server, "serving_mode", "batch")
    monkeypatch.setattr(server, "config", {
        "batch_model": {"name": "cpu-smoke-model", "device": "cpu"},
        "batcher": {"max_batch_size": 1},
    })
    for name in ("gpu_worker", "batch_engine", "stream_engine"):
        monkeypatch.setattr(server, name, None)
    monkeypatch.setattr(server, "start_time", 0)
    # Only the model and CUDA telemetry are faked; lifespan, worker queues,
    # batch scheduling, decoding and file ownership run as in production.
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0, 0))

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        live_server = uvicorn.Server(uvicorn.Config(
            server.app, host="127.0.0.1", port=port, loop="asyncio",
            lifespan="on", log_level="warning",
        ))
        thread = threading.Thread(target=live_server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not live_server.started and thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert live_server.started, "Uvicorn failed to complete application startup"
            assert backend.worker_thread is server.gpu_worker._thread

            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False) as client:
                health = client.get("/health")
                assert health.status_code == 200
                assert health.json()["status"] == "ok"
                assert health.json()["ready"] is True
                assert health.json()["mode"] == "batch"
                assert health.json()["batch_model"] == "cpu-smoke-model"

                headers = {"X-Audio-Codec": "pcm_s16le", "X-Sample-Rate": "16000"}
                short = client.post("/v1/transcriptions:raw", content=bytes(319 * 2), headers=headers)
                assert short.status_code == 422
                assert "too short" in short.json()["detail"]
                assert backend.audio_paths == []

                valid = client.post("/v1/transcriptions:raw", content=bytes(320 * 2), headers=headers)
                assert valid.status_code == 200
                assert valid.json()["text"] == "smoke transcription"
                assert len(backend.audio_paths) == 1
                assert all(not Path(path).exists() for path in backend.audio_paths)
        finally:
            live_server.should_exit = True
            thread.join(timeout=10)
        assert not thread.is_alive(), "Uvicorn failed to shut down"
        assert not server.gpu_worker._thread.is_alive(), "GPU worker failed to shut down"
