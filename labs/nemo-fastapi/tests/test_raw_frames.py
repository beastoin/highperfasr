"""Tests for raw codec frames transcription endpoint."""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import highperfasr.server as _server_mod


def _RawDecodeError():
    return _server_mod.RawDecodeError


class TestDecodeRawFramesSync:
    def test_pcm_s16le_passthrough(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        samples = b"\x00\x01\x00\x02" * 8000  # 8000 stereo samples at 16kHz → 1s mono
        wav_path = _server_mod._decode_raw_frames_sync(
            samples, "pcm_s16le", 16000, 1, None, None,
        )
        with wave.open(wav_path, "rb") as w:
            assert w.getframerate() == 16000
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2
            assert w.getnframes() > 0
        os.unlink(wav_path)

    def test_pcm_u8_decodes(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        samples = bytes([128] * 16000)  # 1s of silence at 16kHz unsigned 8-bit
        wav_path = _server_mod._decode_raw_frames_sync(
            samples, "pcm_u8", 16000, 1, None, None,
        )
        with wave.open(wav_path, "rb") as w:
            assert w.getframerate() == 16000
            assert w.getnchannels() == 1
        os.unlink(wav_path)

    def test_pcm_mulaw_decodes(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        samples = bytes([0xFF] * 8000)  # 1s at 8kHz μ-law
        wav_path = _server_mod._decode_raw_frames_sync(
            samples, "pcm_mulaw", 8000, 1, None, None,
        )
        with wave.open(wav_path, "rb") as w:
            assert w.getframerate() == 16000
            assert w.getnchannels() == 1
            assert w.getnframes() > 0
        os.unlink(wav_path)

    def test_pcm_alaw_decodes(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        samples = bytes([0xD5] * 8000)  # 1s at 8kHz A-law
        wav_path = _server_mod._decode_raw_frames_sync(
            samples, "pcm_alaw", 8000, 1, None, None,
        )
        with wave.open(wav_path, "rb") as w:
            assert w.getframerate() == 16000
            assert w.getnchannels() == 1
        os.unlink(wav_path)

    def test_unsupported_codec_raises(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        with pytest.raises(_RawDecodeError(), match="Unsupported codec"):
            _server_mod._decode_raw_frames_sync(
                b"\x00" * 100, "not_a_real_codec", 16000, 1, None, None,
            )

    def test_empty_audio_raises(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        with pytest.raises(_RawDecodeError(), match="No audio decoded"):
            _server_mod._decode_raw_frames_sync(
                b"", "pcm_s16le", 16000, 1, None, None,
            )

    def test_max_decoded_bytes_enforced(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        samples = b"\x00\x01" * 16000  # 1s at 16kHz
        with pytest.raises(ValueError, match="Decoded audio exceeds"):
            _server_mod._decode_raw_frames_sync(
                samples, "pcm_s16le", 16000, 1, None, max_decoded_bytes=100,
            )

    def test_pcm_misaligned_raises(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        with pytest.raises(_RawDecodeError(), match="not aligned"):
            _server_mod._decode_raw_frames_sync(
                b"\x00\x01\x02", "pcm_s16le", 16000, 1, None, None,
            )


@pytest.fixture
def opus_packets():
    """Extract raw Opus packets from an Ogg container."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    import av
    path = tempfile.mktemp(suffix=".opus")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", "sine=sample_rate=48000:duration=1",
         "-c:a", "libopus", path],
        check=True, capture_output=True, timeout=30,
    )
    container = av.open(path)
    packets = []
    for pkt in container.demux(container.streams.audio[0]):
        if pkt.size > 0:
            packets.append(bytes(pkt))
    container.close()
    os.unlink(path)
    return packets


@pytest.fixture
def aac_adts_frames():
    """Extract raw AAC ADTS frames."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = tempfile.mktemp(suffix=".aac")
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", "sine=sample_rate=48000:duration=1",
         "-c:a", "aac", "-f", "adts", path],
        check=True, capture_output=True, timeout=30,
    )
    data = Path(path).read_bytes()
    os.unlink(path)
    return data


def _length_prefix(packets):
    """Build length-prefixed body: [uint32le len][raw bytes] per packet."""
    parts = []
    for pkt in packets:
        parts.append(struct.pack("<I", len(pkt)))
        parts.append(pkt)
    return b"".join(parts)


class TestRealCodecDecode:
    def test_opus_length_prefixed_decode(self, monkeypatch, opus_packets):
        monkeypatch.setattr(_server_mod, "config", {})
        body = _length_prefix(opus_packets)
        wav_path = _server_mod._decode_raw_frames_sync(
            body, "opus", 48000, 1, None, None,
        )
        with wave.open(wav_path, "rb") as w:
            assert w.getframerate() == 16000
            assert w.getnchannels() == 1
            assert w.getsampwidth() == 2
            duration = w.getnframes() / w.getframerate()
            assert 0.8 <= duration <= 1.2
        os.unlink(wav_path)

    def test_opus_fixed_frame_size_decode(self, monkeypatch, opus_packets):
        """When all packets happen to be same size, X-Frame-Size works."""
        monkeypatch.setattr(_server_mod, "config", {})
        first_size = len(opus_packets[0])
        same_size = [p for p in opus_packets if len(p) == first_size]
        if len(same_size) < 5:
            pytest.skip("Not enough same-size packets for fixed-frame test")
        body = b"".join(same_size)
        wav_path = _server_mod._decode_raw_frames_sync(
            body, "opus", 48000, 1, first_size, None,
        )
        with wave.open(wav_path, "rb") as w:
            assert w.getnframes() > 0
        os.unlink(wav_path)

    def test_opus_truncated_prefix_raises(self, monkeypatch, opus_packets):
        monkeypatch.setattr(_server_mod, "config", {})
        body = struct.pack("<I", len(opus_packets[0])) + opus_packets[0] + b"\x01\x02"
        with pytest.raises(_RawDecodeError(), match="Truncated length prefix"):
            _server_mod._decode_raw_frames_sync(body, "opus", 48000, 1, None, None)

    def test_opus_invalid_frame_length_raises(self, monkeypatch, opus_packets):
        monkeypatch.setattr(_server_mod, "config", {})
        body = struct.pack("<I", 999999) + opus_packets[0]
        with pytest.raises(_RawDecodeError(), match="Invalid frame length"):
            _server_mod._decode_raw_frames_sync(body, "opus", 48000, 1, None, None)

    def test_aac_adts_decode(self, monkeypatch, aac_adts_frames):
        monkeypatch.setattr(_server_mod, "config", {})
        wav_path = _server_mod._decode_raw_frames_sync(
            aac_adts_frames, "aac", 48000, 1, None, None,
        )
        with wave.open(wav_path, "rb") as w:
            assert w.getframerate() == 16000
            assert w.getnchannels() == 1
            duration = w.getnframes() / w.getframerate()
            assert 0.8 <= duration <= 1.2
        os.unlink(wav_path)


class TestRawEndpointAPI:
    def _make_client(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_upload_bytes": 1024 * 1024}})
        engine = MagicMock()
        engine.submit = AsyncMock(return_value={"text": "hello world"})
        monkeypatch.setattr(_server_mod, "batch_engine", engine)
        from fastapi.testclient import TestClient
        return TestClient(_server_mod.app), engine

    def test_pcm_s16le_transcribes(self, monkeypatch):
        client, engine = self._make_client(monkeypatch)
        samples = b"\x00\x01" * 16000
        resp = client.post(
            "/v1/transcriptions:raw",
            content=samples,
            headers={
                "X-Audio-Codec": "pcm_s16le",
                "X-Sample-Rate": "16000",
                "Content-Type": "application/octet-stream",
            },
        )
        assert resp.status_code == 200
        assert resp.json() == {"text": "hello world"}
        engine.submit.assert_awaited_once()
        args = engine.submit.call_args
        assert args[0][0].endswith(".wav")
        assert args[1]["owns_file"] is True
        client.close()

    def test_missing_codec_header_422(self, monkeypatch):
        client, _ = self._make_client(monkeypatch)
        resp = client.post(
            "/v1/transcriptions:raw",
            content=b"\x00" * 100,
            headers={"X-Sample-Rate": "16000"},
        )
        assert resp.status_code == 422
        client.close()

    def test_missing_sample_rate_422(self, monkeypatch):
        client, _ = self._make_client(monkeypatch)
        resp = client.post(
            "/v1/transcriptions:raw",
            content=b"\x00" * 100,
            headers={"X-Audio-Codec": "pcm_s16le"},
        )
        assert resp.status_code == 422
        client.close()

    def test_empty_body_400(self, monkeypatch):
        client, _ = self._make_client(monkeypatch)
        resp = client.post(
            "/v1/transcriptions:raw",
            content=b"",
            headers={
                "X-Audio-Codec": "pcm_s16le",
                "X-Sample-Rate": "16000",
            },
        )
        assert resp.status_code == 400
        assert "Empty" in resp.json()["detail"]
        client.close()

    def test_body_too_large_413(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_upload_bytes": 10}})
        engine = MagicMock()
        engine.submit = AsyncMock()
        monkeypatch.setattr(_server_mod, "batch_engine", engine)
        from fastapi.testclient import TestClient
        client = TestClient(_server_mod.app)
        resp = client.post(
            "/v1/transcriptions:raw",
            content=b"\x00" * 100,
            headers={
                "X-Audio-Codec": "pcm_s16le",
                "X-Sample-Rate": "16000",
            },
        )
        assert resp.status_code == 413
        engine.submit.assert_not_awaited()
        client.close()

    def test_unsupported_codec_422(self, monkeypatch):
        client, engine = self._make_client(monkeypatch)
        resp = client.post(
            "/v1/transcriptions:raw",
            content=b"\x00" * 100,
            headers={
                "X-Audio-Codec": "not_real",
                "X-Sample-Rate": "16000",
            },
        )
        assert resp.status_code == 422
        assert "Unsupported" in resp.json()["detail"]
        engine.submit.assert_not_awaited()
        client.close()

    def test_timestamps_passed_through(self, monkeypatch):
        client, engine = self._make_client(monkeypatch)
        samples = b"\x00\x01" * 16000
        resp = client.post(
            "/v1/transcriptions:raw?timestamps=true",
            content=samples,
            headers={
                "X-Audio-Codec": "pcm_s16le",
                "X-Sample-Rate": "16000",
            },
        )
        assert resp.status_code == 200
        engine.submit.assert_awaited_once()
        assert engine.submit.call_args[1]["timestamps"] is True
        client.close()

    def test_batch_not_available_404(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        monkeypatch.setattr(_server_mod, "batch_engine", None)
        from fastapi.testclient import TestClient
        client = TestClient(_server_mod.app)
        resp = client.post(
            "/v1/transcriptions:raw",
            content=b"\x00" * 100,
            headers={
                "X-Audio-Codec": "pcm_s16le",
                "X-Sample-Rate": "16000",
            },
        )
        assert resp.status_code == 404
        client.close()

    def test_wav_output_valid(self, monkeypatch):
        """Verify the submitted WAV file has correct format."""
        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_upload_bytes": 1024 * 1024}})
        submitted_paths = []

        async def capture_submit(path, *, timestamps, owns_file):
            with wave.open(path, "rb") as w:
                assert w.getframerate() == 16000
                assert w.getnchannels() == 1
                assert w.getsampwidth() == 2
                assert w.getnframes() > 0
            submitted_paths.append(path)
            os.unlink(path)
            return {"text": "verified"}

        engine = MagicMock()
        engine.submit = AsyncMock(side_effect=capture_submit)
        monkeypatch.setattr(_server_mod, "batch_engine", engine)
        from fastapi.testclient import TestClient
        client = TestClient(_server_mod.app)
        samples = struct.pack("<" + "h" * 16000, *([1000] * 16000))
        resp = client.post(
            "/v1/transcriptions:raw",
            content=samples,
            headers={
                "X-Audio-Codec": "pcm_s16le",
                "X-Sample-Rate": "16000",
            },
        )
        assert resp.status_code == 200
        assert resp.json() == {"text": "verified"}
        assert len(submitted_paths) == 1
        client.close()
