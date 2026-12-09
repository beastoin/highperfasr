"""Tests for raw codec frames transcription endpoint."""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock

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

    @pytest.mark.parametrize("num_samples", [1, 100, 159, 160, 319])
    def test_too_short_audio_raises(self, monkeypatch, num_samples):
        monkeypatch.setattr(_server_mod, "config", {})
        samples = b"\x00\x01" * num_samples
        with pytest.raises(_RawDecodeError(), match="too short"):
            _server_mod._decode_raw_frames_sync(
                samples, "pcm_s16le", 16000, 1, None, None,
            )

    @pytest.mark.parametrize("num_samples", [320, 321, 480])
    def test_min_duration_boundary_passes(self, monkeypatch, num_samples):
        monkeypatch.setattr(_server_mod, "config", {})
        samples = b"\x00\x01" * num_samples
        path = _server_mod._decode_raw_frames_sync(
            samples, "pcm_s16le", 16000, 1, None, None,
        )
        import os
        os.unlink(path)

    def test_too_short_stereo_raises(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        # 200 stereo samples → 100 mono samples after downmix → too short
        samples = b"\x00\x01\x00\x02" * 200
        with pytest.raises(_RawDecodeError(), match="too short"):
            _server_mod._decode_raw_frames_sync(
                samples, "pcm_s16le", 16000, 2, None, None,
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
         "-c:a", "libopus", "-b:a", "64k", "-vbr", "off", path],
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


class TestRawDecoderRegressions:
    @pytest.mark.parametrize(
        "codec,sample_bytes",
        [
            ("pcm_s24le", 3),
            ("pcm_s24be", 3),
            ("pcm_s32le", 4),
            ("pcm_f64be", 8),
            ("pcm_s16le_planar", 2),
        ],
    )
    @pytest.mark.parametrize("channels", [1, 2])
    def test_generic_pcm_preserves_duration(self, monkeypatch, codec, sample_bytes, channels):
        monkeypatch.setattr(_server_mod, "config", {})
        sample_count = 64000  # Cross the bounded PCM packet boundary.
        body = bytes(sample_count * sample_bytes * channels)
        path = _server_mod._decode_raw_frames_sync(body, codec, 16000, channels, None, None)
        try:
            with wave.open(path, "rb") as wav:
                assert wav.getnframes() == sample_count
                assert wav.getnchannels() == 1
                assert wav.readframes(sample_count) == bytes(sample_count * 2)
        finally:
            os.unlink(path)

    def test_planar_stereo_preserves_channel_boundaries(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        sample_count = 64000
        body = struct.pack("<h", 1000) * sample_count + struct.pack("<h", -1000) * sample_count
        path = _server_mod._decode_raw_frames_sync(body, "pcm_s16le_planar", 16000, 2, None, None)
        try:
            with wave.open(path, "rb") as wav:
                assert wav.getnframes() == sample_count
                assert wav.readframes(sample_count) == bytes(sample_count * 2)
        finally:
            os.unlink(path)

    @pytest.mark.parametrize("channels", [0, 3, 6, 2**64])
    def test_unsupported_channel_counts_rejected(self, monkeypatch, channels):
        monkeypatch.setattr(_server_mod, "config", {})
        with pytest.raises(_RawDecodeError(), match="X-Channels"):
            _server_mod._decode_raw_frames_sync(b"\x00" * 96, "pcm_s16le", 16000, channels, None, None)

    @pytest.mark.parametrize("codec", ["h264", "mpeg4"])
    def test_video_codecs_rejected(self, monkeypatch, codec):
        monkeypatch.setattr(_server_mod, "config", {})
        with pytest.raises(_RawDecodeError(), match="not an audio codec"):
            _server_mod._decode_raw_frames_sync(b"\x00" * 96, codec, 16000, 1, None, None)

    @pytest.mark.parametrize("rate", [0, -1, 2**64])
    def test_sample_rate_bounds(self, monkeypatch, rate):
        monkeypatch.setattr(_server_mod, "config", {})
        with pytest.raises(_RawDecodeError(), match="X-Sample-Rate"):
            _server_mod._decode_raw_frames_sync(b"\x00" * 96, "pcm_s16le", rate, 1, None, None)

    def test_pcm_expansion_rejected_before_decoder_allocation(self, monkeypatch):
        import av

        monkeypatch.setattr(_server_mod, "config", {})
        decoder = MagicMock()
        decoder.codec.name = "pcm_s16le"
        decoder.codec.type = "audio"
        codec_factory = MagicMock(create=MagicMock(return_value=decoder))
        monkeypatch.setattr(av, "CodecContext", codec_factory)
        resampler = MagicMock()
        monkeypatch.setattr(av, "AudioResampler", MagicMock(return_value=resampler))
        with pytest.raises(ValueError, match="Decoded audio exceeds"):
            _server_mod._decode_raw_frames_sync(bytes(3200), "pcm_s16le", 1, 1, None, 100)
        decoder.decode.assert_not_called()
        resampler.resample.assert_not_called()

    def test_compressed_expansion_rejected_before_resampling(self, monkeypatch, opus_packets):
        import av

        monkeypatch.setattr(_server_mod, "config", {})
        resampler = MagicMock()
        monkeypatch.setattr(av, "AudioResampler", MagicMock(return_value=resampler))
        with pytest.raises(ValueError, match="Decoded audio exceeds"):
            _server_mod._decode_raw_frames_sync(
                _length_prefix(opus_packets),
                "opus",
                48000,
                1,
                None,
                100,
            )
        resampler.resample.assert_not_called()

    def test_duration_limit_checked_before_resampling(self, monkeypatch):
        import av

        monkeypatch.setattr(_server_mod, "config", {"batch_model": {"max_file_duration_sec": 0.1}})
        resampler = MagicMock()
        monkeypatch.setattr(av, "AudioResampler", MagicMock(return_value=resampler))
        with pytest.raises(ValueError, match="max_file_duration_sec"):
            _server_mod._decode_raw_frames_sync(bytes(32000), "pcm_s16le", 16000, 1, None, None)
        resampler.resample.assert_not_called()

    def test_exact_decoded_size_and_duration_allowed(self, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {"batch_model": {"max_file_duration_sec": 1}})
        path = _server_mod._decode_raw_frames_sync(bytes(32000), "pcm_s16le", 16000, 1, None, 32044)
        try:
            assert os.path.getsize(path) == 32044
        finally:
            os.unlink(path)

    def test_fixed_frame_truncation_rejected(self, monkeypatch, opus_packets):
        monkeypatch.setattr(_server_mod, "config", {})
        with pytest.raises(_RawDecodeError(), match="X-Frame-Size"):
            _server_mod._decode_raw_frames_sync(
                opus_packets[0] + b"\x00", "opus", 48000, 1, len(opus_packets[0]), None
            )


class TestRawAPIRegressions:
    _make_client = TestRawEndpointAPI._make_client

    @pytest.mark.parametrize(
        "headers",
        [
            {"X-Audio-Codec": "h264"},
            {"X-Sample-Rate": str(2**64)},
            {"X-Sample-Rate": "0"},
            {"X-Channels": "3"},
            {"X-Channels": "6"},
            {"X-Channels": str(2**64)},
            {"X-Frame-Size": "0"},
            {"X-Frame-Size": "-1"},
            {"X-Frame-Size": str(2**64)},
        ],
    )
    def test_invalid_metadata_returns_422(self, monkeypatch, headers):
        client, engine = self._make_client(monkeypatch)
        response = client.post(
            "/v1/transcriptions:raw",
            content=bytes(96),
            headers={"X-Audio-Codec": "pcm_s16le", "X-Sample-Rate": "16000", **headers},
        )
        client.close()
        assert response.status_code == 422
        engine.submit.assert_not_awaited()

    def test_short_audio_returns_422_no_engine_call(self, monkeypatch):
        client, engine = self._make_client(monkeypatch)
        short_pcm = b"\x00\x01" * 319  # 319 samples, below 320 minimum
        response = client.post(
            "/v1/transcriptions:raw",
            content=short_pcm,
            headers={"X-Audio-Codec": "pcm_s16le", "X-Sample-Rate": "16000"},
        )
        client.close()
        assert response.status_code == 422
        assert "too short" in response.json()["detail"]
        engine.submit.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("content_length,expected_chunks", [(None, 2), ("1000", 0)])
    async def test_streaming_upload_rejected_without_reading_remainder(
        self, monkeypatch, content_length, expected_chunks
    ):
        from httpx import ASGITransport, AsyncClient

        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_upload_bytes": 10}})
        engine = MagicMock(submit=AsyncMock())
        monkeypatch.setattr(_server_mod, "batch_engine", engine)
        consumed = []

        async def chunks():
            for i in range(10):
                consumed.append(i)
                yield bytes(6)

        headers = {"X-Audio-Codec": "pcm_s16le", "X-Sample-Rate": "16000"}
        if content_length is not None:
            headers["Content-Length"] = content_length
        async with AsyncClient(transport=ASGITransport(app=_server_mod.app), base_url="http://test") as client:
            response = await client.post("/v1/transcriptions:raw", content=chunks(), headers=headers)
        assert response.status_code == 413
        assert len(consumed) == expected_chunks
        engine.submit.assert_not_awaited()

    def test_decode_limits_return_413(self, monkeypatch):
        client, engine = self._make_client(monkeypatch)
        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_decoded_bytes": 100}})
        response = client.post(
            "/v1/transcriptions:raw",
            content=bytes(3200),
            headers={"X-Audio-Codec": "pcm_s16le", "X-Sample-Rate": "1"},
        )
        assert response.status_code == 413
        engine.submit.assert_not_awaited()
        client.close()


class TestRawBatchEndpoint:
    headers: ClassVar[dict[str, str]] = {"X-Audio-Codec": "pcm_s16le", "X-Sample-Rate": "16000"}

    @pytest.fixture
    def client_engine(self, monkeypatch):
        from fastapi.testclient import TestClient

        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_upload_bytes": 1024 * 1024}})

        async def submit(path, *, timestamps, owns_file):
            try:
                with wave.open(path, "rb") as wav:
                    assert wav.getframerate() == 16000
                    assert wav.getnchannels() == 1
                    assert wav.getsampwidth() == 2
                    samples = wav.getnframes()
                return {"text": str(samples)}
            finally:
                os.unlink(path)

        engine = MagicMock(submit=AsyncMock(side_effect=submit))
        monkeypatch.setattr(_server_mod, "batch_engine", engine)
        # Avoid lifespan: these are CPU decoder/route tests without a GPU worker.
        client = TestClient(_server_mod.app)
        yield client, engine
        client.close()

    def test_multiple_independent_streams(self, client_engine):
        client, engine = client_engine
        response = client.post(
            "/v1/transcriptions:raw:batch?timestamps=true",
            headers=self.headers,
            files=[("files", ("first.raw", bytes(3200))), ("files", ("second.raw", bytes(6400)))],
        )
        assert response.status_code == 200
        assert response.json() == {"results": [{"text": "1600"}, {"text": "3200"}]}
        assert engine.submit.await_count == 2
        assert all(call.kwargs == {"timestamps": True, "owns_file": True} for call in engine.submit.call_args_list)

    def test_batch_short_audio_isolated_from_valid(self, client_engine):
        client, engine = client_engine
        short_pcm = b"\x00\x01" * 100  # 100 samples, too short
        valid_pcm = b"\x00\x01" * 400  # 400 samples, valid
        response = client.post(
            "/v1/transcriptions:raw:batch",
            headers=self.headers,
            files=[
                ("files", ("short.raw", short_pcm)),
                ("files", ("valid.raw", valid_pcm)),
            ],
        )
        assert response.status_code == 200
        results = response.json()["results"]
        assert "too short" in results[0]["error"]
        assert results[0]["file"] == "short.raw"
        assert results[1] == {"text": "400"}
        engine.submit.assert_awaited_once()

    def test_partial_decode_errors_preserve_order(self, client_engine):
        client, engine = client_engine
        response = client.post(
            "/v1/transcriptions:raw:batch",
            headers=self.headers,
            files=[
                ("files", ("empty.raw", b"")),
                ("files", ("valid.raw", bytes(3200))),
                ("files", ("unaligned.raw", bytes(3))),
            ],
        )
        assert response.status_code == 200
        results = response.json()["results"]
        assert results[0] == {"error": "Empty request body", "file": "empty.raw"}
        assert results[1] == {"text": "1600"}
        assert "not aligned" in results[2]["error"]
        assert results[2]["file"] == "unaligned.raw"
        engine.submit.assert_awaited_once()

    def test_upload_limit(self, client_engine, monkeypatch):
        client, engine = client_engine
        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_upload_bytes": 500}})
        response = client.post(
            "/v1/transcriptions:raw:batch",
            headers=self.headers,
            files=[("files", ("large.raw", bytes(501)))],
        )
        assert response.status_code == 413
        engine.submit.assert_not_awaited()

    def test_too_many_streams(self, client_engine):
        client, engine = client_engine
        response = client.post(
            "/v1/transcriptions:raw:batch",
            headers=self.headers,
            files=[("files", (f"{i}.raw", bytes(32))) for i in range(65)],
        )
        assert response.status_code == 400
        engine.submit.assert_not_awaited()

    @pytest.mark.parametrize("files", [[], [("wrong", ("first.raw", bytes(32)))]])
    def test_missing_files_rejected(self, client_engine, files):
        client, engine = client_engine
        response = client.post("/v1/transcriptions:raw:batch", headers=self.headers, files=files)
        assert response.status_code == 422
        engine.submit.assert_not_awaited()

    def test_batch_not_available(self, client_engine, monkeypatch):
        client, engine = client_engine
        monkeypatch.setattr(_server_mod, "batch_engine", None)
        response = client.post(
            "/v1/transcriptions:raw:batch",
            headers=self.headers,
            files=[("files", ("first.raw", bytes(32)))],
        )
        assert response.status_code == 404
        engine.submit.assert_not_awaited()

    def test_decoded_limit_is_per_stream(self, client_engine, monkeypatch):
        client, engine = client_engine
        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_decoded_bytes": 800}})
        long_pcm = b"\x00\x01" * 500  # 500 samples → 1000 bytes, over 800 limit
        short_pcm = b"\x00\x01" * 350  # 350 samples → 700 bytes, under limit
        response = client.post(
            "/v1/transcriptions:raw:batch",
            headers=self.headers,
            files=[("files", ("long.raw", long_pcm)), ("files", ("short.raw", short_pcm))],
        )
        assert response.status_code == 200
        results = response.json()["results"]
        assert "Decoded audio exceeds" in results[0]["error"]
        assert results[1] == {"text": "350"}
        engine.submit.assert_awaited_once()

    def test_real_opus_streams(self, client_engine, opus_packets):
        client, engine = client_engine
        response = client.post(
            "/v1/transcriptions:raw:batch",
            headers={"X-Audio-Codec": "opus", "X-Sample-Rate": "48000"},
            files=[
                ("files", ("first.raw", _length_prefix(opus_packets))),
                ("files", ("second.raw", _length_prefix(opus_packets))),
            ],
        )
        assert response.status_code == 200
        results = response.json()["results"]
        assert len(results) == 2
        assert all(12800 <= int(result["text"]) <= 19200 for result in results)
        assert engine.submit.await_count == 2

    @pytest.mark.asyncio
    async def test_chunked_upload_limit_closes_partial_files(self, client_engine, monkeypatch):
        from httpx import ASGITransport, AsyncClient
        from starlette import formparsers

        _, engine = client_engine
        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_upload_bytes": 200}})
        created_files = []
        make_spool = formparsers.SpooledTemporaryFile

        def track_file(*args, **kwargs):
            file = make_spool(*args, **kwargs)
            created_files.append(file)
            return file

        monkeypatch.setattr(formparsers, "SpooledTemporaryFile", track_file)
        consumed = []

        async def chunks():
            yield b'--test\r\nContent-Disposition: form-data; name="files"; filename="large.raw"\r\n\r\n'
            for i in range(10):
                consumed.append(i)
                yield bytes(100)
            yield b"\r\n--test--\r\n"

        async with AsyncClient(transport=ASGITransport(app=_server_mod.app), base_url="http://test") as client:
            response = await client.post(
                "/v1/transcriptions:raw:batch",
                content=chunks(),
                headers={**self.headers, "Content-Type": "multipart/form-data; boundary=test"},
            )
        assert response.status_code == 413
        assert len(consumed) == 2
        assert created_files and all(file.closed for file in created_files)
        engine.submit.assert_not_awaited()

    def test_submit_error_keeps_other_results(self, client_engine):
        client, engine = client_engine
        success_submit = engine.submit.side_effect
        calls = 0

        async def submit(path, *, timestamps, owns_file):
            nonlocal calls
            calls += 1
            if calls == 1:
                # Match BatchEngine ownership behavior on queue rejection.
                os.unlink(path)
                raise _server_mod.QueueFullError("queue full")
            return await success_submit(path, timestamps=timestamps, owns_file=owns_file)

        engine.submit.side_effect = submit
        pcm_a = b"\x00\x01" * 400  # 400 samples, above 320 minimum
        pcm_b = b"\x00\x01" * 500  # 500 samples
        response = client.post(
            "/v1/transcriptions:raw:batch",
            headers=self.headers,
            files=[("files", ("rejected.raw", pcm_a)), ("files", ("accepted.raw", pcm_b))],
        )
        assert response.status_code == 200
        results = response.json()["results"]
        assert results[0] == {"error": "Server overloaded — try again later", "file": "rejected.raw"}
        assert results[1] == {"text": "500"}
