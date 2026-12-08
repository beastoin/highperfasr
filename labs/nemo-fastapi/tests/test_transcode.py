"""Tests for audio transcode (Opus/mp3/etc → WAV) via PyAV in server upload path."""

import io
import os
import shutil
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

_NEEDS_TRANSCODE = _server_mod._NEEDS_TRANSCODE


def _transcode_to_wav(src_path: str, max_decoded_bytes=None) -> str:
    return _server_mod._transcode_to_wav(src_path, max_decoded_bytes)


def _TranscodeError():
    return _server_mod.TranscodeError


def _write_wav(path, samples=160):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * samples)


class TestNeedsTranscode:
    def test_opus_needs_transcode(self):
        assert ".opus" in _NEEDS_TRANSCODE

    def test_ogg_needs_transcode(self):
        assert ".ogg" in _NEEDS_TRANSCODE

    def test_mp3_needs_transcode(self):
        assert ".mp3" in _NEEDS_TRANSCODE

    def test_m4a_needs_transcode(self):
        assert ".m4a" in _NEEDS_TRANSCODE

    def test_aac_needs_transcode(self):
        assert ".aac" in _NEEDS_TRANSCODE

    def test_webm_needs_transcode(self):
        assert ".webm" in _NEEDS_TRANSCODE

    def test_mp4_needs_transcode(self):
        assert ".mp4" in _NEEDS_TRANSCODE

    def test_mkv_needs_transcode(self):
        assert ".mkv" in _NEEDS_TRANSCODE

    def test_wav_does_not_need_transcode(self):
        assert ".wav" not in _NEEDS_TRANSCODE

    def test_flac_does_not_need_transcode(self):
        assert ".flac" not in _NEEDS_TRANSCODE


class TestTranscodeToWav:
    def _make_mock_container(self, num_frames=10, samples_per_frame=160):
        """Create a mock av container that yields resampled audio frames."""
        import numpy as np

        mock_frame = MagicMock()
        mock_frame.to_ndarray.return_value = np.zeros(samples_per_frame, dtype="int16").reshape(1, -1)

        mock_resampler = MagicMock()
        mock_resampler.resample.side_effect = lambda frame: [mock_frame] if frame is not None else []

        mock_stream = MagicMock()
        mock_stream.duration = None
        mock_stream.time_base = None
        mock_container = MagicMock()
        mock_container.streams.audio = [mock_stream]
        mock_container.decode.return_value = [MagicMock()] * num_frames
        mock_container.__enter__ = MagicMock(return_value=mock_container)
        mock_container.__exit__ = MagicMock(return_value=False)

        return mock_container, mock_resampler

    def test_successful_transcode(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        container, resampler = self._make_mock_container()
        with patch("av.open", return_value=container), \
             patch("av.AudioResampler", return_value=resampler):
            result = _transcode_to_wav(str(src))

        assert result.endswith(".wav")
        assert Path(result).exists()
        with wave.open(result, "rb") as wav:
            assert wav.getframerate() == 16000
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
        Path(result).unlink()

    def test_original_file_deleted_on_success(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        container, resampler = self._make_mock_container()
        with patch("av.open", return_value=container), \
             patch("av.AudioResampler", return_value=resampler):
            _transcode_to_wav(str(src))

        assert not src.exists()

    def test_cannot_open_raises_transcode_error(self, tmp_path, monkeypatch):
        import av
        _AVError = getattr(av, "FFmpegError", None) or av.AVError
        monkeypatch.setattr(_server_mod, "config", {})
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        with patch("av.open", side_effect=_AVError(-1, "Invalid data")):
            with pytest.raises(_TranscodeError(), match="Cannot open audio"):
                _transcode_to_wav(str(src))

    def test_no_audio_stream_raises_transcode_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        mock_container = MagicMock()
        mock_container.streams.audio = []
        with patch("av.open", return_value=mock_container), \
             patch("av.AudioResampler"):
            with pytest.raises(_TranscodeError(), match="No audio stream"):
                _transcode_to_wav(str(src))

    def test_decode_error_raises_transcode_error(self, tmp_path, monkeypatch):
        import av
        _AVError = getattr(av, "FFmpegError", None) or av.AVError
        monkeypatch.setattr(_server_mod, "config", {})
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        mock_container = MagicMock()
        mock_stream = MagicMock()
        mock_stream.duration = None
        mock_stream.time_base = None
        mock_container.streams.audio = [mock_stream]
        mock_container.decode.side_effect = _AVError(-1, "Decode error")
        with patch("av.open", return_value=mock_container), \
             patch("av.AudioResampler"):
            with pytest.raises(_TranscodeError(), match="Cannot decode audio"):
                _transcode_to_wav(str(src))

    def test_wav_output_cleaned_on_failure(self, tmp_path, monkeypatch):
        import av
        _AVError = getattr(av, "FFmpegError", None) or av.AVError
        monkeypatch.setattr(_server_mod, "config", {})
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        with patch("av.open", side_effect=_AVError(-1, "Invalid data")):
            with pytest.raises(_TranscodeError()):
                _transcode_to_wav(str(src))

        assert not Path(str(src) + ".wav").exists()
        assert not src.exists()

    def test_exceeds_max_decoded_bytes(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        container, resampler = self._make_mock_container(num_frames=100, samples_per_frame=1600)
        with patch("av.open", return_value=container), \
             patch("av.AudioResampler", return_value=resampler):
            with pytest.raises(ValueError, match="Decoded audio exceeds"):
                _transcode_to_wav(str(src), max_decoded_bytes=1000)

    def test_zero_budget_skips_and_cleans(self, tmp_path, monkeypatch):
        monkeypatch.setattr(_server_mod, "config", {})
        src = tmp_path / "audio.opus"
        src.write_bytes(b"compressed audio")
        with patch("av.open") as mock_open:
            with pytest.raises(ValueError, match="Decoded audio exceeds 0 byte limit"):
                _transcode_to_wav(str(src), 0)
        mock_open.assert_not_called()
        assert not src.exists()


class TestSaveUploadTranscode:
    def test_wav_passthrough(self, tmp_path):
        from highperfasr.server import _save_upload_sync

        content = b"RIFF" + b"\x00" * 100
        fake_file = io.BytesIO(content)

        with patch("highperfasr.server._transcode_to_wav") as mock_tc:
            path = _save_upload_sync(fake_file, ".wav", 10 * 1024 * 1024)
            mock_tc.assert_not_called()

        assert path.endswith(".wav")
        os.unlink(path)

    def test_opus_triggers_transcode(self, tmp_path):
        from highperfasr.server import _save_upload_sync

        content = b"OggS" + b"\x00" * 100
        fake_file = io.BytesIO(content)

        with patch("highperfasr.server._transcode_to_wav", return_value="/tmp/transcoded.wav") as mock_tc:
            path = _save_upload_sync(fake_file, ".opus", 10 * 1024 * 1024)
            mock_tc.assert_called_once()

        assert path == "/tmp/transcoded.wav"

    def test_mp3_triggers_transcode(self, tmp_path):
        from highperfasr.server import _save_upload_sync

        content = b"\xff\xfb" + b"\x00" * 100
        fake_file = io.BytesIO(content)

        with patch("highperfasr.server._transcode_to_wav", return_value="/tmp/transcoded.wav") as mock_tc:
            path = _save_upload_sync(fake_file, ".mp3", 10 * 1024 * 1024)
            mock_tc.assert_called_once()

        assert path == "/tmp/transcoded.wav"

    def test_case_insensitive(self, tmp_path):
        from highperfasr.server import _save_upload_sync

        content = b"data"
        fake_file = io.BytesIO(content)

        with patch("highperfasr.server._transcode_to_wav", return_value="/tmp/transcoded.wav") as mock_tc:
            path = _save_upload_sync(fake_file, ".OPUS", 10 * 1024 * 1024)
            mock_tc.assert_called_once()

    def test_transcode_error_propagates(self, tmp_path):
        from highperfasr.server import _save_upload_sync

        content = b"corrupt data"
        fake_file = io.BytesIO(content)

        with patch("highperfasr.server._transcode_to_wav", side_effect=_TranscodeError()("bad file")):
            with pytest.raises(_TranscodeError(), match="bad file"):
                _save_upload_sync(fake_file, ".opus", 10 * 1024 * 1024)


class TestTranscodeAPI:
    @pytest.mark.parametrize(
        ("failure_msg", "status", "detail"),
        [
            ("Cannot open audio: bad", 422, "Cannot open audio: bad"),
            ("No audio stream found", 422, "No audio stream found"),
            (None, 413, "File exceeds 4 byte limit"),
        ],
    )
    def test_single_and_batch_preserve_processing_errors(self, monkeypatch, tmp_path, failure_msg, status, detail):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        monkeypatch.setattr(_server_mod, "config", {"batcher": {
            "max_upload_bytes": 4 if failure_msg is None else 1024,
            "max_decoded_bytes": 65536,
        }})
        engine = MagicMock()
        engine.submit = AsyncMock()
        monkeypatch.setattr(_server_mod, "batch_engine", engine)

        failure = _TranscodeError()(failure_msg) if failure_msg else None
        from fastapi.testclient import TestClient
        client = TestClient(_server_mod.app)
        try:
            with patch("highperfasr.server._transcode_to_wav", side_effect=failure) if failure else patch("highperfasr.server._transcode_to_wav"):
                single = client.post("/v1/transcriptions", files={"file": ("bad.opus", b"corrupt")})
                batch = client.post("/v1/transcriptions:batch", files={"files": ("bad.opus", b"corrupt")})
        finally:
            client.close()

        assert single.status_code == status
        assert single.json() == {"detail": detail}
        assert batch.status_code == 200
        assert batch.json() == {"results": [{"error": detail, "file": "bad.opus"}]}
        engine.submit.assert_not_awaited()


@pytest.fixture(params=[
    ("opus", "libopus"),
    ("ogg", "libopus"),
    ("mp3", "libmp3lame"),
    ("m4a", "aac"),
    ("aac", "aac"),
    ("webm", "libopus"),
    ("mp4", "aac"),
    ("mkv", "flac"),
], ids=lambda audio_format: audio_format[0])
def encoded_audio(request, tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    suffix, codec = request.param
    path = tmp_path / f"input.{suffix}"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
            "-ac", "2", "-c:a", codec, str(path),
        ],
        check=True, capture_output=True, timeout=30,
    )
    content = path.read_bytes()
    path.unlink()
    return suffix, content


def _assert_decoded_audio(path):
    with wave.open(str(path), "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert 0.9 <= wav.getnframes() / wav.getframerate() <= 1.1
        assert any(wav.readframes(wav.getnframes()))


class TestRealFormatConversion:
    def test_decodes_supported_format(self, monkeypatch, tmp_path, encoded_audio):
        monkeypatch.setattr(_server_mod, "config", {})
        suffix, content = encoded_audio
        source = tmp_path / f"audio.{suffix}"
        source.write_bytes(content)

        decoded = Path(_transcode_to_wav(str(source)))
        _assert_decoded_audio(decoded)
        assert not source.exists()
        decoded.unlink()
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
    def test_transcribes_after_conversion(self, monkeypatch, tmp_path, encoded_audio, batch):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        monkeypatch.setattr(_server_mod, "config", {})
        suffix, content = encoded_audio
        expected = {"text": "test transcription", "words": [{"word": "test", "start": 0.0, "end": 0.5}]}

        async def submit(path, *, timestamps, owns_file):
            assert timestamps is True
            assert owns_file is True
            assert Path(path).suffix == ".wav"
            _assert_decoded_audio(path)
            assert list(tmp_path.iterdir()) == [Path(path)]
            os.unlink(path)
            return expected

        engine = MagicMock()
        engine.submit = AsyncMock(side_effect=submit)
        monkeypatch.setattr(_server_mod, "batch_engine", engine)
        from fastapi.testclient import TestClient
        client = TestClient(_server_mod.app)
        try:
            endpoint = "/v1/transcriptions:batch" if batch else "/v1/transcriptions"
            field = "files" if batch else "file"
            response = client.post(
                endpoint + "?timestamps=true", files={field: (f"audio.{suffix}", content)}
            )
        finally:
            client.close()

        assert response.status_code == 200
        assert response.json() == ({"results": [expected]} if batch else expected)
        engine.submit.assert_awaited_once()
        assert list(tmp_path.iterdir()) == []


@pytest.fixture
def compressed_audio(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = tmp_path / "long.opus"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono",
            "-t", "10", "-c:a", "libopus", str(path),
        ],
        check=True, capture_output=True, timeout=30,
    )
    content = path.read_bytes()
    path.unlink()
    return content


class TestDecodedLimits:
    @pytest.mark.parametrize("duration_limit", [0, 1])
    def test_real_opus_is_bounded_and_rejected(self, monkeypatch, tmp_path, compressed_audio, duration_limit):
        monkeypatch.setattr(_server_mod, "config", {"batch_model": {"max_file_duration_sec": duration_limit}})
        src = tmp_path / "audio.opus"
        src.write_bytes(compressed_audio)
        byte_limit = 65536

        with pytest.raises(ValueError, match="max_file_duration_sec" if duration_limit else "Decoded audio"):
            _transcode_to_wav(str(src), byte_limit)

        assert not src.exists()
        assert not Path(str(src) + ".wav").exists()

    @pytest.mark.parametrize("duration_limit", [0, 1])
    def test_api_rejects_oversize_without_inference(self, monkeypatch, tmp_path, compressed_audio, duration_limit):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        monkeypatch.setattr(_server_mod, "config", {
            "batcher": {"max_decoded_bytes": 65536},
            "batch_model": {"max_file_duration_sec": duration_limit},
        })
        engine = MagicMock()
        engine.submit = AsyncMock()
        monkeypatch.setattr(_server_mod, "batch_engine", engine)
        from fastapi.testclient import TestClient
        client = TestClient(_server_mod.app)
        try:
            single = client.post("/v1/transcriptions", files={"file": ("long.opus", compressed_audio)})
            batch = client.post("/v1/transcriptions:batch", files={"files": ("long.opus", compressed_audio)})
        finally:
            client.close()
        detail = (
            "Audio exceeds max_file_duration_sec (1s)" if duration_limit
            else "Decoded audio exceeds 65536 byte limit"
        )
        assert single.status_code == 413
        assert single.json() == {"detail": detail}
        assert batch.status_code == 200
        assert batch.json() == {"results": [{"file": "long.opus", "error": detail}]}
        engine.submit.assert_not_awaited()
        assert list(tmp_path.iterdir()) == []
