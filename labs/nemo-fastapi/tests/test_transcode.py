"""Tests for audio transcode (Opus/mp3/etc → WAV) in server upload path."""

import io
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import highperfasr.server as _server_mod

_NEEDS_TRANSCODE = _server_mod._NEEDS_TRANSCODE
_FFMPEG_DEMUXERS = _server_mod._FFMPEG_DEMUXERS


def _transcode_to_wav(src_path: str) -> str:
    return _server_mod._transcode_to_wav(src_path)


def _TranscodeError():
    return _server_mod.TranscodeError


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
    def test_successful_transcode(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            result = _transcode_to_wav(str(src))

        assert result.endswith(".wav")
        mock_run.assert_called_once()
        args = mock_run.call_args
        cmd = args[0][0]
        assert cmd[0] == "ffmpeg"
        assert "-t" not in cmd  # Duration limits belong to the inference worker; never truncate.
        assert "-hide_banner" in cmd
        assert cmd[cmd.index("-loglevel") + 1] == "error"
        assert "-protocol_whitelist" in cmd
        assert "file" in cmd[cmd.index("-protocol_whitelist") + 1]
        assert "-format_whitelist" in cmd
        assert args[1]["timeout"] == 30
        assert args[1]["check"] is True

    def test_ssrf_prevention_protocol_whitelist(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _transcode_to_wav(str(src))

        cmd = mock_run.call_args[0][0]
        proto_idx = cmd.index("-protocol_whitelist")
        assert cmd[proto_idx + 1] == "file"

    def test_ssrf_prevention_format_whitelist(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _transcode_to_wav(str(src))

        cmd = mock_run.call_args[0][0]
        fmt_idx = cmd.index("-format_whitelist")
        assert "dash" not in cmd[fmt_idx + 1]
        assert "hls" not in cmd[fmt_idx + 1]

    def test_original_file_deleted_on_success(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")
        wav_path = str(src) + ".wav"

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            Path(wav_path).write_bytes(b"fake wav")
            _transcode_to_wav(str(src))

        assert not src.exists()

    def test_ffmpeg_not_found_raises_transcode_error(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        with patch("subprocess.run", side_effect=FileNotFoundError("ffmpeg")):
            with pytest.raises(_TranscodeError(), match="ffmpeg not installed"):
                _transcode_to_wav(str(src))

    def test_ffmpeg_failure_raises_transcode_error(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        exc = subprocess.CalledProcessError(1, "ffmpeg")
        exc.stderr = b"Invalid data found"
        with patch("subprocess.run", side_effect=exc):
            with pytest.raises(_TranscodeError(), match="Cannot transcode"):
                _transcode_to_wav(str(src))

    def test_timeout_raises_transcode_error(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("ffmpeg", 30)):
            with pytest.raises(_TranscodeError(), match="timed out"):
                _transcode_to_wav(str(src))

    def test_ffmpeg_failure_keeps_final_diagnostic(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"corrupt opus data")
        diagnostic = "Error opening input file: Invalid data found when processing input"
        exc = subprocess.CalledProcessError(1, "ffmpeg", stderr=b"x" * 600 + diagnostic.encode())

        with patch("subprocess.run", side_effect=exc):
            with pytest.raises(_TranscodeError(), match=diagnostic) as error:
                _transcode_to_wav(str(src))

        assert len(str(error.value)) <= len("Cannot transcode to WAV: ") + 500
        assert not src.exists()

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    def test_corrupt_input_reports_real_ffmpeg_diagnostic(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"corrupt opus data")

        with pytest.raises(_TranscodeError()) as error:
            _transcode_to_wav(str(src))

        message = str(error.value)
        assert "Invalid data found" in message
        assert "ffmpeg version" not in message
        assert "configuration:" not in message
        assert not src.exists()
        assert not Path(str(src) + ".wav").exists()

    def test_timeout_cleans_both_files(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")
        wav_path = str(src) + ".wav"
        Path(wav_path).write_bytes(b"partial wav")

        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("ffmpeg", 30)):
            with pytest.raises(_TranscodeError()):
                _transcode_to_wav(str(src))

        assert not src.exists()
        assert not Path(wav_path).exists()

    def test_wav_output_cleaned_on_failure(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")
        wav_path = str(src) + ".wav"
        Path(wav_path).write_bytes(b"partial wav")

        exc = subprocess.CalledProcessError(1, "ffmpeg")
        exc.stderr = b"error"
        with patch("subprocess.run", side_effect=exc):
            with pytest.raises(_TranscodeError()):
                _transcode_to_wav(str(src))

        assert not Path(wav_path).exists()

    def test_ffmpeg_demuxers_excludes_network_formats(self):
        assert "dash" not in _FFMPEG_DEMUXERS
        assert "hls" not in _FFMPEG_DEMUXERS
        assert "http" not in _FFMPEG_DEMUXERS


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
        ("failure", "status", "detail"),
        [
            (FileNotFoundError("ffmpeg"), 422, "ffmpeg not installed"),
            (subprocess.TimeoutExpired("ffmpeg", 30), 422, "Transcode timed out (30s limit)"),
            (
                subprocess.CalledProcessError(1, "ffmpeg", stderr=b"Invalid data found"),
                422,
                "Cannot transcode to WAV: Invalid data found",
            ),
            (None, 413, "File exceeds 4 byte limit"),
        ],
    )
    def test_single_and_batch_preserve_processing_errors(self, monkeypatch, tmp_path, failure, status, detail):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_upload_bytes": 4 if failure is None else 1024}})
        engine = MagicMock()
        engine.submit = AsyncMock()
        monkeypatch.setattr(_server_mod, "batch_engine", engine)

        client = TestClient(_server_mod.app)
        try:
            with patch("subprocess.run", side_effect=failure):
                single = client.post("/v1/transcriptions", files={"file": ("bad.opus", b"corrupt")})
                batch = client.post("/v1/transcriptions:batch", files={"files": ("bad.opus", b"corrupt")})
        finally:
            client.close()

        assert single.status_code == status
        assert single.json() == {"detail": detail}
        assert batch.status_code == 200
        assert batch.json() == {"results": [{"error": detail, "file": "bad.opus"}]}
        engine.submit.assert_not_awaited()
        assert list(tmp_path.iterdir()) == []

    def test_batch_keeps_successes_and_distinct_errors_in_order(self, monkeypatch, tmp_path):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_upload_bytes": 16}})

        async def submit(path, *, timestamps, owns_file):
            assert Path(path).read_bytes() == b"RIFF"
            assert timestamps is True
            assert owns_file is True
            os.unlink(path)
            return {"text": "recognized speech"}

        engine = MagicMock()
        engine.submit = AsyncMock(side_effect=submit)
        monkeypatch.setattr(_server_mod, "batch_engine", engine)
        failures = [
            subprocess.TimeoutExpired("ffmpeg", 30),
            FileNotFoundError("ffmpeg"),
            subprocess.CalledProcessError(1, "ffmpeg", stderr=b"Invalid data found"),
        ]
        client = TestClient(_server_mod.app)
        try:
            with patch("subprocess.run", side_effect=failures):
                response = client.post(
                    "/v1/transcriptions:batch?timestamps=true",
                    files=[
                        ("files", ("timeout.opus", b"corrupt")),
                        ("files", ("good.wav", b"RIFF")),
                        ("files", ("missing.opus", b"corrupt")),
                        ("files", ("invalid.opus", b"corrupt")),
                        ("files", ("oversized.wav", b"x" * 17)),
                    ],
                )
        finally:
            client.close()

        assert response.status_code == 200
        assert response.json() == {
            "results": [
                {"file": "timeout.opus", "error": "Transcode timed out (30s limit)"},
                {"text": "recognized speech"},
                {"file": "missing.opus", "error": "ffmpeg not installed"},
                {"file": "invalid.opus", "error": "Cannot transcode to WAV: Invalid data found"},
                {"file": "oversized.wav", "error": "File exceeds 16 byte limit"},
            ]
        }
        engine.submit.assert_awaited_once()
        assert list(tmp_path.iterdir()) == []
