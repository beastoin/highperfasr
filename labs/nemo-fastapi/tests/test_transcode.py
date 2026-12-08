"""Tests for audio transcode (Opus/mp3/etc → WAV) in server upload path."""

import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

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
