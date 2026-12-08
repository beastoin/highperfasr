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

from highperfasr.server import _NEEDS_TRANSCODE, _transcode_to_wav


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
        assert args[0][0] == ["ffmpeg", "-y", "-i", str(src), "-ar", "16000", "-ac", "1", "-f", "wav", result]
        assert args[1]["timeout"] == 30
        assert args[1]["check"] is True

    def test_original_file_deleted_on_success(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")
        wav_path = str(src) + ".wav"

        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            Path(wav_path).write_bytes(b"fake wav")
            _transcode_to_wav(str(src))

        assert not src.exists()

    def test_ffmpeg_not_found_raises(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        with patch("subprocess.run", side_effect=FileNotFoundError("ffmpeg")):
            with pytest.raises(ValueError, match="Cannot transcode"):
                _transcode_to_wav(str(src))

    def test_ffmpeg_failure_raises(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        with patch("subprocess.run",
                    side_effect=subprocess.CalledProcessError(1, "ffmpeg")):
            with pytest.raises(ValueError, match="Cannot transcode"):
                _transcode_to_wav(str(src))

    def test_wav_output_cleaned_on_failure(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")
        wav_path = str(src) + ".wav"
        Path(wav_path).write_bytes(b"partial wav")

        with patch("subprocess.run",
                    side_effect=subprocess.CalledProcessError(1, "ffmpeg")):
            with pytest.raises(ValueError):
                _transcode_to_wav(str(src))

        assert not Path(wav_path).exists()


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
