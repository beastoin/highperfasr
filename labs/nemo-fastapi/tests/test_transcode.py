"""Tests for audio transcode (Opus/mp3/etc → WAV) in server upload path."""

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
from fastapi.testclient import TestClient

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import highperfasr.server as _server_mod

_NEEDS_TRANSCODE = _server_mod._NEEDS_TRANSCODE
_FFMPEG_DEMUXERS = _server_mod._FFMPEG_DEMUXERS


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


def _fake_transcode(cmd, **kwargs):
    _write_wav(cmd[-1])
    return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")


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

        with patch("subprocess.run", side_effect=_fake_transcode) as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            result = _transcode_to_wav(str(src))

        assert result.endswith(".wav")
        mock_run.assert_called_once()
        args = mock_run.call_args
        cmd = args[0][0]
        assert cmd[0] == "ffmpeg"
        assert "-t" in cmd  # The extra sample detects overflow; truncated output is rejected.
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

        with patch("subprocess.run", side_effect=_fake_transcode) as mock_run:
            mock_run.return_value = MagicMock(returncode=0)
            _transcode_to_wav(str(src))

        cmd = mock_run.call_args[0][0]
        proto_idx = cmd.index("-protocol_whitelist")
        assert cmd[proto_idx + 1] == "file"

    def test_ssrf_prevention_format_whitelist(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"fake opus data")

        with patch("subprocess.run", side_effect=_fake_transcode) as mock_run:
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

        with patch("subprocess.run", side_effect=_fake_transcode) as mock_run:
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

    @pytest.mark.parametrize("diagnostic", [b"CRC mismatch!", b"Invalid packet: \xff"])
    def test_zero_exit_with_error_diagnostic_rejects_output(self, tmp_path, diagnostic):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"corrupt opus data")

        def partial_decode(cmd, **kwargs):
            _write_wav(cmd[-1])
            return subprocess.CompletedProcess(cmd, 0, stderr=b"x" * 600 + diagnostic)

        with patch("subprocess.run", side_effect=partial_decode):
            with pytest.raises(_TranscodeError()) as error:
                _transcode_to_wav(str(src))

        assert diagnostic.decode(errors="replace") in str(error.value)
        assert len(str(error.value)) <= len("Cannot transcode to WAV: ") + 500
        assert not src.exists()
        assert not Path(str(src) + ".wav").exists()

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
        monkeypatch.setattr(_server_mod, "config", {"batcher": {
            "max_upload_bytes": 4 if failure is None else 1024,
            "max_decoded_bytes": 65536,
        }})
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
        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_upload_bytes": 16, "max_decoded_bytes": 65536}})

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
    # Synthetic audio exercises codecs only; these tests do not measure WER.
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
        # Lossy codecs may include a small amount of encoder padding.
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
            # Only the decoded WAV remains when file ownership transfers.
            assert list(tmp_path.iterdir()) == [Path(path)]
            os.unlink(path)
            return expected

        engine = MagicMock()
        engine.submit = AsyncMock(side_effect=submit)
        monkeypatch.setattr(_server_mod, "batch_engine", engine)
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
def corrupted_opus(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = tmp_path / "original.opus"
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=5",
            "-c:a", "libopus", str(path),
        ],
        check=True, capture_output=True, timeout=30,
    )
    data = bytearray(path.read_bytes())
    path.unlink()
    # Corrupt an interior audio page without updating its Ogg checksum.
    # ffmpeg skips this page but exits zero after decoding the remaining audio.
    position = 0
    for _ in range(3):
        assert data[position:position + 4] == b"OggS"
        segments = data[position + 26]
        position += 27 + segments + sum(data[position + 27:position + 27 + segments])
    assert data[position:position + 4] == b"OggS"
    data[position + 27 + data[position + 26] + 10] ^= 255
    return bytes(data)


class TestCorruptOpus:
    def test_real_zero_exit_with_lost_audio_is_rejected(self, tmp_path, corrupted_opus):
        src = tmp_path / "corrupt.opus"
        src.write_bytes(corrupted_opus)
        decoded = tmp_path / "partial.wav"
        result = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(src),
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(decoded),
            ],
            check=True, capture_output=True, timeout=30,
        )
        assert result.returncode == 0
        assert b"CRC mismatch" in result.stderr
        with wave.open(str(decoded), "rb") as wav:
            assert 0 < wav.getnframes() < 5 * 16000
        decoded.unlink()

        with pytest.raises(_TranscodeError(), match="CRC mismatch"):
            _transcode_to_wav(str(src))

        assert list(tmp_path.iterdir()) == []

    def test_api_rejects_corruption_without_inference(self, monkeypatch, tmp_path, corrupted_opus):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        engine = MagicMock()
        engine.submit = AsyncMock()
        monkeypatch.setattr(_server_mod, "batch_engine", engine)

        client = TestClient(_server_mod.app)
        try:
            single = client.post("/v1/transcriptions", files={"file": ("bad.opus", corrupted_opus)})
            batch = client.post("/v1/transcriptions:batch", files={"files": ("bad.opus", corrupted_opus)})
        finally:
            client.close()

        assert single.status_code == 422
        assert "CRC mismatch" in single.json()["detail"]
        assert batch.status_code == 200
        assert len(batch.json()["results"]) == 1
        result = batch.json()["results"][0]
        assert result["file"] == "bad.opus"
        assert "CRC mismatch" in result["error"]
        engine.submit.assert_not_awaited()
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
        output_sizes = []
        real_run = subprocess.run

        def run(*args, **kwargs):
            result = real_run(*args, **kwargs)
            output_sizes.append(Path(args[0][-1]).stat().st_size)
            return result

        with patch("subprocess.run", side_effect=run):
            with pytest.raises(ValueError, match="max_file_duration_sec" if duration_limit else "Decoded audio"):
                _transcode_to_wav(str(src), byte_limit)

        # Observe the output before cleanup: ten seconds would require 320 KB.
        assert len(output_sizes) == 1
        assert 32000 < output_sizes[0] <= byte_limit
        assert not src.exists()
        assert not Path(str(src) + ".wav").exists()

    @pytest.mark.parametrize("samples", [15999, 16000, 16001])
    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    def test_duration_boundary_preserves_all_samples_or_rejects(self, monkeypatch, tmp_path, samples):
        monkeypatch.setattr(_server_mod, "config", {"batch_model": {"max_file_duration_sec": 1}})
        original = tmp_path / "input.wav"
        _write_wav(original, samples)
        src = tmp_path / "audio.ogg"
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(original), "-c:a", "flac", str(src)],
            check=True, capture_output=True, timeout=30,
        )
        if samples > 16000:
            with pytest.raises(ValueError, match="max_file_duration_sec"):
                _transcode_to_wav(str(src), 65536)
            assert not Path(str(src) + ".wav").exists()
        else:
            result = _transcode_to_wav(str(src), 65536)
            with wave.open(result, "rb") as wav:
                assert wav.getnframes() == samples
                assert wav.getframerate() == 16000
                assert wav.getnchannels() == 1
                assert wav.getsampwidth() == 2
        assert not src.exists()

    @pytest.mark.parametrize("samples", [15999, 16000, 16001])
    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    def test_byte_boundary_preserves_all_samples_or_rejects(self, monkeypatch, tmp_path, samples):
        monkeypatch.setattr(_server_mod, "config", {})
        src = tmp_path / "audio.opus"
        # Content sniffing supports WAV input too, avoiding lossy encoder padding.
        _write_wav(src, samples)
        budget = 16000 * 2 + 4096
        if samples > 16000:
            with pytest.raises(ValueError, match="Decoded audio"):
                _transcode_to_wav(str(src), budget)
            assert not Path(str(src) + ".wav").exists()
        else:
            result = _transcode_to_wav(str(src), budget)
            assert Path(result).stat().st_size <= budget
            with wave.open(result, "rb") as wav:
                assert wav.getnframes() == samples
        assert not src.exists()

    def test_exhausted_budget_skips_conversion_and_cleans_upload(self, tmp_path):
        src = tmp_path / "audio.opus"
        src.write_bytes(b"compressed audio")
        with patch("subprocess.run") as run:
            with pytest.raises(ValueError, match="Decoded audio exceeds 0 byte limit"):
                _transcode_to_wav(str(src), 0)
        run.assert_not_called()
        assert not src.exists()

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

    def test_batch_shares_budget_and_preserves_input_order(self, monkeypatch, tmp_path, compressed_audio):
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        monkeypatch.setattr(_server_mod, "config", {"batcher": {"max_decoded_bytes": 350000}})
        retained_sizes = []

        async def submit(path, *, timestamps, owns_file):
            retained_sizes.append(sum(p.stat().st_size for p in tmp_path.iterdir()))
            assert owns_file is True
            size = Path(path).stat().st_size
            os.unlink(path)
            return {"bytes": size}

        engine = MagicMock()
        engine.submit = AsyncMock(side_effect=submit)
        monkeypatch.setattr(_server_mod, "batch_engine", engine)
        client = TestClient(_server_mod.app)
        try:
            response = client.post("/v1/transcriptions:batch", files=[
                ("files", ("first.opus", compressed_audio)),
                ("files", ("second.opus", compressed_audio)),
                ("files", ("large.wav", b"x" * 40000)),
                ("files", ("small.wav", b"RIFF")),
            ])
        finally:
            client.close()
        assert response.status_code == 200
        results = response.json()["results"]
        first_size = results[0]["bytes"]
        assert first_size >= 320000
        remaining = 350000 - first_size
        assert results[1] == {"file": "second.opus", "error": f"Decoded audio exceeds {remaining} byte limit"}
        assert results[2] == {"file": "large.wav", "error": f"Saved audio exceeds {remaining} byte limit"}
        assert results[3] == {"bytes": 4}
        assert engine.submit.await_count == 2
        assert max(retained_sizes) <= 350000
        assert list(tmp_path.iterdir()) == []
