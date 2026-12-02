import hashlib

import numpy as np
import pandas as pd
import pytest

import digital_markers.audio.markers as audio_markers
from digital_markers import AudioRecording, MarkerResult, ParticipantData, read_audio_directory
from digital_markers.audio import compute_audio_markers, write_audio_transcripts


def test_audio_recording_accepts_path_and_sample_backed_inputs(tmp_path):
    source = tmp_path / "voice.m4a"
    source.touch()

    path_recording = read_audio_directory(tmp_path)
    sample_recording = AudioRecording(
        filename="memory.wav",
        samples=np.zeros((160, 2), dtype=np.float32),
        sample_rate_hz=16_000,
    )

    assert len(path_recording) == 1
    assert path_recording[0].filename == "voice.m4a"
    assert path_recording[0].path == source
    assert sample_recording.samples.shape == (160, 2)


def test_read_audio_directory_scans_only_direct_files(tmp_path):
    (tmp_path / "first.wav").touch()
    (tmp_path / "ignore.txt").touch()
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "nested.wav").touch()

    assert [recording.filename for recording in read_audio_directory(tmp_path)] == ["first.wav"]


def test_audio_samples_normalize_integer_pcm():
    recording = AudioRecording(
        filename="memory.wav",
        samples=np.array([-32768, 0, 32767], dtype=np.int16),
        sample_rate_hz=16_000,
    )

    samples = audio_markers._audio_samples(recording)

    assert samples.dtype == np.float32
    assert samples[0] == -1.0
    assert samples[-1] == pytest.approx(1.0, abs=1 / 32768)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"filename": "voice.wav"}, "exactly one"),
        (
            {"filename": "voice.wav", "path": "voice.wav", "samples": np.zeros(2)},
            "exactly one",
        ),
        (
            {"filename": "folder/voice.wav", "samples": np.zeros(2), "sample_rate_hz": 16_000},
            "file name",
        ),
        (
            {"filename": "voice.wav", "samples": np.zeros(2)},
            "sample_rate_hz",
        ),
    ],
)
def test_audio_recording_rejects_invalid_sources(kwargs, message):
    with pytest.raises(ValueError, match=message):
        AudioRecording(**kwargs)


def test_compute_audio_markers_returns_participant_summary_and_transcripts(monkeypatch):
    recordings = [
        AudioRecording("voice_20260101.wav", samples=np.zeros(16), sample_rate_hz=16_000),
        AudioRecording("voice_20260102.wav", samples=np.zeros(16), sample_rate_hz=16_000),
    ]
    monkeypatch.setattr(
        audio_markers, "_create_whisper_model", lambda model, device: (object(), "cpu")
    )

    def analyze(recording, participant_id, *_args, **_kwargs):
        return {
            "id": participant_id,
            "filename": recording.filename,
            "file": recording.filename,
            "date": "2026-01-01" if "20260101" in recording.filename else "2026-01-02",
            "language": "en",
            "text": f"Transcript for {recording.filename}",
            "word_count": 10,
            "speech_rate": 100.0 if "20260101" in recording.filename else 120.0,
        }

    monkeypatch.setattr(audio_markers, "_analyze_recording", analyze)
    result = compute_audio_markers(
        ParticipantData(participant_id="P001", audio=recordings),
        language="en",
    )

    assert result.markers.loc[0, "id"] == "P001"
    assert result.markers.loc[0, "n_recordings"] == 2
    assert result.markers.loc[0, "informative_count"] == 2
    assert result.markers.loc[0, "speech_rate_mean"] == 110.0
    assert "language" not in result.markers
    assert "words_mean" not in result.markers
    assert result.metadata["language"] == "en"
    assert result.details["recordings"]["text"].tolist() == [
        "Transcript for voice_20260101.wav",
        "Transcript for voice_20260102.wav",
    ]


def test_compute_audio_markers_requires_audio_inputs():
    with pytest.raises(ValueError, match="Missing required data for audio"):
        compute_audio_markers(ParticipantData(participant_id="P001"))


def test_write_audio_transcripts_uses_participant_prefixed_names(tmp_path):
    source = tmp_path / "source" / "voice_001.m4a"
    result = MarkerResult(
        markers=pd.DataFrame(),
        details={
            "recordings": pd.DataFrame(
                {
                    "id": ["P001", "P001"],
                    "filename": ["voice_001.m4a", "journal.wav"],
                    "file": [str(source), str(tmp_path / "source" / "journal.wav")],
                    "text": ["First transcript.", "Second transcript."],
                }
            )
        },
        metadata={"participant_id": "P001"},
    )

    written = write_audio_transcripts(result, tmp_path / "transcripts")

    digest = hashlib.sha1(str(source.resolve()).encode("utf-8")).hexdigest()[:10]
    assert written[0].name == f"P001_voice_001_{digest}.txt"
    assert written[1].name.startswith("P001_journal_")
    assert written[0].read_text(encoding="utf-8") == "First transcript."
    assert written[1].read_text(encoding="utf-8") == "Second transcript."


def test_write_audio_transcripts_accepts_empty_suffix(tmp_path):
    result = MarkerResult(
        markers=pd.DataFrame(),
        details={
            "recordings": pd.DataFrame(
                {
                    "id": ["P001"],
                    "filename": ["voice_001.m4a"],
                    "text": ["First transcript."],
                }
            )
        },
    )

    written = write_audio_transcripts(result, tmp_path, suffix="")

    assert [path.name for path in written] == ["voice_001.txt"]
    assert written[0].read_text(encoding="utf-8") == "First transcript."


def test_write_audio_transcripts_refuses_colliding_names(tmp_path):
    result = MarkerResult(
        markers=pd.DataFrame(),
        details={
            "recordings": pd.DataFrame(
                {
                    "id": ["P001", "P001"],
                    "filename": ["voice.wav", "voice.wav"],
                    "file": ["/source/voice.wav", "/source/voice.wav"],
                    "text": ["first", "second"],
                }
            )
        },
    )

    with pytest.raises(ValueError, match="collision"):
        write_audio_transcripts(result, tmp_path)
    assert list(tmp_path.iterdir()) == []
