import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from digital_markers import ParticipantData, TextRecording, compute_text_markers
from digital_markers.data import read_transcript_directory


class _Token:
    def __init__(self, text):
        self.text = text
        self.is_alpha = text.isalpha()
        self.is_stop = text.lower() in {"i", "the", "to"}
        self.pos_ = "VERB" if text.lower() in {"walked", "went"} else "NOUN"
        self.dep_ = "ROOT" if self.pos_ == "VERB" else "obj"
        self.head = self


class _Sentence:
    def __init__(self, text):
        self.text = text
        self.tokens = [_Token(token) for token in re.findall(r"[A-Za-z]+", text)]

    def __iter__(self):
        return iter(self.tokens)


class _Doc:
    def __init__(self, text):
        self.sents = [_Sentence(sentence) for sentence in text.split(".") if sentence.strip()]
        self.tokens = [token for sentence in self.sents for token in sentence]

    def __iter__(self):
        return iter(self.tokens)

    def __len__(self):
        return len(self.tokens)


class _Parser:
    def pipe(self, texts, batch_size):
        return (_Doc(text) for text in texts)


class _Encoder:
    def encode(self, texts, **_kwargs):
        return np.asarray([[1.0, 0.0] if index % 2 == 0 else [0.0, 1.0] for index in range(len(texts))])


def _install_text_dependencies(monkeypatch):
    class _TextBlob:
        def __init__(self, _text):
            self.sentiment = SimpleNamespace(polarity=0.25)

    monkeypatch.setitem(sys.modules, "spacy", SimpleNamespace(load=lambda *_args, **_kwargs: _Parser()))
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=lambda _name: _Encoder()),
    )
    monkeypatch.setitem(
        sys.modules, "wordfreq", SimpleNamespace(zipf_frequency=lambda _word, _language: 4.0)
    )
    monkeypatch.setitem(sys.modules, "textblob", SimpleNamespace(TextBlob=_TextBlob))


def test_text_recording_accepts_text_or_a_path(tmp_path):
    transcript = tmp_path / "nested" / "func001_2024-05-24.txt"
    transcript.parent.mkdir()
    transcript.write_text("A transcript.", encoding="utf-8")
    (transcript.parent / "ignore.csv").touch()

    recordings = read_transcript_directory(tmp_path)

    assert len(recordings) == 1
    assert recordings[0].filename == transcript.name
    assert recordings[0].path == transcript
    assert TextRecording(filename="memory.txt", text="A transcript.").text == "A transcript."


@pytest.mark.parametrize(
    "kwargs",
    [
        {"filename": "memory.txt"},
        {"filename": "memory.txt", "text": "text", "path": "memory.txt"},
        {"filename": "nested/memory.txt", "text": "text"},
        {"filename": "memory.txt", "text": 12},
    ],
)
def test_text_recording_rejects_invalid_sources(kwargs):
    with pytest.raises(ValueError):
        TextRecording(**kwargs)


def test_compute_text_markers_returns_16_marker_summaries_without_embeddings(monkeypatch):
    _install_text_dependencies(monkeypatch)
    transcript = "Today I walked to the park. Later I went home."
    result = compute_text_markers(
        ParticipantData(
            participant_id="func001",
            text=[
                TextRecording(
                    filename="func001_recording_2024-05-24.txt",
                    text=transcript,
                )
            ],
        ),
        model="test-model",
    )

    assert result.markers.shape == (1, 84)
    assert result.markers.loc[0, "id"] == "func001"
    assert result.markers.loc[0, "n_recordings"] == 1
    assert result.markers.loc[0, "language"] == "en"
    assert result.markers.loc[0, "informative_count"] == 1
    assert result.markers.loc[0, "words_mean"] == 10
    assert result.markers.loc[0, "specificity_mean"] == 1.0
    assert result.markers.loc[0, "sentiment_mean"] == 0.25
    assert result.markers.loc[0, "topic_shift_mean"] == pytest.approx(1.0)
    assert "recordings" in result.details
    assert not any(column.startswith("text_mean_") for column in result.markers.columns)
    assert not any("embedding" in column for column in result.details["recordings"].columns)


def test_compute_text_markers_requires_transcripts():
    with pytest.raises(ValueError, match="Missing required data for text"):
        compute_text_markers(ParticipantData(participant_id="P001"))
