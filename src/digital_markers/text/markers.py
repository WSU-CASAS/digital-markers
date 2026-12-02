"""Compute transcript-based text markers."""

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from digital_markers.context import MarkerContext
from digital_markers.data.participant import ParticipantData
from digital_markers.data.text import TextRecording
from digital_markers.requirements import MarkerRequirements
from digital_markers.results import MarkerResult

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MARKERS = (
    "words",
    "lexical_diversity",
    "lexical_sophistication",
    "syntax_complexity",
    "specificity",
    "sentiment",
    "topic_coherence",
    "topic_shift",
    "semantic_repetition",
    "content_word_fraction",
    "global_coherence",
    "nonlocal_repetition",
    "dependency_depth",
    "subordination_ratio",
    "filler_fraction",
    "lexical_repetition",
)
SUMMARY_SUFFIXES = ("mean", "n_valid", "sd", "slope", "slope_span")
WORD_PATTERN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
DATE_PATTERN = re.compile(r"(?<!\d)(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)(?!\d)")
TIME_DETAIL = {
    "en": re.compile(
        r"\b(today|yesterday|tomorrow|morning|afternoon|evening|last night|before|after|later|at \d{1,2}|because|with my|at the|to the)\b",
        re.IGNORECASE,
    ),
    "es": re.compile(
        r"\b(hoy|ayer|ma[ñn]ana|tarde|noche|antes|despu[eé]s|luego|porque|con mi|a las|en el|en la)\b",
        re.IGNORECASE,
    ),
}
FILLERS = {
    "en": re.compile(r"\b(um+|uh+|erm+|hmm+)\b", re.IGNORECASE),
    "es": re.compile(r"\b(emm+|eh+|este|mmm+)\b", re.IGNORECASE),
}
REQUIREMENTS = MarkerRequirements(required=("text",))


def _date_from_filename(filename: str) -> str | None:
    match = DATE_PATTERN.search(filename)
    if match is None:
        return None
    try:
        return date(
            int(match.group(1)),
            int(match.group(2)),
            int(match.group(3)),
        ).isoformat()
    except ValueError:
        return None


def _mtld(tokens: list[str], threshold: float = 0.72) -> float:
    if not tokens:
        return np.nan

    def score(sequence: list[str]) -> float:
        seen: set[str] = set()
        count = 0
        factors = 0.0
        for token in sequence:
            seen.add(token)
            count += 1
            if len(seen) / count <= threshold:
                factors += 1
                seen.clear()
                count = 0
        if count:
            factors += (1 - len(seen) / count) / (1 - threshold)
        return len(sequence) / factors if factors else np.nan

    scores = [score(tokens), score(tokens[::-1])]
    valid = [value for value in scores if np.isfinite(value)]
    return float(np.mean(valid)) if valid else np.nan


def _dependency_depth(token: Any) -> int:
    depth = 0
    while token.head != token and depth < 100:
        token = token.head
        depth += 1
    return depth


def _features_from_doc(
    text: str,
    language: str,
    doc: Any,
    sentence_vectors: np.ndarray,
    zipf_frequency: Callable[[str, str], float] | None,
    sentiment_class: Any,
) -> dict[str, float | int]:
    result: dict[str, float | int] = {name: np.nan for name in MARKERS}
    tokens = [token.lower() for token in WORD_PATTERN.findall(text)]
    result["words"] = len(tokens)
    sentences = [sentence for sentence in doc.sents if any(token.is_alpha for token in sentence)]
    result["lexical_diversity"] = _mtld(tokens)
    if zipf_frequency is not None:
        content = [
            token.text.lower()
            for token in doc
            if token.is_alpha and not token.is_stop and len(token.text) > 2
        ]
        if content:
            result["lexical_sophistication"] = float(
                np.mean(
                    [7 - min(7, max(0, zipf_frequency(word, language))) for word in content]
                )
            )
    if len(doc):
        alphabetic = [token for token in doc if token.is_alpha]
        result["content_word_fraction"] = sum(
            token.pos_ in {"NOUN", "PROPN", "VERB", "ADJ", "ADV"} for token in alphabetic
        ) / max(1, len(alphabetic))
        clauses = sum(
            token.dep_ in {"ROOT", "ccomp", "xcomp", "advcl", "relcl", "acl", "conj"}
            and token.pos_ in {"VERB", "AUX"}
            for token in doc
        )
        if sentences:
            result["syntax_complexity"] = clauses / len(sentences)
        result["dependency_depth"] = (
            float(np.mean([_dependency_depth(token) for token in alphabetic]))
            if alphabetic
            else np.nan
        )
        subordinate = sum(
            token.dep_ in {"ccomp", "xcomp", "advcl", "relcl", "acl"}
            and token.pos_ in {"VERB", "AUX"}
            for token in doc
        )
        if clauses:
            result["subordination_ratio"] = subordinate / clauses
    if sentences:
        result["specificity"] = float(
            np.mean([bool(TIME_DETAIL[language].search(sentence.text)) for sentence in sentences])
        )
    if tokens:
        result["filler_fraction"] = len(FILLERS[language].findall(text)) / len(tokens)
        pairs = list(pairwise(tokens))
        if len(pairs) >= 2:
            result["lexical_repetition"] = sum(
                first == second for first, second in pairwise(pairs)
            ) / (len(pairs) - 1)
        if language == "en" and sentiment_class is not None:
            result["sentiment"] = float(sentiment_class(text).sentiment.polarity)

    vectors = np.asarray(sentence_vectors, dtype=np.float32)
    if len(vectors) >= 2:
        adjacent = np.sum(vectors[:-1] * vectors[1:], axis=1)
        result["topic_coherence"] = float(np.mean(adjacent))
        result["topic_shift"] = float(np.mean(1 - adjacent))
        result["semantic_repetition"] = float(np.mean(adjacent > 0.90))
        mean_vector = vectors.mean(axis=0)
        norm = np.linalg.norm(mean_vector)
        if norm > 1e-8:
            result["global_coherence"] = float(np.mean(vectors @ (mean_vector / norm)))
    if len(vectors) >= 3:
        similarities = vectors @ vectors.T
        first, second = np.triu_indices(len(vectors), k=2)
        result["nonlocal_repetition"] = float(np.mean(similarities[first, second] > 0.80))
    return result


def _read_recording(recording: TextRecording) -> str:
    if recording.text is not None:
        return recording.text.strip()
    if recording.path is None:
        raise ValueError(f"Transcript {recording.filename!r} has no text or path")
    return recording.path.read_text(encoding="utf-8-sig").strip()


def _aggregate_recordings(recordings: pd.DataFrame) -> pd.DataFrame:
    columns = ["id", "n_recordings", "language", "informative_count"] + [
        f"{marker}_{suffix}" for marker in MARKERS for suffix in SUMMARY_SUFFIXES
    ]
    rows = []
    for participant_id, group in recordings.groupby("id", sort=True):
        row: dict[str, object] = {
            "id": participant_id,
            "n_recordings": len(group),
            "language": group["language"].iloc[0],
            "informative_count": int((group["words"] >= 8).sum()),
        }
        dated = group[group["date"].notna()]
        for marker in MARKERS:
            values = pd.to_numeric(group[marker], errors="coerce").dropna()
            daily = (
                dated.groupby("date")[marker].mean().dropna().sort_index()
                if len(dated)
                else pd.Series(dtype=float)
            )
            sample = (
                daily.to_numpy(dtype=float)
                if len(dated) == len(group)
                else values.to_numpy(dtype=float)
            )
            row[f"{marker}_mean"] = float(values.mean()) if len(values) else np.nan
            row[f"{marker}_n_valid"] = len(values)
            row[f"{marker}_sd"] = (
                float(np.std(sample, ddof=1)) if len(sample) >= 2 else np.nan
            )
            row[f"{marker}_slope"] = np.nan
            row[f"{marker}_slope_span"] = np.nan
            if len(daily) >= 2:
                days = (
                    pd.to_datetime(daily.index) - pd.to_datetime(daily.index[0])
                ).days.to_numpy()
                years = days / 365.25
                if np.ptp(years) > 0:
                    row[f"{marker}_slope"] = float(
                        np.polyfit(years, daily.to_numpy(dtype=float), 1)[0]
                    )
                    row[f"{marker}_slope_span"] = float(daily.iloc[-1] - daily.iloc[0])
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def compute_text_markers(
    data: ParticipantData,
    *,
    language: str = "en",
    model: str = MODEL,
    batch_size: int = 64,
    doc_batch: int = 32,
) -> MarkerResult:
    """Compute text markers from transcript files or in-memory transcript text."""
    if not data.text:
        raise ValueError("Missing required data for text: text")
    if language not in {"en", "es"}:
        raise ValueError("language must be 'en' or 'es'")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty model name")
    if batch_size < 1 or doc_batch < 1:
        raise ValueError("batch_size and doc_batch must be positive")

    try:
        import spacy
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError("Install text dependencies with 'pip install digital-markers[text]'") from exc

    parser_name = "en_core_web_sm" if language == "en" else "es_core_news_sm"
    try:
        parser = spacy.load(parser_name, exclude=["ner"])
    except OSError as exc:
        raise RuntimeError(
            f"Missing spaCy model {parser_name!r}; install it with "
            f"'python -m spacy download {parser_name}'"
        ) from exc
    encoder = SentenceTransformer(model)
    try:
        from wordfreq import zipf_frequency
    except ImportError:
        zipf_frequency = None
        warnings.warn(
            "wordfreq unavailable; lexical-sophistication markers will be missing",
            stacklevel=2,
        )
    try:
        from textblob import TextBlob
    except ImportError:
        TextBlob = None
        warnings.warn("TextBlob unavailable; sentiment markers will be missing", stacklevel=2)

    records: list[dict[str, object]] = []
    for recording in data.text:
        records.append(
            {
                "id": data.participant_id,
                "filename": recording.filename,
                "file": str(recording.path.resolve()) if recording.path is not None else "",
                "date": _date_from_filename(Path(recording.filename).stem),
                "language": language,
                "text": _read_recording(recording),
            }
        )

    rows: list[dict[str, object]] = []
    for start in range(0, len(records), doc_batch):
        chunk = records[start : start + doc_batch]
        docs = list(parser.pipe((str(record["text"]) for record in chunk), batch_size=doc_batch))
        sentence_lists = [
            [
                sentence.text.strip()
                for sentence in doc.sents
                if any(token.is_alpha for token in sentence)
            ]
            for doc in docs
        ]
        sentences = [sentence for group in sentence_lists for sentence in group]
        if sentences:
            sentence_vectors = np.asarray(
                encoder.encode(
                    sentences,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                ),
                dtype=np.float32,
            )
        else:
            sentence_vectors = np.zeros((0, 384), dtype=np.float32)
        offset = 0
        for record, doc, current_sentences in zip(chunk, docs, sentence_lists):
            count = len(current_sentences)
            values = _features_from_doc(
                str(record["text"]),
                language,
                doc,
                sentence_vectors[offset : offset + count],
                zipf_frequency,
                TextBlob,
            )
            offset += count
            rows.append(
                {
                    "id": record["id"],
                    "filename": record["filename"],
                    "file": record["file"],
                    "date": record["date"],
                    "language": language,
                    **values,
                }
            )

    recordings = pd.DataFrame(rows)
    recordings = recordings.sort_values(
        ["id", "date", "filename"], na_position="last"
    ).reset_index(drop=True)
    summary = _aggregate_recordings(recordings)
    return MarkerResult(
        markers=summary,
        details={"recordings": recordings},
        metadata={
            "marker": "text",
            "participant_id": data.participant_id,
            "language": language,
            "model": model,
            "batch_size": batch_size,
            "doc_batch": doc_batch,
        },
        context=MarkerContext(data),
    )


__all__ = ["REQUIREMENTS", "compute_text_markers"]
