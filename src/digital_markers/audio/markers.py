"""Compute acoustic markers and transcripts from participant audio."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from digital_markers.context import MarkerContext
from digital_markers.data.audio import AudioRecording
from digital_markers.data.participant import ParticipantData
from digital_markers.results import MarkerResult

AUDIO_FEATURES = (
    "speech_rate",
    "articulation_rate",
    "pause_mean",
    "pause_sd",
    "pause_fraction",
    "pitch_sd",
    "intensity_sd",
    "hnr",
    "cpp",
    "jitter",
    "shimmer",
    "spectral_tilt",
    *(f"mfcc_{index}" for index in range(1, 14)),
)
SUMMARY_SUFFIXES = ("mean", "n_valid", "sd", "slope", "slope_span")
DATE_PATTERN = re.compile(r"(?<!\d)(20\d{2})[-_]?([01]\d)[-_]?([0-3]\d)(?!\d)")
WORD_PATTERN = re.compile(r"\b\w+\b", re.UNICODE)


def _finite(value: object) -> float:
    try:
        return float(value) if np.isfinite(value) else np.nan
    except (TypeError, ValueError):
        return np.nan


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


def _audio_samples(recording: AudioRecording, sample_rate: int = 16_000) -> np.ndarray:
    if recording.path is not None:
        from faster_whisper.audio import decode_audio

        return np.asarray(
            decode_audio(str(recording.path), sampling_rate=sample_rate), dtype=np.float32
        )

    raw_samples = np.asarray(recording.samples)
    if np.issubdtype(raw_samples.dtype, np.integer):
        limits = np.iinfo(raw_samples.dtype)
        if np.issubdtype(raw_samples.dtype, np.unsignedinteger):
            midpoint = (limits.max + 1) / 2
            samples = (raw_samples.astype(np.float32) - midpoint) / midpoint
        else:
            scale = max(abs(limits.min), limits.max)
            samples = raw_samples.astype(np.float32) / scale
    else:
        samples = raw_samples.astype(np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if recording.sample_rate_hz != sample_rate:
        from math import gcd

        divisor = gcd(recording.sample_rate_hz, sample_rate)
        from scipy.signal import resample_poly

        samples = resample_poly(
            samples,
            sample_rate // divisor,
            recording.sample_rate_hz // divisor,
        ).astype(np.float32)
    return samples


def _transcribe(
    source: str | np.ndarray,
    model: object,
    *,
    language: str,
    beam_size: int,
) -> dict[str, object]:
    segments_iter, info = model.transcribe(  # type: ignore[attr-defined]
        source,
        language=None if language == "auto" else language,
        task="transcribe",
        beam_size=beam_size,
        best_of=5,
        patience=1,
        temperature=(0.0, 0.2, 0.4, 0.6, 0.8),
        compression_ratio_threshold=2.4,
        log_prob_threshold=-1.0,
        no_speech_threshold=0.6,
        condition_on_previous_text=False,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 700, "speech_pad_ms": 250},
        hallucination_silence_threshold=2.0,
    )
    segments = list(segments_iter)
    segment_records: list[dict[str, object]] = []
    words: list[dict[str, object]] = []
    log_probabilities: list[float] = []
    for segment in segments:
        segment_records.append(
            {
                "start": float(segment.start),
                "end": float(segment.end),
                "text": segment.text.strip(),
            }
        )
        if np.isfinite(segment.avg_logprob):
            log_probabilities.append(float(segment.avg_logprob))
        for word in segment.words or []:
            if (
                word.word.strip()
                and word.start is not None
                and word.end is not None
                and word.end > word.start
            ):
                words.append(
                    {
                        "start": float(word.start),
                        "end": float(word.end),
                        "text": word.word,
                    }
                )
    return {
        "text": " ".join(str(segment["text"]) for segment in segment_records).strip(),
        "segments": segment_records,
        "words": words,
        "language": str(info.language),
        "language_probability": _finite(info.language_probability),
        "asr_avg_logprob": _finite(np.mean(log_probabilities)) if log_probabilities else np.nan,
    }


def _intervals_union(intervals: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted((start, end) for start, end in intervals if end > start):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _cpp_estimate(samples: np.ndarray, sample_rate: int = 16_000) -> float:
    hop = int(0.01 * sample_rate)
    window_size = int(0.04 * sample_rate)
    nfft = 2048
    if len(samples) < window_size:
        return np.nan
    max_amplitude = np.max(np.abs(samples)) + 1e-8
    quefrency = np.arange(nfft) / sample_rate
    baseline = (quefrency >= 0.001) & (quefrency <= 0.016)
    peak = (quefrency >= 0.0033) & (quefrency <= 0.016)
    baseline_quefrency = quefrency[baseline]
    centered_quefrency = baseline_quefrency - baseline_quefrency.mean()
    denominator = np.sum(centered_quefrency**2)
    window = np.hamming(window_size).astype(np.float32)
    starts = range(0, len(samples) - window_size + 1, hop)
    heights: list[float] = []
    for batch_start in range(0, len(starts), 256):
        batch_starts = list(starts[batch_start : batch_start + 256])
        frames = np.stack([samples[start : start + window_size] for start in batch_starts])
        good = np.sqrt(np.mean(frames * frames, axis=1)) >= 0.008 * max_amplitude
        if not np.any(good):
            continue
        spectra = np.fft.rfft(frames[good] * window, n=nfft, axis=1)
        cepstrum = np.fft.irfft(
            np.log(np.maximum(np.abs(spectra), 1e-10)), n=nfft, axis=1
        )
        baseline_cepstrum = cepstrum[:, baseline]
        slopes = (
            (baseline_cepstrum - baseline_cepstrum.mean(axis=1, keepdims=True))
            @ centered_quefrency
        ) / denominator
        intercepts = baseline_cepstrum.mean(axis=1) - slopes * baseline_quefrency.mean()
        residual = (
            cepstrum[:, peak]
            - slopes[:, None] * quefrency[peak]
            - intercepts[:, None]
        )
        heights.extend((np.max(residual, axis=1) * 20 / np.log(10)).tolist())
    return _finite(np.median(heights)) if heights else np.nan


def _audio_features(
    samples: np.ndarray, asr: dict[str, object]
) -> dict[str, float]:
    import librosa
    import parselmouth
    from parselmouth.praat import call

    sample_rate = 16_000
    result = dict.fromkeys(AUDIO_FEATURES, np.nan)
    if len(samples) < sample_rate // 2 or np.max(np.abs(samples)) <= 1e-6:
        return result

    segments = asr["segments"]
    words = asr["words"]
    assert isinstance(segments, list)
    assert isinstance(words, list)
    speech = _intervals_union(
        [(float(segment["start"]), float(segment["end"])) for segment in segments]
    )
    if not speech:
        return result
    span = max(speech[-1][1] - speech[0][0], 1e-6)
    timed_words = sorted(
        (float(word["start"]), float(word["end"]))
        for word in words
        if float(word["end"]) > float(word["start"])
    )
    gaps = [
        max(0.0, timed_words[index + 1][0] - timed_words[index][1])
        for index in range(len(timed_words) - 1)
    ]
    pauses = [gap for gap in gaps if gap >= 0.20]
    word_count = len(words) or len(WORD_PATTERN.findall(str(asr["text"])))
    result["speech_rate"] = _finite(60 * word_count / span) if word_count else np.nan
    word_duration = sum(end - start for start, end in timed_words)
    result["articulation_rate"] = (
        _finite(60 * len(timed_words) / word_duration) if word_duration > 0.1 else np.nan
    )
    result["pause_mean"] = (
        _finite(np.mean(pauses)) if pauses else (0.0 if len(timed_words) > 1 else np.nan)
    )
    result["pause_sd"] = _finite(np.std(pauses, ddof=1)) if len(pauses) > 1 else np.nan
    result["pause_fraction"] = (
        _finite(min(1.0, sum(pauses) / span)) if len(timed_words) > 1 else np.nan
    )

    sound = parselmouth.Sound(samples, sampling_frequency=sample_rate)
    pitch = sound.to_pitch(time_step=0.01, pitch_floor=65, pitch_ceiling=500)
    frequency = pitch.selected_array["frequency"]
    frequency = frequency[(frequency > 0) & np.isfinite(frequency)]
    if len(frequency) >= 30:
        result["pitch_sd"] = _finite(
            np.std(12 * np.log2(frequency / np.median(frequency)), ddof=1)
        )
    harmonicity = sound.to_harmonicity_cc(time_step=0.01, minimum_pitch=65)
    result["hnr"] = _finite(call(harmonicity, "Get mean", 0, 0))
    intensity = sound.to_intensity(time_step=0.01, minimum_pitch=65)
    intensity_times = intensity.xs()
    intensity_values = intensity.values[0]
    speech_mask = np.zeros(len(intensity_times), dtype=bool)
    for start, end in speech:
        speech_mask |= (intensity_times >= start) & (intensity_times <= end)
    valid_intensity = intensity_values[speech_mask & np.isfinite(intensity_values)]
    if len(valid_intensity) >= 30:
        result["intensity_sd"] = _finite(np.std(valid_intensity, ddof=1))
    clips = [
        samples[
            max(0, int(start * sample_rate)) : min(
                len(samples), int(min(end, start + 15) * sample_rate)
            )
        ]
        for start, end in speech[:30]
    ]
    joined = np.concatenate(clips) if clips else np.array([], dtype=np.float32)
    if len(joined) >= sample_rate:
        result["cpp"] = _cpp_estimate(joined, sample_rate)
    point_process = call(sound, "To PointProcess (periodic, cc)", 65, 500)
    result["jitter"] = _finite(
        call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    )
    result["shimmer"] = _finite(
        call([sound, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    )

    mfcc = librosa.feature.mfcc(y=samples, sr=sample_rate, n_mfcc=13)
    for index in range(13):
        result[f"mfcc_{index + 1}"] = _finite(np.mean(mfcc[index]))
    power_spectrum = np.abs(librosa.stft(samples, n_fft=1024)) ** 2
    frequencies = librosa.fft_frequencies(sr=sample_rate, n_fft=1024)
    band = (frequencies >= 150) & (frequencies <= 4000)
    mean_power = np.mean(power_spectrum[band], axis=1)
    result["spectral_tilt"] = _finite(
        np.polyfit(np.log(frequencies[band]), 10 * np.log10(mean_power + 1e-12), 1)[0]
    )
    return result


def _create_whisper_model(model_name: str, device: str) -> tuple[object, str]:
    import ctranslate2
    from faster_whisper import WhisperModel

    selected_device = (
        ("cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu")
        if device == "auto"
        else device
    )
    model = WhisperModel(
        model_name,
        device=selected_device,
        compute_type="float16" if selected_device == "cuda" else "int8",
    )
    return model, selected_device


def _analyze_recording(
    recording: AudioRecording,
    participant_id: str,
    model: object,
    *,
    language: str,
    beam_size: int,
) -> dict[str, object]:
    samples = _audio_samples(recording)
    source = str(recording.path) if recording.path is not None else samples
    asr = _transcribe(source, model, language=language, beam_size=beam_size)
    filename = recording.filename
    file_path = str(recording.path.resolve()) if recording.path is not None else filename
    word_count = len(WORD_PATTERN.findall(str(asr["text"])))
    return {
        "id": participant_id,
        "filename": filename,
        "file": file_path,
        "date": _date_from_filename(filename),
        "language": asr["language"],
        "word_count": word_count,
        "text": asr["text"],
        "segments": asr["segments"],
        "words": asr["words"],
        **_audio_features(samples, asr),
    }


def _aggregate_recordings(recordings: pd.DataFrame) -> pd.DataFrame:
    columns = ["id", "n_recordings", "informative_count"] + [
        f"{feature}_{suffix}" for feature in AUDIO_FEATURES for suffix in SUMMARY_SUFFIXES
    ]
    rows = []
    for participant_id, group in recordings.groupby("id", sort=True):
        row: dict[str, object] = {
            "id": participant_id,
            "n_recordings": len(group),
            "informative_count": int((group["word_count"] >= 8).sum()),
        }
        dated = group[group["date"].notna()]
        for feature in AUDIO_FEATURES:
            values = pd.to_numeric(group[feature], errors="coerce").dropna()
            daily = (
                dated.groupby("date")[feature].mean().dropna().sort_index()
                if len(dated)
                else pd.Series(dtype=float)
            )
            sample = (
                daily.to_numpy(dtype=float)
                if len(dated) == len(group)
                else values.to_numpy(dtype=float)
            )
            row[f"{feature}_mean"] = _finite(values.mean()) if len(values) else np.nan
            row[f"{feature}_n_valid"] = len(values)
            row[f"{feature}_sd"] = (
                _finite(np.std(sample, ddof=1)) if len(sample) >= 2 else np.nan
            )
            row[f"{feature}_slope"] = np.nan
            row[f"{feature}_slope_span"] = np.nan
            if len(daily) >= 2:
                days = (
                    pd.to_datetime(daily.index) - pd.to_datetime(daily.index[0])
                ).days.to_numpy()
                years = days / 365.25
                if np.ptp(years) > 0:
                    row[f"{feature}_slope"] = _finite(
                        np.polyfit(years, daily.to_numpy(dtype=float), 1)[0]
                    )
                    row[f"{feature}_slope_span"] = _finite(daily.iloc[-1] - daily.iloc[0])
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def compute_audio_markers(
    data: ParticipantData,
    *,
    language: str = "auto",
    model: str = "large-v3",
    device: str = "auto",
    beam_size: int = 5,
) -> MarkerResult:
    """Compute acoustic markers and transcripts from a participant's audio."""
    if not data.audio:
        raise ValueError("Missing required data for audio: audio")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be 'auto' or a non-empty language code")
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be 'auto', 'cpu', or 'cuda'")
    if beam_size < 1:
        raise ValueError("beam_size must be positive")

    whisper_model, selected_device = _create_whisper_model(model, device)
    recordings = pd.DataFrame(
        [
            _analyze_recording(
                recording,
                data.participant_id,
                whisper_model,
                language=language,
                beam_size=beam_size,
            )
            for recording in data.audio
        ]
    )
    for feature in AUDIO_FEATURES:
        if feature not in recordings:
            recordings[feature] = np.nan
    return MarkerResult(
        markers=_aggregate_recordings(recordings),
        details={"recordings": recordings},
        metadata={
            "marker": "audio",
            "participant_id": data.participant_id,
            "model": model,
            "device": selected_device,
            "language": language,
            "beam_size": beam_size,
        },
        context=MarkerContext(data),
    )


def write_audio_transcripts(
    result: MarkerResult,
    output_directory: str | Path,
    *,
    suffix: str | None = None,
) -> list[Path]:
    """Write transcripts using participant-prefixed, collision-resistant names."""
    if "recordings" not in result.details:
        raise ValueError("MarkerResult does not contain details['recordings']")
    recordings = result.details["recordings"]
    required = {"filename", "text"}
    if not required.issubset(recordings.columns):
        raise ValueError("details['recordings'] must contain filename and text columns")

    targets: list[tuple[Path, str]] = []
    used_names: set[str] = set()
    for row in recordings.itertuples(index=False):
        filename = str(row.filename)
        text = row.text
        if not filename or filename == "nan" or not isinstance(text, str):
            raise ValueError("each recording must have a filename and transcript text")
        stem = Path(filename).stem
        if suffix is not None:
            target_name = f"{stem}{suffix}.txt"
        else:
            participant_id = getattr(
                row, "id", result.metadata.get("participant_id", "")
            )
            file_path = getattr(row, "file", filename)
            digest = hashlib.sha1(str(Path(file_path).expanduser().resolve()).encode("utf-8"))
            target_name = f"{participant_id}_{stem}_{digest.hexdigest()[:10]}.txt"
        if target_name.casefold() in used_names:
            raise ValueError(f"Transcript output name collision: {target_name}")
        used_names.add(target_name.casefold())
        targets.append((Path(output_directory) / target_name, text))

    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for target, text in targets:
        target.write_text(text, encoding="utf-8")
        written.append(target)
    return written


__all__ = ["compute_audio_markers", "write_audio_transcripts"]
