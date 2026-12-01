"""Compute exertion markers from participant motion and optional heart-rate data."""

import numpy as np
import pandas as pd

from digital_markers.context import MarkerContext
from digital_markers.data.participant import ParticipantData
from digital_markers.data.validation import require_marker_columns
from digital_markers.preprocessing.wear import detect_nonwear
from digital_markers.requirements import MarkerRequirements
from digital_markers.results import MarkerResult

REQUIREMENTS = MarkerRequirements(
    required=("motion",),
    optional=("heart_rate",),
    required_columns=(
        "motion.timestamp",
        "motion.acceleration_x",
        "motion.acceleration_y",
        "motion.acceleration_z",
        "motion.rotation_rate_x",
        "motion.rotation_rate_y",
        "motion.rotation_rate_z",
        "heart_rate.timestamp",
        "heart_rate.heart_rate",
    ),
)

WINDOW_SECONDS = 30
HR_WEIGHT = 0.3
MOTION_WEIGHT = 0.7
ACC_WEIGHT = 0.95
MIN_HR = 35
MAX_HR = 220
MOTION_ROBUST_Z_MAX = 6.0
HR_ROBUST_Z_MAX = 4.0
MIN_MOTION_SAMPLES_PER_WINDOW = 5
MIN_HR_SAMPLES_PER_WINDOW = 1
MIN_HR_VALUES_FOR_MARKERS = 20
MOTION_SMOOTH_SECONDS = 5
HR_SMOOTH_SECONDS = 15
ACC_REF_P99 = 0.52268435
ROT_REF_P99 = 2.5661908
P99_TARGET = 0.99
MOTION_TAIL_K = 1.0
HR_NORMALIZATION_K = -np.log(1.0 - P99_TARGET)
HR_HIGH_MULTIPLIER = 3.0
HR_BIN_WIDTH = 0.1

MOTION_COLUMNS = (
    "acceleration_x",
    "acceleration_y",
    "acceleration_z",
    "rotation_rate_x",
    "rotation_rate_y",
    "rotation_rate_z",
)
MOTION_REQUIRED_COLUMNS = ("timestamp", *MOTION_COLUMNS)
HEART_RATE_REQUIRED_COLUMNS = ("timestamp", "heart_rate")

DAILY_FIELDS = (
    "daily_motion_exertion",
    "daily_hr_motion_personal_exertion",
    "daily_hr_motion_exertion",
    "daily_peak_hr",
    "resting_hr_bpm",
    "motion_exertion_hours",
    "hr_motion_personal_exertion_hours",
    "hr_motion_exertion_hours",
    "motion_wear_time",
    "hr_motion_personal_wear_time",
    "hr_motion_wear_time",
    "hr_motion_corr",
    "hr_motion_gain",
    "hr_residual_mean",
)
EXCLUDED_AGGREGATE_FIELDS = {
    "motion_wear_time",
    "hr_motion_personal_wear_time",
    "hr_motion_wear_time",
    "resting_hr_bpm",
}


def robust_zscore(values: pd.Series) -> pd.Series:
    """Compute a median-absolute-deviation robust z-score."""
    values = pd.Series(values, dtype=float)
    median = values.median(skipna=True)
    mad = np.nanmedian(np.abs(values - median))
    if pd.isna(mad) or mad == 0:
        return pd.Series(0.0, index=values.index)
    return 0.6745 * (values - median) / mad


def compute_motion_energy(motion: pd.DataFrame) -> pd.Series:
    """Compute acceleration magnitude plus half the rotation-rate magnitude."""
    acceleration = np.sqrt(
        motion["acceleration_x"] ** 2
        + motion["acceleration_y"] ** 2
        + motion["acceleration_z"] ** 2
    )
    rotation = np.sqrt(
        motion["rotation_rate_x"] ** 2
        + motion["rotation_rate_y"] ** 2
        + motion["rotation_rate_z"] ** 2
    )
    return acceleration + 0.5 * rotation


def clean_heart_rate(
    heart_rate: pd.DataFrame,
    *,
    min_hr: float = MIN_HR,
    max_hr: float = MAX_HR,
    robust_z_max: float = HR_ROBUST_Z_MAX,
) -> pd.DataFrame:
    """Remove implausible and participant-level robust HR outliers."""
    if "heart_rate" not in heart_rate.columns:
        return heart_rate

    cleaned = heart_rate.copy()
    values = pd.to_numeric(cleaned["heart_rate"], errors="coerce")
    values = values.mask((values < min_hr) | (values > max_hr))
    values = values.mask(robust_zscore(values).abs() > robust_z_max)
    cleaned["heart_rate"] = values
    return cleaned


def _smooth_signals(
    motion: pd.DataFrame,
    heart_rate: pd.DataFrame | None,
    *,
    use_short_smoothing: bool = True,
    motion_smooth_seconds: int = MOTION_SMOOTH_SECONDS,
    hr_smooth_seconds: int = HR_SMOOTH_SECONDS,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if not use_short_smoothing:
        return motion, heart_rate

    smoothed_motion = motion.copy().set_index("timestamp")
    for column in ("motion_energy", "acc_magnitude", "rot_magnitude"):
        if column in smoothed_motion:
            smoothed_motion[column] = smoothed_motion[column].rolling(
                f"{motion_smooth_seconds}s", min_periods=1
            ).median()
    smoothed_motion = smoothed_motion.reset_index()

    if heart_rate is None:
        return smoothed_motion, None

    smoothed_hr = heart_rate.copy().set_index("timestamp")
    smoothed_hr["heart_rate"] = smoothed_hr["heart_rate"].rolling(
        f"{hr_smooth_seconds}s", min_periods=1
    ).median()
    return smoothed_motion, smoothed_hr.reset_index()


def exertion_raw(
    window: pd.DataFrame,
    hr_mean: float | None = None,
    hr_std: float | None = None,
    *,
    min_motion_samples_per_window: int = MIN_MOTION_SAMPLES_PER_WINDOW,
    min_hr_samples_per_window: int = MIN_HR_SAMPLES_PER_WINDOW,
    hr_weight: float = HR_WEIGHT,
    motion_weight: float = MOTION_WEIGHT,
) -> tuple[float, float, float, float]:
    """Compute motion-only and combined exertion for one time window."""
    motion = np.nan
    heart_rate_component = np.nan

    if "motion_energy" in window:
        motion_values = window["motion_energy"].dropna()
        if len(motion_values) >= min_motion_samples_per_window:
            raw_motion = motion_values.mean()
            if np.isfinite(raw_motion):
                motion = float(np.tanh(raw_motion))
    elif set(MOTION_COLUMNS).issubset(window.columns):
        raw_motion = compute_motion_energy(window).mean()
        if np.isfinite(raw_motion):
            motion = float(np.tanh(raw_motion))

    if (
        "heart_rate" in window
        and window["heart_rate"].notna().any()
        and hr_mean is not None
        and hr_std is not None
        and hr_std > 0
    ):
        hr_values = window["heart_rate"].dropna()
        if len(hr_values) >= min_hr_samples_per_window:
            raw_hr = hr_values.mean()
            z_score = (raw_hr - hr_mean) / hr_std
            heart_rate_component = float((np.tanh(z_score) + 1.0) / 2.0)

    combined = np.nan
    if np.isfinite(heart_rate_component) and np.isfinite(motion):
        combined = hr_weight * heart_rate_component + motion_weight * motion
    return motion, combined, heart_rate_component, motion


def _summarize_daily_values(values: pd.Series, dates: pd.Series) -> dict[str, float]:
    numbers = values.to_numpy(dtype=float, na_value=np.nan)
    day_numbers = pd.to_datetime(dates).to_numpy(dtype="datetime64[D]")
    valid = np.isfinite(numbers) & ~np.isnat(day_numbers)
    numbers, day_numbers = numbers[valid], day_numbers[valid]
    result = {
        "mean": float(numbers.mean()) if len(numbers) else np.nan,
        "std": float(numbers.std(ddof=1)) if len(numbers) > 1 else np.nan,
        "ac1": np.nan,
        "slope": np.nan,
    }
    if len(numbers) < 2:
        return result

    order = np.argsort(day_numbers)
    numbers, day_numbers = numbers[order], day_numbers[order]
    elapsed_days = (day_numbers - day_numbers[0]).astype("timedelta64[D]").astype(float)
    if len(np.unique(elapsed_days)) > 1:
        result["slope"] = float(np.polyfit(elapsed_days, numbers, 1)[0])

    adjacent = np.flatnonzero(np.diff(elapsed_days) == 1)
    if (
        len(adjacent) >= 3
        and np.std(numbers[adjacent]) > 0
        and np.std(numbers[adjacent + 1]) > 0
    ):
        result["ac1"] = float(
            np.corrcoef(numbers[adjacent], numbers[adjacent + 1])[0, 1]
        )
    return result


def _resting_hr_from_histogram(
    values: pd.Series,
    *,
    min_hr: float,
    max_hr: float,
    min_values: int,
) -> float:
    if len(values) < min_values:
        return np.nan
    bins = np.arange(min_hr, max_hr + HR_BIN_WIDTH * 1.5, HR_BIN_WIDTH)
    histogram, edges = np.histogram(values.to_numpy(dtype=float), bins=bins)
    bin_index = int(np.searchsorted(np.cumsum(histogram), 0.05 * histogram.sum(), side="left"))
    return float(edges[min(bin_index, len(edges) - 2)] + HR_BIN_WIDTH / 2)


def _piecewise_p99_normalize(values: pd.Series, reference: float) -> pd.Series:
    ratio = values.clip(lower=0) / reference
    tail = P99_TARGET + (1.0 - P99_TARGET) * (
        1.0 - np.exp(-MOTION_TAIL_K * (ratio - 1.0))
    )
    return pd.Series(np.where(ratio <= 1.0, P99_TARGET * ratio, tail), index=values.index)


def compute_exertion_markers(
    data: ParticipantData,
    *,
    time_window: str | None = None,
    window_seconds: int = WINDOW_SECONDS,
    hr_weight: float = HR_WEIGHT,
    motion_weight: float = MOTION_WEIGHT,
    acc_weight: float = ACC_WEIGHT,
    min_hr: float = MIN_HR,
    max_hr: float = MAX_HR,
    motion_robust_z_max: float = MOTION_ROBUST_Z_MAX,
    hr_robust_z_max: float = HR_ROBUST_Z_MAX,
    min_motion_samples_per_window: int = MIN_MOTION_SAMPLES_PER_WINDOW,
    min_hr_samples_per_window: int = MIN_HR_SAMPLES_PER_WINDOW,
    min_hr_values_for_markers: int = MIN_HR_VALUES_FOR_MARKERS,
    filter_signals: bool = False,
    use_short_smoothing: bool | None = None,
    motion_smooth_seconds: int = MOTION_SMOOTH_SECONDS,
    hr_smooth_seconds: int = HR_SMOOTH_SECONDS,
) -> MarkerResult:
    """Compute normalized motion and heart-rate exertion markers."""
    if data.motion is None or data.motion.empty:
        raise ValueError("Missing required data for exertion: motion")
    for name, weight in (("hr_weight", hr_weight), ("motion_weight", motion_weight), ("acc_weight", acc_weight)):
        if not np.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if min_hr >= max_hr:
        raise ValueError("min_hr must be less than max_hr")

    motion = data.motion.copy()
    heart_rate = (
        data.heart_rate.copy()
        if data.heart_rate is not None and not data.heart_rate.empty
        else None
    )
    frames = {"motion": motion}
    if heart_rate is not None:
        frames["heart_rate"] = heart_rate
    require_marker_columns(
        frames,
        REQUIREMENTS.required_columns,
        optional_streams=REQUIREMENTS.optional,
    )

    for name, frame in frames.items():
        if not pd.api.types.is_datetime64_any_dtype(frame["timestamp"]):
            raise ValueError(f"{name}.timestamp must have a datetime dtype before calling exertion")
    for column in MOTION_COLUMNS:
        if not pd.api.types.is_numeric_dtype(motion[column]):
            raise ValueError(f"motion.{column} must have a numeric dtype before calling exertion")
    if heart_rate is not None and not pd.api.types.is_numeric_dtype(heart_rate["heart_rate"]):
        raise ValueError("heart_rate.heart_rate must have a numeric dtype before calling exertion")

    wear_mask = detect_nonwear(motion, rate=10, window_minutes=1)
    sorted_motion = motion.sort_values("timestamp", kind="stable")
    if not sorted_motion.index.equals(motion.index):
        # Match the reference A-level pipeline's mask alignment when sorting changes row order.
        sorted_wear = detect_nonwear(sorted_motion, rate=10, window_minutes=1)
        wear_mask = pd.Series(sorted_wear.to_numpy(), index=motion.index, name="wear")
    motion_wear = (
        pd.DataFrame({"timestamp": motion["timestamp"], "worn": wear_mask.to_numpy()})
        .dropna(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    motion = motion.loc[wear_mask.to_numpy(), MOTION_REQUIRED_COLUMNS].copy()
    motion = motion.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    motion["acc_magnitude"] = np.sqrt(
        motion[["acceleration_x", "acceleration_y", "acceleration_z"]]
        .pow(2)
        .sum(axis=1, min_count=3)
    )
    motion["rot_magnitude"] = np.sqrt(
        motion[["rotation_rate_x", "rotation_rate_y", "rotation_rate_z"]]
        .pow(2)
        .sum(axis=1, min_count=3)
    )

    if filter_signals:
        for column, z_max in (
            ("acc_magnitude", motion_robust_z_max),
            ("rot_magnitude", motion_robust_z_max),
        ):
            outliers = robust_zscore(motion[column]).abs() > z_max
            motion.loc[outliers, column] = np.nan

    if heart_rate is not None:
        heart_rate = heart_rate.loc[:, HEART_RATE_REQUIRED_COLUMNS].copy()
        heart_rate = (
            heart_rate.dropna(subset=["timestamp"])
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        if motion_wear.empty:
            heart_rate = heart_rate.iloc[0:0].copy()
        else:
            heart_rate = pd.merge_asof(
                heart_rate,
                motion_wear,
                on="timestamp",
                direction="nearest",
            )
            heart_rate = heart_rate.loc[heart_rate["worn"]].drop(columns="worn")
        heart_rate["heart_rate"] = pd.to_numeric(heart_rate["heart_rate"], errors="coerce")
        heart_rate.loc[
            ~heart_rate["heart_rate"].between(min_hr, max_hr), "heart_rate"
        ] = np.nan
        if filter_signals:
            hr_outliers = robust_zscore(heart_rate["heart_rate"]).abs() > hr_robust_z_max
            heart_rate.loc[hr_outliers, "heart_rate"] = np.nan
        valid_hr = heart_rate["heart_rate"].dropna()
    else:
        valid_hr = pd.Series(dtype=float)

    resting_hr = _resting_hr_from_histogram(
        valid_hr,
        min_hr=min_hr,
        max_hr=max_hr,
        min_values=min_hr_values_for_markers,
    )

    smoothing = filter_signals if use_short_smoothing is None else use_short_smoothing
    motion, heart_rate = _smooth_signals(
        motion,
        heart_rate,
        use_short_smoothing=smoothing,
        motion_smooth_seconds=motion_smooth_seconds,
        hr_smooth_seconds=hr_smooth_seconds,
    )

    frequency = time_window or f"{window_seconds}s"
    motion_windows = (
        motion.set_index("timestamp")
        .resample(frequency)
        .agg(
            acc_raw=("acc_magnitude", "mean"),
            acc_n=("acc_magnitude", "count"),
            rot_raw=("rot_magnitude", "mean"),
            rot_n=("rot_magnitude", "count"),
        )
    )
    motion_windows.loc[
        motion_windows["acc_n"] < min_motion_samples_per_window, "acc_raw"
    ] = np.nan
    motion_windows.loc[
        motion_windows["rot_n"] < min_motion_samples_per_window, "rot_raw"
    ] = np.nan
    incomplete_motion = motion_windows["acc_raw"].isna() | motion_windows["rot_raw"].isna()
    motion_windows.loc[incomplete_motion, ["acc_raw", "rot_raw"]] = np.nan

    if heart_rate is None:
        hr_windows = pd.DataFrame(
            columns=["hr_raw", "hr_n"],
            index=pd.DatetimeIndex([], name="timestamp"),
            dtype=float,
        )
    else:
        hr_windows = (
            heart_rate.set_index("timestamp")
            .resample(frequency)
            .agg(hr_raw=("heart_rate", "mean"), hr_n=("heart_rate", "count"))
        )
        hr_windows.loc[hr_windows["hr_n"] < min_hr_samples_per_window, "hr_raw"] = np.nan

    windowed = motion_windows.join(hr_windows, how="outer").sort_index()
    windowed = windowed.loc[windowed["acc_raw"].notna() | windowed["hr_raw"].notna()].copy()
    windowed["acc_norm"] = _piecewise_p99_normalize(windowed["acc_raw"], ACC_REF_P99)
    windowed["rot_norm"] = _piecewise_p99_normalize(windowed["rot_raw"], ROT_REF_P99)
    windowed["motion"] = (
        acc_weight * windowed["acc_norm"] + (1.0 - acc_weight) * windowed["rot_norm"]
    )

    valid_resting_hr = np.isfinite(resting_hr) and resting_hr > 0
    if valid_resting_hr:
        personal_ratio = (
            (windowed["hr_raw"] - resting_hr)
            / ((HR_HIGH_MULTIPLIER - 1.0) * resting_hr)
        ).clip(lower=0)
        windowed["hr_personal"] = 1.0 - np.exp(-HR_NORMALIZATION_K * personal_ratio)
        windowed.loc[windowed["hr_raw"].isna(), "hr_personal"] = np.nan
    else:
        windowed["hr_personal"] = np.nan

    absolute_ratio = ((windowed["hr_raw"] - min_hr) / (max_hr - min_hr)).clip(lower=0)
    windowed["hr_nonpersonal"] = 1.0 - np.exp(-HR_NORMALIZATION_K * absolute_ratio)
    windowed.loc[windowed["hr_raw"].isna(), "hr_nonpersonal"] = np.nan
    has_motion = windowed["motion"].notna()
    has_personal_hr = windowed["hr_personal"].notna()
    has_absolute_hr = windowed["hr_nonpersonal"].notna()
    windowed["motion_hr_personal"] = np.where(
        has_motion & has_personal_hr,
        motion_weight * windowed["motion"] + hr_weight * windowed["hr_personal"],
        np.nan,
    )
    windowed["motion_hr"] = np.where(
        has_motion & has_absolute_hr,
        motion_weight * windowed["motion"] + hr_weight * windowed["hr_nonpersonal"],
        np.nan,
    )
    windowed["exertion"] = windowed["motion_hr_personal"].where(
        windowed["motion_hr_personal"].notna(), windowed["motion"]
    )
    windowed["date"] = windowed.index.normalize()
    for column in ("motion", "motion_hr_personal", "motion_hr"):
        windowed[column] = windowed[column].where(np.isfinite(windowed[column]))

    rows = []
    for date, day in windowed.groupby("date"):
        motion_values = day["motion"].dropna()
        if motion_values.empty:
            continue
        personal_values = day["motion_hr_personal"].dropna()
        absolute_values = day["motion_hr"].dropna()
        paired = day[["motion", "hr_raw"]].dropna()
        correlation = gain = residual_mean = np.nan
        if (
            len(paired) >= 3
            and paired["motion"].std() > 1e-12
            and paired["hr_raw"].std() > 1e-12
        ):
            motion_values_paired = paired["motion"].to_numpy(dtype=float)
            hr_values_paired = paired["hr_raw"].to_numpy(dtype=float)
            correlation = float(np.corrcoef(motion_values_paired, hr_values_paired)[0, 1])
            gain, intercept = np.polyfit(motion_values_paired, hr_values_paired, 1)
            residuals = hr_values_paired - (gain * motion_values_paired + intercept)
            positive_residuals = residuals[residuals > 0]
            residual_mean = float(positive_residuals.mean()) if len(positive_residuals) else 0.0

        rows.append(
            {
                "date": date,
                "daily_motion_exertion": float(motion_values.mean()),
                "daily_hr_motion_personal_exertion": (
                    float(personal_values.mean()) if len(personal_values) else np.nan
                ),
                "daily_hr_motion_exertion": (
                    float(absolute_values.mean()) if len(absolute_values) else np.nan
                ),
                "daily_peak_hr": float(day["hr_raw"].max()) if day["hr_raw"].notna().any() else np.nan,
                "resting_hr_bpm": resting_hr,
                "motion_exertion_hours": float(motion_values.sum() * window_seconds / 3600),
                "hr_motion_personal_exertion_hours": float(
                    personal_values.sum() * window_seconds / 3600
                ),
                "hr_motion_exertion_hours": float(
                    absolute_values.sum() * window_seconds / 3600
                ),
                "motion_wear_time": int(len(motion_values) * window_seconds),
                "hr_motion_personal_wear_time": int(len(personal_values) * window_seconds),
                "hr_motion_wear_time": int(len(absolute_values) * window_seconds),
                "hr_motion_corr": correlation,
                "hr_motion_gain": float(gain) if np.isfinite(gain) else np.nan,
                "hr_residual_mean": residual_mean,
            }
        )

    daily = pd.DataFrame(rows, columns=("date", *DAILY_FIELDS))
    if daily.empty:
        daily = pd.DataFrame(columns=("date", *DAILY_FIELDS))
    summary = {
        "observed_days": len(daily),
        "resting_hr_bpm": resting_hr,
    }
    for field in DAILY_FIELDS:
        if field in EXCLUDED_AGGREGATE_FIELDS:
            continue
        stats = _summarize_daily_values(daily[field], daily["date"])
        for statistic, value in stats.items():
            summary[f"{statistic}_{field}"] = value

    markers = pd.DataFrame([summary])
    context = MarkerContext(data=data, derived={"exertion": windowed["exertion"].to_dict()})
    return MarkerResult(
        markers=markers,
        daily=daily,
        details={"windowed_exertion": windowed},
        metadata={"marker": "exertion"},
        context=context,
    )


__all__ = [
    "REQUIREMENTS",
    "clean_heart_rate",
    "compute_exertion_markers",
    "compute_motion_energy",
    "exertion_raw",
]
