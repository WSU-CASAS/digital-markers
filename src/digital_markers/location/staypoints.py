"""Staypoint detection and location-state reconstruction."""

import numpy as np
import pandas as pd

from digital_markers.location.distance import haversine_distance

HOME_THRESHOLD_M = 100.0
MAX_SPEED_MPS = 50.0
LOCATION_RADIUS_M = 100.0
MIN_STAY_MINUTES = 10
MAX_GPS_AGE_HOURS = 16
MAX_HOME_GAP_HOURS = 16
MIN_FREQUENT_VISITS = 3
MIN_FREQUENT_DAYS = 3
MAX_TRANSITION_GAP_MINUTES = 60


def gps_distance(fixes: pd.DataFrame) -> pd.DataFrame:
    """Compute distances between successive valid fixes within the same day."""
    ordered = (
        fixes.sort_values("timestamp", kind="stable")
        .drop_duplicates("timestamp")
        .copy()
    )
    timestamps = ordered["timestamp"]
    elapsed = timestamps.diff().dt.total_seconds()
    distance = haversine_distance(
        ordered["latitude"].shift().to_numpy(dtype=float),
        ordered["longitude"].shift().to_numpy(dtype=float),
        ordered["latitude"].to_numpy(dtype=float),
        ordered["longitude"].to_numpy(dtype=float),
    )
    valid = (
        (timestamps.dt.normalize() == timestamps.shift().dt.normalize())
        & elapsed.gt(0)
        & (distance / elapsed <= MAX_SPEED_MPS)
    )
    ordered["step_dist"] = np.where(valid, distance, np.nan)
    ordered["date"] = timestamps.dt.date
    return ordered


def make_minute_locations(
    minutes: pd.DatetimeIndex,
    fixes: pd.DataFrame,
    home_latitude: float,
    home_longitude: float,
) -> pd.DataFrame:
    """Forward-fill GPS state within a day for at most 16 hours."""
    columns = ["minute", "date", "latitude", "longitude", "known", "away", "dist_from_home"]
    if minutes.empty:
        return pd.DataFrame(columns=columns)

    minute_rows = pd.DataFrame({"minute": minutes.sort_values()})
    minute_rows["date"] = minute_rows["minute"].dt.date
    fix_rows = fixes[["timestamp", "latitude", "longitude"]].copy()
    fix_rows["minute"] = fix_rows["timestamp"].dt.floor("min")
    fix_rows = (
        fix_rows.sort_values("timestamp", kind="stable")
        .drop_duplicates("minute", keep="last")
    )
    fix_rows["date"] = fix_rows["minute"].dt.date
    states = pd.merge_asof(
        minute_rows.sort_values("minute"),
        fix_rows[["minute", "date", "latitude", "longitude"]]
        .rename(columns={"minute": "fix_minute"})
        .sort_values("fix_minute"),
        left_on="minute",
        right_on="fix_minute",
        by="date",
        direction="backward",
        tolerance=pd.Timedelta(hours=MAX_GPS_AGE_HOURS),
    )
    states["known"] = states["latitude"].notna() & states["longitude"].notna()
    states["dist_from_home"] = haversine_distance(
        states["latitude"].to_numpy(dtype=float),
        states["longitude"].to_numpy(dtype=float),
        home_latitude,
        home_longitude,
    )
    states["away"] = states["known"] & states["dist_from_home"].gt(HOME_THRESHOLD_M)
    return states.drop(columns=["fix_minute"])


def infer_bracketed_home_minutes(states: pd.DataFrame) -> dict[object, int]:
    """Count gaps of up to 16 hours bracketed by known home states."""
    if len(states) < 2:
        return {}
    timestamps = states["minute"].to_numpy(dtype="datetime64[m]")
    gap_minutes = np.diff(timestamps).astype("timedelta64[m]").astype(np.int64) - 1
    gap_indices = np.flatnonzero(
        (gap_minutes > 0) & (gap_minutes <= MAX_HOME_GAP_HOURS * 60)
    )
    if not len(gap_indices):
        return {}
    known_home = states["known"].to_numpy() & ~states["away"].to_numpy()
    eligible = gap_indices[known_home[gap_indices] & known_home[gap_indices + 1]]
    daily: dict[object, int] = {}
    for index in eligible:
        start = timestamps[index] + np.timedelta64(1, "m")
        stop = timestamps[index + 1]
        while start < stop:
            day = start.astype("datetime64[D]")
            end = min(stop, (day + np.timedelta64(1, "D")).astype("datetime64[m]"))
            date = pd.Timestamp(day).date()
            daily[date] = daily.get(date, 0) + int((end - start) / np.timedelta64(1, "m"))
            start = end
    return daily


def _staypoint_segments(
    latitude: np.ndarray,
    longitude: np.ndarray,
    timestamps_ns: np.ndarray,
    dates: np.ndarray,
    radius_m: float,
    minimum_minutes: int,
) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    begin = 0
    for index in range(1, len(latitude) + 1):
        split = index == len(latitude)
        if not split:
            split = (
                dates[index] != dates[index - 1]
                or timestamps_ns[index] - timestamps_ns[index - 1] != 60_000_000_000
            )
        if not split:
            distance = haversine_distance(
                latitude[begin], longitude[begin], latitude[index], longitude[index]
            )
            split = distance > radius_m
        if split:
            if index - begin >= minimum_minutes:
                segments.append((begin, index))
            begin = index
    return segments


def make_staypoints(states: pd.DataFrame) -> pd.DataFrame:
    """Extract contiguous stays lasting at least ten minutes."""
    columns = ["latitude", "longitude", "duration", "start_time", "end_time"]
    known = states.loc[states["known"], ["minute", "latitude", "longitude", "date"]]
    if known.empty:
        return pd.DataFrame(columns=columns)
    known = known.reset_index(drop=True)
    latitude = known["latitude"].to_numpy(dtype=float)
    longitude = known["longitude"].to_numpy(dtype=float)
    minutes = known["minute"].to_numpy()
    segments = _staypoint_segments(
        latitude,
        longitude,
        minutes.astype("datetime64[ns]").astype(np.int64),
        minutes.astype("datetime64[D]").astype(np.int64),
        LOCATION_RADIUS_M,
        MIN_STAY_MINUTES,
    )
    rows = [
        (
            float(np.median(latitude[start:end])),
            float(np.median(longitude[start:end])),
            float((end - start) * 60),
            minutes[start],
            minutes[end - 1] + np.timedelta64(1, "m"),
        )
        for start, end in segments
    ]
    return pd.DataFrame(rows, columns=columns)


def cluster_staypoints(
    staypoints: pd.DataFrame, merge_radius_m: float = LOCATION_RADIUS_M
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cluster stays with the original first-matching-center update rule."""
    summary_columns = [
        "location_id",
        "latitude",
        "longitude",
        "num_visits",
        "total_duration",
        "mean_visit_duration",
        "std_visit_duration",
    ]
    if staypoints.empty:
        return (
            pd.DataFrame(columns=summary_columns),
            staypoints.assign(location_id=pd.Series(dtype="int64")),
        )

    center_latitudes: list[float] = []
    center_longitudes: list[float] = []
    member_latitudes: list[list[float]] = []
    member_longitudes: list[list[float]] = []
    member_durations: list[list[float]] = []
    location_ids: list[int] = []
    for latitude, longitude, duration in zip(
        staypoints["latitude"].to_numpy(dtype=float),
        staypoints["longitude"].to_numpy(dtype=float),
        staypoints["duration"].to_numpy(dtype=float),
    ):
        if center_latitudes:
            distances = haversine_distance(
                np.asarray(center_latitudes),
                np.asarray(center_longitudes),
                latitude,
                longitude,
            )
            matches = np.flatnonzero(distances <= merge_radius_m)
        else:
            matches = np.empty(0, dtype=int)
        if len(matches):
            location_id = int(matches[0])
            member_latitudes[location_id].append(latitude)
            member_longitudes[location_id].append(longitude)
            member_durations[location_id].append(duration)
            center_latitudes[location_id] = float(np.median(member_latitudes[location_id]))
            center_longitudes[location_id] = float(np.median(member_longitudes[location_id]))
        else:
            location_id = len(center_latitudes)
            center_latitudes.append(float(latitude))
            center_longitudes.append(float(longitude))
            member_latitudes.append([latitude])
            member_longitudes.append([longitude])
            member_durations.append([duration])
        location_ids.append(location_id)

    labeled = staypoints.copy()
    labeled["location_id"] = location_ids
    rows = []
    for location_id, durations in enumerate(member_durations):
        values = np.asarray(durations, dtype=float)
        rows.append(
            {
                "location_id": location_id,
                "latitude": center_latitudes[location_id],
                "longitude": center_longitudes[location_id],
                "num_visits": len(values),
                "total_duration": float(values.sum()),
                "mean_visit_duration": float(values.mean()),
                "std_visit_duration": float(values.std(ddof=0)),
            }
        )
    return pd.DataFrame(rows, columns=summary_columns), labeled


def label_frequented_locations(
    staypoint_summary: pd.DataFrame,
    visits: pd.DataFrame,
    home_latitude: float,
    home_longitude: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mark recurring place clusters and assign deterministic run-local IDs."""
    summary = staypoint_summary.copy()
    labeled_visits = visits.copy()
    summary["distinct_visit_days"] = 0
    summary["frequented"] = False
    summary["is_home"] = False
    summary["frequented_id"] = "OTHER"
    if summary.empty:
        labeled_visits["frequented_id"] = pd.Series(dtype=str)
        labeled_visits["frequented"] = pd.Series(dtype=bool)
        labeled_visits["is_home"] = pd.Series(dtype=bool)
        return summary, labeled_visits

    visit_days = (
        labeled_visits.assign(day=pd.to_datetime(labeled_visits["start_time"]).dt.date)
        .groupby("location_id")["day"]
        .nunique()
    )
    summary["distinct_visit_days"] = (
        summary["location_id"].map(visit_days).fillna(0).astype(int)
    )
    summary["frequented"] = (
        (summary["num_visits"] >= MIN_FREQUENT_VISITS)
        & (summary["distinct_visit_days"] >= MIN_FREQUENT_DAYS)
    )
    home_distances = haversine_distance(
        summary["latitude"].to_numpy(dtype=float),
        summary["longitude"].to_numpy(dtype=float),
        home_latitude,
        home_longitude,
    )
    eligible_home = np.flatnonzero(
        np.isfinite(home_distances) & (home_distances <= HOME_THRESHOLD_M)
    )
    if len(eligible_home):
        home_index = int(eligible_home[np.argmin(home_distances[eligible_home])])
        summary.loc[home_index, "is_home"] = True
        summary.loc[home_index, "frequented_id"] = "L000"

    other_frequented = summary.loc[summary["frequented"] & ~summary["is_home"]].sort_values(
        ["latitude", "longitude", "location_id"]
    )
    for location_number, index in enumerate(other_frequented.index, start=1):
        summary.loc[index, "frequented_id"] = f"L{location_number:03d}"
    for column in ("frequented_id", "frequented", "is_home"):
        labeled_visits[column] = labeled_visits["location_id"].map(
            summary.set_index("location_id")[column]
        )
    labeled_visits.insert(
        0,
        "visit_id",
        [f"V{visit_number:06d}" for visit_number in range(1, len(labeled_visits) + 1)],
    )
    return summary, labeled_visits


TRANSITION_COLUMNS = (
    "transition_id",
    "from_visit_id",
    "to_visit_id",
    "start_time",
    "end_time",
    "duration_seconds",
    "distance_m",
    "from_location_id",
    "to_location_id",
    "from_frequented_id",
    "to_frequented_id",
    "observed_minutes",
    "interval_minutes",
    "observed_fraction",
    "known_fraction",
    "quality",
)


def infer_staypoint_transitions(
    visits: pd.DataFrame,
    minute_states: pd.DataFrame,
) -> pd.DataFrame:
    """Link consecutive staypoints and classify transitions by minute coverage."""
    if len(visits) < 2:
        return pd.DataFrame(columns=TRANSITION_COLUMNS)
    ordered_visits = visits.sort_values("start_time", kind="stable").reset_index(drop=True)
    ordered_minutes = minute_states.sort_values("minute").copy()
    minute_values = ordered_minutes["minute"].to_numpy(dtype="datetime64[ns]").astype("int64")
    known_values = ordered_minutes["known"].to_numpy(dtype="int64")
    cumulative_known = np.r_[0, np.cumsum(known_values)]
    rows = []
    for index in range(len(ordered_visits) - 1):
        source = ordered_visits.iloc[index]
        target = ordered_visits.iloc[index + 1]
        if source["location_id"] == target["location_id"]:
            continue
        start = pd.Timestamp(source["end_time"])
        end = pd.Timestamp(target["start_time"])
        duration = (end - start).total_seconds()
        if duration < 0:
            continue
        lower = int(np.searchsorted(minute_values, start.value, side="left"))
        upper = int(np.searchsorted(minute_values, end.value, side="left"))
        observed_minutes = upper - lower
        known_minutes = int(cumulative_known[upper] - cumulative_known[lower])
        interval_minutes = max(0, int(duration // 60))
        observed_fraction = (
            min(observed_minutes, interval_minutes) / interval_minutes
            if interval_minutes
            else np.nan
        )
        known_fraction = known_minutes / interval_minutes if interval_minutes else np.nan
        distance = float(
            haversine_distance(
                source["latitude"],
                source["longitude"],
                target["latitude"],
                target["longitude"],
            )
        )
        quality = (
            "covered"
            if (
                duration <= MAX_TRANSITION_GAP_MINUTES * 60
                and interval_minutes > 0
                and observed_minutes >= interval_minutes
                and known_minutes == observed_minutes
            )
            else "uncertain"
        )
        rows.append(
            {
                "transition_id": f"T{len(rows) + 1:06d}",
                "from_visit_id": source["visit_id"],
                "to_visit_id": target["visit_id"],
                "start_time": start,
                "end_time": end,
                "duration_seconds": duration,
                "distance_m": distance,
                "from_location_id": int(source["location_id"]),
                "to_location_id": int(target["location_id"]),
                "from_frequented_id": source["frequented_id"],
                "to_frequented_id": target["frequented_id"],
                "observed_minutes": observed_minutes,
                "interval_minutes": interval_minutes,
                "observed_fraction": observed_fraction,
                "known_fraction": known_fraction,
                "quality": quality,
            }
        )
    return pd.DataFrame(rows, columns=TRANSITION_COLUMNS)
