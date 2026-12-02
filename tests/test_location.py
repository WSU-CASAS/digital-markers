import numpy as np
import pandas as pd
import pytest

from digital_markers import ParticipantData
from digital_markers.location import compute_location_markers
from digital_markers.location.staypoints import infer_staypoint_transitions


def _nighttime_location_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    location_times = pd.DatetimeIndex(
        [
            pd.Timestamp("2026-01-01 21:00"),
            pd.Timestamp("2026-01-01 21:19"),
            pd.Timestamp("2026-01-02 21:00"),
            pd.Timestamp("2026-01-02 21:19"),
        ]
    )
    location = pd.DataFrame(
        {
            "timestamp": location_times,
            "latitude": [46.72, 46.72, 46.72, 46.72],
            "longitude": [-117.18, -117.18, -117.18, -117.18],
        }
    )
    motion = pd.DataFrame(
        {
            "timestamp": pd.DatetimeIndex(
                [
                    *pd.date_range("2026-01-01 21:00", periods=20, freq="min"),
                    *pd.date_range("2026-01-02 21:00", periods=20, freq="min"),
                ]
            )
        }
    )
    return location, motion


def test_location_outputs_return_reference_tables_as_dataframes():
    location, motion = _nighttime_location_data()

    result = compute_location_markers(
        ParticipantData(
            participant_id="P001",
            location=location,
            motion=motion,
        )
    )

    assert len(result.markers) == 1
    assert result.markers.loc[0, "id"] == "P001"
    assert result.markers.loc[0, "num_valid_days"] == 2
    assert list(result.daily.columns[:13]) == [
        "date",
        "total_distance",
        "max_distance_from_home",
        "mean_distance_from_home",
        "observed_time",
        "away_time",
        "first_time",
        "last_time",
        "num_points",
        "span",
        "home_time",
        "time_at_home_ratio",
        "num_distinct_locations",
    ]
    assert result.daily["n_recorded"].tolist() == [20, 20]
    assert result.daily["num_points"].tolist() == [20, 20]
    assert result.daily["num_transitions"].tolist() == [0, 0]
    assert result.daily["staypoint_time_ratio"].tolist() == [1.0, 1.0]
    assert result.details["home_locations"].loc[0, "Home_Nights"] == 2
    assert result.details["staypoints"]["num_visits"].tolist() == [2]
    assert result.details["staypoints"]["total_duration"].tolist() == [2400.0]
    assert result.details["frequented_locations"]["frequented"].tolist() == [False]
    assert result.details["location_visits"]["visit_id"].tolist() == ["V000001", "V000002"]
    assert result.details["location_transitions"].empty
    assert np.isclose(result.markers.loc[0, "location_entropy"], 0.0)
    assert result.markers.loc[0, "num_transitions_total"] == 0
    assert result.markers.loc[0, "num_frequented_locations"] == 0


def test_staypoint_transitions_require_complete_minute_coverage():
    visits = pd.DataFrame(
        {
            "visit_id": ["V000001", "V000002", "V000003"],
            "start_time": pd.to_datetime(
                ["2026-01-01 10:00", "2026-01-01 10:20", "2026-01-01 12:10"]
            ),
            "end_time": pd.to_datetime(
                ["2026-01-01 10:10", "2026-01-01 10:30", "2026-01-01 12:20"]
            ),
            "latitude": [46.0, 46.01, 46.02],
            "longitude": [-117.0, -117.01, -117.02],
            "location_id": [0, 1, 2],
            "frequented_id": ["L000", "OTHER", "OTHER"],
        }
    )
    minute_states = pd.DataFrame(
        {
            "minute": pd.date_range("2026-01-01 10:00", "2026-01-01 12:19", freq="min"),
            "known": True,
        }
    )

    transitions = infer_staypoint_transitions(visits, minute_states)

    assert transitions["quality"].tolist() == ["covered", "uncertain"]
    assert transitions["observed_minutes"].tolist() == [10, 100]
    assert transitions["interval_minutes"].tolist() == [10, 100]


def test_location_requires_gps_stream():
    with pytest.raises(ValueError, match="Missing required data for location"):
        compute_location_markers(ParticipantData(participant_id="P001"))


def test_location_home_inference_handles_no_fix_without_silent_fallback():
    location = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-01-01 10:00"]),
            "latitude": [np.nan],
            "longitude": [np.nan],
        }
    )

    result = compute_location_markers(
        ParticipantData(participant_id="P001", location=location)
    )

    assert result.markers.empty
    assert result.daily.empty
    assert result.details["home_locations"].loc[0, "Home_Quality"] == "insufficient"
    assert "location_visits" in result.details
    assert "location_transitions" in result.details
