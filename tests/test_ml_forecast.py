from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pytest

from kpower_forecast import __version__
from kpower_forecast.ml import (
    FORECAST_CONTRACT_VERSION,
    ForecastAlignmentError,
    KPowerMLForecast,
    MLBackendType,
    MLForecastType,
)
from kpower_forecast.ml import forecast as forecast_module
from kpower_forecast.ml.dependencies import (
    MissingMLDependencyError,
    ensure_optional_dependencies,
)
from kpower_forecast.ml.forecast import (
    HISTORY_POLICY_VERSION,
    SANITIZED_CONFORMAL_STATE_VERSION,
    _selection_settings,
    bridge_short_target_gaps,
)
from kpower_forecast.ml.storage import MLModelManifest, MLModelStorage
from kpower_forecast.weather_client import WEATHER_ACCUMULATION_UNITS, WeatherConfig


def test_ml_constructor_preserves_legacy_positional_argument_order(tmp_path) -> None:
    forecast = KPowerMLForecast(
        "legacy-positional",
        46.0,
        14.0,
        str(tmp_path),
        60,
        MLForecastType.CONSUMPTION,
        MLBackendType.NEURALFORECAST,
    )

    assert forecast.config.forecast_type == MLForecastType.CONSUMPTION
    assert forecast.config.backend == MLBackendType.NEURALFORECAST
    assert forecast.config.timezone == "UTC"
    assert forecast.config.preserve_gaps is False


def test_ml_training_persists_full_gapped_history_for_baseline(
    monkeypatch, tmp_path
) -> None:
    forecast = KPowerMLForecast(
        model_id="gapped-baseline",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
        preserve_gaps=True,
    )
    history = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC"),
            "y": [1.0, 1.1, 1.2, 1.3, 1.4, float("nan"), 2.0, 2.1, 2.2, 2.3],
        }
    )
    weather = pd.DataFrame(
        {
            "ds": history["ds"],
            "temperature_2m": [10.0] * len(history),
        }
    )

    class RecordingBackend:
        fitted_lengths: list[int] = []

        def fit(self, history, features, calibration) -> None:
            self.fitted_lengths.append(len(history))

        def predict(self, features, horizon):
            return pd.DataFrame({"yhat": [1.0] * horizon})

        def feature_schema(self):
            return []

        def save(self, artifact_dir):
            return {}

    backend = RecordingBackend()
    forecast.backend = cast(Any, backend)
    monkeypatch.setattr(
        forecast.weather_client, "fetch_historical", lambda start, end, **_: weather
    )
    monkeypatch.setattr(
        forecast.weather_client,
        "resample_weather",
        lambda frame, interval_minutes: cast(pd.DataFrame, frame),
    )

    forecast.train(history, force=True)

    stored = forecast.storage.load_training_frame()
    assert stored is not None
    assert len(stored) == len(history)
    assert stored["y"].isna().sum() == 1
    assert backend.fitted_lengths[-1] == 9


def test_gap_safe_split_uses_all_observations_and_contiguous_calibration(
    tmp_path,
) -> None:
    forecast = KPowerMLForecast(
        model_id="gap-safe-split",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
        preserve_gaps=True,
    )
    prepared = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=20, freq="h", tz="UTC"),
            "y": [1.0] * 8 + [float("nan")] * 3 + [2.0] * 9,
        }
    )
    features = prepared[["ds"]].copy()

    observed, _, train, calibration = forecast._gap_safe_training_split(
        prepared, features
    )

    assert len(observed) == 17
    assert observed["ds"].iloc[0] == prepared["ds"].iloc[0]
    assert observed["ds"].iloc[-1] == prepared["ds"].iloc[-1]
    assert calibration["ds"].diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert train["ds"].iloc[-1] + pd.Timedelta(hours=1) == calibration["ds"].iloc[0]


def test_gap_safe_split_preserves_structural_training_tail(tmp_path) -> None:
    forecast = KPowerMLForecast(
        model_id="structural-tail",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=15,
        forecast_type=MLForecastType.CONSUMPTION,
        preserve_gaps=True,
    )
    prepared = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=1121, freq="15min", tz="UTC"),
            "y": [1.0] * 1000 + [float("nan")] + [2.0] * 120,
        }
    )
    features = prepared[["ds"]].copy()

    observed, _, train, calibration = forecast._gap_safe_training_split(
        prepared, features
    )

    assert len(observed) == 1120
    assert len(calibration) == 23
    recent_training = train.loc[train["ds"] > prepared["ds"].iloc[1000]]
    assert len(recent_training) == 97
    assert train["ds"].iloc[-1] + pd.Timedelta(minutes=15) == calibration["ds"].iloc[0]


def test_ml_forecast_train_predict_with_neuralforecast_backend(
    monkeypatch, tmp_path
) -> None:
    forecast = KPowerMLForecast(
        model_id="ml-consumption",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )
    history = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC"),
            "y": [1.0, 1.1, 1.2, 1.0, 0.9, 1.0, 1.1, 1.2],
        }
    )
    weather = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC"),
            "temperature_2m": [10.0] * 48,
            "cloud_cover": [20.0] * 48,
            "shortwave_radiation": [0.0] * 48,
            "snow_depth": [0.0] * 48,
            "snowfall": [0.0] * 48,
        }
    )

    monkeypatch.setattr(
        forecast.weather_client, "fetch_historical", lambda start, end, **_: weather
    )
    monkeypatch.setattr(
        forecast.weather_client,
        "fetch_forecast",
        lambda days, past_days=0: weather,
    )
    monkeypatch.setattr(
        forecast.weather_client,
        "resample_weather",
        lambda frame, interval_minutes: cast(pd.DataFrame, frame),
    )

    forecast.train(history, force=True)
    origin = datetime(2024, 1, 1, 8, tzinfo=timezone.utc)
    result = forecast.predict(days=1, origin=origin)

    assert len(result) == 24
    assert {"yhat", "yhat_lower_50", "yhat_upper_90"}.issubset(result.columns)
    manifest = forecast.storage.load_manifest()
    assert manifest is not None
    assert manifest.contract_version == FORECAST_CONTRACT_VERSION
    assert manifest.package_version == __version__
    assert (
        manifest.metadata["sanitized_conformal_state_version"]
        == SANITIZED_CONFORMAL_STATE_VERSION
    )
    assert manifest.metadata["preserve_gaps"] is False
    assert forecast.training_end == datetime(2024, 1, 1, 7, tzinfo=timezone.utc)

    restored = KPowerMLForecast(
        model_id="ml-consumption",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )
    monkeypatch.setattr(
        restored.weather_client,
        "fetch_forecast",
        lambda days, past_days=0: weather,
    )
    monkeypatch.setattr(
        restored.weather_client,
        "resample_weather",
        lambda frame, interval_minutes: cast(pd.DataFrame, frame),
    )

    restored_result = restored.predict(days=1, origin=origin)
    baseline_result = restored.predict_baseline(
        days=1,
        origin=datetime(2024, 1, 1, 8, tzinfo=timezone.utc),
    )

    assert len(restored_result) == 24
    assert {"yhat", "yhat_lower_50", "yhat_upper_90"}.issubset(restored_result.columns)
    assert len(baseline_result) == 24
    assert baseline_result["ds"].iloc[0] == pd.Timestamp("2024-01-01T08:00:00Z")


def test_ml_forecast_calibrates_against_sanitized_predictions(
    monkeypatch, tmp_path
) -> None:
    forecast = KPowerMLForecast(
        model_id="sanitized-calibration",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )

    class NegativeCalibrationBackend:
        def fit(
            self,
            history: pd.DataFrame,
            features: pd.DataFrame,
            calibration: pd.DataFrame,
        ) -> None:
            return None

        def predict(self, future_features: pd.DataFrame, horizon: int) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    "ds": future_features["ds"].iloc[:horizon],
                    "yhat": [-1.0] * horizon,
                }
            )

        def save(self, path: Path) -> dict[str, str]:
            return {}

        def feature_schema(self) -> list[str]:
            return []

    forecast.backend = cast(Any, NegativeCalibrationBackend())
    history = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC"),
            "y": [1.0] * 8,
        }
    )
    weather = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC"),
            "temperature_2m": [10.0] * 8,
        }
    )
    monkeypatch.setattr(
        forecast.weather_client, "fetch_historical", lambda start, end, **_: weather
    )

    forecast.train(history, force=True)

    # Sanitized forecasts are 0 against actuals of 1: every residual is 1.
    assert set(forecast.conformal.global_bands.values()) == {(1.0, 1.0)}


def test_ml_forecast_aligns_backend_grid_and_slices_explicit_origin(
    monkeypatch, tmp_path
) -> None:
    forecast = KPowerMLForecast(
        model_id="aligned-consumption",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=15,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )
    forecast._training_end = pd.Timestamp("2026-08-12T08:30:00Z")
    observed: dict[str, object] = {}

    class RecordingBackend:
        def predict(self, future_features: pd.DataFrame, horizon: int) -> pd.DataFrame:
            observed["first"] = future_features["ds"].iloc[0]
            observed["last"] = future_features["ds"].iloc[-1]
            observed["horizon"] = horizon
            points = [0.25] * horizon
            points[5] = -0.01
            return pd.DataFrame({"ds": future_features["ds"], "yhat": points})

        def fit(
            self,
            history: pd.DataFrame,
            features: pd.DataFrame,
            calibration: pd.DataFrame,
        ) -> None:
            return None

        def save(self, path: Path) -> dict[str, str]:
            return {}

        def load(self, path: Path) -> None:
            return None

        def feature_schema(self) -> list[str]:
            return []

    forecast.backend = cast(Any, RecordingBackend())
    weather = pd.DataFrame(
        {
            "ds": pd.date_range("2026-08-12T00:00:00Z", periods=288, freq="15min"),
            "temperature_2m": [20.0] * 288,
        }
    )
    monkeypatch.setattr(
        forecast.weather_client,
        "fetch_forecast",
        lambda days, past_days=0: weather,
    )
    monkeypatch.setattr(
        forecast.weather_client,
        "resample_weather",
        lambda frame, interval_minutes: cast(pd.DataFrame, frame),
    )

    result = forecast.predict(
        days=1,
        origin=datetime(2026, 8, 12, 10, 0, tzinfo=timezone.utc),
    )

    assert observed == {
        "first": pd.Timestamp("2026-08-12T08:45:00Z"),
        "last": pd.Timestamp("2026-08-13T09:45:00Z"),
        "horizon": 101,
    }
    assert len(result) == 96
    assert result["yhat"].iloc[0] == 0.0
    assert result["ds"].iloc[0] == pd.Timestamp("2026-08-12T10:00:00Z")
    assert result["ds"].iloc[-1] == pd.Timestamp("2026-08-13T09:45:00Z")


@pytest.mark.parametrize(
    "forecast_type",
    [MLForecastType.CONSUMPTION, MLForecastType.HVAC],
)
def test_ml_forecast_clips_negative_energy_points(
    forecast_type: MLForecastType, tmp_path
) -> None:
    forecast = KPowerMLForecast(
        model_id=f"negative-{forecast_type.value}",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        forecast_type=forecast_type,
        backend=MLBackendType.NEURALFORECAST,
    )
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2026-08-19T14:15:00Z", periods=3, freq="15min"),
            "yhat": [0.2, -0.01, 0.3],
        }
    )

    result = forecast._sanitize_point_forecast(frame)

    assert result["yhat"].tolist() == [0.2, 0.0, 0.3]


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_ml_forecast_rejects_non_finite_energy_points(
    bad_value: float, tmp_path
) -> None:
    forecast = KPowerMLForecast(
        model_id="non-finite-consumption",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )
    frame = pd.DataFrame(
        {
            "ds": [pd.Timestamp("2026-08-19T14:30:00Z")],
            "yhat": [bad_value],
        }
    )

    with pytest.raises(ForecastAlignmentError) as exc_info:
        forecast._sanitize_point_forecast(frame)

    message = str(exc_info.value)
    assert "index=0" in message
    assert "2026-08-19T14:30:00+00:00" in message
    assert repr(bad_value) in message


def test_ml_forecast_preserves_positive_energy_points(tmp_path) -> None:
    forecast = KPowerMLForecast(
        model_id="positive-solar",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        forecast_type=MLForecastType.SOLAR,
        backend=MLBackendType.NEURALFORECAST,
    )
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2026-08-19T14:15:00Z", periods=3, freq="15min"),
            "yhat": [0.0, 0.2, 0.3],
        }
    )

    result = forecast._sanitize_point_forecast(frame)

    assert result["yhat"].tolist() == [0.0, 0.2, 0.3]


@pytest.mark.parametrize(
    ("now", "past_days"),
    [
        # The grid starts yesterday: one elapsed day comes with the forecast.
        (pd.Timestamp("2026-12-24 12:07", tz="UTC"), 1),
        # In a day's last slot the current slot is tomorrow 00:00, so the grid
        # starts at today 00:00 UTC, which today's forecast already holds.
        (pd.Timestamp("2026-12-24 23:50", tz="UTC"), 0),
    ],
)
def test_ml_forecast_defaults_to_current_slot_and_loads_elapsed_weather(
    monkeypatch, tmp_path, now: pd.Timestamp, past_days: int
) -> None:
    monkeypatch.setattr(forecast_module, "_utc_now", lambda: now)
    interval_minutes = 15
    current_start = now.ceil(f"{interval_minutes}min")
    model_start = current_start - pd.Timedelta(days=1)
    forecast = KPowerMLForecast(
        model_id="current-consumption",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=interval_minutes,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )
    forecast._training_end = model_start - pd.Timedelta(minutes=interval_minutes)
    observed: dict[str, object] = {}

    class RecordingBackend:
        def predict(self, future_features: pd.DataFrame, horizon: int) -> pd.DataFrame:
            observed["first"] = future_features["ds"].iloc[0]
            observed["horizon"] = horizon
            return pd.DataFrame({"ds": future_features["ds"], "yhat": [0.2] * horizon})

    forecast.backend = cast(Any, RecordingBackend())
    future_weather = pd.DataFrame(
        {
            "ds": pd.date_range(
                model_start,
                current_start + pd.Timedelta(days=2),
                freq=f"{interval_minutes}min",
            ),
            "temperature_2m": 20.0,
        }
    )
    historical_calls: list[tuple[object, object]] = []
    forecast_calls: list[tuple[int, int]] = []

    def fetch_historical(start: object, end: object, **_: object) -> pd.DataFrame:
        historical_calls.append((start, end))
        raise AssertionError("recent elapsed weather must not use the archive API")

    def fetch_forecast(days: int, past_days: int = 0) -> pd.DataFrame:
        forecast_calls.append((days, past_days))
        return future_weather

    monkeypatch.setattr(forecast.weather_client, "fetch_historical", fetch_historical)
    monkeypatch.setattr(forecast.weather_client, "fetch_forecast", fetch_forecast)
    monkeypatch.setattr(
        forecast.weather_client,
        "resample_weather",
        lambda frame, requested_interval: cast(pd.DataFrame, frame),
    )

    result = forecast.predict(days=1)

    assert not historical_calls
    assert forecast_calls == [(2, past_days)]
    assert observed == {"first": model_start, "horizon": 192}
    assert result["ds"].iloc[0] == current_start
    assert result["ds"].iloc[-1] == current_start + pd.Timedelta(hours=23, minutes=45)


def test_ml_forecast_caps_recent_weather_to_configured_one_day(
    monkeypatch, tmp_path
) -> None:
    current_start = pd.Timestamp.now(tz="UTC").ceil("15min")
    model_start = current_start - pd.Timedelta(days=3)
    forecast = KPowerMLForecast(
        model_id="bounded-recent-weather",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=15,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )
    assert forecast.weather_client.config.recent_forecast_past_days == 1
    recent_start = current_start.floor("D") - pd.Timedelta(days=1)
    archive = pd.DataFrame(
        {
            "ds": pd.date_range(
                model_start,
                recent_start - pd.Timedelta(minutes=15),
                freq="15min",
            ),
            "temperature_2m": 20.0,
        }
    )
    recent = pd.DataFrame(
        {
            "ds": pd.date_range(
                recent_start, current_start + pd.Timedelta(days=1), freq="15min"
            ),
            "temperature_2m": 20.0,
        }
    )
    forecast_calls: list[tuple[int, int]] = []
    archive_calls: list[tuple[object, object]] = []

    def fetch_forecast(days: int, past_days: int = 0) -> pd.DataFrame:
        forecast_calls.append((days, past_days))
        return recent

    def fetch_historical(start: object, end: object, **_: object) -> pd.DataFrame:
        archive_calls.append((start, end))
        return archive

    monkeypatch.setattr(forecast.weather_client, "fetch_forecast", fetch_forecast)
    monkeypatch.setattr(forecast.weather_client, "fetch_historical", fetch_historical)
    monkeypatch.setattr(
        forecast.weather_client,
        "resample_weather",
        lambda frame, requested_interval: cast(pd.DataFrame, frame),
    )

    weather = forecast._weather_for_model_grid(
        start=model_start,
        horizon=4 * 24 * 3,
        forecast_days=2,
    )

    assert forecast_calls == [(2, 1)]
    assert archive_calls
    assert weather["ds"].min() == model_start


@pytest.mark.parametrize("archive_gap_hours", [1, 2])
def test_ml_forecast_bridges_only_a_short_archive_forecast_seam(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, archive_gap_hours: int
) -> None:
    # The hourly archive ends at 23:00 on the day before the recent forecast
    # window, which starts at 00:00: 23:15-23:45 come from neither source.
    current_start = pd.Timestamp.now(tz="UTC").ceil("15min")
    model_start = current_start - pd.Timedelta(days=3)
    forecast = KPowerMLForecast(
        model_id="weather-seam",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=15,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )
    recent_start = current_start.floor("D") - pd.Timedelta(days=1)
    archive_end = recent_start - pd.Timedelta(hours=archive_gap_hours)
    archive = pd.DataFrame(
        {
            "ds": pd.date_range(model_start, archive_end, freq="15min"),
            "temperature_2m": 10.0,
        }
    )
    recent = pd.DataFrame(
        {
            "ds": pd.date_range(
                recent_start, current_start + pd.Timedelta(days=1), freq="15min"
            ),
            "temperature_2m": 14.0,
        }
    )
    monkeypatch.setattr(
        forecast.weather_client, "fetch_forecast", lambda days, past_days=0: recent
    )
    monkeypatch.setattr(
        forecast.weather_client, "fetch_historical", lambda start, end, **_: archive
    )
    monkeypatch.setattr(
        forecast.weather_client,
        "resample_weather",
        lambda frame, requested_interval: cast(pd.DataFrame, frame),
    )

    weather = forecast._weather_for_model_grid(
        start=model_start, horizon=4 * 24 * 3, forecast_days=2
    )

    seam = weather.set_index("ds").loc[
        archive_end + pd.Timedelta(minutes=15) : recent_start
        - pd.Timedelta(minutes=15),
        "temperature_2m",
    ]
    if archive_gap_hours == 1:
        assert seam.tolist() == pytest.approx([11.0, 12.0, 13.0])
        forecast._align_weather_grid(weather, start=model_start, horizon=4 * 24 * 3)
    else:
        # A longer seam is missing data, not a boundary artefact.
        assert seam.empty
        with pytest.raises(ForecastAlignmentError, match="missing 7 required"):
            forecast._align_weather_grid(weather, start=model_start, horizon=4 * 24 * 3)


def test_ml_forecast_rejects_missing_weather_grid_timestamp(
    monkeypatch, tmp_path
) -> None:
    forecast = KPowerMLForecast(
        model_id="missing-weather",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=15,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )
    forecast._training_end = pd.Timestamp("2026-08-12T08:30:00Z")
    weather = pd.DataFrame(
        {
            "ds": pd.date_range(
                "2026-08-12T00:00:00Z", periods=192, freq="15min"
            ).delete(36),
            "temperature_2m": [20.0] * 191,
        }
    )
    monkeypatch.setattr(
        forecast.weather_client,
        "fetch_forecast",
        lambda days, past_days=0: weather,
    )
    monkeypatch.setattr(
        forecast.weather_client,
        "resample_weather",
        lambda frame, interval_minutes: cast(pd.DataFrame, frame),
    )

    with pytest.raises(ForecastAlignmentError, match="missing 1 required timestamps"):
        forecast.predict(
            days=1,
            origin=datetime(2026, 8, 12, 8, 45, tzinfo=timezone.utc),
        )


@pytest.mark.parametrize(
    "origin, message",
    [
        (datetime(2026, 8, 12, 10, 0), "timezone-aware"),
        (datetime(2026, 8, 12, 10, 1, tzinfo=timezone.utc), "not aligned"),
        (
            datetime(2026, 8, 12, 8, 30, tzinfo=timezone.utc),
            "precedes first post-training slot",
        ),
    ],
)
def test_ml_forecast_rejects_invalid_explicit_origin(
    origin: datetime, message: str, tmp_path
) -> None:
    forecast = KPowerMLForecast(
        model_id="invalid-origin",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=15,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )
    forecast._training_end = pd.Timestamp("2026-08-12T08:30:00Z")

    with pytest.raises(ForecastAlignmentError, match=message):
        forecast.predict(days=1, origin=origin)


def test_ml_forecast_permits_forced_retrain_of_legacy_manifest(
    monkeypatch, tmp_path
) -> None:
    storage = MLModelStorage(str(tmp_path), "legacy")
    storage.save_manifest(
        MLModelManifest(
            model_id="legacy",
            backend_type=MLBackendType.NEURALFORECAST.value,
            target_type=MLForecastType.CONSUMPTION.value,
            interval_levels=[50, 80, 90],
            feature_columns=[],
        )
    )

    forecast = KPowerMLForecast(
        model_id="legacy",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )
    history = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=8, freq="h", tz="UTC"),
            "y": [1.0] * 8,
        }
    )
    weather = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC"),
            "temperature_2m": [10.0] * 48,
        }
    )
    monkeypatch.setattr(
        forecast.weather_client, "fetch_historical", lambda start, end, **_: weather
    )

    assert forecast.training_end is None
    with pytest.raises(ForecastAlignmentError, match="requires a full retrain"):
        forecast.train(history, force=False)

    forecast.train(history, force=True)

    manifest = storage.load_manifest()
    assert manifest is not None
    assert manifest.contract_version == FORECAST_CONTRACT_VERSION


@pytest.mark.parametrize(
    "metadata",
    [
        # Saved before the current conformal state version.
        {},
        # Current version, but the stored bands cannot be used.
        {
            "timezone": "UTC",
            "history_policy_version": HISTORY_POLICY_VERSION,
            "weather_accumulation_units": WEATHER_ACCUMULATION_UNITS,
            "preserve_gaps": False,
            "sanitized_conformal_state_version": SANITIZED_CONFORMAL_STATE_VERSION,
        },
    ],
)
def test_ml_forecast_invalidates_conformal_state_from_before_point_sanitation(
    tmp_path, metadata
) -> None:
    storage = MLModelStorage(str(tmp_path), "pre-sanitized")
    storage.save_manifest(
        MLModelManifest(
            contract_version=FORECAST_CONTRACT_VERSION,
            model_id="pre-sanitized",
            backend_type=MLBackendType.NEURALFORECAST.value,
            target_type=MLForecastType.CONSUMPTION.value,
            interval_levels=[50, 80, 90],
            feature_columns=[],
            conformal_bands={},
            training_end="2026-08-12T08:30:00Z",
            package_version="2026.8.0",
            metadata=metadata,
        )
    )

    forecast = KPowerMLForecast(
        model_id="pre-sanitized",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
    )

    assert forecast.training_end is None
    with pytest.raises(
        ForecastAlignmentError,
        match="conformal state predates point-forecast sanitation",
    ):
        forecast.train(pd.DataFrame(), force=False)


@pytest.mark.parametrize(
    ("stored_mode", "configured_mode"),
    [(False, True), (True, False), (None, False)],
)
def test_ml_forecast_rejects_incompatible_gap_preservation_mode(
    tmp_path, stored_mode, configured_mode
) -> None:
    metadata = {
        "timezone": "UTC",
        "history_policy_version": HISTORY_POLICY_VERSION,
        "weather_accumulation_units": WEATHER_ACCUMULATION_UNITS,
        "sanitized_conformal_state_version": SANITIZED_CONFORMAL_STATE_VERSION,
    }
    if stored_mode is not None:
        metadata["preserve_gaps"] = stored_mode
    storage = MLModelStorage(str(tmp_path), "gap-mode")
    storage.save_manifest(
        MLModelManifest(
            contract_version=FORECAST_CONTRACT_VERSION,
            model_id="gap-mode",
            backend_type=MLBackendType.NEURALFORECAST.value,
            target_type=MLForecastType.CONSUMPTION.value,
            interval_levels=[50, 80, 90],
            feature_columns=[],
            training_end="2026-08-12T08:30:00Z",
            package_version="2026.9.0",
            metadata=metadata,
        )
    )

    forecast = KPowerMLForecast(
        model_id="gap-mode",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
        preserve_gaps=configured_mode,
    )

    assert forecast.training_end is None
    with pytest.raises(
        ForecastAlignmentError,
        match="gap-preservation mode requires a full retrain",
    ):
        forecast.train(pd.DataFrame(), force=False)


def test_ml_forecast_retrains_a_model_from_another_training_weather_source(
    tmp_path,
) -> None:
    # Saved before the setting existed: trained on the archive.
    storage = MLModelStorage(str(tmp_path), "weather-source")
    storage.save_manifest(
        MLModelManifest(
            contract_version=FORECAST_CONTRACT_VERSION,
            model_id="weather-source",
            backend_type=MLBackendType.NEURALFORECAST.value,
            target_type=MLForecastType.CONSUMPTION.value,
            interval_levels=[50, 80, 90],
            feature_columns=[],
            training_end="2026-08-12T08:30:00Z",
            package_version="2026.10.8",
            metadata={
                "timezone": "UTC",
                "history_policy_version": HISTORY_POLICY_VERSION,
                "weather_accumulation_units": WEATHER_ACCUMULATION_UNITS,
                "preserve_gaps": False,
                "sanitized_conformal_state_version": (
                    SANITIZED_CONFORMAL_STATE_VERSION
                ),
            },
        )
    )

    forecast = KPowerMLForecast(
        model_id="weather-source",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.CONSUMPTION,
        backend=MLBackendType.NEURALFORECAST,
        weather_config=WeatherConfig(training_weather_source="historical_forecast"),
    )

    assert forecast.training_end is None
    with pytest.raises(
        ForecastAlignmentError, match="training weather source requires a full retrain"
    ):
        forecast.train(pd.DataFrame(), force=False)


def test_ml_forecast_applies_static_pv_inverter_curtailment(tmp_path) -> None:
    forecast = KPowerMLForecast(
        model_id="pv-static",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.SOLAR,
        backend=MLBackendType.NEURALFORECAST,
        inverter_ac_limit_kw=1.0,
        grid_export_limit_kw=0.6,
    )
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-06-01T10:00:00Z", periods=2, freq="30min"),
            "yhat": [2.0, 2.0],
            "yhat_lower_90": [1.5, 1.5],
            "yhat_upper_90": [2.5, 2.5],
        }
    )

    result = forecast._apply_pv_curtailment(frame)

    assert result[["yhat", "yhat_lower_90", "yhat_upper_90"]].max().max() == 0.6


def test_ml_forecast_applies_dynamic_export_curtailment(tmp_path) -> None:
    forecast = KPowerMLForecast(
        model_id="pv-dynamic",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.SOLAR,
        backend=MLBackendType.NEURALFORECAST,
        inverter_ac_limit_kw=1.0,
    )
    frame = pd.DataFrame(
        {
            "ds": pd.date_range("2024-06-01T10:00:00Z", periods=2, freq="h"),
            "yhat": [2.0, 2.0],
            "yhat_upper_90": [3.0, 3.0],
        }
    )
    dynamic_limits = pd.DataFrame(
        {
            "ds": pd.date_range("2024-06-01T10:00:00Z", periods=2, freq="h"),
            "export_limit_kw": [0.8, 0.4],
        }
    )

    result = forecast._apply_pv_curtailment(frame, dynamic_export_limits=dynamic_limits)

    assert result["yhat"].tolist() == [0.8, 0.4]
    assert result["yhat_upper_90"].tolist() == [0.8, 0.4]


def test_optional_dependency_boundary_reports_install_hint(monkeypatch) -> None:
    monkeypatch.setattr("kpower_forecast.ml.dependencies.find_spec", lambda name: None)

    with pytest.raises(MissingMLDependencyError, match=r"kpower-forecast\[ml\]"):
        ensure_optional_dependencies(("missing_backend",), "Missing backend")


def test_optional_dependency_boundary_supports_ai_extra_hint(monkeypatch) -> None:
    monkeypatch.setattr("kpower_forecast.ml.dependencies.find_spec", lambda name: None)

    with pytest.raises(MissingMLDependencyError, match=r"kpower-forecast\[ai\]"):
        ensure_optional_dependencies(
            ("neuralforecast",), "NeuralForecast backend", extra="ai"
        )


def test_bridge_short_target_gaps_fills_only_short_interior_runs() -> None:
    nan = float("nan")
    history = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=12, freq="15min", tz="UTC"),
            "y": [nan, 1.0, nan, 3.0, nan, nan, nan, 4.0, 5.0, nan, nan, nan],
        }
    )

    bridged, mask = bridge_short_target_gaps(history, max_intervals=2)

    assert mask.tolist() == [False, False, True] + [False] * 9
    assert bridged["y"].iloc[2] == pytest.approx(2.0)
    assert bridged["y"].iloc[[0, 4, 5, 6, 9, 10, 11]].isna().all()
    assert history["y"].isna().sum() == 8
    unchanged, none = bridge_short_target_gaps(history, max_intervals=0)
    assert not none.any()
    assert unchanged["y"].isna().sum() == 8


def test_ml_training_bridges_short_gaps_but_calibrates_on_measured_rows(
    monkeypatch, tmp_path
) -> None:
    forecast = KPowerMLForecast(
        model_id="bridged-training",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.HVAC,
        backend=MLBackendType.NEURALFORECAST,
        preserve_gaps=True,
        max_bridged_gap_intervals=1,
        calibration_fraction=0.4,
    )
    history = pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC"),
            "y": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, float("nan"), 3.0, 1.0],
        }
    )
    weather = pd.DataFrame(
        {"ds": history["ds"], "temperature_2m": [10.0] * len(history)}
    )

    class RecordingBackend:
        minimum_contiguous_training_rows = 1
        fitted_lengths: list[int] = []

        def fit(self, history, features, calibration) -> None:
            self.fitted_lengths.append(len(history))

        def predict(self, features, horizon):
            return pd.DataFrame({"ds": features["ds"], "yhat": [1.0] * horizon})

        def feature_schema(self):
            return []

        def save(self, artifact_dir):
            return {}

    backend = RecordingBackend()
    forecast.backend = cast(Any, backend)
    monkeypatch.setattr(
        forecast.weather_client, "fetch_historical", lambda start, end, **_: weather
    )
    monkeypatch.setattr(
        forecast.weather_client,
        "resample_weather",
        lambda frame, interval_minutes: cast(pd.DataFrame, frame),
    )

    forecast.train(history, force=True)

    # The bridged row joins the latest segment, so all ten rows train.
    assert backend.fitted_lengths[-1] == 10
    # Calibration tail is rows 6-9; the bridged row 7 (energy 2.0) is excluded,
    # leaving residuals 0, 2, 0 (upper quartile 1.0) rather than 0, 1, 2, 0
    # (1.25).
    assert forecast.conformal.global_bands[50][1] == pytest.approx(1.0)
    assert forecast.training_bridged_rows == 1
    manifest = forecast.storage.load_manifest()
    assert manifest is not None
    assert manifest.metadata["max_bridged_gap_intervals"] == 1
    assert manifest.metadata["bridged_rows"] == 1
    stored = forecast.storage.load_training_frame()
    assert stored is not None
    assert stored["y"].isna().sum() == 1


def test_gap_safe_split_keeps_bridges_on_one_side_of_calibration(tmp_path) -> None:
    forecast = KPowerMLForecast(
        model_id="bridge-boundary",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=60,
        forecast_type=MLForecastType.HVAC,
        backend=MLBackendType.NEURALFORECAST,
        preserve_gaps=True,
        max_bridged_gap_intervals=1,
    )
    prepared = pd.DataFrame(
        {
            "ds": pd.date_range("2026-01-01", periods=20, freq="h", tz="UTC"),
            "y": [1.0] * 20,
        }
    )
    # Unconstrained, calibration would start at row 16, right after the
    # bridged row 15 whose interpolation used row 16 as its right anchor.
    bridged = pd.Series([False] * 20)
    bridged.loc[15] = True

    _, _, train, calibration = forecast._gap_safe_training_split(
        prepared, prepared[["ds"]].copy(), bridged=bridged
    )

    assert calibration["ds"].iloc[0] == prepared["ds"].iloc[17]
    assert train["ds"].iloc[-1] == prepared["ds"].iloc[16]


def test_archive_fallback_is_only_for_sites_without_a_usable_model(tmp_path) -> None:
    """A usable model is kept over a retrain on reanalysis weather."""
    forecast = KPowerMLForecast(
        model_id="solar-source",
        latitude=46.0,
        longitude=14.0,
        storage_path=str(tmp_path),
        interval_minutes=15,
        forecast_type=MLForecastType.SOLAR,
        backend=MLBackendType.NIXTLA_HYBRID,
        weather_config=WeatherConfig(training_weather_source="historical_forecast"),
    )
    assert forecast._archive_fallback_allowed(None)

    def manifest(contract: int, source: str) -> MLModelManifest:
        return MLModelManifest(
            contract_version=contract,
            model_id="solar-source",
            backend_type=MLBackendType.NIXTLA_HYBRID.value,
            target_type=MLForecastType.SOLAR.value,
            interval_levels=[90],
            feature_columns=[],
            artifact_paths={},
            conformal_bands={},
            weather_bias_source="none",
            training_start=None,
            training_end=pd.Timestamp.now(tz="UTC").isoformat(),
            package_version="0",
            metadata={
                "training_weather_source": source,
                "hybrid_structure": forecast.config.hybrid_structure.value,
                "candidate_selection": _selection_settings(forecast.config),
                "sanitized_conformal_state_version": (
                    SANITIZED_CONFORMAL_STATE_VERSION
                ),
                "timezone": forecast.config.timezone,
                "history_policy_version": HISTORY_POLICY_VERSION,
                "weather_accumulation_units": WEATHER_ACCUMULATION_UNITS,
                "snow_cover": {"parameters": forecast.config.snow_cover.model_dump()},
                "preserve_gaps": forecast.config.preserve_gaps,
                "max_bridged_gap_intervals": 0,
            },
        )

    usable = manifest(FORECAST_CONTRACT_VERSION, "historical_forecast")
    assert not forecast._archive_fallback_allowed(usable)
    # A lasting outage must not freeze the model: past the limit it may retrain.
    stale = usable.model_copy(
        update={
            "training_end": (
                pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=4)
            ).isoformat()
        }
    )
    assert forecast._archive_fallback_allowed(stale)
    assert forecast._archive_fallback_allowed(
        manifest(FORECAST_CONTRACT_VERSION - 1, "historical_forecast")
    )
    assert forecast._archive_fallback_allowed(
        manifest(FORECAST_CONTRACT_VERSION, "archive")
    )
