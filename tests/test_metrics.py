import numpy as np
import pytest

from thermopinn.evaluation import regression_metrics


def test_relative_temperature_rise_error_uses_ambient_offset():
    metrics = regression_metrics(np.array([301.0, 301.0]), np.array([300.0, 302.0]), offset=300.0)
    assert metrics["relative_l2_rise"] == pytest.approx(np.sqrt(2) / 2)
    assert metrics["relative_l2"] < 0.01


def test_metrics_reject_nonfinite_predictions():
    with pytest.raises(ValueError, match="finite"):
        regression_metrics([np.nan], [300.0], offset=300.0)
