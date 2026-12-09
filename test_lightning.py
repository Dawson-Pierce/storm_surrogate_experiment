from pathlib import Path

import numpy as np

from lightning import LightningFieldSurrogate


DATA = Path(__file__).with_name("data")
BBOX = (-140, -20, -60, 60)


def window(hour):
    stamp = f"20250820{hour:02d}"
    with np.load(DATA / f"era5_{stamp}.npz") as era5:
        return dict(era5), np.load(DATA / f"glm_{stamp}.npy"), 300


def test_historical_prediction():
    model = LightningFieldSurrogate()
    era5, flashes, seconds = window(12)
    field = model.predict(era5)
    assert field.shape == (180, 360)
    assert np.isfinite(field).all()
    metrics = model.verify(era5, flashes, seconds, BBOX)
    assert metrics["observed"] == 3236
    np.testing.assert_allclose(metrics["expected"], 2681.57807980069)
    lon, lat = model.sample_flashes(field, seconds).T
    assert ((lon >= -140) & (lon < -20) & (abs(lat) < 60)).sum() == 2724


def test_refit_and_reload(tmp_path):
    model = LightningFieldSurrogate()
    original = model.weights.copy()
    model.train((window(h) for h in (0, 6, 12)), BBOX)
    assert not np.array_equal(model.weights, original)
    output = tmp_path / "refit.npz"
    model.save(output)
    restored = LightningFieldSurrogate(output)
    held_out = window(18)
    np.testing.assert_array_equal(restored.predict(held_out[0]), model.predict(held_out[0]))
    metrics = restored.verify(*held_out, BBOX)
    assert metrics["observed"] == 6953
    assert np.isfinite(metrics["cell_rmse"]) and metrics["expected"] > 0
