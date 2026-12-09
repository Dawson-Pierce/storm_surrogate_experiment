# ERA5-conditioned lightning surrogate

`LightningFieldSurrogate` in `lightning.py` trains, predicts, and verifies one global lightning model. It loads the retained three-field fit by default. `weather.py` supplies two anonymous S3 readers, `download_era5(when)` and `download_glm(start, seconds)`.

![GOES-19 GLM observed 3,236 flashes and the ERA5 surrogate simulated 2,724 flashes on August 20, 2025, from 12:00 to 12:05 UTC.](figures/glm_vs_surrogate_flashes.png)

## Run on an archive hour

From this directory run `docker compose run --build --rm fetch 2025-08-22T12`. The same workflow runs in Python with `python fetch_weather.py 2025-08-22T12` after installing `requirements.txt`. Both commands fetch new data. They write the ERA5 input fields, the global predicted log intensity and expected cell counts, and the GOES-19 flash coordinates to `downloads/`. The default verification window is five minutes. Docker needs outbound access to build the image and reach both archives.

## Predict and verify

```python
import numpy as np
from lightning import LightningFieldSurrogate

model = LightningFieldSurrogate()
with np.load("data/era5_2025082012.npz") as era5:
    field = model.predict(era5)
    counts = model.expected_counts(field, seconds=300)
    flashes = np.load("data/glm_2025082012.npy")
    metrics = model.verify(era5, flashes, 300, (-140, -20, -60, 60))
```

ERA5 inputs are latitude and longitude vectors named `lat` and `lon` in degrees, plus three aligned latitude-by-longitude arrays named `cape`, `column_saturation_fraction`, and `profile_updraft_max`. Use a global grid with longitudes in [-180, 180). The field contains log flashes per km² per second on a 180 by 360 grid. `expected_counts` applies the fitted support cutoff and integrates over cell area and duration. `sample_flashes(field, seconds)` returns simulated longitude/latitude pairs.

The live reader constructs the saturation fraction as the ratio of pressure-integrated specific humidity to saturation specific humidity. It uses the largest positive value of −ω in the pressure profile for the updraft predictor (Pa/s). The historical inputs are the original prepared fields. The original raw-profile preprocessing was unavailable, so exact agreement of freshly derived predictors with the historical fields remains unverified.

## Refit and check a separate window

```python
import numpy as np
from lightning import LightningFieldSurrogate

def window(hour):
    stamp = f"20250820{hour:02d}"
    with np.load(f"data/era5_{stamp}.npz") as era5:
        return dict(era5), np.load(f"data/glm_{stamp}.npy"), 300

bbox = (-140, -20, -60, 60)
model = LightningFieldSurrogate()
model.train((window(hour) for hour in (0, 6, 12)), bbox)
model.save("refit.npz")
print(model.verify(*window(18), bbox))
```

Training fits the original regularized Poisson objective in two stages. It first fits ten split-linear and interaction weights, then jointly adjusts the weights and three predictor centers and scales. Training uses exposure in km²-seconds on the one-degree grid. Prediction evaluates the nonlinear map on the native ERA5 grid before resampling to one degree. Verification compares expected and observed counts within the specified whole-cell bounding box and reports per-cell RMSE. The historical box is a regional comparison window. GOES-19 alone cannot validate global coverage. Use windows with known observation coverage when fitting or assessing new data.

Run `python -m pytest -q` to check the historical prediction, the refit, and saved-model reload.
