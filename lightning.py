"""Three-field ERA5 lightning surrogate calibrated against GOES GLM."""
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize


class LightningFieldSurrogate:
    """Fit and evaluate the global split-linear Poisson intensity model."""

    sources = ("cape", "column_saturation_fraction", "profile_updraft_max")
    reference_seconds = 3600.0
    cutoff = -15.25

    def __init__(self, model_path=Path(__file__).with_name("data") / "fitted.npz", seed=17):
        with np.load(model_path) as saved:
            self.center = saved["center"]
            self.scale = saved["scale"]
            self.weights = saved["weights"]
        self.lon = np.arange(-179.5, 180.0)
        self.lat = np.arange(-89.5, 90.0)
        self.lon_edges = np.arange(-180., 181.)
        self.lat_edges = np.arange(-90., 91.)
        strip = np.diff(np.sin(np.deg2rad(self.lat_edges)))
        self.area = np.broadcast_to((6371.0**2 * np.deg2rad(1.) * strip)[:, None], (180, 360))
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _design(raw, center, scale):
        z = (raw - center) / scale
        x, y, w = z.T
        return np.column_stack((np.ones(len(z)), z.clip(min=0), z.clip(max=0), x*y, x*w, y*w))

    def _fields(self, era5):
        fields = np.stack([era5[name] for name in self.sources], axis=-1)
        if fields.shape != (len(era5["lat"]), len(era5["lon"]), 3):
            raise ValueError("ERA5 fields must share the latitude and longitude grid")
        if not np.isfinite(fields).all():
            raise ValueError("ERA5 inputs contain missing or infinite values")
        return fields

    def _regrid(self, values, era5):
        interp = RegularGridInterpolator((era5["lat"], era5["lon"]), values,
                                         bounds_error=False, fill_value=None)
        return interp((self.lat[:, None], self.lon[None, :]))

    def predict(self, era5):
        """Global 1-degree log intensity in log(flashes / km² / second)."""
        fields = self._fields(era5)
        design = self._design(fields.reshape(-1, 3), self.center, self.scale)
        native = (design @ self.weights).reshape(fields.shape[:2])
        return self._regrid(native, era5) - np.log(self.reference_seconds)

    def expected_counts(self, log_intensity, seconds):
        """Integrate the fitted field over each cell and apply its support cutoff."""
        if not np.isfinite(seconds) or seconds <= 0:
            raise ValueError("seconds must be finite and positive")
        rate = self.area * seconds * np.exp(np.clip(log_intensity, -30., 15.))
        return np.where(log_intensity >= self.cutoff, rate, 0.)

    def sample_flashes(self, log_intensity, seconds):
        """Poisson draw with continuous longitude, latitude in degrees."""
        rate = self.expected_counts(log_intensity, seconds)
        total = rate.sum()
        n = self.rng.poisson(total)
        if n == 0:
            return np.empty((0, 2))
        cells = self.rng.choice(rate.size, size=n, p=rate.ravel()/total)
        j, i = np.unravel_index(cells, rate.shape)
        lon = self.lon[i] + self.rng.uniform(-0.5, 0.5, n)
        edges = np.sin(np.deg2rad(self.lat_edges))
        lat = np.rad2deg(np.arcsin(self.rng.uniform(edges[j], edges[j+1])))
        return np.column_stack(((lon + 180.) % 360. - 180., lat))

    def _observations(self, flashes, bbox):
        west, east, south, north = bbox
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90
                and all(float(x).is_integer() for x in bbox)):
            raise ValueError("bbox must enclose whole 1-degree cells")
        mask = ((self.lat[:, None] >= south) & (self.lat[:, None] < north)
                & (self.lon >= west) & (self.lon < east))
        points = np.asarray(flashes, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("flashes must be a finite N by 2 longitude/latitude array")
        counts = np.histogram2d(points[:, 1], points[:, 0],
                                bins=(self.lat_edges, self.lon_edges))[0]
        return mask, counts[mask]

    def verify(self, era5, flashes, seconds, bbox):
        """Compare observed and expected cell counts inside the supplied observation region."""
        mask, counts = self._observations(flashes, bbox)
        predicted = self.expected_counts(self.predict(era5), seconds)[mask]
        return {"observed": int(counts.sum()), "expected": float(predicted.sum()),
                "cell_rmse": float(np.sqrt(np.mean((predicted - counts)**2)))}

    def train(self, windows, bbox):
        """Refit weights, centers, and scales from (ERA5 fields, GLM flashes, seconds) windows."""
        samples, observations, exposures = [], [], []
        for era5, flashes, seconds in windows:
            if not np.isfinite(seconds) or seconds <= 0:
                raise ValueError("seconds must be finite and positive")
            mask, counts = self._observations(flashes, bbox)
            samples.append(self._regrid(self._fields(era5), era5)[mask])
            observations.append(counts)
            exposures.append(self.area[mask] * seconds / self.reference_seconds)
        if not samples:
            raise ValueError("at least one training window is required")
        raw, counts, exposure = map(np.concatenate, (samples, observations, exposures))
        center0, scale0 = self.center.copy(), self.scale.copy()
        log_exposure = np.log(exposure)

        def objective(params):
            beta, offsets, logs = params[:10], params[10:13], params[13:]
            center, scale = center0 + offsets*scale0, scale0*np.exp(logs)
            design = self._design(raw, center, scale)
            eta = design @ beta + log_exposure
            bounded = eta.clip(-30., 20.)
            mu = np.exp(bounded)
            loss = (mu - counts*bounded).sum() + beta[1:] @ beta[1:] + 10.*(params[10:] @ params[10:])
            residual = (mu - counts) * ((eta > -30.) & (eta < 20.))
            grad_beta = design.T @ residual
            grad_beta[1:] += 2.*beta[1:]
            z = (raw-center)/scale
            slopes = np.where(z >= 0., beta[1:4], beta[4:7])
            xy, xw, yw = beta[7:]
            x, y, w = z.T
            slopes += np.column_stack((xy*y+xw*w, xy*x+yw*w, xw*x+yw*y))
            score = residual[:, None]*slopes
            gradient = np.r_[grad_beta, -score.sum(axis=0)*scale0/scale, -(score*z).sum(axis=0)]
            gradient[10:] += 20.*params[10:]
            return loss, gradient

        init = np.zeros(16)
        init[0] = np.log(max(counts.sum(), 1.)/exposure.sum())
        bounds = [(-20., 5.)] + [(-10., 10.)]*9
        fixed = minimize(objective, init, jac=True, method="L-BFGS-B",
                         bounds=bounds + [(0., 0.)]*6, options={"maxiter": 100})
        fit = minimize(objective, fixed.x, jac=True, method="L-BFGS-B",
                       bounds=bounds + [(-2., 2.)]*3 + [(-1.25, 1.25)]*3,
                       options={"maxiter": 500})
        if not fit.success:
            raise RuntimeError(f"Poisson fit failed: {fit.message}")
        self.weights = fit.x[:10].copy()
        self.center = center0 + fit.x[10:13]*scale0
        self.scale = scale0 * np.exp(fit.x[13:])
        return self

    def save(self, path):
        np.savez_compressed(path, weights=self.weights, center=self.center, scale=self.scale)
