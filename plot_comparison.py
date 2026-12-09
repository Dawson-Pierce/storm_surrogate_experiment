"""Regenerate the historical GLM and surrogate flash comparison."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from lightning import LightningFieldSurrogate


def main():
    root = Path(__file__).resolve().parent
    model = LightningFieldSurrogate(seed=17)
    with np.load(root / "data/era5_2025082012.npz") as era5:
        field = model.predict(era5)
    sampled = model.sample_flashes(field, 300)
    observed = np.load(root / "data/glm_2025082012.npy")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.5), sharey=True, layout="constrained")
    for ax, points, label, color in zip(axes, (observed, sampled), ("GOES-19 GLM", "ERA5 surrogate"), ("#17677a", "#93432b")):
        lon, lat = points.T
        region = (lon >= -140) & (lon <= -20) & (abs(lat) <= 60)
        ax.scatter(lon[region], lat[region], s=3, color=color, alpha=0.65, linewidths=0)
        ax.set(xlim=(-140, -20), ylim=(-60, 60), aspect="equal", xlabel="Longitude (°)",
               title=f"{label}  ·  {region.sum():,} flashes")
        ax.grid(alpha=0.18)
    axes[0].set_ylabel("Latitude (°)")
    fig.suptitle("Lightning flashes  |  20 August 2025, 12:00–12:05 UTC")
    output = root / "figures/glm_vs_surrogate_flashes.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
