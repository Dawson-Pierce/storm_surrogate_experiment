"""Download one ERA5 hour, predict lightning, and verify against GOES-19 GLM."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from lightning import LightningFieldSurrogate
from weather import download_era5, download_glm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("utc_hour", help="UTC hour, for example 2025-08-22T12")
    parser.add_argument("--minutes", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("downloads"))
    args = parser.parse_args()
    if args.minutes < 1:
        parser.error("--minutes must be positive")
    start = datetime.strptime(args.utc_hour, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc)
    seconds = 60*args.minutes
    stamp = start.strftime("%Y%m%d%H")
    args.output.mkdir(parents=True, exist_ok=True)
    fields = download_era5(start)
    model = LightningFieldSurrogate()
    intensity = model.predict(fields)
    np.savez_compressed(args.output/f"era5_{stamp}.npz", **fields)
    np.savez_compressed(args.output/f"lightning_{stamp}_{seconds}s.npz", lon=model.lon, lat=model.lat,
                        log_intensity=intensity, expected_counts=model.expected_counts(intensity, seconds))
    flashes = download_glm(start, seconds)
    np.save(args.output/f"glm_{stamp}_{seconds}s.npy", flashes)
    print(model.verify(fields, flashes, seconds, (-140, -20, -60, 60)))


if __name__ == "__main__":
    main()
