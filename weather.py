"""Anonymous public ERA5 and GOES-19 readers."""
from contextlib import ExitStack
from datetime import timedelta, timezone

import numpy as np
import s3fs
import xarray as xr


def download_era5(when):
    """Return one global UTC hour with the three predictors on a common grid."""
    if when.tzinfo is None:
        raise ValueError("an aware UTC hour is required")
    when = when.astimezone(timezone.utc)
    if when.minute or when.second or when.microsecond:
        raise ValueError("ERA5 requires a whole hour")
    fs = s3fs.S3FileSystem(anon=True)
    stamp = np.datetime64(when.replace(tzinfo=None))
    with ExitStack() as stack:
        def variable(stream, token):
            prefix = f"nsf-ncar-era5/e5.oper.an.{stream}/{when:%Y%m}/"
            suffix = f".{when:%Y%m%d}00_{when:%Y%m%d}23.nc" if stream == "pl" else ".nc"
            matches = [p for p in fs.ls(prefix) if f".{token}." in p and p.endswith(suffix)]
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected one {token} file for {when}, found {len(matches)}")
            handle = stack.enter_context(fs.open(matches[0], "rb"))
            ds = stack.enter_context(xr.open_dataset(handle, engine="h5netcdf"))
            field, = (v for v in ds.data_vars if v != "utc_date")
            return ds[field].sel(time=stamp)

        cape = variable("sfc", "128_059_cape").transpose("latitude", "longitude")
        temp, humidity, omega = xr.align(variable("pl", "128_130_t"),
                                         variable("pl", "128_133_q"),
                                         variable("pl", "128_135_w"), join="exact")
        xr.align(cape, temp, join="exact")
        levels = np.sort(temp.level.values.astype(float))
        weights = np.gradient(levels)
        weights[[0, -1]] *= 0.5
        water = np.zeros(cape.shape)
        saturation = np.zeros(cape.shape)
        updraft = np.zeros(cape.shape)
        for level, weight in zip(levels, weights):
            t, q, w = (v.sel(level=level).transpose("latitude", "longitude").values.astype(float)
                       for v in (temp, humidity, omega))
            vapor_pressure = 6.112 * np.exp(17.67*(t-273.15)/(t-29.65))
            qsat = 0.622*vapor_pressure / (level - 0.378*vapor_pressure)
            water += weight*q
            saturation += weight*qsat
            updraft = np.maximum(updraft, -w)
        lon = (cape.longitude.values + 180.) % 360. - 180.
        lat = cape.latitude.values
        ix, iy = np.argsort(lon), np.argsort(lat)
        grid = np.ix_(iy, ix)
        return {"lon": lon[ix], "lat": lat[iy], "cape": cape.values[grid],
                "column_saturation_fraction": (water/saturation)[grid],
                "profile_updraft_max": updraft[grid]}


def download_glm(start, seconds):
    """Decode GOES-19 first-event coordinates for a half-open UTC window."""
    if start.tzinfo is None or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("an aware start and positive duration are required")
    start = start.astimezone(timezone.utc)
    end = start + timedelta(seconds=seconds)
    fs = s3fs.S3FileSystem(anon=True)
    granule = start.replace(second=start.second//20*20, microsecond=0)
    points = []
    hour = None
    while granule <= end:
        if hour != granule.replace(minute=0, second=0):
            hour = granule.replace(minute=0, second=0)
            prefix = f"noaa-goes19/GLM-L2-LCFA/{hour:%Y/%j/%H}/"
            keys = {key.split("_s")[-1][:13]: key for key in fs.ls(prefix)}
        key = keys.get(granule.strftime("%Y%j%H%M%S"))
        if key is None:
            raise FileNotFoundError(f"Missing GOES-19 GLM granule at {granule}")
        with fs.open(key, "rb") as file, xr.open_dataset(file, engine="h5netcdf") as ds:
            times = ds.flash_time_offset_of_first_event.values
            inside = ((times >= np.datetime64(start.replace(tzinfo=None)))
                      & (times < np.datetime64(end.replace(tzinfo=None))))
            points.append(np.column_stack((ds.flash_lon.values[inside], ds.flash_lat.values[inside])))
        granule += timedelta(seconds=20)
    return np.concatenate(points)

