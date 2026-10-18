# Comprueba meses y archivos NetCDF de ERA5-Land.
import calendar
from datetime import date
from pathlib import Path


def validate_months(start: str, end: str) -> None:
    # El producto mensual de CDS no admite fracciones de mes.
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if first.day != 1 or last.day != calendar.monthrange(last.year, last.month)[1]:
        raise ValueError("ERA5-Land mensual requiere meses completos.")


def validate_netcdf(path: Path, year: int, months: list[str], bounds: list[float]) -> None:
    import numpy as np
    import xarray as xr

    with xr.open_dataset(path, engine="h5netcdf") as ds:
        time = "valid_time" if "valid_time" in ds.coords else "time"
        actual = sorted(str(t)[:7] for t in ds[time].values.astype("datetime64[M]"))
        if actual != [f"{year}-{m}" for m in months]:
            raise ValueError("Los meses del NetCDF no coinciden con la solicitud.")
        for key, unit in {"t2m": "K", "tp": "m", "ssrd": "J m**-2", "u10": "m s**-1", "v10": "m s**-1"}.items():
            if key not in ds or ds[key].attrs.get("units") != unit:
                raise ValueError(f"Variable o unidad inesperada en ERA5-Land: {key}.")
            if not {time, "latitude", "longitude"}.issubset(ds[key].dims):
                raise ValueError(f"Dimensiones inesperadas en {key}.")
            if not np.isfinite(ds[key].values).any():
                raise ValueError(f"ERA5-Land sin datos finitos para {key}.")
        west, south, east, north = bounds
        lat, lon = ds.latitude.values, ds.longitude.values
        # CDS ajusta los límites a su malla de 0,1°. No exigir cobertura subpíxel.
        if any(abs(actual - expected) > .11 for actual, expected in
               [(lat.min(), south), (lat.max(), north), (lon.min(), west), (lon.max(), east)]):
            raise ValueError("El NetCDF no corresponde a la extensión solicitada.")
