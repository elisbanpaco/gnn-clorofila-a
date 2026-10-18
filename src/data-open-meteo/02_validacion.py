# Comprueba fechas, unidades y faltantes de la respuesta diaria.
from datetime import date, timedelta
import math


UNITS = {
    "temperature_2m_mean": "°C", "relative_humidity_2m_mean": "%",
    "wind_speed_10m_mean": "m/s", "cloud_cover_mean": "%",
    "precipitation_sum": "mm", "shortwave_radiation_sum": "MJ/m²",
}


def validate_weather(payload: dict, start: str, end: str, variables: list[str]) -> None:
    if payload.get("error"):
        raise ValueError("Open-Meteo devolvió un error.")
    if payload.get("utc_offset_seconds") != 0:
        raise ValueError("Se esperaba UTC explícito.")
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    expected = [(first + timedelta(days=i)).isoformat() for i in range((last-first).days+1)]
    daily = payload.get("daily", {})
    if daily.get("time") != expected:
        raise ValueError("Serie diaria incompleta, repetida o desordenada.")
    for key in variables:
        if payload.get("daily_units", {}).get(key) != UNITS[key]:
            raise ValueError(f"Unidad inesperada en {key}.")
        values = daily.get(key)
        if not isinstance(values, list) or len(values) != len(expected):
            raise ValueError(f"Columna incompleta: {key}.")
        for value in values:
            if value is None:
                continue  # Se preserva el faltante, nunca se convierte a cero.
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Valor no numérico o no finito en {key}.")
            if key in {"relative_humidity_2m_mean", "cloud_cover_mean"} and not 0 <= value <= 100:
                raise ValueError(f"Porcentaje fuera de rango en {key}.")
            if key in {"wind_speed_10m_mean", "precipitation_sum", "shortwave_radiation_sum"} and value < 0:
                raise ValueError(f"Valor negativo en {key}.")
