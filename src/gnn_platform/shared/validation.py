# Valida el periodo de estudio, las geometrías y los identificadores comunes.
from datetime import date
import re
from shapely.geometry import shape


def safe_name(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Identificador de archivo no válido: {value!r}")
    return value


def validate_dates(start: str, end: str) -> tuple[date, date]:
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if first > last or first < date(2000, 1, 1) or last > date(2025, 12, 31):
        raise ValueError("El intervalo debe estar dentro de 2000-01-01 y 2025-12-31.")
    return first, last


def validate_aoi(document: dict) -> dict:
    # GeoJSON WGS84 sin reproyectar ni reparar geometrías silenciosamente.
    if "crs" in document:
        raise ValueError("Usar GeoJSON RFC 7946 WGS84 sin miembro crs.")
    if document.get("type") == "FeatureCollection":
        features = document.get("features", [])
        if len(features) != 1:
            raise ValueError("El AOI debe ser una geometría o una sola Feature poligonal.")
        document = features[0]
    geom = document.get("geometry") if document.get("type") == "Feature" else document
    if not isinstance(geom, dict) or geom.get("type") not in {"Polygon", "MultiPolygon"}:
        raise ValueError("El AOI debe ser Polygon o MultiPolygon.")
    polygon = shape(geom)
    if polygon.is_empty or not polygon.is_valid or polygon.has_z:
        raise ValueError("Polígono inválido, vacío o con coordenadas 3D.")
    west, south, east, north = polygon.bounds
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("Coordenadas fuera de WGS84 o polígono degenerado.")
    return geom


def validate_points(document: dict, aoi: dict) -> list[dict]:
    if document.get("type") != "FeatureCollection" or "crs" in document:
        raise ValueError("Los puntos deben ser FeatureCollection WGS84.")
    polygon = shape(aoi)
    points, seen = [], set()
    for feature in document.get("features", []):
        geom = feature.get("geometry", {})
        if geom.get("type") != "Point" or len(geom.get("coordinates", [])) != 2:
            raise ValueError("Cada ubicación meteorológica debe ser Point 2D.")
        identifier = safe_name(feature.get("properties", {}).get("id"))
        if identifier in seen or not polygon.covers(shape(geom)):
            raise ValueError("Punto repetido o fuera del AOI; revisar el polígono y las ubicaciones.")
        seen.add(identifier)
        lon, lat = geom["coordinates"]
        points.append({"id": identifier, "latitude": lat, "longitude": lon})
    if not points:
        raise ValueError("Se requiere al menos un punto meteorológico explícito.")
    return points
