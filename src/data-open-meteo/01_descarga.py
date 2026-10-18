# Obtiene datos diarios de Open-Meteo para cada punto y año.
from importlib import import_module
import json
import sys

from gnn_platform.shared.configuration import year_intervals
from gnn_platform.shared.http_client import HttpClient
from gnn_platform.shared.storage import RawStore, write_json
from gnn_platform.shared.validation import safe_name

# Cargar los módulos cuyos nombres empiezan por un número.
validate_weather = import_module("02_validacion").validate_weather


OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"


def fetch_weather(client: HttpClient, store: RawStore, point: dict, start: str, end: str, options: dict):
    params = {"latitude": point["latitude"], "longitude": point["longitude"],
              "start_date": start, "end_date": end, "models": options["model"],
              "daily": ",".join(options["daily_variables"]), "timezone": options.get("timezone", "UTC"),
              "wind_speed_unit": "ms", "temperature_unit": "celsius", "precipitation_unit": "mm",
              "cell_selection": "nearest", "elevation": "nan"}
    # elevation=nan evita corrección altitudinal automática: conservar la celda de reanálisis.
    request = {"provider": "open-meteo", "endpoint": OPEN_METEO, "params": params,
               "point_id": point["id"], "attribution": "Open-Meteo / ERA5 (ECMWF)",
               "license": "https://open-meteo.com/en/terms"}
    relative = f"open-meteo/{safe_name(point['id'])}/{start}_{end}.json"
    return store.obtain(relative, request,
                        lambda p: write_json(p, client.json("GET", OPEN_METEO, params=params)),
                        lambda p: validate_weather(json.loads(p.read_text()), start, end, options["daily_variables"]))


def run_weather(context, client, store):
    if not context.points:
        raise ValueError("Configurar meteorology_points_geojson antes de obtener Open-Meteo.")
    saved = []
    for first, last in year_intervals(context.start, context.end):
        for point in context.points:
            print(f"  Open-Meteo: {point['id']} · {first} a {last}", flush=True, file=sys.stderr)
            path = fetch_weather(client, store, point, first, last, context.dataset["open_meteo"])
            saved.append(str(path))
    return saved
