# Open-Meteo público no necesita autenticación; primero descarga y después resume los datos.
from importlib import import_module
from gnn_platform.shared.configuration import prepare_context
from gnn_platform.shared.http_client import HttpClient
from gnn_platform.shared.storage import RawStore

# Cargar los módulos cuyos nombres empiezan por un número.
run_weather = import_module("01_descarga").run_weather
process_downloads = import_module("03_procesamiento").process_downloads


def main():
    context = prepare_context(load_points=True)
    client = HttpClient(context.config["http"])
    store = RawStore(context.output)
    try:
        print("[1/2] Descargando y validando datos diarios...", flush=True)
        paths = run_weather(context, client, store)

        print("[2/2] Preparando los resúmenes mensuales...", flush=True)
        process_downloads(paths, context)
    finally:
        client.close()
    print("Adquisición de Open-Meteo completada.", flush=True)


if __name__ == "__main__":
    main()
