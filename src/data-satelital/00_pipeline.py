# Ejecuta el catálogo público y la descarga autenticada de Sentinel-2 L2A.
from importlib import import_module
from gnn_platform.shared.configuration import prepare_context
from gnn_platform.shared.http_client import HttpClient
from gnn_platform.shared.storage import RawStore

# Cargar los módulos cuyos nombres empiezan por un número.
run_assets = import_module("02_descarga").run_assets
run_catalogs = import_module("02_descarga").run_catalogs


def main():
    context = prepare_context()
    client = HttpClient(context.config["http"])
    store = RawStore(context.output)
    try:
        print("[1/2] Consultando Sentinel-2 L2A en Copernicus...", flush=True)
        run_catalogs(context, client, store)

        print("[2/2] Autenticando y descargando productos Copernicus...", flush=True)
        run_assets(context, client, store)
    finally:
        client.close()
    print("Adquisición satelital completada.", flush=True)


if __name__ == "__main__":
    main()
