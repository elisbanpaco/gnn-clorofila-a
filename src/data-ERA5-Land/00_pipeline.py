# Ejecuta autenticación y descarga mensual de ERA5-Land para el periodo configurado.
from importlib import import_module
from gnn_platform.shared.configuration import prepare_context
from gnn_platform.shared.storage import RawStore

# Cargar los módulos cuyos nombres empiezan por un número.
cds_client = import_module("01_autenticacion").cds_client
run_cds = import_module("02_descarga").run_cds


def main():
    context = prepare_context()
    store = RawStore(context.output)

    print("[1/2] Preparando la sesión autenticada de CDS...", flush=True)
    client = cds_client()

    print("[2/2] Descargando y validando ERA5-Land...", flush=True)
    run_cds(context, client, store)
    print("Adquisición de ERA5-Land completada.", flush=True)


if __name__ == "__main__":
    main()
