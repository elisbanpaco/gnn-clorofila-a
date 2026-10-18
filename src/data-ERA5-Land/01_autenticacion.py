# Crea y reutiliza la sesión autenticada de Climate Data Store.
from functools import cache
import os


@cache
def cds_client():
    import cdsapi

    # Crear una sola sesión, y únicamente si hay archivos pendientes de descargar.
    key = os.environ.get("CDSAPI_KEY")
    if not key:
        raise ValueError("Definir CDSAPI_KEY y aceptar la licencia del producto en CDS.")
    url = os.environ.get("CDSAPI_URL", "https://cds.climate.copernicus.eu/api")
    return cdsapi.Client(url=url, key=key, quiet=True, debug=False, timeout=120,
                         retry_max=4, sleep_max=30)
