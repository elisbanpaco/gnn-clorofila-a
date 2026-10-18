# Descarga el producto mensual de ERA5-Land por año.
from importlib import import_module
import sys
from shapely.geometry import shape

from gnn_platform.shared.configuration import year_intervals
from gnn_platform.shared.storage import RawStore

# Cargar los módulos cuyos nombres empiezan por un número.
cds_client = import_module("01_autenticacion").cds_client
validate_months = import_module("03_validacion").validate_months
validate_netcdf = import_module("03_validacion").validate_netcdf


def cds_request(aoi: dict, year: int, months: list[str], options: dict) -> dict:
    west, south, east, north = shape(aoi).bounds
    return {"product_type": ["monthly_averaged_reanalysis"], "variable": options["variables"],
            "year": [str(year)], "month": months, "time": ["00:00"],
            "area": [north, west, south, east], "data_format": "netcdf", "download_format": "unarchived"}


def fetch_cds(store: RawStore, aoi: dict, start: str, end: str, options: dict, client=None):
    validate_months(start, end)
    year = int(start[:4])
    months = [f"{m:02d}" for m in range(int(start[5:7]), int(end[5:7])+1)]
    payload = cds_request(aoi, year, months, options)
    dataset = options["dataset"]
    def writer(path):
        session = client if client is not None else cds_client()
        try:
            session.retrieve(dataset, payload, str(path))
        except Exception:
            raise RuntimeError("CDS no completó la solicitud; revisar credenciales, licencia, formato o disponibilidad del proveedor.") from None
        with path.open("rb") as stream:
            signature = stream.read(4)
        if signature == b"PK\x03\x04":
            raise ValueError("CDS devolvió un ZIP pese a solicitar NetCDF sin archivo; revisar formato, no renombrarlo como .nc.")
    request = {"provider": "CDS", "dataset": dataset, "payload": payload,
               "doi": "10.24381/cds.68d2bb30", "units": "Nativas, sin conversión ni promedio espacial"}
    return store.obtain(f"era5-land/{start}_{end}.nc", request, writer,
                        lambda p: validate_netcdf(p, year, months, list(shape(aoi).bounds)))


def run_cds(context, client, store):
    validate_months(context.start, context.end)
    saved = []
    for first, last in year_intervals(context.start, context.end):
        print(f"  ERA5-Land: {first} a {last}", flush=True, file=sys.stderr)
        saved.append(str(fetch_cds(store, context.aoi, first, last, context.dataset["era5_land"], client=client)))
    return saved
