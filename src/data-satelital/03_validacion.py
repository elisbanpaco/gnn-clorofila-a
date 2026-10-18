# Comprueba productos SAFE ZIP y bandas GeoTIFF derivadas.
from pathlib import Path


def validate_tiff(path: Path) -> None:
    import rasterio

    with rasterio.open(path) as ds:
        if ds.driver != "GTiff" or ds.crs is None or ds.count != 1:
            raise ValueError("Se esperaba un GeoTIFF monobanda con CRS.")
        # Decodificar el primer y último bloque detecta errores adicionales al encabezado.
        ds.read(1, window=((0, min(16, ds.height)), (0, min(16, ds.width))))
        ds.read(1, window=((max(0, ds.height-16), ds.height), (max(0, ds.width-16), ds.width)))


def validate_product(path, product):
    from zipfile import ZipFile

    # El ZIP generado por $value puede diferir del tamaño/checksum del objeto del catálogo.
    # HTTP comprueba el tamaño transferido; RawStore registra el SHA-256 del ZIP recibido.
    with ZipFile(path) as archive:
        names = archive.namelist()
        root = product['Name'] + '/'
        if root + 'MTD_MSIL2A.xml' not in names or not any(n.startswith(root) and n.endswith('.jp2') for n in names):
            raise ValueError('El ZIP no contiene el producto Sentinel-2 L2A SAFE esperado.')
        if archive.testzip() is not None:
            raise ValueError('Producto ZIP corrupto.')
