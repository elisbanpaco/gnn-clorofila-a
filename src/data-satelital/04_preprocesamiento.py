# Operaciones de calidad para bandas ya alineadas en una misma malla.
import numpy as np


def landsat_valid_mask(qa_pixel, qa_radsat, platform: str):
    # Rechaza relleno, nubes dilatadas, nubes, sombras, nieve y saturación.
    #
    # QA_RADSAT != 0 también descarta píxeles perdidos/oclusiones. Es conservador.
    # No usar bit cirrus de Landsat 8/9 en Landsat 5/7.
    if platform not in {"landsat-5", "landsat-7", "landsat-8", "landsat-9"}:
        raise ValueError("Plataforma Landsat no admitida.")
    qa, sat = np.asarray(qa_pixel), np.asarray(qa_radsat)
    if qa.shape != sat.shape or qa.dtype.kind not in "ui" or sat.dtype.kind not in "ui":
        raise ValueError("QA_PIXEL y QA_RADSAT deben ser enteros y tener la misma malla.")
    bits = [0, 1, 3, 4, 5] + ([2] if platform in {"landsat-8", "landsat-9"} else [])
    return ((qa & sum(1 << bit for bit in bits)) == 0) & (sat == 0)


def sentinel_valid_mask(scl):
    # SCL nativa: excluye 0/1/2/3/7/8/9/10/11, sin fallback a nubes.
    values = np.asarray(scl)
    if values.dtype.kind not in "ui" or np.any((values < 0) | (values > 11)):
        raise ValueError("SCL debe contener clases enteras 0–11, no fracciones de calidad.")
    return np.isin(values, [4, 5, 6])


def scale_reflectance(dn, valid_mask, *, scale: float, offset: float, nodata: int):
    # Usar escala/offset de metadatos del producto, incluso en Sentinel baseline 04+.
    values, mask = np.asarray(dn), np.asarray(valid_mask, dtype=bool)
    if values.shape != mask.shape or not np.isfinite([scale, offset]).all() or scale <= 0:
        raise ValueError("Malla o parámetros radiométricos inválidos.")
    return np.where(mask & (values != nodata), values * scale + offset, np.nan)


def normalized_difference(first, second):
    # No confunde denominador nulo/faltante con un índice igual a cero.
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Las bandas deben compartir malla y forma.")
    denominator = a + b
    out = np.full(a.shape, np.nan)
    np.divide(a - b, denominator, out=out, where=np.isfinite(a) & np.isfinite(b) & (np.abs(denominator) > 1e-9))
    return out
