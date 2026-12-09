# Extrae y recorta bandas BOA a 20 m y máscara de agua desde un SAFE ZIP de Sentinel-2 L2A.
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.warp import Resampling, reproject, transform_geom

from gnn_platform.preprocessing.monthly_pilot import write_raster
from gnn_platform.shared.storage import digest, write_json

BANDS_20M = ('B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B11', 'B12')
BAND_IDS = {
    'B02': '1', 'B03': '2', 'B04': '3', 'B05': '4', 'B06': '5',
    'B07': '6', 'B08': '7', 'B8A': '8', 'B11': '11', 'B12': '12',
}
SCL_WATER = 6


def read_safe_metadata(zip_file):
    # Lee cuantificación BOA, offsets por banda (Collection 1) y fecha UTC desde MTD_MSIL2A.xml.
    names = zip_file.namelist()
    mtd_name = next((n for n in names if n.endswith('MTD_MSIL2A.xml')), None)
    if mtd_name is None:
        raise ValueError('El SAFE ZIP no contiene MTD_MSIL2A.xml.')
    root = ET.fromstring(zip_file.read(mtd_name))
    quant_el = root.find('.//BOA_QUANTIFICATION_VALUE')
    if quant_el is None or not quant_el.text:
        raise ValueError('Falta BOA_QUANTIFICATION_VALUE en MTD_MSIL2A.xml.')
    quant = float(quant_el.text)
    if quant <= 0:
        raise ValueError(f'BOA_QUANTIFICATION_VALUE inválido: {quant}.')
    offsets = {el.attrib['band_id']: float(el.text) for el in root.findall('.//BOA_ADD_OFFSET') if 'band_id' in el.attrib and el.text}
    start_el = root.find('.//PRODUCT_START_TIME')
    start_time = start_el.text.strip() if start_el is not None and start_el.text else None
    if not start_time:
        raise ValueError('Falta PRODUCT_START_TIME en MTD_MSIL2A.xml.')
    return {'quantification': quant, 'offsets': offsets, 'datetime': start_time}


def locate_safe_rasters(names):
    # Ubica SCL y bandas nativas en R20m, y B08 en R10m.
    found = {}
    for band in BANDS_20M:
        folder, suffix = ('/R10m/', f'_{band}_10m.jp2') if band == 'B08' else ('/R20m/', f'_{band}_20m.jp2')
        match = next((n for n in names if folder in n and n.endswith(suffix)), None)
        if match is None:
            raise ValueError(f'Falta la banda {band} ({suffix}) dentro del SAFE ZIP.')
        found[band] = match
    scl = next((n for n in names if '/R20m/' in n and n.endswith('_SCL_20m.jp2')), None)
    if scl is None:
        raise ValueError('Falta la banda SCL a 20 m dentro del SAFE ZIP.')
    found['SCL'] = scl
    return found


def erode_mask(binary_mask, pixels):
    # Erosión binaria 8-vecinos para descartar píxeles mixtos de orilla sin dependencias externas.
    result = np.asarray(binary_mask, dtype=bool).copy()
    for _ in range(int(pixels)):
        padded = np.pad(result, 1, mode='constant', constant_values=False)
        result = (
            padded[:-2, :-2] & padded[:-2, 1:-1] & padded[:-2, 2:]
            & padded[1:-1, :-2] & padded[1:-1, 1:-1] & padded[1:-1, 2:]
            & padded[2:, :-2] & padded[2:, 1:-1] & padded[2:, 2:]
        )
    return result


def _vsizip(zip_path, inner_path):
    return f'/vsizip/{Path(zip_path).resolve()}/{inner_path}'


def _read_clipped_20m(zip_path, inner_path, aoi):
    with rasterio.open(_vsizip(zip_path, inner_path)) as src:
        geom = transform_geom('EPSG:4326', src.crs, aoi)
        arr, transform = mask(src, [geom], crop=True, filled=True, nodata=0)
        profile = src.profile.copy()
        profile.update(transform=transform, height=arr.shape[1], width=arr.shape[2])
        return arr[0], profile


def _read_resampled_to_grid(zip_path, inner_path, ref_profile):
    # Remuestrea B08 (10 m) exactamente a la malla recortada de 20 m.
    dst = np.zeros((ref_profile['height'], ref_profile['width']), dtype=np.float32)
    with rasterio.open(_vsizip(zip_path, inner_path)) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=0,
            dst_transform=ref_profile['transform'],
            dst_crs=ref_profile['crs'],
            dst_nodata=0,
            resampling=Resampling.average,
        )
    return dst


def compute_ndci_mci(b04, b05, b06, water, *, min_boa=0.002):
    # Calcula NDCI (filtrando reflectancias muy bajas de Sen2Cor) y MCI (diferencia lineal estable).
    den = b05 + b04
    ndci_ok = water & np.isfinite(b04) & np.isfinite(b05) & (b04 > min_boa) & (b05 > min_boa) & (np.abs(den) > 1e-6)
    ndci = np.full(b04.shape, np.nan, dtype=np.float32)
    ndci[ndci_ok] = (b05[ndci_ok] - b04[ndci_ok]) / den[ndci_ok]

    mci_ok = water & np.isfinite(b04) & np.isfinite(b05) & np.isfinite(b06)
    mci = np.full(b04.shape, np.nan, dtype=np.float32)
    mci[mci_ok] = b05[mci_ok] - b04[mci_ok] - ((705.0 - 665.0) / (740.0 - 665.0)) * (b06[mci_ok] - b04[mci_ok])
    return ndci, mci


def extract_safe_clip(zip_path, aoi, output_dir, *, erode_pixels=1, ndwi_min=0.0, min_boa=0.002):
    # Extrae recorte 20 m con reflectancia BOA en agua válida y guarda GeoTIFF + metadatos.
    zip_path = Path(zip_path).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        meta = read_safe_metadata(zf)
        rasters = locate_safe_rasters(zf.namelist())

    scl, ref_profile = _read_clipped_20m(zip_path, rasters['SCL'], aoi)
    quant, offsets = meta['quantification'], meta['offsets']

    stack = np.empty((len(BANDS_20M), ref_profile['height'], ref_profile['width']), dtype=np.float32)
    valid_dn = np.ones((ref_profile['height'], ref_profile['width']), dtype=bool)
    for idx, band in enumerate(BANDS_20M):
        if band == 'B08':
            dn = _read_resampled_to_grid(zip_path, rasters[band], ref_profile)
            missing = dn <= 0
        else:
            dn, b_profile = _read_clipped_20m(zip_path, rasters[band], aoi)
            if (b_profile['crs'], b_profile['transform'], b_profile['height'], b_profile['width']) != (
                ref_profile['crs'], ref_profile['transform'], ref_profile['height'], ref_profile['width']
            ):
                raise ValueError(f'La malla de {band} no coincide con SCL a 20 m.')
            missing = dn == 0
        offset = offsets.get(BAND_IDS[band], 0.0)
        boa = (dn.astype(np.float32) + offset) / quant
        boa[missing] = np.nan
        stack[idx] = boa
        valid_dn &= ~missing & np.isfinite(boa)

    # Máscara de agua por escena: SCL==6 + NDWI (B03/B08) + erosión de borde.
    b03, b08 = stack[BANDS_20M.index('B03')], stack[BANDS_20M.index('B08')]
    denom = b03 + b08
    ndwi = np.where(np.abs(denom) > 1e-6, (b03 - b08) / denom, np.nan)
    raw_water = (scl == SCL_WATER) & valid_dn & np.isfinite(ndwi) & (ndwi > ndwi_min)
    water = erode_mask(raw_water, erode_pixels) if erode_pixels > 0 else raw_water

    masked_stack = stack.copy()
    masked_stack[:, ~water] = np.nan

    bands_path = out / 'bands.tif'
    water_path = out / 'water_mask.tif'
    scl_path = out / 'scl.tif'
    write_raster(bands_path, masked_stack, ref_profile, BANDS_20M, np.nan)
    write_raster(water_path, water.astype(np.uint8)[None], ref_profile, ('water_mask',), 0)
    write_raster(scl_path, scl.astype(np.uint8)[None], ref_profile, ('SCL',), 0)

    # Estadísticas rápidas de NDCI filtrado y MCI en agua válida.
    b04 = masked_stack[BANDS_20M.index('B04')]
    b05 = masked_stack[BANDS_20M.index('B05')]
    b06 = masked_stack[BANDS_20M.index('B06')]
    ndci, mci = compute_ndci_mci(b04, b05, b06, water, min_boa=min_boa)
    ndci_vals = ndci[np.isfinite(ndci)]
    mci_vals = mci[np.isfinite(mci)]

    summary = {
        'scene_id': zip_path.name.removesuffix('.zip'),
        'datetime': meta['datetime'],
        'units': 'BOA reflectance',
        'bands': list(BANDS_20M),
        'quantification': quant,
        'erode_pixels': erode_pixels,
        'ndwi_min': ndwi_min,
        'min_boa': min_boa,
        'crs': str(ref_profile['crs']),
        'shape': [ref_profile['height'], ref_profile['width']],
        'raw_water_pixels': int(raw_water.sum()),
        'valid_water_pixels': int(water.sum()),
        'ndci_median': float(np.median(ndci_vals)) if ndci_vals.size else None,
        'mci_median': float(np.median(mci_vals)) if mci_vals.size else None,
        'source_zip_sha256': digest(zip_path),
        'outputs': {
            'bands': str(bands_path),
            'water_mask': str(water_path),
            'scl': str(scl_path),
        },
    }
    write_json(out / 'metadata.json', summary)
    return summary


def compose_median_clips(clip_summaries, output_dir, *, min_water_pixels=5000, min_boa=0.002):
    # Compone la mediana por píxel y banda de las escenas válidas del periodo (evita picos por nubes).
    usable = [s for s in clip_summaries if int(s.get('valid_water_pixels', 0)) >= min_water_pixels]
    if not usable and clip_summaries:
        best = max(clip_summaries, key=lambda s: int(s.get('valid_water_pixels', 0)))
        usable = [best] if int(best.get('valid_water_pixels', 0)) > 0 else []
    if not usable:
        return None

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    stacks, masks, ref_profile = [], [], None
    for s in usable:
        with rasterio.open(s['outputs']['bands']) as ds:
            arr = ds.read().astype(np.float32)
            if ref_profile is None:
                ref_profile = ds.profile.copy()
        with rasterio.open(s['outputs']['water_mask']) as wds:
            w = wds.read(1) == 1
        arr[:, ~w] = np.nan
        stacks.append(arr)
        masks.append(w)

    cube = np.stack(stacks, axis=0)  # (K, B, H, W)
    count = np.sum(np.stack(masks, axis=0), axis=0).astype(np.uint8)
    water = count > 0
    with np.errstate(all='ignore'):
        med = np.nanmedian(cube, axis=0).astype(np.float32)
    med[:, ~water] = np.nan

    bands_path = out / 'bands.tif'
    water_path = out / 'water_mask.tif'
    count_path = out / 'count.tif'
    write_raster(bands_path, med, ref_profile, BANDS_20M, np.nan)
    write_raster(water_path, water.astype(np.uint8)[None], ref_profile, ('water_mask',), 0)
    write_raster(count_path, count[None], ref_profile, ('valid_obs_count',), 0)

    b04, b05, b06 = med[BANDS_20M.index('B04')], med[BANDS_20M.index('B05')], med[BANDS_20M.index('B06')]
    ndci, mci = compute_ndci_mci(b04, b05, b06, water, min_boa=min_boa)
    ndci_vals, mci_vals = ndci[np.isfinite(ndci)], mci[np.isfinite(mci)]

    summary = {
        'method': 'median_composite',
        'num_scenes_used': len(usable),
        'scene_ids': [s['scene_id'] for s in usable],
        'datetime': usable[0]['datetime'],
        'units': 'BOA reflectance',
        'bands': list(BANDS_20M),
        'crs': str(ref_profile['crs']),
        'shape': [ref_profile['height'], ref_profile['width']],
        'valid_water_pixels': int(water.sum()),
        'ndci_median': float(np.median(ndci_vals)) if ndci_vals.size else None,
        'mci_median': float(np.median(mci_vals)) if mci_vals.size else None,
        'outputs': {
            'bands': str(bands_path),
            'water_mask': str(water_path),
            'count': str(count_path),
        },
    }
    write_json(out / 'metadata.json', summary)
    return summary
