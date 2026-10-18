# Piloto local sobre un mes pequeño de reflectancias ya corregidas, enmascaradas y alineadas.
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import rasterio

from gnn_platform.preprocessing.monthly_composites import (
    prepare_stack, best_acquisition, median_composite, medoid_composite, summarize_composite,
)
from gnn_platform.shared.storage import RawStore, digest, write_json


def load_pilot(manifest_path):
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise ValueError(f'Falta el manifiesto de escenas alineadas del piloto: {path}. Consultar docs/EXPERIMENTOS.md.')
    manifest = json.loads(path.read_text())
    if manifest['units'] != 'BOA reflectance':
        raise ValueError('El piloto requiere reflectancia BOA, no DN ni índices.')
    scenes = list(manifest['scenes'])
    if not scenes or len({s['id'] for s in scenes}) != len(scenes):
        raise ValueError('Se necesitan adquisiciones identificadas sin duplicados.')
    timestamps = set()
    for scene in scenes:
        timestamp = datetime.fromisoformat(scene['datetime'].replace('Z', '+00:00'))
        if timestamp.utcoffset() is None or timestamp.utcoffset().total_seconds() != 0 or scene['datetime'][:7] != manifest['month']:
            raise ValueError('Todas las adquisiciones deben pertenecer al mismo mes UTC.')
        if timestamp in timestamps:
            raise ValueError('Unir teselas de una misma adquisición antes del piloto; no contarlas como fechas independientes.')
        timestamps.add(timestamp)
    scenes.sort(key=lambda s: (datetime.fromisoformat(s['datetime'].replace('Z', '+00:00')), s['id']))
    inputs = [{'path': str(path), 'sha256': digest(path)}]
    with rasterio.open(path.parent / manifest['water_mask']) as ds:
        profile = ds.profile.copy()
        grid = (ds.crs, ds.transform, ds.height, ds.width)
        if ds.crs is None or ds.count != 1:
            raise ValueError('La máscara de agua requiere CRS y una banda.')
        water = ds.read(1, masked=True).filled(0) == 1
        inputs.append({'path': str(Path(ds.name).resolve()), 'sha256': digest(Path(ds.name))})
    values, bands, input_bytes = [], None, 0
    for scene in scenes:
        with rasterio.open(path.parent / scene['bands']) as ds:
            if (ds.crs, ds.transform, ds.height, ds.width) != grid:
                raise ValueError('Las escenas deben compartir CRS, transformada y dimensiones con la máscara.')
            if bands is None:
                bands = ds.descriptions
            if ds.descriptions != bands or not all(bands) or len(set(bands)) != len(bands):
                raise ValueError('Las bandas deben estar identificadas y mantener el mismo orden.')
            input_bytes += ds.count * ds.height * ds.width * 8
            if input_bytes > 256 * 1024 * 1024:
                raise ValueError('El piloto excede 256 MiB de entrada; preparar un recorte más pequeño.')
            values.append(ds.read(masked=True).astype('float64').filled(np.nan))
            inputs.append({'id': scene['id'], 'datetime': scene['datetime'],
                           'path': str(Path(ds.name).resolve()), 'sha256': digest(Path(ds.name))})
    stack, valid, count = prepare_stack(np.stack(values), water)
    return {'manifest': manifest, 'scenes': scenes, 'profile': profile, 'bands': bands,
            'values': stack, 'valid': valid, 'count': count, 'water': water, 'inputs': inputs}


def write_raster(path, array, profile, descriptions, nodata):
    options = {key: profile[key] for key in ('crs', 'transform', 'height', 'width')}
    options.update(driver='GTiff', count=len(array), dtype=array.dtype, nodata=nodata, compress='deflate')
    with rasterio.open(path, 'w', **options) as ds:
        ds.write(array)
        ds.descriptions = tuple(descriptions)


def save_composite(pilot, output_root, method, function):
    values, source = function(pilot['values'], pilot['valid'])
    year, month = pilot['manifest']['month'].split('-')
    store = RawStore(Path(output_root))
    prefix = f'{year}/{month}/{method}'
    request = {'algorithm_version': 1, 'method': method, 'inputs': pilot['inputs'],
               'scenes': pilot['scenes'], 'bands': list(pilot['bands']),
               'distance': 'euclidean_reflectance' if method == 'medoid' else None,
               'source_index': {'-1': 'sin observación', '-2': 'mediana de varias observaciones',
                                'nonnegative': 'índice en scenes ordenadas'}}
    outputs = {}
    for name, array, descriptions, nodata in (
        ('bands', values.astype('float32'), pilot['bands'], np.nan),
        ('source', source[None], ['source_index'], -1),
        ('count', pilot['count'][None], ['valid_observation_count'], None),
    ):
        outputs[name] = str(store.obtain(f'{prefix}/{name}.tif', {**request, 'output': name},
                                        lambda p: write_raster(p, array, pilot['profile'], descriptions, nodata)))
    summary = {**summarize_composite(values, source, pilot['count'], pilot['water']),
               'month': pilot['manifest']['month'], 'method': method, 'outputs': outputs,
               'quality_threshold_applied': False, 'status': 'comparación de composición; no evaluación predictiva'}
    store.obtain(f'{prefix}/summary.json', {**request, 'output': 'summary'}, lambda p: write_json(p, summary))
    return summary


def run_best(pilot, output):
    return save_composite(pilot, output, 'best_acquisition', best_acquisition)


def run_median(pilot, output):
    return save_composite(pilot, output, 'median', median_composite)


def run_medoid(pilot, output):
    return save_composite(pilot, output, 'medoid', medoid_composite)
