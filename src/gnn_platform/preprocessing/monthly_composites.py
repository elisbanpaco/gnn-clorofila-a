# Compone reflectancias alineadas: escenas × bandas × filas × columnas.
import warnings

import numpy as np


def prepare_stack(reflectance, water_mask):
    values = np.asarray(reflectance, dtype=float)
    water = np.asarray(water_mask, dtype=bool)
    if values.ndim != 4 or values.shape[0] == 0 or values.shape[1] == 0 or values.shape[2:] != water.shape:
        raise ValueError('Se requieren escenas × bandas × filas × columnas y una máscara de agua alineada.')
    if not water.any():
        raise ValueError('La máscara de agua no contiene píxeles evaluables.')
    # La misma observación debe ser válida en todas las bandas de los cuatro experimentos.
    valid = np.isfinite(values).all(axis=1) & water
    values = np.where(valid[:, None], values, np.nan)
    return values, valid, valid.sum(axis=0).astype('uint32')


def best_acquisition(values, valid):
    # Mayor cobertura acuática; en empate gana la primera adquisición en orden cronológico.
    index = int(np.argmax(valid.sum(axis=(1, 2))))
    source = np.where(valid[index], index, -1).astype('int32')
    return values[index].copy(), source


def median_composite(values, valid):
    # La mediana por banda puede crear un espectro que ninguna escena observó.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        result = np.nanmedian(values, axis=0)
    count = valid.sum(axis=0)
    source = np.full(count.shape, -1, dtype='int32')
    source[count > 1] = -2  # Mezcla temporal: no atribuirle una fecha única.
    single = count == 1
    source[single] = np.argmax(valid, axis=0)[single]
    return result, source


def medoid_composite(values, valid):
    # Medoide exacto: mínima suma de distancias euclídeas entre espectros del píxel.
    # No es la aproximación de elegir el espectro más cercano a la mediana por banda.
    score = np.zeros(valid.shape, dtype=float)
    for first in range(len(values)):
        for second in range(first + 1, len(values)):
            common = valid[first] & valid[second]
            distance = np.sqrt(np.sum(np.where(common[None], values[first] - values[second], 0) ** 2, axis=0))
            score[first] += distance
            score[second] += distance
    score[~valid] = np.inf
    # En empates, preferir la escena con mayor cobertura y luego la fecha anterior.
    order = np.argsort(-valid.sum(axis=(1, 2)), kind='stable')
    source = order[np.argmin(score[order], axis=0)].astype('int32')
    rows, cols = np.indices(source.shape)
    result = values[source, :, rows, cols].transpose(2, 0, 1)
    missing = ~valid.any(axis=0)
    result[:, missing] = np.nan
    source[missing] = -1
    return result, source


def summarize_composite(values, source, count, water_mask):
    water = np.asarray(water_mask, dtype=bool)
    usable = np.isfinite(values).all(axis=0) & water
    return {'water_pixels': int(water.sum()), 'valid_pixels': int(usable.sum()),
            'valid_water_fraction': float(usable.sum() / water.sum()),
            'pixels_with_one_observation': int(((count == 1) & usable).sum()),
            'pixels_with_multiple_observations': int(((count > 1) & usable).sum()),
            'pixels_without_observations': int(((count == 0) & water).sum()),
            'mixed_spectrum_pixels': int(((source == -2) & water).sum())}
