# Construye nodos de agua permanente (bloques 200 m) y series espacio-temporales de NDCI + clima.
import csv
import json
from pathlib import Path

import numpy as np
import rasterio

METEO_COLUMNS = (
    "temperature_2m_mean_monthly_mean",
    "relative_humidity_2m_mean_monthly_mean",
    "wind_speed_10m_mean_monthly_mean",
    "cloud_cover_mean_monthly_mean",
    "precipitation_sum_monthly_sum",
    "shortwave_radiation_sum_monthly_sum",
)


def load_open_meteo_monthly(open_meteo_dir):
    # Lee todos los CSV mensuales de Open-Meteo y devuelve dict {YYYY-MM: array(6,)}.
    records = {}
    for csv_path in sorted(Path(open_meteo_dir).rglob("*_monthly.csv")):
        with csv_path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                vals = [float(row[c]) if row.get(c, "") != "" else np.nan for c in METEO_COLUMNS]
                records[row["month"]] = np.array(vals, dtype=np.float32)
    if not records:
        raise ValueError(f"No se encontraron CSV mensuales de Open-Meteo en {open_meteo_dir}.")
    return records


def _compute_ndci_from_bands(b04, b05, water):
    den = b05 + b04
    valid = water & np.isfinite(b04) & np.isfinite(b05) & (np.abs(den) > 1e-6)
    ndci = np.full(b04.shape, np.nan, dtype=np.float32)
    ndci[valid] = (b05[valid] - b04[valid]) / den[valid]
    return ndci, valid


def build_nodes_from_clips(
    clips_index_path,
    open_meteo_dir,
    *,
    block_size=10,
    min_block_water_fraction=0.5,
    min_temporal_coverage=0.6,
):
    # Agrega píxeles de 20 m en bloques (ej. 10x10 = 200 m) sobre agua permanente.
    index = json.loads(Path(clips_index_path).read_text(encoding="utf-8"))
    entries = sorted(index.get("months", []), key=lambda e: e["month"])
    if not entries:
        raise ValueError("El índice de recortes mensuales está vacío.")

    meteo = load_open_meteo_monthly(open_meteo_dir)
    months, ndci_maps, water_maps = [], [], []
    ref_grid = None
    for entry in entries:
        ym = entry["month"]
        if ym not in meteo:
            continue
        with rasterio.open(entry["bands"]) as ds:
            grid = (ds.crs, ds.transform, ds.height, ds.width)
            if ref_grid is None:
                ref_grid = grid
            elif grid != ref_grid:
                raise ValueError(f"La malla del mes {ym} no coincide con la referencia.")
            descs = list(ds.descriptions)
            b04 = ds.read(descs.index("B04") + 1).astype(np.float32)
            b05 = ds.read(descs.index("B05") + 1).astype(np.float32)
        with rasterio.open(entry["water_mask"]) as wds:
            water = wds.read(1) == 1
        ndci, valid = _compute_ndci_from_bands(b04, b05, water)
        months.append(ym)
        ndci_maps.append(ndci)
        water_maps.append(valid)

    if not months:
        raise ValueError("No hay meses comunes entre recortes satelitales y Open-Meteo.")

    crs, transform, height, width = ref_grid
    ndci_stack = np.stack(ndci_maps)   # (T, H, W)
    water_stack = np.stack(water_maps) # (T, H, W)
    water_freq = water_stack.mean(axis=0)
    permanent_water = water_freq >= min_temporal_coverage

    t_len = len(months)
    node_coords, node_rc, node_ndci = [], [], []
    for r0 in range(0, height - block_size + 1, block_size):
        for c0 in range(0, width - block_size + 1, block_size):
            perm_block = permanent_water[r0:r0 + block_size, c0:c0 + block_size]
            if perm_block.mean() < min_block_water_fraction:
                continue
            block_ndci = ndci_stack[:, r0:r0 + block_size, c0:c0 + block_size]
            # Mediana espacial de NDCI en los píxeles válidos del bloque para cada mes.
            series = np.full(t_len, np.nan, dtype=np.float32)
            for t in range(t_len):
                vals = block_ndci[t][np.isfinite(block_ndci[t])]
                if vals.size >= max(1, int(block_size * block_size * 0.25)):
                    series[t] = float(np.median(vals))
            if np.isfinite(series).mean() < min_temporal_coverage:
                continue
            rc_y = r0 + block_size / 2.0
            rc_x = c0 + block_size / 2.0
            utm_x, utm_y = transform * (rc_x, rc_y)
            node_coords.append([utm_x, utm_y])
            node_rc.append([rc_y, rc_x])
            node_ndci.append(series)

    if not node_ndci:
        raise ValueError("No se encontraron nodos de agua permanente con los umbrales dados.")

    target = np.stack(node_ndci, axis=1)  # (T, N)
    observed = np.isfinite(target)
    coords = np.array(node_coords, dtype=np.float32)  # (N, 2) en metros UTM
    grid_rc = np.array(node_rc, dtype=np.float32)     # (N, 2) en píxeles (row, col)
    n_nodes = target.shape[1]

    # Features por nodo y mes: [ndci_t, 6 variables meteorológicas, sin(mes), cos(mes)].
    meteo_mat = np.stack([meteo[m] for m in months])  # (T, 6)
    month_nums = np.array([int(m.split("-")[1]) for m in months], dtype=np.float32)
    sin_m = np.sin(2.0 * np.pi * month_nums / 12.0)[:, None]
    cos_m = np.cos(2.0 * np.pi * month_nums / 12.0)[:, None]
    global_feats = np.concatenate([meteo_mat, sin_m, cos_m], axis=1)  # (T, 8)
    global_broadcast = np.broadcast_to(global_feats[:, None, :], (t_len, n_nodes, global_feats.shape[1]))
    features = np.concatenate([target[:, :, None], global_broadcast], axis=2).astype(np.float32)

    feature_names = ["ndci", *METEO_COLUMNS, "month_sin", "month_cos"]
    return {
        "months": months,
        "features": features,
        "target": target,
        "observed": observed,
        "coords": coords,
        "grid_rc": grid_rc,
        "permanent_water": permanent_water,
        "feature_names": feature_names,
        "crs": str(crs),
    }
