# Construye nodos de agua permanente (bloques 200 m) con bandas BOA, NDCI, MCI, costa y clima.
import csv
import json
from pathlib import Path

import numpy as np
import rasterio

from gnn_platform.preprocessing.safe_extractor import BANDS_20M, compute_ndci_mci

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


def _shore_distance_px(permanent_water, grid_rc):
    # Distancia euclídea (en píxeles) de cada nodo al píxel no-agua más cercano (proxy de orilla/costa).
    non_water = np.argwhere(~permanent_water)
    if non_water.size == 0:
        return np.zeros(len(grid_rc), dtype=np.float32)
    # Muestra de borde para mantener cálculo instantáneo sin dependencias extra.
    padded = np.pad(permanent_water, 1, mode="constant", constant_values=False)
    is_shore = (~permanent_water) & (
        padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    )
    shore_pts = np.argwhere(is_shore).astype(np.float32)
    if shore_pts.size == 0:
        shore_pts = non_water.astype(np.float32)
    diff = grid_rc[:, None, :] - shore_pts[None, :, :]
    return np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=1)).astype(np.float32)


def build_nodes_from_clips(
    clips_index_path,
    open_meteo_dir,
    *,
    block_size=10,
    min_block_water_fraction=0.5,
    min_temporal_coverage=0.6,
    target_index="ndci",
    min_boa=0.002,
    include_all_bands=True,
):
    # Agrega píxeles de 20 m en bloques (10x10 = 200 m) sobre agua permanente.
    if target_index not in ("ndci", "mci"):
        raise ValueError(f"target_index inválido: {target_index!r}. Usar 'ndci' o 'mci'.")
    index = json.loads(Path(clips_index_path).read_text(encoding="utf-8"))
    entries = sorted(index.get("months", []), key=lambda e: e["month"])
    if not entries:
        raise ValueError("El índice de recortes mensuales está vacío.")

    meteo = load_open_meteo_monthly(open_meteo_dir)
    months, ndci_maps, mci_maps, band_maps, water_maps = [], [], [], [], []
    ref_grid, avail_bands = None, None
    for entry in entries:
        ym = entry["month"]
        if ym not in meteo:
            continue
        with rasterio.open(entry["bands"]) as ds:
            grid = (ds.crs, ds.transform, ds.height, ds.width)
            if ref_grid is None:
                ref_grid = grid
                avail_bands = [b for b in BANDS_20M if b in ds.descriptions]
            elif grid != ref_grid:
                raise ValueError(f"La malla del mes {ym} no coincide con la referencia.")
            descs = list(ds.descriptions)
            b04 = ds.read(descs.index("B04") + 1).astype(np.float32)
            b05 = ds.read(descs.index("B05") + 1).astype(np.float32)
            b06 = ds.read(descs.index("B06") + 1).astype(np.float32) if "B06" in descs else np.full_like(b04, np.nan)
            if include_all_bands:
                b_stack = np.stack([ds.read(descs.index(b) + 1).astype(np.float32) for b in avail_bands], axis=0)
        with rasterio.open(entry["water_mask"]) as wds:
            water = wds.read(1) == 1
        ndci, mci = compute_ndci_mci(b04, b05, b06, water, min_boa=min_boa)
        valid = np.isfinite(ndci) if target_index == "ndci" else np.isfinite(mci)
        months.append(ym)
        ndci_maps.append(ndci)
        mci_maps.append(mci)
        water_maps.append(valid)
        if include_all_bands:
            band_maps.append(b_stack)

    if not months:
        raise ValueError("No hay meses comunes entre recortes satelitales y Open-Meteo.")

    crs, transform, height, width = ref_grid
    ndci_stack = np.stack(ndci_maps)   # (T, H, W)
    mci_stack = np.stack(mci_maps)     # (T, H, W)
    water_stack = np.stack(water_maps) # (T, H, W)
    band_stack = np.stack(band_maps) if include_all_bands else None  # (T, B, H, W)
    permanent_water = water_stack.mean(axis=0) >= min_temporal_coverage

    t_len = len(months)
    min_px = max(1, int(block_size * block_size * 0.25))
    node_coords, node_rc, node_ndci, node_mci, node_bands = [], [], [], [], []
    for r0 in range(0, height - block_size + 1, block_size):
        for c0 in range(0, width - block_size + 1, block_size):
            perm_block = permanent_water[r0:r0 + block_size, c0:c0 + block_size]
            if perm_block.mean() < min_block_water_fraction:
                continue
            b_ndci = ndci_stack[:, r0:r0 + block_size, c0:c0 + block_size]
            b_mci = mci_stack[:, r0:r0 + block_size, c0:c0 + block_size]
            s_ndci = np.full(t_len, np.nan, dtype=np.float32)
            s_mci = np.full(t_len, np.nan, dtype=np.float32)
            s_bands = np.full((t_len, len(avail_bands)), np.nan, dtype=np.float32) if include_all_bands else None
            for t in range(t_len):
                vn = b_ndci[t][np.isfinite(b_ndci[t])]
                if vn.size >= min_px:
                    s_ndci[t] = float(np.median(vn))
                vm = b_mci[t][np.isfinite(b_mci[t])]
                if vm.size >= min_px:
                    s_mci[t] = float(np.median(vm))
                if include_all_bands:
                    sub = band_stack[t, :, r0:r0 + block_size, c0:c0 + block_size]
                    for bi in range(len(avail_bands)):
                        vb = sub[bi][np.isfinite(sub[bi])]
                        if vb.size >= min_px:
                            s_bands[t, bi] = float(np.median(vb))
            primary = s_ndci if target_index == "ndci" else s_mci
            if np.isfinite(primary).mean() < min_temporal_coverage:
                continue
            rc_y, rc_x = r0 + block_size / 2.0, c0 + block_size / 2.0
            utm_x, utm_y = transform * (rc_x, rc_y)
            node_coords.append([utm_x, utm_y])
            node_rc.append([rc_y, rc_x])
            node_ndci.append(s_ndci)
            node_mci.append(s_mci)
            if include_all_bands:
                node_bands.append(s_bands)

    if not node_ndci:
        raise ValueError("No se encontraron nodos de agua permanente con los umbrales dados.")

    ndci_mat = np.stack(node_ndci, axis=1)  # (T, N)
    mci_mat = np.stack(node_mci, axis=1)    # (T, N)
    target = ndci_mat if target_index == "ndci" else mci_mat
    aux_index = mci_mat if target_index == "ndci" else ndci_mat
    aux_name = "mci" if target_index == "ndci" else "ndci"
    observed = np.isfinite(target)
    coords = np.array(node_coords, dtype=np.float32)
    grid_rc = np.array(node_rc, dtype=np.float32)
    shore_dist = _shore_distance_px(permanent_water, grid_rc)  # (N,)
    n_nodes = target.shape[1]

    # Features por nodo y mes: [target_t, aux_index_t, is_observed, (bandas BOA), shore_dist, 6 clima, sin/cos].
    meteo_mat = np.stack([meteo[m] for m in months])
    month_nums = np.array([int(m.split("-")[1]) for m in months], dtype=np.float32)
    sin_m = np.sin(2.0 * np.pi * month_nums / 12.0)[:, None]
    cos_m = np.cos(2.0 * np.pi * month_nums / 12.0)[:, None]
    global_feats = np.concatenate([meteo_mat, sin_m, cos_m], axis=1)
    global_broadcast = np.broadcast_to(global_feats[:, None, :], (t_len, n_nodes, global_feats.shape[1]))
    shore_broadcast = np.broadcast_to(shore_dist[None, :, None], (t_len, n_nodes, 1))
    obs_flag = observed.astype(np.float32)[:, :, None]

    parts = [target[:, :, None], aux_index[:, :, None], obs_flag]
    feature_names = [target_index, aux_name, "is_observed"]
    if include_all_bands:
        bands_mat = np.stack(node_bands, axis=1)  # (T, N, B)
        parts.append(bands_mat)
        feature_names.extend(avail_bands)
    parts.extend([shore_broadcast, global_broadcast])
    feature_names.extend(["shore_dist_px", *METEO_COLUMNS, "month_sin", "month_cos"])
    features = np.concatenate(parts, axis=2).astype(np.float32)

    return {
        "months": months,
        "features": features,
        "target": target,
        "target_index": target_index,
        "observed": observed,
        "coords": coords,
        "grid_rc": grid_rc,
        "shore_dist": shore_dist,
        "permanent_water": permanent_water,
        "feature_names": feature_names,
        "crs": str(crs),
    }
