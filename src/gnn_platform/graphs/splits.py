# Partición cronológica sin fuga de información, escalado solo con entrenamiento y ventanas temporales.
import numpy as np


def chronological_split_indices(num_months, *, train_ratio=0.70, val_ratio=0.15):
    # Divide índices de meses [0..T-1] estrictamente en orden temporal.
    if num_months < 12:
        raise ValueError(f"Se requieren al menos 12 meses para particionar; hay {num_months}.")
    train_end = max(1, int(round(num_months * train_ratio)))
    val_end = max(train_end + 1, int(round(num_months * (train_ratio + val_ratio))))
    if val_end >= num_months:
        val_end = num_months - 1
    return {
        "train": (0, train_end),
        "val": (train_end, val_end),
        "test": (val_end, num_months),
    }


def fit_scaler(features, train_end):
    # Ajusta media y desviación estándar exclusivamente sobre meses de entrenamiento.
    train_slice = features[:train_end]  # (T_train, N, F)
    mean = np.nanmean(train_slice, axis=(0, 1)).astype(np.float32)
    std = np.nanstd(train_slice, axis=(0, 1)).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return {"mean": mean, "std": std}


def impute_causal(features, train_mean):
    # Imputación causal (forward-fill) y media de entrenamiento para huecos iniciales; nunca mira al futuro.
    filled = features.copy().astype(np.float32)
    t_len, n_nodes, n_feats = filled.shape
    for f in range(n_feats):
        fallback = float(train_mean[f]) if np.isfinite(train_mean[f]) else 0.0
        for n in range(n_nodes):
            last = fallback
            for t in range(t_len):
                if np.isfinite(filled[t, n, f]):
                    last = float(filled[t, n, f])
                else:
                    filled[t, n, f] = last
    return filled


def build_windowed_splits(features, target, observed, *, window=6, horizon=1, train_ratio=0.70, val_ratio=0.15):
    # Genera tensores (S, W, N, F), targets (S, N) y máscaras (S, N) sin fuga temporal.
    t_len = features.shape[0]
    if t_len < window + horizon + 4:
        raise ValueError(f"Serie insuficiente ({t_len} meses) para ventana={window} y horizonte={horizon}.")
    bounds = chronological_split_indices(t_len, train_ratio=train_ratio, val_ratio=val_ratio)
    train_end = bounds["train"][1]
    scaler = fit_scaler(features, train_end)
    imputed = impute_causal(features, scaler["mean"])
    scaled = (imputed - scaler["mean"][None, None, :]) / scaler["std"][None, None, :]

    # Cada muestra predice el mes target_t usando [target_t - horizon - window + 1 .. target_t - horizon].
    splits = {}
    for name, (start, end) in bounds.items():
        xs, ys, ms, t_idx = [], [], [], []
        first_target = max(start, window + horizon - 1)
        for tgt_t in range(first_target, end):
            end_in = tgt_t - horizon + 1
            start_in = end_in - window
            if start_in < 0:
                continue
            xs.append(scaled[start_in:end_in])
            ys.append(target[tgt_t])
            ms.append(observed[tgt_t])
            t_idx.append(tgt_t)
        splits[name] = {
            "x": np.stack(xs).astype(np.float32) if xs else np.empty((0, window, features.shape[1], features.shape[2]), dtype=np.float32),
            "y": np.stack(ys).astype(np.float32) if ys else np.empty((0, features.shape[1]), dtype=np.float32),
            "mask": np.stack(ms).astype(bool) if ms else np.empty((0, features.shape[1]), dtype=bool),
            "target_months_idx": np.array(t_idx, dtype=np.int64),
        }
    return {"splits": splits, "scaler": scaler, "bounds": bounds, "window": window, "horizon": horizon}
