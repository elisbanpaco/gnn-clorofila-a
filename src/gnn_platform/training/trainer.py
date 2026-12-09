# Entrenador común con semilla fija, Huber Loss enmascarada, AdamW, Cosine LR y early stopping.
import copy
import inspect
import numpy as np
import torch
from torch.nn import functional as F

from gnn_platform.evaluation.metrics import compute_metrics


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _masked_loss(pred, target, mask, *, loss_fn="huber", huber_delta=0.15):
    valid = mask & torch.isfinite(target)
    if not valid.any():
        return pred.sum() * 0.0
    p, t = pred[valid], target[valid]
    if loss_fn == "mse":
        return torch.mean((p - t) ** 2)
    return F.huber_loss(p, t, delta=huber_delta)


def _forward(model, x, adj_t, edge_index_t, edge_attr_t, accepts_edges):
    if accepts_edges:
        return model(x, adj_t, edge_index=edge_index_t, edge_attr=edge_attr_t)
    return model(x, adj_t)


def train_and_evaluate(
    model,
    splits,
    adj_norm,
    *,
    edge_index=None,
    edge_attr=None,
    epochs=150,
    lr=1e-3,
    weight_decay=1e-4,
    patience=20,
    loss_fn="huber",
    huber_delta=1.0,
    seed=42,
    device=None,
):
    set_seed(seed)
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    adj_t = torch.tensor(adj_norm, dtype=torch.float32, device=dev)
    ei_t = torch.tensor(edge_index, dtype=torch.long, device=dev) if edge_index is not None else None
    ea_t = torch.tensor(edge_attr, dtype=torch.float32, device=dev) if edge_attr is not None else None
    accepts_edges = "edge_index" in inspect.signature(model.forward).parameters

    # Normalizar target solo con entrenamiento para estabilidad numérica (especialmente en MCI ~0.005).
    y_tr_raw = splits["train"]["y"]
    m_tr_raw = splits["train"]["mask"] & np.isfinite(y_tr_raw)
    y_mean = float(np.mean(y_tr_raw[m_tr_raw])) if m_tr_raw.any() else 0.0
    y_std = float(np.std(y_tr_raw[m_tr_raw])) if m_tr_raw.any() else 1.0
    if y_std < 1e-6:
        y_std = 1.0

    def to_tensors(split):
        x = torch.tensor(split["x"], dtype=torch.float32, device=dev)
        y_norm = (np.nan_to_num(split["y"], nan=y_mean) - y_mean) / y_std
        y = torch.tensor(y_norm, dtype=torch.float32, device=dev)
        m = torch.tensor(split["mask"], dtype=torch.bool, device=dev)
        return x, y, m

    x_tr, y_tr, m_tr = to_tensors(splits["train"])
    x_va, y_va, m_va = to_tensors(splits["val"])
    x_te, _, _ = to_tensors(splits["test"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    best_val, best_state, stale = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred_tr = _forward(model, x_tr, adj_t, ei_t, ea_t, accepts_edges)
        loss_tr = _masked_loss(pred_tr, y_tr, m_tr, loss_fn=loss_fn, huber_delta=huber_delta)
        loss_tr.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            pred_va = _forward(model, x_va, adj_t, ei_t, ea_t, accepts_edges)
            loss_va = float(_masked_loss(pred_va, y_va, m_va, loss_fn=loss_fn, huber_delta=huber_delta).item())
        if loss_va < best_val - 1e-6:
            best_val = loss_va
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        pred_va_np = _forward(model, x_va, adj_t, ei_t, ea_t, accepts_edges).cpu().numpy() * y_std + y_mean
        pred_te_np = _forward(model, x_te, adj_t, ei_t, ea_t, accepts_edges).cpu().numpy() * y_std + y_mean

    return {
        "best_val_loss": best_val,
        "epochs_ran": epoch,
        "val_metrics": compute_metrics(splits["val"]["y"], pred_va_np, splits["val"]["mask"]),
        "test_metrics": compute_metrics(splits["test"]["y"], pred_te_np, splits["test"]["mask"]),
        "test_predictions": pred_te_np,
    }
