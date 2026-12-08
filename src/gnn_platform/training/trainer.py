# Entrenador común con semilla fija, pérdida MSE enmascarada y early stopping en validación.
import copy
import numpy as np
import torch

from gnn_platform.evaluation.metrics import compute_metrics


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _masked_mse(pred, target, mask):
    valid = mask & torch.isfinite(target)
    if not valid.any():
        return pred.sum() * 0.0
    diff = pred[valid] - target[valid]
    return torch.mean(diff * diff)


def train_and_evaluate(
    model,
    splits,
    adj_norm,
    *,
    epochs=120,
    lr=1e-3,
    weight_decay=1e-4,
    patience=20,
    seed=42,
):
    set_seed(seed)
    device = torch.device("cpu")
    model = model.to(device)
    adj_t = torch.tensor(adj_norm, dtype=torch.float32, device=device)

    def to_tensors(split):
        x = torch.tensor(split["x"], dtype=torch.float32, device=device)
        y = torch.tensor(np.nan_to_num(split["y"], nan=0.0), dtype=torch.float32, device=device)
        m = torch.tensor(split["mask"], dtype=torch.bool, device=device)
        return x, y, m

    x_tr, y_tr, m_tr = to_tensors(splits["train"])
    x_va, y_va, m_va = to_tensors(splits["val"])
    x_te, _, _ = to_tensors(splits["test"])

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val, best_state, stale = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred_tr = model(x_tr, adj_t)
        loss_tr = _masked_mse(pred_tr, y_tr, m_tr)
        loss_tr.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_va = model(x_va, adj_t)
            loss_va = float(_masked_mse(pred_va, y_va, m_va).item())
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
        pred_va_np = model(x_va, adj_t).cpu().numpy()
        pred_te_np = model(x_te, adj_t).cpu().numpy()

    return {
        "best_val_mse": best_val,
        "epochs_ran": epoch,
        "val_metrics": compute_metrics(splits["val"]["y"], pred_va_np, splits["val"]["mask"]),
        "test_metrics": compute_metrics(splits["test"]["y"], pred_te_np, splits["test"]["mask"]),
        "test_predictions": pred_te_np,
    }
