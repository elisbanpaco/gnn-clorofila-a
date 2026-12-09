# App interactiva de validación ciega en TEST (18 meses: 2024-07 a 2025-12) — Bahía Interior de Puno.
from pathlib import Path
import sys

import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from gnn_platform.evaluation.metrics import compute_metrics
from gnn_platform.inference.model_loader import MODEL_LABELS, load_test_bundle
from gnn_platform.inference.predictor import predict_single_test_month, predict_test_all_months

GRAPH_NPZ = ROOT / "data/graphs/mci/bahia_puno_graph.npz"
CKPT_DIR = ROOT / "artifacts/checkpoints/mci_w12"
MODELS_ORDER = ("stgat", "stgcn", "tcn", "gru", "lstm")

st.set_page_config(page_title="GNN Clorofila-a — Bahía de Puno", layout="wide")


@st.cache_resource
def _get_bundle():
    return load_test_bundle(GRAPH_NPZ, CKPT_DIR)


@st.cache_data
def _get_all_model_preds(seed_key):
    bundle = _get_bundle()
    return {m: predict_test_all_months(bundle, m, seed=seed_key) for m in MODELS_ORDER}


def _make_bay_map(lons, lats, values, title, cmin, cmax, *, edge_index=None, show_edges=False, colorscale="Viridis", unit="MCI"):
    fig = go.Figure()

    if show_edges and edge_index is not None:
        ex, ey = [], []
        src, dst = edge_index[0], edge_index[1]
        for i, j in zip(src, dst):
            if i < j:
                ex.extend([float(lons[i]), float(lons[j]), None])
                ey.extend([float(lats[i]), float(lats[j]), None])
        fig.add_trace(
            go.Scattermap(
                lon=ex,
                lat=ey,
                mode="lines",
                line={"width": 1, "color": "rgba(255,255,255,0.35)"},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    valid = np.isfinite(values)
    hover = [
        f"Nodo #{i}<br>Lat: {lats[i]:.5f}, Lon: {lons[i]:.5f}<br>{unit}: {values[i]:.5f}"
        if valid[i]
        else f"Nodo #{i}<br>Sin observación (nube)"
        for i in range(len(values))
    ]
    fig.add_trace(
        go.Scattermap(
            lon=lons[valid],
            lat=lats[valid],
            mode="markers",
            marker={
                "size": 11,
                "color": values[valid],
                "colorscale": colorscale,
                "cmin": cmin,
                "cmax": cmax,
                "opacity": 0.9,
                "colorbar": {"title": unit, "thickness": 14},
            },
            text=[hover[i] for i in range(len(values)) if valid[i]],
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=title,
        map={
            "style": "carto-positron",
            "center": {"lat": float(np.mean(lats)), "lon": float(np.mean(lons))},
            "zoom": 12.1,
        },
        margin={"l": 0, "r": 0, "t": 36, "b": 0},
        height=470,
    )
    return fig


def main():
    st.title("Predicción Espacio-Temporal de Clorofila-a (MCI) — Bahía Interior de Puno")
    st.caption(
        "Evaluación estrictamente sobre el conjunto de TEST (18 meses nunca vistos: 2024-07 a 2025-12). "
        "Entrada: ventana W=12 meses reales previos → predicción del mes siguiente sobre 264 nodos (200×200 m). "
        "Nota: MCI es un proxy satelital de clorofila-a (no concentración calibrada en mg/L)."
    )

    bundle = _get_bundle()
    months = bundle["test_months"]

    with st.sidebar:
        st.header("Controles de prueba (TEST)")
        selected_month = st.selectbox("Mes objetivo a predecir (18 meses de TEST)", months, index=len(months) - 6)
        selected_model = st.selectbox(
            "Modelo de Deep Learning",
            MODELS_ORDER,
            format_func=lambda k: MODEL_LABELS[k],
        )
        seed_opt = st.selectbox(
            "Semilla entrenada",
            ["ensemble", "42", "7", "123"],
            format_func=lambda s: "Promedio 3 semillas (42, 7, 123)" if s == "ensemble" else f"Semilla {s}",
        )
        show_edges = st.checkbox("Mostrar aristas del grafo (k=6 sobre agua)", value=False)
        show_delta = st.checkbox("Mostrar mapa de incremento (Δ = Predicho − Mes anterior)", value=False)

    res = predict_single_test_month(bundle, selected_model, selected_month, seed=seed_opt)
    lons, lats = bundle["lons"], bundle["lats"]
    yp, yt, mask = res["y_pred"], res["y_true"], res["mask"]
    yt_masked = np.where(mask, yt, np.nan)

    # Misma escala de color para comparación visual justa entre predicción y realidad.
    both = np.concatenate([yp[np.isfinite(yp)], yt_masked[np.isfinite(yt_masked)]])
    cmin = float(np.percentile(both, 2)) if both.size else 0.0
    cmax = float(np.percentile(both, 98)) if both.size else 0.02

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            _make_bay_map(
                lons,
                lats,
                yp,
                f"Predicción a ciegas — {MODEL_LABELS[selected_model]} ({selected_month})",
                cmin,
                cmax,
                edge_index=bundle["edge_index"],
                show_edges=show_edges,
            ),
            use_container_width=True,
        )
    with col_right:
        st.plotly_chart(
            _make_bay_map(
                lons,
                lats,
                yt_masked,
                f"Valor real observado Sentinel-2 ({selected_month})",
                cmin,
                cmax,
                edge_index=bundle["edge_index"],
                show_edges=show_edges,
            ),
            use_container_width=True,
        )

    if show_delta:
        delta = res["delta"]
        lim = float(np.percentile(np.abs(delta[np.isfinite(delta)]), 95)) or 0.005
        st.plotly_chart(
            _make_bay_map(
                lons,
                lats,
                delta,
                f"Incremento predicho (Δ = {selected_month} − mes anterior) — Rojo: sube clorofila",
                -lim,
                lim,
                colorscale="RdBu_r",
                unit="Δ MCI",
            ),
            use_container_width=True,
        )

    # Métricas exactas del mes elegido
    st.subheader(f"Métricas del mes {selected_month} — {MODEL_LABELS[selected_model]}")
    mm = res["month_metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("RMSE (mes)", f"{mm['rmse']:.5f}" if mm["rmse"] is not None else "N/A")
    c2.metric("MAE (mes)", f"{mm['mae']:.5f}" if mm["mae"] is not None else "N/A")
    c3.metric("R² (mes)", f"{mm['r2']:+.4f}" if mm["r2"] is not None else "N/A")
    c4.metric("Nodos evaluados", f"{mm['n_eval']} / {len(yp)}")

    # Comparación de los 5 modelos en el mes elegido y en todo el conjunto de TEST (18 meses)
    st.subheader("Comparación de los 5 modelos (mes seleccionado y promedio global en los 18 meses de TEST)")
    all_preds = _get_all_model_preds(seed_opt)
    m_idx = months.index(selected_month)
    rows = []
    for m_key in MODELS_ORDER:
        p_all = all_preds[m_key]
        m_mes = compute_metrics(
            p_all["y_true"][m_idx][None, :],
            p_all["y_pred"][m_idx][None, :],
            p_all["mask"][m_idx][None, :],
        )
        m_glob = p_all["global_metrics"]
        rows.append(
            {
                "Modelo": MODEL_LABELS[m_key],
                f"RMSE ({selected_month})": round(m_mes["rmse"], 5) if m_mes["rmse"] is not None else None,
                f"MAE ({selected_month})": round(m_mes["mae"], 5) if m_mes["mae"] is not None else None,
                f"R² ({selected_month})": round(m_mes["r2"], 4) if m_mes["r2"] is not None else None,
                "RMSE Test (18m)": round(m_glob["rmse"], 5),
                "MAE Test (18m)": round(m_glob["mae"], 5),
                "R² Test (18m)": round(m_glob["r2"], 4),
            }
        )
    # Añadir línea base aritmética de Persistencia
    y_prev_all = all_preds["stgat"]["y_prev"]
    y_true_all = all_preds["stgat"]["y_true"]
    mask_all = all_preds["stgat"]["mask"]
    p_mes = compute_metrics(y_true_all[m_idx][None, :], y_prev_all[m_idx][None, :], mask_all[m_idx][None, :])
    p_glob = compute_metrics(y_true_all, y_prev_all, mask_all)
    rows.append(
        {
            "Modelo": "Persistencia (referencia)",
            f"RMSE ({selected_month})": round(p_mes["rmse"], 5) if p_mes["rmse"] is not None else None,
            f"MAE ({selected_month})": round(p_mes["mae"], 5) if p_mes["mae"] is not None else None,
            f"R² ({selected_month})": round(p_mes["r2"], 4) if p_mes["r2"] is not None else None,
            "RMSE Test (18m)": round(p_glob["rmse"], 5),
            "MAE Test (18m)": round(p_glob["mae"], 5),
            "R² Test (18m)": round(p_glob["r2"], 4),
        }
    )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    # Top-10 nodos críticos (mayor concentración predicha) para identificación de zonas
    st.subheader(f"Top-10 nodos críticos en {selected_month} (zonas de mayor concentración MCI)")
    valid_idx = np.where(mask & np.isfinite(yt))[0]
    top_pred = valid_idx[np.argsort(yp[valid_idx])[::-1][:10]]
    top_real_set = set(valid_idx[np.argsort(yt[valid_idx])[::-1][:10]].tolist())
    hits = sum(1 for i in top_pred if int(i) in top_real_set)
    st.caption(f"Coincidencia espacial en el Top-10 más alto: **{hits}/10** nodos coinciden con el Top-10 real observado.")
    top_rows = [
        {
            "Nodo": int(i),
            "Latitud": round(float(lats[i]), 5),
            "Longitud": round(float(lons[i]), 5),
            "MCI Predicho": round(float(yp[i]), 5),
            "MCI Real": round(float(yt[i]), 5),
            "Error (Pred−Real)": round(float(yp[i] - yt[i]), 5),
            "En Top-10 Real": "Sí" if int(i) in top_real_set else "No",
        }
        for i in top_pred
    ]
    st.dataframe(top_rows, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
