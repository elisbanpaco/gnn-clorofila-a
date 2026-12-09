# Construye aristas espaciales kNN sobre agua (evitando cruzar tierra/islas) y matriz normalizada.
import numpy as np


def _segment_stays_on_water(rc_a, rc_b, permanent_water, steps=12):
    # Verifica que el segmento entre dos nodos no cruce tierra ni Isla Esteves.
    if permanent_water is None:
        return True
    h, w = permanent_water.shape
    ys = np.linspace(rc_a[0], rc_b[0], steps)
    xs = np.linspace(rc_a[1], rc_b[1], steps)
    ri = np.clip(np.rint(ys).astype(int), 0, h - 1)
    ci = np.clip(np.rint(xs).astype(int), 0, w - 1)
    return bool(permanent_water[ri, ci].all())


def build_spatial_edges(coords, *, k=6, max_distance_m=1000.0, grid_rc=None, permanent_water=None, shore_dist=None):
    # Grafo kNN sobre agua con pesos gaussianos y atributos geométricos/direccionales por arista.
    coords = np.asarray(coords, dtype=np.float32)
    n = len(coords)
    if n < 2:
        raise ValueError("Se requieren al menos 2 nodos para construir aristas.")

    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)

    edges = {}
    for i in range(n):
        order = np.argsort(dist[i])
        added = 0
        for j in order:
            d = float(dist[i, j])
            if not np.isfinite(d) or d > max_distance_m:
                break
            if grid_rc is not None and permanent_water is not None:
                if not _segment_stays_on_water(grid_rc[i], grid_rc[j], permanent_water):
                    continue
            edges[(i, int(j))] = d
            edges[(int(j), i)] = d
            added += 1
            if added >= k:
                break

    if not edges:
        raise ValueError("No se generaron aristas; revisar max_distance_m o máscara de agua.")

    dists = np.array(list(edges.values()), dtype=np.float32)
    sigma = float(np.median(dists)) if np.median(dists) > 0 else 1.0
    shore = np.zeros(n, dtype=np.float32) if shore_dist is None else np.asarray(shore_dist, dtype=np.float32)
    shore_scale = float(np.max(shore)) if np.max(shore) > 0 else 1.0

    src, dst, weights, attrs = [], [], [], []
    for (i, j), d in sorted(edges.items()):
        src.append(i)
        dst.append(j)
        weights.append(float(np.exp(-((d / sigma) ** 2))))
        vec = coords[j] - coords[i]
        u = vec / max(d, 1e-6)
        # [distancia_norm, dir_x, dir_y, gradiente_costa] para atención asimétrica GATv2.
        attrs.append([d / max_distance_m, float(u[0]), float(u[1]), float((shore[j] - shore[i]) / shore_scale)])

    edge_index = np.array([src, dst], dtype=np.int64)
    edge_weight = np.array(weights, dtype=np.float32)
    edge_attr = np.array(attrs, dtype=np.float32)
    adj_norm = normalized_adjacency(n, edge_index, edge_weight)
    return {
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "edge_attr": edge_attr,
        "adj_norm": adj_norm,
        "sigma_m": sigma,
    }


def normalized_adjacency(num_nodes, edge_index, edge_weight):
    # A_hat = D^(-1/2) (A + I) D^(-1/2) para propagación GCN en PyTorch puro.
    adj = np.eye(num_nodes, dtype=np.float32)
    adj[edge_index[0], edge_index[1]] = edge_weight
    deg = adj.sum(axis=1)
    inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0)
    return (inv_sqrt[:, None] * adj * inv_sqrt[None, :]).astype(np.float32)
