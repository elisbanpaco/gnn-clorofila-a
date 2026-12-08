# Descarga y recorta en flujo 1 escena Sentinel-2 L2A despejada por mes (2015-10 a 2025-12).
from importlib import import_module
import json
from pathlib import Path
import sys
import tempfile
from uuid import UUID

from gnn_platform.preprocessing.safe_extractor import extract_safe_clip
from gnn_platform.shared.configuration import prepare_context
from gnn_platform.shared.http_client import HttpClient
from gnn_platform.shared.storage import write_json
from gnn_platform.shared.validation import safe_name

PROJECT_ROOT = Path(__file__).resolve().parents[3]
START_MONTH = "2015-10"
END_MONTH = "2025-12"
OUTPUT_DIR = PROJECT_ROOT / "data/interim/satellite/clips"
ERODE_PIXELS = 2
NDWI_MIN = 0.0


def _load_satellite_module(name):
    folder = str(PROJECT_ROOT / "src/data-satelital")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return import_module(name)


def _cloud_cover(product):
    for attr in product.get("Attributes") or []:
        if attr.get("Name") == "cloudCover":
            return float(attr["Value"])
    return 100.0


def select_clearest_product(products):
    # Elige la escena en línea con menor nubosidad global; desempata por fecha y UUID.
    online = [p for p in products if p.get("Online") is not False and "_MSIL2A_" in p.get("Name", "")]
    if not online:
        return None
    return min(online, key=lambda p: (_cloud_cover(p), p["ContentDate"]["Start"], p["Id"]))


def list_monthly_candidates(raw_root, start_month=START_MONTH, end_month=END_MONTH):
    # Lee los catálogos mensuales locales y selecciona la mejor escena candidata por mes.
    base = Path(raw_root) / "satellite/copernicus/sentinel-2-l2a"
    selected = []
    for item_file in sorted(base.glob("*/*/*/items.json")):
        year, month = item_file.parts[-4], item_file.parts[-3]
        ym = f"{year}-{month}"
        if not (start_month <= ym <= end_month):
            continue
        products = json.loads(item_file.read_text(encoding="utf-8")).get("products", [])
        best = select_clearest_product(products)
        if best is not None:
            selected.append((ym, best))
    return selected


def process_month(ym, product, context, client, auth, output_dir, *, erode_pixels=ERODE_PIXELS, ndwi_min=NDWI_MIN):
    year, month = ym.split("-")
    name = safe_name(product["Name"])
    clip_dir = Path(output_dir) / year / month / name
    meta_path = clip_dir / "metadata.json"
    if meta_path.is_file() and (clip_dir / "bands.tif").is_file():
        return json.loads(meta_path.read_text(encoding="utf-8")), "cached"

    # Si ya existe el SAFE ZIP original en data/raw/, reutilizarlo sin volver a descargar.
    raw_zip = context.output / f"satellite/copernicus/sentinel-2-l2a/{year}/{month}/{name}.zip"
    if raw_zip.is_file():
        summary = extract_safe_clip(raw_zip, context.aoi, clip_dir, erode_pixels=erode_pixels, ndwi_min=ndwi_min)
        return summary, "extracted_local"

    validate_product = _load_satellite_module("03_validacion").validate_product
    download_base = _load_satellite_module("02_descarga").DOWNLOAD
    identifier = str(UUID(product["Id"]))
    tmp_root = Path(output_dir) / ".tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root, prefix=f"{ym}-") as tmp_dir:
        tmp_zip = Path(tmp_dir) / f"{name}.zip"
        client.download(f"{download_base}({identifier})/$value", tmp_zip, headers=auth.headers())
        validate_product(tmp_zip, product)
        summary = extract_safe_clip(tmp_zip, context.aoi, clip_dir, erode_pixels=erode_pixels, ndwi_min=ndwi_min)
    return summary, "downloaded_and_clipped"


def run_monthly_clips(start_month=START_MONTH, end_month=END_MONTH, output_dir=OUTPUT_DIR, limit=None):
    context = prepare_context()
    candidates = list_monthly_candidates(context.output, start_month, end_month)
    if limit is not None:
        candidates = candidates[:limit]
    CopernicusAuth = _load_satellite_module("01_autenticacion").CopernicusAuth
    client = HttpClient(context.config["http"])
    auth = CopernicusAuth(client)
    index_path = Path(output_dir) / "index.json"
    records = {}
    if index_path.is_file():
        for entry in json.loads(index_path.read_text(encoding="utf-8")).get("months", []):
            records[entry["month"]] = entry
    try:
        total = len(candidates)
        for idx, (ym, product) in enumerate(candidates, start=1):
            cc = _cloud_cover(product)
            print(f"[{idx}/{total}] {ym}: {product['Name']} (cloud={cc:.1f}%)", flush=True)
            summary, status = process_month(ym, product, context, client, auth, output_dir)
            print(f"  -> {status} | agua={summary['valid_water_pixels']} px | NDCI={summary['ndci_median']}", flush=True)
            records[ym] = {
                "month": ym,
                "scene_id": summary["scene_id"],
                "datetime": summary["datetime"],
                "cloud_cover_scene": cc,
                "valid_water_pixels": summary["valid_water_pixels"],
                "ndci_median": summary["ndci_median"],
                "bands": summary["outputs"]["bands"],
                "water_mask": summary["outputs"]["water_mask"],
                "scl": summary["outputs"]["scl"],
            }
            write_json(index_path, {
                "start_month": start_month,
                "end_month": end_month,
                "count": len(records),
                "months": [records[k] for k in sorted(records)],
            })
    finally:
        client.close()
    print(f"Recortes mensuales guardados en {output_dir} ({len(records)} meses).", flush=True)
    return index_path


def main():
    run_monthly_clips()


if __name__ == "__main__":
    main()
