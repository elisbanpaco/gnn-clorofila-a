# Lee la configuración y prepara los parámetros compartidos de adquisición.

from dataclasses import dataclass
from datetime import date
import json
from pathlib import Path

import yaml

from gnn_platform.shared.validation import validate_aoi, validate_dates, validate_points


DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs/config.yaml"


def load_config(path: Path) -> tuple[dict, dict, Path]:
    config_path = path.resolve()
    config = yaml.safe_load(config_path.read_text())
    dataset_path = config_path.parent / config["dataset"]
    return config, yaml.safe_load(dataset_path.read_text()), dataset_path.parent


@dataclass
class RunContext:
    config: dict
    dataset: dict
    start: str
    end: str
    aoi: dict | None
    points: list
    output: Path
    max_items: int
    max_scenes: int


def read_geometry(configured_path, base):
    return json.loads((base / configured_path).read_text()) if configured_path else None


def year_intervals(start: str, end: str):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    for year in range(first.year, last.year + 1):
        yield max(first, date(year, 1, 1)).isoformat(), min(last, date(year, 12, 31)).isoformat()


def prepare_context(config_path=DEFAULT_CONFIG, *, load_points=False):
    config_path = Path(config_path).resolve()
    config, dataset, base = load_config(config_path)
    start, end = dataset["start_date"], dataset["end_date"]
    validate_dates(start, end)
    document = read_geometry(dataset.get("aoi_geojson"), base)
    if document is None:
        raise ValueError("Configurar aoi_geojson en configs/dataset/titicaca.yaml con el área confirmada.")
    aoi = validate_aoi(document)
    points_document = read_geometry(dataset.get("meteorology_points_geojson"), base) if load_points else None
    points = validate_points(points_document, aoi) if points_document else []
    output = (config_path.parent / config["output_root"]).resolve()
    satellite = dataset["satellite"]
    return RunContext(config, dataset, start, end, aoi, points, output,
                      satellite["max_catalog_items"], satellite["max_download_scenes"])
