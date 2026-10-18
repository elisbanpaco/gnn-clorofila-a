# Resume datos diarios validados sin ocultar meses incompletos.
import calendar
from collections import defaultdict
import csv
import json
from pathlib import Path

from gnn_platform.shared.storage import RawStore, digest


def monthly_weather(payload: dict) -> list[dict]:
    # Media/suma solo con todos los días válidos; reporta cobertura por variable.
    daily = payload["daily"]
    groups = defaultdict(list)
    for index, timestamp in enumerate(daily["time"]):
        groups[timestamp[:7]].append(index)
    rows = []
    for month, indices in sorted(groups.items()):
        year, number = map(int, month.split("-"))
        expected = calendar.monthrange(year, number)[1]
        row = {"month": month, "expected_days": expected, "returned_days": len(indices)}
        for variable, values in daily.items():
            if variable == "time":
                continue
            present = [values[i] for i in indices if values[i] is not None]
            row[f"{variable}_valid_days"] = len(present)
            suffix = "sum" if variable in {"precipitation_sum", "shortwave_radiation_sum"} else "mean"
            row[f"{variable}_monthly_{suffix}"] = (
                (sum(present) if suffix == "sum" else sum(present)/expected)
                if len(present) == expected else None
            )
        rows.append(row)
    return rows


def process_downloads(paths, context):
    store = RawStore(context.output.parent / "interim")
    saved = []
    for filename in paths:
        source = Path(filename)
        payload = json.loads(source.read_text())
        rows = monthly_weather(payload)
        point = source.parent.name
        request = {"operation": "monthly_weather_v1", "source_sha256": digest(source),
                   "point_id": point, "daily_units": payload["daily_units"],
                   "missing_policy": "Mes completo por variable o valor faltante"}

        def writer(path):
            with path.open("w", newline="", encoding="utf-8") as stream:
                csv_writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                csv_writer.writeheader()
                csv_writer.writerows(rows)

        relative = f"open-meteo/{point}/{source.stem}_monthly.csv"
        saved.append(store.obtain(relative, request, writer))
    return saved
