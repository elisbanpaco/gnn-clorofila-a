# Conserva originales, procedencia e integridad sin sobrescribir descargas completas.

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    path.write_bytes(canonical(value) + b"\n")


class RawStore:
    # Un archivo solo se reutiliza con solicitud, tamaño y SHA-256 coincidentes.
    #
    # Las escrituras se preparan en el mismo filesystem y se publican sin reemplazo.
    # Una interrupción entre archivo y sidecar se detecta, no se oculta como éxito.
    def __init__(self, root: Path):
        self.root = root.resolve()

    def cached(self, relative: str, request: dict) -> Path | None:
        target = (self.root / relative).resolve()
        if not target.is_relative_to(self.root):
            raise ValueError("Destino fuera de data/raw.")
        sidecar = target.with_name(target.name + ".meta.json")
        fingerprint = hashlib.sha256(canonical(request)).hexdigest()
        if target.exists() or sidecar.exists():
            if not target.is_file() or not sidecar.is_file():
                raise ValueError(f"Descarga incompleta sin pareja archivo/metadatos: {relative}.")
            meta = json.loads(sidecar.read_text())
            if (meta.get("request_sha256") != fingerprint or
                    meta.get("bytes") != target.stat().st_size or meta.get("sha256") != digest(target)):
                raise ValueError(f"Conflicto de solicitud o integridad: {relative}. Usar otro destino; no sobrescribir.")
            return target
        return None

    def obtain(self, relative: str, request: dict, writer, validator=None) -> Path:
        existing = self.cached(relative, request)
        if existing is not None:
            return existing
        target = self.root / relative
        sidecar = target.with_name(target.name + ".meta.json")
        fingerprint = hashlib.sha256(canonical(request)).hexdigest()
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".download-", dir=target.parent) as directory:
            pending = Path(directory) / target.name
            writer(pending)
            if not pending.is_file() or pending.stat().st_size == 0:
                raise ValueError(f"No se generó contenido para {relative}.")
            if validator is not None:
                validator(pending)
            meta = {"schema_version": 1, "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    "request": request, "request_sha256": fingerprint,
                    "bytes": pending.stat().st_size, "sha256": digest(pending)}
            pending_meta = Path(directory) / sidecar.name
            write_json(pending_meta, meta)
            os.link(pending, target)  # Atómico, falla si otro proceso ya lo creó.
            os.link(pending_meta, sidecar)
        return target
