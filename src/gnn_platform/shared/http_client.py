# Mantiene la conexión HTTP, los timeouts y los reintentos de descarga.

from pathlib import Path
from urllib.parse import urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


class HttpClient:
    def __init__(self, options: dict):
        self.timeout = (options["connect_timeout_seconds"], options["read_timeout_seconds"])
        self.session = requests.Session()
        retry = Retry(total=options["retries"], backoff_factor=options["backoff_seconds"],
                      status_forcelist=[429, 500, 502, 503, 504],
                      allowed_methods=frozenset(["GET", "POST"]), respect_retry_after_header=True)
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.headers["User-Agent"] = "gnn-platform/0.1.0 (research acquisition)"

    def request(self, method: str, url: str, **kwargs):
        # No incluir URLs firmadas ni cuerpos de respuesta en errores o logs.
        try:
            response = self.session.request(method, url, timeout=self.timeout, **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            status = exc.response.status_code if exc.response is not None else type(exc).__name__
            raise RuntimeError(f"Solicitud {method} fallida en {urlsplit(url).hostname} ({status}); revisar red/cuota/acceso.") from None

    def json(self, method: str, url: str, **kwargs):
        with self.request(method, url, **kwargs) as response:
            return response.json()

    def download(self, url: str, path: Path, *, headers=None) -> None:
        with self.request("GET", url, stream=True, headers={"Accept-Encoding": "identity", **(headers or {})}) as response:
            expected = response.headers.get("Content-Length")
            size = 0
            with path.open("wb") as stream:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    stream.write(chunk)
                    size += len(chunk)
            if not size or (expected is not None and size != int(expected)):
                raise ValueError("Descarga vacía o truncada; no se publicará el archivo.")

    def close(self):
        self.session.close()
