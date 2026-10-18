# Ejecuta los tres pipelines de adquisición como programas independientes.
from pathlib import Path
import subprocess
import sys

SRC = Path(__file__).resolve().parents[2]


def run_step(pipeline):
    print(f"Ejecutando: {pipeline}", flush=True)
    subprocess.run([sys.executable, str(pipeline)], cwd=SRC.parent, check=True)


def main():
    # Para omitir una fuente, comentar su mensaje y su llamada.
    print("[1/3] Adquisición satelital", flush=True)
    run_step(SRC / "data-satelital/00_pipeline.py")

    print("[2/3] Adquisición de ERA5-Land", flush=True)
    run_step(SRC / "data-ERA5-Land/00_pipeline.py")

    print("[3/3] Adquisición de Open-Meteo", flush=True)
    run_step(SRC / "data-open-meteo/00_pipeline.py")
    print("Adquisición de datos completada.", flush=True)


if __name__ == "__main__":
    main()
