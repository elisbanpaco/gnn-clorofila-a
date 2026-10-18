# Comparar métodos sobre un mes preparado; editar la ruta para elegir otro piloto.
from pathlib import Path

from gnn_platform.preprocessing.monthly_pilot import load_pilot, run_best, run_median, run_medoid

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / 'data/interim/satellite/pilot/manifest.json'
OUTPUT = ROOT / 'data/interim/satellite/monthly-pilot'


def main():
    print('[1/4] Leyendo escenas alineadas del piloto...', flush=True)
    pilot = load_pilot(MANIFEST)

    print('[2/4] Evaluando la mejor adquisición...', flush=True)
    run_best(pilot, OUTPUT)

    print('[3/4] Evaluando la mediana por banda...', flush=True)
    run_median(pilot, OUTPUT)

    print('[4/4] Evaluando el medoide multibanda...', flush=True)
    run_medoid(pilot, OUTPUT)
    print(f'Comparación guardada en {OUTPUT}. No se ha elegido un método ganador.', flush=True)


if __name__ == '__main__':
    main()
