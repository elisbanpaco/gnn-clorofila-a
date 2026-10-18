# Carga los módulos de fuentes independientes sin mezclar sus importaciones locales.
import importlib.util
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
LOCAL_MODULES = ('00_pipeline', '01_autenticacion', '01_descarga', '02_descarga', '02_validacion', '03_procesamiento', '03_validacion', '04_preprocesamiento')


def load_source(folder, module):
    directory = SRC / folder
    previous = {name: sys.modules.pop(name) for name in LOCAL_MODULES if name in sys.modules}
    sys.path.insert(0, str(directory))
    try:
        spec = importlib.util.spec_from_file_location(f"source_{folder}_{module}", directory / f"{module}.py")
        loaded = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loaded)
        return loaded
    finally:
        sys.path.remove(str(directory))
        for name in LOCAL_MODULES:
            sys.modules.pop(name, None)
        sys.modules.update(previous)
