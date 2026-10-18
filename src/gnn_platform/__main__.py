# Permite ejecutar el pipeline con python -m gnn_platform.
# Importar el paquete no inicia descargas ni otros procesos.
from gnn_platform.pipelines.acquire_data_pipeline import main

if __name__ == "__main__":
    main()
