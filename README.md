# Construcción de contexto y umbrales para TabPFN bajo desbalance extremo

Trabajo Final Integrador de *Bases de Datos Masivas* (UNLu).
Autores: Sebastián Juárez y Matías Cosentino.

## Propósito

En problemas de clasificación binaria con clases muy desbalanceadas (detección de fraude y riesgo crediticio), los modelos fundacionales tabulares como TabPFN operan con un contexto de tamaño acotado (hasta 10.000 filas). Este proyecto estudia empíricamente cómo incide en el rendimiento del modelo la estrategia usada para armar ese contexto frente al ajuste del umbral de decisión, tomando como referencia modelos clásicos (Random Forest y XGBoost) entrenados sobre toda la partición de entrenamiento.

Los experimentos abarcan tres datasets públicos con distintos grados de desbalance y cantidad de variables:

- **Home Credit Default Risk** (307.511 filas, 120 variables, 8,07 % positivos)
- **ULB Credit Card Fraud** (284.807 filas, 30 variables, 0,17 % positivos)
- **IEEE-CIS Fraud Detection** (590.540 filas, 432 variables, 3,50 % positivos)

El flujo sigue un esquema reproducible sin fuga de datos: partición estratificada 60/20/20 en 8 semillas (`0` a `7`), preprocesamiento ajustado solo sobre entrenamiento, armado del contexto (`Uniform`, `Stratified`, `Balanced`, `NearMiss` e `IHT`, para `m` de 1.000, 5.000 y 10.000 filas) y evaluación bajo tres reglas de umbral (`R0 = 0,5`, `R1 = pi_ctx` y `R2` seleccionado en validación según MCC).

## Estado actual

El trabajo se encuentra en curso y el alcance definitivo continúa ajustándose. Hasta el momento está completado lo siguiente:

- Carga validada, particiones estratificadas en 8 semillas y preprocesamiento sin fuga, cubiertos por pruebas automatizadas.
- Análisis exploratorio de los tres datasets, pruebas piloto de tiempo y memoria en GPU y resultados preliminares en semilla 0 (`notebooks/01` a `06`).
- Corridas completas en 8 semillas de TabPFN-2.5 (360 configuraciones con evaluación ponderada) junto con las referencias de Random Forest y XGBoost sobre la tabla completa.
- Análisis consolidado de ordenamiento, reglas de umbral, comparaciones estadísticas y calibración de probabilidades (`notebooks/07_analisis_completo_8seeds.ipynb`), con tablas y gráficos exportados en `reports/`.

Quedan pendientes el cierre de la redacción final y eventuales corridas adicionales según cómo se defina el documento definitivo.

## Puesta en marcha

Requiere Python 3.10 a 3.13 y, para ejecutar inferencia con TabPFN-2.5, una GPU con CUDA junto con `TABPFN_TOKEN` configurado en `.env` (el script de instalación crea `.env` desde `.env.example`; licencia en <https://ux.priorlabs.ai>).

Con `make` (Linux/macOS o Windows con GNU Make; usa `.venv` automáticamente):

| Comando | Qué hace |
|---|---|
| `make setup` | Crea `.venv`, instala PyTorch (`cu128`), dependencias, `pre-commit` y genera `.env` |
| `make check` | Verifica Python, paquetes, GPU/CUDA y `TABPFN_TOKEN` |
| `make test` | Ejecuta las pruebas rápidas (`pytest -m "not slow and not gpu"`) |
| `make lint` / `make fmt` | Revisa o formatea `src/`, `tests/` y `scripts/` con Ruff |
| `make clean` | Limpia cachés y artefactos de build |

Sin `make`:

- **Instalar:** `bash scripts/setup.sh` (Linux/macOS) o `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1` (Windows). Para instalar sin GPU o con otra versión de CUDA, indicar `TORCH_INDEX=cpu` (o `cu126`) en Linux/macOS, o `-TorchIndex cpu` en PowerShell.
- **Activar entorno:** `source .venv/bin/activate` (Linux/macOS) o `.\.venv\Scripts\Activate.ps1` (Windows).
- **Verificar y probar:** `python scripts/check_env.py` (agregar `--tabpfn` para probar inferencia con TabPFN-2.5) y `python -m pytest -m "not slow and not gpu"`.

Los datasets crudos y las predicciones en `results/` no se versionan: los CSV deben descargarse en `data/raw/` (ver hashes en `data/MANIFEST.md`) y las particiones se regeneran con `python scripts/01_make_splits.py`. Los resultados procesados pueden consultarse directamente en `notebooks/` y `reports/`.

## Estructura

- `configs/default.yaml`: parámetros del protocolo (semillas, particiones, tamaños `m`, estrategias y TabPFN).
- `src/tpf/`: librería del proyecto (carga de datos, preprocesamiento, splits, contextos y evaluación).
- `scripts/`: instalación, diagnóstico (`check_env.py`), particiones (`01_make_splits.py`), manifiesto, pilotos y corridas de semilla 0.
- `tests/`: pruebas automatizadas (anti-fuga, splits, contextos y métricas).
- `notebooks/`: EDA, pilotos de hardware y análisis consolidado de 8 semillas.
- `reports/`: tablas (`.csv`/`.md`) y figuras exportadas.
- `data/` y `results/`: datos crudos/particiones y salidas de corridas (no versionados; ver `data/MANIFEST.md`).
