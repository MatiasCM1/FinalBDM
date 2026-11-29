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
- Análisis exploratorio de los tres datasets y pruebas piloto de tiempo y memoria en GPU (`notebooks/01` a `06`).
- Corridas completas en 8 semillas de TabPFN-2.5 (360 configuraciones con evaluación ponderada) junto con las referencias de Random Forest y XGBoost sobre la tabla completa.
- Análisis consolidado de ordenamiento, reglas de umbral, comparaciones estadísticas y calibración de probabilidades (`notebooks/07_analisis_completo_8seeds.ipynb`), con tablas y gráficos exportados en `reports/`.

Quedan pendientes el cierre de la redacción final y eventuales corridas adicionales según cómo se defina el documento definitivo.

## Puesta en marcha

Requiere Python 3.10 a 3.13 y, para ejecutar inferencia con TabPFN, una GPU con CUDA junto con `TABPFN_TOKEN` configurado en `.env` (licencia disponible en <https://ux.priorlabs.ai>).

- Instalación en Linux/macOS: `bash scripts/setup.sh`
- Instalación en Windows (PowerShell): `powershell -ExecutionPolicy Bypass -File scripts\setup.ps1`
- Verificación y pruebas rápidas: `python scripts/check_env.py` y `python -m pytest -m "not slow and not gpu"`

Los datasets crudos no se versionan y deben descargarse en `data/raw/` (ver hashes en `data/MANIFEST.md`). Los resultados procesados pueden consultarse directamente en `notebooks/` y `reports/`.
