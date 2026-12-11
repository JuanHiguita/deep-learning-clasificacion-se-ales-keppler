# Iteración 2: más datos, GPU y búsqueda amplia (resultado principal)

Resultados: [`docs/RESULTADOS_ITERACION_2.md`](../docs/RESULTADOS_ITERACION_2.md). Guía explicativa: [`docs/Planeta_o_impostor_guia_iteracion_2.pdf`](../docs/Planeta_o_impostor_guia_iteracion_2.pdf). Decisiones: [`specs/014-iteracion-2-datos-ampliados-gpu/spec.md`](../specs/014-iteracion-2-datos-ampliados-gpu/spec.md).

## Qué hay en esta carpeta

| Carpeta o archivo | Contenido |
|---|---|
| `notebooks/` | **Empieza aquí.** Cinco cuadernos por fase, ya ejecutados; no entrenan, leen las evidencias. Solo necesitan numpy, pandas y matplotlib |
| `datos/` | Selección, ejemplos con particiones, dataset (en dos partes) y su guía [`datos/LEEME.md`](datos/LEEME.md) |
| `config/protocolo.json` | El protocolo de la iteración 1 con lote 128 |
| `evidencias/resultados/` | Todas las cifras: protocolo fijo (`m*/`), búsqueda, fusión, fusión exploratoria por AUC, líneas base tabulares y prerregistradas |
| `evidencias/figuras/` | Figuras de los cuadernos y de la guía en PDF |
| `evidencias/registros/` | Registros de cada paso tal como corrió en el PC (estado y salida) |
| `evidencias/prerregistro_declaracion.md` | Hipótesis de la evaluación única, escrita antes de ejecutarla |
| `modelos_finales/<rama>/v1/` | Codificadores elegidos por partición, sus vectores y su manifiesto con SHA-256 |
| `modelos_exploratorios_auc/` | Los mismos, elegidos por AUC (análisis exploratorio, no principal) |

## Los cuadernos, en orden

| Cuaderno | Pregunta |
|---|---|
| `01_datos_y_preprocesamiento` | ¿Con qué datos se entrena y cómo se evita la fuga? |
| `02_arquitecturas` | ¿Qué red lee cada entrada y por qué? |
| `03_busqueda_de_hiperparametros` | ¿Las redes del protocolo eran las mejores? ¿Por qué elegir por NLL? |
| `04_modelos_finales_y_fusion` | ¿Qué modelos quedaron y cómo se combinan? |
| `05_analisis_de_resultados` | ¿La red aprende de la luz y supera al tabular? Errores, calibración, prerregistradas y límites |

Se regeneran con `python scripts/construir_notebooks_it2.py` y `jupyter nbconvert --to notebook --execute --inplace iteracion_2/notebooks/0*.ipynb`.

## Reproducir (Windows con GPU NVIDIA)

Cada paso es un `.bat` que se lanza con doble clic, muestra el progreso en pantalla, deja su registro en `evidencias/registros/` y **se reanuda** donde quedó si se interrumpe.

| Paso | Archivo | Qué hace | Duración medida en el PC del proyecto (RTX 3060 Ti; ver `evidencias/registros/*_estado.txt`) |
|---|---|---|---|
| 0 | (una vez, con el entorno `.venv` de la iteración 1) `python -I src/comun/seleccion_ampliada.py --koi data/koi_dr25.csv --salida iteracion_2/datos/seleccion.csv` y `python -I src/comun/construir_ejemplos.py --seleccion iteracion_2/datos/seleccion.csv --koi data/koi_dr25.csv --acumulada data/koi_cumulative.csv --salida iteracion_2/datos/ejemplos.csv` | Selección y particiones (ya están en el repositorio) | Segundos |
| 1 | `1_preparar_gpu_y_descargar.bat` | Entorno `.venv_gpu` (PyTorch con CUDA), comprobación de la GPU y descarga de 61.714 curvas de luz (unos 26 GB) | ≈ 2,3 h (incluye la instalación) |
| 2 | `2_construir_dataset.bat` | Extrae las entradas de las ramas (o usa `python iteracion_2/datos/unir_dataset.py` con las partes versionadas) | ≈ 20 min |
| 3 | `3_protocolo_fijo_gpu.bat` | Las cinco redes con el protocolo de la iteración 1 (referencia) | ≈ 2,7 h |
| 4 | `4_busqueda_gpu.bat` | Prueba de humo y búsqueda de 12 configuraciones por red | ≈ 20 h (incluye un apagado del equipo) |
| 5 | `5_fusion_gpu.bat` | Sensibilidad NLL/AUC, elección y exportación de modelos, fusiones y comparación con los tabulares | ≈ 1 h |
| 6 | `6_prerregistrados_gpu.bat` | Ensayo general y evaluación **única** de las prerregistradas (se niega a repetirse) | ≈ 1 min |

Las líneas base tabulares se calcularon con `python -I src/comun/lineas_base_tabulares.py --ejemplos iteracion_2/datos/ejemplos.csv --koi data/koi_dr25.csv --acumulada data/koi_cumulative.csv --salida iteracion_2/evidencias/resultados/lineas_base_tabulares`.

En GPU el entrenamiento no se reproduce bit a bit; por eso cada modelo se guardó al entrenarlo. Los modelos de cada configuración de la búsqueda (1,1 GB) no se versionan.
