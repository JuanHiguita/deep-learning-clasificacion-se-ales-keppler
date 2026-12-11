# Planeta o impostor: clasificación calibrada de señales de tránsito de Kepler

**Red neuronal multirrama que separa planetas reales de falsos positivos leyendo la curva de luz** · Proyecto del curso de Deep Learning · Especialización en Inteligencia Artificial, Universidad Nacional de Colombia · Diciembre de 2026.

**Autores:** Thomas Monnier Granda · Esteban Felipe Genes Noya · Juan Sebastian Higuita Riascos · Alexandra Arias Mazo · Eliel Segura Perez

> **Resultado principal: la iteración 2** (4.547 señales, entrenamiento en GPU). La iteración 1 (245 señales, CPU) se conserva completa como histórico del proceso.

## Por dónde empezar

| Si quieres… | Abre |
|---|---|
| Entender el proyecto y defenderlo (explicaciones, figuras, casos reales, preguntas de jurado y glosario) | [`docs/Planeta_o_impostor_guia_iteracion_2.pdf`](docs/Planeta_o_impostor_guia_iteracion_2.pdf) |
| Ver las cifras de la iteración 2 con sus fuentes | [`docs/RESULTADOS_ITERACION_2.md`](docs/RESULTADOS_ITERACION_2.md) |
| Recorrer el proceso experimental con el código, fase por fase | [`iteracion_2/notebooks/`](iteracion_2/notebooks/) (01 a 05, ya ejecutados) |
| Reproducir la iteración 2 | [`iteracion_2/LEEME.md`](iteracion_2/LEEME.md) |
| Ver cómo se llegó aquí (iteración 1) | [`docs/EXPLICACION_RESULTADOS.md`](docs/EXPLICACION_RESULTADOS.md) y [`docs/GUIA_PASO_A_PASO.md`](docs/GUIA_PASO_A_PASO.md) |

## El resultado en una tabla

AUC planeta vs. falso positivo sobre las **mismas 4.471 señales**, con intervalo del 95 % por *bootstrap* por estrella (`iteracion_2/evidencias/resultados/fusion/comparacion_con_tabulares.json`):

| Modelo | AUC |
|---|---|
| Tabular sin centroide (gradient boosting) | 0,9197 [0,9116; 0,9273] |
| Solo curvas de luz (ramas 1 y 2, nada del catálogo) | 0,9706 [0,9663; 0,9747] |
| Tabular con centroide (gradient boosting) | 0,9892 [0,9863; 0,9917] |
| **Fusión de tres ramas (red multirrama)** | **0,9940 [0,9924; 0,9955]** |

- **La red supera al mejor modelo tabular:** +0,0048 [+0,0025; +0,0073]. Es una diferencia distinguible, pero de milésimas.
- **Aprende de la luz:** sin ningún dato del catálogo, las curvas superan al tabular sin centroide por +0,0510 [+0,0438; +0,0588].
- **Probabilidades confiables:** el error de calibración (ECE) es 0,012, sin recalibrar.
- **Señales que la comunidad reabrió:** evaluadas una sola vez, reciben más probabilidad de planeta que los falsos positivos normales, con A = 0,80 [0,75; 0,84]. No es una validación.

Lo que **no** se puede afirmar (zona habitable, Robovetter, estabilidad de los codificadores, etc.) está en la sección 8 de [`docs/RESULTADOS_ITERACION_2.md`](docs/RESULTADOS_ITERACION_2.md).

## Cómo funciona

```
curvas de luz Kepler ─► limpieza y plegado ─┬─► Rama 1 · CNN 1D sobre las vistas plegadas ──────► 32 ─┐
                                            ├─► Rama 2 · tránsito por tránsito + agregador ─────► 32 ─┼─► cabeza de fusión ─► P(planeta), P(FP), P(sin señal)
                                            └─► Rama 4 · 7 escalares + avisos de faltante ──────► 16 ─┘
                                                Rama 3 · imagen de píxeles (curso de Visión): declarada como ausente, conectable después
```

La rama 2 mira hasta 32 tránsitos con la misma red y los resume con promedio, GRU bidireccional o atención; cada partición eligió uno distinto (empate entre agregadores).

## Qué es de este curso y qué no

| Parte | Origen |
|---|---|
| Ramas 1 (vistas), 2 (tránsitos) y 4 (escalares); fusión; calibración; iteración 2 completa | **Este curso** |
| Rama 3 (imagen de diferencia, CNN 2D) | No participa en la iteración 2. En la iteración 1 se usó congelado el codificador v0 de la demo, anterior a los cursos. El curso de Visión por Computador la desarrolla por separado |
| Tabla de ejemplos, particiones y líneas base tabulares | Base común de los dos cursos |

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

Para leer los cuadernos de la iteración 2 basta con numpy, pandas, matplotlib y Jupyter. El dataset completo está partido en dos; se reconstruye con `python iteracion_2/datos/unir_dataset.py`.

## Reproducir

- **Iteración 2 (principal):** seis `.bat` reanudables en `iteracion_2/` (Windows con GPU NVIDIA). Ver [`iteracion_2/LEEME.md`](iteracion_2/LEEME.md).
- **Iteración 1 (histórico):** `scripts\descargar_recursos.bat`, `scripts\reproducir_todo.bat` y `scripts\experimentos_extra.bat`. Ver [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md), sección 5.

Los datos crudos se descargan de fuentes públicas de NASA (Exoplanet Archive y MAST); las curvas de luz no se versionan.

## Documentos

| Documento | Para qué |
|---|---|
| [`docs/RESULTADOS_ITERACION_2.md`](docs/RESULTADOS_ITERACION_2.md) | Resultado principal, con fuentes y límites |
| [`docs/Planeta_o_impostor_guia_iteracion_2.pdf`](docs/Planeta_o_impostor_guia_iteracion_2.pdf) | Guía explicativa para la presentación |
| [`iteracion_2/LEEME.md`](iteracion_2/LEEME.md) | Mapa de la iteración 2 y cómo reproducirla |
| [`specs/014-iteracion-2-datos-ampliados-gpu/spec.md`](specs/014-iteracion-2-datos-ampliados-gpu/spec.md) | Por qué y cómo se hizo la iteración 2 |
| [`docs/planeacion/BITACORA_DL.md`](docs/planeacion/BITACORA_DL.md) | Estado, decisiones, desviaciones y registro de sesiones |
| [`docs/ARQUITECTURA.md`](docs/ARQUITECTURA.md) | Estructura del repositorio y del modelo |
| [`docs/EXPLICACION_RESULTADOS.md`](docs/EXPLICACION_RESULTADOS.md), [`docs/GUIA_PASO_A_PASO.md`](docs/GUIA_PASO_A_PASO.md), [`docs/AUDITORIA.md`](docs/AUDITORIA.md) | Iteración 1 (histórico) |
| [`docs/planeacion/04_plan_ejecucion_deep_learning.md`](docs/planeacion/04_plan_ejecucion_deep_learning.md) | Plan original, decisiones y protocolo experimental |
| [`.specify/memory/constitution.md`](.specify/memory/constitution.md) | Reglas que no se negocian |
| [`CLAUDE.md`](CLAUDE.md) | Guía para agentes de código |

## Reglas del proyecto, en breve

Sin columnas con fuga (`koi_score`, `koi_fpflag_*`, `koi_pdisposition`). Particiones por estrella. La prueba no decide nada. Prerregistradas apartadas y evaluadas una sola vez. Toda cifra se regenera con un script. Los resultados negativos se reportan igual que los positivos.
