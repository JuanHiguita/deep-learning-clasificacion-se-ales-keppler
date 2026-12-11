# Resultados de la iteración 2 (resultado principal del curso)

**Autores:** Thomas Monnier Granda · Esteban Felipe Genes Noya · Juan Sebastian Higuita Riascos · Alexandra Arias Mazo · Eliel Segura Perez

> **Este es el resultado principal del proyecto.** La iteración 1 (245 señales, CPU) se conserva completa como
> histórico del proceso en `resultados/dl/`, `modelos/` y `docs/EXPLICACION_RESULTADOS.md`.
>
> Para una explicación pedagógica, con figuras, casos reales, preguntas de jurado y glosario, lee la guía en PDF:
> [`docs/Planeta_o_impostor_guia_iteracion_2.pdf`](Planeta_o_impostor_guia_iteracion_2.pdf).
> Para recorrer el proceso con el código: los cinco cuadernos de [`iteracion_2/notebooks/`](../iteracion_2/notebooks/).

Toda cifra de este documento sale de un archivo de `iteracion_2/evidencias/resultados/` (la ruta se indica en cada sección).

---

## 1. En una página

| Pregunta | Respuesta | Cifra (AUC planeta vs. falso positivo, IC 95 % por estrella) |
|---|---|---|
| ¿La red supera al mejor modelo tabular sobre las mismas señales? | Sí, por poco pero de forma distinguible | Fusión 0,9940 [0,9924; 0,9955] frente a tabular con centroide 0,9892 [0,9863; 0,9917]; diferencia **+0,0048 [+0,0025; +0,0073]** |
| ¿Aprende de la curva de luz o solo del catálogo? | De la curva: sin ningún dato del catálogo supera al tabular sin centroide | Solo curvas 0,9706; diferencia **+0,0510 [+0,0438; +0,0588]** |
| ¿Las curvas suman a la fusión? | Sí | Fusión − solo escalares: **+0,0112 [+0,0083; +0,0143]** |
| ¿Las probabilidades son confiables? | Sí, sin recalibrar | ECE 0,012 |
| ¿Y con las señales prerregistradas, que la comunidad reabrió? | Les da más probabilidad de planeta que a los falsos positivos normales (evaluación única) | A = **0,80 [0,75; 0,84]** |

**Lo que NO se puede afirmar** está en la sección 8.

---

## 2. Qué cambió respecto a la iteración 1

| | Iteración 1 (histórico) | Iteración 2 (principal) |
|---|---|---|
| Señales | 245 (selección de la demo) | **4.547**: todas las de DR25 con etiqueta definitiva y periodo de 1 a 30 días, de 4.007 estrellas |
| Ejemplos | 490 | 9.094 definidos; **8.942** construidos (señal + la misma estrella sin señal) |
| Prerregistradas | 0 | **76** señales apartadas antes de entrenar |
| Curvas de luz | 3.792 archivos | **61.714** archivos (MAST), sin fallos |
| Motor | Keras 3 sobre JAX, CPU | **Keras 3 sobre PyTorch, GPU** (RTX 3060 Ti). Mismo código de modelos |
| Ramas | 1, 2, 4 + imagen v0 de la demo | **1, 2 y 4** (todas de este curso); la rama de imagen queda declarada como ausente |
| Búsqueda | 8 configuraciones, sin mejoras distinguibles | **12 configuraciones × 5 redes × 5 particiones = 300 entrenamientos** |
| Resultado frente al tabular con centroide | Empate (0,985 frente a 0,979, intervalos solapados) | **Gana de forma distinguible** |

Las cifras de una iteración y otra no se restan: las muestras son distintas. Cada iteración se compara con su propio tabular sobre sus mismas señales.

Decisiones y su porqué: `specs/014-iteracion-2-datos-ampliados-gpu/spec.md` y `docs/planeacion/BITACORA_DL.md`.

---

## 3. Datos

- Selección: `iteracion_2/datos/seleccion.csv` (solo disposición final y periodo; ninguna columna prohibida).
- Ejemplos y particiones por estrella (SHA-256 de `kepid`): `iteracion_2/datos/ejemplos.csv`, `manifiesto_base.json`.
- Disponibilidad: 96,7 % con vistas utilizables y 97,3 % con tránsitos utilizables (`dataset_temporal.manifiesto.json`).
- El dataset completo (148 MB) está partido en dos; se reconstruye con `python iteracion_2/datos/unir_dataset.py`, que verifica su SHA-256 (ver `iteracion_2/datos/LEEME.md`).
- **Atajo conocido:** el centroide falta en el 100 % de los ejemplos «sin señal», en el 7,4 % de los falsos positivos y en el 0,5 % de los planetas. Por eso la métrica principal es el AUC planeta vs. falso positivo, que no usa la clase «sin señal».

---

## 4. Búsqueda de hiperparámetros

Fuente: `iteracion_2/evidencias/resultados/busqueda/<red>/resumen.json` y `configuraciones.csv`. Espacio declarado antes de entrenar en `src/temporal/busqueda_it2.py`; selección anidada (cada partición elige con su validación interna) por **NLL de validación**.

| Red | AUC protocolo fijo | AUC con búsqueda | Diferencia [IC 95 %] | ¿Distinguible? |
|---|---|---|---|---|
| Rama 4 · escalares | 0,9795 | 0,9830 | +0,0034 [+0,0017; +0,0054] | sí |
| Rama 1 · vistas | 0,9513 | 0,9518 | +0,0004 [−0,0014; +0,0024] | no |
| Rama 2 · promedio | 0,9356 | 0,9436 | +0,0080 [+0,0041; +0,0120] | sí |
| Rama 2 · atención | 0,9377 | 0,9421 | +0,0044 [+0,0005; +0,0086] | sí |
| Rama 2 · GRU | 0,9403 | 0,9399 | −0,0004 [−0,0026; +0,0018] | no |

**Lectura:** la mejora grande vino de los datos, no de la búsqueda (por ejemplo, la rama 2 con promedio pasó de 0,863 en la iteración 1 a 0,936 sin cambiar nada).

**Por qué NLL y no AUC:** el sistema debe dar probabilidades creíbles, no solo ordenar; la NLL mide las dos cosas, es la misma medida de la parada temprana y se fijó antes de entrenar. **Análisis de sensibilidad (exploratorio, añadido después de ver resultados):** eligiendo por AUC de validación (`busqueda/<red>/sensibilidad_seleccion.json`), solo la rama 1 gana AUC de forma distinguible (+0,0058) a costa de calibración, y la fusión completa queda peor (0,9927 frente a 0,9940; `fusion_exploratoria_auc/`).

**Adaptación documentada:** en la rama 2 la profundidad se limitó a +1 bloque, decidido antes de entrenar esa rama por costo de cómputo medido con datos aleatorios (`iteracion_2/evidencias/prueba_de_humo.json`).

---

## 5. Modelos finales

Fuente: `iteracion_2/modelos_finales/<rama>/v1/manifiesto.json` (con SHA-256 de cada codificador).

| Partición | Rama 1 | Rama 2 | Rama 4 |
|---|---|---|---|
| 0 | protocolo | atención (cfg07) | cfg05 |
| 1 | protocolo | promedio (cfg10) | cfg06 |
| 2 | cfg01 | promedio (cfg10) | cfg01 |
| 3 | protocolo | atención (protocolo) | cfg05 |
| 4 | protocolo | GRU (protocolo) | cfg01 |

**En la rama 2 ningún agregador domina** (2 promedio, 2 atención, 1 GRU): con periodos de 1 a 30 días y muchos tránsitos por señal, el orden y el peso de cada tránsito aportan poco. No se debe presentar la atención como ganadora.

Los modelos de la iteración 2 se guardaron con Keras 3.15 y necesitan esa versión o mayor para cargarse.

---

## 6. Fusión y comparación con los modelos tabulares

Fuente: `iteracion_2/evidencias/resultados/fusion/comparacion_con_tabulares.json` (4.471 señales, mismas particiones, bootstrap por estrella con 2.000 remuestreos).

| Modelo | AUC [IC 95 %] | Qué ve |
|---|---|---|
| Tabular sin centroide (S3-B) | 0,9197 [0,9116; 0,9273] | Parámetros del tránsito |
| Solo rama 2 (tránsitos) | 0,9472 [0,9410; 0,9531] | Solo la luz |
| Solo rama 1 (vistas) | 0,9544 [0,9486; 0,9603] | Solo la luz |
| Solo curvas (ramas 1 + 2) | 0,9706 [0,9663; 0,9747] | Solo la luz |
| Solo rama 4 (escalares) | 0,9828 [0,9791; 0,9861] | Números medidos + centroide |
| Tabular con centroide (S3-C) | 0,9892 [0,9863; 0,9917] | Parámetros + centroide |
| Fusión con ajuste cruzado | 0,9934 [0,9916; 0,9951] | Luz + números + centroide |
| **Fusión de tres ramas** | **0,9940 [0,9924; 0,9955]** | Luz + números + centroide |

| Diferencia pareada | Estimación [IC 95 %] | Lectura |
|---|---|---|
| Fusión − tabular sin centroide (criterio declarado) | +0,0743 [+0,0668; +0,0822] | Se cumple, pero era fácil: la rama 4 ya incluye el centroide |
| **Fusión − tabular con centroide** | **+0,0048 [+0,0025; +0,0073]** | La comparación exigente: gana por poco |
| **Solo curvas − tabular sin centroide** | **+0,0510 [+0,0438; +0,0588]** | La red aprende de la luz |
| Solo curvas − tabular con centroide | −0,0185 [−0,0230; −0,0139] | Las curvas solas no reemplazan al centroide |
| Fusión − solo escalares | +0,0112 [+0,0083; +0,0143] | Aporte de las curvas a la fusión |
| Fusión − solo curvas | +0,0233 [+0,0199; +0,0269] | Aporte de los escalares a la fusión |
| Fusión − ajuste cruzado | +0,0005 [−0,0004; +0,0015] | El apilado no infla el resultado |

Las cinco semillas de la cabeza dan 0,9934–0,9941 (desviación 0,0003). `koi_score`, comparador externo que contiene la decisión del Robovetter, da 0,9965.

**Nota de reproducibilidad:** los tabulares de `lineas_base_tabulares/metricas.json` (0,921 y 0,989) se calcularon en otro equipo; las cifras oficiales son las de `comparacion_con_tabulares.json`, calculadas en el PC de entrenamiento. Difieren en la cuarta decimal.

---

## 7. Calibración, errores y prerregistradas

**Calibración** (`fusion/tres_ramas/metricas.json`, cuaderno 05): ECE binario 0,012, sin recalibrar.

**Errores** (cuaderno 05, promedio de las 5 semillas de la cabeza): 97,0 % de aciertos en tres clases sobre 8.942 ejemplos (incluye la clase «sin señal», ver el atajo de la sección 3). Entre planeta y falso positivo: 84 planetas tomados por falsos positivos y 73 al revés. Falsos positivos detectados por tipo del catálogo (semilla 0, solo para describir): eclipse estelar 98,3 %, centroide 97,4 %, contaminación 96,6 %, «no parece tránsito» 92,7 %. AUC en el tercio de señales más débiles (MES): 0,984, frente a 0,995 en los otros dos.

**Casos reales** elegidos al azar con semilla fija (`scripts/figuras_informe_it2.py`, `iteracion_2/evidencias/figuras/informe_casos.json`): K01908.02 (planeta, acierto), K03464.01 (falso positivo, acierto), K04046.01 (falso positivo tomado por planeta) y K04510.01 (planeta tomado por falso positivo).

**Prerregistradas** (`prerregistrados/resultado.json`; hipótesis declarada antes en `iteracion_2/evidencias/prerregistro_declaracion.md`): las 76 son falso positivo en DR25 y candidato hoy; no tienen respuesta correcta, así que no se miden aciertos.

| | Reabiertas (76) | Falsos positivos normales (2.411) |
|---|---|---|
| Mediana de P(planeta \| planeta o FP) | 0,044 | 0,0002 |
| Fracción con probabilidad > 0,5 | 26,3 % | 3,1 % |
| A = P(reabierta puntúa más que un FP normal) | **0,80 [0,75; 0,84]** | — |

Control (ensayo con 30 falsos positivos normales): A = 0,46 [0,36; 0,56], como se esperaba. Evaluación ejecutada una sola vez, con una enmienda técnica previa a la tolerancia de reproducción documentada en la declaración. **No es una validación:** «candidato» no es «planeta».

---

## 8. Lo que no se puede afirmar

- Que la red sea **mucho** mejor que el método clásico: gana por 0,005 de AUC.
- Que supere al Robovetter: `koi_score` (0,9965) contiene información que aquí está prohibida.
- Nada sobre zona habitable: solo periodos de 1 a 30 días. Nada sobre atmósferas. No se confirman planetas.
- La estabilidad de los codificadores: usan una sola semilla (las cabezas sí, 5 semillas).
- Que las curvas reemplacen al centroide: quedan 0,019 por debajo del tabular con centroide.
- Que «97 % de aciertos» sea la cifra principal: incluye la clase «sin señal» y su atajo.
- Que el agregador de atención haya ganado: empate entre los tres.

---

## 9. Cómo reproducir

Ver [`iteracion_2/LEEME.md`](../iteracion_2/LEEME.md): seis `.bat` en orden (entorno y descarga, dataset, protocolo fijo, búsqueda, fusión, prerregistradas), todos reanudables, con registros en `iteracion_2/evidencias/registros/`.
