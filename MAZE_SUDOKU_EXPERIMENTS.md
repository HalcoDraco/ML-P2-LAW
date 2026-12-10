# Experimentos de Jacobo con LAW en Maze-Hard y Sudoku-Hard

Inventario de ejecuciones y resultados disponibles el 10 de diciembre de 2026. Incluye las ablaciones de inferencia, el diagnóstico de trayectorias y las variantes de entrenamiento. Los informes con las tablas históricas completas están en [ablaciones de tiempo y temperatura](SCHEDULE_ABLATIONS_RESULTS.md) y [estrategias de entrenamiento](TRAINING_STRATEGIES_RESULTS.md).

## Preparación y criterios de comparación

| Tarea | Modelo publicado (semilla de entrenamiento 1) | Train / validación | Longitud | Criterio de acierto |
| --- | --- | ---: | ---: | --- |
| Sudoku-Hard | `sudoku-hard`, `LAW-cs433/seed1/81-15385.ckpt` | 48.000 / 2.000 | 180 | Coincidencia exacta de la solución completa |
| Maze-Hard | `maze-hard`, `LAW-cs433/maze/rho2-seed1/19999-80000.ckpt` | 1.000 / 1.000 | 800 | Cualquier camino mínimo válido que conserve el laberinto de 20 × 20 |

```bash
scripts/lab.sh init
scripts/setup_env.sh
scripts/download.sh sudoku-hard
scripts/download.sh maze-hard
.venv/bin/python scripts/record_trajectories.py --help
```

Las rutas de los pesos son relativas a `checkpoints/`. En sciCORE, seguir la [configuración del entorno](AGENT_DOCUMENTATION.md#102-setting-up-a-clone-done-2026-11-29) y cargar `source scripts/scicore/env.sh`. El recorder de `main` requiere CUDA. Las reproducciones numéricas de los experimentos históricos en CPU usan la variante local de aquella época. Para consultar esas ejecuciones, importar las grabaciones como indica [Sharing recordings](README.md#sharing-recordings).

Cada NFE es una evaluación del modelo. El presupuesto de inferencia determina los tiempos de toda la trayectoria, de modo que para medir 16 NFE hay que iniciar una ejecución de 16 pasos. La semilla de muestreo 1, el orden de ejemplos, el tamaño de lote, la precisión, la inicialización y la regla de decodificación forman parte del protocolo. Las tablas de abajo usan decodificación final del sampler, salvo el diagnóstico de los dos primeros pases, que usa argmax intermedio.

## 1. Ablaciones de presupuesto y trayectorias locales

Se usaron los primeros 128 sudokus con lote 64 y los primeros 16 laberintos con lote 16, con inicialización por tokens, carry LAW, horario del laboratorio y temperatura 1. El archivo original `recordings_all_20261118-123806` da las referencias CUDA de 122/128 y 15/16 a 256 pasos. Las cifras de esta tabla provienen de las ejecuciones posteriores en CPU.

| NFE | Sudoku acertados de 128 | Maze acertados de 16 |
| ---: | ---: | ---: |
| 1 | 0 | — |
| 2 | 52 | — |
| 4 | 109 | — |
| 6 | 116 | — |
| 8 | 117 | — |
| 16 | 121 | 14 |
| 32 | 122 | 15 |
| 48 | 123 | — |
| 64, 96, 135, 180, 225, 256 | 124 en cada ejecución | — |
| 512, 1024 | 125 en cada ejecución | — |

Los índices fallados en Sudoku a 64–256 fueron `24,39,59,123`. A 512 y 1024 se recuperó el 39 con los mismos tokens iniciales. A 16, 32 y 48 pasos se perdieron respectivamente 3, 2 y 1 aciertos frente a 135. También se guardaron grabaciones Sudoku de 16 problemas a 135, 180 y 225 NFE. En Maze se interrumpió la ejecución de 64 NFE. Faltan los presupuestos Maze de 1, 2, 4, 6, 8, 64, 96, 512 y 1024 bajo el tag original de esta serie. Se interrumpió Sudoku con semilla de muestreo 2 a 48 NFE. La réplica prevista compara 48, 64 y 135 con el mismo checkpoint.

Para repetir el diseño en CUDA desde `main`, cambiar cada combinación de `task`, tamaño, lote y presupuesto en el ejemplo. Usar un tag nuevo preserva la ejecución histórica.

```bash
.venv/bin/python scripts/record_trajectories.py sudoku-hard \
  --num-examples 128 --batch-size 64 --steps 16 --temperature 1 \
  --seed 1 --init tokens --state-update law --time lab --tag replica-nfe16
.venv/bin/python scripts/build_dashboard.py
```

En `raw_data/<modelo>/<tag>/`, comprobar `meta.json`, el orden de índices de `problems.jsonl` y `correct_sample[:, -1]` en `metrics.npz`. Guardar aciertos, ganados y perdidos frente a la referencia de la misma cohorte. Los tags de la serie empiezan por `sweep_n_equals_l_steps`.

## 2. Tiempo, temperatura y carry en muestras pequeñas

### Variantes temporales a 16, 256 y 1024 NFE

Se mantuvieron los primeros 16 ejemplos, lote 16, semilla 1, CPU y temperatura 1. Si $u=j/(N-1)$ y $t_*=1-(1-10^{-5})(N-1)/N$, las rejillas son Lab, lineal $1-0.05u$ y geométrica $\exp(u\log t_*)$. Los tags históricos son `time-sweep_{lab,linear0.95,log}_steps<N>`. Este `log` geométrico termina en $t_*$ y tiene una fórmula propia de la prueba local.

| Tarea | Rejilla | 16 NFE | 256 NFE | 1024 NFE |
| --- | --- | ---: | ---: | ---: |
| Sudoku | Lab, lineal a 0,95, geométrica | 16/16 cada una | 16/16 cada una | 16/16 cada una |
| Maze | Lab | 14/16 | 15/16 | 15/16 |
| Maze | Lineal a 0,95 | 10/16 | 11/16 | 11/16 |
| Maze | Geométrica | 15/16 | 15/16 | 15/16 |

`--time @archivo.json` acepta los $N$ tiempos de la fórmula elegida, en orden de pase. El piloto MPS de Maze a 16 NFE sirvió para verificar el backend. La tabla conserva las mediciones de CPU.

### Temperatura fija y annealing

A 256 NFE con tiempo Lab y semilla 1, se evaluaron los primeros 48 ejemplos en CPU. Lote 48 en Sudoku y 16 en Maze. Los tags empiezan por `temperature-sweep_steps256_T`.

| $T$ constante | Sudoku de 48 | Maze de 48 |
| ---: | ---: | ---: |
| 0 (argmax) | 40 | 45 |
| 0,25 | 44 | 44 |
| 0,5 | 44 | 45 |
| 0,75 | 45 | 45 |
| 1 | 46 | 45 |

También se grabó argmax a 256 en 16 problemas (Sudoku 14/16, Maze 15/16). El piloto de Sudoku tuvo dos problemas y cuatro pases, con $T=0$, $T=1$ y $T=2$ lineal hasta cero. En las grabaciones con annealing se mantuvo la rejilla temporal Lab y se usó $T_j=2(1-j/255)$, con argmax en el último pase.

| Tarea | Selección de índices (base 0) | Aciertos con annealing | Tags |
| --- | --- | ---: | --- |
| Sudoku | 3, 24 | 1/2 | `annealing-paired_…` |
| Maze | 0, 9 | 1/2 | `annealing-paired_…` |
| Sudoku | 24, 28, 39, 44 | 3/4 | `annealing-balanced_replay_…` |
| Maze | 6, 7, 8, 9, 35, 46 | 4/6 | `annealing-balanced_replay_…` |

Los replays balanceados reutilizaron el prior por ejemplo. Las cohortes son diagnósticas y se seleccionaron tras observar resultados. Sus tamaños no permiten estimar la mejora en validación completa. Para reproducir exactamente esa selección y el replay se usaron `.cache/temperature-sweep/record.py` y `.cache/temperature-sweep/balanced/record_replay.py` del entorno de Jacobo. En `main`, `--problems` reproduce la selección y el barrido completo de la sección siguiente ofrece el equivalente de annealing sin el recorder local.

### Geometría del carry de Sudoku

`scripts/compare_simplex_carry.py` compara la entrada discreta de entrenamiento con alternativas de mezcla en el simplex y con el carry real $c=\hat p E$. Se comparan corrupciones Dirichlet de concentración 0,25, 1 y 4 con la corrupción discreta de igual media. La distribución del pase anterior proporciona el carry que entra al siguiente. El análisis estratifica por posiciones de pista y vacías, empareja por puzzle y compara distancias normalizadas, distancia de variación total entre distribuciones y $1-p_{\max}$. Cada cálculo Monte Carlo usa 96 muestras y 4.000 remuestreos bootstrap por puzzle. El estudio principal usa la grabación CPU de 128 sudokus a 256 NFE y semilla de análisis 20261202. La malla completa espacia los tiempos objetivo en 0,05. La sensibilidad usa los 16 sudokus de `time-sweep_lab_steps1024` con semilla 20261203. En `runs/simplex-carry/` están `metadata.json`, `metrics.csv` y las figuras, con subdirectorios `full-grid/` y `sensitivity-1024/`.

Para las celdas vacías y $t$ próximo a 0,5, la mediana de la distancia normalizada es 0,0275 con corrupción discreta y 0,308–0,393 con las variantes Dirichlet. En el último punto de la rejilla, $t\approx0.00392$, las cuatro medianas prácticamente coinciden (≈0,0106). La diferencia depende del tramo de la trayectoria. El análisis requiere almacenar las 12 probabilidades del vocabulario en `topk.npz` y el tokenizer local que usa el script.

Con el script experimental disponible, regenerar desde la raíz con los siguientes comandos.

```bash
.venv/bin/python scripts/compare_simplex_carry.py \
  raw_data/sudoku-hard/sweep_n_equals_l_steps256_T1_n128_seed1 \
  runs/simplex-carry/full-grid --seed 20261202 --draws 96 --full-grid
.venv/bin/python scripts/compare_simplex_carry.py \
  raw_data/sudoku-hard/time-sweep_lab_steps1024 \
  runs/simplex-carry/sensitivity-1024 --seed 20261203 --draws 96 --full-grid
```

## 3. Barridos completos de inferencia

Los pilotos de sciCORE `34998629` (Sudoku 180 NFE) y `34998630` (Maze 800 NFE) usaron A100 de 80 GB, con ejemplos 0–99/semilla 1 para explorar y 100–199/semilla 2 para comprobar los ajustes elegidos. Aislaron tiempo con $T=1$ y temperatura con tiempo Lab y combinaron después los ajustes seleccionados. Los controles Lab dieron 96/100 y 95/100 en Sudoku, 92/100 y 80/100 en Maze. Sudoku con $T=2$ o annealing 2→0 dio 98/100 y 96/100. En Maze, $T=2$ dio 92/100 y 79/100. Los archivos `runs/schedule-sweeps/<job>-<modelo>/summary.json` identifican cada fase, seed, offset y hash del prior.

El barrido completo de 256 NFE usó los checkpoints publicados, A100, lote 100, toda la validación y los mismos tokens iniciales por lote entre condiciones. Los jobs son `35011588` (Sudoku) y `35011589` (Maze). Evalúa tiempos Lab, constantes 1 y 0, lineal hasta 0 y logarítmico $1-\log(1+9u)/\log 10$, cruzados con temperaturas constantes 2, 1 y 0 y con annealing lineal desde 4, 3, 2 y 1 hasta cero.

- **Sudoku.** Lab con $T=1$ dio 1.922/2.000. Lab con $T=2$ dio 1.950/2.000 (+1,40 pp, Holm $p=0.000122$ frente al control). Con $t=0,T=1$ se resolvieron 1.577/2.000.
- **Maze.** Lab con $T=1$ dio 875/1.000. Los mejores ajustes dieron 877/1.000 (lineal con $T$ de 3 a 0 o logarítmico con $T$ de 2 a 0). Con $t=1,T=1$ se resolvieron 847/1.000 (−2,80 pp, Holm $p=7.62\times10^{-6}$ en la familia de horarios).
- Entre Lab, lineal a cero y logarítmico, hubo 0 de 63 comparaciones significativas dentro de los 210 tests de tiempo. El informe de una página usa el barrido posterior con endpoint 0,5, que cambia este recuento.

En los outputs antiguos de Sudoku se debe usar el campo `exact` y comprobarlo contra igualdad tokenizada. El campo `correct` y los totales de `progress.json` de aquel barrido pueden subcontar. Para las pruebas, emparejar por índice, verificar cobertura completa y el hash del prior, calcular McNemar exacto bilateral con ganados/perdidos y aplicar Holm en la familia original. Fueron 210 comparaciones al variar tiempo con temperatura fija y 103 comparaciones por configuración contra el baseline, ambas incluyendo GSM8K en la corrección. El bootstrap pareado de 100.000 réplicas informa intervalos puntuales. Las rejillas, discordancias y p-valores históricos están en el [informe de ablaciones](SCHEDULE_ABLATIONS_RESULTS.md).

| Seguimiento a 256 NFE | Sweep / resumen | Resultado |
| --- | --- | --- |
| Endpoint 0,8, piloto con $T=1$ | Sudoku `36146802`, Maze `36146803` | Sudoku 1.918 frente a 1.922 (2 ganados, 6 perdidos, $p=0.2891$). Maze 842 frente a 876 (0 ganados, 34 perdidos, $p=1.16\times10^{-10}$). Se usa el baseline propio del piloto. |
| Endpoint 0,8, rejilla completa de $T$ | `36181432` / `36181503` | 18 de 63 comparaciones significativas entre rejillas variables en su familia de 210. |
| Endpoint 0,5, rejilla completa de $T$ | `36198491` / `36198492` | 7 de 63 significativas entre rejillas variables. A $T=1$, −0,05 pp Sudoku y −1,30 pp Maze frente a la referencia lineal del informe. Maze a $T=2$ pierde unos 8 pp. |
| Coseno a cero, rejilla completa de $T$ | `36217643` / `36217644` | 5 de 63 significativas en la familia de 210. En la comparación directa con endpoint 0,5, coseno obtuvo un saldo de +77 mazes con $T=2$ (Holm $p=5.03\times10^{-21}$) y 12 con $T=1$ (Holm $p=0.05853$), con corrección en una familia de 21. |

En estos seguimientos, `sublinear` es $t=1-(1-e)u$ con endpoint $e=0.8$ o $0.5$. La curva de coseno es $t=(1+\cos(\pi u))/2$. Las cifras exactas de las variantes se detallan en el apéndice. Los bundles de sciCORE están bajo `runs/` con nombres `sublinear-08-grid-lPYC4Z`, `sublinear-05-grid-tiPjZV` y `cosine-grid-jgmOmG`. Conservar los datos pareados, las 21 configuraciones por variante (tres tareas × siete temperaturas) y los resúmenes. Los CSV y JSON reducidos de estos resultados se guardaron también en `runs/{endpoint-08,sublinear-08-grid,sublinear-05-grid,cosine-grid}/` de la copia de Jacobo.

Con los scripts experimentales y el entorno sciCORE, los siguientes comandos reproducen el diseño. Los bundles con `full_schedule_sweep.py` necesitan también `schedule_sweep.py` disponible en el entorno de Python.

```bash
source scripts/scicore/env.sh
mkdir -p .cache/slurm
sbatch scripts/scicore/full_schedule_sweep.sbatch sudoku-hard
sbatch scripts/scicore/full_schedule_sweep.sbatch maze-hard
sbatch scripts/scicore/sublinear_temperature_grid.sbatch "$bundle" 0.8
sbatch scripts/scicore/sublinear_temperature_grid.sbatch "$bundle" 0.5
sbatch scripts/scicore/sublinear_temperature_grid.sbatch "$bundle" cosine
```

Usar un bundle de salida distinto por cada sweep. Para una sola condición, `full_schedule_sweep.py MODELO SALIDA --linear-end 0.5 --temperature const1` acepta cualquier etiqueta de temperatura del cuadro. `--time-schedule cosine` sustituye a `--linear-end`. Las ejecuciones del array originales usaron `summarize_sublinear_grid.py` y los resultados completos del barrido anterior como referencia.

## 4. Entrenamiento desde pesos aleatorios

Los modelos nuevos usaron semilla de entrenamiento 1, batch global 256, BF16, EMA y LR máximo 0,0003. Sudoku tiene 8 bloques DiT, ancho 512 y 8 cabezas. Maze tiene 8 bloques, ancho 256 y 8 cabezas. En los rollouts se fija el prompt, se inicia la respuesta con tokens uniformes y se construye el carry mediante $\hat p E$. En cada trayectoria se reutiliza un $T$ muestreado con probabilidad 1/2 de $U[0.5,1]$ o $U[1,2]$ ($\rho=2$). La CE usa logits sin escalado de temperatura.

- **On-policy.** Se extrae la profundidad $M$, se usa el prefijo correspondiente de una rejilla fija de $K$ pases y se aplica la pérdida solo al pase final. Los otros $M-1$ pases usan stop-gradient. El muestreo habitual asigna 10% a $M=1$, 50% a $M=2$ y reparte 40% sobre $M\ge3$ con pesos $\log((M+1)/M)$. También se probó $M$ uniforme y cola lineal $K-M+1$ con masas 10/50/40 y 20/30/50. Las rejillas de entrenamiento van de 1 a 0. Para $j=1,\ldots,K$, lineal es $1-(j-1)/(K-1)$ y log es $(101^{(K-j)/(K-1)}-1)/100$.
- **Persistente.** Un pool de 256 slots guarda ejemplo, objetivo, carry, temperatura y edad. Cada update supervisa un pase, desacopla el carry y lo reusa con la siguiente versión de los parámetros. Las vidas fijas $K$ usan una rejilla lineal completa. El primer ciclo se escalona y el pool se guarda con el checkpoint.
- **Presupuesto.** Si un forward cuesta $F$ y el backward $2F$, el coste esperado por update es $(E[M]+2)F$ en on-policy y aproximadamente $3F$ en persistente. Referencias $15.385\times3.9F$ para Sudoku y $80.000\times3.75F$ para Maze. Los pilotos L40S `35138916` y `35140238` midieron control/rollout 0,451/0,624 s por update (Sudoku) y 0,967/1,389 s (Maze), promediando 200 updates tras warmup de 16. El piloto sintético `35131105` verificó costes por profundidad de 1 a 16 (0,331–2,109 s). Esas medidas de tiempo son independientes del presupuesto aproximado en forwards.

### Sudoku

Validación de 2.000, Titan FP32, lote 32, $T=1$, semilla de muestreo 1 y EMA. `Oficial` usa la rejilla temporal del lab. La última columna usa la rejilla de entrenamiento o, para el control, log16. Todos los originales usaron warmup de 2.500 updates. Los arrays de evaluación históricos fueron `35190435` y `35193097` para Sudoku y Maze respectivamente.

| Variante | Job | Updates | Oficial 16 NFE | Oficial 180 NFE | Rejilla adicional |
| --- | --- | ---: | ---: | ---: | ---: |
| Control publicado | seed1 | 15.385 | 95,60% | 95,95% | 94,35% |
| On-policy log16, cola log | `35140216` | 10.000 | 89,90% | 95,05% | 93,10% |
| On-policy lineal32, cola log | `35153951` | 7.586 | 94,15% | 95,70% | 95,35% |
| On-policy log32, cola log | `35153952` | 7.586 | 86,65% | 92,25% | 92,20% |
| Uniforme log16 | `35153953` | 5.714 | 78,00% | 86,70% | 84,00% |
| Cola lineal 10/50, log16 | `35153954` | 9.945 | 75,90% | 84,25% | 83,35% |
| Cola lineal 20/30, log16 | `35153955` | 9.278 | 89,85% | 93,15% | 92,60% |
| Persistente lineal8 | `35154444` | 20.000 | 93,75% | 95,20% | 92,95% |
| Persistente lineal16 | `35154446` | 20.000 | 94,70% | 94,80% | 94,65% |
| Persistente lineal32 | `35154448` | 20.000 | 92,90% | 92,40% | 92,75% |

La evaluación auxiliar `35153048` compara las dos rejillas a 16 NFE: rollout 89,90% lineal y 93,10% log, control 95,60% lineal y 94,35% log. Los smoke tests persistentes `35154443`, `35154445` y `35154447` verificaron guardado y reanudación del pool. Se reentrenaron lineal32 (`35288878`, warmup 1.233 de 7.586) y persistente8 (`35288879`, 3.250 de 20.000) para equiparar la fracción original del control, 16,25%. El entrenamiento acabó y hay métricas de entrenamiento, con validación pendiente en los artefactos revisados. El warmup original representaba 32,96% en lineal32, 43,75% en uniforme y 12,50% en persistente8. [Informe de entrenamiento y enlaces W&B](TRAINING_STRATEGIES_RESULTS.md#completed-sudoku-results)

### Maze

Validación de 1.000, RTX 4090 BF16, lote 32, $T=1$, semilla de muestreo 1 y EMA. El control publicado se entrenó con NELBO. Los rollouts y persistentes desde cero de esta tabla usan CE, así que cambia también la pérdida.

| Variante | Job | Updates | Oficial 4 NFE | Oficial 16 NFE | Oficial 800 NFE | Rejilla adicional |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Control publicado | rho2-seed1 | 80.000 | 84,60% | 86,30% | 86,40% | 86,50% (log16) |
| On-policy log16 | `35140890` | 48.000 | 59,30% | 68,70% | 70,50% | 68,70% (log16) |
| On-policy lineal16 | `35297620` | 48.910 | 52,30% | 63,70% | 64,20% | 63,50% (lineal16) |
| On-policy lineal32 | `35297621` | 37.933 | 46,00% | 57,50% | 59,90% | 58,60% (lineal32) |
| Persistente lineal8 | `35297623` | 100.000 | 50,60% | 58,60% | 59,80% | 56,10% (lineal8) |

Las tres ejecuciones lineales usaron warmup de 2.500 updates. El piloto de persistencia `35297622` usó 96 updates. Las evaluaciones `35514079` y `35514080` completan los resultados que figuraban en progreso en el informe del 3 de diciembre. En los 295 fallos del rollout log16 a 800 NFE, hubo 137 desconexiones y 99 resultados conectados que necesitaban más movimientos que un camino mínimo. Hubo 203 outputs con exceso de celdas marcadas y 78 con defecto. Esos recuentos se solapan. Se preservó el prompt en todos.

**Diagnóstico de dos pases** (`36129799`). Se usaron los mismos 1.000 mazes, argmax en cada pase, los dos primeros tiempos del sampler oficial de 16 NFE, carry $T=1$, lote 32, semilla 1 y RTX 4090. Del primer al segundo pase, el control pasó de 488 a 727 aciertos, log16 de 136 a 447, lineal16 de 42 a 323, lineal32 de 60 a 271 y persistente8 de 138 a 288. En el mismo orden, pasaron de fallo a acierto 243, 318, 286, 219 y 156 problemas, y de acierto a fallo 4, 7, 5, 8 y 6. El JSON `runs/maze-pass-diagnostics/36129799-summary.json` registra desconexiones, exceso de celdas y rutas largas para cada pase.

## 5. Fine-tuning mixto y variantes persistentes posteriores

El fine-tuning mixto inicializa con EMA del checkpoint publicado y un optimizador fresco. En cada update, un lote entero sigue denoising desde la solución corrompida o rollout desde prior uniforme. El orden de lotes se aleatoriza con semilla fija y la rama se mantiene durante el update. El presupuesto aproximado de fine-tuning es 60.002 forwards equivalentes en Sudoku y 300.000 en Maze, que se añaden al preentrenamiento del checkpoint.

En el prior simple se ejecutan dos pases. El prior multinomial usa la rejilla lineal32 y la distribución 10/50/40 con cola log. Las mezclas multinomiales usan dos pases en la rama de denoising. En las mezclas simples la rama de denoising usa probabilidades de uno/dos pases 10/90 para Sudoku y 25/75 para Maze. El loss es CE de último pase en Sudoku. En Maze se aplica NELBO de último pase en denoising y CE en la rama de prior.

Para una corrupción del carry con tiempo receptor $t$, las probabilidades por dígito de la solución son:

| Variante | Forzar dígito incorrecto | Forzar dígito correcto |
| --- | ---: | ---: |
| `wrong-max20` | $0.05+0.15t$ | 0 |
| `wrong-max10` | $0.05+0.05t$ | 0 |
| `wrong10-correct10` | $0.05+0.05t$ | $0.10-0.05t$ |

Se elige entre los ocho dígitos erróneos uniformemente. Las acciones incorrecto/correcto/carry intacto son mutuamente excluyentes. En el prior multinomial se aplica en una transición elegida del rollout cuando $M>1$. En denoising de dos pases y en el prior simple se aplica entre ambos pases. Las pistas se preservan.

### Sudoku mixto y vida persistente variable

Resumen `36150516`, validación de 2.000. Cada celda contiene los aciertos y el porcentaje. El control publicado de referencia hizo 1.919/2.000 a 180 NFE. En particular, `36143267` hizo 1.927/2.000 (+8 puzles, +0,40 pp), con fine-tuning adicional y una sola semilla. Queda por estimar la incertidumbre pareada de esa diferencia.

| Variante | Job de entrenamiento | Updates / warmup | Oficial 16 NFE | Oficial 180 NFE | Rejilla propia |
| --- | --- | ---: | ---: | ---: | ---: |
| 75/25, prior 2 pases | `36140727` | 15.287 / 2.484 | 1.849 (92,45%) | 1.858 (92,90%) | — |
| 25/75, prior 2 pases | `36140729` | 15.095 / 2.453 | 1.774 (88,70%) | 1.801 (90,05%) | — |
| 75/25, prior 2 pases, wrong-max20 | `36141991` | 15.287 / 2.484 | 1.870 (93,50%) | 1.880 (94,00%) | — |
| 75/25, prior 2 pases, wrong-max10 | `36141993` | 15.287 / 2.484 | 1.857 (92,85%) | 1.865 (93,25%) | — |
| 75/25, prior 2 pases, wrong10-correct10 | `36141995` | 15.287 / 2.484 | 1.862 (93,10%) | 1.873 (93,65%) | — |
| 75/25, prior lineal32 | `36142574` | 12.056 / 1.959 | 1.874 (93,70%) | 1.892 (94,60%) | 1.885 (94,25%) a 32 |
| 25/75, prior lineal32 | `36142704` | 8.657 / 1.407 | 1.848 (92,40%) | 1.883 (94,15%) | 1.862 (93,10%) a 32 |
| 75/25, prior lineal32, wrong-max20 | `36143263` | 12.056 / 1.959 | 1.877 (93,85%) | 1.917 (95,85%) | 1.890 (94,50%) a 32 |
| 75/25, prior lineal32, wrong-max10 | `36143265` | 12.056 / 1.959 | 1.876 (93,80%) | 1.901 (95,05%) | 1.886 (94,30%) a 32 |
| 75/25, prior lineal32, wrong10-correct10 | `36143267` | 12.056 / 1.959 | 1.885 (94,25%) | 1.927 (96,35%) | 1.904 (95,20%) a 32 |
| Persistente multinomial8 | `36148657` | 20.000 / 2.500 | 1.357 (67,85%) | 1.383 (69,15%) | 1.354 (67,70%) a 8 |
| Persistente multinomial32 | `36149088` | 20.000 / 2.500 | 1.758 (87,90%) | 1.813 (90,65%) | 1.781 (89,05%) a 32 |
| Persistente multinomial32, tiempo reescalado | `36149943` | 20.000 / 2.500 | 1.769 (88,45%) | 1.764 (88,20%) | 1.778 (88,90%) a 32 |

Las proporciones de la tabla son denoising/prior uniforme. Los tres persistentes son entrenamientos desde cero y mantienen la pérdida de cada pase. Se extrae una vida $M$ separada por slot usando la distribución multinomial de on-policy, con $E[M]=3,0913$ para máximo 8 y $5,9086$ para máximo 32. Los dos primeros usan una rejilla fija de la que se toma un prefijo. El reescalado usa $t=1-\mathrm{edad}/\max(M-1,1)$, con $t=1$ para $M=1$. El reescalado dio 88,20% frente a 90,65% en la referencia multinomial32 a 180 NFE.

### Maze mixto

| Variante | Job | Updates / warmup | Seguimiento registrado |
| --- | --- | ---: | --- |
| 75/25, prior de dos pases | `36142284` | 78.689 / 2.459 | Smoke `36142283`. No hay resumen de validación en los artefactos revisados. |
| 75/25, prior multinomial lineal32 | `36143016` | 60.276 / 1.884 | Evaluación `36150514`. |
| 25/75, prior multinomial lineal32 | `36143017` | 43.281 / 1.353 | Evaluación `36150515`. |

Las evaluaciones Maze del lote reciente solicitan 4, 16 y 800 NFE oficiales y 32 NFE en la rejilla lineal. La copia disponible del resumen `36150516` contiene resultados de Sudoku. Para actualizar Maze, consultar los jobs `36150514` y `36150515` y verificar que cada condición tenga los 1.000 ejemplos antes de citar resultados. El warmup de estos fine-tunings es el 3,125% del número de updates.

## 6. Cómo retomar ejecuciones en sciCORE

Usar los scripts generales del repo para preparar el entorno y obtener los checkpoints publicados. Los launchers experimentales, manifiestos y resultados reducidos de diciembre proceden de la copia de trabajo y de los bundles de Jacobo en sciCORE. Para reproducir esas variantes desde un clon nuevo se necesita una copia de los launchers o del bundle de la ejecución, además de las grabaciones o checkpoints cuando corresponda. Los scripts de las tablas indican los archivos del bundle que hacen falta.

| Familia | Código en la copia experimental | Artefacto que fija la configuración |
| --- | --- | --- |
| Rollouts y pruebas de presupuesto | `scripts/scicore/train_law_rollout.py`, `train_structured_rollout.sbatch`, `sudoku_training_suite.py` | `runs/sudoku-training-suite/35153951-manifest.json`, `runs/maze-linear-suite/35297620-manifest.json`. |
| Estados persistentes | `scripts/scicore/train_persistent_sudoku.py`, `train_persistent_sudoku.sbatch`, `train_maze_persistent.sbatch` | `runs/sudoku-persistent-suite/*-manifest.json`, `runs/sudoku-warmup-retrains/35288878-manifest.json`. |
| Mezcla y corrupción | `scripts/scicore/train_sudoku_mixed.py`, `train_sudoku_mixed.sbatch`, `train_maze_mixed.sbatch` | Manifiestos `runs/{sudoku-mixed,sudoku-carry-corruption,sudoku-mixed-multinomial,sudoku-mixed-multinomial-carry,maze-mixed,maze-mixed-multinomial}/*-manifest.json`. Los bundles `launch-*` bajo esas familias guardan la versión usada en cada lanzamiento. |
| Evaluación histórica | `scripts/scicore/evaluate_training_suite.py`, `evaluate_training_suite.sbatch`, `summarize_training_evaluations.py` | `runs/law-evaluation-suite/{35190435,35193097,35514079,35514080}/` en sciCORE. |
| Evaluación reciente | `scripts/scicore/evaluate_recent_training.py`, `evaluate_recent_training.sbatch` | Plan `runs/recent-training-evaluations/2026-12-09-plan.json`; bundle de sciCORE `runs/recent-training-eval-uQ15YI`. La tabla `36150516-sudoku-results.csv` guarda los resultados disponibles. |
| Trayectorias y figuras locales | `scripts/build_time_sweep.py`, `scripts/build_temperature_sweep.py`, `scripts/compare_simplex_carry.py` | `raw_data/<modelo>/<tag>/meta.json`, `runs/simplex-carry/` y dashboard experimental. |

Una vez recuperados los launchers, estos ejemplos seleccionan las variantes de las tablas. Los argumentos de los entrenamientos mixtos son porcentajes de **prior**, y las variables de entorno seleccionan el tipo de prior y la corrupción.

```bash
source scripts/scicore/env.sh

# Sudoku desde cero, persistente fijo de ocho pases.
sbatch scripts/scicore/train_persistent_sudoku.sbatch 8 train

# Maze desde cero, rollout lineal16 con la distribución por defecto.
sbatch scripts/scicore/train_structured_rollout.sbatch maze 48910 \
  +algo.rollout_grid_size=16 lr_scheduler.num_warmup_steps=2500

# Sudoku mixto con prior de dos pases, 25% de las actualizaciones.
sbatch scripts/scicore/train_sudoku_mixed.sbatch 25

# Sudoku mixto 75/25 con prior multinomial y corrupción wrong10-correct10.
LAW_SUDOKU_MULTINOMIAL_PRIOR=1 LAW_SUDOKU_CARRY_CORRUPTION=wrong10-correct10 \
  sbatch scripts/scicore/train_sudoku_mixed.sbatch 25

# Maze mixto 75/25 con prior multinomial.
sbatch scripts/scicore/train_maze_mixed.sbatch 25
```

Para evaluar un nuevo checkpoint, copiar el plan reciente y actualizar la ruta de `checkpoints`, el job de entrenamiento, el número de updates y las condiciones de evaluación. El evaluador exige un único archivo final `*-<updates>.ckpt` y valida las condiciones y los totales. Poner el plan junto a `evaluate_recent_training.py` y su módulo `evaluate_training_suite.py` en el bundle. Ejecutar `sbatch scripts/scicore/evaluate_recent_training.sbatch "$plan" "$training_job"` desde la raíz. Para Maze se usó la partición RTX 4090 con BF16. Tras las evaluaciones, `.venv/bin/python "$(dirname "$plan")/evaluate_recent_training.py" "$plan" summarize` produce `comparison.csv` y `comparison.json`, incluido el detalle de ejecuciones faltantes.

Para inspeccionar si un job existente acabó, consultar `sacct -j ID --format=JobID,State,ExitCode,Elapsed`. Conservar el config Hydra, la revisión del submódulo, la semilla, el checkpoint, el GPU, la precisión, los resultados por problema y el log. Para ensayar otra semilla, fijar previamente el comparador y el presupuesto. Los resultados históricos de 256 NFE de inferencia y las comparativas de 180/800 NFE de entrenamiento tienen protocolos distintos.

## Apéndice. Aciertos en los seguimientos de inferencia

Resultados a 256 NFE de las tres nuevas rejillas temporales. Cada celda es el número de problemas resueltos. Los controles de la rejilla completa original se incluyen para facilitar la comparación.

| Tarea | Rejilla | T=2 | T=1 | T=0 | T 4→0 | T 3→0 | T 2→0 | T 1→0 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sudoku (2.000) | Lab | 1950 | 1922 | 1771 | 1914 | 1941 | 1949 | 1917 |
| Sudoku (2.000) | Lineal a 0,8 | 1932 | 1919 | 1766 | 1922 | 1943 | 1944 | 1918 |
| Sudoku (2.000) | Lineal a 0,5 | 1950 | 1921 | 1773 | 1920 | 1943 | 1948 | 1916 |
| Sudoku (2.000) | Coseno a 0 | 1949 | 1923 | 1777 | 1913 | 1940 | 1949 | 1916 |
| Sudoku (2.000) | Logarítmico | 1946 | 1917 | 1762 | 1904 | 1935 | 1945 | 1915 |
| Maze (1.000) | Lab | 860 | 875 | 875 | 870 | 876 | 875 | 875 |
| Maze (1.000) | Lineal a 0,8 | 563 | 843 | 849 | 852 | 853 | 851 | 849 |
| Maze (1.000) | Lineal a 0,5 | 780 | 862 | 863 | 858 | 865 | 863 | 863 |
| Maze (1.000) | Coseno a 0 | 857 | 874 | 874 | 872 | 875 | 873 | 874 |
| Maze (1.000) | Logarítmico | 861 | 875 | 874 | 868 | 876 | 877 | 874 |
