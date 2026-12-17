# Experimentos de Maze y Sudoku

Desde la raíz de ML-P2-LAW, `train_law/run.py` permite consultar, reproducir y enviar a Slurm los entrenamientos y evaluaciones. El ID de un job agrupa las fases de esa reserva. Un YAML selecciona una sola fase.

| Carpeta | Contenido |
|---|---|
| [configs/training](configs/training/) | Configuración efectiva por tarea, familia y job. Incluye controles, rollouts, estados persistentes, mezclas desde cero y fine-tuning. |
| [configs/evaluation](configs/evaluation/) | Checkpoint, tarea, batch, NFE, temperaturas y semilla. Las evaluaciones de la Tabla 2 y los barridos históricos están en sus propias carpetas. |
| [code](code/) | Implementaciones compartidas de rollout, mezcla y persistencia, diagnóstico de dos pases, callback de timing y barridos. |
| [manifests](manifests/) | Catálogo de recetas, contabilidad Slurm, manifiestos de envío, resúmenes históricos y rutas originales. |

## Lanzamiento

Estos ejemplos parten del entorno del proyecto en sciCORE, con la copia de LAW en `github/law`, sus dependencias, los datasets y los checkpoints publicados. El entorno original usaba PyTorch 2.7.0+cu126, Lightning 2.5.1 e Hydra 1.3.2. Las rutas históricas de datos y checkpoints se resuelven respecto de la raíz del repositorio actual.

```bash
runner=train_law/run.py

# Buscar las variantes 75/25 o localizar una ejecución antigua.
.venv/bin/python "$runner" list table2-from-scratch
.venv/bin/python "$runner" list 35153951

# Comprobar las huellas y mostrar los parámetros que recibirá LAW.
.venv/bin/python "$runner" verify
.venv/bin/python "$runner" compose train_law/configs/training/sudoku/table2-from-scratch/36327397-train.yaml

# Entrenar la mezcla persistente con inyección en Sudoku, con su reserva original.
.venv/bin/python "$runner" submit 36327397

# Repetir las tres condiciones del job de evaluación en una sola reserva.
.venv/bin/python "$runner" submit 36327405

# Evaluar el checkpoint de una repetición con el mismo protocolo.
.venv/bin/python "$runner" submit 36327405 --checkpoint /ruta/al/nuevo.ckpt
```

La evaluación usa el checkpoint histórico por defecto. Para encadenarla a un nuevo entrenamiento, usa su checkpoint final con `--checkpoint`. El lanzador obtiene partición, QoS, GPU, CPU, memoria y tiempo de la entrada correspondiente en el catálogo. `run` ejecuta dentro de una reserva ya asignada. `submit` crea una nueva.

## Procedencia y resultados

Cada repetición crea un directorio propio bajo `runs/maze-sudoku-replays/`. Allí se guardan la referencia al job original, la configuración usada y las salidas del modelo. Al ejecutar un job con varias condiciones, el lanzador también escribe `summary.json`. Los notebooks y las carpetas originales siguen en sus rutas. El índice de artefactos contiene las rutas en sciCORE, incluidas las de los checkpoints, los logs y W&B. [Índice de artefactos](manifests/remote-artifacts.txt) · [Contabilidad y comandos de Slurm](manifests/slurm.psv) · [Cuaderno de experimentos](../MAZE_SUDOKU_EXPERIMENTS.md)

El catálogo distingue el estado histórico de cada job y las recetas reconstruidas mediante `planned: true`. De las 83 recetas de entrenamiento, 79 proceden del YAML guardado por Hydra. Estas cifras incluyen los pilotos y las fases de reanudación. Cuatro planes de Maze se reconstruyeron a partir de manifiestos de jobs fallidos, cancelados o sin enviar. En las 16 condiciones de evaluación de Maze de la Tabla 2 que seguían en cola al hacer el inventario, el checkpoint se selecciona por el número final de actualizaciones del manifiesto. [Catálogo](manifests/catalog.json)

En un job cancelado, `trainer.max_steps` conserva el presupuesto programado. Una repetición completa puede consumir más cómputo que la ejecución interrumpida. Para comparar con una puntuación histórica, la receta de evaluación conserva el checkpoint que realmente se puntuó. El control publicado de Maze y los rollouts con CE, por ejemplo, tienen pérdidas distintas en sus configuraciones.

## Verificación

Las pruebas contrastaron las recetas con los archivos de sciCORE y las reservas con Slurm. Se compararon el código base de LAW, las configuraciones compuestas por Hydra, las curvas de tiempo y el orden de batches y semillas de los barridos. [Huellas de los módulos de LAW](manifests/law-source.sha256)

La prueba de entrenamiento compara cada variante con su implementación histórica en CPU. Usa una capa, ancho 32, secuencia de 16 y batch de cuatro para poder contrastar siete actualizaciones con la misma semilla. Se comprueban pérdidas, pesos finales, estado del generador aleatorio y, cuando corresponde, los tensores del pool persistente. La prueba de evaluación usa los checkpoints publicados completos, dos ejemplos reales por tarea, tres pases y las rejillas oficial, lineal y logarítmica. Estas pruebas cubren la lógica de las actualizaciones y el camino de evaluación. La igualdad bit a bit del checkpoint final en la GPU histórica requiere repetir el entrenamiento completo.

La comprobación numérica se puede repetir con la copia histórica de sciCORE o con sus scripts extraídos manteniendo sus directorios. Desde la raíz de la copia nueva, ejecuta `.venv/bin/python train_law/checks/compare_training.py /ruta/a/la/copia/historica`. [Prueba de equivalencia](checks/compare_training.py)

## Reproducing the training comparisons

From the repository root, use the project Python environment (NumPy and SciPy).

```sh
.venv/bin/python train_law/paired_accuracy.py scratch > /tmp/law-scratch-comparisons.csv
.venv/bin/python train_law/paired_accuracy.py curriculum .cache/pass_curriculum > /tmp/law-curriculum-comparisons.csv
```

The scratch command uses the checked-in correctness vectors in
`results/paired-outcomes.json.gz`. The vectors are in shared validation order
within each task and carry the validation ground-truth fingerprint. The script
recomputes all 54 two-sided McNemar tests and adjusts them together. Its paired
percentile intervals use 200,000 bootstrap draws with seed 20261216. The
rollout-only rows in Table 1 are descriptive because this archive covers the
75/25 sweep.

The curriculum command reads the original LAW `results.json` files from
the cluster. It matches outcomes by validation problem and reports accuracy
intervals, paired difference intervals, and Bonferroni intervals over all ten
differences. It uses 200,000 paired draws with seed 20261216. The paths are
relative to the repository on sciCORE and come from the pilot control
(36584371), the Sudoku and Maze variant arrays (36588817 and 36588826),
and the team checkpoint evaluation (36920064). The aggregate accuracy table
does not contain enough information to reconstruct the paired intervals.

### Checkpoint and evaluation provenance

All accuracy figures below are for the official sampler at temperature 1.
Sudoku uses 180 calls and Maze uses 800.

| Result | Checkpoint or training job | Evaluation job | Accuracy |
| --- | --- | --- | --- |
| Table 1 Sudoku released control | LAW-cs433 seed 1, `81-15385.ckpt` | `35190435_9` on TITAN | 1,919/2,000 (95.95%) |
| Fine-tuning appendix Sudoku released control | Same LAW-cs433 seed 1 checkpoint | `36288618` on RTX 4090 | 1,921/2,000 (96.05%) |
| Table 1 Sudoku Persistent 75/25, without injection | `36327396`, `86-16327.ckpt` | `36327404` | 1,888/2,000 (94.40%) |
| Sudoku Persistent 75/25, with injection | `36327397`, `86-16327.ckpt` | `36327405` | 1,925/2,000 (96.25%) |
| Table 1 Maze Persistent 75/25, without injection | `36327400`, final checkpoint at update 84,211 | `36327413` | 899/1,000 (89.90%) |

The training manifests link the injected Sudoku recipe to job `36327397`
and the unperturbed Maze recipe to job `36327400`. These are the matching
source jobs for the registered uploads `sudoku-persistent-8-injection`
(`86-16327.ckpt`) and `maze-persistent-8` (`21052-84211.ckpt`),
respectively. The registry pins the published SHA-256 digests. To verify the
upload lineage byte for byte, hash the original Slurm checkpoint files and
compare with the corresponding entries in [models.toml](../models.toml).
