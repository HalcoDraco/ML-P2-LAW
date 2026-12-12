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
