# Ablaciones del número de pasos de LAW

Comparamos presupuestos de muestreo $N$ sobre los mismos problemas. La primera pregunta fue si $N=L$ mejora la exactitud, donde $L$ es la longitud total de la secuencia, incluido el prompt. Ahora buscamos el presupuesto más pequeño que conserva la exactitud y comprobamos si más pasos aportan alguna mejora.

Cada valor de $N$ requiere una ejecución independiente. El presupuesto determina la rejilla temporal del muestreador. La exactitud al paso 32 de una trayectoria de 256 sirve para explorar, mientras que la ablación a 32 se mide con `--steps 32` y su decodificación muestreada final.

## Configuración

| Modelo | Muestra | $L$ | Temperatura | Lote | Semilla de muestreo |
|---|---|---:|---:|---:|---:|
| `sudoku-hard` | Primeros 128 sudokus difíciles de validación | 180 | 1 | 64 | 1 |
| `maze-hard` | Primeros 16 laberintos de validación | 800 | 1 | 16 | 1 |
| `gsm8k-ft50k` | Primeros 32 problemas de test | 512 | 0,1 | 4 | 1 |

Las tres muestras corresponden al ZIP original `recordings_all_20261118-123806`. Usar los checkpoints de [`models.toml`](models.toml), inicialización por tokens, actualización LAW y el mismo dispositivo en las ejecuciones de cada comparación. La semilla 2 de Sudoku cambia la semilla de muestreo. Conserva el checkpoint `sudoku-hard`.

- **Presupuestos comunes**: 1, 2, 4, 6, 8, 16, 32, 64, 96, 512 y 1024.
- **Sudoku, semilla 1**: añadir 48, 135, 180 y 225.
- **Sudoku, semilla 2**: comparar 48 y 64 con 135.
- **Referencias del ZIP en CUDA**: Sudoku 122/128 y Maze 15/16 a 256 pasos. GSM8K 16/32 a 64 pasos con temperatura 0,1.

En Sudoku cuenta la solución completa exacta. En Maze cuenta cualquier camino mínimo válido que conserve el laberinto. En GSM8K cuenta que el programa generado devuelva la respuesta correcta en la evaluación del laboratorio.

## Resultados registrados

Las siguientes ejecuciones nuevas se realizaron en CPU. La referencia del ZIP usa CUDA, así que conviene distinguirla al interpretar cualquier diferencia.

| Dataset | Pasos $N$ | Exactitud final |
|---|---|---:|
| Sudoku | 16 | 121/128 |
| Sudoku | 32 | 122/128 |
| Sudoku | 48 | 123/128 |
| Sudoku | 64, 96, 135, 180, 225 | 124/128 en cada ejecución |
| Maze | 16 | 14/16 |
| Maze | 32 | 15/16 |

Los presupuestos de Sudoku a partir de 64 resolvieron el mismo conjunto de 124 sudokus. Frente a 135, las ejecuciones de 16, 32 y 48 perdieron 3, 2 y 1 aciertos respectivamente, sin ganar otros. Maze a 64, GSM8K a 16 y Sudoku con semilla 2 a 48 se interrumpieron antes de producir métricas finales. Los presupuestos **1, 2, 4, 6, 8, 512 y 1024** quedan pendientes en los tres datasets.

## Cómo continuar con Codex

Desde la raíz del repo, seguir la preparación del [README](README.md). En una instalación nueva:

```bash
scripts/lab.sh init
scripts/setup_env.sh
scripts/download.sh sudoku-hard
scripts/download.sh maze-hard
scripts/download.sh gsm8k-ft50k
```

La primera ejecución prepara la caché de su dataset. Para ver las referencias del ZIP y retomar el trabajo previo, importar también los archivos compartidos. El archivo original y un segundo archivo con las ejecuciones nuevas completas se pueden importar por separado, si se dispone de ambos. Si solo se dispone de la carpeta descomprimida original, empaquetarla conservando `manifest.json` y `recordings/` en la raíz del archivo.

```bash
python3 scripts/recordings.py import /ruta/recordings_all_20261118-123806.tar.gz
# Opcional, cuando se disponga del archivo de las ablaciones ya grabadas.
python3 scripts/recordings.py import /ruta/ablaciones-law.tar.gz
```

Elegir el dataset y los presupuestos. El siguiente bloque Bash ejecuta cada presupuesto desde el mismo checkpoint y omite las grabaciones completas con la etiqueta esperada. Para recuperar un directorio interrumpido, confirmar que su proceso terminó y moverlo a un directorio fuera de `raw_data/` antes de reintentar. Cada presupuesto se ejecuta desde el principio.

```bash
set -e
model=sudoku-hard                # sudoku-hard, maze-hard o gsm8k-ft50k
seed=1                           # usar 2 solo para la réplica de Sudoku
budgets=(1 2 4 6 8 512 1024)      # ajustar a los presupuestos que se quieran ejecutar

case "$model" in
  sudoku-hard) examples=128; batch=64; temperature=1 ;;
  maze-hard)   examples=16;  batch=16; temperature=1 ;;
  gsm8k-ft50k) examples=32;  batch=4;  temperature=0.1 ;;
  *) exit 1 ;;
esac

for steps in "${budgets[@]}"; do
  tag="sweep_n_equals_l_steps${steps}_T${temperature}_n${examples}_seed${seed}"
  dir="raw_data/$model/$tag"
  if [[ -s "$dir/meta.json" && -s "$dir/metrics.npz" && -s "$dir/problems.jsonl" ]]; then
    continue
  fi
  if [[ -e "$dir" ]]; then
    printf 'Revisar la ejecución incompleta en %s\n' "$dir" >&2
    exit 1
  fi
  .venv/bin/python scripts/record_trajectories.py "$model" \
    --num-examples "$examples" --steps "$steps" --batch-size "$batch" \
    --temperature "$temperature" --seed "$seed" --tag "$tag"
  .venv/bin/python scripts/build_dashboard.py
done
```

- Para retomar Maze pendiente con la semilla 1, usar también `budgets=(64 96)`. Para retomar GSM8K, usar también `budgets=(16 32 64 96)`. Para repetir Sudoku con la semilla 2, usar `budgets=(48 64 135)`.
- Ejecutar primero los presupuestos cortos. Las grabaciones a 512 y 1024 pasos requieren mucho más tiempo y espacio, especialmente GSM8K. En CUDA, comprobar que la GPU está libre antes de lanzar una ejecución larga.
- Abrir [el dashboard](dashboard/index.html) y entrar en **Ablaciones de pasos**. La pestaña muestra los presupuestos medidos y los pendientes para cada dataset.
- Verificar que los problemas y su orden coinciden en `problems.jsonl`. Comparar `correct_sample[:, -1]` en `metrics.npz` con la referencia de la misma muestra, semilla y dispositivo. Reportar aciertos totales, problemas ganados y problemas perdidos.
- Compartir resultados con `scripts/recordings.py export`, como se describe en la sección [Sharing recordings](README.md#sharing-recordings). Los ZIP, checkpoints, grabaciones y datos generados del dashboard van fuera del historial de Git.

Petición para pegar en Codex:

> Lee `AGENTS.md` y `ABLACIONES_LAW.md`. Continúa las ablaciones pendientes en Sudoku, Maze y GSM8K, con los presupuestos y cohortes documentados. Detecta las grabaciones completas, ejecuta solo lo pendiente, verifica la correspondencia problema por problema, reconstruye el dashboard y resume los aciertos y cambios frente a la referencia comparable.
