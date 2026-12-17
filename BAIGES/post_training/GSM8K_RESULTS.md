# GSM8K · ¿Cuánto se aprende con 597 correcciones?

A 64 pasadas, el modelo ajustado resolvió **36 problemas más** que LAW en una evaluación adicional de 3.154 preguntas de GSM8K, 2,4 veces el tamaño del test oficial. Recuperó 118 problemas que LAW fallaba y perdió 82 que LAW acertaba. En el test oficial también ganó ocho aciertos, aunque la diferencia allí es compatible con el azar.

| Evaluación a 64 pasadas | LAW FT15k | Con revisiones | Diferencia en puntos porcentuales (IC 95%) |
|---|---:|---:|---:|
| Evaluación interna · 3.154 preguntas | 2.022 (64,11 %) | **2.058 (65,25 %)** | **+1,14** [+0,25, +2,03] |
| Test oficial · 1.319 preguntas | 764 (57,92 %) | **772 (58,53 %)** | +0,61 [−0,76, +1,97] |

Las dos filas proceden de GSM8K. La primera usa preguntas de la partición de entrenamiento que ninguno de los tres checkpoints seleccionados había usado para sus revisiones. Se identificaron reconstruyendo los lotes después de entrenar. En la segunda se usa el test público completo. El modelo y la pregunta se comparan con el mismo ruido inicial, temperatura 1 y decodificación final por argmax. Se aplica el evaluador del laboratorio con límites de ejecución y un filtro de sintaxis.

La mejora interna es significativa (McNemar bilateral exacto, *p* = 0,013 y *p* = 0,039 tras corregir seis comparaciones con Holm). El test oficial sigue siendo inconcluyente (*p* = 0,451). Los intervalos se obtienen remuestreando preguntas emparejadas. Solo se entrenó una semilla por variante.

## Qué aprendía el modelo

LAW escribe un programa de Python para resolver cada problema. Durante el ajuste se toma una versión intermedia del programa que el propio modelo está generando. Si ya calcula el número correcto, se conserva. Si falla, Luna recibe el enunciado, la solución de referencia y el programa, e intenta corregirlo cambiando lo mínimo posible. Si el programa ni siquiera devuelve un número, puede reconstruirlo. Se comprueba el resultado antes de usarlo para enseñar a LAW qué debería producir en la siguiente pasada. En evaluación, LAW trabaja solo.

**Ejemplo ilustrativo.** Para «3 cajas de 8 lápices», si el programa devuelve `cajas + lapices_por_caja`, la corrección ideal cambia únicamente `+` por `*`. Verificar que devuelve 24 permite aceptar la corrección para ese ejemplo. No garantiza que el razonamiento sea general.

| Hasta la actualización 200 | Recuento |
|---|---:|
| Problemas distintos de GSM8K | 1.467 |
| Intentos generados, contando repeticiones | 1.664 |
| Ya correctos y conservados | 1.013 |
| Erróneos | 651 |
| Correcciones verificadas y usadas | **597 de 651 (91,7 %)** |
| Intentos descartados | 54 |

¿Por qué hay más intentos que problemas? 1.283 preguntas aparecieron una vez, 171 dos veces y 13 tres veces. Las 597 correcciones cuentan intentos, no necesariamente preguntas distintas. Incluyen 187 reparaciones de los 208 programas sin resultado numérico aceptado por el verificador de entrenamiento.

El nombre **10 %** describe el plan completo de 500 actualizaciones. Al guardar el mejor modelo se habían hecho 26 lotes de revisión y 174 lotes convencionales de TinyGSM, con 64 ejemplos por lote. Por tanto, hubo también 11.136 ejemplos convencionales. El coste estimado de Luna hasta ese punto fue de 0,15 USD, sin incluir GPU ni las otras variantes.

## Qué conclusión llevar al informe

El método obtiene una señal de aprendizaje incluso de un intento fallido, sin esperar a que LAW descubra por sí solo otra solución correcta. El ajuste combinó revisiones y entrenamiento convencional. Aislar el efecto de las correcciones y comparar la eficiencia con aprendizaje por refuerzo requiere controles con presupuestos equivalentes.

El presupuesto de inferencia importa. Con 16 pasadas, el modelo ajustado baja del 57,94 % al 54,78 % en la evaluación interna, promediando cuatro inicializaciones. Con 64 pasa del 64,11 % al 65,25 %. En el test oficial a 128 pasadas, LAW alcanza 779 aciertos frente a 772 del ajustado. La ventaja observada a 64 pasadas depende de la configuración.

[Resultados por pregunta](results/gsm_replication_pairs.csv) · [Seis comparaciones](results/gsm_replication.csv) · [Test oficial](results/gsm_official_lab.csv) · [Presupuesto de inferencia](results/gsm_budget_breakdown.csv) · [Protocolo y controles](RUN_NOTES.md)

## Acceso a los modelos

Para reproducir el resultado principal, elegir la fila del **10 %**. Los tres modelos se seleccionaron en validación a 64 pasadas. Solo el del 10 % pasó al test oficial. El número de actualización indica cuándo se guardaron los pesos durante el ajuste. Las 64 pasadas son las que se hacen después, al resolver una pregunta.

El modelo del 10 %, su tokenizer y la configuración de inferencia están en [Hugging Face](https://huggingface.co/jromerodiaz/law-epfl-unibas/tree/073ec30926fcc7e8460ac55c7e5d06bececd7f6c/gsm8k). El peso publicado coincide por SHA-256 con el checkpoint evaluado en la actualización 200.

| Variante | Actualización | Archivo original en Scratch | Nombre en el paquete |
|---|---:|---|---|
| 5 % | 450 | `revision05/best.ckpt` | `law-gsm-05.ckpt` |
| **10 %** | **200** | `revision10/best.ckpt` | `law-gsm-10.ckpt` |
| 25 % | 250 | `revision25/best.ckpt` | `law-gsm-25.ckpt` |

Los archivos originales están bajo `/scratch/baiges/topoformer-experiments/gsm-all-20261214-114505/` en EPFL RCP. El checkpoint `final.ckpt` corresponde a la actualización 500. Las huellas de los tres checkpoints seleccionados están en la columna `sha256` de [este CSV](results/gsm_confirm_summary.csv). El modelo de partida del laboratorio se descarga desde la raíz del repositorio con `scripts/download.sh gsm8k-ft15k`.

### Comprobación de carga

Desde la raíz del repositorio con el submódulo `github/law` inicializado (revisión `3055c55`), el entorno de [inferencia](../interpretability/requirements-collection.txt) y PyTorch 2.7.1. El ejemplo carga los pesos en CPU y comprueba el tokenizer. No genera respuestas ni necesita la API de Luna.

```bash
export LAW_DIR="/ruta/a/inference"
python -B - <<'PY'
import os
from pathlib import Path
from BAIGES.interpretability import native

root = Path(os.environ["LAW_DIR"])
backbone, _ = native.import_law()
state = native.read_checkpoint(root / "law-gsm-10.ckpt")
model = native.Model(state, backbone)
tok = native.Tokenizer.from_file(str(root / "tokenizer.json"))
assert state["step"] == 200 and tok.token_to_id("[PAD]") == 49152
print(state["step"], model.vocab_size)
PY
```

La salida esperada es `200 49153`. Para probar otra variante, cambiar el nombre del archivo y la actualización esperada. [Código de evaluación](heldout.py) · [Cómo se generan los programas](revisions.py) · [Notas de entrenamiento](RUN_NOTES.md).
