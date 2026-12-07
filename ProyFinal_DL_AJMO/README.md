# Proyecto final de Deep Learning: VGG16bn, WA y WA_Star

Código autónomo para comparar tres variantes de VGG16bn en CIFAR-10 y CIFAR-100. Basta con copiar **esta carpeta completa**; no depende del resto de la tesis. Los datos se descargan al ejecutar el entrenamiento. No se incluyen datasets, pesos entrenados ni resultados precalculados.

## 1. Preparación

Abre una terminal **dentro de `Entregable_ProyFin_DL`**. Usa Python 3.11 (entorno de referencia: 3.11.7). Se recomienda un entorno virtual:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

En Linux/macOS, la activación es `source .venv/bin/activate`. Si usarás una GPU NVIDIA compatible, instala primero la versión CUDA 11.8 de PyTorch en ese entorno:

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
```

Después, tanto para CPU como para GPU, instala las dependencias:

```powershell
python -m pip install -r requirements.txt
```

Referencia: [instalación oficial de PyTorch 2.5.1](https://pytorch.org/get-started/previous-versions/). Los scripts seleccionan CUDA automáticamente si está disponible; puedes añadir `--device cpu` o `--device cuda:0`.

## 2. Organización y variantes

| Carpeta/archivo | Contenido |
| --- | --- |
| `VGG16bn/` | Baseline: configuración y entradas de entrenamiento/evaluación. |
| `VGG16bn-WA_Star/` | Entradas comunes para WA normal y WA_Star; dos configuraciones listas para usar. |
| `wa_repro/` | Arquitectura VGG, datos, entrenamiento, checkpoints y comandos compartidos. |
| `Wavelet/WA/wavelet_attention_StarOp.py` | DWT y atención con los dos interruptores independientes. |
| `protocol.json` | Hiperparámetros comunes, procedencia y decisiones de reproducción. |

Las variantes con atención reemplazan los **cinco MaxPool2d** por WA con Haar. La arquitectura restante y el protocolo se conservan. El baseline mantiene esos MaxPool2d.

| Experimento | Configuración | `replace_lh_hl_sum_to_star` | `replace_final_sum_to_star` |
| --- | --- | --- | --- |
| Baseline | `VGG16bn/config.json` | No aplica | No aplica |
| WA normal | `VGG16bn-WA_Star/config_wa.json` | `false` | `false` |
| WA_Star | `VGG16bn-WA_Star/config.json` (predeterminada) | `true` | `true` |

Con ambos en `false`, el módulo calcula WA original: `A = softmax(LH + HL)` y `salida = LL + LL * A`. Con ambos en `true`: `A = softmax(LH * HL)` y `salida = LL * (LL * A)`. El softmax opera sobre canales y `*` es elemento a elemento; PyTorch calcula los gradientes automáticamente. **`--run-name` solo nombra la corrida; la variante la determina su configuración.**

## 3. Ejecutar los experimentos

Cada comando entrena **tres corridas completas** (semillas 1, 2 y 3), de 160 épocas cada una, y evalúa el test oficial al terminar cada época. No hace falta ejecutar después `test.py` para obtener las métricas finales.

**CIFAR-10:**

```powershell
python VGG16bn/train.py --dataset cifar10 --run-name baseline
python VGG16bn-WA_Star/train.py --config VGG16bn-WA_Star/config_wa.json --dataset cifar10 --run-name wa_normal
python VGG16bn-WA_Star/train.py --dataset cifar10 --run-name star_both
```

**CIFAR-100:**

```powershell
python VGG16bn/train.py --dataset cifar100 --run-name baseline
python VGG16bn-WA_Star/train.py --config VGG16bn-WA_Star/config_wa.json --dataset cifar100 --run-name wa_normal
python VGG16bn-WA_Star/train.py --dataset cifar100 --run-name star_both
```

Para revisar la configuración sin descargar datos ni entrenar, añade `--dry-run` a cualquier comando. Para una corrida corta de comprobación, añade `--epochs 1 --seed 1` y usa otro `--run-name`, por ejemplo `prueba`. Las carpetas existentes no se sobrescriben; para repetir un experimento elige un nombre nuevo.

**Protocolo:** imágenes de 32×32, batch de entrenamiento 256, SGD con momentum 0.9 y weight decay 0.0005. El calendario predeterminado sigue el código de referencia: LR 0.1 en épocas 1–81, 0.01 en 82–121 y 0.001 en 122–160. Se aplica padding de 4 píxeles, recorte aleatorio y volteo horizontal al entrenamiento; ambos datasets usan la normalización indicada en `protocol.json`. Se entrena desde cero, sin AMP ni pesos preentrenados. Puedes ajustar los parámetros comunes en `protocol.json` o consultar `python VGG16bn/train.py --help`.

## 4. Resultados y recuperación

Los datasets quedan en `Datasets/CIFAR/`. Con los comandos anteriores, los resultados quedan en estas rutas, **relativas a esta entrega** (`<DATASET>` es `CIFAR10` o `CIFAR100`):

```text
Output_assets_models/VGG16bn/<DATASET>/baseline/
Output_assets_models/VGG16bn-WA_Star/<DATASET>/wa_normal/
Output_assets_models/VGG16bn-WA_Star/<DATASET>/star_both/
```

En cada experimento, `summary.json` contiene la media y desviación estándar muestral de las tres semillas: `best_accuracy_pct` para el mejor test de cada corrida y `final_accuracy_pct` para su última época. Comprueba `all_completed: true`. Cada `seed_1/`, `seed_2/` y `seed_3/` conserva `history.csv`, `train.log`, `metrics.json`, configuración, arquitectura y checkpoints `best.pth`/`last.pth`. `experiment.json` registra también versiones del entorno y hashes del código.

Para reevaluar los tres mejores checkpoints, por ejemplo WA_Star en CIFAR-10:

```powershell
python VGG16bn-WA_Star/test.py --experiment-dir Output_assets_models/VGG16bn-WA_Star/CIFAR10/star_both --data-dir Datasets/CIFAR
```

Para WA normal cambia `star_both` por `wa_normal`; para el baseline usa `VGG16bn/test.py` y `Output_assets_models/VGG16bn/CIFAR10/baseline`. Para CIFAR-100 cambia `CIFAR10` por `CIFAR100`. `--selection last` evalúa la última época. `validate.py` es una entrada equivalente sobre el mismo test oficial, sin un conjunto de validación adicional.

Para retomar una semilla interrumpida desde su última época completa:

```powershell
python VGG16bn-WA_Star/train.py --resume Output_assets_models/VGG16bn-WA_Star/CIFAR10/star_both/seed_1/last.pth --data-dir Datasets/CIFAR
```

Se restauran los interruptores, hiperparámetros, optimizador y estados aleatorios del checkpoint. Este comando termina **solo esa semilla**; si faltan otras que todavía no comenzaron, ejecútalas aparte, por ejemplo con `--seed 2 --run-name star_both_seed2` (cada carpeta tendrá su propio resumen). Conserva toda la carpeta del experimento si la trasladas a otro equipo.

## 5. Referencia y alcance

Baseline y WA se basan en [Wavelet-Attention CNN for Image Classification](https://arxiv.org/abs/2201.09271v1) y su [repositorio, commit de referencia `9202346`](https://github.com/TRillionZxY/WaveletAttention/tree/9202346e8fc9062d432883cf7d6a8ff61a6c9fb3) (`models/cifar/vgg.py` y `models/attentions/wad_module.py`). **WA_Star es la modificación experimental del proyecto**, no un resultado publicado en ese artículo.

Se eligió Haar para ambos datasets siguiendo el código y la figura 4; la wavelet exacta de la tabla 4 es ambigua. Siguiendo el repositorio, el mejor checkpoint se selecciona sobre test, sin validación independiente; por eso se conservan también los resultados de la última época. Las semillas son explícitas, pero cambios de hardware o librerías pueden producir diferencias numéricas; `--deterministic` permite solicitar operaciones deterministas para nuevas corridas.
