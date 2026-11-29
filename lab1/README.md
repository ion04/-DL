# Лабораторная работа 1: Экспорт, квантование и видеопайплайн YOLO

Реализация полного пайплайна: экспорт YOLO в ONNX (FP32/FP16/INT8), квантование через ONNX Runtime (QDQ), бенчмарк на видео и оценка качества.

## Структура

```
lab1/
├── yolo_baseline.py          # Базовый инференс YOLO11n (изображение + видео)
├── video_pipeline.py         # Оптимизированный видеопайплайн (batching, FP16, ONNX INT8)
├── export_models.py          # Экспорт через Ultralytics (FP32/FP16/INT8 PTQ)
├── export_models_int8.py     # **Правильный INT8 через ORT QDQ** (4 варианта)
├── benchmark.py              # Бенчмарк latency/FPS/размер (статичный)
├── benchmark_int8.py         # **Полный бенчмарк INT8** (latency, mAP, agreement)
├── assets/                   # Тестовые данные (bus.jpg, sample.mp4)
├── exports/                  # Экспортированные ONNX модели
└── results/                  # JSON с результатами бенчмарков
```

## Что реализовано

### 1. Экспорт моделей (`export_models.py`)
- **FP32** — динамический batch, opset 13
- **FP16** — веса FP16, I/O FP32
- **INT8 (Ultralytics PTQ)** — калибровка на COCO128, весь граф квантуется

### 2. Правильное INT8 квантование (`export_models_int8.py`)
Реализовано **4 варианта** через `onnxruntime.quantization` (QDQ формат):

| Вариант | Описание |
|---------|----------|
| **head-float** | Backbone+neck в INT8, Detect head (decoder) во float |
| convs only | Только weighted ops (Conv, Gemm, MatMul)  |
| whole graph | Весь граф в INT8 |
| dynamic | Только веса (ConvInteger) | 

**Ключевые преимущества:**
- Кастомная калибровка на кадрах **целевого видео** (`FrameCalibrationReader`)
- Исключение декодера головы (`nodes_to_keep_float` — head-float scope)
- QDQ формат, per-channel weights, U8S8 activations
- `QuantizeBias=False` — избегает ошибку DequantizeLinear axis
- Сохранение метаданных Ultralytics (names, stride, imgsz)

### 3. Видеопайплайн (`video_pipeline.py`)
- Батчинг (batch=1, 4)
- FP16 на CUDA
- ONNX INT8 инференс + NMS на CPU
- Letterbox препроцессинг

### 4. Бенчмарки
- `benchmark.py` — статичный (1 картинка, latency/FPS/размер)
- `benchmark_int8.py` — полный: **CPU latency + mAP на COCO128 + agreement с FP32 на видео**

## Запуск

### Установка
```bash
pip install ultralytics onnxruntime onnx opencv-python numpy
# Для INT8 квантования:
pip install onnxruntime-tools  # quant_pre_process
```

### 1. Базовый инференс
```bash
python yolo_baseline.py
```

### 2. Экспорт моделей (Ultralytics)
```bash
python export_models.py
```

### 3. Правильный INT8 экспорт (рекомендуется)
```bash
python export_models_int8.py
```
Создаст в `exports/`:
- `yolo11n_fp32.onnx` (dynamic)
- `yolo11n_fp32_fixed.onnx` (fixed shape для квантования)
- `yolo11n_fp16.onnx`
- `yolo11n_int8_head-float.onnx` 
- `yolo11n_int8_convs.onnx`
- `yolo11n_int8_whole.onnx`
- `yolo11n_int8_dynamic.onnx`

### 4. Бенчмарк INT8
```bash
python benchmark_int8.py
```
Результаты в `results/int8_benchmark.json`.

## Результаты (Intel i5-8300H, CPU)

### Базовый бенчмарк (`benchmark.py` — 1 картинка, letterbox)

| Модель | Latency | FPS | Размер |
|--------|---------|-----|--------|
| **PyTorch FP32** | **14.0 ms** | **71.2** | 5.4 MB |
| ONNX FP32 | 53.4 ms | 18.7 | 10.5 MB |
| ONNX FP16 | 51.7 ms | 19.3 | 5.5 MB |
| ONNX INT8 (Ultralytics) | 92.7 ms | 10.8 | 3.0 MB |

### Полный INT8 бенчмарк (`benchmark_int8.py` — 50 кадров видео, mAP, agreement)

| Модель | Latency | FPS | Размер | mAP50-95 | Agreement |
|--------|---------|-----|--------|----------|-----------|
| FP32 (dynamic) | 51.4 ms | 19.4 | 11.0 MB | 0.511 | 100% |
| FP16 | 48.2 ms | 20.7 | 5.7 MB | 0.510 | 100% |
| **INT8 head-float**  | **39.7 ms** | **25.2** | **3.2 MB** | **0.410** | **100%** |
| INT8 convs only | 57.9 ms | 17.3 | 3.1 MB | 0.416 | 100% |
| INT8 whole graph | 39.5 ms | 25.3 | 3.1 MB | **0.000** | **0%** |
| INT8 dynamic | 94.5 ms | 10.6 | 3.0 MB | 0.476 | 100% |

### Выводы
- **INT8 head-float** — единственный production-ready вариант: 1.3x ускорение, 3.4x сжатие, минимальная потеря mAP (-0.10), идеальное совпадение детекций с FP32
- **INT8 whole graph** уничтожает качество — квантуется sigmoid/softmax декодера, вероятности округляются до 0
- **INT8 convs-only** медленнее FP32 — накладные расходы QDQ без полного квантования активаций
- **INT8 dynamic** в 2x медленнее — ConvInteger на CPU неоптимален

## Файлы результатов
- `exports/yolo11n_int8_head-float.onnx` — рекомендуемая модель для деплоя
- `results/int8_benchmark.json` — полные метрики
- `results/benchmark_results.json` — базовый бенчмарк

## Примечания
- Для GPU (CUDA/TensorRT) INT8 даёт больший выигрыш
- Калибровка на целевом видео критична для качества
- Оpset 13 обязателен для per-channel DequantizeLinear (атрибут `axis`)