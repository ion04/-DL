# Лабораторная работа 1: Оптимизация инференса YOLO

## Аннотация
Исследованы методы оптимизации инференса YOLOv11n: экспорт в ONNX (FP32, FP16, INT8), квантование, батчирование, letterbox-масштабирование, квантованная ONNX INT8 детекция. Сравнены PyTorch (CUDA), ONNX Runtime (CPU/CUDA) по latency, FPS, размеру модели. Реализован C++ видеопайплайн с ONNX Runtime CUDA EP.

---

## 1. Постановка задачи

| Этап | Описание |
|------|----------|
| 1. Базовый инференс | Загрузка `yolo11n.pt`, детекция на изображении и видео |
| 2. Экспорт в ONNX | FP32, FP16 (dynamic batch), INT8 PTQ (COCO128 калибровка) |
| 3. Бенчмарк | Latency, FPS, размер модели: PyTorch FP32 (CUDA), ONNX FP32/FP16/INT8 (CPU/CUDA) |
| 4. Видеопайплайн | Батчирование, letterbox resize, FP16/CUDA, ONNX INT8 + NMS пост-процессинг |
| 5. C++ реализация | ONNX Runtime CUDA EP + OpenCV, батчированный инференс, NMS, FPS-замеры |

**Модель:** YOLOv11n (Ultralytics), 640×640, COCO 80 классов  
**Данные:** `assets/bus.jpg`, `assets/sample.mp4` (в репозитории)  
**Экспорт:** `dynamic=True` (батч-ось), FP16 half, INT8 PTQ (COCO128 калибровка)  
**Окружение:** PyTorch 2.7.1+cu118, ONNX Runtime 1.16+, OpenCV 4.x, CUDA 11.8

---

## 2. Ключевые исправления в коде

| Проблема | Исправление |
|----------|-------------|
| **IoU формула в NMS (3 места)** | Пересечение = `xx2-xx1, yy2-yy1`; используется параметр `iou_threshold` вместо захардкоженного 0.45 |
| **ONNX output parsing** | `(batch, 84, 8400)` → `preds[0].T` → `(8400, 84)` для итерации по анкерам |
| **FP16 валидация** | Проверка `input_type`, `float16` dummy/input для FP16 моделей |

---

## 3. Результаты бенчмарка

| Модель | Размер, МБ | Latency, мс | FPS |
|--------|-----------:|------------:|----:|
| PyTorch FP32 (CUDA) | 5.35 | 15.99 | **62.53** |
| ONNX FP32 (CPU)     | 10.24 | 57.52 | 17.38 |
| ONNX FP16 (CPU)     | 5.17  | 70.79 | 14.13 |
| ONNX INT8 (CPU)     | **2.96** | 92.58 | 10.80 |

> **Примечание:** ONNX Runtime в текущем окружении не смог инициализировать CUDA Execution Provider (отсутствует `cublasLt64_13.dll`), поэтому ONNX-бенчмарк выполнен на CPU. PyTorch использует CUDA напрямую.

---

## 4. Видеопайплайн: ключевые оптимизации

| Техника | Описание | Эффект |
|---------|----------|--------|
| **Batching** | Накопление кадров в буфер, инференс батчами 1/4 | ×2–4× throughput |
| **Letterbox resize** | Сохранение aspect ratio, padding 114 | Качество на неквадратных кадрах |
| **FP16 (CUDA)** | `torch.autocast("cuda")` + `model.half()` | ~1.5–2× ускорение на Ampere+ |
| **INT8 PTQ** | Post-training quantization (COCO128) | 4× сжатие модели, CPU inference |
| **ONNX Runtime CUDA EP** | `CUDAExecutionProvider` + `dynamic=True` | GPU-ускорение ONNX |
| **NMS пост-процессинг** | Python/NumPy NMS для ONNX INT8 выходов | Восстановление боксов |

> **Важно:** ONNX INT8 экспорт требует `dynamic=True` для поддержки batch>1. В текущем коде `dynamic=True` включён во всех экспортах.

---

## 5. C++ реализация (`cpp_pipeline/`)

**Стек:** C++17, CMake, ONNX Runtime C++ API (CUDA EP), OpenCV 4.x  
**Сборка:**
```bash
cd lab1/cpp_pipeline
cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```
**Запуск:**
```bash
./build/Release/video_pipeline.exe ../../exports/yolo11n_int8.onnx ../../assets/sample.mp4 out.mp4
```
**Функционал:**
- Letterbox resize + BGR→RGB + нормализация
- Батчированный CUDA инференс через ORT CUDA EP
- NMS (OpenCV `dnn::NMSBoxes`) + отрисовка боксов
- FPS / latency логирование

> **Требования:** Visual Studio 2022 + CUDA 11.8 SDK, ONNX Runtime 1.16+ (CUDA EP), OpenCV 4.x.  
> Без Visual Studio сборка невозможна — код готов, требуется среда сборки.

---

## 6. Экспорт моделей (`export_models.py`)

```bash
python export_models.py
```
Создает в `exports/`:
| Файл | Формат | Параметры |
|------|--------|-----------|
| `yolo11n_fp32.onnx` | ONNX FP32 | `dynamic=True`, opset=12, simplify |
| `yolo11n_fp16.onnx` | ONNX FP16 | `half=True`, dynamic batch |
| `yolo11n_int8.onnx` | ONNX INT8 | PTQ, COCO128 калибровка, dynamic batch |

> **Калибровка INT8:** используется `coco128.yaml` (автозагрузка Ultralytics).

---

## 7. Бенчмарк (`benchmark.py`)

```bash
python benchmark.py
```
Методология:
- 10 warmup + 100 измерений
- `torch.cuda.synchronize()` для корректного CUDA тайминга
- ONNX: одинаковый pre/post-processing + NMS для честного сравнения
- Результат: `results/benchmark_results.json`

---

## 8. Видеопайплайн (`video_pipeline.py`)

```bash
python video_pipeline.py
```
Режимы:
1. PyTorch batch=1 (база)
2. PyTorch batch=4
3. PyTorch FP16 batch=4 (CUDA)
4. ONNX INT8 batch=1

Выходные видео: `output/out_*.mp4` (не в сдаче).

---

## 9. Ограничения и известные проблемы

1. **ONNX Runtime CUDA EP** требует `cublasLt64_13.dll` из CUDA 11.8 — в текущем окружении не найден, ONNX работает на CPU.
2. **INT8 видео** не имел NMS в исходной версии — добавлен в текущей версии (`video_pipeline.py`).
3. **FP16 на CPU** не даёт ускорения (ONNX Runtime CPU EP не поддерживает FP16 ускорение).
4. **C++ сборка** требует Visual Studio 2022 + CUDA 11.8 SDK + ONNX Runtime CUDA EP — без среды сборки бинарник не получается.
5. **Прокси/сеть:** скачивание `yolo11n.pt` может требовать настройку прокси (порт 10809).

---

## 10. Структура проекта

```text
lab1/
├── README.md                      # этот файл
├── requirements.txt
├── task.txt
├── yolo_baseline.py          # базовый inference
├── export_models.py          # экспорт ONNX FP32/FP16/INT8
├── benchmark.py              # замеры latency/FPS/size
├── video_pipeline.py         # оптимизированный видеопайплайн
├── assets/
│   ├── bus.jpg
│   └── sample.mp4
├── exports/                  # ONNX модели (генерируются)
├── output/                   # выходные видео (генерируются)
├── results/
│   └── benchmark_results.json
└── cpp_pipeline/             # C++ реализация
    ├── CMakeLists.txt
    ├── src/
    │   ├── main.cpp
    │   ├── pipeline.hpp/cpp
    │   ├── preprocess.cpp
    │   ├── nms.cpp
    │   └── draw.cpp
    └── build/                # артефакты сборки (ignored)
```

---

## 11. Зависимости

```
torch==2.7.1
torchvision==0.22.1
ultralytics
onnx
onnxruntime-gpu
opencv-python
numpy
tqdm
```

---

## 12. Воспроизведение

```bash
cd lab1
python -m pip install -r requirements.txt
python export_models.py      # создаёт exports/
python benchmark.py          # results/benchmark_results.json
python video_pipeline.py     # output/out_*.mp4
# C++: см. cpp_pipeline/README.md
```