# Лабораторные работы по Deep Learning (PyTorch / TensorFlow)

Репозиторий содержит 4 лабораторные работы: экспорт/квантование YOLO, SAM/ASAM оптимизация, NoisyNet на CIFAR-10-C, Conv VAE сжатие CelebA.

---

## Лабораторная работа 1: Экспорт, квантование и видеопайплайн YOLO

**Папка:** `lab1/`

### Что реализовано
- Экспорт YOLO11n в ONNX: FP32 (dynamic/fixed), FP16, INT8 (Ultralytics PTQ)
- **Правильное INT8 квантование** через ONNX Runtime QDQ (4 варианта: head-float, convs, whole, dynamic)
- Кастомная калибровка на кадрах целевого видео (`FrameCalibrationReader`)
- Видеопайплайн: батчинг (1/4), FP16 на CUDA, ONNX INT8 + NMS на CPU, letterbox препроцессинг
- Два бенчмарка: базовый (`benchmark.py`) и полный INT8 (`benchmark_int8.py` с mAP/agreement)

### Ключевые файлы
| Файл | Назначение |
|------|------------|
| `export_models_int8.py` | **Готовый INT8** (head-float = 39.7ms, 100% agreement) |
| `benchmark_int8.py` | Полный бенчмарк: CPU latency, mAP COCO128, agreement с FP32 |
| `video_pipeline.py` | Видео-инференс с батчингом и INT8 |
| `benchmark.py` | Базовый бенчмарк 1 картинка |

### Результаты (Intel i5-8300H, CPU)

**Базовый бенчмарк** (1 картинка, letterbox):
| Модель | Latency | FPS | Размер |
|--------|---------|-----|--------|
| **PyTorch FP32** | **14.0 ms** | **71.2** | 5.4 MB |
| ONNX FP32 | 53.4 ms | 18.7 | 10.5 MB |
| ONNX FP16 | 51.7 ms | 19.3 | 5.5 MB |
| ONNX INT8 (Ultralytics) | 92.7 ms | 10.8 | 3.0 MB |

**Полный INT8 бенчмарк** (50 кадров, mAP, agreement):
| Модель | Latency | FPS | mAP50-95 | Agreement |
|--------|---------|-----|----------|-----------|
| **INT8 head-float**  | **39.7 ms** | **25.2** | **0.410** | **100%** |
| INT8 convs only | 57.9 ms | 17.3 | 0.416 | 100% |
| INT8 whole graph | 39.5 ms | 25.3 | 0.000 | 0% |
| INT8 dynamic | 94.5 ms | 10.6 | 0.476 | 100% |

---

## Лабораторная работа 2: SAM/ASAM на Wine Quality

**Папка:** `lab2/`

### Что реализовано
- 5-fold CV на Wine Quality (white), 4898 сэмплов, MLP регрессия
- Реализация `SAM` и `ASAM` оптимизаторов поверх Adam
- **Исправлен ASAM** под Kwon et al. (2021): возмущение требует `weight²` для scale-invariance
- Early stopping, checkpoint restore, fixed seeds

### Ключевой код (`train_fast.py`)
```python
# ASAM first_step:
weight = (p.abs() + eta) ** 2   # T_θ²
scale = rho * weight / grad_norm
e_w = p.grad * scale            # ρ · T_θ² · g / ||T_θ · g||₂
```

### Результаты (5 фолдов, mean ± std)

| Оптимизатор | MSE | R² | Время/фолд |
|-------------|-----|-----|------------|
| **Adam** | **0.5247 ± 0.0276** | **0.3303 ± 0.0258** | 11.4s |
| SAM (ρ=0.05) | 0.5325 ± 0.0246 | 0.3201 ± 0.0257 | 15.2s |
| SAM (ρ=0.1) | 0.5390 ± 0.0252 | 0.3118 ± 0.0249 | 15.1s |
| ASAM (ρ=0.5) | 0.5924 ± 0.0294 | 0.2435 ± 0.0345 | 17.3s |
| ASAM (ρ=1.0) | 0.5913 ± 0.0253 | 0.2451 ± 0.0219 | 16.8s |

**Вывод:** Adam превосходит SAM/ASAM на этом табличном таске. SAM/ASAM дают выгоду на глубоких сетях.

---

## Лабораторная работа 3: NoisyNet на CIFAR-10-C (TensorFlow)

**Папка:** `lab3/`

### Что реализовано
- NoisyNet с **factorized Gaussian noise** (Fortunato et al., 2018) в dense-слоях
- Кастомный `AdamClip` — adaptive per-coordinate gradient clipping (Keras 3 API)
- Обучение на CIFAR-10 clean (40k/10k/10k), тест на CIFAR-10-C (15 типов × severity 5)
- **Критический фикс**: CIFAR-10-C slicing исправлен — severity 5 теперь 8000-9999 (было 40000-49999)

### Сравнение 3 оптимизаторов для NoisyNet
| Оптимизатор | Тип клиппинга |
|-------------|---------------|
| `adam` | Нет |
| `adam_clipnorm` | Global norm (‖g‖₂) |
| `adamclip` | **Per-coordinate adaptive** (k·√v̂) |

### Результаты

| Модель | Clean Acc | Corrupted Acc | Best Val | Время |
|--------|-----------|---------------|----------|-------|
| Standard + Adam | 0.6615 | 0.6309 | 0.6660 | 126.9s |
| **NoisyNet + Adam** | **0.6743** | **0.6352** | **0.6824** | 130.2s |
| NoisyNet + Adam (clipnorm) | 0.6622 | 0.6260 | 0.6661 | 136.0s |
| NoisyNet + AdamClip | 0.5512 | 0.5067 | 0.5469 | 110.3s |

**Вывод:** NoisyNet + Adam даёт лучший результат. AdamClip (clip_k=3.0) слишком агрессивен.

---

## Лабораторная работа 4: Conv VAE для сжатия изображений CelebA

**Папка:** `lab4/`

### Что реализовано
- **Conv VAE** (энкодер 32→64→128→256, латент 128, транспонированная свертка в декодере)
- Loss: `λ·BPP + α·MSE + β·(1−MS‑SSIM) + γ·LPIPS` (α=1, β=1, γ=0.1)
- **ANS-кодек** (`constriction`) для реального измерения BPP (QuantizedGaussian prior, round-trip verified)
- Rate-Distortion кривые для 4 λ ∈ {0.04, 0.1, 0.25, 0.6}
- Сравнение с JPEG/WebP через matched-quality BD-rate на 512 тестовых изображениях

### Ключевые файлы
| Файл | Назначение |
|------|------------|
| `train_vae.py` | Основное обучение VAE (с поддержке eval-only ANS пересчёта) |
| `train_rd_sweep.py` | RD-sweep 4 λ (отдельные модели) |
| `codec.py` | ANS энкодер/декодер + квантование латента |
| `baseline_rd.py` | JPEG/WebP бейзлайн + BD-rate |

### Результаты (3 эпохи, 20k train, CelebA 128×128)

| Метрика | Значение (best λ=0.04) |
|---------|------------------------|
| PSNR | 26.76 dB |
| MS‑SSIM | 0.9687 |
| LPIPS | 0.0693 |
| BPP (ANS, file) | 2.6710 |

### RD кривые (4 λ, 512 test)

| λ | BPP (ANS) | PSNR | MS‑SSIM | LPIPS |
|---|-----------|------|---------|-------|
| 0.04 | 2.0985 | 25.07 | 0.9447 | 0.0965 |
| 0.1  | 1.6967 | 24.07 | 0.9303 | 0.1178 |
| 0.25 | 1.4362 | 22.79 | 0.9085 | 0.1528 |
| 0.6  | 1.2875 | 21.88 | 0.8893 | 0.1838 |

### Matched-quality BD-rate vs классических кодеков

| Метрика | vs JPEG | vs WebP |
|---------|---------|---------|
| PSNR | **+200.0 %** | нет пересечения |
| MS‑SSIM | **+159.4 %** | +712.6 % (пересечение узкое) |
| LPIPS | **+134.3 %** | +533.9 % |

*Положительный BD-rate означает, что VAE тратит больше бит при равном качестве (base JPEG/WebP выигрывают на этом обучении).*

### Ограничения
1. **Укороченное обучение:** 3 эпохи, 20k из 162k train. Полный прогон ≈ 40 ч.
2. **RD в `results.json` плоская** — λ меняется только при evaluate. Настоящие кривые из отдельных моделей в `results/`.
3. **ANS-приоритизация:** фиксированный `prior_sigma=0.5`, `max_symbol=8`.
4. **Чекпоинты (.pt) исключены** — для воспроизведения запустите `train_rd_sweep.py`.

---

## Структура репозитория

```
pytorch/
├── lab1/                    # YOLO Export/Quantization/Video
│   ├── export_models_int8.py   # Production INT8 (ORT QDQ)
│   ├── benchmark_int8.py       # Полный бенчмарк INT8
│   ├── video_pipeline.py       # Видеопайплайн
│   └── exports/                # ONNX модели
│
├── lab2/                    # SAM/ASAM Wine Quality
│   ├── train_fast.py           # K-fold CV 
│   └── results.json            # Метрики per-fold
│
├── lab3/                    # NoisyNet CIFAR-10-C (TF)
│   ├── train_noisynet_tf_cifarc.py  # Обучение 
│   └── results_tf_cifarc.json       # Результаты
│
├── lab4/                    # Conv VAE CelebA Compression
│   ├── train_vae.py            # Основное обучение VAE
│   ├── train_rd_sweep.py       # RD-sweep 4 λ
│   ├── codec.py                # ANS кодек
│   ├── baseline_rd.py          # JPEG/WebP BD-rate
│   └── results/                # RD кривые, реконструкции, BD-rate
│
└── README.md                
```

---

## Быстрый запуск

### Lab 1 
```bash
python export_models_int8.py    # Экспорт 4 INT8 вариантов + FP32/FP16
python benchmark_int8.py        # Полный бенчмарк (mAP, agreement)
python benchmark.py             # Базовый бенчмарк
```

### Lab 2
```bash
python train_fast.py            # 5-fold CV, результаты в results.json
```

### Lab 3
```bash
python train_noisynet_tf_cifarc.py   # Обучение 5 конфигураций
```

### Lab 4
```bash
python train_vae.py --epochs 3 --train-subset 20000          # Основное обучение
python train_rd_sweep.py --epochs 3 --train-subset 20000     # RD-sweep 4 λ
python baseline_rd.py --vae-summary results/rd_summary.json  # BD-rate vs JPEG/WebP
```

---

## Зависимости

### Lab 1 (PyTorch + ONNX Runtime)
```bash
pip install ultralytics onnxruntime onnx opencv-python numpy
pip install onnxruntime-tools  # для quant_pre_process
```

### Lab 2 (PyTorch + sklearn)
```bash
pip install torch pandas scikit-learn
```

### Lab 3 (TensorFlow)
```bash
pip install tensorflow tensorflow-datasets
# CIFAR-10-C данные в lab3/CIFAR-10-C/
```

### Lab 4 (PyTorch + constriction)
```bash
pip install torch torchvision torchaudio lpips
pip install constriction  # ANS кодек
