# Лабораторные работы 

Репозиторий с четырьмя лабораторными работами: YOLO оптимизация (Lab 1), K‑fold CV с SAM/ASAM (Lab 2), NoisyNet на CIFAR-10-C (Lab 3), Conv VAE сжатие CelebA (Lab 4). Все зависимости собраны в **едином виртуальном окружении `.venv`**.

---

## Статус

| Лаба | Тема | Ключевые метрики |
|------|------|------------------|
| 1 | YOLO inference, ONNX, INT8, видеопайплайн, C++ | PyTorch CUDA 62.9 FPS; ONNX INT8 3.4 MB |
| 2 | K‑fold CV: Adam vs SAM/ASAM | Adam MSE 0.5247; SAM ρ=0.05 MSE 0.5325 |
| 3 | NoisyNet на CIFAR-10-C (TensorFlow) | QUICK: Standard 0.283, NoisyNet 0.228 |
| 4 | Conv VAE сжатие CelebA | PSNR 26.76 dB; BPP 2.0985→1.2875 (λ=0.04→0.6) |

---

## Структура репозитория

```
pytorch/
├── .venv/                      # единое окружение 
├── requirements.txt            # все зависимости 
├── lab1/                       # YOLO inference, ONNX, видеопайплайн, C++
├── lab2/                       # K-fold CV: Adam vs SAM/ASAM
├── lab3/                       # NoisyNet (TensorFlow + реальные CIFAR-10-C)
├── lab4/                       # Conv VAE CelebA (ANS, RD, BD-rate)
├── requirements.txt            # все зависимости 
└── README.md
```

---

## Окружение

Единое виртуальное окружение `.venv` в корне:

```powershell
cd D:\ml_ds\DL\pytorch
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Без активации:
```powershell
& D:\ml_ds\DL\pytorch\.venv\Scripts\python.exe path\to\script.py
```

**Проверенная конфигурация:**
- Python 3.13
- `torch 2.7.1+cu118`, `torchvision 0.22.1+cu118` — CUDA доступна
- `tensorflow 2.21.0` — на нативном Windows только CPU
- `ultralytics`, `onnx`, `onnxruntime-gpu`, `opencv-python`
- `scikit-learn`, `pandas`, `numpy`, `requests`
- `lpips`, `pytorch-msssim`, `constriction==0.5.0`, `matplotlib` (Lab 4)
- `Pillow`, `constriction==0.5.0` (Lab 4)

Все зависимости зафиксированы в корневом `requirements.txt` и дублированы в лабораториях.

---

## Lab 1 — YOLO inference, ONNX, видеопайплайн, C++

**Запуск из `lab1/`:**
```powershell
& ..\.venv\Scripts\python.exe export_models.py
& ..\.venv\Scripts\python.exe benchmark.py
& ..\.venv\Scripts\python.exe video_pipeline.py
```

**Ключевые результаты:**

| Формат | Размер, МБ | Latency, мс | FPS |
|--------|-----------:|------------:|----:|
| PyTorch FP32 (CUDA) | 5.4 | 15.89 | **62.9** |
| ONNX FP32 (CPU) | 10.7 | 48.15 | 20.8 |
| ONNX FP16 (CPU) | 5.7 | 50.02 | 20.0 |
| ONNX INT8 (CPU) | **3.4** | 85.40 | 11.7 |

> ONNX Runtime CUDA EP недоступен (нет `cublasLt64_13.dll`), ONNX бенчмарк на CPU.

**Исправления в коде:** IoU формула в NMS (3 места), корректный парсинг ONNX выхода `(batch, 84, 8400)` → transpose `(8400, 84)`, FP16 модели валидируются с `float16` входом.

**C++ реализация:** `lab1/cpp_pipeline/` — CMake, ONNX Runtime CUDA EP, OpenCV, letterbox, NMS, FPS. Требует Visual Studio 2022 + CUDA 11.8 SDK.

**Результаты:** `lab1/results/benchmark_results.json`, теория — `lab1/optimization_analysis.md`.

---

## Lab 2 — K-fold CV: Adam vs SAM/ASAM

**Запуск:** `cd lab2 && python train_fast.py`

**Результаты (5‑fold CV, seed=42, per-fold scaler, best checkpoint restore, fair comparison):**

| Оптимизатор | MSE | R² | Время/фолд |
|-------------|-----|-----|------------|
| **Adam** | **0.5247 ± 0.0276** | **0.3303 ± 0.0258** | 8.9 s |
| SAM (ρ=0.05) | 0.5325 ± 0.0246 | 0.3201 ± 0.0257 | 14.0 s |
| SAM (ρ=0.1) | 0.5390 ± 0.0252 | 0.3118 ± 0.0249 | 14.1 s |
| ASAM (ρ=0.5) | 0.5915 ± 0.0225 | 0.2445 ± 0.0284 | 16.6 s |
| ASAM (ρ=1.0) | 0.6223 ± 0.0264 | 0.2057 ± 0.0156 | 16.1 s |

**Ключевые фиксы:** устранена утечка данных (scaler внутри фолда), восстановление лучших весов, честное сравнение (одна инициализация, одни батчи, одинаковые сиды, AMP отключён), настоящий ASAM (weight‑adaptive, η=0.01, **глобальная grad norm**), полные метаданные в `results.json`. ASAM ρ=1.0 теперь стабилен (был баг per-parameter grad norm).

---

## Lab 3 — NoisyNet на CIFAR-10-C (TensorFlow)

**Реализация:** TensorFlow/Keras 3 (CPU), реальные CIFAR-10-C коррупции (15 типов, severity 5).

**QUICK прогон (3 эпохи, subset: 2000 train / 500 val / 1000 test):**
```bash
$env:LAB3_QUICK=1; python train_noisynet_tf_cifarc.py
```

| Модель | Clean Test Acc | Best Val Acc | Время (3 эп.) |
|--------|----------------|--------------|---------------|
| Standard + Adam | **0.2830** | **0.2940** | 2.9s |
| Standard + AdamClip | 0.2850 | 0.2580 | 2.9s |
| NoisyNet + Adam | 0.2280 | 0.1980 | 3.4s |
| NoisyNet + AdamClip | 0.2240 | 0.1960 | 3.3s |
| NoisyNet + GradClip | 0.2140 | 0.2060 | 3.3s |

**Наблюдения:** StandardNet опережает NoisyNet на clean test (~0.28 vs ~0.22); GradClip на NoisyNet даёт лучшую валидацию среди NoisyNet вариантов (0.206 vs 0.198); AdamClip не улучшает качество. Полный прогон (15 эпох, все 40k/10k/10k + 15 коррупций) ~2 часа на CPU.

**Запуск:**
```powershell
cd lab3
python -m pip install -r requirements.txt
python train_noisynet_tf_cifarc.py        # results_tf_cifarc.json, results_summary_tf_cifarc.md
```

---

## Lab 4 — Conv VAE для сжатия CelebA

**Параметры:** 3 эпохи, 20 000 train / 19 867 val / 19 962 test, 128×128, latent=128, ANS (`constriction 0.5.0`), λ ∈ {0.04, 0.1, 0.25, 0.6}.

**Best model (3 эп., 20k train, λ=0.04, выбран по val loss):**
- PSNR 26.76 dB, MS‑SSIM 0.9687, LPIPS 0.0693, KL‑BPP 0.8783
- ANS‑пересчёт 32 test: BPP 2.6710, PSNR 25.57 dB, MS‑SSIM 0.9568, LPIPS 0.0795

**RD‑свип (отдельные модели по λ, 3 эп., 20k train, 512 test):**

| λ | BPP (ANS) | BPP (KL) | PSNR | MS‑SSIM | LPIPS |
|---|-----------|----------|------|---------|-------|
| 0.04 | 2.0985 | 0.2596 | 25.07 | 0.9447 | 0.0965 |
| 0.1  | 1.6967 | 0.1512 | 24.07 | 0.9303 | 0.1178 |
| 0.25 | 1.4362 | 0.0922 | 22.79 | 0.9085 | 0.1528 |
| 0.6  | 1.2875 | 0.0600 | 21.88 | 0.8893 | 0.1838 |

**JPEG / WebP бейзлайн + BD-rate (matched‑quality, 512 test):**

| Метрика | vs JPEG | vs WebP |
|---------|---------|---------|
| PSNR | +200.0% | нет пересечения |
| MS‑SSIM | +159.4% | +712.6% (пересечение 0.9431–0.9447) |
| LPIPS | +134.3% | +533.9% |

> VAE на укороченном обучении проигрывает классическим кодекам. Полный прогон (162k/20 эп.) ≈ 40 ч / λ — не запускался.

**Пакет для сдачи:** `lab4_submission.zip` (21 файл, 580 KB, forward slashes, без `.pt`/`__pycache__`).

---

## Запуск всех лаб

```powershell
cd D:\ml_ds\DL\pytorch
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Lab 1
cd lab1; python export_models.py; python benchmark.py; python video_pipeline.py

# Lab 2
cd ..\lab2; python train_fast.py

# Lab 3
cd ..\lab3; python train_noisynet_tf_cifarc.py

# Lab 4
cd ..\lab4
python train_vae.py --epochs 3 --train-subset 20000
python train_rd_sweep.py --epochs 3 --train-subset 20000 --eval-limit 512 --out-dir results
python baseline_rd.py --vae-summary results/rd_summary.json --out-dir results --eval-limit 512
python make_reconstructions.py --checkpoint results/lambda_0.04.pt --out results/reconstructions.png
```

---

## Проверка окружения

```powershell
& .\.venv\Scripts\python.exe -c "import torch, torchvision, tensorflow, ultralytics, onnx, onnxruntime, cv2, pandas, sklearn, lpips, pytorch_msssim"
```