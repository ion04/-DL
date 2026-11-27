# Лабораторные работы по Deep Learning

Репозиторий с четырьмя лабораторными работами: YOLO оптимизация (Lab 1), K‑fold CV с SAM/ASAM (Lab 2), NoisyNet на CIFAR-10-C (Lab 3), Conv VAE сжатие CelebA (Lab 4). Все зависимости собраны в **едином виртуальном окружении `.venv`**.

---

## Статус

| Лаба | Тема | Статус | Ключевые метрики |
|------|------|--------|------------------|
| 1 | YOLO inference, ONNX, INT8, видеопайплайн | ✅ Готово | PyTorch CUDA 62.5 FPS; ONNX INT8 2.96 MB |
| 2 | K‑fold CV: Adam vs SAM/ASAM | ✅ Готово | Adam MSE 0.5247; SAM ρ=0.05 MSE 0.5325 |
| 3 | NoisyNet на CIFAR-10-C | ✅ Готово | Standard 0.3008; NoisyNet 0.2751 (σ=0.2) |
| 4 | Conv VAE сжатие CelebA | ✅ Готово | PSNR 26.76 dB; BPP 2.0985→1.2875 (λ=0.04→0.6) |

---

## Структура репозитория

```
pytorch/
├── .venv/                      # единое окружение (не в сдаче)
├── requirements.txt            # все зависимости (pinned версии)
├── lab1/                       # YOLO inference, ONNX, видеопайплайн, C++
├── lab2/                       # K-fold CV: Adam vs SAM/ASAM
├── lab3/                       # NoisyNet (PyTorch CUDA + TF CPU)
├── lab4/                       # Conv VAE CelebA (ANS, RD, BD-rate)
├── lab4_submission.zip         # пакет для сдачи Lab 4
├── requirements.txt            # все зависимости (pinned)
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
| PyTorch FP32 (CUDA) | 5.35 | 15.99 | **62.53** |
| ONNX FP32 (CPU) | 10.24 | 57.52 | 17.38 |
| ONNX FP16 (CPU) | 5.17 | 70.79 | 14.13 |
| ONNX INT8 (CPU) | **2.96** | 92.58 | 10.80 |

> ONNX Runtime CUDA EP недоступен (нет `cublasLt64_13.dll`), ONNX бенчмарк на CPU.

**C++ реализация:** `lab1/cpp_pipeline/` — CMake, ONNX Runtime CUDA EP, OpenCV, letterbox, NMS, FPS. Требует Visual Studio 2022 + CUDA 11.8 SDK.

**Результаты:** `lab1/results/benchmark_results.json`, теория — `lab1/optimization_analysis.md`.

---

## Lab 2 — K-fold CV: Adam vs SAM/ASAM

**Запуск:** `cd lab2 && python train_fast.py`

**Результаты (5‑fold CV, seed=42, per-fold scaler, best checkpoint restore, fair comparison):**

| Оптимизатор | MSE | R² | Время/фолд |
|-------------|-----|-----|------------|
| **Adam** | **0.5247 ± 0.0276** | **0.3303 ± 0.0258** | 9.3 s |
| SAM (ρ=0.05) | 0.5325 ± 0.0246 | 0.3201 ± 0.0257 | 14.2 s |
| SAM (ρ=0.1) | 0.5390 ± 0.0252 | 0.3118 ± 0.0249 | 14.1 s |
| ASAM (ρ=0.5) | 0.6392 ± 0.0243 | 0.1839 ± 0.0201 | 16.1 s |
| ASAM (ρ=1.0) | 5.5222 ± 4.9104 | -6.1294 ± 6.3160 | 16.1 s |

**Ключевые фиксы:** устранена утечка данных (scaler внутри фолда), восстановление лучших весов, честное сравнение (одна инициализация, одни батчи, одинаковые сиды, AMP отключён), настоящий ASAM (weight‑adaptive, η=0.01), полные метаданные в `results.json`.

**Запуск:** `python train_fast.py` → `results.json`.

---

## Lab 3 — NoisyNet на CIFAR-10-C

**Две реализации:** PyTorch (CUDA, синтетический шум) + TensorFlow (CPU, реальный CIFAR-10-C).

**PyTorch (CUDA, синтетический σ=0.2):**

| Модель | Clean Test Acc | Best Val Acc | Время |
|--------|----------------|--------------|-------|
| **Adam** | **0.3008** | **0.5872** | 452.9 s |
| NoisyNet + Adam | 0.2751 | **0.6036** | 459.4 s |
| NoisyNet + GradClip | 0.2769 | 0.5556 | 476.1 s |
| NoisyNet + AdamClip | 0.2439 | 0.5806 | 373.7 s |

**Выводы:** NoisyNet улучшает val accuracy (+1.6%), но проигрывает на синтетическом шуме σ=0.2. GradClip/AdamClip не дают прироста.

**TensorFlow (реальный CIFAR-10-C, 15 коррупций severity 5):** скрипт исправлен (true NoisyDense, верный severity slice, добавлен GradClip), но не запущен (CPU only). Для GPU требуется WSL2/Docker.

**Запуск:**
```powershell
cd lab3
python train_noisynet_pytorch.py          # results.json
# python train_noisynet_tf_cifarc.py      # требует WSL2/Docker GPU
```

---

## Lab 4 — Conv VAE для сжатия CelebA

**Параметры:** 3 эпохи, 20 000 train / 19 867 val / 19 962 test, 128×128, latent=128, ANS (`constriction 0.5.0`), λ ∈ {0.04, 0.1, 0.25, 0.6}.

**Best model (3 эп., 20k train):**
- PSNR 26.76 dB, MS‑SSIM 0.9687, LPIPS 0.0693, KL‑BPP 0.8783
- ANS‑пересчёт 32 test: BPP 2.6710, PSNR 25.57 dB, MS‑SSIM 0.9568, LPIPS 0.0795

**Medium RD‑свип (3 эп., 20k train, 512 test, 69 min):**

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

## Быстрый старт

```powershell
cd D:\ml_ds\DL\pytorch
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# Lab 1
cd lab1; python export_models.py; python benchmark.py; python video_pipeline.py

# Lab 2
cd ..\lab2; python train_fast.py

# Lab 3
cd ..\lab3; python train_noisynet_pytorch.py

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
& .\.venv\Scripts\python.exe -c "import torch, torchvision, tensorflow, ultralytics, onnx, onnxruntime, cv2, pandas, sklearn, lpips, pytorch_msssim; print('OK', torch.__version__, torch.cuda.is_available())"
```

Ожидаемый вывод: `OK 2.7.1+cu118 True`.

---

## Примечания

- `.venv` (~11 GB), `.venv_cuda/` — не в сдаче.
- Тяжёлые данные: `data/celeba` (1.4 GB), `lab3/CIFAR-10-C/` (3 GB), `lab3/torch_data/` (186 MB) — исключены `.gitignore`.
- Чекпоинты `.pt`, `.onnx`, видео, `runs/` — не в сдаче.
- `lab4_submission.zip` — готовый пакет для сдачи Lab 4.
- `lab4_submission/` — распакованная копия для проверки.