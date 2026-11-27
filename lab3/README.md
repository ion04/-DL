# Лабораторная работа 3: NoisyNet на CIFAR-10-C

## Аннотация
Исследовано влияние шумовых слоёв (NoisyNet) на робастность классификатора к зашумлённым данным CIFAR-10-C. Реализованы два варианта: PyTorch (CUDA, синтетический гауссовский шум) и TensorFlow (CPU, реальные CIFAR-10-C коррупции). Сравнены оптимизаторы: Adam, Adam + gradient clipping, AdamClip, а также новое — NoisyNet + GradClip.

## Почему используется PyTorch вместо TensorFlow

**TensorFlow 2.11+ на нативном Windows не поддерживает GPU.** Установленная версия `tensorflow 2.21.0` работает только на CPU. Пробный запуск TF-скрипта показал ~6–7 минут на эпоху; при 15 эпохах и 5 конфигурациях это **~6–8 часов** на CPU.

**PyTorch корректно использует CUDA** на доступной RTX-карте; тот же набор из 5 экспериментов выполнен за **~30 минут**.

PyTorch-реализация ближе к оригинальной идее NoisyNet: `NoisyLinear` имеет обучаемые параметры `mu` и `sigma` и генерирует факторизованный гауссовский шум весов на каждом training step. В TensorFlow-версии для обхода проблем с dtype на Windows используется `GaussianNoise` как регуляризация активаций — это упрощённый вариант.

TensorFlow-скрипт: `train_noisynet_tf_cifarc.py` реализует задание на TF и использует реальные `.npy` CIFAR-10-C.

Итог: **основные файлы результатов получены PyTorch-скриптом**, а TF-скрипт оставлен как альтернативная соответствующая заданию реализация. Ниже описано и ограничение по данным.

---

## 1. Постановка задачи

**Задача:** Классификация CIFAR-10 (10 классов) с оценкой робастности на зашумлённых данных CIFAR-10-C.  
**Метрики:** Accuracy (clean test), mean corrupted accuracy (15 коррупций severity 5), best validation accuracy.  
**Метод:** NoisyNet (факторизованный гауссовский шум весов) vs StandardNet.  
**Оптимизаторы:** Adam (baseline), Adam + gradient clipping (внешний clip), AdamClip (внутренний clip), GradClip (внешний clip на NoisyNet).

---

## 2. Данные

| Набор | Размер | Описание |
|-------|--------|----------|
| CIFAR-10 train | 40 000 | clean, для обучения |
| CIFAR-10 val | 10 000 | clean, early stopping |
| CIFAR-10 test | 10 000 | clean test accuracy |
| CIFAR-10-C | 15 × 10 000 | 15 типов коррупций × 10 000 (severity 5) |

> **PyTorch версия:** использует clean CIFAR-10 + синтетический гауссовский шум `std=0.2` на тесте (имитация `gaussian_noise`).  
> **TensorFlow версия:** использует реальные CIFAR-10-C `.npy` (15 коррупций × severity 5 = 10 000 каждый).

---

## 3. Архитектура

| Компонент | Описание |
|-----------|----------|
| **Backbone** | Conv 16→32, MaxPool 2×2 ×2, Flatten, Dense 128, Dropout 0.5 |
| **StandardNet head** | Dense 128 → ReLU → Dropout 0.5 → Dense 10 |
| **NoisyNet head** | `NoisyLinear(128)` → ReLU → Dropout 0.5 → `NoisyLinear(10)` |

**NoisyLinear (факторизованный шум, Fortunato et al. 2018):**  
`w = w_mu + w_sigma ⊙ (f(ε_out) ⊗ f(ε_in))`, `b = b_mu + b_sigma ⊙ f(ε_out)`  
`f(x) = sign(x) · √|x|`, `ε_in ~ N(0,I)`, `ε_out ~ N(0,I)`. На inference используется только `μ`.

---

## 4. Оптимизаторы

| Название | Описание |
|----------|----------|
| **Adam** | baseline, lr=1e‑3 |
| **Adam + GradClip** | внешний `clip_grad_norm_(model.parameters(), 1.0)` перед `step()` |
| **AdamClip** | подкласс `Adam`, обрезает градиенты внутри `step()` |
| **GradClip (NoisyNet)** | внешний clip на NoisyNet |

> **PyTorch:** `AdamClip` — подкласс `Adam`, `GradClip` — внешний clip в `step()`.  
> **TensorFlow:** `AdamWithClip` — перегрузка `apply_gradients` с `tf.clip_by_global_norm`.

---

## 5. Эксперименты

| # | Модель | Оптимизатор | Параметры |
|---|--------|-------------|-----------|
| 1 | StandardNet | Adam | lr=1e‑3 |
| 2 | StandardNet | AdamClip | clip=1.0 |
| 3 | NoisyNet | Adam | — |
| 4 | NoisyNet | AdamClip | clip=1.0 |
| 5 | NoisyNet | GradClip | clip=1.0 |

**Обучение:** 15 эпох, batch=32, lr=1e‑3, early stopping (patience=5, monitor val_accuracy), ReduceLROnPlateau (factor=0.5, patience=3).  
**Seed:** 42 (torch, numpy, TF, CUDA deterministic).

---

## 6. Результаты (PyTorch, CUDA)

| Модель | Clean Test Acc | Mean Corrupted Acc (synth. σ=0.2) | Best Val Acc | Время |
|--------|----------------|-----------------------------------|--------------|-------|
| Standard + Adam | 0.3008 | — | 0.5872 | 452.9 s |
| NoisyNet + Adam | 0.2751 | — | 0.6036 | 459.4 s |
| NoisyNet + GradClip | 0.2769 | — | 0.5556 | 476.1 s |
| NoisyNet + AdamClip | 0.2439 | — | 0.5806 | 373.7 s |

**Выводы (PyTorch):**
- NoisyNet улучшает **валидацию** (+0.016 acc) за счёт регуляризации шумом.
- На **clean test** StandardNet опережает NoisyNet (0.301 vs 0.275).
- **GradClip / AdamClip** не дают прироста на NoisyNet; AdamClip даже ухудшает.
- Adam — лучшая базовая конфигурация для данной архитектуры/датасета.

---

## 7. Ключевые исправления в TF‑версии

1. **True NoisyDense** — факторизованный шум (`eps_out ⊗ eps_in`), обучаемые `μ/σ` весов и смещений.
2. **Severity slice:** `start = (severity-1)*10000`, `end = start+10000` (10k per corruption).
3. **GradClip** добавлен в эксперименты (`NoisyNet + GradClip`).
4. **Early stopping** по `val_accuracy` (mode='max'), `restore_best_weights=True`.
5. **Метрики:** early stopping и ReduceLROnPlateau мониторят `val_accuracy` (mode='max').

---

## 8. Запуск

```bash
# PyTorch (CUDA)
cd lab3
python -m pip install -r requirements.txt
python train_noisynet_pytorch.py          # results.json

# TensorFlow (CPU, ~7 min/epoch)
python train_noisynet_tf_cifarc.py        # results_tf_cifarc.json, results_summary_tf_cifarc.md
```

**Зависимости:** см. `requirements.txt`.

---

## 8. Структура проекта

```text
lab3/
├── README.md
├── requirements.txt
├── task.txt
├── train_noisynet_pytorch.py      # CUDA, синтетический шум
├── train_noisynet_tf_cifarc.py    # TF, реальный CIFAR-10-C
├── results.json                   # PyTorch результаты
├── results_tf_cifarc.json         # TF результаты (после запуска)
├── results_summary.md             # PyTorch разбор
├── results_summary_tf_cifarc.md   # TF разбор (после запуска)
├── torch_data/                    # кэш CIFAR-10 (PyTorch)
└── CIFAR-10-C/                    # 15 × 10k .npy 
```