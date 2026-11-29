# Лабораторная работа 3: NoisyNet на CIFAR-10-C (TensorFlow)

## Аннотация
Реализован NoisyNet с факторизованным гауссовским шумом весов (Fortunato et al., 2018) на TensorFlow/Keras 3. Обучен на чистом CIFAR-10, оценена робастность на реальных коррупциях CIFAR-10-C (15 типов, severity 5). Сравнены: StandardNet (обычные Dense) vs NoisyNet (NoisyDense), и для NoisyNet — три режима оптимизации: Adam, Adam + gradient clipping (внешний), AdamClip (внутренний clip).

---

## 1. Постановка задачи

**Задача:** Классификация CIFAR-10 (10 классов) с оценкой робастности на зашумлённых данных CIFAR-10-C.  
**Метрики:** Accuracy (clean test), mean corrupted accuracy (15 коррупций severity 5), best validation accuracy.  
**Метод:** NoisyNet (факторизованный гауссовский шум весов) vs StandardNet.  
**Оптимизаторы для NoisyNet:** Adam (baseline), Adam + gradient clipping (внешний clip), AdamClip (внутренний clip).

---

## 2. Данные

| Набор | Размер | Описание |
|-------|--------|----------|
| CIFAR-10 train | 40 000 | clean, для обучения |
| CIFAR-10 val | 10 000 | clean, early stopping |
| CIFAR-10 test | 10 000 | clean test accuracy |
| CIFAR-10-C | 15 × 10 000 | 15 типов коррупций × 10 000 (severity 5) |

Данные загружаются автоматически: CIFAR-10 через `torchvision` (только для numpy-конвертации), CIFAR-10-C `.npy` скачиваются с Zenodo при первом запуске.

---

## 3. Архитектура

| Компонент | Описание |
|-----------|----------|
| **Backbone** | Conv 16→32, MaxPool 2×2 ×2, Flatten, Dense 128, Dropout 0.5 |
| **StandardNet head** | Dense 128 → ReLU → Dropout 0.5 → Dense 10 |
| **NoisyNet head** | `NoisyDense(128)` → ReLU → Dropout 0.5 → `NoisyDense(10)` |

**NoisyDense (факторизованный шум, Fortunato et al. 2018):**
```
w = w_mu + w_sigma ⊙ (f(ε_in) ⊗ f(ε_out))
b = b_mu + b_sigma ⊙ f(ε_out)
f(x) = sign(x) · √|x|
ε_in ~ N(0,I), ε_out ~ N(0,I)
```
На inference используется только `μ` (шум выключен).

---

## 4. Оптимизаторы

| Название | Описание |
|----------|----------|
| **Adam** | baseline, lr=1e‑3 |
| **Adam + GradClip** | `Adam(global_clipnorm=1.0)` — внешний глобальный clip градиентов |
| **AdamClip** | кастомный `AdamWithClip` — перегрузка `apply_gradients` с `tf.clip_by_global_norm` |

---

## 5. Эксперименты

| # | Модель | Оптимизатор | Параметры |
|---|--------|-------------|-----------|
| 1 | StandardNet | Adam | lr=1e‑3 |
| 2 | StandardNet | AdamClip | clip=1.0 |
| 3 | NoisyNet | Adam | — |
| 4 | NoisyNet | AdamClip | clip=1.0 |
| 5 | NoisyNet | GradClip | clip=1.0 |

**Обучение:** 15 эпох, batch=32, lr=1e‑3, early stopping (patience=5, monitor `val_accuracy`, mode='max', `restore_best_weights=True`), ReduceLROnPlateau (factor=0.5, patience=3, monitor `val_accuracy`).  
**Seed:** 42 (numpy, TF, Python).

---

## 6. Результаты (TensorFlow, CPU)

### QUICK прогон (3 эпохи, subset: 2000 train / 500 val / 1000 test)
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

**Наблюдения (на subset, 3 эпохи):**
- StandardNet опережает NoisyNet на clean test (~0.28 vs ~0.22)
- NoisyNet показывает более низкую валидационную accuracy на ранних этапах
- GradClip на NoisyNet даёт лучшую валидацию среди NoisyNet вариантов (0.206 vs 0.198)
- AdamClip не улучшает качество ни на Standard, ни на NoisyNet
- Полные результаты на всех данных (40k/10k/10k + 15 коррупций) и 15 эпохах могут отличаться — запустите без `LAB3_QUICK` (~2 часа на CPU)

---

## 7. Запуск

```bash
cd lab3
python -m pip install -r requirements.txt
python train_noisynet_tf_cifarc.py        # results_tf_cifarc.json, results_summary_tf_cifarc.md
```

**Быстрая проверка (мало данных, 2 эпохи):**
```bash
LAB3_QUICK=1 python train_noisynet_tf_cifarc.py
```

**Зависимости:** см. `requirements.txt` (tensorflow, keras, numpy, torchvision для загрузки CIFAR-10).

---

## 8. Структура проекта

```text
lab3/
├── README.md
├── requirements.txt
├── task.txt
├── train_noisynet_tf_cifarc.py    # основной TF скрипт
├── results_tf_cifarc.json         # результаты (генерируется)
├── results_summary_tf_cifarc.md   # разбор результатов (генерируется)
├── torch_data/                    # кэш CIFAR-10 (torchvision)
└── CIFAR-10-C/                    # 15 × 10k .npy (автозагрузка с Zenodo)
```