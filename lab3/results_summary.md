# Лабораторная работа 3: NoisyNet на CIFAR-10-C — разбор результатов

## 1. Настройка эксперимента (PyTorch)

| Параметр | Значение |
|----------|----------|
| Данные | CIFAR-10: 45 000 train / 5 000 val / 10 000 test |
| Тестовая коррупция | Гауссовский шум `σ=0.2` (имитация `gaussian_noise` severity ~3) |
| Задача | Классификация, 10 классов |
| Модель | CNN 16→32 → FC 128; обычная голова vs `NoisyLinear` |
| Эпохи | до 15, early stopping (`patience=5`, monitor `val_accuracy`) |
| Batch size | 128 |
| LR | `1e-3`, `weight_decay=1e-4` |
| Gradient clip | `1.0` (AdamClip, GradClip) |
| Device | CUDA (RTX), PyTorch 2.7.1+cu118 |
| Seed | 42 (torch, numpy, CUDA deterministic) |

> **Важно:** итоговые метрики получены на **clean CIFAR-10 test + синтетический гауссовский шум `σ=0.2`** (имитация `gaussian_noise` severity ~3). Полный набор CIFAR-10-C (15 коррупций, severity 5) используется в TensorFlow-скрипте.

---

## 2. Результаты (mean ± std не применимы — single run per config)

| Модель | Best Val Acc | Test Acc (σ=0.2) | Эпохи | Время |
|--------|--------------:|-----------------:|------:|------:|
| Standard + Adam | **0.5872** | **0.3008** | 15 | 452.9 s |
| NoisyNet + Adam | **0.6036** | 0.2751 | 15 | 459.4 s |
| NoisyNet + GradClip | 0.5556 | 0.2769 | 15 | 476.1 s |
| NoisyNet + AdamClip | 0.5806 | 0.2439 | 15 | 373.7 s |

> **Best Val Acc:** максимальная `val_accuracy` за всё обучение (early stopping monitor `val_accuracy`, mode=max).  
> **Test Acc:** accuracy на clean test + синтетический гауссовский шум `σ=0.2`.

---

## 3. Сравнение моделей (Adam baseline)

| Сравнение | Δ Best Val Acc | Δ Test Acc (σ=0.2) |
|-----------|----------------:|-------------------:|
| NoisyNet vs Standard (Adam) | **+0.0164** | **‑0.0257** |
| GradClip vs Adam (NoisyNet) | **‑0.0480** | +0.0018 |
| AdamClip vs Adam | **‑0.0230** | **‑0.0312** |

---

## 4. Анализ

| Наблюдение | Интерпретация |
|------------|---------------|
| **NoisyNet + Adam** побеждает на **валидации** (+0.0164) | Шум в весах работает как регуляризатор, улучшает обобщение на clean val. |
| **Standard + Adam** побеждает на **test** (+0.0257) | Синтетический шум `σ=0.2` не совпадает с noise‑distribution в NoisyLinear; StandardNet обобщает лучше на данный вид коррупции. |
| **GradClip** (`clip_grad_norm_=1.0`) | Не улучшает валидацию (‑0.0480), незначительно помогает на тесте (+0.0018). |
| **AdamClip** (внутренний clip в `step()`) | Ухудшает и валидацию (‑0.0230), и тест (‑0.0312). Early stopping срабатывает раньше (373.7 s vs 459 s). |

**Вывод:** на данной архитектуре/датасете NoisyNet даёт прирост на clean validation, но не переносится на синтетический шум `σ=0.2`. Gradient clipping не даёт прироста для NoisyNet.

---

## 2. Реализованные компоненты

| Компонент | Описание |
|-----------|----------|
| `NoisyLinear` | Факторизованный гауссовский шум (`eps_out ⊗ eps_in`), обучаемые `μ/σ` весов и смещений. На inference — только `μ`. |
| `AdamClip` | Подкласс `optim.Adam`, обрезает градиенты глобально внутри `step()`. |
| `GradClip` | Обычный Adam + внешний `torch.nn.utils.clip_grad_norm_` в шаге. |
| `AdamWithClip` (TF) | Перегрузка `apply_gradients` с `tf.clip_by_global_norm`. |

---

## 3. Воспроизведение

```bash
# PyTorch (CUDA)
cd lab3
python -m pip install -r requirements.txt
python train_noisynet_pytorch.py          # results.json

# TensorFlow (CPU, ~7 min/epoch, требует CIFAR-10-C .npy)
python train_noisynet_tf_cifarc.py        # results_tf_cifarc.json
```

Результаты: `results.json` (PyTorch), `results_tf_cifarc.json` (TF, после запуска).