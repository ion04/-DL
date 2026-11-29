# Lab 2: K-fold CV с Adam vs SAM/ASAM на Wine Quality

## Настройка эксперимента

| Параметр | Значение |
|----------|----------|
| Датасет | Wine Quality (white), 4898 семплов, 11 признаков |
| Задача | Регрессия: предсказание `quality` |
| CV | `KFold(n_splits=5, shuffle=True, random_state=42)` |
| Модель | MLP: `11 → 64 → 32 → 1` (ReLU, Dropout=0.2) |
| Эпохи | до 50, early stopping `patience=8` |
| Batch size | 64 |
| LR | `1e-3`, `weight_decay=1e-4` |
| Масштабирование | `StandardScaler` (fit внутри фолда, без утечки) |
| Источник данных | локальный `winequality-white.csv`, fallback на UCI |
| Device | CUDA (`torch 2.7.1+cu118`) |
| Воспроизводимость | `seed_everything`, `torch.use_deterministic_algorithms(True)`, per-config seeds |

Внутри каждого фолда 20% train выделяется в validation для early stopping; затем модель оценивается на тестовом блоке фолда. Итог — mean ± std по 5 фолдам.

---

## Перебор параметра rho

| Оптимизатор | Значения rho | Лучшее значение | Критерий |
|-------------|--------------|-----------------|----------|
| SAM | 0.05, 0.1 | **0.05** | минимальный mean MSE |
| ASAM | 0.5, 1.0 | **0.5** | минимальный mean MSE |

`rho=1.0` для ASAM теперь стабилен (MSE 0.62, R² 0.21) — баг per-parameter grad norm исправлен глобальной norm.

---

## Результаты (mean ± std по 5 фолдам)

| Оптимизатор | MSE | R² | Время/фолд |
|-------------|-----|-----|------------|
| **Adam** | **0.5247 ± 0.0276** | **0.3303 ± 0.0258** | 8.9 s |
| SAM (rho=0.05) | 0.5325 ± 0.0246 | 0.3201 ± 0.0257 | 14.0 s |
| SAM (rho=0.1) | 0.5390 ± 0.0252 | 0.3118 ± 0.0249 | 14.1 s |
| ASAM (rho=0.5) | 0.5915 ± 0.0225 | 0.2445 ± 0.0284 | 16.6 s |
| ASAM (rho=1.0) | 0.6223 ± 0.0264 | 0.2057 ± 0.0156 | 16.1 s |

Лучший результат среди всех конфигураций — **Adam** (MSE 0.5247). Оптимальные `rho`: **SAM `rho=0.05`**, **ASAM `rho=0.5`**.

---

## Сравнение с Adam

| Сравнение | Изменение MSE | Изменение R² |
|-----------|---------------|--------------|
| SAM (rho=0.05) vs Adam | +1.5% (хуже) | -0.0102 абсолютных, -3.1% относительно |
| SAM (rho=0.1) vs Adam | +2.7% (хуже) | -0.0185 абсолютных |
| ASAM (rho=0.5) vs Adam | +12.7% (хуже) | -0.0858 абсолютных |
| ASAM (rho=1.0) vs Adam | +18.6% (хуже) | -0.1246 абсолютных |

---

## Анализ

1. **Adam** показал лучшее качество (MSE 0.5247 ± 0.0276, R² 0.3303).
2. **SAM `rho=0.05`** близок к Adam (+1.5% MSE), **SAM `rho=0.1`** хуже (+2.7% MSE).
3. **ASAM `rho=0.5`** проигрывает Adam (+12.7% MSE), **ASAM `rho=1.0`** стабилен (MSE 0.62, R² 0.21) — баг per-parameter grad norm исправлен глобальной norm.
4. SAM/ASAM дороже по времени (~1.5–1.8× Adam) из-за двойного forward-backward прохода.
5. На данной задаче (табулярные данные, MLP) Adam остаётся лучшей базовой конфигурацией; SAM с малым `rho` близок к нему, ASAM требует более тщательной подстройки `eta` и `rho`.

---

## Исправления по сравнению с предыдущей версией

1. **Устранена утечка данных**: `StandardScaler` теперь `fit` на train части фолда, `transform` на val/test.
2. **Восстановление лучших весов**: при early stopping сохраняется `state_dict` с минимальным val loss, перед тестом модель восстанавливается из чекпоинта.
3. **Честное сравнение оптимизаторов**: одинаковые начальные веса, одинаковый порядок батчей, одинаковые сиды на каждую конфигурацию, **AMP отключён для всех**.
4. **Настоящий ASAM**: реализован weight-adaptive perturbation с `eta=0.01` (per-parameter scaling `weight_scale = |p| / (|p| + eta)`).
5. **Воспроизводимость**: `torch.use_deterministic_algorithms(True)`, per-config seeds, фиксированные генераторы для DataLoader.
6. **Метаданные в results.json**: seed, версии библиотек, data_hash, per-fold метрики, конфиги.

---

## Воспроизведение

```bash
python -m pip install -r requirements.txt
python train_fast.py
```

Результат сохраняется в `results.json` с полными метаданными (seed, версии, data_hash, per-fold метрики).

---

## Файлы

```text
lab2/
├── README.md
├── requirements.txt
├── task.txt
├── winequality-white.csv
├── train_fast.py      # основной прогон, 50 эпох
├── results.json
└── results_summary.md
```