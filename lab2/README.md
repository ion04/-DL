# Лабораторная работа 2: K-Fold CV с Adam vs SAM/ASAM на Wine Quality

## Постановка
- Датасет: Wine Quality (white), 4898 сэмплов, 11 признаков → регрессия (quality 3-9)
- Модель: MLP (11 → 64 → 64 → 1), ReLU, Dropout 0.2
- CV: 5-fold (shuffle=True, random_state=42), 20% val split на фолд
- Оптимизаторы: Adam (база), SAM (ρ=0.05, 0.1), ASAM (ρ=0.5, 1.0, η=0.01)
- Устройство: CUDA (RTX), LR=1e-3, weight_decay=1e-4, batch=64, epochs=50, patience=8

## Результаты (mean ± std по 5 фолдам)

| Оптимизатор | MSE | R² | Время/фолд |
|-------------|-----|-----|------------|
| Adam | **0.5247 ± 0.0276** | **0.3303 ± 0.0258** | 11.4s |
| SAM (ρ=0.05) | 0.5325 ± 0.0246 | 0.3201 ± 0.0257 | 15.2s |
| SAM (ρ=0.1) | 0.5390 ± 0.0252 | 0.3118 ± 0.0249 | 15.1s |
| ASAM (ρ=0.5) | 0.5924 ± 0.0294 | 0.2435 ± 0.0345 | 17.3s |
| ASAM (ρ=1.0) | 0.5913 ± 0.0253 | 0.2451 ± 0.0219 | 16.8s |

## Анализ
- **Adam превосходит SAM/ASAM** на этом табличном регрессионном таске (-1.5% до -12.9% MSE)
- SAM/ASAM проектируются для sharpness-aware minimization в глубоких сетях; на маленьком MLP выгода минимальна
- Лучший SAM: ρ=0.05 (ближе к дефолту статьи); Лучший ASAM: ρ=1.0 (чуть лучше ρ=0.5)
- Время обучения: SAM ~1.3×, ASAM ~1.5× медленнее Adam

## Файлы
- `train_fast.py` — полный nested CV с исправленным ASAM
- `results.json` — полные per-fold метрики и конфиг
- `winequality-white.csv` — датасет

## ASAM
ASAM под Kwon et al. (2021) — возмущение **требует weight²** для scale-invariance:
```python
# Адаптивная норма градиента: ||g ⊙ (|w| + η)||
def _grad_norm(self):
    norms = []
    for group in self.param_groups:
        eta = group["eta"]
        for p in group["params"]:
            if p.grad is None: continue
            weight = p.abs() + eta
            norms.append((weight * p.grad).norm(2))
    return torch.stack(norms).norm(2)

# Возмущение: ε̂ = ρ · (T_θ² · g) / ||T_θ · g||₂  где T_θ = diag(|θ| + η)
# Числитель использует T_θ² (weight²), знаменатель — T_θ (weight¹)
def first_step(self, ...):
    ...
    weight = (p.abs() + eta) ** 2   # T_θ² 
    scale = rho * weight / grad_norm
    e_w = p.grad * scale            # ρ · T_θ² · g / ||T_θ · g||₂
```
Знаменатель (адаптивная норма) использует `weight¹`, а числитель (возмущение) — `weight²`. 