# Лабораторная работа 3: NoisyNet на CIFAR-10-C (TensorFlow/Keras)

## Постановка
- Датасет: CIFAR-10 clean (40k train / 10k val / 10k test) + CIFAR-10-C коррупции (15 типов × 5 severities)
- Модель: CNN backbone (2×Conv+Pool) → Head (2×Dense/NoisyDense 128→10)
- NoisyNet: Factorized Gaussian noise (Fortunato et al., 2018) в dense-слоях
- Обучение: 15 эпох, constant LR (1e-3), EarlyStopping(patience=5), ReduceLROnPlateau(patience=3, monitor=val_loss)
- Batch: 32, Устройство: CPU

## 3 оптимизатора 

| Название | Класс в коде | Тип клиппинга | Математика |
|----------|--------------|---------------|------------|
| **Adam** | `adam` | Нет | Базовый Adam |
| **Adam + clipnorm** | `adam_clipnorm` | **Global norm** | `g ← g · min(1, clip/‖g‖₂)` — один коэффициент на весь градиент |
| **AdamClip** | `adamclip` | **Per-coordinate adaptive** | `\|g_i\| ≤ k·√v̂_i + ε` — порог для каждой координаты отдельно через 2-й момент |

Все три варианта протестированы на **StandardNet** и **NoisyNet** (всего 5 экспериментов: Standard×2 + NoisyNet×3).

## Результаты 

| Модель | Clean Acc | Corrupted Acc | Best Val | Время |
|--------|-----------|---------------|----------|-------|
| Standard + Adam | **0.6615** | **0.6309** | **0.6660** | 126.9s |
| Standard + AdamClip | 0.5851 | 0.5439 | 0.5914 | 142.9s |
| NoisyNet + Adam | **0.6743** | **0.6352** | **0.6824** | 130.2s |
| NoisyNet + Adam (clipnorm) | 0.6622 | 0.6260 | 0.6661 | 136.0s |
| NoisyNet + AdamClip | 0.5512 | 0.5067 | 0.5469 | 110.3s |

## Анализ
- **NoisyNet улучшает Standard** на clean (+0.0128) и corrupted (+0.0043) с Adam
- **AdamClip проигрывает** Adam/global_clipnorm в этом сетапе (accuracy ~0.55-0.59 vs 0.66-0.67)
- Причина: clip_k=3.0 слишком агрессивен для этой архитектуры/датасета; в референсе clip_k подбирался под эксперимент
- Early stopping на 11-й эпохе (patience=5) для NoisyNet+AdamClip


## Файлы
- `train_noisynet_tf_cifarc.py` — скрипт обучения 
- `CIFAR-10-C/` — данные коррупций
- `results_tf_cifarc.json` — результаты

## Реализация AdamClip 
```python
@keras.saving.register_keras_serializable()
class AdamClip(keras.optimizers.Optimizer):
    """Adam with adaptive per-coordinate gradient clipping (AdamWClip).
    Threshold = clip_k * sqrt(v_hat_{t-1}) + clip_min
    where v_hat_{t-1} = v_{t-1} / (1 - beta2^{t-1})"""
    def __init__(self, learning_rate=1e-3, beta_1=0.9, beta_2=0.999, epsilon=1e-8,
                 clip_k=3.0, clip_min=1e-10, warmup_steps=10, name="AdamClip", **kwargs):
        super().__init__(learning_rate=learning_rate, name=name, **kwargs)
        self.beta_1, self.beta_2, self.epsilon = beta_1, beta_2, epsilon
        self.clip_k, self.clip_min, self.warmup_steps = clip_k, clip_min, warmup_steps

    def build(self, var_list):
        if self.built: return
        super().build(var_list)
        self._m = [self.add_variable_from_reference(v, "m") for v in var_list]
        self._v = [self.add_variable_from_reference(v, "v") for v in var_list]
        self.n_clipped = self.add_variable(shape=(), initializer="zeros", name="n_clipped")
        self.n_total = self.add_variable(shape=(), initializer="zeros", name="n_total")

    def update_step(self, gradient, variable, learning_rate):
        lr = ops.cast(learning_rate, variable.dtype)
        g = ops.cast(gradient, variable.dtype)
        t = ops.cast(self.iterations + 1, variable.dtype)
        i = self._get_variable_index(variable)
        m, v = self._m[i], self._v[i]
        b1, b2 = ops.cast(self.beta_1, variable.dtype), ops.cast(self.beta_2, variable.dtype)

        # Threshold uses v_hat_{t-1} 
        bc_prev = 1.0 / (1.0 - ops.power(b2, ops.maximum(t - 1.0, 1.0)))
        thr = ops.maximum(self.clip_k * ops.sqrt(v * bc_prev), self.clip_min)

        active = ops.cast(t > self.warmup_steps, variable.dtype)
        g_clip = ops.clip(g, -thr, thr)

        self.n_clipped.assign_add(active * ops.sum(ops.cast(ops.abs(g) > thr, "float32")))
        self.n_total.assign_add(active * ops.cast(ops.size(g), "float32"))
        g = active * g_clip + (1.0 - active) * g

        self.assign(m, b1 * m + (1.0 - b1) * g)
        self.assign(v, b2 * v + (1.0 - b2) * ops.square(g))
        m_hat = m / (1.0 - ops.power(b1, t))
        v_hat = v / (1.0 - ops.power(b2, t))
        self.assign_sub(variable, lr * m_hat / (ops.sqrt(v_hat) + self.epsilon))

    def get_config(self):
        return {**super().get_config(),
                "beta_1": self.beta_1, "beta_2": self.beta_2, "epsilon": self.epsilon,
                "clip_k": self.clip_k, "clip_min": self.clip_min, "warmup_steps": self.warmup_steps}
```